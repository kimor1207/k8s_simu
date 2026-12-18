"""
============================================================
檔案名稱：decoder.py
功能：Score Matrix → Feasibility Mask → Masked Softmax → Argmax
============================================================

重點：
1. Node ID 不再當連續座標。
2. 每個 Task j 有一列 Z_j=[z_j1,...,z_jN]。
3. 先根據目前 projected CPU/RAM 建立 feasibility mask。
4. 只對 feasible Nodes 做 Softmax。
5. 再以 argmax probability 選 Node。
6. Decode 每一列後立即更新 projected resource，
   所以下一個 Task 的 mask 會反映前面已選擇的 placement。
"""

from typing import List, Dict, Tuple
import math
import numpy as np

from config import ExperimentConfig
from models import Task, NodeState


def stable_masked_softmax(
    scores: np.ndarray,
    feasible_mask: np.ndarray
) -> np.ndarray:
    """
    對 feasible entries 做 numerically stable softmax。
    infeasible entry probability = 0。
    """
    scores = np.asarray(scores, dtype=float)
    mask = np.asarray(feasible_mask, dtype=bool)

    probs = np.zeros_like(scores, dtype=float)

    if not np.any(mask):
        return probs

    feasible_scores = scores[mask]
    shifted = feasible_scores - np.max(feasible_scores)
    exp_values = np.exp(shifted)
    denom = np.sum(exp_values)

    if denom <= 0 or not np.isfinite(denom):
        # 極端情況退化成均勻分配
        probs[mask] = 1.0 / np.sum(mask)
        return probs

    probs[mask] = exp_values / denom
    return probs


def resource_limits(node_state: NodeState, config: ExperimentConfig):
    """CPU/RAM admission-stop thresholds (NOT hard capacity limits)."""
    cpu_limit = (
        node_state.node.cpu_cores
        * config.cpu_util_upper_bound
    )
    mem_limit = (
        node_state.node.memory_mb
        * config.memory_util_upper_bound
    )
    return cpu_limit, mem_limit


def admission_allowed(cpu_used: float, mem_used: float,
                      cpu_limit: float, mem_limit: float) -> bool:
    """Admission is decided against PRE-task utilization only.

    A task may raise utilization past 80% (or 100% in the abstract model).
    No further task may be admitted until BOTH current resource utilizations
    return to <=80%. The updated values are stored sequentially.
    """
    return (cpu_used <= cpu_limit + 1e-12
            and mem_used <= mem_limit + 1e-12)


def placement_allowed(
    cpu_used: float, mem_used: float, task: Task,
    node_state: NodeState, config: ExperimentConfig
) -> bool:
    """Greedy: hard physical <=100%; SO/GA: legacy pre-80 + hard <=100%."""
    epsilon = 1e-10
    if cpu_used + task.cpu_request > node_state.node.cpu_cores + epsilon:
        return False
    if mem_used + task.memory_request_mb > node_state.node.memory_mb + epsilon:
        return False
    if config.admission_policy == "physical_only":
        return True
    cpu_limit, mem_limit = resource_limits(node_state, config)
    return admission_allowed(cpu_used, mem_used, cpu_limit, mem_limit)


def decode_score_matrix(
    score_matrix: np.ndarray,
    tasks: List[Task],
    node_states: List[NodeState],
    config: ExperimentConfig,
    now: float = 0.0
) -> Tuple[np.ndarray, Dict]:
    """
    將 K×N continuous score matrix decode 成 K 個 Node assignments。

    回傳：
    - assignment[j] = node index；若目前沒有任何 feasible node，則 -1
    - debug info：
      masks、softmax probabilities、row sums
    """
    z = np.asarray(score_matrix, dtype=float)

    if z.shape != (len(tasks), len(node_states)):
        raise ValueError(
            f"score_matrix shape={z.shape}, "
            f"expected={(len(tasks), len(node_states))}"
        )

    projected_cpu = np.array(
        [s.used_cpu for s in node_states],
        dtype=float
    )
    projected_mem = np.array(
        [s.used_memory_mb for s in node_states],
        dtype=float
    )

    assignment = np.full(len(tasks), -1, dtype=int)

    masks = []
    probabilities = []
    row_sums = []

    for j, task in enumerate(tasks):
        feasible = np.zeros(len(node_states), dtype=bool)

        for n, ns in enumerate(node_states):
            cpu_limit, mem_limit = resource_limits(ns, config)

            # Deadline: admission/start must occur BEFORE deadline;
            # completion may occur after deadline without preemption.
            feasible[n] = (
                now < task.deadline_s - 1e-12
                and placement_allowed(projected_cpu[n], projected_mem[n], task, ns, config)
            )

        probs = stable_masked_softmax(
            z[j],
            feasible
        )

        if np.any(feasible):
            # Softmax 為單調轉換，因此 argmax(prob) 與
            # feasible scores argmax 相同；保留 Softmax probability
            # 作為 categorical preference 表示與輸出分析。
            chosen = int(np.argmax(probs))
            assignment[j] = chosen

            projected_cpu[chosen] += task.cpu_request
            projected_mem[chosen] += task.memory_request_mb

        masks.append(feasible.astype(int).tolist())
        probabilities.append(probs.tolist())
        row_sums.append(float(np.sum(probs)))

    return assignment, {
        "feasibility_masks": masks,
        "softmax_probabilities": probabilities,
        "softmax_row_sums": row_sums,
        "projected_cpu": projected_cpu.tolist(),
        "projected_memory": projected_mem.tolist(),
    }
