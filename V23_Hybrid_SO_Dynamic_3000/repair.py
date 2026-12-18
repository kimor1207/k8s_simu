"""
============================================================
檔案名稱：repair.py
版本：v4 secondary RAFR
============================================================

Masked Softmax decoder 已先避免大部分 infeasible placement。
RAFR 在此作為第二層安全修復：
1. 依序重播 assignment。
2. 若原 Node 仍符合 CPU/RAM 80% pre-admission threshold，保留。
3. 若不符合或 assignment=-1，建立 feasible node set。
4. 對 feasible Nodes 使用與論文一致的四項 local QoS score：
      S_(j,n)=(Q_T+Q_J+Q_C+Q_M)/4
5. 選 score 最大者。
6. 仍無 feasible Node 則保持 -1，Task 留在 Pending Queue。
============================================================
"""

from typing import List, Dict, Tuple
import math
import numpy as np

from config import ExperimentConfig
from models import Task, NodeState
from resource_qos import utilization_quality
from decoder import placement_allowed


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def _normalize(x: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return _clip01((x-lo)/(hi-lo))


def quantized_service_time(
    task: Task,
    node_state: NodeState,
    config: ExperimentConfig
) -> float:
    raw = task.service_time_s / node_state.node.speed_factor
    slots = max(1, math.ceil(raw/config.timeslot_s))
    return slots*config.timeslot_s


def _repair_score(
    task: Task,
    node_state: NodeState,
    projected_cpu_after: float,
    projected_mem_after: float,
    now: float,
    total_global_tasks: int,
    config: ExperimentConfig
) -> float:
    service = quantized_service_time(
        task, node_state, config
    )

    predicted_finish = now + service
    predicted_response = (
        predicted_finish - task.arrival_time_s
    )

    # Eq.(7)~(9) candidate approximation: ideal response is no-wait service;
    # the relative task deadline defines the upper response-quality bound.
    # No fixed 14-second truncation in the formal single-batch model.
    ideal = service
    max_allowed = task.deadline_s - task.arrival_time_s
    if max_allowed <= ideal + 1e-10:
        q_t = 0.0
    else:
        q_t = _clip01(1.0-(predicted_response-ideal)/(max_allowed-ideal))

    # Deadline satisfaction means admitted/started before deadline.
    q_j = 1.0 if now < task.deadline_s - 1e-12 else 0.0

    q_c = utilization_quality(
        projected_cpu_after / node_state.node.cpu_cores,
        config.resource_qos_target,
    )
    q_m = utilization_quality(
        projected_mem_after / node_state.node.memory_mb,
        config.resource_qos_target,
    )

    return (q_t+q_j+q_c+q_m)/4.0


def repair_assignment(
    assignment: np.ndarray,
    tasks: List[Task],
    node_states: List[NodeState],
    now: float,
    total_global_tasks: int,
    config: ExperimentConfig
) -> Tuple[np.ndarray, Dict]:

    repaired = np.array(
        assignment,
        dtype=int,
        copy=True
    )

    projected_cpu = np.array(
        [s.used_cpu for s in node_states],
        dtype=float
    )

    projected_mem = np.array(
        [s.used_memory_mb for s in node_states],
        dtype=float
    )

    repair_count = 0
    unrepaired_count = 0

    for j, task in enumerate(tasks):
        original = int(repaired[j])

        def can_fit(n: int) -> bool:
            if n < 0:
                return False

            ns = node_states[n]
            return (
                now < task.deadline_s - 1e-12
                and placement_allowed(
                    projected_cpu[n], projected_mem[n], task, ns, config
                )
            )

        if can_fit(original):
            chosen = original

        else:
            feasible = [
                n
                for n in range(len(node_states))
                if can_fit(n)
            ]

            if not feasible:
                repaired[j] = -1
                unrepaired_count += 1
                continue

            scored = []

            for n in feasible:
                score = _repair_score(
                    task=task,
                    node_state=node_states[n],
                    projected_cpu_after=(
                        projected_cpu[n]
                        + task.cpu_request
                    ),
                    projected_mem_after=(
                        projected_mem[n]
                        + task.memory_request_mb
                    ),
                    now=now,
                    total_global_tasks=total_global_tasks,
                    config=config
                )

                scored.append(
                    (
                        score,
                        -n,  # tie-break 小 Node index
                        n
                    )
                )

            scored.sort(reverse=True)
            chosen = scored[0][-1]
            repair_count += 1

        repaired[j] = chosen
        projected_cpu[chosen] += task.cpu_request
        projected_mem[chosen] += task.memory_request_mb

    return repaired, {
        "repair_count": int(repair_count),
        "repair_ratio": (
            repair_count/len(tasks)
            if tasks else 0.0
        ),
        "unrepaired_count": int(
            unrepaired_count
        ),
    }
