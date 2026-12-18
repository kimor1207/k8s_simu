"""
============================================================
檔案名稱：dp_selector.py
功能：Timeslot t→t+1 的 bounded Dynamic Programming refill
============================================================

DP 的角色不是取代 SO，也不是解全部 Q 個 Tasks 的全域 exact DP。

它只負責：
1. 每個 timeslot 完成 / 釋放資源後，
2. 從尚未逾期的 Pending Queue 候選池中，
3. 找出一批「目前在 cluster resource 上具有可行 provisional placement」
   的 Tasks，
4. 作為下一次 SO 的 dispatch window。

為避免 state explosion，本版使用 Beam-Bounded Dynamic Programming：
- Candidate pool：Queue 前 dp_candidate_pool_size 個尚未逾期 Tasks。
- State：目前各 Node provisional CPU/RAM 使用量 + selected task ids。
- Transition：skip task，或把 task provisionally 放到任何 feasible Node。
- 每一層只保留 top effective beam-width states；可依 Node 數量縮放。
- DP provisional Node placement 最後丟棄；
  真正 Node assignment 仍由 SO Score Matrix + Softmax 決定。
============================================================
"""

from dataclasses import dataclass
from typing import List, Tuple
import math
import numpy as np

from config import ExperimentConfig
from models import Task, NodeState
from decoder import resource_limits, admission_allowed


@dataclass
class DPState:
    score: float
    selected_indices: tuple
    cpu_used: tuple
    mem_used: tuple


def effective_dp_beam_width(
    config: ExperimentConfig
) -> int:
    """
    回傳目前 Node case 實際使用的 DP beam width。

    scale=False:
        effective = dp_beam_width

    scale=True:
        effective = round(
            dp_beam_width
            * number_of_nodes
            / dp_beam_reference_nodes
        )
    """
    base = max(
        1,
        int(config.dp_beam_width),
    )

    if not config.dp_beam_scale_with_nodes:
        return base

    reference = max(
        1,
        int(config.dp_beam_reference_nodes),
    )

    effective = round(
        base
        * int(config.number_of_nodes)
        / reference
    )

    return max(1, int(effective))


def _task_urgency(task: Task, now: float) -> float:
    """
    越接近 deadline，urgency 越高。
    slack<=0 的 task 不會送進 DP。
    """
    slack = task.deadline_s - now

    if slack <= 0:
        return 0.0

    return 1.0 / max(slack, 1e-6)


def _fit_bonus(
    task: Task,
    node_idx: int,
    node_states: List[NodeState],
    cpu_used: tuple,
    mem_used: tuple,
    config: ExperimentConfig
) -> float:
    """
    provisional placement 後剩餘 headroom 越平衡，fit bonus 越高。
    """
    ns = node_states[node_idx]
    cpu_limit, mem_limit = resource_limits(ns, config)

    cpu_after = cpu_used[node_idx] + task.cpu_request
    mem_after = mem_used[node_idx] + task.memory_request_mb

    cpu_headroom = max(
        0.0,
        (cpu_limit-cpu_after)/max(cpu_limit,1e-12)
    )
    mem_headroom = max(
        0.0,
        (mem_limit-mem_after)/max(mem_limit,1e-12)
    )

    return 0.5*cpu_headroom + 0.5*mem_headroom


def select_tasks_by_dp(
    pending_tasks: List[Task],
    node_states: List[NodeState],
    now: float,
    config: ExperimentConfig
) -> Tuple[List[Task], dict]:
    """
    回傳下一個 SO window。
    """

    effective_beam = effective_dp_beam_width(
        config
    )

    # 只看尚未逾期的 Pending Tasks。
    eligible = [
        task for task in pending_tasks
        if task.status == "pending"
        and now < task.deadline_s - 1e-12
    ]

    candidate_pool = eligible[
        :config.dp_candidate_pool_size
    ]

    if not candidate_pool:
        return [], {
            "candidate_count": 0,
            "selected_count": 0,
            "best_dp_score": 0.0,
            "selected_task_ids": [],
            "base_beam_width": int(
                config.dp_beam_width
            ),
            "effective_beam_width":
                int(effective_beam),
            "beam_scaled_with_nodes": bool(
                config.dp_beam_scale_with_nodes
            ),
            "number_of_nodes": int(
                config.number_of_nodes
            ),
        }

    initial_cpu = tuple(
        float(ns.used_cpu)
        for ns in node_states
    )
    initial_mem = tuple(
        float(ns.used_memory_mb)
        for ns in node_states
    )

    beam = [
        DPState(
            score=0.0,
            selected_indices=tuple(),
            cpu_used=initial_cpu,
            mem_used=initial_mem,
        )
    ]

    for local_idx, task in enumerate(candidate_pool):
        next_states = []

        for state in beam:
            # ------------------------------------------------
            # Option 1: skip 此 Task
            # ------------------------------------------------
            next_states.append(state)

            # 若已達 SO window size，不再加 Task。
            if len(state.selected_indices) >= config.dispatch_window_size:
                continue

            # ------------------------------------------------
            # Option 2: provisional assign 到任一 feasible Node
            # ------------------------------------------------
            for n, ns in enumerate(node_states):
                cpu_limit, mem_limit = resource_limits(ns, config)

                cpu_after = state.cpu_used[n] + task.cpu_request
                mem_after = state.mem_used[n] + task.memory_request_mb

                raw_service = (
                    task.service_time_s
                    / ns.node.speed_factor
                )
                slots = max(
                    1,
                    math.ceil(
                        raw_service
                        / config.timeslot_s
                    )
                )
                service = (
                    slots * config.timeslot_s
                )

                # Disabled in fair baseline; if enabled, use identical
                # start-time deadline and PRE-admission stop threshold.
                deadline_ok = now < task.deadline_s - 1e-12
                if (
                    deadline_ok
                    and admission_allowed(state.cpu_used[n], state.mem_used[n],
                                          cpu_limit, mem_limit)
                ):
                    new_cpu = list(state.cpu_used)
                    new_mem = list(state.mem_used)

                    new_cpu[n] = cpu_after
                    new_mem[n] = mem_after

                    urgency = _task_urgency(task, now)
                    fit = _fit_bonus(
                        task, n, node_states,
                        state.cpu_used, state.mem_used,
                        config
                    )

                    gain = (
                        config.dp_task_count_weight
                        + config.dp_urgency_weight*urgency
                        + config.dp_fit_weight*fit
                    )

                    next_states.append(
                        DPState(
                            score=state.score + gain,
                            selected_indices=(
                                state.selected_indices + (local_idx,)
                            ),
                            cpu_used=tuple(new_cpu),
                            mem_used=tuple(new_mem),
                        )
                    )

        # ----------------------------------------------------
        # State compression：
        # 同一 selected set 只留 score 最高者，再做 beam pruning。
        # ----------------------------------------------------
        best_by_selected = {}

        for state in next_states:
            key = state.selected_indices

            old = best_by_selected.get(key)

            if old is None or state.score > old.score:
                best_by_selected[key] = state

        beam = sorted(
            best_by_selected.values(),
            key=lambda s: (
                s.score,
                len(s.selected_indices)
            ),
            reverse=True
        )[:effective_beam]

    best = max(
        beam,
        key=lambda s: (
            s.score,
            len(s.selected_indices)
        )
    )

    selected = [
        candidate_pool[i]
        for i in best.selected_indices
    ]

    return selected, {
        "candidate_count": len(candidate_pool),
        "selected_count": len(selected),
        "best_dp_score": float(best.score),
        "selected_task_ids": [
            t.task_id for t in selected
        ],
        "base_beam_width": int(
            config.dp_beam_width
        ),
        "effective_beam_width": int(
            effective_beam
        ),
        "beam_scaled_with_nodes": bool(
            config.dp_beam_scale_with_nodes
        ),
        "number_of_nodes": int(
            config.number_of_nodes
        ),
    }
