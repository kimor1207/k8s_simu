"""
============================================================
檔案名稱：fitness.py
Score Matrix candidate evaluator
============================================================

流程：
    Z(K×N)
      ↓
    Feasibility Mask
      ↓
    Masked Softmax
      ↓
    Argmax
      ↓
    Secondary RAFR
      ↓
    預測此次 dispatch 後的 QoS
      ↓
    MAX optimization_score
============================================================
"""

from typing import List, Tuple, Dict
import numpy as np

from config import ExperimentConfig
from models import Task, NodeState
from resource_qos import utilization_quality
from decoder import (
    decode_score_matrix,
)
from repair import (
    repair_assignment,
    quantized_service_time,
)


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def _normalize(
    x: float,
    lo: float,
    hi: float
) -> float:
    if hi <= lo:
        return 0.0
    return _clip01(
        (x-lo)/(hi-lo)
    )


def evaluate_score_matrix(
    score_matrix: np.ndarray,
    tasks: List[Task],
    node_states: List[NodeState],
    now: float,
    total_global_tasks: int,
    config: ExperimentConfig
) -> Tuple[float, Dict]:

    decoded, decode_info = (
        decode_score_matrix(
            score_matrix=score_matrix,
            tasks=tasks,
            node_states=node_states,
            config=config,
            now=now
        )
    )

    repaired, repair_info = (
        repair_assignment(
            assignment=decoded,
            tasks=tasks,
            node_states=node_states,
            now=now,
            total_global_tasks=total_global_tasks,
            config=config
        )
    )

    projected_cpu = np.array(
        [s.used_cpu for s in node_states],
        dtype=float
    )
    projected_mem = np.array(
        [s.used_memory_mb for s in node_states],
        dtype=float
    )

    # 本 candidate 對每 Node 的此次 dispatch task 預測
    node_q_t_contrib = [
        [] for _ in node_states
    ]
    node_q_t_ideal = [[] for _ in node_states]
    node_q_t_deadlines = [[] for _ in node_states]
    node_q_j_contrib = [
        [] for _ in node_states
    ]

    scheduled_count = 0

    for j, n in enumerate(repaired):
        n = int(n)

        if n < 0:
            continue

        task = tasks[j]
        scheduled_count += 1

        projected_cpu[n] += task.cpu_request
        projected_mem[n] += task.memory_request_mb

        service = quantized_service_time(
            task,
            node_states[n],
            config
        )

        finish = now + service
        response = (
            finish-task.arrival_time_s
        )

        # SO candidate 的 Time Quality 不再除以全域 |J|。
        # 先保存此 Task 的 predicted response time，
        # 後續再對各 Node 以 |J_n| 做平均。
        node_q_t_contrib[n].append(float(response))
        node_q_t_ideal[n].append(float(service))
        node_q_t_deadlines[n].append(float(task.deadline_s-task.arrival_time_s))

        # A task counts as deadline-satisfied once started before d_j.
        q_j = 1.0 if now < task.deadline_s - 1e-12 else 0.0

        node_q_j_contrib[n].append(
            q_j
        )

    # 已有 running node 若這次沒新增 task，local T/J 暫不增加。
    # 這只是 SO 當前 dispatch epoch 的 search score，
    # 最終 QoS 由 single_batch_simulator 的離線預先規劃執行時序計算。
    # Single-batch Eq.(9) operationalization: no arbitrary 14-second bound.
    # Ideal response = no-wait quantized service on the selected node.
    # Upper bound = mean relative deadline of assigned candidate tasks.
    q_t_nodes = []
    for response_list, ideals, deadlines in zip(
        node_q_t_contrib, node_q_t_ideal, node_q_t_deadlines
    ):
        if not response_list:
            q_t_nodes.append(0.0)
            continue
        t_bar_n = float(np.mean(response_list))
        ideal_n = float(np.mean(ideals))
        max_n = float(np.mean(deadlines))
        if max_n <= ideal_n + 1e-10:
            q_t_n = 0.0
        else:
            q_t_n = _clip01(1.0-(t_bar_n-ideal_n)/(max_n-ideal_n))
        q_t_nodes.append(float(q_t_n))

    # Node-level Q_J 只保留診斷。
    q_j_nodes = [
        float(np.mean(v))
        if v else 0.0
        for v in node_q_j_contrib
    ]

    q_c_nodes = [
        utilization_quality(
            projected_cpu[n] / node_states[n].node.cpu_cores,
            config.resource_qos_target,
        ) for n in range(len(node_states))
    ]
    q_m_nodes = [
        utilization_quality(
            projected_mem[n] / node_states[n].node.memory_mb,
            config.resource_qos_target,
        ) for n in range(len(node_states))
    ]

    # Candidate 的未排入 Task 不能從 Time / Job Quality 消失。
    candidate_completion_ratio = (
        scheduled_count / len(tasks)
        if tasks else 0.0
    )

    completed_time_quality = float(
        np.mean(q_t_nodes)
    )

    qos_t = _clip01(
        completed_time_quality
        * candidate_completion_ratio
    )

    predicted_deadline_success = sum(
        sum(v)
        for v in node_q_j_contrib
    )

    # QoS_J 使用整個 candidate window 當 denominator；
    # 無法在 deadline 前開始執行的 candidate 才計為期限未達成。
    qos_j = (
        predicted_deadline_success
        / len(tasks)
        if tasks else 0.0
    )

    qos_c = float(np.mean(q_c_nodes))
    qos_m = float(np.mean(q_m_nodes))

    qos_total = (
        (qos_t+qos_j+qos_c+qos_m)
        / 4.0
        * 100.0
    )

    unscheduled_count = (
        len(tasks)-scheduled_count
    )

    unscheduled_ratio = (
        unscheduled_count/max(len(tasks),1)
    )

    penalty = (
        config.unscheduled_penalty_points
        * unscheduled_ratio
        +
        config.unrepaired_penalty_points
        * (
            repair_info[
                "unrepaired_count"
            ]
            / max(len(tasks),1)
        )
    )

    optimization_score = (
        qos_total-penalty
    )

    return float(
        optimization_score
    ), {
        "assignment": repaired.tolist(),
        "decoded_assignment": decoded.tolist(),
        "scheduled_count": int(scheduled_count),
        "unscheduled_count": int(
            unscheduled_count
        ),

        "qos_t": qos_t,
        "qos_j": qos_j,
        "qos_c": qos_c,
        "qos_m": qos_m,
        "qos_total": float(qos_total),
        "optimization_score": float(
            optimization_score
        ),
        "penalty": float(penalty),

        **repair_info,
        **decode_info,
    }
