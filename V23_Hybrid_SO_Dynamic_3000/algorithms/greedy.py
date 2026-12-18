"""
============================================================
檔案名稱：algorithms/greedy.py
功能：Simple Greedy baseline
============================================================

本 Greedy 不使用 SO、不使用 GA，也不使用 QoS fitness 搜尋。

規則：
1. 使用當前全部 Pending Tasks，而非 FIFO window 40 個任務。
2. Deadline 必須尚未到；CPU / RAM 配置後不能超過實體 100%。
3. 選擇 quantized service time 最短的 Node。
4. 若 service time 相同，依 speed factor / CPU cores / RAM 容量決定。
5. 產生固定 score matrix 只是為了沿用相同 decoder/evaluator；
   它不是任何 metaheuristic search。

因此：
    Greedy = deterministic local heuristic baseline
    且不使用 DP / Beam Search / metaheuristic task selection。
"""

from typing import Dict, List, Optional
import numpy as np

from config import ExperimentConfig
from models import Task, NodeState
from decoder import placement_allowed
from repair import quantized_service_time
from fitness import evaluate_score_matrix


class GreedyNodeAssignmentOptimizer:
    def __init__(
        self,
        config: ExperimentConfig,
        seed: int,
    ):
        self.config = config
        # Greedy 不使用隨機搜尋；seed 僅為介面一致性保留。
        self.seed = seed

    def optimize(
        self,
        tasks: List[Task],
        node_states: List[NodeState],
        now: float,
        total_global_tasks: int,
        warm_rows: Optional[Dict[int, np.ndarray]] = None,
    ) -> Dict:
        node_count = len(node_states)

        if not tasks:
            empty = np.zeros(
                (0, node_count),
                dtype=float,
            )
            return {
                "best_score": float("-inf"),
                "best_assignment": [],
                "best_score_matrix": empty,
                "metrics": {},
                "convergence": [],
                "phase_counts": {},
                "hatch_count": 0,
                "phase_trace": [],
            }

        projected_cpu = np.array(
            [s.used_cpu for s in node_states],
            dtype=float,
        )
        projected_mem = np.array(
            [s.used_memory_mb for s in node_states],
            dtype=float,
        )

        # Score matrix 只是用來讓既有 Masked Softmax decoder
        # 重現 Greedy 已經決定的 Node。
        score_matrix = np.full(
            (len(tasks), node_count),
            self.config.so_lower_bound,
            dtype=float,
        )

        for j, task in enumerate(tasks):
            candidates = []

            for n, ns in enumerate(node_states):

                service = quantized_service_time(
                    task,
                    ns,
                    self.config,
                )

                # Deadline applies to start/admission only.
                if now >= task.deadline_s - 1e-12:
                    continue

                # Greedy has no 80% stop; it may use up to physical 100%.
                if not placement_allowed(
                    projected_cpu[n], projected_mem[n], task, ns, self.config
                ):
                    continue

                cpu_after = projected_cpu[n] + task.cpu_request
                mem_after = projected_mem[n] + task.memory_request_mb

                # Greedy prioritizes execution capability rather than low utilization.
                # 1) shortest quantized service time
                # 2) faster speed factor
                # 3) larger CPU cores
                # 4) larger memory size
                # 5) stable smallest node index
                candidates.append((
                    float(service),
                    -float(ns.node.speed_factor),
                    -float(ns.node.cpu_cores),
                    -float(ns.node.memory_mb),
                    int(n),
                ))

            if not candidates:
                continue

            candidates.sort()
            best_node = candidates[0][-1]

            # Selected node gets highest preference.
            score_matrix[
                j,
                best_node
            ] = self.config.so_upper_bound

            projected_cpu[
                best_node
            ] += task.cpu_request

            projected_mem[
                best_node
            ] += task.memory_request_mb

        best_score, metrics = evaluate_score_matrix(
            score_matrix=score_matrix,
            tasks=tasks,
            node_states=node_states,
            now=now,
            total_global_tasks=total_global_tasks,
            config=self.config,
        )

        return {
            "best_score": float(best_score),
            "best_assignment": metrics.get(
                "assignment",
                [],
            ),
            "best_score_matrix": score_matrix,
            "metrics": metrics,

            # Greedy 沒有 iteration / convergence。
            "convergence": [],
            "phase_counts": {},
            "hatch_count": 0,
            "phase_trace": [],
        }
