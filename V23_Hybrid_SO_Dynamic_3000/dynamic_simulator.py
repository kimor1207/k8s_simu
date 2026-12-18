"""V23 SO-only dynamic time-slot scheduler; QoS_T harmonized to formal Eq9 operationalization."""

from typing import List, Dict
import copy
from dataclasses import replace
import numpy as np
from resource_qos import utilization_quality
from single_batch_simulator import time_quality
from convergence import ConvergenceAccumulator

from config import (
    ExperimentConfig,
    get_fixed_node_configs,
)
from models import (
    Task,
    Node,
    NodeState,
    RunningTask,
)
from decoder import placement_allowed
from repair import quantized_service_time
from dp_selector import select_tasks_by_dp
from algorithms.so import (
    ScoreMatrixSnakeOptimizer,
)


def _clip01(x: float) -> float:
    return float(
        min(1.0, max(0.0, x))
    )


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


def build_node_states(
    config: ExperimentConfig = ExperimentConfig()
) -> List[NodeState]:
    states = []

    for cfg in get_fixed_node_configs(
        config.number_of_nodes
    ):
        node = Node(
            node_id=cfg.node_id,
            cpu_cores=cfg.cpu_cores,
            memory_mb=cfg.memory_mb,
            speed_factor=cfg.speed_factor,
            initial_cpu_util=(
                cfg.initial_cpu_util
            ),
            initial_memory_util=(
                cfg.initial_memory_util
            ),
        )

        states.append(
            NodeState(
                node=node,
                used_cpu=(
                    node.cpu_cores
                    * node.initial_cpu_util
                ),
                used_memory_mb=(
                    node.memory_mb
                    * node.initial_memory_util
                ),
                running_tasks=[],
            )
        )

    return states



def can_start_task_on_node(
    task: Task, node_state: NodeState, now: float, config: ExperimentConfig
) -> bool:
    """Only the start time must precede d_j; running tasks are not preempted."""
    return now < task.deadline_s - 1e-12


def pending_deadline_action(
    task: Task, now: float, node_states: List[NodeState],
    config: ExperimentConfig
) -> str:
    """Expire only pending tasks whose start deadline has been reached."""
    if task.status == "running":
        return "running_keep"
    if task.status != "pending":
        return "keep"
    return "deadline_passed" if now >= task.deadline_s - 1e-12 else "keep"


def _has_any_capacity(
    pending: List[Task],
    node_states: List[NodeState],
    now: float,
    config: ExperimentConfig
) -> bool:
    """
    只要 Pending 中至少一個 Task 可以塞進任一 Node，就回 True。
    """
    for task in pending:
        for ns in node_states:
            if (
                can_start_task_on_node(task, ns, now, config)
                and placement_allowed(
                    ns.used_cpu, ns.used_memory_mb, task, ns, config
                )
            ):
                return True

    return False




def _select_fifo_baseline_window(
    pending: List[Task],
    config: ExperimentConfig,
) -> List[Task]:
    """
    Pure GA / Greedy baseline 的 Task 取得方式。

    不使用 DP、不使用 Beam Search、不計算 urgency/fit score。
    單純依 Pending Queue 目前順序（FIFO）取前 K 個 Tasks。

    K = fifo_window_size

    Deadline / CPU / RAM feasibility 仍由各 baseline optimizer
    與後續 dispatch safety check 處理。
    """
    k = max(
        1,
        int(config.fifo_window_size),
    )

    return [
        task
        for task in pending
        if task.status == "pending"
    ][:k]


def _build_optimizer(method: str, config: ExperimentConfig, seed: int):
    """Only SO is permitted in this hybrid dynamic engine."""
    if method.strip().lower() != 'so':
        raise ValueError('Dynamic engine is reserved for SO only')
    return ScoreMatrixSnakeOptimizer(config=config, seed=seed)


def simulate_dynamic_scheduler(
    source_tasks: List[Task],
    config: ExperimentConfig,
    optimizer_seed: int,
    method: str = "so"
) -> Dict:
    if method.lower() != "so":
        raise ValueError("The dynamic engine is reserved for SO in this V23 hybrid experiment")
    if config.so_use_dp:
        raise ValueError("SO DP remains disabled in the formal hybrid experiment")

    # Policy applies consistently to optimizer, decoder, repair and dispatch.
    config = replace(
        config,
        admission_policy=(
            "physical_only" if method.strip().lower() == "greedy" else "pre_80"
        ),
    )
    tasks = copy.deepcopy(
        source_tasks
    )

    pending = list(tasks)
    node_states = build_node_states(config)

    total_tasks = len(tasks)
    now = 0.0
    dt = config.timeslot_s

    completed_count = 0
    expired_count = 0
    deadline_passed_count = 0
    deadline_cannot_finish_count = 0
    deadline_dispatch_reject_count = 0

    completed_tasks: List[Task] = []
    expired_tasks: List[Task] = []

    completed_by_node = [
        [] for _ in node_states
    ]

    # TaskID → 前一個 best score row
    warm_row_bank: Dict[
        int,
        np.ndarray
    ] = {}

    scheduling_epoch_count = 0
    dp_epoch_count = 0
    dp_selected_total = 0

    total_repair_count = 0
    total_deferred_events = 0

    cpu_util_integral = np.zeros(
        len(node_states),
        dtype=float
    )
    mem_util_integral = np.zeros(
        len(node_states),
        dtype=float
    )
    # Time-average resource QUALITY, not quality of time-average utilization.
    cpu_quality_integral = np.zeros(len(node_states), dtype=float)
    mem_quality_integral = np.zeros(len(node_states), dtype=float)

    max_cpu_util_observed = np.array(
        [s.cpu_util for s in node_states],
        dtype=float
    )
    max_mem_util_observed = np.array(
        [s.memory_util for s in node_states],
        dtype=float
    )

    epoch_best_scores = []
    convergence_accumulator = ConvergenceAccumulator()
    so_phase_counts_total = {"exploration": 0, "food": 0, "fight": 0, "mating": 0}
    so_hatch_count_total = 0
    # Omit full 3000xepoch phase traces to bound result memory.
    so_phase_trace = []
    optimization_calls_at_t0 = 0
    dp_trace = []
    softmax_row_sum_errors = 0
    masked_probability_violations = 0
    dp_refill_after_t0_count = 0

    # ========================================================
    # Main Timeslot Loop
    # ========================================================
    while (
        now
        <= config.max_simulation_time_s
        + 1e-12
    ):

        # ====================================================
        # 1. Complete + Release
        # ====================================================
        completed_this_slot = 0

        for n, ns in enumerate(
            node_states
        ):
            still_running = []

            for rt in ns.running_tasks:
                if (
                    rt.finish_time_s
                    <= now + 1e-12
                ):
                    task = rt.task

                    task.status = (
                        "completed"
                    )
                    task.finish_time_s = (
                        rt.finish_time_s
                    )

                    ns.used_cpu -= (
                        task.cpu_request
                    )
                    ns.used_memory_mb -= (
                        task.memory_request_mb
                    )

                    # 不低於背景負載
                    base_cpu = (
                        ns.node.cpu_cores
                        * ns.node.
                        initial_cpu_util
                    )
                    base_mem = (
                        ns.node.memory_mb
                        * ns.node.
                        initial_memory_util
                    )

                    ns.used_cpu = max(
                        ns.used_cpu,
                        base_cpu
                    )
                    ns.used_memory_mb = max(
                        ns.used_memory_mb,
                        base_mem
                    )

                    completed_count += 1
                    completed_this_slot += 1
                    completed_tasks.append(
                        task
                    )
                    completed_by_node[n].append(
                        task
                    )

                else:
                    still_running.append(
                        rt
                    )

            ns.running_tasks = (
                still_running
            )

        # ====================================================
        # 2. Expire only PENDING Tasks
        # ====================================================
        # Running Task 不在 pending list，因此即使時間跨過 deadline，
        # 也不會在這裡被 drop；它會持續執行到 finish_time。
        if pending:
            still_pending = []

            for task in pending:
                action = pending_deadline_action(
                    task=task,
                    now=now,
                    node_states=node_states,
                    config=config
                )

                if action == "deadline_passed":
                    task.status = "expired"
                    expired_count += 1
                    expired_tasks.append(task)

                    deadline_passed_count += 1

                    warm_row_bank.pop(
                        task.task_id,
                        None
                    )
                else:
                    still_pending.append(task)

            pending = still_pending

        # 所有 Task 都完成或 expired
        running_count = sum(
            len(ns.running_tasks)
            for ns in node_states
        )

        if (
            not pending
            and running_count == 0
        ):
            break

        # ====================================================
        # 3. Task Selection → Optimizer → Dispatch
        #
        # SO:
        #   Pending → DP Beam Search → SO
        #
        # GA / Greedy (pure baselines):
        #   Pending → FIFO window → GA / Greedy
        #
        # 只有 SO 會經過 DP。
        # 同一 timeslot 若尚有 capacity，可重複 refill。
        # ====================================================
        made_progress = True

        while (
            pending
            and made_progress
            and _has_any_capacity(
                pending,
                node_states,
                now,
                config
            )
        ):
            made_progress = False

            # ---------------- Task Selection -----------------
            method_key = method.strip().lower()

            if (
                method_key == "so"
                and config.so_use_dp
            ):
                # Proposed mode：DP Beam Search → SO。
                window, dp_info = (
                    select_tasks_by_dp(
                        pending_tasks=pending,
                        node_states=node_states,
                        now=now,
                        config=config
                    )
                )

                dp_epoch_count += 1
                dp_selected_total += len(window)

                dp_trace.append({
                    "time": float(now),
                    "selection_mode": "dp_beam",
                    **dp_info,
                })

                if now > 0 and len(window) > 0:
                    dp_refill_after_t0_count += 1

                epoch_warm_rows = {
                    task.task_id: warm_row_bank[task.task_id]
                    for task in window
                    if task.task_id in warm_row_bank
                }

            else:
                # Greedy sees ALL remaining pending tasks; SO / GA keep FIFO K.
                window = (
                    list(pending)
                    if method_key == "greedy"
                    else _select_fifo_baseline_window(pending=pending, config=config)
                )
                epoch_warm_rows = {}

            if not window:
                break

            # ---------------- Optimizer ----------------------
            epoch_seed = (
                optimizer_seed
                + scheduling_epoch_count
                * 10007
                + int(
                    round(now/dt)
                ) * 97
            )

            optimizer = _build_optimizer(
                method=method,
                config=config,
                seed=epoch_seed
            )

            result = optimizer.optimize(
                tasks=window,
                node_states=node_states,
                now=now,
                total_global_tasks=(
                    total_tasks
                ),
                warm_rows=(
                    epoch_warm_rows
                    if (
                        method_key == "so"
                        and config.so_use_dp
                    )
                    else None
                )
            )

            scheduling_epoch_count += 1
            if abs(now) <= 1e-12:
                optimization_calls_at_t0 += 1

            assignment = (
                result[
                    "best_assignment"
                ]
            )

            best_z = result[
                "best_score_matrix"
            ]

            metrics = result[
                "metrics"
            ]

            epoch_best_scores.append(
                float(
                    result[
                        "best_score"
                    ]
                )
            )

            # Every epoch has 3001 real optimizer fitness points.
            # Accumulate in O(iterations) memory, not O(epochs*iterations).
            convergence_accumulator.add(result.get("convergence", []))

            # ---------------- PDF-SO diagnostics -------------
            for phase_name, count in result.get(
                "phase_counts", {}
            ).items():
                so_phase_counts_total[
                    phase_name
                ] = (
                    so_phase_counts_total.get(
                        phase_name, 0
                    )
                    + int(count)
                )

            so_hatch_count_total += int(
                result.get(
                    "hatch_count", 0
                )
            )

            # Full phase_trace is intentionally not aggregated: at 3000 iterations
            # and many dynamic epochs that would cause major memory overhead.

            total_repair_count += int(
                metrics.get(
                    "repair_count",
                    0
                )
            )

            total_deferred_events += int(
                metrics.get(
                    "unrepaired_count",
                    0
                )
            )

            # ---------------- Softmax Debug ------------------
            row_sums = metrics.get(
                "softmax_row_sums",
                []
            )
            masks = metrics.get(
                "feasibility_masks",
                []
            )
            probs = metrics.get(
                "softmax_probabilities",
                []
            )

            for rs, mask in zip(
                row_sums,
                masks
            ):
                # 有 feasible Node 時 Softmax row sum 應為 1；
                # 無 feasible Node 時應為 0。
                expected = (
                    1.0
                    if any(mask)
                    else 0.0
                )
                if (
                    abs(rs-expected)
                    > 1e-8
                ):
                    softmax_row_sum_errors += 1

            for mask, prob in zip(
                masks,
                probs
            ):
                for feasible, p in zip(
                    mask,
                    prob
                ):
                    if (
                        not feasible
                        and abs(p) > 1e-12
                    ):
                        masked_probability_violations += 1

            # ---------------- Save Warm Rows -----------------
            # Warm-start 是 SO dynamic scheduling 的一部分；
            # pure GA / Greedy 不保存 previous-window rows。
            if (
                method_key == "so"
                and config.so_use_dp
            ):
                for row_idx, task in enumerate(
                    window
                ):
                    warm_row_bank[
                        task.task_id
                    ] = np.array(
                        best_z[row_idx],
                        dtype=float,
                        copy=True
                    )

            # ---------------- Dispatch -----------------------
            scheduled_ids = set()

            for local_idx, n in enumerate(
                assignment
            ):
                n = int(n)

                if n < 0:
                    continue

                task = window[
                    local_idx
                ]

                ns = node_states[n]

                # Start-time deadline only: accepted work may finish later.
                if not can_start_task_on_node(task, ns, now, config):
                    deadline_dispatch_reject_count += 1
                    continue

                service = quantized_service_time(task, ns, config)

                # Greedy physical 100% or SO / GA pre-80, always physical-safe.
                if not placement_allowed(
                    ns.used_cpu, ns.used_memory_mb, task, ns, config
                ):
                    continue

                # 一旦進入 running，後續 deadline 到達也不 drop。
                task.status = "running"
                task.assigned_node = n
                task.start_time_s = now
                task.finish_time_s = (
                    now + service
                )

                ns.used_cpu += (
                    task.cpu_request
                )
                ns.used_memory_mb += (
                    task.memory_request_mb
                )

                ns.running_tasks.append(
                    RunningTask(
                        task=task,
                        node_index=n,
                        start_time_s=now,
                        finish_time_s=(
                            now+service
                        )
                    )
                )

                scheduled_ids.add(
                    task.task_id
                )

                # 已真正 dispatch，不再需要 warm row。
                warm_row_bank.pop(
                    task.task_id,
                    None
                )

                made_progress = True

            if scheduled_ids:
                pending = [
                    task
                    for task in pending
                    if task.task_id
                    not in scheduled_ids
                ]
            else:
                # 防止同一 timeslot 無限迴圈
                break

        # ====================================================
        # 4. Resource Integral + Upper-bound validation
        # ====================================================
        for n, ns in enumerate(
            node_states
        ):
            cpu_util = ns.cpu_util
            mem_util = (
                ns.memory_util
            )

            cpu_util_integral[n] += (
                cpu_util*dt
            )
            mem_util_integral[n] += (
                mem_util*dt
            )
            cpu_quality_integral[n] += (
                utilization_quality(cpu_util, config.resource_qos_target) * dt
            )
            mem_quality_integral[n] += (
                utilization_quality(mem_util, config.resource_qos_target) * dt
            )

            max_cpu_util_observed[n] = max(
                max_cpu_util_observed[n],
                cpu_util
            )
            max_mem_util_observed[n] = max(
                max_mem_util_observed[n],
                mem_util
            )

            # Utilization may legitimately cross 80% (or 100%) after
            # the final admitted task; do NOT raise a hard-cap error.

        # ====================================================
        # 5. Next Timeslot
        # ====================================================
        now += dt

    # ========================================================
    # Final Metrics
    # ========================================================
    finished_times = [
        task.finish_time_s
        for task in completed_tasks
        if task.finish_time_s
        is not None
    ]

    makespan = (
        max(finished_times)
        if finished_times
        else 0.0
    )

    # 若有 expired task，simulation completion time
    # 至少是最後處理/expire 的時刻。
    simulation_end_time = max(
        makespan,
        min(
            now,
            config.max_simulation_time_s
        ),
        dt
    )

    avg_cpu = (
        cpu_util_integral
        / simulation_end_time
    )
    avg_mem = (
        mem_util_integral
        / simulation_end_time
    )

    # ========================================================
    # QoS_J：先用「全部 Task」作 denominator
    # ========================================================
    # Deadline satisfaction counts tasks admitted BEFORE their deadlines.
    deadline_success_count = sum(
        1 for task in tasks
        if task.start_time_s is not None
        and task.start_time_s < task.deadline_s - 1e-12
    )

    qos_j = (
        deadline_success_count / total_tasks
        if total_tasks > 0
        else 0.0
    )

    # ========================================================
    # QoS_T：先修正 Node average denominator
    # ========================================================
    q_t_nodes = []
    q_j_nodes = []   # 僅保留 node-level diagnostic，不再用來算 overall QoS_J
    q_c_nodes = []
    q_m_nodes = []
    t_bar_per_node = []

    for n, ns in enumerate(
        node_states
    ):
        node_tasks = (
            completed_by_node[n]
        )

        response_times_n = [
            (
                task.finish_time_s
                - task.arrival_time_s
            )
            for task in node_tasks
            if task.finish_time_s
            is not None
        ]

        # 修正：
        # Tbar_(J_n) = 1/|J_n| * Σ_(j∈J_n) T_n^j
        # 不再使用全域 |J|，避免 Q 增大時把 response time 稀釋掉。
        t_bar_n = (
            float(np.mean(response_times_n))
            if response_times_n
            else 0.0
        )

        # Same Eq.(7)-(9) operational definition as offline GA/Greedy:
        # ideal = mean zero-wait quantized service; upper = mean deadline-arrival.
        # Explicitly no old hard-coded 14-second cutoff.
        q_t, t_bar_n, _ideal, _deadline_upper = time_quality(node_tasks, ns, config)

        # Node-level Job Completion 僅供 debug / 論文診斷。
        if node_tasks:
            success_n = sum(
                1
                for task in node_tasks
                if (
                    task.start_time_s is not None
                and task.start_time_s < task.deadline_s - 1e-12
                )
            )
            q_j_node = (
                success_n
                / len(node_tasks)
            )
        else:
            q_j_node = 0.0

        # 80%-peak quality per timeslot, averaged over time.
        q_c = float(cpu_quality_integral[n] / simulation_end_time)
        q_m = float(mem_quality_integral[n] / simulation_end_time)

        t_bar_per_node.append(
            float(t_bar_n)
        )
        q_t_nodes.append(
            float(q_t)
        )
        q_j_nodes.append(
            float(q_j_node)
        )
        q_c_nodes.append(
            float(q_c)
        )
        q_m_nodes.append(
            float(q_m)
        )

    # --------------------------------------------------------
    # Expired / unfinished Task 不能從 QoS_T 消失。
    #
    # 初步修正版：
    # 1. 先計算已完成 Tasks 所形成的 node-level Time Quality。
    # 2. 再乘上完成覆蓋率 completed_count / total_tasks。
    #
    # 因此大量 Task expired/unfinished 時，QoS_T 必然被壓低。
    # --------------------------------------------------------
    completed_time_quality = float(
        np.mean(q_t_nodes)
    )

    time_completion_ratio = (
        completed_count / total_tasks
        if total_tasks > 0
        else 0.0
    )

    qos_t = _clip01(
        completed_time_quality
        * time_completion_ratio
    )

    qos_c = float(
        np.mean(q_c_nodes)
    )
    qos_m = float(
        np.mean(q_m_nodes)
    )

    qos_total = (
        (qos_t+qos_j+qos_c+qos_m)
        / 4.0
        * 100.0
    )

    response_times = [
        task.finish_time_s
        - task.arrival_time_s
        for task in completed_tasks
        if task.finish_time_s
        is not None
    ]

    scheduling_delays = [
        task.start_time_s
        - task.arrival_time_s
        for task in completed_tasks
        if task.start_time_s
        is not None
    ]

    throughput = (
        completed_count
        / max(simulation_end_time,dt)
    )

    task_type_metrics = {}

    for task_type in sorted(
        {
            task.task_type
            for task in tasks
        }
    ):
        group = [
            task
            for task in tasks
            if task.task_type
            == task_type
        ]

        done = [
            task
            for task in group
            if task.status
            == "completed"
        ]

        expired = [
            task
            for task in group
            if task.status
            == "expired"
        ]

        success = [
            task
            for task in done
            if (
                task.start_time_s is not None
                and task.start_time_s < task.deadline_s - 1e-12
            )
        ]

        task_type_metrics[
            task_type
        ] = {
            "population": len(group),
            "completed": len(done),
            "expired": len(expired),
            "deadline_success": len(
                success
            ),
            "deadline_satisfaction": (
                len(success)/len(group)
                if group else 0.0
            ),
        }

    return {
        # QoS
        "qos_t": qos_t,
        "qos_j": qos_j,
        "qos_c": qos_c,
        "qos_m": qos_m,
        "qos_total": float(qos_total),

        "q_t_per_node": q_t_nodes,
        "q_j_per_node": q_j_nodes,
        "t_bar_per_node": t_bar_per_node,
        "completed_time_quality": float(completed_time_quality),
        "time_completion_ratio": float(time_completion_ratio),
        "q_c_per_node": q_c_nodes,
        "q_m_per_node": q_m_nodes,

        # Task state
        "completed_task_count": int(
            completed_count
        ),
        "expired_task_count": int(
            expired_count
        ),
        "deadline_passed_count": int(
            deadline_passed_count
        ),
        "deadline_cannot_finish_count": int(
            deadline_cannot_finish_count
        ),
        "deadline_dispatch_reject_count": int(
            deadline_dispatch_reject_count
        ),
        "unfinished_task_count": int(
            total_tasks
            - completed_count
            - expired_count
        ),
        "total_task_count": int(
            total_tasks
        ),

        # Deadline
        "deadline_success_count": int(
            deadline_success_count
        ),
        "deadline_failure_count": int(
            total_tasks
            - deadline_success_count
        ),
        "deadline_satisfaction": (
            deadline_success_count
            / total_tasks
            if total_tasks else 0.0
        ),

        # Time
        "mean_response_time": (
            float(
                np.mean(response_times)
            )
            if response_times
            else 0.0
        ),
        "mean_scheduling_delay": (
            float(
                np.mean(
                    scheduling_delays
                )
            )
            if scheduling_delays
            else 0.0
        ),
        "makespan": float(
            simulation_end_time
        ),
        "throughput": float(
            throughput
        ),

        # Resource
        "mean_cpu_utilization": float(
            np.mean(avg_cpu)
        ),
        "mean_memory_utilization": float(
            np.mean(avg_mem)
        ),
        "max_cpu_util_observed": float(
            np.max(
                max_cpu_util_observed
            )
        ),
        "max_memory_util_observed": float(
            np.max(
                max_mem_util_observed
            )
        ),

        # DP / SO
        "dp_epoch_count": int(
            dp_epoch_count
        ),
        "dp_selected_total": int(
            dp_selected_total
        ),
        "dp_refill_after_t0_count": int(
            dp_refill_after_t0_count
        ),
        "scheduling_epoch_count": int(
            scheduling_epoch_count
        ),
        "so_phase_counts_total":
            so_phase_counts_total,
        "so_hatch_count_total": int(
            so_hatch_count_total
        ),
        "total_repair_count": int(
            total_repair_count
        ),
        "deferred_task_events": int(
            total_deferred_events
        ),

        # Decoder validation
        "softmax_row_sum_errors": int(
            softmax_row_sum_errors
        ),
        "masked_probability_violations": int(
            masked_probability_violations
        ),

        # Debug / analysis
        "task_type_metrics":
            task_type_metrics,
        "epoch_best_scores":
            epoch_best_scores,
        "convergence_summary": convergence_accumulator.summary(),
        "optimizer_window_calls_at_t0": int(optimization_calls_at_t0),
        "offline_fallback_count": 0,
        "so_phase_trace":
            so_phase_trace,
        "dp_trace":
            dp_trace,
        "method": method.lower(),
    }


def simulate_dynamic_so_dp(
    source_tasks: List[Task],
    config: ExperimentConfig,
    optimizer_seed: int
) -> Dict:
    """
    舊版相容包裝器：保留原本 SO-only 呼叫方式。
    """
    return simulate_dynamic_scheduler(
        source_tasks=source_tasks,
        config=config,
        optimizer_seed=optimizer_seed,
        method="so",
    )
