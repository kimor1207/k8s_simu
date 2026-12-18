"""v21 configuration: heterogeneous nodes, start-time deadline, pre-admission 80% stop."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class TaskTypeConfig:
    name: str
    cpu_request: float
    memory_mb: float
    service_time_s: float
    deadline_s: float
    ratio: float


@dataclass(frozen=True)
class NodeConfig:
    node_id: int
    cpu_cores: float
    memory_mb: float
    speed_factor: float
    initial_cpu_util: float
    initial_memory_util: float


@dataclass(frozen=True)
class ExperimentConfig:
    # ---------------- Cluster ----------------
    # 手動設定要測試的 Node 數量。單一值請保留尾端逗號，例如 (10,)。
    node_cases: tuple = (10, 20, 30, 40)

    # 單次 simulation 實際使用的 Node 數；
    # experiment.py 會由 node_cases 自動覆寫此值。
    number_of_nodes: int = 10

    # ---------------- Workload ----------------
    q_cases: tuple = (250, 500, 750, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000)
    runs_per_case: int = 10
    
    # ---------------- Parallel execution ----------------
    # ProcessPoolExecutor: parallel independent runs.
    # 建議先設 4；若 CPU / RAM 足夠可再提高。
    parallel_workers: int = 1
    workload_seed: int = 20260902
    all_arrive_at_zero: bool = True

    # ---------------- Timeslot ----------------
    timeslot_s: float = 0.5
    max_simulation_time_s: float = 180.0

    # ---------------- Admission-stop threshold (not a hard cap) ----------------
    cpu_util_upper_bound: float = 0.80
    memory_util_upper_bound: float = 0.80

    # Method-specific admission rules; Greedy uses physical capacity only.
    admission_policy: str = "pre_80"

    # Desired CPU / MEM utilization for resource quality (NOT capacity cap).
    resource_qos_target: float = 0.80

    # ---------------- Dynamic DP Refill ----------------
    # False: Pure SO 也使用 FIFO，不經 DP。
    # True : SO 使用 DP Beam Search。
    so_use_dp: bool = False

    # OFFLINE-SINGLE-BATCH: optimized equivalent candidate evaluation for t=0.
    single_batch_fast_eval: bool = False

    # DP 只看 Queue 前方的一個小型候選池，避免 state explosion。
    dp_candidate_pool_size: int = 24

    # DP Beam baseline。
    # 若 dp_beam_scale_with_nodes=True：
    # effective_beam = dp_beam_width * N / dp_beam_reference_nodes
    # 例如 baseline=128, reference=10：
    # N=10→128, N=20→256, N=30→384, N=40→512。
    dp_beam_width: int = 128
    dp_beam_scale_with_nodes: bool = True
    dp_beam_reference_nodes: int = 10

    # DP 最多選多少 Tasks 進入下一個 SO window。
    dispatch_window_size: int = 16

    # ---------------- Pure FIFO batching ----------------
    # SO / GA use FIFO windows; Greedy examines all pending tasks.
    # This means the method comparison has different candidate access.
    fifo_window_size: int = 40

    # DP objective：
    #   大幅優先「能多排一個 Task」，
    #   再考慮 deadline urgency 與資源 fit。
    dp_task_count_weight: float = 100.0
    dp_urgency_weight: float = 10.0
    dp_fit_weight: float = 2.0

    # ---------------- SO：依 Snake Optimizer.pdf ----------------
    so_population_size: int = 40
    so_max_iterations: int = 3000

    # PDF 原始控制參數
    # Q(t)=c1*exp((t-T)/T), Temp(t)=exp(-t/T)
    so_c1: float = 0.5
    so_c2: float = 0.05
    so_c3: float = 2.0
    so_food_threshold: float = 0.25

    # V22 two-factor parameter experiment (fixed C1 x fixed Q threshold).
    # These settings do not enable professor's Adaptive/Coordinated controller.
    so_c1_grid_values: tuple = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    so_q_threshold_grid_values: tuple = (0.21, 0.23, 0.25, 0.27)
    parameter_tuning_runs: int = 10
    parameter_heldout_runs: int = 20
    so_temperature_threshold: float = 0.60
    so_fight_random_threshold: float = 0.60

    # PDF 第18頁說明交配後具有 egg hatching / worst replacement，
    # 但此 PDF 沒有提供完整觸發機率，因此本研究以可調參數實作。
    # 這是 implementation assumption，不宣稱為 PDF 原式。
    so_hatch_probability: float = 0.50

    # 最大化 QoS 轉為 PDF 最小化型能力公式時使用的數值保護。
    so_ability_epsilon: float = 1e-9
    so_exp_clip: float = 60.0

    # Score Matrix bounds
    so_lower_bound: float = 0.0
    so_upper_bound: float = 1.0

    # Warm-start：其餘個體在舊 row 周圍加入擾動。
    so_warm_start_noise_std: float = 0.075


    # ---------------- GA baseline ----------------
    # 簡單 GA 對照組：8 個體、100 generations。
    ga_lower_bound: float = -10.0
    ga_upper_bound: float = 10.0
    ga_warm_start_noise_std: float = 0.75
    ga_population_size: int = 8
    ga_max_generations: int = 3000
    ga_elite_count: int = 2
    ga_mutation_rate: float = 0.10
    ga_mutation_std: float = 1.00

    # ---------------- QoS ----------------
    # Hybrid SO dynamic / GA and Greedy offline: shared QoS_T:
    # Tbar_n = mean(finish-arrival), T_min = mean(ideal zero-wait service),
    # T_max = mean(deadline-arrival); Eq.(9) 分母 T_max-T_min.
    # 舊版固定 14 秒參數停用。原始 Eq.(9) 部分符號欠缺操作定義，
    # 此處的操作定義應在論文定稿前說明並與教授確認。

    # Resource QoS peaks at 80%, then decreases toward 100%.
    cpu_util_min: float = 0.0
    memory_util_min: float = 0.0

    # Candidate 若仍有無法 dispatch 的 Task，給比例式 penalty。
    unscheduled_penalty_points: float = 30.0
    unrepaired_penalty_points: float = 10.0


def get_task_types() -> Dict[str, TaskTypeConfig]:
    """Chapter 4.2: six heterogeneous task profiles; per-run proportions random."""
    profiles = (
        ("A", 0.25, 64.0, 0.5, 15.0),
        ("B", 0.50, 128.0, 1.0, 30.0),
        ("C", 1.00, 256.0, 2.0, 60.0),
        ("D", 1.00, 64.0, 2.0, 60.0),
        ("E", 0.50, 256.0, 2.0, 60.0),
        ("F", 1.00, 256.0, 0.5, 60.0),
    )
    return {
        name: TaskTypeConfig(
            name=name,
            cpu_request=cpu,
            memory_mb=memory,
            service_time_s=service,
            deadline_s=deadline,
            ratio=1.0 / len(profiles),
        )
        for name, cpu, memory, service, deadline in profiles
    }


def get_fixed_node_configs(
    number_of_nodes: int = 10
) -> List[NodeConfig]:
    """
    建立指定數量的 heterogeneous edge nodes。

    基準 profile 為 10 個節點；當 N=20、30 或 40 時，
    重複這組 10-node heterogeneity pattern，
    但給每個 Node 唯一 node_id。

    這樣：
      N=10  → 1 組 profile
      N=20  → 2 組相同 profile
      N=30  → 3 組相同 profile

    可確保增加 Node 數量時，不會同時改變整體硬體分布比例。
    """
    if number_of_nodes <= 0:
        raise ValueError(
            "number_of_nodes must be > 0"
        )

    cpu_cores = [2.0, 2.0, 2.0, 2.0, 4.0, 4.0, 4.0, 4.0, 8.0, 8.0]
    memory_mb = [8192.0, 4096.0, 2048.0, 8192.0, 4096.0,
                 2048.0, 4096.0, 4096.0, 2048.0, 8192.0]
    speeds = [1.15, 1.10, 1.05, 1.00, 1.00,
              0.95, 0.95, 0.90, 0.90, 0.85]
    base_n = len(speeds)

    return [
        NodeConfig(
            node_id=i + 1,
            cpu_cores=cpu_cores[i % base_n],
            memory_mb=memory_mb[i % base_n],
            speed_factor=speeds[i % base_n],
            initial_cpu_util=0.0,
            initial_memory_util=0.0,
        )
        for i in range(number_of_nodes)
    ]
