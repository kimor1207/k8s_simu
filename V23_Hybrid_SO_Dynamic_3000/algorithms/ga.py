"""
============================================================
檔案名稱：algorithms/ga.py
功能：簡單 Genetic Algorithm baseline
============================================================

設計目的：
1. 作為 SO 的對照組。
2. 使用與 SO 相同的 Score Matrix 表示法：
      Z ∈ R^(K×N)
3. 使用與 SO 相同的 candidate evaluator：
      evaluate_score_matrix(...)
   因此 GA / SO / Greedy 比較時，fitness 定義一致。
4. 這裡故意維持「純簡單 GA」：
   - 不使用 DP / Beam Search 做 Task selection
   - 不使用 SO warm-start
   - random initialization
   - elitism
   - tournament selection
   - row-wise crossover
   - Gaussian mutation
"""

from typing import Dict, List, Optional
import numpy as np

from config import ExperimentConfig
from models import Task, NodeState
from fitness import evaluate_score_matrix
from fast_fitness import evaluate_score_matrix_fast


class SimpleGeneticScoreOptimizer:
    """
    簡單 GA baseline。

    染色體：
        一個 K×N 的 score matrix。
    基因：
        z_(j,n) 表示 Task j 對 Node n 的偏好分數。
    """

    def __init__(
        self,
        config: ExperimentConfig,
        seed: int,
    ):
        self.config = config
        self.rng = np.random.default_rng(seed)

        # 若 config 尚未額外定義 GA 參數，就回退使用 SO 尺度。
        self.population_size = int(
            getattr(
                config,
                "ga_population_size",
                config.so_population_size,
            )
        )
        self.max_generations = int(
            getattr(
                config,
                "ga_max_generations",
                config.so_max_iterations,
            )
        )
        self.elite_count = int(
            getattr(
                config,
                "ga_elite_count",
                max(2, self.population_size // 8),
            )
        )
        self.mutation_rate = float(
            getattr(
                config,
                "ga_mutation_rate",
                0.10,
            )
        )
        self.mutation_std = float(
            getattr(
                config,
                "ga_mutation_std",
                1.00,
            )
        )

    def _initialize_population(
        self,
        tasks: List[Task],
        node_count: int,
        warm_rows: Optional[Dict[int, np.ndarray]] = None,
    ) -> np.ndarray:
        """
        初始化 GA population。
        第一個個體盡量使用 warm-start rows，
        其餘個體採隨機初始化。
        """
        k = len(tasks)
        lb = self.config.ga_lower_bound
        ub = self.config.ga_upper_bound

        population = self.rng.uniform(
            lb,
            ub,
            size=(
                self.population_size,
                k,
                node_count,
            ),
        )

        if warm_rows and k > 0:
            for row_idx, task in enumerate(tasks):
                if task.task_id in warm_rows:
                    row = np.asarray(
                        warm_rows[task.task_id],
                        dtype=float,
                    )
                    if row.shape == (node_count,):
                        population[0, row_idx, :] = row

            # 第二個個體用 warm rows 加噪音，增加 diversity。
            if self.population_size >= 2:
                population[1] = (
                    population[0]
                    + self.rng.normal(
                        loc=0.0,
                        scale=self.config.ga_warm_start_noise_std,
                        size=population[0].shape,
                    )
                )

        return np.clip(
            population,
            lb,
            ub,
        )

    def _evaluate_population(
        self,
        population: np.ndarray,
        tasks: List[Task],
        node_states: List[NodeState],
        now: float,
        total_global_tasks: int,
    ):
        scores = []
        metrics = []

        for individual in population:
            score, info = (evaluate_score_matrix_fast if self.config.single_batch_fast_eval else evaluate_score_matrix)(
                score_matrix=individual,
                tasks=tasks,
                node_states=node_states,
                now=now,
                total_global_tasks=total_global_tasks,
                config=self.config,
            )
            scores.append(float(score))
            metrics.append(info)

        return np.asarray(scores, dtype=float), metrics

    def _tournament_select(
        self,
        scores: np.ndarray,
        tournament_size: int = 3,
    ) -> int:
        """
        從隨機子集合裡選出 score 最大者。
        """
        k = min(tournament_size, len(scores))
        candidates = self.rng.choice(
            len(scores),
            size=k,
            replace=False,
        )
        best_local = candidates[
            np.argmax(scores[candidates])
        ]
        return int(best_local)

    def _crossover(
        self,
        parent_a: np.ndarray,
        parent_b: np.ndarray,
    ) -> np.ndarray:
        """
        以 Task row 為單位進行 crossover。
        對每個 Task，從 parent A 或 B 選一整列。
        """
        row_mask = self.rng.integers(
            0,
            2,
            size=(parent_a.shape[0], 1),
        )
        child = np.where(
            row_mask == 1,
            parent_a,
            parent_b,
        )
        return child.astype(float, copy=False)

    def _mutate(
        self,
        child: np.ndarray,
    ) -> np.ndarray:
        """
        對部分基因加 Gaussian noise。
        """
        mutation_mask = (
            self.rng.random(child.shape)
            < self.mutation_rate
        )

        noise = self.rng.normal(
            loc=0.0,
            scale=self.mutation_std,
            size=child.shape,
        )

        mutated = child + mutation_mask * noise

        return np.clip(
            mutated,
            self.config.ga_lower_bound,
            self.config.ga_upper_bound,
        )

    def optimize(
        self,
        tasks: List[Task],
        node_states: List[NodeState],
        now: float,
        total_global_tasks: int,
        warm_rows: Optional[Dict[int, np.ndarray]] = None,
    ) -> Dict:
        """
        回傳格式故意與 SO 保持一致，
        讓 dynamic simulator 可以直接共用。
        """
        node_count = len(node_states)

        if not tasks:
            empty = np.zeros((0, node_count), dtype=float)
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

        population = self._initialize_population(
            tasks=tasks,
            node_count=node_count,
            warm_rows=warm_rows,
        )

        scores, metrics_list = self._evaluate_population(
            population=population,
            tasks=tasks,
            node_states=node_states,
            now=now,
            total_global_tasks=total_global_tasks,
        )

        best_idx = int(np.argmax(scores))
        global_best_score = float(scores[best_idx])
        global_best_matrix = population[best_idx].copy()
        global_best_metrics = metrics_list[best_idx]
        convergence = [global_best_score]

        for _ in range(self.max_generations):
            elite_count = min(
                self.elite_count,
                self.population_size,
            )
            elite_indices = np.argsort(scores)[::-1][:elite_count]

            next_population = [
                population[idx].copy()
                for idx in elite_indices
            ]

            while len(next_population) < self.population_size:
                p1 = population[
                    self._tournament_select(scores)
                ]
                p2 = population[
                    self._tournament_select(scores)
                ]

                child = self._crossover(
                    p1,
                    p2,
                )
                child = self._mutate(child)
                next_population.append(child)

            population = np.asarray(
                next_population,
                dtype=float,
            )

            scores, metrics_list = self._evaluate_population(
                population=population,
                tasks=tasks,
                node_states=node_states,
                now=now,
                total_global_tasks=total_global_tasks,
            )

            best_idx = int(np.argmax(scores))
            current_best_score = float(scores[best_idx])

            if current_best_score > global_best_score:
                global_best_score = current_best_score
                global_best_matrix = population[best_idx].copy()
                global_best_metrics = metrics_list[best_idx]

            # 使用 global best，確保 convergence 單調不下降。
            convergence.append(global_best_score)

        return {
            "best_score": float(global_best_score),
            "best_assignment": global_best_metrics.get(
                "assignment",
                [],
            ),
            "best_score_matrix": global_best_matrix,
            "metrics": global_best_metrics,
            "convergence": convergence,
            "phase_counts": {},
            "hatch_count": 0,
            "phase_trace": [],
        }
