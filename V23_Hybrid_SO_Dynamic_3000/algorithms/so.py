"""
============================================================
檔案名稱：algorithms/so.py
版本：v5 - PDF-faithful Score-Matrix Snake Optimizer
============================================================

本檔案的 SO 核心依使用者提供的 Snake Optimizer.pdf 重構。

PDF 對應：
- p.3：Temp(t)=exp(-t/T)
- p.4：Q(t)=0.5*exp((t-T)/T)，Q<0.25 為食物不足
- p.5~8：食物不足 → 雄/雌蛇分開做全域探索
- p.9~10：Q>=0.25 且 Temp>0.6 → 朝 X_food 移動
- p.11~17：Q>=0.25 且 Temp<=0.6 → Fight / Mating
- p.18：Mating 後具有 egg hatching / worst replacement

本研究 adaptation：
1. 原始 SO 是 continuous optimizer；本研究每條蛇改為
      Z_i ∈ R^(K×N)
   的 Node-preference score matrix。
2. Z 的每個元素限制於 [0,1]，初始化及所有更新後均使用相同邊界。
3. Z 不直接 Round 成 Node ID；真正離散化由
      Feasibility Mask → Masked Softmax → Argmax → RAFR
   完成。
4. PDF 的能力公式以「最小化 fitness」表示。本研究目標是 MAX QoS，
   因此先把 score s_i 轉成正的 minimization surrogate：
      L_i = eps + (s_best - s_i)
   然後把 PDF 中的 f 值以 L 代入能力 ratio。
   如此較差個體 L_i 較大，通常得到較大的移動能力；
   較佳個體 L_i 較小，移動受到抑制，保留 PDF 所描述的行為意義。
5. PDF 第18頁未提供完整 hatch 觸發機率，因此使用
      config.so_hatch_probability
   作為明確 implementation assumption。
============================================================
"""

from typing import List, Dict, Optional, Tuple
import math
import numpy as np

from config import ExperimentConfig
from models import Task, NodeState
from fitness import evaluate_score_matrix
from fast_fitness import evaluate_score_matrix_fast


class ScoreMatrixSnakeOptimizer:
    """依 PDF 三行為實作的 Score-Matrix Snake Optimizer。"""

    def __init__(self, config: ExperimentConfig, seed: int):
        self.config = config
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    # ========================================================
    # PDF control variables / phase classification
    # ========================================================
    def temperature(self, iteration: int, tmax: Optional[int] = None) -> float:
        """PDF p.3: Temp(t)=exp(-t/T)."""
        T = max(int(tmax or self.config.so_max_iterations), 1)
        return float(math.exp(-float(iteration) / T))

    def food_quantity(self, iteration: int, tmax: Optional[int] = None) -> float:
        """PDF p.4: Q(t)=c1*exp((t-T)/T)."""
        T = max(int(tmax or self.config.so_max_iterations), 1)
        q = self.config.so_c1 * math.exp(
            (float(iteration) - T) / T
        )
        return float(min(q, 1.0))

    def phase_for_iteration(self, iteration: int, tmax: Optional[int] = None) -> str:
        """
        PDF 三階段：
        - Q < 0.25                  : exploration
        - Q >=0.25 & Temp >0.6    : food
        - Q >=0.25 & Temp <=0.6   : late (fight/mating)
        """
        q = self.food_quantity(iteration, tmax)
        temp = self.temperature(iteration, tmax)

        if q < self.config.so_food_threshold:
            return "exploration"

        if temp > self.config.so_temperature_threshold:
            return "food"

        return "late"

    def late_mode_from_random(self, value: float) -> str:
        """PDF p.11: rand > 0.6 → fight，否則 mating。"""
        return (
            "fight"
            if value > self.config.so_fight_random_threshold
            else "mating"
        )

    # ========================================================
    # Initialization / warm start
    # ========================================================
    def _initialize_population(
        self,
        tasks: List[Task],
        node_count: int,
        warm_rows: Optional[Dict[int, np.ndarray]],
    ) -> np.ndarray:
        k = len(tasks)
        pop_size = self.config.so_population_size
        lb = self.config.so_lower_bound
        ub = self.config.so_upper_bound

        population = self.rng.uniform(
            lb,
            ub,
            size=(pop_size, k, node_count),
        )

        if not warm_rows:
            return population

        for row_idx, task in enumerate(tasks):
            old_row = warm_rows.get(task.task_id)

            if old_row is None:
                continue

            old_row = np.asarray(old_row, dtype=float)

            if old_row.shape != (node_count,):
                continue

            # 第 0 條蛇直接保留上一 scheduling epoch 的 best row。
            population[0, row_idx, :] = old_row

            # 其餘個體在舊 row 附近加入小擾動，保留 diversity。
            for p in range(1, pop_size):
                population[p, row_idx, :] = (
                    old_row
                    + self.rng.normal(
                        0.0,
                        self.config.so_warm_start_noise_std,
                        size=node_count,
                    )
                )

        return np.clip(population, lb, ub)

    # ========================================================
    # MAX QoS → positive minimization surrogate
    # ========================================================
    def _loss_surrogate(self, scores: np.ndarray) -> np.ndarray:
        """
        PDF 能力公式是 exp(-f_ref/f_i) 的最小化表示。

        本研究 maximize score，所以定義：
            L_i = eps + (s_best - s_i)

        score 越大 → L 越小。
        """
        scores = np.asarray(scores, dtype=float)
        finite = np.isfinite(scores)

        if not np.any(finite):
            return np.ones_like(scores, dtype=float)

        best = float(np.max(scores[finite]))
        losses = np.empty_like(scores, dtype=float)

        losses[finite] = (
            self.config.so_ability_epsilon
            + (best - scores[finite])
        )

        # 非有限 score 視為非常差。
        worst_finite = float(np.max(losses[finite]))
        losses[~finite] = worst_finite + 1.0

        return np.maximum(
            losses,
            self.config.so_ability_epsilon,
        )

    def _ability(self, reference_loss: float, current_loss: float) -> float:
        """PDF 能力型式：exp(-f_ref/f_i)，以 surrogate loss 代入。"""
        ratio = float(reference_loss) / max(
            float(current_loss),
            self.config.so_ability_epsilon,
        )
        exponent = -min(
            max(ratio, 0.0),
            self.config.so_exp_clip,
        )
        return float(math.exp(exponent))

    @staticmethod
    def _random_sign(rng: np.random.Generator) -> float:
        return 1.0 if rng.random() < 0.5 else -1.0

    def _same_sex_random_index(
        self,
        indices: np.ndarray,
        self_index: int,
    ) -> int:
        """探索階段從同性交群中選 random snake；可能時排除自己。"""
        if len(indices) <= 1:
            return int(indices[0])

        candidates = indices[indices != self_index]

        if len(candidates) == 0:
            candidates = indices

        return int(self.rng.choice(candidates))

    # ========================================================
    # PDF position update operators
    # ========================================================
    def _exploration_update(
        self,
        population: np.ndarray,
        scores: np.ndarray,
        male_indices: np.ndarray,
        female_indices: np.ndarray,
    ) -> np.ndarray:
        """
        PDF p.5~7：

        X_i,m(t+1) = X_rand,m(t)
                     ± c2*A_m*((Xmax-Xmin)*r + Xmin)

        雌蛇同概念。
        """
        lb = self.config.so_lower_bound
        ub = self.config.so_upper_bound
        c2 = self.config.so_c2

        losses = self._loss_surrogate(scores)
        new_population = population.copy()

        for sex_indices in (male_indices, female_indices):
            for i in sex_indices:
                ref_idx = self._same_sex_random_index(
                    sex_indices,
                    int(i),
                )

                ability = self._ability(
                    losses[ref_idx],
                    losses[i],
                )

                r = self.rng.random(
                    size=population[i].shape
                )

                # PDF 的搜尋範圍項：(Xmax-Xmin)*r + Xmin
                search_term = (
                    (ub - lb) * r + lb
                )

                sign = self._random_sign(self.rng)

                new_population[i] = (
                    population[ref_idx]
                    + sign
                    * c2
                    * ability
                    * search_term
                )

        return new_population

    def _food_update(
        self,
        population: np.ndarray,
        food: np.ndarray,
        temperature: float,
    ) -> np.ndarray:
        """
        PDF p.9~10：

        X_i,j(t+1)
        = X_food(t)
          ± c3*Temp*r*(X_food(t)-X_i,j(t))
        """
        c3 = self.config.so_c3
        new_population = population.copy()

        for i in range(len(population)):
            r = self.rng.random(
                size=population[i].shape
            )
            sign = self._random_sign(self.rng)

            new_population[i] = (
                food
                + sign
                * c3
                * temperature
                * r
                * (food - population[i])
            )

        return new_population

    def _fight_update(
        self,
        population: np.ndarray,
        scores: np.ndarray,
        male_indices: np.ndarray,
        female_indices: np.ndarray,
        food_quantity: float,
    ) -> np.ndarray:
        """
        PDF p.12~15：

        Male:
        X_i,m(t+1)
        = X_i,m(t)
          + c3*FM_i*r*Q*(X_best,f-X_i,m)

        Female:
        X_i,f(t+1)
        = X_i,f(t)
          + c3*FF_i*r*Q*(X_best,m-X_i,f)
        """
        c3 = self.config.so_c3
        losses = self._loss_surrogate(scores)
        new_population = population.copy()

        best_male_idx = int(
            male_indices[
                np.argmax(scores[male_indices])
            ]
        )
        best_female_idx = int(
            female_indices[
                np.argmax(scores[female_indices])
            ]
        )

        best_male = population[best_male_idx]
        best_female = population[best_female_idx]

        for i in male_indices:
            fm_i = self._ability(
                losses[best_female_idx],
                losses[i],
            )
            r = self.rng.random(
                size=population[i].shape
            )

            new_population[i] = (
                population[i]
                + c3
                * fm_i
                * r
                * food_quantity
                * (best_female - population[i])
            )

        for i in female_indices:
            ff_i = self._ability(
                losses[best_male_idx],
                losses[i],
            )
            r = self.rng.random(
                size=population[i].shape
            )

            new_population[i] = (
                population[i]
                + c3
                * ff_i
                * r
                * food_quantity
                * (best_male - population[i])
            )

        return new_population

    def _mating_update(
        self,
        population: np.ndarray,
        scores: np.ndarray,
        male_indices: np.ndarray,
        female_indices: np.ndarray,
        food_quantity: float,
    ) -> np.ndarray:
        """
        PDF p.16~17：

        Male:
        X_i,m(t+1)
        = X_i,m(t)
          + c3*M_m*r*Q*(X_i,f-X_i,m)

        Female:
        X_i,f(t+1)
        = X_i,f(t)
          + c3*M_f*r*Q*(X_i,m-X_i,f)
        """
        c3 = self.config.so_c3
        losses = self._loss_surrogate(scores)
        new_population = population.copy()

        pair_count = min(
            len(male_indices),
            len(female_indices),
        )

        for pair_idx in range(pair_count):
            mi = int(male_indices[pair_idx])
            fi = int(female_indices[pair_idx])

            male = population[mi].copy()
            female = population[fi].copy()

            mm = self._ability(
                losses[fi],
                losses[mi],
            )
            mf = self._ability(
                losses[mi],
                losses[fi],
            )

            r_m = self.rng.random(
                size=male.shape
            )
            r_f = self.rng.random(
                size=female.shape
            )

            new_population[mi] = (
                male
                + c3
                * mm
                * r_m
                * food_quantity
                * (female - male)
            )

            new_population[fi] = (
                female
                + c3
                * mf
                * r_f
                * food_quantity
                * (male - female)
            )

        return new_population

    def _apply_hatching(
        self,
        new_population: np.ndarray,
        current_scores: np.ndarray,
        male_indices: np.ndarray,
        female_indices: np.ndarray,
        force: Optional[bool] = None,
    ) -> Tuple[np.ndarray, bool, Tuple[int, int]]:
        """
        PDF p.18：
        mating 後重新初始化最差雄蛇與最差雌蛇。

        注意：
        PDF 未提供完整 hatch 觸發機率。
        本研究以 config.so_hatch_probability 作 implementation assumption。
        """
        if force is None:
            trigger = (
                self.rng.random()
                < self.config.so_hatch_probability
            )
        else:
            trigger = bool(force)

        if not trigger:
            return new_population, False, (-1, -1)

        worst_male_idx = int(
            male_indices[
                np.argmin(
                    current_scores[male_indices]
                )
            ]
        )
        worst_female_idx = int(
            female_indices[
                np.argmin(
                    current_scores[female_indices]
                )
            ]
        )

        lb = self.config.so_lower_bound
        ub = self.config.so_upper_bound

        new_population = new_population.copy()

        new_population[worst_male_idx] = (
            lb
            + self.rng.random(
                size=new_population[worst_male_idx].shape
            )
            * (ub - lb)
        )

        new_population[worst_female_idx] = (
            lb
            + self.rng.random(
                size=new_population[worst_female_idx].shape
            )
            * (ub - lb)
        )

        return (
            new_population,
            True,
            (
                worst_male_idx,
                worst_female_idx,
            ),
        )

    # ========================================================
    # Main optimization
    # ========================================================
    def optimize(
        self,
        tasks: List[Task],
        node_states: List[NodeState],
        now: float,
        total_global_tasks: int,
        warm_rows: Optional[
            Dict[int, np.ndarray]
        ] = None,
    ) -> Dict:
        k = len(tasks)
        node_count = len(node_states)

        if k == 0:
            return {
                "best_assignment": np.array([], dtype=int),
                "best_score_matrix": np.empty((0, node_count)),
                "best_score": 0.0,
                "metrics": {},
                "convergence": [],
                "phase_trace": [],
                "phase_counts": {},
                "hatch_count": 0,
            }

        pop_size = self.config.so_population_size

        if pop_size < 4:
            raise ValueError(
                "PDF-style male/female SO requires "
                "so_population_size >= 4."
            )

        tmax = self.config.so_max_iterations
        lb = self.config.so_lower_bound
        ub = self.config.so_upper_bound

        population = self._initialize_population(
            tasks=tasks,
            node_count=node_count,
            warm_rows=warm_rows,
        )

        scores = np.full(
            pop_size,
            -np.inf,
            dtype=float,
        )
        metrics_cache = []

        for i in range(pop_size):
            scores[i], metrics = (evaluate_score_matrix_fast if self.config.single_batch_fast_eval else evaluate_score_matrix)(
                score_matrix=population[i],
                tasks=tasks,
                node_states=node_states,
                now=now,
                total_global_tasks=total_global_tasks,
                config=self.config,
            )
            metrics_cache.append(metrics)

        best_idx = int(np.argmax(scores))
        food = population[best_idx].copy()
        food_score = float(scores[best_idx])
        best_metrics = metrics_cache[best_idx]

        convergence = [food_score]

        # 前半視為 male，後半 female。
        male_count = pop_size // 2
        male_indices = np.arange(
            0,
            male_count,
            dtype=int,
        )
        female_indices = np.arange(
            male_count,
            pop_size,
            dtype=int,
        )

        phase_trace = []
        phase_counts = {
            "exploration": 0,
            "food": 0,
            "fight": 0,
            "mating": 0,
        }
        hatch_count = 0
        hatch_indices_trace = []

        for iteration in range(tmax):
            q = self.food_quantity(
                iteration,
                tmax,
            )
            temp = self.temperature(
                iteration,
                tmax,
            )
            phase = self.phase_for_iteration(
                iteration,
                tmax,
            )

            hatch_triggered = False
            hatch_indices = (-1, -1)

            # -----------------------------------------------
            # 行為一：Q < 0.25 → exploration
            # -----------------------------------------------
            if phase == "exploration":
                phase_name = "exploration"
                new_population = self._exploration_update(
                    population=population,
                    scores=scores,
                    male_indices=male_indices,
                    female_indices=female_indices,
                )

            # -----------------------------------------------
            # 行為二：Q>=0.25 & Temp>0.6 → X_food
            # -----------------------------------------------
            elif phase == "food":
                phase_name = "food"
                new_population = self._food_update(
                    population=population,
                    food=food,
                    temperature=temp,
                )

            # -----------------------------------------------
            # 行為三：Q>=0.25 & Temp<=0.6 → fight/mating
            # PDF p.11: rand>0.6 fight, else mating.
            # -----------------------------------------------
            else:
                late_random = float(
                    self.rng.random()
                )
                late_mode = self.late_mode_from_random(
                    late_random
                )

                if late_mode == "fight":
                    phase_name = "fight"
                    new_population = self._fight_update(
                        population=population,
                        scores=scores,
                        male_indices=male_indices,
                        female_indices=female_indices,
                        food_quantity=q,
                    )

                else:
                    phase_name = "mating"
                    new_population = self._mating_update(
                        population=population,
                        scores=scores,
                        male_indices=male_indices,
                        female_indices=female_indices,
                        food_quantity=q,
                    )

                    # PDF p.18 egg hatching / worst replacement
                    (
                        new_population,
                        hatch_triggered,
                        hatch_indices,
                    ) = self._apply_hatching(
                        new_population=new_population,
                        current_scores=scores,
                        male_indices=male_indices,
                        female_indices=female_indices,
                    )

                    if hatch_triggered:
                        hatch_count += 1
                        hatch_indices_trace.append(
                            {
                                "iteration": int(iteration),
                                "worst_male": int(hatch_indices[0]),
                                "worst_female": int(hatch_indices[1]),
                            }
                        )

            phase_counts[phase_name] += 1

            # Score Matrix hard bounds [0,1]
            new_population = np.clip(
                new_population,
                lb,
                ub,
            )

            # 評估新 population
            new_scores = np.full(
                pop_size,
                -np.inf,
                dtype=float,
            )
            new_metrics = []

            for i in range(pop_size):
                (
                    new_scores[i],
                    metrics,
                ) = (evaluate_score_matrix_fast if self.config.single_batch_fast_eval else evaluate_score_matrix)(
                    score_matrix=new_population[i],
                    tasks=tasks,
                    node_states=node_states,
                    now=now,
                    total_global_tasks=total_global_tasks,
                    config=self.config,
                )
                new_metrics.append(metrics)

            # Greedy MAX selection
            for i in range(pop_size):
                if new_scores[i] > scores[i]:
                    population[i] = (
                        new_population[i]
                    )
                    scores[i] = (
                        new_scores[i]
                    )
                    metrics_cache[i] = (
                        new_metrics[i]
                    )

            # Global best / Food = maximize score
            current_best_idx = int(
                np.argmax(scores)
            )
            current_best_score = float(
                scores[current_best_idx]
            )

            if current_best_score > food_score:
                food_score = (
                    current_best_score
                )
                food = population[
                    current_best_idx
                ].copy()
                best_metrics = (
                    metrics_cache[
                        current_best_idx
                    ]
                )

            convergence.append(food_score)

            phase_trace.append(
                {
                    "iteration": int(iteration),
                    "Q": float(q),
                    "Temp": float(temp),
                    "phase": phase_name,
                    "hatch": bool(
                        hatch_triggered
                    ),
                }
            )

        return {
            "best_score_matrix": food,
            "best_assignment": np.array(
                best_metrics["assignment"],
                dtype=int,
            ),
            "best_score": food_score,
            "metrics": best_metrics,
            "convergence": convergence,
            "phase_trace": phase_trace,
            "phase_counts": phase_counts,
            "hatch_count": int(hatch_count),
            "hatch_indices_trace": hatch_indices_trace,
        }
