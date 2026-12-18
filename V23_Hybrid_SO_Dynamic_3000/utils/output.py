from pathlib import Path
from typing import List
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def ensure_result_dirs(result_dir: Path):
    """
    建立結果目錄。
    """
    for name in (
        "runs",
        "figures",
        "epochs",
        "dp",
        "convergence",
    ):
        (result_dir / name).mkdir(
            parents=True,
            exist_ok=True,
        )


def _safe_method_name(method: str) -> str:
    return method.strip().lower().replace(" ", "_")


def save_case_runs(
    method: str,
    q: int,
    rows,
    result_dir: Path
):
    """
    儲存單一方法、單一 workload(Q) 的 30 runs 明細。
    """
    out = (
        result_dir
        / "runs"
        / f"{_safe_method_name(method)}_Q_{q}_runs.csv"
    )
    pd.DataFrame(rows).to_csv(
        out,
        index=False,
        encoding="utf-8-sig",
    )


def save_epoch_trace(
    method: str,
    q: int,
    run_id: int,
    epoch_best_scores,
    result_dir: Path
):
    """
    儲存 dynamic scheduling 中，
    每個 scheduling epoch 的 best score。
    """
    out = (
        result_dir
        / "epochs"
        / f"{_safe_method_name(method)}_Q_{q}_run_{run_id:02d}_epoch_best_scores.csv"
    )

    pd.DataFrame({
        "scheduling_epoch": range(
            1,
            len(epoch_best_scores) + 1,
        ),
        "best_optimization_score": epoch_best_scores,
    }).to_csv(
        out,
        index=False,
        encoding="utf-8-sig",
    )


def save_dp_trace(
    method: str,
    q: int,
    run_id: int,
    dp_trace,
    result_dir: Path
):
    """
    儲存每次 DP refill 的選擇診斷。
    """
    out = (
        result_dir
        / "dp"
        / f"{_safe_method_name(method)}_Q_{q}_run_{run_id:02d}_dp_trace.csv"
    )
    pd.DataFrame(dp_trace).to_csv(
        out,
        index=False,
        encoding="utf-8-sig",
    )


def _mean_curve(curves: List[np.ndarray]) -> np.ndarray:
    valid = [
        np.asarray(c, dtype=float)
        for c in curves
        if c is not None and len(c) > 0
    ]
    if not valid:
        return np.asarray([], dtype=float)

    min_len = min(len(c) for c in valid)
    matrix = np.vstack([
        c[:min_len]
        for c in valid
    ])
    return np.mean(matrix, axis=0)


def save_run_convergence(
    method: str,
    q: int,
    run_id: int,
    epoch_convergences,
    result_dir: Path
):
    """
    保存 iterative optimizer（SO / GA）的收斂資料。

    每個 dynamic scheduling run 內會有多個 scheduling epochs，
    每個 epoch 都有一條 optimizer convergence curve。
    """
    cdir = result_dir / "convergence"
    cdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    method_key = _safe_method_name(method)
    base = (
        f"{method_key}_Q_{q}_run_{run_id:02d}"
    )

    iteration_label = (
        "SO Iteration"
        if method.lower() == "so"
        else "GA Generation"
    )

    # Raw long-format data
    raw_rows = []
    for epoch_id, curve in enumerate(
        epoch_convergences,
        start=1
    ):
        for optimizer_iter, score in enumerate(
            curve
        ):
            raw_rows.append({
                "scheduling_epoch": epoch_id,
                "optimizer_iteration": optimizer_iter,
                "best_optimization_score":
                    float(score),
            })

    pd.DataFrame(raw_rows).to_csv(
        cdir
        / f"{base}_raw_convergence.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 第一個 scheduling epoch 的完整 curve
    if epoch_convergences:
        first_curve = [
            float(v)
            for v in epoch_convergences[0]
        ]

        pd.DataFrame({
            "optimizer_iteration":
                range(len(first_curve)),
            "best_optimization_score":
                first_curve,
        }).to_csv(
            cdir
            / f"{base}_epoch_001_convergence.csv",
            index=False,
            encoding="utf-8-sig",
        )

        plt.figure(figsize=(10, 6))
        plt.plot(
            range(len(first_curve)),
            first_curve,
        )
        plt.xlabel(iteration_label)
        plt.ylabel(
            "Best Optimization Score"
        )
        plt.title(
            f"{method} Convergence - "
            f"Q={q}, Run={run_id}, Epoch=1"
        )
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(
            cdir
            / f"{base}_epoch_001_convergence.png",
            dpi=200,
        )
        plt.close()

    # 同一 run 內所有 scheduling epochs 的平均 curve
    mean_curve = _mean_curve(
        epoch_convergences
    )

    pd.DataFrame({
        "optimizer_iteration":
            range(len(mean_curve)),
        "mean_best_optimization_score":
            mean_curve,
    }).to_csv(
        cdir
        / f"{base}_mean_convergence.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if len(mean_curve) > 0:
        plt.figure(figsize=(10, 6))
        plt.plot(
            range(len(mean_curve)),
            mean_curve,
        )
        plt.xlabel(iteration_label)
        plt.ylabel(
            "Mean Best Optimization Score"
        )
        plt.title(
            f"{method} Mean Convergence - "
            f"Q={q}, Run={run_id}"
        )
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(
            cdir
            / f"{base}_mean_convergence.png",
            dpi=200,
        )
        plt.close()

    return mean_curve


def save_case_convergence(
    method: str,
    q: int,
    run_mean_curves,
    result_dir: Path
):
    """
    同一 Q 下，將全部 runs 的 convergence 再取平均。
    """
    cdir = result_dir / "convergence"
    cdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    mean_curve = _mean_curve(
        run_mean_curves
    )
    base = (
        f"{_safe_method_name(method)}_Q_{q}"
    )

    iteration_label = (
        "SO Iteration"
        if method.lower() == "so"
        else "GA Generation"
    )

    pd.DataFrame({
        "optimizer_iteration":
            range(len(mean_curve)),
        "mean_best_optimization_score":
            mean_curve,
    }).to_csv(
        cdir
        / f"{base}_mean_convergence_all_runs.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if len(mean_curve) > 0:
        plt.figure(figsize=(10, 6))
        plt.plot(
            range(len(mean_curve)),
            mean_curve,
        )
        plt.xlabel(iteration_label)
        plt.ylabel(
            "Mean Best Optimization Score"
        )
        plt.title(
            f"{method} Mean Convergence - Q={q}"
        )
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(
            cdir
            / f"{base}_mean_convergence_all_runs.png",
            dpi=200,
        )
        plt.close()

    return mean_curve


def plot_iteration_comparison_per_q(
    q_cases,
    convergence_by_method_q,
    result_dir: Path
):
    """
    每個 workload Q 各產一張 iteration 圖：

        SO 100 iterations
        GA 100 generations

    Greedy 沒有 iteration，因此不放進此類圖。

    例如：
        iteration_Q_100.png
        iteration_Q_250.png
        ...
    """
    idir = (
        result_dir
        / "figures"
        / "iterations"
    )
    idir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for q in q_cases:
        so_curve = convergence_by_method_q.get(
            ("SO", q)
        )
        ga_curve = convergence_by_method_q.get(
            ("GA", q)
        )

        if (
            (so_curve is None or len(so_curve) == 0)
            and
            (ga_curve is None or len(ga_curve) == 0)
        ):
            continue

        plt.figure(figsize=(11, 6))

        if (
            so_curve is not None
            and len(so_curve) > 0
        ):
            plt.plot(
                range(len(so_curve)),
                so_curve,
                linewidth=2,
                label="SO",
            )

        if (
            ga_curve is not None
            and len(ga_curve) > 0
        ):
            plt.plot(
                range(len(ga_curve)),
                ga_curve,
                linewidth=2,
                label="GA",
            )

        plt.xlabel(
            "Optimization Iteration / Generation"
        )
        plt.ylabel(
            "Mean Best Optimization Score"
        )
        plt.title(
            f"Optimization Convergence - Q={q}"
        )
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(
            idir
            / f"iteration_Q_{q}.png",
            dpi=220,
        )
        plt.close()

        # 同時保存每個 Q 的 convergence CSV
        max_len = max(
            len(so_curve)
            if so_curve is not None else 0,
            len(ga_curve)
            if ga_curve is not None else 0,
        )

        rows = []
        for i in range(max_len):
            rows.append({
                "iteration": i,
                "SO": (
                    float(so_curve[i])
                    if (
                        so_curve is not None
                        and i < len(so_curve)
                    )
                    else None
                ),
                "GA": (
                    float(ga_curve[i])
                    if (
                        ga_curve is not None
                        and i < len(ga_curve)
                    )
                    else None
                ),
            })

        pd.DataFrame(rows).to_csv(
            idir
            / f"iteration_Q_{q}.csv",
            index=False,
            encoding="utf-8-sig",
        )


def build_summary(
    all_rows,
    result_dir: Path
):
    """
    將全部 runs 匯總成：
    1. 原始 all_runs.csv
    2. method × Q 的平均 summary
    """
    df = pd.DataFrame(all_rows)
    if df.empty:
        raise ValueError("No experiment rows to summarize.")

    df.to_csv(
        result_dir / "all_runs.csv",
        index=False,
        encoding="utf-8-sig",
    )

    numeric_cols = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    # run_id / optimizer_seed 不做平均圖用途，但保留在 all_runs 即可。
    numeric_cols = [
        c for c in numeric_cols
        if c not in ("run_id", "optimizer_seed")
    ]

    summary = (
        df.groupby(["method", "Q"], as_index=False)[numeric_cols]
        .mean()
        .sort_values(["method", "Q"])
        .reset_index(drop=True)
    )

    summary.to_csv(
        result_dir / "summary_by_method.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return summary


def _method_slice(summary: pd.DataFrame, method: str) -> pd.DataFrame:
    return (
        summary[
            summary["method"].str.lower()
            == method.lower()
        ]
        .sort_values("Q")
        .reset_index(drop=True)
    )


def plot_summary(
    summary: pd.DataFrame,
    result_dir: Path
):
    """
    8 張主圖：

    SO-only
    1. so_qos_total_vs_q.png
    2. so_deadline_vs_q.png
    3. so_task_completion_vs_q.png
    4. so_qos_all_vs_q.png

    SO / GA / Greedy comparison
    5. compare_qos_total_vs_q.png
    6. compare_deadline_vs_q.png
    7. compare_task_completion_vs_q.png
    8. compare_qos_components_vs_q.png

    為讓 workload 間差異更清楚：
    - 使用較寬的 figure
    - X 軸顯示每個實際 Q 值
    - QoS_Tot 比較圖使用 data-driven Y zoom
      （只改顯示範圍，不改資料）
    """
    fdir = result_dir / "figures"
    fdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    so_df = _method_slice(
        summary, "SO"
    )
    ga_df = _method_slice(
        summary, "GA"
    )
    greedy_df = _method_slice(
        summary, "Greedy"
    )

    q_ticks = sorted(
        summary["Q"].unique().tolist()
    )

    def _setup_x_axis():
        plt.xticks(
            q_ticks,
            rotation=0,
        )
        if q_ticks:
            pad = max(
                50,
                (max(q_ticks)-min(q_ticks))
                * 0.03
            )
            plt.xlim(
                min(q_ticks)-pad,
                max(q_ticks)+pad,
            )

    # ========================================================
    # SO-only 1: QoS Total
    # ========================================================
    if not so_df.empty:
        plt.figure(figsize=(12, 6))
        plt.plot(
            so_df["Q"],
            so_df["qos_total"],
            marker="o",
        )
        plt.xlabel("Tasks (Q)")
        plt.ylabel("QoS_Tot (%)")
        plt.title(
            "SO QoS Total vs Workload"
        )
        _setup_x_axis()

        y = so_df["qos_total"].to_numpy()
        if len(y) > 0:
            y_min = float(np.min(y))
            y_max = float(np.max(y))
            margin = max(
                2.0,
                (y_max-y_min)*0.15
            )
            plt.ylim(
                max(0.0, y_min-margin),
                min(100.0, y_max+margin),
            )

        plt.grid(True)
        plt.tight_layout()
        plt.savefig(
            fdir/"so_qos_total_vs_q.png",
            dpi=200,
        )
        plt.close()

        # ====================================================
        # SO-only 2: Deadline
        # ====================================================
        plt.figure(figsize=(12, 6))
        plt.plot(
            so_df["Q"],
            so_df[
                "deadline_satisfaction"
            ] * 100.0,
            marker="o",
        )
        plt.xlabel("Tasks (Q)")
        plt.ylabel(
            "Deadline Satisfaction (%)"
        )
        plt.title(
            "SO Deadline Satisfaction vs Workload"
        )
        _setup_x_axis()
        plt.ylim(0, 100)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(
            fdir/"so_deadline_vs_q.png",
            dpi=200,
        )
        plt.close()

        # ====================================================
        # SO-only 3: Task Completion
        # ====================================================
        plt.figure(figsize=(12, 6))
        plt.plot(
            so_df["Q"],
            so_df[
                "completed_task_count"
            ],
            marker="o",
            label="Completed Tasks",
        )
        plt.plot(
            so_df["Q"],
            so_df[
                "expired_task_count"
            ],
            marker="o",
            label="Expired Tasks",
        )
        plt.xlabel("Tasks (Q)")
        plt.ylabel("Tasks")
        plt.title(
            "SO Task Completion vs Workload"
        )
        _setup_x_axis()
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(
            fdir/
            "so_task_completion_vs_q.png",
            dpi=200,
        )
        plt.close()

        # ====================================================
        # SO-only 4: QoS Components
        # ====================================================
        plt.figure(figsize=(13, 7))
        plt.plot(
            so_df["Q"],
            so_df["qos_t"]*100.0,
            marker="o",
            label="QoS_T",
        )
        plt.plot(
            so_df["Q"],
            so_df["qos_j"]*100.0,
            marker="o",
            label="QoS_J",
        )
        plt.plot(
            so_df["Q"],
            so_df["qos_c"]*100.0,
            marker="o",
            label="QoS_C",
        )
        plt.plot(
            so_df["Q"],
            so_df["qos_m"]*100.0,
            marker="o",
            label="QoS_M",
        )
        plt.plot(
            so_df["Q"],
            so_df["qos_total"],
            marker="o",
            label="QoS_Tot",
        )
        plt.xlabel("Tasks (Q)")
        plt.ylabel("QoS (%)")
        plt.title(
            "SO QoS Components and Total vs Workload"
        )
        _setup_x_axis()
        plt.ylim(0, 100)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(
            fdir/"so_qos_all_vs_q.png",
            dpi=200,
        )
        plt.close()

    methods = [
        ("SO", so_df),
        ("GA", ga_df),
        ("Greedy", greedy_df),
    ]

    # ========================================================
    # Comparison 5: QoS Total
    # ========================================================
    plt.figure(figsize=(13, 7))

    all_y = []
    for method_name, df in methods:
        if df.empty:
            continue
        y = df["qos_total"].to_numpy()
        all_y.extend(
            [float(v) for v in y]
        )
        plt.plot(
            df["Q"],
            y,
            marker="o",
            linewidth=2,
            label=method_name,
        )

    plt.xlabel("Tasks (Q)")
    plt.ylabel("QoS_Tot (%)")
    plt.title(
        "QoS Total Comparison Across Methods"
    )
    _setup_x_axis()

    # 放大 QoS 差異：
    # 不再固定 0~100，而是依資料自動縮放 Y 範圍。
    if all_y:
        y_min = min(all_y)
        y_max = max(all_y)
        margin = max(
            2.0,
            (y_max-y_min)*0.15
        )
        plt.ylim(
            max(0.0, y_min-margin),
            min(100.0, y_max+margin),
        )

    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        fdir/"compare_qos_total_vs_q.png",
        dpi=220,
    )
    plt.close()

    # ========================================================
    # Comparison 6: Deadline Satisfaction
    # ========================================================
    plt.figure(figsize=(13, 7))
    for method_name, df in methods:
        if df.empty:
            continue
        plt.plot(
            df["Q"],
            df[
                "deadline_satisfaction"
            ]*100.0,
            marker="o",
            linewidth=2,
            label=method_name,
        )
    plt.xlabel("Tasks (Q)")
    plt.ylabel(
        "Deadline Satisfaction (%)"
    )
    plt.title(
        "Deadline Satisfaction Comparison Across Methods"
    )
    _setup_x_axis()
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        fdir/"compare_deadline_vs_q.png",
        dpi=220,
    )
    plt.close()

    # ========================================================
    # Comparison 7: Completed Tasks
    # ========================================================
    plt.figure(figsize=(13, 7))
    for method_name, df in methods:
        if df.empty:
            continue
        plt.plot(
            df["Q"],
            df[
                "completed_task_count"
            ],
            marker="o",
            linewidth=2,
            label=method_name,
        )
    plt.xlabel("Tasks (Q)")
    plt.ylabel("Completed Tasks")
    plt.title(
        "Task Completion Comparison Across Methods"
    )
    _setup_x_axis()
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        fdir/
        "compare_task_completion_vs_q.png",
        dpi=220,
    )
    plt.close()

    # ========================================================
    # Comparison 8: QoS components
    # ========================================================
    plt.figure(figsize=(15, 8))

    for method_name, df in methods:
        if df.empty:
            continue

        plt.plot(
            df["Q"],
            df["qos_t"]*100.0,
            marker="o",
            label=f"{method_name} QoS_T",
        )
        plt.plot(
            df["Q"],
            df["qos_j"]*100.0,
            marker="o",
            label=f"{method_name} QoS_J",
        )
        plt.plot(
            df["Q"],
            df["qos_c"]*100.0,
            marker="o",
            label=f"{method_name} QoS_C",
        )
        plt.plot(
            df["Q"],
            df["qos_m"]*100.0,
            marker="o",
            label=f"{method_name} QoS_M",
        )

    plt.xlabel("Tasks (Q)")
    plt.ylabel("QoS (%)")
    plt.title(
        "QoS Components Comparison Across Methods"
    )
    _setup_x_axis()
    plt.ylim(0, 100)
    plt.legend(
        ncol=2,
        fontsize=9,
    )
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        fdir/
        "compare_qos_components_vs_q.png",
        dpi=220,
    )
    plt.close()



def build_node_comparison(
    node_cases,
    project_root: Path,
):
    """
    依 config.node_cases 動態彙整不同 Node 數量的 summary。

    例如：
        node_cases = (10, 20, 30)

    會讀取：
        results/N_10/summary_by_method.csv
        results/N_20/summary_by_method.csv
        results/N_30/summary_by_method.csv

    並輸出：
        results/node_comparison/node_comparison_summary.csv
        results/node_comparison/figures/*.png

    若只有一個 Node case，例如 (10,)，
    則仍輸出 comparison CSV，但不產生跨 Node 比較圖。
    """
    node_cases = [
        int(n) for n in node_cases
    ]

    comparison_dir = (
        project_root
        / "results"
        / "node_comparison"
    )
    figure_dir = (
        comparison_dir
        / "figures"
    )

    comparison_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    figure_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    frames = []

    for node_count in node_cases:
        summary_path = (
            project_root
            / "results"
            / f"N_{node_count}"
            / "summary_by_method.csv"
        )

        if not summary_path.exists():
            raise FileNotFoundError(
                f"Missing Node summary: "
                f"{summary_path}"
            )

        df = pd.read_csv(summary_path)

        # 強制使用目前 node case，
        # 避免 CSV 中 number_of_nodes 欄位型態或平均造成混淆。
        df["number_of_nodes"] = node_count

        frames.append(df)

    if not frames:
        return None

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    combined = combined.sort_values(
        [
            "number_of_nodes",
            "method",
            "Q",
        ]
    ).reset_index(drop=True)

    combined.to_csv(
        comparison_dir
        / "node_comparison_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 單一 N 沒有跨 Node 比較的意義。
    if len(node_cases) < 2:
        print(
            "[Node Comparison] "
            "Only one node case configured; "
            "comparison CSV saved, plots skipped."
        )
        return combined

    q_ticks = sorted(
        combined["Q"].unique().tolist()
    )

    methods = [
        m for m in ("SO", "GA", "Greedy")
        if m in combined["method"].unique()
    ]

    def _setup_x_axis():
        plt.xticks(q_ticks)

        if q_ticks:
            span = max(q_ticks) - min(q_ticks)
            pad = max(
                10.0,
                span * 0.03,
            )
            plt.xlim(
                min(q_ticks) - pad,
                max(q_ticks) + pad,
            )

    def _plot_metric(
        column: str,
        ylabel: str,
        title: str,
        filename: str,
        scale: float = 1.0,
        fixed_ylim=None,
        zoom_y: bool = False,
    ):
        plt.figure(
            figsize=(15, 8)
        )

        all_y = []

        for method_name in methods:
            for node_count in node_cases:
                df = combined[
                    (
                        combined["method"]
                        == method_name
                    )
                    &
                    (
                        combined[
                            "number_of_nodes"
                        ]
                        == node_count
                    )
                ].sort_values("Q")

                if df.empty:
                    continue

                y = (
                    df[column]
                    .astype(float)
                    .to_numpy()
                    * scale
                )

                all_y.extend(
                    [float(v) for v in y]
                )

                plt.plot(
                    df["Q"],
                    y,
                    marker="o",
                    linewidth=2,
                    label=(
                        f"{method_name} "
                        f"(N={node_count})"
                    ),
                )

        plt.xlabel("Tasks (Q)")
        plt.ylabel(ylabel)
        plt.title(title)
        _setup_x_axis()

        if fixed_ylim is not None:
            plt.ylim(*fixed_ylim)
        elif zoom_y and all_y:
            y_min = min(all_y)
            y_max = max(all_y)
            margin = max(
                1.0,
                (y_max - y_min) * 0.15,
            )
            plt.ylim(
                y_min - margin,
                y_max + margin,
            )

        plt.legend(
            ncol=max(
                1,
                min(3, len(node_cases)),
            ),
            fontsize=9,
        )
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(
            figure_dir / filename,
            dpi=220,
        )
        plt.close()

    # 1. QoS Total
    _plot_metric(
        column="qos_total",
        ylabel="QoS_Tot (%)",
        title=(
            "QoS Total Comparison "
            "Across Node Counts"
        ),
        filename=(
            "node_compare_qos_total_vs_q.png"
        ),
        zoom_y=True,
    )

    # 2. Deadline Satisfaction
    _plot_metric(
        column="deadline_satisfaction",
        ylabel="Deadline Satisfaction (%)",
        title=(
            "Deadline Satisfaction "
            "Across Node Counts"
        ),
        filename=(
            "node_compare_deadline_vs_q.png"
        ),
        scale=100.0,
        fixed_ylim=(0, 100),
    )

    # 3. Completed Tasks
    _plot_metric(
        column="completed_task_count",
        ylabel="Completed Tasks",
        title=(
            "Completed Tasks "
            "Across Node Counts"
        ),
        filename=(
            "node_compare_completed_tasks_vs_q.png"
        ),
    )

    # 4-7. QoS components，分開畫避免所有線擠在同一張圖。
    for column, label in (
        ("qos_t", "QoS_T"),
        ("qos_j", "QoS_J"),
        ("qos_c", "QoS_C"),
        ("qos_m", "QoS_M"),
    ):
        _plot_metric(
            column=column,
            ylabel=f"{label} (%)",
            title=(
                f"{label} Comparison "
                f"Across Node Counts"
            ),
            filename=(
                f"node_compare_"
                f"{column}_vs_q.png"
            ),
            scale=100.0,
            fixed_ylim=(0, 100),
        )

    print(
        "[Node Comparison] "
        f"Generated comparison for "
        f"N={node_cases}"
    )

    return combined



def plot_so_ga_convergence_grid(
    node_cases,
    q_cases,
    project_root: Path,
):
    """
    產生跨全部 Node counts × Q cases 的 SO/GA 平均最佳收斂總覽圖。

    每一列：一個 Node case
    每一欄：一個 Q
    每個 subplot：
        SO mean best convergence
        GA mean best convergence

    曲線直接讀取各 N case 已生成的：
        convergence/
        so_Q_<q>_mean_convergence_all_runs.csv
        ga_Q_<q>_mean_convergence_all_runs.csv

    不重新計算 fitness。
    """
    node_cases = [
        int(n) for n in node_cases
    ]
    q_cases = [
        int(q) for q in q_cases
    ]

    if not node_cases or not q_cases:
        return None

    out_dir = (
        project_root
        / "results"
        / "node_comparison"
    )
    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    nrows = len(node_cases)
    ncols = len(q_cases)

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(
            max(4.2*ncols, 8),
            max(3.2*nrows, 4.8),
        ),
        squeeze=False,
    )

    any_curve = False

    for r, n in enumerate(node_cases):
        result_dir = (
            project_root
            / "results"
            / f"N_{n}"
            / "convergence"
        )

        for c, q in enumerate(q_cases):
            ax = axes[r][c]

            so_path = (
                result_dir
                / f"so_Q_{q}_mean_convergence_all_runs.csv"
            )
            ga_path = (
                result_dir
                / f"ga_Q_{q}_mean_convergence_all_runs.csv"
            )

            if so_path.exists():
                so_df = pd.read_csv(so_path)
                if (
                    "optimizer_iteration" in so_df.columns
                    and
                    "mean_best_optimization_score"
                    in so_df.columns
                    and
                    not so_df.empty
                ):
                    ax.plot(
                        so_df[
                            "optimizer_iteration"
                        ],
                        so_df[
                            "mean_best_optimization_score"
                        ],
                        linewidth=1.8,
                        label="SO",
                    )
                    any_curve = True

            if ga_path.exists():
                ga_df = pd.read_csv(ga_path)
                if (
                    "optimizer_iteration" in ga_df.columns
                    and
                    "mean_best_optimization_score"
                    in ga_df.columns
                    and
                    not ga_df.empty
                ):
                    ax.plot(
                        ga_df[
                            "optimizer_iteration"
                        ],
                        ga_df[
                            "mean_best_optimization_score"
                        ],
                        linewidth=1.8,
                        label="GA",
                    )
                    any_curve = True

            ax.set_title(
                f"N={n}, Q={q}",
                fontsize=10,
            )
            ax.set_xlabel(
                "Iteration / Generation",
                fontsize=8,
            )
            ax.set_ylabel(
                "Mean Best Optimization Score",
                fontsize=8,
            )
            ax.grid(
                True,
                alpha=0.35,
            )
            ax.tick_params(
                labelsize=8,
            )

            handles, labels = (
                ax.get_legend_handles_labels()
            )
            if handles:
                ax.legend(
                    fontsize=8,
                )

    fig.suptitle(
        "SO vs GA: Mean Best Optimization Score "
        "by Iteration / Generation",
        fontsize=15,
        y=0.995,
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.975)
    )

    out_path = (
        out_dir
        / "compare_so_ga_mean_best_convergence_grid.png"
    )

    if any_curve:
        fig.savefig(
            out_path,
            dpi=220,
        )
    plt.close(fig)

    return (
        out_path
        if any_curve
        else None
    )
