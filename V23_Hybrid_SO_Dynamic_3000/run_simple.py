"""V23 hybrid experiment: dynamic SO vs offline GA and Greedy, 13 Q x 4 N x 10 runs.

Each Run draws ONE independent random task sequence (up to max Q).
Q=250 uses its first 250 tasks, Q=2500 the first 2500, and so on.
All methods and N use the same prefix. Resume is safe per run.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import statistics
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from config import ExperimentConfig
from workload import generate_random_mix_tasks, seed_for_run
from single_batch_simulator import simulate_single_batch
from dynamic_simulator import simulate_dynamic_scheduler

ROOT = Path(__file__).resolve().parent
METHODS = ("SO", "GA", "Greedy")
ENGINE_FILES = (
    "config.py", "workload.py", "models.py", "decoder.py", "repair.py",
    "resource_qos.py", "fitness.py", "fast_fitness.py", "single_batch_simulator.py",
    "dynamic_simulator.py", "dp_selector.py", "convergence.py", "run_simple.py", "plot_simple.py",
    "algorithms/so.py", "algorithms/ga.py", "algorithms/greedy.py",
)
METRICS = (
    "qos_total", "qos_t", "qos_j", "qos_c", "qos_m",
    "deadline_satisfaction", "completed_task_count", "expired_task_count",
    "unfinished_task_count", "deadline_success_count", "mean_response_time",
    "mean_scheduling_delay", "mean_cpu_utilization", "mean_memory_utilization",
    "max_cpu_util_observed", "max_memory_util_observed", "makespan",
    "scheduling_epoch_count", "total_repair_count", "optimizer_window_calls_at_t0", "offline_fallback_count",
)
FIELDS = ("N", "Q", "run_id", "method", "scheduler_engine", "workload_seed", "workload_sha256",
          "convergence_epoch_count", "convergence_iteration_count", *METRICS)


def engine_hash() -> str:
    h = hashlib.sha256()
    for relative in ENGINE_FILES:
        h.update(relative.encode())
        h.update((ROOT / relative).read_bytes())
    return h.hexdigest()


def task_hash(tasks) -> str:
    h = hashlib.sha256()
    for t in tasks:
        h.update(json.dumps((t.task_id, t.task_type, t.cpu_request,
            t.memory_request_mb, t.service_time_s, t.deadline_s,
            t.arrival_time_s), separators=(',', ':'), ensure_ascii=False).encode())
    return h.hexdigest()


def atomic_json(path: Path, value: Any):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def save_workload(path: Path, tasks, workload_seed: int, fingerprint: str):
    """Archive an exact prefix of each run master list for a given Q."""
    if path.exists():
        return
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("task_id", "task_type", "cpu_request", "memory_request_mb",
                         "service_time_s", "deadline_s", "arrival_time_s", "workload_seed", "workload_sha256"))
        for t in tasks:
            writer.writerow((t.task_id, t.task_type, t.cpu_request, t.memory_request_mb,
                            t.service_time_s, t.deadline_s, t.arrival_time_s, workload_seed, fingerprint))
    os.replace(tmp,path)


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def refresh_summary(result_dir: Path, qs, ns, runs, methods):
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((result_dir / "runs").glob("*.json"))]
    if rows:
        write_csv(result_dir / "all_runs.csv", rows, FIELDS)
    grouped: dict[tuple, list] = {}
    for r in rows:
        grouped.setdefault((int(r["N"]), int(r["Q"]), r["method"]), []).append(r)
    summaries = []
    for (n, q, method), group in sorted(grouped.items()):
        record = {"N":n, "Q":q, "method":method, "observed_runs":len(group)}
        for field in METRICS:
            data = [float(x[field]) for x in group]
            record[field+"_mean"] = statistics.mean(data)
            record[field+"_std"] = statistics.stdev(data) if len(data)>1 else 0.0
        summaries.append(record)
    if summaries:
        summary_fields = ("N", "Q", "method", "observed_runs", *(f"{k}{s}" for k in METRICS for s in ("_mean", "_std")))
        write_csv(result_dir / "summary.csv", summaries, summary_fields)
    expected = {(n,q,r,m) for n in ns for q in qs for r in range(1,runs+1) for m in methods}
    seen = {(int(r['N']),int(r['Q']),int(r['run_id']),r['method']) for r in rows}
    atomic_json(result_dir / "run_status.json", {
        "complete": seen == expected, "completed":len(seen & expected),
        "expected":len(expected), "missing":len(expected - seen),
    })
    return len(seen & expected),len(expected)


def run_one_job(payload):
    """Top-level function for Windows-safe multiprocessing; outputs are atomic."""
    q,rid,n,method,workload,cfg,fingerprint,workload_seed,output = payload
    sim_cfg = replace(cfg,number_of_nodes=n,so_use_dp=False)
    seed_offset = {"SO":400000,"GA":500000,"Greedy":600000}[method]
    if method == "SO":
        metrics = simulate_dynamic_scheduler(
            workload, sim_cfg, optimizer_seed=seed_offset+rid, method="so"
        )
        engine = "dynamic_timeslot_so"
    else:
        metrics = simulate_single_batch(
            workload, sim_cfg, optimizer_seed=seed_offset+rid, method=method.lower()
        )
        engine = "offline_single_batch"
    convergence = metrics.pop("convergence_summary", None)
    epoch_count = int(convergence.get("epoch_count", 0)) if convergence else 0
    iteration_count = int(convergence.get("iteration_count", 0)) if convergence else 0
    if method in ("SO", "GA"):
        expected_iterations = (sim_cfg.so_max_iterations if method == "SO" else sim_cfg.ga_max_generations)
        if not convergence or epoch_count == 0 or iteration_count != expected_iterations:
            raise AssertionError(f"Missing or wrong convergence history for {method}: {iteration_count}")
        import gzip
        curve_path = Path(output).parent.parent / "convergence" / (Path(output).stem + ".json.gz")
        curve_path.parent.mkdir(exist_ok=True)
        temp_curve = curve_path.with_name(curve_path.name + ".tmp")
        with gzip.open(temp_curve, "wt", encoding="utf-8") as handle:
            json.dump({"N":n,"Q":q,"run_id":rid,"method":method,
                       "scheduler_engine":engine,"workload_sha256":fingerprint,
                       **convergence}, handle, separators=(",",":"))
        os.replace(temp_curve, curve_path)
    record = {"N":n,"Q":q,"run_id":rid,"method":method,
              "scheduler_engine":engine,"workload_seed":workload_seed,"workload_sha256":fingerprint,
              "convergence_epoch_count":epoch_count, "convergence_iteration_count":iteration_count}
    record.update({key:metrics[key] for key in METRICS})
    atomic_json(Path(output),record)
    return q,rid,n,method


def run_experiment(args):
    cfg = ExperimentConfig()
    if args.lite and args.quick:
        raise ValueError("Choose either --lite or --quick, not both")
    if args.lite:
        # Pilot only: lower optimization budget, same Q/N/R and task generation.
        cfg = replace(cfg,so_population_size=8,so_max_iterations=8,
            ga_population_size=8,ga_max_generations=8)
    if args.quick:
        cfg = replace(cfg,so_population_size=4,so_max_iterations=2,
            ga_population_size=4,ga_max_generations=2,
            fifo_window_size=8,max_simulation_time_s=180.0)
        qs = (24,)
        ns = (10,)
        runs = 1
        methods = METHODS
    else:
        qs = tuple(args.qs) if args.qs else tuple(cfg.q_cases)
        ns = tuple(args.nodes) if args.nodes else tuple(cfg.node_cases)
        runs = args.runs if args.runs is not None else cfg.runs_per_case
        methods = tuple(args.methods) if args.methods else METHODS
    if not qs or not ns or runs<=0 or any(q<=0 for q in qs) or any(n<=0 for n in ns):
        raise ValueError('Q/N/runs must be positive and nonempty')
    run_ids = tuple(args.run_ids) if args.run_ids else tuple(range(1,runs+1))
    if any(r<1 or r>runs for r in run_ids) or len(set(run_ids))!=len(run_ids):
        raise ValueError('--run-ids must be unique integers in [1, --runs]')
    workers = int(args.workers) if args.workers else 1
    if workers<1:
        raise ValueError('--workers must be >=1')
    result_name = ('results_quick_hybrid' if args.quick else
                   ('results_lite_hybrid' if args.lite else 'results_formal_hybrid_SO_dynamic_3000_Q13'))
    custom = (args.qs or args.nodes or args.runs is not None or args.methods) and not args.quick
    if custom and not args.result_dir:
        label = hashlib.sha256(repr((qs,ns,runs,methods, bool(args.lite))).encode()).hexdigest()[:10]
        result_name=f'results_custom_hybrid_{label}'
    result_dir = Path(args.result_dir).resolve() if args.result_dir else ROOT/result_name
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "runs").mkdir(exist_ok=True)
    (result_dir / "workloads").mkdir(exist_ok=True)
    (result_dir / "convergence").mkdir(exist_ok=True)
    manifest = {
        "version":"V23_Hybrid_SO_Dynamic_GA_Greedy_Offline_3000", "quick":bool(args.quick), "lite":bool(args.lite),
        "engine_sha256":engine_hash(), "config":asdict(cfg),
        "qs":qs, "nodes":ns, "runs_per_case":runs, "methods":methods,
        "workload_rule":"One master task stream per Run; Q prefixes; paired across algorithms and N",
        "workload_seed_formula":"workload_seed + run_id; neither Q nor N nor method changes task stream",
        "cross_q_nested_prefix":True,
        "scheduler_by_method":{"SO":"dynamic_timeslot_so", "GA":"offline_single_batch", "Greedy":"offline_single_batch"},
        "so_dynamic_notes":"All tasks arrive at t=0; SO reoptimizes FIFO 40-task windows at later time slots. No DP.",
        "ga_offline_notes":"GA optimizes FIFO 40-task windows once each in a t=0 offline plan.",
        "greedy_offline_notes":"Greedy sees all pending tasks at t=0 and prefers fastest nodes; physical <=100%.",
        "population":{"SO":cfg.so_population_size,"GA":cfg.ga_population_size},
        "iterations":{"SO":cfg.so_max_iterations,"GA":cfg.ga_max_generations},
        "time_quality":"Same Eq7/8, Eq9 ideal-service/mean-deadline bound, Eq10 node average * completed/Q in BOTH engines; NOT fixed 14s",
        "resource_qos":"80%-peak per-node time-average; dynamic has 0.5s sampling and offline uses exact occupancy events",
        "comparability_warning":"SO uses repeated dynamic reoptimization, GA and Greedy use a single offline t=0 plan. Differences are policy/engine as well as algorithm. NOT a search-only fair comparison.",
        "convergence":"Actual optimizer best-so-far fitness at iteration 0..3000, averaged across all search epochs/windows per run, not overall QoS",
    }
    manifest_path = result_dir / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old != json.loads(json.dumps(manifest)):
            raise RuntimeError("Results contain different experiment settings or code. Use a new --result-dir.")
    else:
        atomic_json(manifest_path, manifest)
    print(f"Cases={len(qs)*len(ns)*runs}; method-runs={len(qs)*len(ns)*runs*len(methods)}", flush=True)
    # Generate each run master workload once; all Q are exact prefixes.
    # Same master sequences are reused across all N/methods (not mutated by simulator).
    max_q = max(qs)
    master_workloads = {rid: generate_random_mix_tasks(max_q, cfg, rid)
                        for rid in run_ids}
    try:
        for q in qs:
            jobs=[]
            for rid in run_ids:
                # The same seed's exact first Q tasks are reused across N/methods.
                workload=master_workloads[rid][:q]
                fingerprint=task_hash(workload)
                workload_seed=seed_for_run(cfg,rid)
                save_workload(result_dir/'workloads'/f'Q{q}_R{rid:02d}.csv.gz',
                              workload,workload_seed,fingerprint)
                for n in ns:
                    for method in methods:
                        output=result_dir/'runs'/f'N{n}_Q{q}_R{rid:02d}_{method}.json'
                        curve = result_dir/'convergence'/(output.stem+'.json.gz')
                        if output.exists():
                            old=json.loads(output.read_text(encoding='utf-8'))
                            if old.get('workload_sha256')!=fingerprint:
                                raise RuntimeError(f'Workload hash mismatch in {output}')
                            if method=='Greedy' or curve.exists():
                                continue
                            print(f'Convergence is missing for {output.name}; rerunning this job', flush=True)
                        jobs.append((q,rid,n,method,workload,cfg,fingerprint,workload_seed,str(output)))
            print(f'Q={q}: remaining {len(jobs)} jobs, parallel workers={workers}',flush=True)
            if workers==1:
                for payload in jobs:
                    _,rid,n,method=run_one_job(payload)
                    print(f'Finished Q={q} N={n} Run={rid:02d} {method}',flush=True)
            else:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    futures=[pool.submit(run_one_job,payload) for payload in jobs]
                    for done_future in as_completed(futures):
                        _,rid,n,method=done_future.result()
                        print(f'Finished Q={q} N={n} Run={rid:02d} {method}',flush=True)
            done,total = refresh_summary(result_dir,qs,ns,runs,methods)
            print(f"Q={q} saved CSV and summary; progress {done}/{total}",flush=True)
    finally:
        done,total = refresh_summary(result_dir,qs,ns,runs,methods)
        print(f"Progress {done}/{total}; result directory: {result_dir}",flush=True)
        # 自動繪圖：無論全數完成或是中斷時已有部分 results，皆輸出可用圖表。
        if (result_dir / "all_runs.csv").exists():
            try:
                from plot_simple import plot
                plot(result_dir)
            except Exception as exc:
                print(f"[PLOT WARNING] {exc}; retry: python plot_simple.py --result-dir {result_dir}",flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="Tiny smoke test (2 iterations), NOT formal 3000")
    ap.add_argument("--lite", action="store_true", help="Reduced-budget development test, NOT formal 3000 iterations")
    ap.add_argument("--qs", nargs="+", type=int, help="Override Q cases")
    ap.add_argument("--nodes", nargs="+", type=int, help="Override N cases")
    ap.add_argument("--runs", type=int, help="Override runs per N/Q")
    ap.add_argument("--methods", nargs="+", choices=METHODS)
    ap.add_argument("--result-dir", type=str, help="New result folder for an override")
    ap.add_argument("--run-ids", nargs="+", type=int, help="Execute only these Run IDs; manifest still expects full --runs")
    ap.add_argument("--workers", type=int, default=1, help="Process workers for concurrent runs (Windows-safe)")
    run_experiment(ap.parse_args())
