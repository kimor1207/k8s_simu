"""V23 result visualizer (no simulation needed).

Examples:
  python plot_simple.py                 # reads results_formal_single_batch/all_runs.csv or summary.csv
  python plot_simple.py --csv results_nested_seed/all_runs.csv
  python plot_simple.py --csv /path/to/all_runs.csv --result-dir results

Produces separate academic PNG figures, a figure index, and summary statistics.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator

ROOT = Path(__file__).resolve().parent
METHODS = ('SO', 'GA', 'Greedy')

# All rate values are 0-1 in all_runs.csv, except qos_total (already 0-100).
METRICS = {
    'qos_total': ('Overall Quality of Service', 'QoS (%)', 1),
    'completed_task_count': ('Completed Tasks', 'Tasks', 1),
    'completed_rate': ('Task Completion Rate', 'Completed tasks (%)', 100),
    'deadline_satisfaction': ('Deadline Satisfaction Rate', 'Deadline satisfaction (%)', 100),
    'expired_task_count': ('Expired Tasks', 'Tasks', 1),
    'qos_t': ('Time Quality', 'QoS_T (%)', 100),
    'qos_c': ('CPU Resource Quality', 'QoS_C (%)', 100),
    'qos_m': ('Memory Resource Quality', 'QoS_M (%)', 100),
    'mean_response_time': ('Mean Response Time', 'Seconds', 1),
    'mean_scheduling_delay': ('Mean Scheduling Delay', 'Seconds', 1),
    'mean_cpu_utilization': ('Mean CPU Utilization', 'CPU utilization (%)', 100),
    'mean_memory_utilization': ('Mean Memory Utilization', 'Memory utilization (%)', 100),
}
CROSS_N_METRICS = ('qos_total', 'completed_rate', 'deadline_satisfaction',
                   'qos_t', 'qos_c', 'qos_m', 'mean_response_time')


def setup_font():
    # English labels only; no operating-system CJK font dependency.
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['figure.dpi'] = 130
    plt.rcParams['savefig.dpi'] = 190


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f'CSV contains no data: {path}')
    return rows


def summarize_raw(rows):
    required = {'N', 'Q', 'run_id', 'method'}
    if not required.issubset(rows[0]):
        raise ValueError(f'all_runs.csv needs columns: {required}')
    grouped = defaultdict(list)
    for r in rows:
        item = dict(r)
        item['completed_rate'] = float(item['completed_task_count']) / max(int(item['Q']), 1)
        grouped[(int(item['N']), int(item['Q']), item['method'])].append(item)
    summary = []
    for (n, q, method), vals in sorted(grouped.items()):
        out = {'N': n, 'Q': q, 'method': method, 'observed_runs':len(vals)}
        for field in METRICS:
            nums = [float(v[field]) for v in vals]
            out[f'{field}_mean'] = statistics.mean(nums)
            out[f'{field}_std'] = statistics.stdev(nums) if len(nums) > 1 else 0.0
        summary.append(out)
    return summary


def normalize_summary(rows):
    out = []
    for r in rows:
        item = dict(r)
        item['N'] = int(r['N']); item['Q'] = int(r['Q'])
        # Legacy summary may not include completed_rate.
        if 'completed_rate_mean' not in item:
            item['completed_rate_mean'] = float(item['completed_task_count_mean']) / max(int(item['Q']),1)
            item['completed_rate_std'] = float(item.get('completed_task_count_std',0)) / max(int(item['Q']),1)
        out.append(item)
    return out


def save_summary(path, data):
    if not data:
        return
    cols = list(data[0].keys())
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=cols)
        w.writeheader();w.writerows(data)


def plot_series(summary, metric, unit, title, grouped_by, group, series_key, series_values, qs, out):
    fig, ax = plt.subplots(figsize=(12.5, 6.3))
    xs = qs  # numerical Q axis, not artificially equally spaced labels
    drew = False
    for val in series_values:
        sub = {int(r['Q']):r for r in summary if r[grouped_by] == group and r[series_key] == val}
        x = [q for q in qs if q in sub]
        if not x:
            continue
        yy = [float(sub[q][f'{metric}_mean']) * METRICS[metric][2] for q in x]
        std = [float(sub[q].get(f'{metric}_std',0.0)) * METRICS[metric][2] for q in x]
        line, = ax.plot(x, yy, marker='o', ms=3.5, lw=1.9, label=f'{series_key}={val}' if series_key=='N' else str(val))
        ax.fill_between(x, [max(0,y-s) for y,s in zip(yy,std)], [y+s for y,s in zip(yy,std)],
                        color=line.get_color(), alpha=0.10)
        drew = True
    if not drew:
        plt.close(fig)
        return False
    ax.set_title(title, fontweight='bold', pad=15)
    ax.set_xlabel('Number of Tasks (Q)',labelpad=9)
    ax.set_ylabel(unit)
    visible = [q for i,q in enumerate(xs) if i % 2 == 0 or i == len(xs)-1]
    ax.set_xticks(visible, [str(q) for q in visible])
    ax.tick_params(axis='x',labelrotation=20)
    if any(k in metric for k in ('qos','_rate','deadline_satisfaction','utilization')):
        ax.set_ylim(bottom=0)
        if metric != 'qos_t':
            ax.set_ylim(top=max(100,ax.get_ylim()[1]))
    else:
        ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.grid(axis='y',alpha=.28)
    ax.legend(frameon=False, loc='best', ncol=len(series_values) if len(series_values) <=4 else 2)
    fig.text(.015, .015,'Mean across available runs; shaded band: ±1 SD. Lines only connect measured Q values.',fontsize=8,alpha=.75)
    fig.tight_layout(rect=(0,.035,1,1))
    fig.savefig(out,facecolor='white')
    plt.close(fig)
    return True


def plot_convergence(result_dir: Path):
    """Real convergence (not interpolated): one chart per (N, Q, SO/GA).

    Each experiment stores its epoch-average best-so-far candidate fitness.
    Curves show the mean of these per-run averages over available runs.
    """
    import numpy as np
    root = Path(result_dir)/'convergence'
    if not root.is_dir():
        return []
    groups = defaultdict(list)
    for path in sorted(root.glob('*.json.gz')):
        with gzip.open(path,'rt',encoding='utf-8') as handle:
            obj=json.load(handle)
        if obj.get('method') not in ('SO','GA'):
            continue
        y=np.asarray(obj.get('mean_over_epochs',[]),dtype=float)
        if len(y) < 2 or not np.all(np.isfinite(y)):
            continue
        groups[(int(obj['N']),int(obj['Q']),obj['method'])].append((int(obj['run_id']),y,int(obj['epoch_count'])))
    if not groups:
        return []
    output = Path(result_dir)/'figures'/'convergence'
    output.mkdir(parents=True,exist_ok=True)
    written=[]
    for (n,q,method),records in sorted(groups.items()):
        lengths={len(v) for _,v,_ in records}
        if len(lengths)!=1:
            raise ValueError(f'Mixed iteration counts for N={n} Q={q} {method}: {sorted(lengths)}')
        records.sort()
        curves=np.vstack([v for _,v,_ in records])
        x=np.arange(curves.shape[1])  # 0=population initialization
        mean=np.mean(curves,axis=0)
        std=np.std(curves,axis=0,ddof=1) if len(records)>1 else np.zeros_like(mean)
        fig,ax=plt.subplots(figsize=(11,5.8))
        for run_id,y,epochs in records:
            ax.plot(x,y,lw=0.6,alpha=0.18,label='_nolegend_')
        ax.plot(x,mean,lw=2,label=f'Mean of {len(records)} run(s)')
        if len(records)>1:
            ax.fill_between(x,mean-std,mean+std,alpha=0.12,label='±1 SD across runs')
        ax.set_title(f'{method} Convergence | N={n}, Q={q}',fontweight='bold')
        ax.set_xlabel('Optimization Iteration (0 = initial population)')
        ax.set_ylabel('Best-so-far Candidate Fitness')
        ax.grid(alpha=.25)
        ax.legend(frameon=False,loc='best')
        total_epochs=sum(x[2] for x in records)
        fig.text(.015,.018,f'Each run is averaged over its optimizer windows/epochs; total optimizer calls={total_epochs}. '
                 f'Candidate fitness is NOT final QoS.',fontsize=8,alpha=.85)
        fig.tight_layout(rect=(0,.05,1,1))
        name=f'{method}_N{n:02d}_Q{q:05d}_convergence.png'
        fig.savefig(output/name,facecolor='white')
        plt.close(fig)
        written.append(f'convergence/{name}')
    return written


def plot(result_dir:Path, csv_path:Path | None=None):
    result_dir=Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    candidates = ([Path(csv_path)] if csv_path else [result_dir/'all_runs.csv', result_dir/'summary.csv'])
    file = next((x for x in candidates if x.exists()),None)
    if file is None:
        raise FileNotFoundError('Cannot find all_runs.csv or summary.csv. Try: python plot_simple.py --csv /path/to/all_runs.csv')
    rows = read_csv(file)
    if 'run_id' in rows[0]:
        summary = summarize_raw(rows)
        save_summary(result_dir/'summary_for_figures.csv',summary)
    elif 'qos_total_mean' in rows[0]:
        summary = normalize_summary(rows)
    else:
        raise ValueError('CSV should have run_id (all_runs.csv) or qos_total_mean (summary.csv).')
    setup_font()
    nodes = sorted({int(r['N']) for r in summary})
    qs=sorted({int(r['Q']) for r in summary})
    methods = [m for m in METHODS if m in {r['method'] for r in summary}]
    figures=result_dir/'figures'
    figures.mkdir(exist_ok=True)
    written=[]
    for n in nodes:
        for metric,(title,unit,_) in METRICS.items():
            dest=figures/f'N{n:02d}_{metric}_vs_Q.png'
            ok=plot_series(summary,metric,unit,f'N={n} | {title}: SO / GA / Greedy',
                           'N',n,'method',methods,qs,dest)
            if ok: written.append(dest.name)
    for method in methods:
        for metric in CROSS_N_METRICS:
            title,unit,_ = METRICS[metric]
            dest=figures/f'{method}_{metric}_by_N.png'
            ok=plot_series(summary,metric,unit,f'{method} | {title}: different node counts',
                           'method',method,'N',nodes,qs,dest)
            if ok: written.append(dest.name)
    # Dedicated summary and disclosure of unequal policies/engines.
    lines = [f'Source: {file.name}',f'Rows: {len(rows)} | N: {nodes} | Q: {qs}',
             f'Methods: {methods}',f'Performance figures: {len(written)}','',
             'Performance plots show mean ±1 standard deviation across available independent runs.',
             'SO uses repeated dynamic time-slot optimization. GA and Greedy use one offline t=0 plan.',
             'Greedy sees all tasks at t=0 and uses physical capacity. SO/GA use pre-80 admission.',
             'Therefore comparisons are between different scheduling policies, not isolated optimizer merits.',
             'Convergence curves use actual best-so-far candidate fitness, not final QoS.', '',
             'Performance plots:',*written]
    (figures/'FIGURE_INDEX.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    conv_written = plot_convergence(result_dir)
    if conv_written:
        with (figures/'FIGURE_INDEX.txt').open('a',encoding='utf-8') as handle:
            handle.write('\nConvergence plots:\n'+'\n'.join(conv_written)+'\n')
    print(f'Created {len(written)} performance and {len(conv_written)} convergence plots in {figures}')
    return written + conv_written

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv',type=Path,default=None,help='Path to existing all_runs.csv or summary.csv')
    ap.add_argument('--result-dir',type=Path,default=ROOT/'results_formal_hybrid_SO_dynamic_3000')
    args=ap.parse_args()
    plot(args.result_dir,args.csv)
