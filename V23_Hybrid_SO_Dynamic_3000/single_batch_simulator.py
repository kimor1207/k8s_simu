"""V23 OFFLINE SINGLE-BATCH experiment engine.

All jobs arrive at t=0. The ENTIRE assignment/start/finish plan is constructed
once, at t=0. There is no dynamic scheduling callback and no task reassignment
at execution time. Predicted resource-release events are used only to find
feasible future reservations while constructing that single plan.

SO/GA preserve V23's 40-task optimization window (optimized once per window).
Greedy scans all Q tasks, never a 40-task candidate window.

Time quality: Eq.7 response = finish-arrival; Eq.8 node mean response;
Eq.9 operationalization: 1-(mean response - ideal zero-wait mean service)/
(mean relative task deadline - ideal zero-wait mean service), clipped to [0,1];
Eq.10 mean across nodes times completed/Q. The source thesis Eq.9 uses
undefined T^DT / T^min / T^max and inconsistent condition; this explicit
choice must be validated before final dissertation wording.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import heapq
import math
from typing import Sequence

import numpy as np

from config import ExperimentConfig, get_fixed_node_configs
from models import Node, NodeState, Task
from repair import quantized_service_time
from resource_qos import utilization_quality
from convergence import ConvergenceAccumulator
from algorithms.so import ScoreMatrixSnakeOptimizer
from algorithms.ga import SimpleGeneticScoreOptimizer

EPS = 1e-10


def clamp(x: float) -> float:
    return min(1., max(0., float(x)))


def nodes_for_config(config: ExperimentConfig) -> list[NodeState]:
    items = []
    for c in get_fixed_node_configs(config.number_of_nodes):
        node = Node(c.node_id,c.cpu_cores,c.memory_mb,c.speed_factor,
                    c.initial_cpu_util,c.initial_memory_util)
        items.append(NodeState(node,node.cpu_cores*node.initial_cpu_util,
                               node.memory_mb*node.initial_memory_util))
    return items


class ReservationNode:
    """Builds a nondecreasing-start-time queue using physical CPU/MEM slots.

    CPU/MEM are multi-resource, not one-task-at-a-time. Multiple jobs may share
    one node when the simultaneous total fits. No task starts before its earlier
    planned jobs on the same node, but jobs may overlap.
    """
    def __init__(self, state: NodeState, config: ExperimentConfig):
        self.state = state
        self.config = config
        self.active: list[tuple[float, int, float, float]] = []
        self.cpu = float(state.used_cpu)
        self.mem = float(state.used_memory_mb)
        self.at = 0.
        self._counter = 0

    def _prospective(self, task: Task, physical_only: bool, commit: bool):
        node = self.state.node
        if task.cpu_request > node.cpu_cores + EPS or task.memory_request_mb > node.memory_mb + EPS:
            return None
        active = list(self.active)
        if not commit:
            heapq.heapify(active)
        cpu,mem = self.cpu,self.mem
        t = self.at
        def can_start():
            if cpu + task.cpu_request > node.cpu_cores + EPS or mem + task.memory_request_mb > node.memory_mb + EPS:
                return False
            if not physical_only and (cpu > self.config.cpu_util_upper_bound*node.cpu_cores+EPS or
                                      mem > self.config.memory_util_upper_bound*node.memory_mb+EPS):
                return False
            return True
        while not can_start():
            if not active:
                return None
            t = max(t,active[0][0])
            while active and active[0][0] <= t + EPS:
                _,_,old_cpu,old_mem = heapq.heappop(active)
                cpu -= old_cpu
                mem -= old_mem
            if t > self.config.max_simulation_time_s + EPS:
                return None
        if t >= task.deadline_s - 1e-12:
            return None
        service = quantized_service_time(task,self.state,self.config)
        finish = t + service
        if finish > self.config.max_simulation_time_s + EPS:
            return None
        if commit:
            self.active = active
            self.cpu = cpu + task.cpu_request
            self.mem = mem + task.memory_request_mb
            self.at = t
            self._counter += 1
            heapq.heappush(self.active,(finish,self._counter,task.cpu_request,task.memory_request_mb))
        return float(t),float(finish)

    def peek(self,task: Task,physical_only:bool):
        return self._prospective(task,physical_only,False)

    def reserve(self,task: Task,physical_only:bool):
        return self._prospective(task,physical_only,True)


def time_quality(node_completed:list[Task],ns:NodeState,config:ExperimentConfig):
    """Operational parameterization of thesis Eq.(9), NOT its unverified constants."""
    if not node_completed:
        return 0.,0.,0.,0.
    t_bar = float(np.mean([t.finish_time_s-t.arrival_time_s for t in node_completed]))
    ideal = float(np.mean([quantized_service_time(t,ns,config) for t in node_completed]))
    deadline = float(np.mean([t.deadline_s-t.arrival_time_s for t in node_completed]))
    if deadline <= ideal + EPS:
        qt = 0.  # No feasible time-quality interval when deadline <= ideal service
    else:
        qt = clamp(1. - (t_bar-ideal)/(deadline-ideal))
    return qt,t_bar,ideal,deadline


def _resource_integrals(assigned: list[Task], states: list[NodeState], t_end:float, target:float):
    q_c=[];q_m=[];cpu_avg=[];mem_avg=[];peak_cpu=0.;peak_mem=0.
    for i,ns in enumerate(states):
        events=[]
        for task in assigned:
            if task.assigned_node == i and task.start_time_s is not None:
                events.append((task.start_time_s,1,task.cpu_request,task.memory_request_mb))
                events.append((task.finish_time_s,0,-task.cpu_request,-task.memory_request_mb))
        events.sort()
        c = ns.used_cpu
        m = ns.used_memory_mb
        last = 0.
        c_int=m_int=qc_int=qm_int=0.
        for t,_,dc,dm in events:
            interval = max(0., t-last)
            cu=c/ns.node.cpu_cores;mu=m/ns.node.memory_mb
            c_int+=interval*cu; m_int+=interval*mu
            qc_int+=interval*utilization_quality(cu,target)
            qm_int+=interval*utilization_quality(mu,target)
            c+=dc;m+=dm;last=t
            peak_cpu=max(peak_cpu,c/ns.node.cpu_cores)
            peak_mem=max(peak_mem,m/ns.node.memory_mb)
            if c > ns.node.cpu_cores+1e-7 or m>ns.node.memory_mb+1e-7:
                raise AssertionError('Physical capacity exceeded in precomputed reservations')
        tail=max(0.,t_end-last)
        cu=c/ns.node.cpu_cores;mu=m/ns.node.memory_mb
        c_int+=tail*cu;m_int+=tail*mu
        qc_int+=tail*utilization_quality(cu,target)
        qm_int+=tail*utilization_quality(mu,target)
        q_c.append(qc_int/t_end);q_m.append(qm_int/t_end)
        cpu_avg.append(c_int/t_end);mem_avg.append(m_int/t_end)
    return q_c,q_m,cpu_avg,mem_avg,peak_cpu,peak_mem


def simulate_single_batch(tasks: Sequence[Task], config:ExperimentConfig,
                          optimizer_seed:int,method:str,return_schedule:bool=False)->dict:
    """Construct the complete immutable plan at t=0; evaluate planned executions.

    No import/use of dynamic_simulator. All tasks of this run must be at t=0.
    """
    method=method.lower()
    if method not in {'so','ga','greedy'}:
        raise ValueError('method must be so, ga or greedy')
    if not config.all_arrive_at_zero or any(abs(t.arrival_time_s)>EPS for t in tasks):
        raise ValueError('Single-batch engine requires all tasks to arrive at t=0')
    # Clone mutable record objects, preserve input order and nested seed master list.
    jobs=[replace(t,status='pending',assigned_node=None,start_time_s=None,finish_time_s=None) for t in tasks]
    states=nodes_for_config(config)
    plans=[ReservationNode(ns,config) for ns in states]
    physical_only=(method=='greedy')
    repair_count=0
    optimization_calls=0
    fallback_count=0
    convergence = ConvergenceAccumulator()

    def assign(task:Task,prefs:list[int]):
        nonlocal fallback_count
        for priority,n in enumerate(prefs):
            slot=plans[n].reserve(task,physical_only)
            if slot is not None:
                task.assigned_node=n
                task.start_time_s,task.finish_time_s=slot
                task.status='completed'  # all finishes are planned and <= max runtime
                if priority:
                    fallback_count+=1
                return True
        task.status='expired'
        return False

    if method=='greedy':
        # All Q tasks are visible at planning time; no FIFO 40-task window.
        # Node preference is shortest quantized service; then fastest speed,
        # most cores / MEM; ONLY nodes with feasible predicted start are ranked.
        for task in jobs:
            ranked=[]
            for n,ns in enumerate(states):
                if plans[n].peek(task,True) is not None:
                    ranked.append((quantized_service_time(task,ns,config),
                                   -ns.node.speed_factor,-ns.node.cpu_cores,
                                   -ns.node.memory_mb,n))
            ranked.sort()
            assign(task,[row[-1] for row in ranked])
    else:
        optimizer_config=replace(config,single_batch_fast_eval=True)
        win=max(1,int(config.fifo_window_size))
        # No virtual epoch feedback to the optimizer: every window is evaluated
        # once at t=0 under its own candidate-only temporary resources. Its
        # chosen node preferences are then placed into the one global plan.
        for k,start in enumerate(range(0,len(jobs),win)):
            block=jobs[start:start+win]
            if method=='so':
                optimizer=ScoreMatrixSnakeOptimizer(optimizer_config,seed=optimizer_seed+k*10007)
            else:
                optimizer=SimpleGeneticScoreOptimizer(optimizer_config,seed=optimizer_seed+k*10007)
            result=optimizer.optimize(block,states,now=0.,total_global_tasks=len(jobs))
            convergence.add(result.get("convergence"))
            optimization_calls+=1
            repair_count+=int(result.get('metrics',{}).get('repair_count',0))
            assignments=result['best_assignment']
            matrix=np.asarray(result['best_score_matrix'])
            for j,task in enumerate(block):
                # SO / GA decision determines the preferred node. If already
                # reserved fully by earlier jobs, use continuous score order as
                # a fixed (t=0) alternative, not a new optimization call.
                preferred=int(assignments[j])
                rank=sorted(range(len(states)),key=lambda n:(-matrix[j,n],n))
                prefs=([preferred]+[n for n in rank if n!=preferred]
                       if preferred>=0 else rank)
                assign(task,prefs)

    completed=[t for t in jobs if t.status=='completed']
    expired=[t for t in jobs if t.status=='expired']
    if len(completed)+len(expired)!=len(jobs):
        raise AssertionError('Every job must be completed or expired')
    if any(t.start_time_s>=t.deadline_s-1e-12 for t in completed):
        raise AssertionError('Started a job at or after deadline')
    makespan=max((t.finish_time_s for t in completed),default=0.)
    # Expired before admission; the unfilled tasks' deadlines define the
    # observation horizon, not an arbitrary hardcoded 14 second cut-off.
    t_end=max(float(config.timeslot_s),makespan,
              max((t.deadline_s for t in expired),default=0.))
    qcs,qms,avgcs,avgms,pc,pm=_resource_integrals(completed,states,t_end,config.resource_qos_target)
    node_groups=defaultdict(list)
    for t in completed:node_groups[t.assigned_node].append(t)
    qts=[];bars=[];ideals=[];deadline_bounds=[]
    for n,ns in enumerate(states):
        q,bar,ideal,dbound=time_quality(node_groups[n],ns,config)
        qts.append(q);bars.append(bar);ideals.append(ideal);deadline_bounds.append(dbound)
    completion_ratio=(len(completed)/len(jobs)) if jobs else 0.
    qos_t=clamp(float(np.mean(qts))*completion_ratio) if qts else 0.
    qos_j=completion_ratio  # All planned completed tasks started before deadline.
    qos_c=float(np.mean(qcs)) if qcs else 0.
    qos_m=float(np.mean(qms)) if qms else 0.
    response=[t.finish_time_s-t.arrival_time_s for t in completed]
    delays=[t.start_time_s-t.arrival_time_s for t in completed]
    result={
        'qos_total':(qos_t+qos_j+qos_c+qos_m)/4*100,
        'qos_t':qos_t,'qos_j':qos_j,'qos_c':qos_c,'qos_m':qos_m,
        'deadline_satisfaction':qos_j,
        'completed_task_count':len(completed),'expired_task_count':len(expired),
        'unfinished_task_count':0,'deadline_success_count':len(completed),
        'mean_response_time':float(np.mean(response)) if response else 0.,
        'mean_scheduling_delay':float(np.mean(delays)) if delays else 0.,
        'mean_cpu_utilization':float(np.mean(avgcs)) if avgcs else 0.,
        'mean_memory_utilization':float(np.mean(avgms)) if avgms else 0.,
        'max_cpu_util_observed':pc,'max_memory_util_observed':pm,
        'makespan':makespan,'scheduling_epoch_count':1 if jobs else 0,
        'total_repair_count':repair_count,
        'optimizer_window_calls_at_t0':optimization_calls,
        'offline_fallback_count':fallback_count,
        'convergence_summary':convergence.summary(),
        'time_quality_model':'Eq7/8 + Eq9 baseline=ideal service, upper=mean deadline, Eq10 node mean * completed/Q',
        'time_quality_per_node':qts,
        'mean_response_by_node':bars,
        'ideal_response_by_node':ideals,
        'deadline_response_bound_by_node':deadline_bounds,
    }
    if return_schedule:
        result['schedule']=[{'task_id':t.task_id,'status':t.status,
            'node_index':t.assigned_node,'start':t.start_time_s,'finish':t.finish_time_s,
            'deadline':t.deadline_s} for t in jobs]
    return result
