"""Algebraically equivalent accelerated fitness for OFFLINE t=0, empty nodes.

The legacy full masked-softmax/repair evaluator remains available. This path
uses argmax of feasible scores, mathematically identical to masked softmax
argmax. It is enabled only for single_batch_fast_eval=True, at t=0 with no
preexisting running load and standard pre-80 SO/GA policy. A reference parity
test ensures candidate score/assignment match the full evaluator.
"""
from __future__ import annotations

import numpy as np


def evaluate_score_matrix_fast(score_matrix,tasks,node_states,now,total_global_tasks,config):
    if now != 0.0 or config.admission_policy != 'pre_80' or any(s.used_cpu or s.used_memory_mb for s in node_states):
        raise ValueError('Fast fitness only supports t=0, zero initial load, SO/GA pre_80')
    n=len(node_states);k=len(tasks)
    if np.shape(score_matrix)!=(k,n):
        raise ValueError('Bad candidate score matrix size')
    caps=np.fromiter((s.node.cpu_cores for s in node_states),float,count=n)
    mem_caps=np.fromiter((s.node.memory_mb for s in node_states),float,count=n)
    c=np.zeros(n);m=np.zeros(n);assign=[-1]*k;counts=np.zeros(n,dtype=int)
    for j,t in enumerate(tasks):
        if t.deadline_s<=1e-12:
            continue
        feasible=(c+t.cpu_request <=caps+1e-10)&(m+t.memory_request_mb<=mem_caps+1e-10)&\
                 (c<=config.cpu_util_upper_bound*caps+1e-10)&\
                 (m<=config.memory_util_upper_bound*mem_caps+1e-10)
        if feasible.any():
            # Softmax is strictly monotonic on finite feasible scores.
            best=int(np.argmax(np.where(feasible,score_matrix[j],-np.inf)))
            assign[j]=best
            c[best]+=t.cpu_request;m[best]+=t.memory_request_mb;counts[best]+=1
    scheduled=sum(x>=0 for x in assign)
    frac=scheduled/max(k,1)
    q_t=float(np.count_nonzero(counts)/n)*frac if n else 0.0
    q_j=frac
    def qual(x,target):
        x=np.clip(x,0.,1.)
        return np.where(x<=target,x/target,(1-x)/(1-target))
    q_c=float(np.mean(qual(c/caps,config.resource_qos_target))) if n else 0.
    q_m=float(np.mean(qual(m/mem_caps,config.resource_qos_target))) if n else 0.
    total=(q_t+q_j+q_c+q_m)/4*100.
    penalty=(config.unscheduled_penalty_points+config.unrepaired_penalty_points)*(1-frac)
    score=total-penalty
    metrics={'assignment':assign,'repair_count':0,'unrepaired_count':k-scheduled,
             'scheduled_count':scheduled,'unscheduled_count':k-scheduled,
             'qos_t':q_t,'qos_j':q_j,'qos_c':q_c,'qos_m':q_m,
             'qos_total':total,'optimization_score':score,'penalty':penalty}
    return float(score),metrics
