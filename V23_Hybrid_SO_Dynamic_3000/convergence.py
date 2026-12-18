"""Online best-fitness convergence accumulator over optimizer calls.

Do not confuse per-window candidate fitness with final simulation QoS.
Stores one float per iteration per experiment (mean across actual epochs).
"""
from __future__ import annotations
import numpy as np

class ConvergenceAccumulator:
    def __init__(self):
        self.count = 0
        self._sum = None
        self.first = None
        self.last = None

    def add(self, values):
        if values is None or len(values) == 0:
            return
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 1 or not np.all(np.isfinite(array)):
            raise ValueError('Every convergence history must be a finite 1-D series')
        if self._sum is None:
            self._sum = np.zeros_like(array)
            self.first = array.tolist()
        if len(array) != len(self._sum):
            raise ValueError('Mixed iteration lengths within one experiment')
        self._sum += array
        self.last = array.tolist()
        self.count += 1

    def summary(self):
        return {
            'history_type': 'best_so_far_candidate_fitness',
            'epoch_count': self.count,
            'iteration_count': (len(self._sum)-1 if self._sum is not None else 0),
            'mean_over_epochs': (self._sum/self.count).tolist() if self.count else [],
            'first_epoch': self.first or [],
            'last_epoch': self.last or [],
            'note': 'Iteration 0 is population initialization; 1..iterations are search updates. Candidate fitness, not final experiment QoS.',
        }
