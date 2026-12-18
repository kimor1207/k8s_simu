"""V23: Nested paired workloads (one reproducible sequence per Run ID).

Each run samples a six-type mixture once, then produces a stream of tasks.
Different Q values are exact prefixes of the SAME stream for that run.
"""
from typing import List
import numpy as np

from config import ExperimentConfig, get_task_types
from models import Task


def seed_for_run(config: ExperimentConfig, run_id: int) -> int:
    """One seed per run. Q and N MUST NOT enter this formula."""
    if int(run_id) < 1:
        raise ValueError("run_id must be >= 1")
    return int(config.workload_seed) + int(run_id)


def generate_random_mix_tasks(
    q: int,
    config: ExperimentConfig,
    run_id: int,
) -> List[Task]:
    """Generate the first `q` tasks from a run-specific random stream.

    - Run IDs 1..10 produce 10 independent, reproducible workloads.
    - For fixed run_id and config, generate(q_small) == generate(q_large)[:q_small]
      in task ID, task type, CPU, MEM, service time, deadline, arrival time.
    - Mixture probabilities are sampled ONCE for the entire run (Dirichlet).
      Task types are sampled sequentially with those fixed probabilities.
    - Four task attributes are then drawn independently for every task.
    - Every task arrives at t=0. No Q-dependent reseeding or multinomial
      sampling is allowed because those can break the prefix property.
    """
    q = int(q)
    if q < 0:
        raise ValueError("q must be >= 0")
    rng = np.random.default_rng(seed_for_run(config, run_id))
    task_types = get_task_types()
    names = list(task_types)
    probs = rng.dirichlet(np.ones(len(names), dtype=float))
    tasks = []
    for task_id in range(q):
        name = str(rng.choice(names, p=probs))
        cfg = task_types[name]
        cpu = max(0.05, cfg.cpu_request * rng.uniform(0.80, 1.20))
        mem = max(16.0, cfg.memory_mb * rng.uniform(0.80, 1.20))
        service = max(0.1, cfg.service_time_s * rng.uniform(0.80, 1.20))
        deadline = max(1.0, cfg.deadline_s * rng.uniform(0.85, 1.15))
        tasks.append(
            Task(
                task_id=task_id,
                task_type=cfg.name,
                cpu_request=round(float(cpu), 4),
                memory_request_mb=round(float(mem), 3),
                service_time_s=round(float(service), 4),
                deadline_s=round(float(deadline), 4),
                arrival_time_s=0.0,
            )
        )
    return tasks


# Backward compatibility for callers using the old name.
def generate_fixed_tasks(q: int, config: ExperimentConfig) -> List[Task]:
    return generate_random_mix_tasks(q=q, config=config, run_id=1)
