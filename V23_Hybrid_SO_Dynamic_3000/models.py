from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class Task:
    task_id: int
    task_type: str
    cpu_request: float
    memory_request_mb: float
    service_time_s: float
    deadline_s: float
    arrival_time_s: float = 0.0

    status: str = "pending"
    assigned_node: Optional[int] = None
    start_time_s: Optional[float] = None
    finish_time_s: Optional[float] = None


@dataclass
class RunningTask:
    task: Task
    node_index: int
    start_time_s: float
    finish_time_s: float


@dataclass
class Node:
    node_id: int
    cpu_cores: float
    memory_mb: float
    speed_factor: float
    initial_cpu_util: float
    initial_memory_util: float


@dataclass
class NodeState:
    node: Node
    used_cpu: float
    used_memory_mb: float
    running_tasks: List[RunningTask] = field(default_factory=list)

    @property
    def cpu_util(self) -> float:
        return self.used_cpu / self.node.cpu_cores

    @property
    def memory_util(self) -> float:
        return self.used_memory_mb / self.node.memory_mb
