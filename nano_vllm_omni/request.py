"""编排器维护的单条请求状态，不依赖异步队列或模型实现。"""

from dataclasses import dataclass, field
from enum import Enum, auto
from time import perf_counter


class RequestStatus(Enum):
    """请求从注册、执行到终止的生命周期。"""

    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()
    ABORTED = auto()
    FAILED = auto()


@dataclass(slots=True)
class OrchestratorRequestState:
    """由编排器更新，调用方保留引用即可观察终态，无需保存历史请求。"""

    req_id: str
    required_stage_ids: frozenset[int]
    final_output_stage_ids: frozenset[int]
    status: RequestStatus = RequestStatus.WAITING
    active_stage_ids: set[int] = field(default_factory=set)
    finished_stage_ids: set[int] = field(default_factory=set)
    pending_transfers: int = 0
    submitted_at: float = field(default_factory=perf_counter)

    @property
    def finished_final_output_stage_ids(self) -> set[int]:
        return self.finished_stage_ids & self.final_output_stage_ids

    @property
    def outputs_finished(self) -> bool:
        return self.final_output_stage_ids <= self.finished_stage_ids

    @property
    def is_terminal(self) -> bool:
        return self.status in (RequestStatus.FINISHED, RequestStatus.ABORTED, RequestStatus.FAILED)

    @property
    def can_finish(self) -> bool:
        """所有必要阶段结束、无活跃阶段且传输队列已清空时才可正常结束。"""
        return (
            self.status == RequestStatus.RUNNING
            and self.required_stage_ids <= self.finished_stage_ids
            and not self.active_stage_ids
            and self.pending_transfers == 0
        )
