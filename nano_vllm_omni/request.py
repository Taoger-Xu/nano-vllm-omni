"""编排器维护的单条请求状态，不依赖异步队列或模型实现。"""

from dataclasses import dataclass, field
from enum import Enum, auto
from time import perf_counter

from nano_vllm_omni.payload import OmniOutput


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


@dataclass(frozen=True, slots=True)
class OutputMessage:
    """单条增量数据或请求终态。阶段的 finished 标志不能终止整条请求。"""

    req_id: str
    output: OmniOutput | None = None
    status: RequestStatus | None = None
    error: Exception | None = None

    def __post_init__(self) -> None:
        if self.output is not None:
            if self.status is not None or self.error is not None:
                raise ValueError("增量输出不能同时携带终态或异常")
            if self.output.req_id != self.req_id:
                raise ValueError("消息与输出的请求 ID 不一致")
        elif self.status is RequestStatus.FAILED:
            if not isinstance(self.error, Exception):
                raise ValueError("失败消息必须携带异常")
        elif self.status not in (RequestStatus.FINISHED, RequestStatus.ABORTED) or self.error is not None:
            raise ValueError("无输出的消息必须是合法的请求终态")

    @property
    def is_terminal(self) -> bool:
        return self.status is not None
