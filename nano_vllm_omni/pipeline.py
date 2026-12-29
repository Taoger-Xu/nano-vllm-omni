"""统一推理入口与模型适配层之间的静态契约。"""

from collections.abc import Callable
from typing import Protocol, TypeVar, runtime_checkable

from nano_vllm_omni.orchestrator import Orchestrator
from nano_vllm_omni.payload import OmniOutput, StagePayload

RequestT = TypeVar("RequestT", contravariant=True)
ResultT = TypeVar("ResultT", covariant=True)


class OmniRequestOutputs(list[OmniOutput]):
    """单条请求的有序事件，空列表也保留请求 ID 和整批耗时。"""

    def __init__(self, req_id: str) -> None:
        super().__init__()
        self.req_id = req_id
        self.total_s = 0.0


class OmniPipeline(Protocol[RequestT, ResultT]):
    """模型显式装配流水线，入口通过该协议提交请求并收集结果。"""

    @property
    def orchestrator(self) -> Orchestrator:
        """返回已装配的编排器，供同一流水线的请求复用。"""
        ...

    def prepare_request(self, request: RequestT, req_id: str) -> StagePayload:
        """将模型请求转换为入口载荷，保留调用方分配的请求 ID。"""
        ...

    def build_result(self, outputs: list[OmniOutput]) -> ResultT:
        """将同一请求按交付顺序收集的输出聚合为模型专属结果。"""
        ...


@runtime_checkable
class StreamingTextPipeline(Protocol):
    """可选的文本流契约，无文本输出的模型无需实现。"""

    def create_text_decoder(self) -> Callable[[list[int], bool], str]:
        """为单条请求创建解码函数，接收新增 Token 与文本阶段结束标志。"""
        ...
