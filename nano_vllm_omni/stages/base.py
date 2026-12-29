"""所有异构 Stage 共享的基础执行契约。"""

from __future__ import annotations

from abc import ABC, abstractmethod

from nano_vllm_omni.config import StageConfig
from nano_vllm_omni.payload import StageOutput, StagePayload


class BaseStage(ABC):
    """AR、Generation 和 Diffusion Stage 统一的单步执行接口。"""

    def __init__(self, config: StageConfig) -> None:
        self.config = config
        self.stage_id = config.stage_id
        # 单请求执行失败且其他请求可安全继续时，由阶段报告本步失败的请求。
        self.failed_req_id: str | None = None

    @abstractmethod
    def add_request(self, payload: StagePayload) -> None:
        """将一个新请求加入本 Stage 的等待队列。"""

    def update_request(self, payload: StagePayload) -> None:
        """在 async_chunk 模式下，为活跃请求追加后续流式分块。"""
        raise NotImplementedError(
            f"{type(self).__name__} (stage {self.stage_id}) does not support streaming updates"
        )

    @abstractmethod
    def step(self) -> list[StageOutput]:
        """推进一个调度步的计算，并返回本步产生的输出结果。"""

    @abstractmethod
    def has_pending(self) -> bool:
        """判断本 Stage 是否仍有等待中或运行中的任务。"""

    @abstractmethod
    def abort(self, req_id: str) -> None:
        """取消指定请求并释放其占用的缓冲或 KV 显存块。"""
