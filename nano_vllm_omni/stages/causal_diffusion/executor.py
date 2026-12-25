"""AR-Diffusion 的单步执行接口。"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from nano_vllm_omni.payload import StagePayload
from nano_vllm_omni.stages.causal_diffusion.state import (
    ARDiffusionStepCommand,
    ARDiffusionStepResult,
)


@runtime_checkable
class ARDiffusionExecutor(Protocol):
    """供 ARDiffusionEngine 调用的同步接口，可由本地 Runner 或分布式 Executor 实现。"""

    def initialize_request(self, payload: StagePayload) -> None:
        """根据 StagePayload 初始化当前 Request 的 Session。"""
        ...

    def execute_step(self, command: ARDiffusionStepCommand) -> ARDiffusionStepResult:
        """在指定 Session 上执行一次 Diffusion Step，返回当前 Chunk 的执行结果。"""
        ...

    def release_request(self, req_id: str) -> None:
        """释放指定 Request 的 Session，重复调用应保持幂等。"""
        ...

    def shutdown(self) -> None:
        """关闭所有剩余 Session，释放 Executor 持有的资源。"""
        ...
