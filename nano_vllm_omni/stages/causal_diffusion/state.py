"""AR-Diffusion 的调度状态、单步执行契约和请求会话。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from nano_vllm_omni.payload import StagePayload


@dataclass(frozen=True)
class ARDiffusionStepCommand:
    """Stage 发给 Runner 的单步命令，两个索引均从零开始。"""

    req_id: str
    chunk_idx: int
    step_in_chunk: int


@dataclass
class CausalDiffusionRequestState:
    """Stage 持有的调度进度，索引指向下一次要执行的去噪步。"""

    req_id: str
    num_chunks: int
    num_steps: int
    chunk_idx: int = 0
    step_in_chunk: int = 0

    def make_command(self) -> ARDiffusionStepCommand:
        """对当前进度取快照，后续调度不会修改已发出的命令。"""
        if not 0 <= self.chunk_idx < self.num_chunks:
            raise ValueError("Chunk 索引超出请求范围")
        if not 0 <= self.step_in_chunk < self.num_steps:
            raise ValueError("去噪步索引超出当前 Chunk 范围")
        return ARDiffusionStepCommand(self.req_id, self.chunk_idx, self.step_in_chunk)


@dataclass
class ARDiffusionStepResult:
    """Runner 返回的单步结果。请求是否结束由 Stage 判定。"""

    chunk_finished: bool
    payload: StagePayload | None = None

    def __post_init__(self) -> None:
        if self.chunk_finished != (self.payload is not None):
            raise ValueError("仅在 Chunk 完成时返回且必须返回 StagePayload")


@dataclass
class ARDiffusionSession:
    """Runner 持有的请求会话，模型状态在同一请求的多个 Chunk 间复用。"""

    req_id: str
    model_state: Any
    # 仅用于校验下一条 Command，调度进度仍由 Stage 管理。
    expected_position: tuple[int, int] = (0, 0)
