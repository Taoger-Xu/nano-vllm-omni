"""跨 Stage 输入处理器（相邻 Stage 之间的数据“翻译官”）。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from nano_vllm_omni.payload import StageOutput, StagePayload


class BaseStageInputProcessor(ABC):
    """将上游 StageOutput 转换为 0 个或多个下游 StagePayload。"""

    @abstractmethod
    def process(
        self,
        upstream_output: StageOutput,
        async_chunk: bool = False,
    ) -> list[StagePayload]:
        """消费一条上游输出，返回所有已就绪的下游输入负载。"""

    def cleanup(self, req_id: str) -> None:
        """请求完成或取消时，释放该请求的缓冲状态。"""


class PassthroughProcessor(BaseStageInputProcessor):
    """直接将上游负载透传给目标 Stage。

    - 同步模式（``async_chunk=False``）：仅在上游 ``finished=True`` 时吐出。
    - 流式模式（``async_chunk=True``）：上游每产生一步输出即刻转发。
    """

    def __init__(self, target_stage_id: int) -> None:
        self.target_stage_id = target_stage_id

    def process(
        self,
        upstream_output: StageOutput,
        async_chunk: bool = False,
    ) -> list[StagePayload]:
        if not async_chunk and not upstream_output.finished:
            return []
        src = upstream_output.payload
        return [
            StagePayload(
                req_id=upstream_output.req_id,
                stage_id=self.target_stage_id,
                chunk_idx=src.chunk_idx,
                is_finished=upstream_output.finished,
                token_ids=list(src.token_ids),
                tensors=dict(src.tensors),
                multi_modal_data=src.multi_modal_data,
                metadata=dict(src.metadata),
            )
        ]


@dataclass
class _ChunkBufferState:
    tokens: list[int] = field(default_factory=list)
    emitted_count: int = 0
    chunk_idx: int = 0


class TokenChunkRampProcessor(BaseStageInputProcessor):
    """缓存上游 token_ids，并按递增窗口（Chunk Ramp）+ 左上下文切分输出。

    复刻 vLLM-Omni 中 Talker -> Code2Wav 的流式分块契约：
    - ``chunk_ramp``（例如 ``(2, 4, 8)``）：首包用更小窗口压低首包延迟（TTFP），
      后续逐步放大到稳态窗口以提升解码吞吐。
    - ``left_context``：在每个分块前拼接的历史 token 数量，用于满足卷积声码器的感受野。
    """

    def __init__(
        self,
        target_stage_id: int,
        chunk_ramp: tuple[int, ...] = (4, 8, 16, 25),
        left_context: int = 0,
    ) -> None:
        if not chunk_ramp or any(c <= 0 for c in chunk_ramp):
            raise ValueError(f"chunk_ramp must contain positive ints, got {chunk_ramp}")
        if left_context < 0:
            raise ValueError(f"left_context must be >= 0, got {left_context}")
        self.target_stage_id = target_stage_id
        self.chunk_ramp = chunk_ramp
        self.left_context = left_context
        self._states: dict[str, _ChunkBufferState] = {}

    def _next_chunk_size(self, chunk_idx: int) -> int:
        if chunk_idx < len(self.chunk_ramp):
            return self.chunk_ramp[chunk_idx]
        return self.chunk_ramp[-1]

    def process(
        self,
        upstream_output: StageOutput,
        async_chunk: bool = False,
    ) -> list[StagePayload]:
        req_id = upstream_output.req_id
        state = self._states.setdefault(req_id, _ChunkBufferState())
        state.tokens.extend(upstream_output.payload.token_ids)

        if not async_chunk:
            if not upstream_output.finished:
                return []
            full_tokens = list(state.tokens)
            return [
                StagePayload(
                    req_id=req_id,
                    stage_id=self.target_stage_id,
                    chunk_idx=0,
                    is_finished=True,
                    token_ids=full_tokens,
                    metadata=dict(upstream_output.payload.metadata),
                )
            ]

        emitted: list[StagePayload] = []
        while True:
            need = self._next_chunk_size(state.chunk_idx)
            available = len(state.tokens) - state.emitted_count
            if available < need:
                break
            start = state.emitted_count
            end = start + need
            ctx_start = max(0, start - self.left_context)
            window = state.tokens[ctx_start:end]
            left_ctx_len = start - ctx_start

            state.emitted_count = end
            is_last = upstream_output.finished and state.emitted_count == len(state.tokens)
            meta = dict(upstream_output.payload.metadata)
            meta["left_context_len"] = left_ctx_len
            emitted.append(
                StagePayload(
                    req_id=req_id,
                    stage_id=self.target_stage_id,
                    chunk_idx=state.chunk_idx,
                    is_finished=is_last,
                    token_ids=window,
                    metadata=meta,
                )
            )
            state.chunk_idx += 1

        # 上游结束时，把剩余不足一个窗口的尾块刷出
        if upstream_output.finished and (
            state.emitted_count < len(state.tokens) or not emitted
        ):
            start = state.emitted_count
            ctx_start = max(0, start - self.left_context)
            window = state.tokens[ctx_start:]
            left_ctx_len = start - ctx_start
            state.emitted_count = len(state.tokens)

            # 如果上面的循环已经发出带 is_finished=True 的最后一块，则不再重复发空尾块
            if not (emitted and emitted[-1].is_finished):
                meta = dict(upstream_output.payload.metadata)
                meta["left_context_len"] = left_ctx_len
                emitted.append(
                    StagePayload(
                        req_id=req_id,
                        stage_id=self.target_stage_id,
                        chunk_idx=state.chunk_idx,
                        is_finished=True,
                        token_ids=window,
                        metadata=meta,
                    )
                )
                state.chunk_idx += 1

        return emitted

    def cleanup(self, req_id: str) -> None:
        self._states.pop(req_id, None)
