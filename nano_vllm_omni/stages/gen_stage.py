"""非自回归生成/解码阶段（例如 Token2Wav / Code2Wav 声码器）。"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable

from nano_vllm_omni.config import StageConfig
from nano_vllm_omni.payload import StageOutput, StagePayload
from nano_vllm_omni.stages.base import BaseStage

GenDecodeFn = Callable[[list[StagePayload]], list[StagePayload]]


class GenStage(BaseStage):
    """无 KV Cache 的分块/静态批处理解码阶段。

    队列中的每个 ``StagePayload`` 既可以是同步模式下的整句输入，
    也可以是 async_chunk 模式下的单个流式分块。每次 ``step()`` 最多取出
    ``config.max_num_seqs`` 个就绪负载组成一个 batch 执行解码。
    """

    def __init__(self, config: StageConfig, decode_fn: GenDecodeFn) -> None:
        super().__init__(config)
        self.decode_fn = decode_fn
        self._queue: deque[StagePayload] = deque()
        self._open_streams: set[str] = set()

    def add_request(self, payload: StagePayload) -> None:
        if not payload.is_finished:
            self._open_streams.add(payload.req_id)
        self._queue.append(payload)

    def update_request(self, payload: StagePayload) -> None:
        if payload.req_id not in self._open_streams:
            return
        if payload.is_finished:
            self._open_streams.discard(payload.req_id)
        self._queue.append(payload)

    def step(self) -> list[StageOutput]:
        if not self._queue:
            return []

        batch: list[StagePayload] = []
        while self._queue and len(batch) < self.config.max_num_seqs:
            batch.append(self._queue.popleft())

        decoded_payloads = self.decode_fn(batch)
        if len(decoded_payloads) != len(batch):
            raise RuntimeError(
                f"GenStage decode_fn returned {len(decoded_payloads)} items for batch size {len(batch)}"
            )

        outputs: list[StageOutput] = []
        for req_payload, out_payload in zip(batch, decoded_payloads):
            outputs.append(
                StageOutput(
                    req_id=req_payload.req_id,
                    stage_id=self.stage_id,
                    payload=out_payload,
                    finished=req_payload.is_finished,
                )
            )
        return outputs

    def has_pending(self) -> bool:
        return len(self._queue) > 0

    def abort(self, req_id: str) -> None:
        self._open_streams.discard(req_id)
        self._queue = deque(item for item in self._queue if item.req_id != req_id)
