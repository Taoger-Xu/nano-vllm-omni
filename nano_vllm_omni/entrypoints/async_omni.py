"""异步推理入口：并发提交请求，按请求独立聚合或流式交付。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Generic, TypeVar
from uuid import uuid4

from nano_vllm_omni.engine_loop import EngineLoop
from nano_vllm_omni.entrypoints.client_request_state import ClientRequestState
from nano_vllm_omni.payload import OmniOutput
from nano_vllm_omni.pipeline import OmniPipeline, OmniRequestOutputs, StreamingTextPipeline

Req = TypeVar("Req")
Res = TypeVar("Res")


class AsyncOmni(Generic[Req, Res]):
    """一个异步入口独占一条流水线。使用 async with 或显式启动和关闭。"""

    def __init__(
        self, pipeline: OmniPipeline[Req, Res], *, max_outputs: int = 64,
        max_requests: int = 256, commands_per_step: int = 16,
    ) -> None:
        self.pipeline = pipeline
        self._engine = EngineLoop(
            pipeline, max_outputs=max_outputs, max_requests=max_requests,
            commands_per_step=commands_per_step,
        )

    @property
    def is_running(self) -> bool:
        return self._engine.is_running

    async def start(self) -> None:
        """启动后台推理线程，等待其就绪。"""
        await self._engine.start()

    async def shutdown(self) -> None:
        """停止接入、取消剩余请求并等待线程退出。"""
        await self._engine.shutdown()

    async def __aenter__(self) -> AsyncOmni[Req, Res]:
        await self.start()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.shutdown()

    async def abort(self, req_id: str) -> None:
        """请求取消并等待终态。已结束或不存在的请求无需处理。"""
        await self._engine.abort_and_wait(req_id)

    @asynccontextmanager
    async def _request(self, request: Req, req_id: str | None) -> AsyncIterator[ClientRequestState]:
        """任务取消、解码异常和提前关流时，仅回收本次提交的请求。"""
        client = self._engine.submit(request, uuid4().hex if req_id is None else req_id)
        try:
            yield client
        finally:
            # 旧流可能仍在读取缓冲，此时同名新请求已经准入。
            if client.status is None:
                await self.abort(client.req_id)

    async def generate(self, request: Req, req_id: str | None = None) -> Res:
        """等待当前请求完成，将原始事件按交付顺序交给模型聚合。"""
        async with self._request(request, req_id) as client:
            events = OmniRequestOutputs(client.req_id)
            async for output in client.outputs():
                events.append(output)
            events.total_s = perf_counter() - client.submitted_at
        # 波形拼接与完整文本解码可能耗时，避免阻塞其他请求的消息分发。
        return await asyncio.to_thread(self.pipeline.build_result, events)

    async def stream(
        self, request: Req, req_id: str | None = None,
    ) -> AsyncGenerator[OmniOutput, None]:
        """首次迭代时提交，每条流独享解码器。提前退出请使用 contextlib.aclosing。"""
        async with self._request(request, req_id) as client:
            decode = (self.pipeline.create_text_decoder()
                      if isinstance(self.pipeline, StreamingTextPipeline) else None)
            async for output in client.outputs():
                if decode is not None and output.modality == "text":
                    output.text = decode(output.token_ids, output.finished)
                yield output
