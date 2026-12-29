"""显式绑定模型流水线的同步推理入口。"""

import time
from collections.abc import Generator, Sequence
from contextlib import closing
from dataclasses import dataclass
from typing import Generic, TypeVar

import torch

from nano_vllm_omni.payload import OmniOutput
from nano_vllm_omni.pipeline import OmniPipeline, OmniRequestOutputs, StreamingTextPipeline

Req = TypeVar("Req")
Res = TypeVar("Res")


@dataclass
class _Batch(Generic[Req]):
    """一次调用的请求与整批耗时，不持有输出事件。"""

    requests: dict[str, Req]
    total_s: float = 0.0


class Omni(Generic[Req, Res]):
    """单个同步调用独占编排器，批内请求共享调度。"""

    def __init__(self, pipeline: OmniPipeline[Req, Res]) -> None:
        self.pipeline = pipeline
        self.orchestrator = pipeline.orchestrator
        self._counter = 0
        self._running = False

    def generate(self, request: Req) -> Res:
        """返回单条请求的完整结果。"""
        return self.generate_batch([request])[0]

    def generate_batch(self, requests: Sequence[Req]) -> list[Res]:
        """按请求分组，按提交顺序交给模型聚合。"""
        if not requests:
            return []
        batch = self._make_batch(requests)
        grouped = {rid: OmniRequestOutputs(rid) for rid in batch.requests}
        for output in self._run(batch):
            grouped[output.req_id].append(output)
        for events in grouped.values():
            events.total_s = batch.total_s
        return [self.pipeline.build_result(events) for events in grouped.values()]

    def stream(self, request: Req) -> Generator[OmniOutput, None, None]:
        """逐事件交付，不保留历史块。提前退出时用 close() 或 contextlib.closing。"""
        decode = (self.pipeline.create_text_decoder()
                  if isinstance(self.pipeline, StreamingTextPipeline) else None)
        with closing(self._run(self._make_batch([request]))) as events:
            for output in events:
                if decode is not None and output.modality == "text":
                    output.text = decode(output.token_ids, output.finished)
                yield output

    def _make_batch(self, requests: Sequence[Req]) -> _Batch[Req]:
        """按输入顺序分配 ID，即使某条请求没有输出也保留其位置。"""
        if self._running or self.orchestrator.has_pending():
            raise RuntimeError("编排器已有任务，请先结束当前调用或关闭输出流")
        indexed = {}
        for request in requests:
            self._counter += 1
            indexed[f"req-{self._counter}"] = request
        return _Batch(indexed)

    def _run(self, batch: _Batch[Req]) -> Generator[OmniOutput, None, None]:
        """提交请求并逐事件交付，正常结束时记录本批耗时。"""
        submitted: list[str] = []
        self._running = True
        try:
            for req_id, request in batch.requests.items():
                payload = self.pipeline.prepare_request(request, req_id)
                if payload.req_id != req_id:
                    raise ValueError("prepare_request 必须保留入口分配的 req_id")
                submitted.append(req_id)
                self.orchestrator.submit(payload)

            device = torch.device(self.orchestrator.pipeline_config.device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            for output in self.orchestrator.run_until_complete():
                if output.req_id not in batch.requests:
                    raise RuntimeError(f"收到本批次以外的输出：{output.req_id}")
                output.elapsed_s = time.perf_counter() - start
                yield output

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            batch.total_s = time.perf_counter() - start
        except BaseException:
            # 包括调用方关闭生成器触发的 GeneratorExit，以及部分提交后的异常。
            for req_id in submitted:
                self.orchestrator.abort(req_id)
            raise
        finally:
            self._running = False
