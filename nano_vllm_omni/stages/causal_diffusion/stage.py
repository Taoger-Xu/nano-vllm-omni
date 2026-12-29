"""单活跃 Request 的 AR-Diffusion 调度。"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace

from nano_vllm_omni.config import StageConfig
from nano_vllm_omni.payload import PayloadMetaKeys, StageOutput, StagePayload
from nano_vllm_omni.stages.base import BaseStage
from nano_vllm_omni.stages.causal_diffusion.engine import ARDiffusionEngine
from nano_vllm_omni.stages.causal_diffusion.state import CausalDiffusionRequestState


class CausalDiffusionStage(BaseStage):
    """按 FIFO 准入 Request，每次调度执行一个 Diffusion Step。"""

    def __init__(
        self, config: StageConfig, engine: ARDiffusionEngine, default_num_steps: int | None = None
    ) -> None:
        super().__init__(config)
        self.engine = engine
        self.default_num_steps = default_num_steps
        self._waiting: OrderedDict[str, tuple[CausalDiffusionRequestState, StagePayload]] = OrderedDict()
        self._running: CausalDiffusionRequestState | None = None

    def add_request(self, payload: StagePayload) -> None:
        """校验调度参数，等到首次执行时再创建 Session。"""
        req_id = payload.req_id
        if req_id in self._waiting or (self._running and self._running.req_id == req_id):
            raise ValueError(f"Request 已存在: {req_id}")
        metadata = dict(payload.metadata)
        chunks = metadata.setdefault(PayloadMetaKeys.NUM_CHUNKS, 1)
        steps = metadata.setdefault(PayloadMetaKeys.NUM_INFERENCE_STEPS, self.default_num_steps)
        if any(type(n) is not int or n <= 0 for n in (chunks, steps)):
            raise ValueError("num_chunks 和 num_inference_steps 必须为正整数")
        state = CausalDiffusionRequestState(req_id, chunks, steps)
        self._waiting[req_id] = state, replace(payload, metadata=metadata)

    def step(self) -> list[StageOutput]:
        """推进一次采样，仅在 Chunk 完成时输出，末个 Chunk 交付前回收 Session。"""
        if self._running is None:
            if not self._waiting:
                return []
            _, (state, payload) = self._waiting.popitem(last=False)
            try:
                self.engine.initialize_request(payload)
            except Exception:
                self.failed_req_id = state.req_id
                raise
            self._running = state

        state = self._running
        try:
            result = self.engine.execute_step(state.make_command())
            if result.chunk_finished != (state.step_in_chunk + 1 == state.num_steps):
                raise ValueError(f"Request {state.req_id} 的采样进度与 num_inference_steps 不一致")
            if not result.chunk_finished:
                state.step_in_chunk += 1
                return []

            finished = state.chunk_idx + 1 == state.num_chunks
            assert result.payload is not None
            output = replace(
                result.payload, stage_id=self.stage_id, chunk_idx=state.chunk_idx, is_finished=finished
            )
            if finished:
                self._release_running()
            else:
                state.chunk_idx += 1
                state.step_in_chunk = 0
            return [StageOutput(state.req_id, self.stage_id, output, finished)]
        except Exception as error:
            self.failed_req_id = state.req_id
            try:
                self._release_running()
            except Exception as cleanup_error:
                raise error from cleanup_error
            raise

    def _release_running(self) -> None:
        state, self._running = self._running, None
        if state is not None:
            self.engine.release_request(state.req_id)

    def has_pending(self) -> bool:
        return self._running is not None or bool(self._waiting)

    def abort(self, req_id: str) -> None:
        """移除等待中的 Request，或释放当前 Request 的 Session。"""
        self._waiting.pop(req_id, None)
        if self._running is not None and self._running.req_id == req_id:
            self._release_running()
