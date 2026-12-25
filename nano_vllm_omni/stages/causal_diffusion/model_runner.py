"""单进程 AR-Diffusion ModelRunner。"""

from __future__ import annotations

from typing import Generic

import torch

from nano_vllm_omni.payload import StagePayload
from nano_vllm_omni.stages.causal_diffusion.protocol import ARDiffusionPipelineProtocol, ModelStateT
from nano_vllm_omni.stages.causal_diffusion.state import (
    ARDiffusionSession,
    ARDiffusionStepCommand,
    ARDiffusionStepResult,
)


class ARDiffusionModelRunner(Generic[ModelStateT]):
    """实现同步 Executor 接口，按 Request 隔离 Session，共享 Pipeline。"""

    def __init__(self, pipeline: ARDiffusionPipelineProtocol[ModelStateT]) -> None:
        self.pipeline = pipeline
        self._sessions: dict[str, ARDiffusionSession] = {}
        self._closed = False

    @torch.inference_mode()
    def initialize_request(self, payload: StagePayload) -> None:
        """为新 Request 创建 Session，拒绝覆盖活跃的 Model State。"""
        if self._closed:
            raise RuntimeError("Runner 已关闭")
        req_id = payload.req_id
        if req_id in self._sessions:
            raise ValueError(f"Session 已存在: {req_id}")
        state = self.pipeline.initialize_state(payload)
        self._sessions[req_id] = ARDiffusionSession(req_id, state)

    @torch.inference_mode()
    def execute_step(self, command: ARDiffusionStepCommand) -> ARDiffusionStepResult:
        """执行一次 Diffusion Step，只有 Chunk 末步才提交历史并解码。"""
        session = self._sessions[command.req_id]
        chunk, step = command.chunk_idx, command.step_in_chunk
        if (chunk, step) != session.expected_position:
            raise ValueError(
                f"Request {command.req_id} 的 StepCommand 顺序错误，"
                f"预期 {session.expected_position}，收到 {(chunk, step)}"
            )

        state = session.model_state
        try:
            if step == 0:
                if chunk == 0:
                    self.pipeline.prepare_encode(state)
                else:
                    self.pipeline.prepare_next_chunk(state)

            prediction = self.pipeline.denoise_step(state)
            if not self.pipeline.step_scheduler(state, prediction):
                session.expected_position = (chunk, step + 1)
                return ARDiffusionStepResult(chunk_finished=False)

            payload = self.pipeline.post_decode(state)
            if payload.req_id != command.req_id:
                raise ValueError("Pipeline 返回的 Request ID 与 StepCommand 不一致")
            payload.chunk_idx = chunk
            session.expected_position = (chunk + 1, 0)
            return ARDiffusionStepResult(chunk_finished=True, payload=payload)
        except Exception as error:
            # Pipeline 可能已修改 Model State，禁止在失败的 Session 上重试。
            try:
                self.release_request(command.req_id)
            except Exception as cleanup_error:
                raise error from cleanup_error
            raise

    @torch.inference_mode()
    def release_request(self, req_id: str) -> None:
        """释放指定 Session，允许 Stage 在异常或取消后重复清理。"""
        session = self._sessions.pop(req_id, None)
        if session is not None:
            self.pipeline.close_session(session.model_state)

    def shutdown(self) -> None:
        """停止接收 Request，尝试关闭全部 Session 后再报告首个错误。"""
        self._closed = True
        first_error = None
        for req_id in tuple(self._sessions):
            try:
                self.release_request(req_id)
            except Exception as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error
