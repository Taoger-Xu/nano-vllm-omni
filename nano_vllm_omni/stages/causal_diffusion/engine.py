"""AR-Diffusion 的 Executor 装配与生命周期管理。"""

from __future__ import annotations

from nano_vllm_omni.payload import StagePayload
from nano_vllm_omni.stages.causal_diffusion.executor import ARDiffusionExecutor
from nano_vllm_omni.stages.causal_diffusion.model_runner import ARDiffusionModelRunner
from nano_vllm_omni.stages.causal_diffusion.protocol import ARDiffusionPipelineProtocol, ModelStateT
from nano_vllm_omni.stages.causal_diffusion.state import (
    ARDiffusionStepCommand,
    ARDiffusionStepResult,
)


class ARDiffusionEngine:
    """为 Stage 提供同步执行入口，接管传入的 Executor 及其关闭职责。"""

    def __init__(self, executor: ARDiffusionExecutor) -> None:
        self._executor: ARDiffusionExecutor | None = executor

    @classmethod
    def from_pipeline(cls, pipeline: ARDiffusionPipelineProtocol[ModelStateT]) -> ARDiffusionEngine:
        """单进程模式下直接用本地 Runner 作为 Executor。"""
        return cls(executor=ARDiffusionModelRunner(pipeline))

    def _active_executor(self) -> ARDiffusionExecutor:
        if self._executor is None:
            raise RuntimeError("ARDiffusionEngine 已关闭")
        return self._executor

    def initialize_request(self, payload: StagePayload) -> None:
        """为新 Request 初始化 Session。"""
        self._active_executor().initialize_request(payload)

    def execute_step(self, command: ARDiffusionStepCommand) -> ARDiffusionStepResult:
        """执行一次 Diffusion Step，将 StepResult 返回给 Stage。"""
        return self._active_executor().execute_step(command)

    def release_request(self, req_id: str) -> None:
        """仅释放指定 Request，允许在 Engine 关闭后重复清理。"""
        if self._executor is not None:
            self._executor.release_request(req_id)

    def shutdown(self) -> None:
        """停止接收新任务，并由 Executor 统一关闭剩余 Session。"""
        executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown()
