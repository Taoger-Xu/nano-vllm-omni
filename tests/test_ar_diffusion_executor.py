"""验证 Executor Protocol 支持结构化匹配。"""

from nano_vllm_omni.payload import StagePayload
from nano_vllm_omni.stages import ARDiffusionExecutor
from nano_vllm_omni.stages.causal_diffusion import ARDiffusionStepCommand, ARDiffusionStepResult


class _RequestOnly:
    def initialize_request(self, payload: StagePayload) -> None:
        pass

    def execute_step(self, command: ARDiffusionStepCommand) -> ARDiffusionStepResult:
        return ARDiffusionStepResult(chunk_finished=False)

    def release_request(self, req_id: str) -> None:
        pass


class _LocalRunner(_RequestOnly):
    def shutdown(self) -> None:
        pass


def test_executor_requires_backend_shutdown():
    runner: ARDiffusionExecutor = _LocalRunner()
    assert isinstance(runner, ARDiffusionExecutor)
    assert not isinstance(_RequestOnly(), ARDiffusionExecutor)
