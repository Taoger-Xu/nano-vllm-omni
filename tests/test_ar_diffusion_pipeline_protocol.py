"""用独立的测试 Pipeline 验证分步执行契约。"""

from dataclasses import dataclass

import torch

from nano_vllm_omni.payload import PayloadTensorKeys, StagePayload
from nano_vllm_omni.stages import (
    ARDiffusionModelRunner,
    ARDiffusionPipelineProtocol,
    ARDiffusionStepCommand,
)


@dataclass
class _State:
    req_id: str
    latent: int = 0
    history: int = 0
    closed: bool = False


class _Pipeline:
    def initialize_state(self, payload: StagePayload) -> _State:
        return _State(payload.req_id)

    def prepare_encode(self, state: _State) -> None:
        state.latent = 0

    def prepare_next_chunk(self, state: _State) -> None:
        state.latent = 0

    def denoise_step(self, state: _State) -> torch.Tensor:
        return torch.tensor(state.latent + 1)

    def step_scheduler(self, state: _State, prediction: torch.Tensor) -> bool:
        state.latent = int(prediction.item())
        return state.latent == 4

    def post_decode(self, state: _State) -> StagePayload:
        state.history += state.latent
        return StagePayload(
            req_id=state.req_id,
            stage_id=0,
            tensors={PayloadTensorKeys.VIDEO: torch.full((1, 1, 1, 3), state.history)},
        )

    def close_session(self, state: _State) -> None:
        state.closed = True


def test_pipeline_contract_across_chunks():
    pipeline: ARDiffusionPipelineProtocol[_State] = _Pipeline()
    assert isinstance(pipeline, ARDiffusionPipelineProtocol)
    state = pipeline.initialize_state(StagePayload("a", 0))
    other = pipeline.initialize_state(StagePayload("b", 0))

    pipeline.prepare_encode(state)
    for chunk in range(3):
        if chunk:
            pipeline.prepare_next_chunk(state)
        for step in range(4):
            prediction = pipeline.denoise_step(state)
            assert pipeline.step_scheduler(state, prediction) is (step == 3)
        output = pipeline.post_decode(state)
        assert output.req_id == "a"
        assert torch.all(output.tensors[PayloadTensorKeys.VIDEO] == 4 * (chunk + 1))

    pipeline.close_session(state)
    assert state.closed
    assert other == _State("b")


def test_runner_preserves_history_across_chunks():
    runner = ARDiffusionModelRunner(_Pipeline())
    runner.initialize_request(StagePayload("a", 0))
    history = []
    for chunk in range(3):
        for step in range(4):
            result = runner.execute_step(ARDiffusionStepCommand("a", chunk, step))
            if result.payload is not None:
                video = result.payload.tensors[PayloadTensorKeys.VIDEO]
                history.append((result.payload.chunk_idx, video[0, 0, 0, 0].item()))
    runner.release_request("a")
    assert history == [(0, 4), (1, 8), (2, 12)]
