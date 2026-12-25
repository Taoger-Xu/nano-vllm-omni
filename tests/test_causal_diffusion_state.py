"""验证 Stage 和 Runner 之间的单步数据契约。"""

from dataclasses import FrozenInstanceError

import pytest

from nano_vllm_omni.payload import StagePayload
from nano_vllm_omni.stages import (
    ARDiffusionSession,
    ARDiffusionStepCommand,
    ARDiffusionStepResult,
    CausalDiffusionRequestState,
)


def test_command_is_immutable_snapshot():
    state = CausalDiffusionRequestState("a", num_chunks=3, num_steps=4)
    command = state.make_command()
    state.step_in_chunk += 1
    assert command == ARDiffusionStepCommand("a", 0, 0)
    assert state.make_command() == ARDiffusionStepCommand("a", 0, 1)
    with pytest.raises(FrozenInstanceError):
        command.step_in_chunk = 2


@pytest.mark.parametrize("chunk, step", [(-1, 0), (3, 0), (0, -1), (0, 4)])
def test_invalid_progress_cannot_be_dispatched(chunk, step):
    state = CausalDiffusionRequestState("a", 3, 4, chunk, step)
    with pytest.raises(ValueError):
        state.make_command()


def test_chunk_result_and_session_across_boundary():
    state = CausalDiffusionRequestState("a", 3, 4, step_in_chunk=3)
    session = ARDiffusionSession("a", model_state={"history": [4]})
    payload = StagePayload(req_id="a", stage_id=0, is_finished=False)
    result = ARDiffusionStepResult(chunk_finished=True, payload=payload)
    assert result.payload is payload
    assert not result.payload.is_finished

    state.chunk_idx += 1
    state.step_in_chunk = 0
    assert state.make_command() == ARDiffusionStepCommand(session.req_id, 1, 0)
    assert session.model_state["history"] == [4]
    assert ARDiffusionStepResult(chunk_finished=False).payload is None


def test_result_requires_payload_exactly_at_chunk_boundary():
    with pytest.raises(ValueError):
        ARDiffusionStepResult(chunk_finished=True)
    with pytest.raises(ValueError):
        ARDiffusionStepResult(chunk_finished=False, payload=StagePayload("a", 0))
