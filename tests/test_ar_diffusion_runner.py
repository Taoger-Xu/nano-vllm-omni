"""验证 Runner 的单步调用、Session 隔离和异常清理。"""

from unittest.mock import Mock, call

import pytest
import torch

from nano_vllm_omni.payload import StagePayload
from nano_vllm_omni.stages import (
    ARDiffusionExecutor,
    ARDiffusionModelRunner,
    ARDiffusionPipelineProtocol,
    ARDiffusionStepCommand,
)


@pytest.fixture
def pipeline():
    mock = Mock(spec=ARDiffusionPipelineProtocol)
    mock.initialize_state.side_effect = lambda payload: payload.req_id
    mock.denoise_step.return_value = torch.tensor(1)
    mock.post_decode.side_effect = lambda state: StagePayload(state, 0)
    return mock


@pytest.mark.parametrize("steps", [1, 2, 4])
def test_run_three_chunks(pipeline, steps):
    runner = ARDiffusionModelRunner(pipeline)
    assert isinstance(runner, ARDiffusionExecutor)
    runner.initialize_request(StagePayload("a", 0))
    pipeline.step_scheduler.side_effect = ([False] * (steps - 1) + [True]) * 3
    for chunk in range(3):
        for step in range(steps):
            result = runner.execute_step(ARDiffusionStepCommand("a", chunk, step))
            assert result.chunk_finished == (step == steps - 1)
            if result.chunk_finished:
                assert result.payload.chunk_idx == chunk
            else:
                assert result.payload is None
    pipeline.prepare_encode.assert_called_once_with("a")
    assert pipeline.prepare_next_chunk.call_args_list == [call("a")] * 2
    assert pipeline.denoise_step.call_count == pipeline.step_scheduler.call_count == steps * 3
    assert pipeline.post_decode.call_count == 3
    pipeline.close_session.assert_not_called()
    runner.release_request("a")
    runner.release_request("a")
    pipeline.close_session.assert_called_once_with("a")


def test_reject_duplicate_and_out_of_order_commands(pipeline):
    runner = ARDiffusionModelRunner(pipeline)
    payload = StagePayload("a", 0)
    runner.initialize_request(payload)
    with pytest.raises(ValueError):
        runner.initialize_request(payload)
    pipeline.step_scheduler.side_effect = [False, True]
    runner.execute_step(ARDiffusionStepCommand("a", 0, 0))
    for position in [(0, 0), (1, 0)]:
        with pytest.raises(ValueError):
            runner.execute_step(ARDiffusionStepCommand("a", *position))
    assert runner.execute_step(ARDiffusionStepCommand("a", 0, 1)).chunk_finished
    assert pipeline.denoise_step.call_count == 2
    runner.shutdown()


@pytest.mark.parametrize("method", ["prepare_encode", "denoise_step", "step_scheduler", "post_decode"])
def test_failure_only_closes_affected_session(pipeline, method):
    runner = ARDiffusionModelRunner(pipeline)
    for req_id in ("a", "b"):
        runner.initialize_request(StagePayload(req_id, 0))
    pipeline.step_scheduler.return_value = True
    getattr(pipeline, method).side_effect = RuntimeError("推理失败")
    with pytest.raises(RuntimeError, match="推理失败"):
        runner.execute_step(ARDiffusionStepCommand("a", 0, 0))
    runner.release_request("a")
    pipeline.close_session.assert_called_once_with("a")
    with pytest.raises(KeyError):
        runner.execute_step(ARDiffusionStepCommand("a", 0, 0))
    runner.shutdown()
    assert pipeline.close_session.call_args_list == [call("a"), call("b")]


def test_shutdown_continues_after_cleanup_error(pipeline):
    runner = ARDiffusionModelRunner(pipeline)
    for req_id in ("a", "b"):
        runner.initialize_request(StagePayload(req_id, 0))
    pipeline.close_session.side_effect = [RuntimeError("释放失败"), None]
    with pytest.raises(RuntimeError, match="释放失败"):
        runner.shutdown()
    runner.shutdown()
    assert pipeline.close_session.call_args_list == [call("a"), call("b")]
    with pytest.raises(RuntimeError, match="已关闭"):
        runner.initialize_request(StagePayload("c", 0))
