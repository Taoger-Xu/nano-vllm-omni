"""验证 Engine 的本地装配、Executor 替换和生命周期。"""

from unittest.mock import Mock, call

import pytest

from nano_vllm_omni.payload import StagePayload
from nano_vllm_omni.stages import (
    ARDiffusionEngine,
    ARDiffusionExecutor,
    ARDiffusionPipelineProtocol,
    ARDiffusionStepCommand,
    ARDiffusionStepResult,
)


def test_local_engine_keeps_session_until_release():
    pipeline = Mock(spec=ARDiffusionPipelineProtocol)
    pipeline.initialize_state.side_effect = lambda payload: payload.req_id
    pipeline.step_scheduler.side_effect = [False, True]
    pipeline.post_decode.return_value = StagePayload("a", 0)
    engine = ARDiffusionEngine.from_pipeline(pipeline)
    engine.initialize_request(StagePayload("a", 0))
    assert not engine.execute_step(ARDiffusionStepCommand("a", 0, 0)).chunk_finished
    result = engine.execute_step(ARDiffusionStepCommand("a", 0, 1))
    assert result.payload is pipeline.post_decode.return_value
    pipeline.close_session.assert_not_called()
    engine.release_request("a")
    pipeline.close_session.assert_called_once_with("a")
    engine.initialize_request(StagePayload("b", 0))
    engine.shutdown()
    assert pipeline.close_session.call_args_list == [call("a"), call("b")]


def test_injected_executor_and_shutdown():
    executor = Mock(spec=ARDiffusionExecutor)
    executor.execute_step.return_value = ARDiffusionStepResult(False)
    engine = ARDiffusionEngine(executor=executor)
    payload = StagePayload("a", 0)
    command = ARDiffusionStepCommand("a", 0, 0)
    engine.initialize_request(payload)
    assert engine.execute_step(command) is executor.execute_step.return_value
    engine.release_request("a")
    engine.shutdown()
    engine.shutdown()
    engine.release_request("a")
    with pytest.raises(RuntimeError, match="已关闭"):
        engine.initialize_request(payload)
    with pytest.raises(RuntimeError, match="已关闭"):
        engine.execute_step(command)
    assert executor.method_calls == [
        call.initialize_request(payload), call.execute_step(command),
        call.release_request("a"), call.shutdown(),
    ]


def test_shutdown_error_propagates_without_repeating_cleanup():
    executor = Mock(spec=ARDiffusionExecutor)
    executor.shutdown.side_effect = RuntimeError("关闭失败")
    engine = ARDiffusionEngine(executor)
    with pytest.raises(RuntimeError, match="关闭失败"):
        engine.shutdown()
    engine.shutdown()
    executor.shutdown.assert_called_once()
