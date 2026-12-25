"""验证单 Stage 的 AR-Diffusion 调度、流式输出和资源回收。"""

from unittest.mock import Mock, call

import pytest
import torch

from nano_vllm_omni.config import PipelineConfig, StageConfig, StageExecutionType
from nano_vllm_omni.orchestrator import Orchestrator
from nano_vllm_omni.payload import PayloadMetaKeys, PayloadTensorKeys, StagePayload
from nano_vllm_omni.stages import ARDiffusionEngine, ARDiffusionPipelineProtocol, CausalDiffusionStage


def request(req_id="a", chunks=3, steps=4):
    return StagePayload(req_id, 0, metadata={
        PayloadMetaKeys.NUM_CHUNKS: chunks,
        PayloadMetaKeys.NUM_INFERENCE_STEPS: steps,
    })


@pytest.fixture
def runtime():
    pipeline = Mock(spec=ARDiffusionPipelineProtocol)
    pipeline.initialize_state.side_effect = lambda p: p.req_id
    pipeline.denoise_step.return_value = torch.tensor(1)
    config = StageConfig(0, "diffusion", StageExecutionType.DIFFUSION,
                         final_output=True, final_output_type="video")
    stage = CausalDiffusionStage(config, ARDiffusionEngine.from_pipeline(pipeline), default_num_steps=2)
    topology = PipelineConfig("", "Mock", (config,), device="cpu")
    return Orchestrator(topology, {0: stage}), stage, pipeline


def test_stream_three_chunks(runtime):
    omni, stage, pipeline = runtime
    pipeline.step_scheduler.side_effect = [False, False, False, True] * 3
    pipeline.post_decode.side_effect = [
        StagePayload("a", 0, tensors={PayloadTensorKeys.VIDEO: torch.zeros(n, 2, 2, 3)},
                     metadata={PayloadMetaKeys.FPS: 24}) for n in (9, 12, 12)
    ]
    omni.submit(request())
    pipeline.initialize_state.assert_not_called()
    outputs = []
    for step in range(1, 13):
        batch = omni.step()
        assert len(batch) == int(step % 4 == 0)
        outputs.extend(batch)
        assert omni.has_pending() == (step < 12)
    assert [(o.chunk_idx, o.finished, len(o.video)) for o in outputs] == [
        (0, False, 9), (1, False, 12), (2, True, 12)
    ]
    assert all(o.fps == 24 and o.modality == "video" for o in outputs)
    assert omni.trace_summary()[0]["step_count"] == 12
    assert omni.trace_summary()[0]["output_count"] == 3
    pipeline.initialize_state.assert_called_once()
    pipeline.prepare_encode.assert_called_once_with("a")
    assert pipeline.prepare_next_chunk.call_count == 2
    assert pipeline.denoise_step.call_count == pipeline.step_scheduler.call_count == 12
    assert pipeline.post_decode.call_count == 3
    pipeline.close_session.assert_called_once_with("a")
    assert stage.step() == []


@pytest.mark.parametrize("abort_after", [1, 2])
def test_abort_and_fifo(runtime, abort_after):
    omni, _, pipeline = runtime
    pipeline.step_scheduler.side_effect = [False, True][:abort_after] + [True, True]
    pipeline.post_decode.side_effect = lambda state: StagePayload(state, 0)
    omni.submit(request("a", 2, 2))
    for name in ("b", "c", "d"):
        omni.submit(request(name, 1, 1))
    for _ in range(abort_after):
        omni.step()
    omni.abort("c")
    omni.abort("a")
    omni.abort("a")
    assert [o.req_id for o in omni.run_until_complete()] == ["b", "d"]
    assert pipeline.close_session.call_args_list == [call("a"), call("b"), call("d")]
    assert pipeline.initialize_state.call_count == 3


def test_defaults_duplicate_and_payload_flags(runtime):
    _, stage, pipeline = runtime
    pipeline.step_scheduler.side_effect = [False, True]
    pipeline.post_decode.return_value = StagePayload("a", 0, is_finished=False)
    payload = StagePayload("a", 0)
    stage.add_request(payload)
    with pytest.raises(ValueError):
        stage.add_request(payload)
    assert stage.step() == []
    assert pipeline.initialize_state.call_args.args[0].metadata[PayloadMetaKeys.NUM_INFERENCE_STEPS] == 2
    assert not payload.metadata
    with pytest.raises(ValueError):
        stage.add_request(payload)
    output, = stage.step()
    assert output.finished and output.payload.is_finished


@pytest.mark.parametrize("chunks, steps", [(0, 4), (1, -1), (True, 1), (1, 1.5)])
def test_invalid_schedule(runtime, chunks, steps):
    omni, _, pipeline = runtime
    with pytest.raises(ValueError):
        omni.submit(request("a", chunks, steps))
    assert not omni.has_pending()
    pipeline.initialize_state.assert_not_called()


@pytest.mark.parametrize("failure", ["initialize_state", "denoise_step", "post_decode"])
def test_failure_preserves_waiting_request(runtime, failure):
    omni, _, pipeline = runtime
    pipeline.step_scheduler.return_value = True
    getattr(pipeline, failure).side_effect = RuntimeError("执行失败")
    omni.submit(request("a", 1, 1))
    omni.submit(request("b", 1, 1))
    with pytest.raises(RuntimeError, match="执行失败"):
        omni.step()
    assert pipeline.close_session.call_count == int(failure != "initialize_state")
    pipeline.initialize_state.side_effect = lambda p: p.req_id
    pipeline.denoise_step.side_effect = None
    pipeline.post_decode.side_effect = lambda state: StagePayload(state, 0)
    assert [o.req_id for o in omni.run_until_complete()] == ["b"]


@pytest.mark.parametrize("steps, completed", [(1, False), (2, True)])
def test_inconsistent_scheduler_releases_session(runtime, steps, completed):
    omni, _, pipeline = runtime
    pipeline.step_scheduler.return_value = completed
    pipeline.post_decode.return_value = StagePayload("a", 0)
    omni.submit(request("a", 1, steps))
    with pytest.raises(ValueError, match="采样进度"):
        omni.step()
    assert not omni.has_pending()
    pipeline.close_session.assert_called_once_with("a")
