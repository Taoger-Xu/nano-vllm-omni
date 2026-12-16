"""单元测试：验证 Stage 抽象、Connector、Processor 与 Orchestrator。"""

from __future__ import annotations

import torch

from nano_vllm_omni.config import PipelineConfig, StageConfig, StageExecutionType
from nano_vllm_omni.orchestrator import Orchestrator
from nano_vllm_omni.payload import StageOutput, StagePayload
from nano_vllm_omni.processor import TokenChunkRampProcessor
from nano_vllm_omni.stages.base import BaseStage
from nano_vllm_omni.stages.diffusion_stage import DiffusionRequestState, DiffusionStage
from nano_vllm_omni.stages.gen_stage import GenStage


class DummyTokenStage(BaseStage):
    """极简逐 token 生成 Stage，用于在接入 PagedAttention 之前模拟 AR 阶段。"""

    def __init__(self, config: StageConfig, tokens_per_step: int = 1, total_tokens: int = 6) -> None:
        super().__init__(config)
        self.tokens_per_step = tokens_per_step
        self.total_tokens = total_tokens
        self._active: dict[str, int] = {}         # req_id -> 已生成 token 数量
        self._upstream_done: dict[str, bool] = {} # req_id -> 上游是否已结束

    def add_request(self, payload: StagePayload) -> None:
        self._active[payload.req_id] = 0
        self._upstream_done[payload.req_id] = payload.is_finished

    def update_request(self, payload: StagePayload) -> None:
        if payload.req_id in self._active:
            self._upstream_done[payload.req_id] = payload.is_finished

    def step(self) -> list[StageOutput]:
        outputs: list[StageOutput] = []
        finished_reqs: list[str] = []
        for req_id, count in list(self._active.items()):
            new_tokens = [
                self.stage_id * 100 + count + i for i in range(self.tokens_per_step)
            ]
            new_count = count + len(new_tokens)
            self._active[req_id] = new_count
            done = new_count >= self.total_tokens and self._upstream_done.get(req_id, True)
            outputs.append(
                StageOutput(
                    req_id=req_id,
                    stage_id=self.stage_id,
                    payload=StagePayload(
                        req_id=req_id,
                        stage_id=self.stage_id,
                        chunk_idx=count,
                        is_finished=done,
                        token_ids=new_tokens,
                        metadata={"text": f"t{count}"},
                    ),
                    finished=done,
                )
            )
            if done:
                finished_reqs.append(req_id)

        for req_id in finished_reqs:
            self._active.pop(req_id, None)
            self._upstream_done.pop(req_id, None)
        return outputs

    def has_pending(self) -> bool:
        return bool(self._active)

    def abort(self, req_id: str) -> None:
        self._active.pop(req_id, None)
        self._upstream_done.pop(req_id, None)


def _dummy_vocoder_decode(batch: list[StagePayload]) -> list[StagePayload]:
    results: list[StagePayload] = []
    for item in batch:
        left_ctx = int(item.metadata.get("left_context_len", 0))
        valid_len = max(0, len(item.token_ids) - left_ctx)
        # 每个有效 codec token 解码出 10 个音频采样点
        waveform = torch.ones(valid_len * 10, dtype=torch.float32) * float(item.chunk_idx + 1)
        results.append(
            StagePayload(
                req_id=item.req_id,
                stage_id=item.stage_id,
                chunk_idx=item.chunk_idx,
                is_finished=item.is_finished,
                token_ids=list(item.token_ids),
                tensors={"audio.waveform": waveform},
                metadata={"sample_rate": 24000, "left_context_len": left_ctx},
            )
        )
    return results


def _build_3stage_pipeline(async_chunk: bool) -> PipelineConfig:
    return PipelineConfig(
        model_path="dummy/qwen2.5-omni-3b",
        model_arch="DummyOmni",
        async_chunk=async_chunk,
        stages=(
            StageConfig(
                stage_id=0,
                model_stage="thinker",
                execution_type=StageExecutionType.AR,
                input_sources=(),
                final_output=True,
                final_output_type="text",
            ),
            StageConfig(
                stage_id=1,
                model_stage="talker",
                execution_type=StageExecutionType.AR,
                input_sources=(0,),
            ),
            StageConfig(
                stage_id=2,
                model_stage="token2wav",
                execution_type=StageExecutionType.GENERATION,
                input_sources=(1,),
                final_output=True,
                final_output_type="audio",
            ),
        ),
    )


def test_3stage_sync_pipeline() -> None:
    cfg = _build_3stage_pipeline(async_chunk=False)
    stages = {
        0: DummyTokenStage(cfg.get_stage(0), tokens_per_step=1, total_tokens=4),
        1: DummyTokenStage(cfg.get_stage(1), tokens_per_step=2, total_tokens=6),
        2: GenStage(cfg.get_stage(2), decode_fn=_dummy_vocoder_decode),
    }
    processors = {
        (1, 2): TokenChunkRampProcessor(target_stage_id=2, chunk_ramp=(2, 4), left_context=1),
    }
    orch = Orchestrator(cfg, stages=stages, processors=processors)
    orch.submit(StagePayload(req_id="req-sync", stage_id=0, token_ids=[1, 2, 3]))

    outputs = list(orch.run_until_complete())
    text_outs = [o for o in outputs if o.modality == "text"]
    audio_outs = [o for o in outputs if o.modality == "audio"]

    assert len(text_outs) == 4
    assert text_outs[-1].finished is True
    # 同步模式下，Stage 2 一次性收到整句 6 个 codec token（对应 60 个采样点）
    assert len(audio_outs) == 1
    assert audio_outs[0].finished is True
    assert audio_outs[0].audio is not None
    assert audio_outs[0].audio.shape == (60,)
    assert audio_outs[0].sample_rate == 24000


def test_3stage_async_chunk_streaming_and_ramp() -> None:
    cfg = _build_3stage_pipeline(async_chunk=True)
    stages = {
        0: DummyTokenStage(cfg.get_stage(0), tokens_per_step=1, total_tokens=6),
        1: DummyTokenStage(cfg.get_stage(1), tokens_per_step=1, total_tokens=7),
        2: GenStage(cfg.get_stage(2), decode_fn=_dummy_vocoder_decode),
    }
    processors = {
        # 分块递增：第 0 块 2 个 token（左上下文 0），第 1 块 4 个（左上下文 1），尾块 1 个（左上下文 1）
        (1, 2): TokenChunkRampProcessor(target_stage_id=2, chunk_ramp=(2, 4), left_context=1),
    }
    orch = Orchestrator(cfg, stages=stages, processors=processors)
    orch.submit(StagePayload(req_id="req-stream", stage_id=0, token_ids=[1, 2]))

    timeline: list[tuple[str, int, bool]] = []
    audio_lengths: list[int] = []
    for out in orch.run_until_complete():
        timeline.append((out.modality, out.chunk_idx, out.finished))
        if out.modality == "audio":
            assert out.audio is not None
            audio_lengths.append(int(out.audio.numel()))

    # 验证首包音频在 Thinker 文本生成结束之前就已经吐出（证明流式重叠生效）
    first_audio_pos = next(i for i, (m, _, _) in enumerate(timeline) if m == "audio")
    text_finish_pos = next(i for i, (m, _, fin) in enumerate(timeline) if m == "text" and fin)
    assert first_audio_pos < text_finish_pos

    # 验证分块大小依次为 2（20 采样点）、4（40 采样点）、尾块 1（10 采样点）
    assert audio_lengths == [20, 40, 10]
    audio_events = [e for e in timeline if e[0] == "audio"]
    assert audio_events[-1][2] is True


def test_ar_to_diffusion_heterogeneous_pipeline() -> None:
    cfg = PipelineConfig(
        model_path="dummy/ar-dit",
        model_arch="DummyARDiffusion",
        async_chunk=False,
        stages=(
            StageConfig(
                stage_id=0,
                model_stage="prompt_rewriter",
                execution_type=StageExecutionType.AR,
                input_sources=(),
                final_output=True,
                final_output_type="text",
            ),
            StageConfig(
                stage_id=1,
                model_stage="dit",
                execution_type=StageExecutionType.DIFFUSION,
                input_sources=(0,),
                final_output=True,
                final_output_type="image",
            ),
        ),
    )

    def prepare_fn(state: DiffusionRequestState) -> None:
        state.latents = torch.zeros(1, 4, 8, 8)

    def denoise_step_fn(batch: list[DiffusionRequestState]) -> None:
        for state in batch:
            assert state.latents is not None
            state.latents = state.latents + 1.0

    def decode_fn(state: DiffusionRequestState) -> StagePayload:
        assert state.latents is not None
        return StagePayload(
            req_id=state.req_id,
            stage_id=1,
            is_finished=True,
            tensors={"image": state.latents * 2.0},
        )

    stages = {
        0: DummyTokenStage(cfg.get_stage(0), tokens_per_step=1, total_tokens=2),
        1: DiffusionStage(
            cfg.get_stage(1),
            prepare_fn=prepare_fn,
            denoise_step_fn=denoise_step_fn,
            decode_fn=decode_fn,
            default_num_steps=3,
        ),
    }
    orch = Orchestrator(cfg, stages=stages)
    orch.submit(StagePayload(req_id="req-img", stage_id=0, token_ids=[10]))

    outputs = list(orch.run_until_complete())
    img_outs = [o for o in outputs if o.modality == "image"]
    assert len(img_outs) == 1
    assert img_outs[0].finished is True
    # 3 步去噪（每步 +1.0）再经 decode_fn 乘以 2.0，最终应全为 6.0
    assert torch.allclose(img_outs[0].image, torch.full((1, 4, 8, 8), 6.0))


def test_abort_clears_all_stages() -> None:
    cfg = _build_3stage_pipeline(async_chunk=True)
    stages = {
        0: DummyTokenStage(cfg.get_stage(0), tokens_per_step=1, total_tokens=10),
        1: DummyTokenStage(cfg.get_stage(1), tokens_per_step=1, total_tokens=10),
        2: GenStage(cfg.get_stage(2), decode_fn=_dummy_vocoder_decode),
    }
    orch = Orchestrator(cfg, stages=stages)
    orch.submit(StagePayload(req_id="req-abort", stage_id=0, token_ids=[1]))

    # 先推进 2 步再中止请求
    orch.step()
    orch.step()
    orch.abort("req-abort")

    assert not orch.has_pending()
    assert list(orch.run_until_complete()) == []


def test_diffusion_video_output_with_timesteps_and_generator() -> None:
    """验证 DiffusionRequestState.timesteps/generator 与 OmniOutput.video/fps 全链路透传。"""
    cfg = PipelineConfig(
        model_path="dummy/lingbot-video-1.3b",
        model_arch="DummyVideoDiT",
        stages=(
            StageConfig(
                stage_id=0,
                model_stage="video_dit",
                execution_type=StageExecutionType.DIFFUSION,
                input_sources=(),
                final_output=True,
                final_output_type="video",
            ),
        ),
    )

    observed_timesteps: list[float] = []

    def prepare_fn(state: DiffusionRequestState) -> None:
        state.generator = torch.Generator().manual_seed(42)
        state.timesteps = torch.tensor([1000.0, 500.0, 250.0], dtype=torch.float32)
        state.latents = torch.randn((1, 4, 3, 4, 4), generator=state.generator)

    def denoise_step_fn(batch: list[DiffusionRequestState]) -> None:
        for state in batch:
            t = state.current_timestep
            assert t is not None
            observed_timesteps.append(float(t.item()))
            assert state.latents is not None
            state.latents = state.latents * 0.5

    def decode_fn(state: DiffusionRequestState) -> StagePayload:
        assert state.latents is not None
        frames = torch.zeros((9, 16, 16, 3), dtype=torch.float32)
        return StagePayload(
            req_id=state.req_id,
            stage_id=0,
            is_finished=True,
            tensors={"video": frames},
            metadata={"fps": 24},
        )

    stage = DiffusionStage(
        cfg.get_stage(0),
        prepare_fn=prepare_fn,
        denoise_step_fn=denoise_step_fn,
        decode_fn=decode_fn,
        default_num_steps=3,
    )
    orch = Orchestrator(cfg, stages={0: stage})
    orch.submit(StagePayload(req_id="req-vid", stage_id=0, metadata={"num_inference_steps": 3}))

    outputs = list(orch.run_until_complete())
    assert len(outputs) == 1
    out = outputs[0]
    assert out.modality == "video"
    assert out.finished is True
    assert out.fps == 24
    assert out.video is not None and out.video.shape == (9, 16, 16, 3)
    assert observed_timesteps == [1000.0, 500.0, 250.0]


def test_config_to_json_dict_and_payload_key_contracts() -> None:
    """验证 PipelineConfig.to_json_dict() 纯 JSON 序列化以及 Payload 显式键名契约。"""
    import json

    from nano_vllm_omni.models.qwen2_5_omni import build_qwen25_omni_pipeline_config
    from nano_vllm_omni.payload import PayloadMetaKeys, PayloadTensorKeys

    cfg = build_qwen25_omni_pipeline_config("dummy/qwen25-omni", async_chunk=True)
    as_dict = cfg.to_json_dict()
    serialized = json.dumps(as_dict)
    reloaded = json.loads(serialized)

    assert reloaded["model_path"] == "dummy/qwen25-omni"
    assert reloaded["async_chunk"] is True
    assert reloaded["stages"][0]["execution_type"] == "ar"
    assert reloaded["stages"][2]["execution_type"] == "generation"
    assert PayloadTensorKeys.VIDEO == "video"
    assert PayloadMetaKeys.NUM_INFERENCE_STEPS == "num_inference_steps"


def test_diffusion_transformer_protocol_structural_typing() -> None:
    """验证普通 nn.Module 无需继承即可满足 DiffusionTransformerProtocol 契约。"""
    import torch.nn as nn

    from nano_vllm_omni import DiffusionTransformerProtocol

    class TinyDummyDiT(nn.Module):
        def forward(
            self,
            hidden_states: torch.Tensor,
            timestep: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            encoder_attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return hidden_states * 0.5

    model = TinyDummyDiT()
    assert isinstance(model, DiffusionTransformerProtocol)
    out = model(
        hidden_states=torch.ones(1, 16, 3, 4, 4),
        timestep=torch.tensor([500.0]),
        encoder_hidden_states=torch.zeros(1, 8, 32),
    )
    assert out.shape == (1, 16, 3, 4, 4)


def test_orchestrator_stage_trace_records_steps_and_resets() -> None:
    """验证 Orchestrator 内置 StageTrace 能准确统计各 Stage 步数、产出数与重置。"""
    import json

    cfg = _build_3stage_pipeline(async_chunk=False)
    stages = {
        0: DummyTokenStage(cfg.get_stage(0), tokens_per_step=2, total_tokens=4),
        1: DummyTokenStage(cfg.get_stage(1), tokens_per_step=2, total_tokens=4),
        2: GenStage(cfg.get_stage(2), decode_fn=_dummy_vocoder_decode),
    }
    orch = Orchestrator(cfg, stages=stages)
    orch.submit(StagePayload(req_id="req-trace", stage_id=0, token_ids=[1]))
    list(orch.run_until_complete())

    summary = orch.trace_summary()
    assert json.loads(json.dumps(summary)) is not None
    assert summary[0]["step_count"] == 2
    assert summary[1]["step_count"] == 2
    assert summary[2]["step_count"] == 1
    assert summary[2]["output_count"] == 1
    assert summary[0]["total_time_s"] >= 0.0

    orch.reset_traces()
    assert orch.trace_summary()[0]["step_count"] == 0
