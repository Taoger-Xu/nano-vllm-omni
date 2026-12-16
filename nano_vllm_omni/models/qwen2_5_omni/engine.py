"""Qwen2.5-Omni-3B 端到端引擎封装：将真实权重接入 3-Stage Orchestrator 流水线。"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch

from nano_vllm_omni.config import PipelineConfig
from nano_vllm_omni.models.qwen2_5_omni.paged_backend import HFQwen25PagedBackend
from nano_vllm_omni.models.qwen2_5_omni.pipeline import (
    QWEN25_TALKER_EOS_TOKEN_ID,
    QWEN25_THINKER_EOS_TOKEN_ID,
    build_qwen25_omni_pipeline_config,
)
from nano_vllm_omni.models.qwen2_5_omni.processor import (
    Qwen25Talker2Token2WavProcessor,
    Qwen25Thinker2TalkerProcessor,
)
from nano_vllm_omni.orchestrator import Orchestrator
from nano_vllm_omni.payload import StagePayload
from nano_vllm_omni.stages.ar import ARModelRunner, ARStage, KVCacheConfig, PagedKVCache
from nano_vllm_omni.stages.gen_stage import GenStage


@dataclass
class Qwen25OmniRequest:
    """Qwen2.5-Omni-3B 专属全模态请求：支持文本、图像（PIL/ndarray）与音频（16kHz 1D ndarray）。"""

    prompt: str
    images: list[Any] | None = None
    audios: list[Any] | None = None
    speaker: str = "Chelsie"


@dataclass
class Qwen25OmniResult:
    """Qwen2.5-Omni-3B 单条请求的生成结果与性能指标。"""

    req_id: str
    text: str
    text_token_ids: list[int]
    audio: torch.Tensor
    sample_rate: int
    ttft_s: float
    ttfp_s: float
    e2e_s: float
    rtf: float


# 向后兼容别名（新代码统一使用全局唯一的 Qwen25OmniRequest / Qwen25OmniResult）
OmniRequest = Qwen25OmniRequest
GenerationResult = Qwen25OmniResult


class Qwen25OmniEngine:
    """基于 nano-vllm-omni 三阶段骨架驱动真实 Qwen2.5-Omni-3B 权重的推理引擎。"""

    def __init__(
        self,
        model_path: str,
        pipeline_config: PipelineConfig | None = None,
        thinker_kv_blocks: int = 128,
        talker_kv_blocks: int = 128,
        chunk_ramp: tuple[int, ...] = (12, 24, 50),
        left_context: int = 12,
    ) -> None:
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

        self.config = pipeline_config or build_qwen25_omni_pipeline_config(model_path)
        self.device = torch.device(self.config.device)
        self.dtype = getattr(torch, self.config.dtype)

        self.hf_processor = Qwen2_5OmniProcessor.from_pretrained(model_path)
        self.hf_model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_path,
            dtype=self.dtype,
        ).to(self.device)
        self.hf_model.eval()

        # ---------- Stage 0: Thinker (ARStage + PagedKVCache + Prefix Caching) ----------
        thinker_cfg = self.hf_model.config.thinker_config.text_config
        s0_cfg = self.config.get_stage(0)
        thinker_mrope = (thinker_cfg.rope_scaling or {}).get("mrope_section")
        thinker_kv = PagedKVCache(
            KVCacheConfig(
                num_layers=thinker_cfg.num_hidden_layers,
                num_blocks=thinker_kv_blocks,
                block_size=s0_cfg.kvcache_block_size,
                num_kv_heads=thinker_cfg.num_key_value_heads,
                head_dim=thinker_cfg.hidden_size // thinker_cfg.num_attention_heads,
                dtype=self.dtype,
                device=self.device,
            )
        )
        thinker_backbone = getattr(
            self.hf_model.thinker.model,
            "language_model",
            self.hf_model.thinker.model,
        )
        thinker_full_cfg = self.hf_model.config.thinker_config
        image_token_id = (
            getattr(thinker_full_cfg, "image_token_index", None)
            or getattr(thinker_full_cfg, "image_token_id", 151655)
        )
        audio_token_id = (
            getattr(thinker_full_cfg, "audio_token_index", None)
            or getattr(thinker_full_cfg, "audio_token_id", 151646)
        )
        thinker_backend = HFQwen25PagedBackend(
            backbone=thinker_backbone,
            lm_head=self.hf_model.thinker.lm_head,
            model_stage="thinker",
            num_q_heads=thinker_cfg.num_attention_heads,
            num_kv_heads=thinker_cfg.num_key_value_heads,
            head_dim=thinker_cfg.hidden_size // thinker_cfg.num_attention_heads,
            mrope_section=thinker_mrope,
            emit_aux_hidden=True,
            image_token_id=int(image_token_id),
            audio_token_id=int(audio_token_id),
            image_encoder_fn=self._encode_images,
            audio_encoder_fn=self._encode_audios,
        )
        self.stage0 = ARStage(
            config=s0_cfg,
            model_runner=ARModelRunner(thinker_backend, thinker_kv),
            num_kvcache_blocks=thinker_kv_blocks,
            eos_token_id=QWEN25_THINKER_EOS_TOKEN_ID,
            enable_prefix_caching=True,
        )

        # ---------- Stage 1: Talker (ARStage + PagedKVCache, 关闭前缀缓存) ----------
        talker_cfg = self.hf_model.config.talker_config
        s1_cfg = self.config.get_stage(1)
        talker_mrope = (talker_cfg.rope_scaling or {}).get("mrope_section")
        talker_kv = PagedKVCache(
            KVCacheConfig(
                num_layers=talker_cfg.num_hidden_layers,
                num_blocks=talker_kv_blocks,
                block_size=s1_cfg.kvcache_block_size,
                num_kv_heads=talker_cfg.num_key_value_heads,
                head_dim=talker_cfg.hidden_size // talker_cfg.num_attention_heads,
                dtype=self.dtype,
                device=self.device,
            )
        )
        talker_backend = HFQwen25PagedBackend(
            backbone=self.hf_model.talker.model,
            lm_head=self.hf_model.talker.codec_head,
            model_stage="talker",
            num_q_heads=talker_cfg.num_attention_heads,
            num_kv_heads=talker_cfg.num_key_value_heads,
            head_dim=talker_cfg.hidden_size // talker_cfg.num_attention_heads,
            mrope_section=talker_mrope,
            emit_aux_hidden=False,
            input_proj=self.hf_model.talker.thinker_to_talker_proj,
        )
        self.stage1 = ARStage(
            config=s1_cfg,
            model_runner=ARModelRunner(talker_backend, talker_kv),
            num_kvcache_blocks=talker_kv_blocks,
            eos_token_id=QWEN25_TALKER_EOS_TOKEN_ID,
            enable_prefix_caching=False,
        )

        # ---------- Stage 2: Token2Wav (GenStage 声码器) ----------
        # Token2Wav 的 ODE 求解器与 BigVGAN 在 HF 默认以 float32 运行
        self.hf_model.token2wav.float()
        s2_cfg = self.config.get_stage(2)
        self.stage2 = GenStage(config=s2_cfg, decode_fn=self._decode_token2wav_batch)

        # ---------- 跨 Stage 处理器与 Orchestrator ----------
        proj_module = self.hf_model.talker.thinker_to_talker_proj
        thinker_embed = thinker_backbone.embed_tokens
        tts_bos_id = getattr(talker_cfg, "tts_text_start_token_id", None)
        tts_eos_id = getattr(talker_cfg, "tts_text_end_token_id", None)
        tts_pad_id = getattr(talker_cfg, "tts_text_pad_token_id", None)

        def _proj_special(tid: int | None) -> torch.Tensor | None:
            if tid is None:
                return None
            with torch.inference_mode():
                emb = thinker_embed(torch.tensor([tid], dtype=torch.long, device=self.device))
                return proj_module(emb.to(dtype=self.dtype))

        self.orchestrator = Orchestrator(
            pipeline_config=self.config,
            stages={0: self.stage0, 1: self.stage1, 2: self.stage2},
            processors={
                (0, 1): Qwen25Thinker2TalkerProcessor(
                    target_stage_id=1,
                    thinker_to_talker_proj=proj_module,
                    talker_embed_tokens=self.hf_model.talker.model.embed_tokens,
                    tts_bos_embed=_proj_special(tts_bos_id),
                    tts_eos_embed=_proj_special(tts_eos_id),
                    tts_pad_embed=_proj_special(tts_pad_id),
                ),
                (1, 2): Qwen25Talker2Token2WavProcessor(
                    target_stage_id=2,
                    chunk_ramp=chunk_ramp,
                    left_context=left_context,
                ),
            },
        )
        self._req_counter = 0

    @torch.inference_mode()
    def _decode_token2wav_batch(self, batch: list[StagePayload]) -> list[StagePayload]:
        """调用 Qwen2.5-Omni 的 Token2Wav 声码器将音频 codec token 还原为 24kHz 波形。"""
        outputs: list[StagePayload] = []
        for item in batch:
            speaker = item.metadata.get("speaker", "Chelsie")
            left_ctx = int(item.metadata.get("left_context_len", 0))
            if not item.token_ids:
                wav = torch.zeros(0, dtype=torch.float32)
            else:
                codes = torch.tensor(
                    [item.token_ids], dtype=torch.long, device=self.device
                )
                spk_info = self.hf_model.speaker_map[speaker]
                t2w_dtype = next(self.hf_model.token2wav.parameters()).dtype
                wav_full = self.hf_model.token2wav(
                    codes,
                    conditioning=spk_info["cond"].to(self.device, t2w_dtype),
                    reference_mel=spk_info["ref_mel"].to(self.device, t2w_dtype),
                )
                wav_1d = wav_full.detach().float().cpu().reshape(-1)
                # 裁掉左上下文对应的前缀采样点（每个 codec token 对应固定比例采样点）
                if left_ctx > 0 and len(item.token_ids) > 0:
                    samples_per_tok = wav_1d.numel() // len(item.token_ids)
                    wav = wav_1d[left_ctx * samples_per_tok :]
                else:
                    wav = wav_1d

            outputs.append(
                StagePayload(
                    req_id=item.req_id,
                    stage_id=2,
                    chunk_idx=item.chunk_idx,
                    is_finished=item.is_finished,
                    token_ids=list(item.token_ids),
                    tensors={"audio.waveform": wav},
                    metadata={"sample_rate": 24000, "speaker": speaker},
                )
            )
        return outputs

    @torch.inference_mode()
    def _encode_images(self, mm_data: dict[str, Any]) -> torch.Tensor:
        """调用 Thinker 的视觉编码器，返回展平后的视觉特征 [N_img, H_thinker]。"""
        pixel_values = mm_data["pixel_values"].to(self.device, self.dtype)
        grid_thw = mm_data["image_grid_thw"].to(self.device)
        thinker_model = self.hf_model.thinker.model
        if hasattr(self.hf_model.thinker, "get_image_features"):
            out = self.hf_model.thinker.get_image_features(pixel_values, grid_thw)
        elif hasattr(thinker_model, "get_image_features"):
            out = thinker_model.get_image_features(pixel_values, grid_thw)
        else:
            out = thinker_model.visual(pixel_values, grid_thw=grid_thw)

        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            out = out.pooler_output
        if isinstance(out, (tuple, list)):
            return torch.cat([t.reshape(-1, t.shape[-1]) for t in out], dim=0)
        return out.reshape(-1, out.shape[-1])

    @torch.inference_mode()
    def _encode_audios(self, mm_data: dict[str, Any]) -> torch.Tensor:
        """调用 Thinker 的音频编码器，返回展平后的音频特征 [N_aud, H_thinker]。"""
        input_features = mm_data["input_features"].to(self.device, self.dtype)
        feat_mask = mm_data.get("feature_attention_mask")
        feat_lengths = feat_mask.sum(-1).to(self.device) if feat_mask is not None else None
        thinker_model = self.hf_model.thinker.model

        if hasattr(self.hf_model.thinker, "get_audio_features"):
            out = self.hf_model.thinker.get_audio_features(
                input_features,
                feature_attention_mask=feat_mask.to(self.device) if feat_mask is not None else None,
                audio_feature_lengths=feat_lengths,
            )
        elif hasattr(thinker_model, "get_audio_features"):
            out = thinker_model.get_audio_features(
                input_features,
                feature_attention_mask=feat_mask.to(self.device) if feat_mask is not None else None,
                audio_feature_lengths=feat_lengths,
            )
        else:
            out = thinker_model.audio_tower(input_features)

        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            out = out.pooler_output
        if hasattr(out, "last_hidden_state"):
            out = out.last_hidden_state
        if isinstance(out, (tuple, list)):
            return torch.cat([t.reshape(-1, t.shape[-1]) for t in out], dim=0)
        return out.reshape(-1, out.shape[-1])

    def _build_multimodal_inputs(
        self, req: Qwen25OmniRequest
    ) -> tuple[list[int], dict[str, Any] | None]:
        """构造对话模板并调用 HF Processor 生成 token_ids 与多模态特征张量。"""
        user_content: list[dict[str, Any]] = []
        if req.images:
            for img in req.images:
                user_content.append({"type": "image", "image": img})
        if req.audios:
            for aud in req.audios:
                user_content.append({"type": "audio", "audio": aud})
        user_content.append({"type": "text", "text": req.prompt})

        conversation = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "You are Qwen, a virtual human developed by the Qwen Team, "
                            "Alibaba Group, capable of perceiving auditory and visual inputs, "
                            "as well as generating text and speech."
                        ),
                    }
                ],
            },
            {"role": "user", "content": user_content},
        ]
        text = self.hf_processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )
        proc_kwargs: dict[str, Any] = {"text": text, "return_tensors": "pt"}
        if req.images:
            proc_kwargs["images"] = req.images
        if req.audios:
            proc_kwargs["audio"] = req.audios

        encoded = self.hf_processor(**proc_kwargs)
        token_ids = encoded["input_ids"][0].tolist()

        mm_keys = ("pixel_values", "image_grid_thw", "input_features", "feature_attention_mask")
        mm_data = {k: encoded[k] for k in mm_keys if k in encoded and encoded[k] is not None}
        return token_ids, (mm_data or None)

    def generate_batch(self, requests: list[Qwen25OmniRequest]) -> list[Qwen25OmniResult]:
        """并发提交多条全模态请求，通过 Continuous Batching 统一推进 3-Stage 流水线。"""
        if not requests:
            return []

        req_ids: list[str] = []
        text_tokens: dict[str, list[int]] = {}
        audio_chunks: dict[str, list[torch.Tensor]] = {}
        ttft_map: dict[str, float | None] = {}
        ttfp_map: dict[str, float | None] = {}
        finish_map: dict[str, float | None] = {}

        for req in requests:
            self._req_counter += 1
            req_id = f"req-{self._req_counter}"
            req_ids.append(req_id)
            text_tokens[req_id] = []
            audio_chunks[req_id] = []
            ttft_map[req_id] = None
            ttfp_map[req_id] = None
            finish_map[req_id] = None

            prompt_ids, mm_data = self._build_multimodal_inputs(req)
            self.orchestrator.submit(
                StagePayload(
                    req_id=req_id,
                    stage_id=0,
                    token_ids=prompt_ids,
                    multi_modal_data=mm_data,
                    metadata={"speaker": req.speaker},
                )
            )

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        for out in self.orchestrator.run_until_complete():
            rid = out.req_id
            if rid not in text_tokens:
                continue
            now = time.perf_counter() - t0
            if out.modality == "text":
                if ttft_map[rid] is None:
                    ttft_map[rid] = now
                text_tokens[rid].extend(out.token_ids)
            elif out.modality == "audio":
                if out.audio is not None and out.audio.numel() > 0:
                    if ttfp_map[rid] is None:
                        ttfp_map[rid] = now
                    audio_chunks[rid].append(out.audio)
                if out.finished:
                    finish_map[rid] = now

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        total_s = time.perf_counter() - t0

        results: list[Qwen25OmniResult] = []
        for rid in req_ids:
            e2e_s = finish_map[rid] or total_s
            full_audio = (
                torch.cat(audio_chunks[rid], dim=0)
                if audio_chunks[rid]
                else torch.zeros(0)
            )
            duration_s = full_audio.numel() / 24000.0
            rtf = e2e_s / duration_s if duration_s > 0 else float("inf")
            decoded_text = self.hf_processor.tokenizer.decode(
                text_tokens[rid], skip_special_tokens=True
            )
            results.append(
                Qwen25OmniResult(
                    req_id=rid,
                    text=decoded_text,
                    text_token_ids=text_tokens[rid],
                    audio=full_audio,
                    sample_rate=24000,
                    ttft_s=ttft_map[rid] or e2e_s,
                    ttfp_s=ttfp_map[rid] or e2e_s,
                    e2e_s=e2e_s,
                    rtf=rtf,
                )
            )
        return results

    def generate(
        self,
        prompt: str,
        speaker: str = "Chelsie",
        images: list[Any] | None = None,
        audios: list[Any] | None = None,
    ) -> Qwen25OmniResult:
        """提交单条全模态请求（文本 / 图文 / 语音混合），驱动 3-Stage 流水线。"""
        return self.generate_batch(
            [Qwen25OmniRequest(prompt=prompt, images=images, audios=audios, speaker=speaker)]
        )[0]
