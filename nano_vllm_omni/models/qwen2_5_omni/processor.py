"""Qwen2.5-Omni 跨 Stage 输入处理器（Thinker -> Talker 与 Talker -> Token2Wav）。"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from nano_vllm_omni.payload import StageOutput, StagePayload
from nano_vllm_omni.processor import BaseStageInputProcessor, TokenChunkRampProcessor

# Qwen2.5-Omni Talker 音频码本控制符（与 vllm-omni 对齐）
TALKER_CODEC_PAD_TOKEN_ID = 8292
TALKER_CODEC_START_TOKEN_ID = 8293
TALKER_CODEC_END_TOKEN_ID = 8294


def strip_codec_boundaries(token_ids: list[int]) -> list[int]:
    """过滤 Talker 输出中的控制符（PAD/START/END），仅保留有效音频 codec ID。"""
    tids = list(token_ids)
    if tids and tids[-1] == TALKER_CODEC_END_TOKEN_ID:
        tids = tids[:-1]
    return [tid for tid in tids if 0 <= tid < TALKER_CODEC_PAD_TOKEN_ID]


@dataclass
class _ThinkerAccumState:
    prefill_hidden: torch.Tensor | None = None
    decode_hiddens: list[torch.Tensor] = field(default_factory=list)
    output_token_ids: list[int] = field(default_factory=list)
    prefill_sent: bool = False
    chunk_idx: int = 0


class Qwen25Thinker2TalkerProcessor(BaseStageInputProcessor):
    """将 Thinker 的隐藏状态投影并组装为 Talker 的条件输入 ``inputs_embeds``。

    - 同步模式（``async_chunk=False``）：等 Thinker 全部 Decode 结束后一次性投影并交接完整提词器；
    - 全链路流式模式（``async_chunk=True``）：Thinker Prefill 刚完成即刻启动 Talker Prefill，
      随后每 Decode 出 1 个字就实时投影成 ``trailing_text_chunk`` 追加给 Talker，实现边想边说。
    """

    def __init__(
        self,
        target_stage_id: int,
        thinker_to_talker_proj: nn.Module,
        talker_embed_tokens: nn.Module,
        tts_bos_embed: torch.Tensor | None = None,
        tts_eos_embed: torch.Tensor | None = None,
        tts_pad_embed: torch.Tensor | None = None,
    ) -> None:
        self.target_stage_id = target_stage_id
        self.proj = thinker_to_talker_proj
        self.talker_embed_tokens = talker_embed_tokens
        self.tts_bos_embed = tts_bos_embed
        self.tts_eos_embed = tts_eos_embed
        self.tts_pad_embed = tts_pad_embed
        self._states: dict[str, _ThinkerAccumState] = {}

    def _build_prefill_embeds(
        self,
        prefill_hidden: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """投影 Thinker Prefill 隐藏状态并在末尾拼接 codec_bos（8293）。"""
        prefill_proj = self.proj(prefill_hidden.to(device=device, dtype=dtype))
        bos_id = torch.tensor([TALKER_CODEC_START_TOKEN_ID], dtype=torch.long, device=device)
        bos_embed = self.proj(self.talker_embed_tokens(bos_id).to(dtype=dtype))
        if self.tts_bos_embed is not None:
            bos_embed = bos_embed + self.tts_bos_embed.to(device=device, dtype=dtype)
        return torch.cat([prefill_proj, bos_embed], dim=0)

    @torch.inference_mode()
    def process(
        self,
        upstream_output: StageOutput,
        async_chunk: bool = False,
    ) -> list[StagePayload]:
        req_id = upstream_output.req_id
        state = self._states.setdefault(req_id, _ThinkerAccumState())

        hidden = upstream_output.payload.tensors.get("hidden")
        state.output_token_ids.extend(upstream_output.payload.token_ids)

        device = next(self.proj.parameters()).device
        dtype = next(self.proj.parameters()).dtype

        # ==================== 全链路流式分支（Thinker 边想、Talker 边说） ====================
        if async_chunk:
            if not state.prefill_sent:
                if hidden is None:
                    return []
                inputs_embeds = self._build_prefill_embeds(hidden, device, dtype)
                state.prefill_sent = True
                state.chunk_idx = 1

                if upstream_output.finished and self.tts_eos_embed is not None:
                    init_trailing = self.tts_eos_embed.to(device=device, dtype=dtype)
                else:
                    init_trailing = torch.empty(
                        (0, inputs_embeds.shape[-1]), device=device, dtype=dtype
                    )

                meta = dict(upstream_output.payload.metadata)
                meta["streaming_trailing_input"] = True
                meta["upstream_finished"] = upstream_output.finished
                meta["trailing_text_hidden"] = init_trailing
                if self.tts_pad_embed is not None:
                    meta["tts_pad_embed"] = self.tts_pad_embed.to(device=device, dtype=dtype)

                return [
                    StagePayload(
                        req_id=req_id,
                        stage_id=self.target_stage_id,
                        chunk_idx=0,
                        is_finished=upstream_output.finished,
                        tensors={"inputs_embeds": inputs_embeds},
                        metadata=meta,
                    )
                ]

            # 后续 Decode 步：将本步新字的 hidden 实时投影成提词器增量块
            parts: list[torch.Tensor] = []
            if hidden is not None:
                parts.append(self.proj(hidden.to(device=device, dtype=dtype)))
            if upstream_output.finished and self.tts_eos_embed is not None:
                parts.append(self.tts_eos_embed.to(device=device, dtype=dtype))

            if not parts and not upstream_output.finished:
                return []

            chunk_idx = state.chunk_idx
            state.chunk_idx += 1
            tensors: dict[str, torch.Tensor] = {}
            if parts:
                tensors["trailing_text_chunk"] = torch.cat(parts, dim=0)

            return [
                StagePayload(
                    req_id=req_id,
                    stage_id=self.target_stage_id,
                    chunk_idx=chunk_idx,
                    is_finished=upstream_output.finished,
                    tensors=tensors,
                    metadata=dict(upstream_output.payload.metadata),
                )
            ]

        # ==================== 同步整包分支（等 Thinker 全部完成再交接） ====================
        if hidden is not None:
            if state.prefill_hidden is None:
                state.prefill_hidden = hidden
            else:
                state.decode_hiddens.append(hidden)

        if not upstream_output.finished or state.prefill_hidden is None:
            return []

        inputs_embeds = self._build_prefill_embeds(state.prefill_hidden, device, dtype)

        trailing_parts: list[torch.Tensor] = []
        if state.decode_hiddens:
            dec_cat = torch.cat(state.decode_hiddens, dim=0).to(device=device, dtype=dtype)
            trailing_parts.append(self.proj(dec_cat))
        if self.tts_eos_embed is not None:
            trailing_parts.append(self.tts_eos_embed.to(device=device, dtype=dtype))
        trailing_text_hidden = (
            torch.cat(trailing_parts, dim=0)
            if trailing_parts
            else torch.empty((0, inputs_embeds.shape[-1]), device=device, dtype=dtype)
        )

        meta = dict(upstream_output.payload.metadata)
        meta["trailing_text_hidden"] = trailing_text_hidden
        if self.tts_pad_embed is not None:
            meta["tts_pad_embed"] = self.tts_pad_embed.to(device=device, dtype=dtype)

        return [
            StagePayload(
                req_id=req_id,
                stage_id=self.target_stage_id,
                chunk_idx=0,
                is_finished=True,
                tensors={"inputs_embeds": inputs_embeds},
                metadata=meta,
            )
        ]

    def cleanup(self, req_id: str) -> None:
        self._states.pop(req_id, None)


class Qwen25Talker2Token2WavProcessor(BaseStageInputProcessor):
    """过滤 Talker 边界控制符，并在流式模式下复用 TokenChunkRampProcessor 切块。"""

    def __init__(
        self,
        target_stage_id: int,
        chunk_ramp: tuple[int, ...] = (12, 24, 50),
        left_context: int = 12,
    ) -> None:
        self.target_stage_id = target_stage_id
        self._chunker = TokenChunkRampProcessor(
            target_stage_id=target_stage_id,
            chunk_ramp=chunk_ramp,
            left_context=left_context,
        )

    def process(
        self,
        upstream_output: StageOutput,
        async_chunk: bool = False,
    ) -> list[StagePayload]:
        valid_codes = strip_codec_boundaries(upstream_output.payload.token_ids)
        # 构造过滤控制符后的临时 StageOutput 交给分块器处理
        filtered_output = StageOutput(
            req_id=upstream_output.req_id,
            stage_id=upstream_output.stage_id,
            payload=StagePayload(
                req_id=upstream_output.req_id,
                stage_id=upstream_output.stage_id,
                chunk_idx=upstream_output.payload.chunk_idx,
                is_finished=upstream_output.finished,
                token_ids=valid_codes,
                metadata=dict(upstream_output.payload.metadata),
            ),
            finished=upstream_output.finished,
        )
        return self._chunker.process(filtered_output, async_chunk=async_chunk)

    def cleanup(self, req_id: str) -> None:
        self._chunker.cleanup(req_id)
