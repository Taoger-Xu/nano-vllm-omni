"""Qwen2.5-Omni Thinker / Talker 的 PagedAttention 解码后端实现。

复用 HuggingFace 权重的每一层投影、RMSNorm、RoPE 与 MLP，但将密集 DynamicCache
自注意力替换为 nano-vllm-omni 的 PagedKVCache（支持前缀缓存与 Continuous Batching）。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn

from nano_vllm_omni.stages.ar.kv_cache import PagedKVCache
from nano_vllm_omni.stages.ar.model_runner import BasePagedDecoderBackend
from nano_vllm_omni.stages.ar.sequence import OmniSequence


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """标准 RoPE 半维旋转。"""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mrope_section: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对展平后的 Q/K [T, H, D] 施加 1D RoPE 或 3D MRoPE 旋转位置编码。"""
    if cos.ndim == 4:
        # 3D MRoPE：cos/sin 形状为 [3, 1, T, D]
        if mrope_section:
            # 按 mrope_section 将 3 个轴的频率分片拼接（与 Qwen2.5-Omni 保持一致）
            sec = [s * 2 for s in mrope_section]
            cos = torch.cat(
                [m[i % 3] for i, m in enumerate(cos.split(sec, dim=-1))], dim=-1
            )
            sin = torch.cat(
                [m[i % 3] for i, m in enumerate(sin.split(sec, dim=-1))], dim=-1
            )
        else:
            cos = cos[0]
            sin = sin[0]

    # 统一规整为 [T, 1, D] 以便与 [T, H, D] 广播
    if cos.ndim == 3:
        cos = cos.squeeze(0)
        sin = sin.squeeze(0)
    cos = cos.unsqueeze(1).to(dtype=q.dtype, device=q.device)
    sin = sin.unsqueeze(1).to(dtype=q.dtype, device=q.device)

    q_out = (q * cos) + (_rotate_half(q) * sin)
    k_out = (k * cos) + (_rotate_half(k) * sin)
    return q_out, k_out


class HFQwen25PagedBackend(BasePagedDecoderBackend):
    """封装 HF Qwen2.5-Omni Thinker 或 Talker 解码器的 PagedAttention 后端。"""

    def __init__(
        self,
        backbone: nn.Module,
        lm_head: nn.Module,
        model_stage: str,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        mrope_section: list[int] | None = None,
        emit_aux_hidden: bool = False,
        input_proj: nn.Module | None = None,
        image_token_id: int | None = None,
        audio_token_id: int | None = None,
        image_encoder_fn: Callable[[dict[str, Any]], torch.Tensor] | None = None,
        audio_encoder_fn: Callable[[dict[str, Any]], torch.Tensor] | None = None,
    ) -> None:
        self.backbone = backbone
        self.lm_head = lm_head
        self.model_stage = model_stage
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.mrope_section = mrope_section
        self.emit_aux_hidden = emit_aux_hidden
        self.input_proj = input_proj
        self.image_token_id = image_token_id
        self.audio_token_id = audio_token_id
        self.image_encoder_fn = image_encoder_fn
        self.audio_encoder_fn = audio_encoder_fn

        self.embed_tokens: nn.Module = backbone.embed_tokens
        self.layers: nn.ModuleList = backbone.layers
        self.norm: nn.Module = backbone.norm
        self.rotary_emb: nn.Module = backbone.rotary_emb

    @property
    def device(self) -> torch.device:
        return next(self.embed_tokens.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.embed_tokens.parameters()).dtype

    def _fuse_multimodal_embeds(
        self,
        toks: torch.Tensor,
        emb: torch.Tensor,
        mm_data: dict[str, Any],
    ) -> torch.Tensor:
        """将视觉/音频 Encoder 产出的特征向量原地覆盖写入对应的占位符位置。"""
        fused = emb.clone()
        hidden_size = fused.shape[-1]

        if (
            self.image_encoder_fn is not None
            and self.image_token_id is not None
            and mm_data.get("pixel_values") is not None
        ):
            img_embeds = self.image_encoder_fn(mm_data)
            img_embeds = img_embeds.reshape(-1, hidden_size).to(
                device=self.device, dtype=self.dtype
            )
            img_mask = toks == self.image_token_id
            num_placeholders = int(img_mask.sum().item())
            if num_placeholders != img_embeds.shape[0]:
                raise ValueError(
                    f"图像占位符数量 ({num_placeholders}) 与视觉特征长度 ({img_embeds.shape[0]}) 不一致"
                )
            fused[img_mask] = img_embeds

        if (
            self.audio_encoder_fn is not None
            and self.audio_token_id is not None
            and mm_data.get("input_features") is not None
        ):
            aud_embeds = self.audio_encoder_fn(mm_data)
            aud_embeds = aud_embeds.reshape(-1, hidden_size).to(
                device=self.device, dtype=self.dtype
            )
            aud_mask = toks == self.audio_token_id
            num_placeholders = int(aud_mask.sum().item())
            if num_placeholders != aud_embeds.shape[0]:
                raise ValueError(
                    f"音频占位符数量 ({num_placeholders}) 与音频特征长度 ({aud_embeds.shape[0]}) 不一致"
                )
            fused[aud_mask] = aud_embeds

        return fused

    def embed_inputs(
        self,
        seqs: list[OmniSequence],
        is_prefill: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        embeds_list: list[torch.Tensor] = []
        pos_list: list[torch.Tensor] = []
        seq_q_lens: list[int] = []

        for seq in seqs:
            if is_prefill:
                start = seq.num_cached_tokens
                end = len(seq)
                q_len = end - start
                if seq.inputs_embeds is not None:
                    emb = seq.inputs_embeds[start:end].to(device=self.device, dtype=self.dtype)
                else:
                    toks = torch.tensor(
                        seq.token_ids[start:end], dtype=torch.long, device=self.device
                    )
                    emb = self.embed_tokens(toks)
                    if seq.multi_modal_data:
                        emb = self._fuse_multimodal_embeds(toks, emb, seq.multi_modal_data)
                pos = torch.arange(start, end, dtype=torch.long, device=self.device)
            else:
                q_len = 1
                tok = torch.tensor([seq.last_token], dtype=torch.long, device=self.device)
                emb = self.embed_tokens(tok)
                if self.input_proj is not None:
                    emb = self.input_proj(emb.to(dtype=self.dtype))
                # Talker Decode 步若附带 Thinker 的逐 token 文本引导向量，则叠加到 codec embedding 上
                trailing = seq.metadata.get("trailing_text_hidden")
                if isinstance(trailing, torch.Tensor) and trailing.shape[0] > 0:
                    step_idx = seq.num_completion_tokens - 1
                    if 0 <= step_idx < trailing.shape[0]:
                        emb = emb + trailing[step_idx : step_idx + 1].to(
                            device=self.device, dtype=self.dtype
                        )
                    elif "tts_pad_embed" in seq.metadata:
                        emb = emb + seq.metadata["tts_pad_embed"].to(
                            device=self.device, dtype=self.dtype
                        )
                pos = torch.tensor([len(seq) - 1], dtype=torch.long, device=self.device)

            embeds_list.append(emb)
            pos_list.append(pos)
            seq_q_lens.append(q_len)

        return torch.cat(embeds_list, dim=0), torch.cat(pos_list, dim=0), seq_q_lens

    def _compute_cos_sin(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """兼容 3D MRoPE（[3, 1, T]）与标准 1D RoPE（[1, T]）的旋转编码计算。"""
        x_3d = hidden_states.unsqueeze(0)  # [1, T, H]
        pos_2d = positions.unsqueeze(0)    # [1, T]
        if self.mrope_section is not None:
            pos_3d = pos_2d.unsqueeze(0).expand(3, -1, -1)  # [3, 1, T]
            try:
                return self.rotary_emb(x_3d, pos_3d)
            except Exception:
                return self.rotary_emb(x_3d, pos_2d)
        return self.rotary_emb(x_3d, pos_2d)

    def forward_layers(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        seqs: list[OmniSequence],
        is_prefill: bool,
        kv_cache: PagedKVCache,
        slot_mapping: torch.Tensor,
    ) -> torch.Tensor:
        cos, sin = self._compute_cos_sin(hidden_states, positions)
        total_tokens = hidden_states.shape[0]

        for layer_idx, layer in enumerate(self.layers):
            residual = hidden_states
            normed = layer.input_layernorm(hidden_states)

            attn = layer.self_attn
            q = attn.q_proj(normed).view(total_tokens, self.num_q_heads, self.head_dim)
            k = attn.k_proj(normed).view(total_tokens, self.num_kv_heads, self.head_dim)
            v = attn.v_proj(normed).view(total_tokens, self.num_kv_heads, self.head_dim)

            q, k = _apply_rotary_emb(q, k, cos, sin, mrope_section=self.mrope_section)

            # 将新 K/V 写入物理块池，再通过 PagedAttention 计算变长 GQA 注意力
            kv_cache.write_kv(layer_idx, k, v, slot_mapping)
            attn_out = kv_cache.paged_attention(
                layer_idx=layer_idx,
                q=q,
                seqs=seqs,
                is_prefill=is_prefill,
            )
            attn_out = attn.o_proj(attn_out.reshape(total_tokens, -1))
            hidden_states = residual + attn_out

            # FFN / MLP 残差块
            residual = hidden_states
            hidden_states = residual + layer.mlp(layer.post_attention_layernorm(hidden_states))

        return self.norm(hidden_states)

    def compute_logits(self, last_hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(last_hidden_states)

    def build_aux_outputs(
        self,
        seqs: list[OmniSequence],
        is_prefill: bool,
        inputs_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        seq_q_lens: list[int],
    ) -> list[dict[str, torch.Tensor]]:
        if not self.emit_aux_hidden:
            return [{} for _ in seqs]

        aux_list: list[dict[str, torch.Tensor]] = []
        offset = 0
        for q_len in seq_q_lens:
            aux_list.append(
                {
                    "embed": inputs_embeds[offset : offset + q_len].detach(),
                    "hidden": hidden_states[offset : offset + q_len].detach(),
                }
            )
            offset += q_len
        return aux_list
