"""通用 PagedAttention ARModelRunner：串联 KV Cache、模型后端与采样器。"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from nano_vllm_omni.stages.ar.ar_stage import BaseARModelRunner
from nano_vllm_omni.stages.ar.kv_cache import PagedKVCache
from nano_vllm_omni.stages.ar.sampler import Sampler
from nano_vllm_omni.stages.ar.sequence import OmniSequence


class BasePagedDecoderBackend(ABC):
    """模型专属的 PagedAttention 解码后端接口（Thinker / Talker 各自实现）。"""

    @abstractmethod
    def embed_inputs(
        self,
        seqs: list[OmniSequence],
        is_prefill: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        """构造展平后的输入向量与位置编码。

        返回：
        - ``inputs_embeds``：形状 ``[total_tokens, hidden_size]``
        - ``positions``：形状 ``[total_tokens]``（每 token 的绝对位置索引）
        - ``seq_q_lens``：每条序列本步送入的 token 数量列表（Prefill 为未缓存长度，Decode 为全 1）
        """

    @abstractmethod
    def forward_layers(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        seqs: list[OmniSequence],
        is_prefill: bool,
        kv_cache: PagedKVCache,
        slot_mapping: torch.Tensor,
    ) -> torch.Tensor:
        """执行全部 Transformer 层（自注意力通过 ``kv_cache`` 读写）并返回最终隐藏状态。"""

    @abstractmethod
    def compute_logits(self, last_hidden_states: torch.Tensor) -> torch.Tensor:
        """根据每条序列最后一个 token 的隐藏状态 ``[B, H]`` 计算 ``logits [B, V]``。"""

    def build_aux_outputs(
        self,
        seqs: list[OmniSequence],
        is_prefill: bool,
        inputs_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        seq_q_lens: list[int],
    ) -> list[dict[str, torch.Tensor]]:
        """可选：为每条序列切分本步的辅助输出（如 Thinker 给 Talker 的 embed/hidden）。"""
        return [{} for _ in seqs]


class ARModelRunner(BaseARModelRunner):
    """单卡 ARStage 执行器：管理 PagedKVCache 写入、前向计算与采样。"""

    def __init__(
        self,
        backend: BasePagedDecoderBackend,
        kv_cache: PagedKVCache,
        sampler: Sampler | None = None,
    ) -> None:
        self.backend = backend
        self.kv_cache = kv_cache
        self.sampler = sampler or Sampler()

    @torch.inference_mode()
    def run(
        self,
        seqs: list[OmniSequence],
        is_prefill: bool,
    ) -> tuple[list[int], list[dict[str, torch.Tensor]]]:
        # 1. 计算本步待写入 KV Cache 的线性物理槽位索引
        slot_mapping = self.kv_cache.compute_slot_mapping(seqs, is_prefill=is_prefill)

        # 2. 构造展平后的输入 embedding 与绝对位置索引
        inputs_embeds, positions, seq_q_lens = self.backend.embed_inputs(
            seqs, is_prefill=is_prefill
        )

        # 3. 逐层执行 Transformer（内部调用 kv_cache.write_kv + paged_attention）
        hidden_states = self.backend.forward_layers(
            hidden_states=inputs_embeds,
            positions=positions,
            seqs=seqs,
            is_prefill=is_prefill,
            kv_cache=self.kv_cache,
            slot_mapping=slot_mapping,
        )

        # 4. 按每条序列的长度切出最后一个 token 的隐藏状态，计算 logits 并采样
        last_indices: list[int] = []
        offset = 0
        for q_len in seq_q_lens:
            last_indices.append(offset + q_len - 1)
            offset += q_len
        last_hidden = hidden_states[
            torch.tensor(last_indices, dtype=torch.long, device=hidden_states.device)
        ]

        logits = self.backend.compute_logits(last_hidden)
        token_ids = self.sampler.sample(
            logits,
            [s.sampling_params for s in seqs],
            req_ids=[s.req_id for s in seqs],
        )

        # 5. 提取每条序列本步需传递给下游 Stage 的辅助张量
        aux_list = self.backend.build_aux_outputs(
            seqs=seqs,
            is_prefill=is_prefill,
            inputs_embeds=inputs_embeds,
            hidden_states=hidden_states,
            seq_q_lens=seq_q_lens,
        )
        return token_ids, aux_list
