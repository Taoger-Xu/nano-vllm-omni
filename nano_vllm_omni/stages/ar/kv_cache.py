"""PagedAttention 物理 KV Cache 显存池与注意力计算。"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from nano_vllm_omni.stages.ar.sequence import OmniSequence


@dataclass
class KVCacheConfig:
    """PagedKVCache 显存池规格配置。"""

    num_layers: int
    num_blocks: int
    block_size: int
    num_kv_heads: int
    head_dim: int
    dtype: torch.dtype = torch.bfloat16
    device: str | torch.device = "cuda:0"

    @property
    def bytes_per_block(self) -> int:
        """单个物理块在所有层（K + V）上的显存字节数。"""
        elem_size = torch.tensor([], dtype=self.dtype).element_size()
        return 2 * self.num_layers * self.block_size * self.num_kv_heads * self.head_dim * elem_size

    @property
    def total_bytes(self) -> int:
        """整个 KV Cache 池的总显存字节数。"""
        return self.num_blocks * self.bytes_per_block

    @classmethod
    def estimate_num_blocks(
        cls,
        memory_budget_bytes: int,
        num_layers: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> int:
        """根据显存预算（字节）估算可分配的物理块数量。"""
        elem_size = torch.tensor([], dtype=dtype).element_size()
        per_block = 2 * num_layers * block_size * num_kv_heads * head_dim * elem_size
        if per_block <= 0:
            raise ValueError("KV Cache 维度配置无效")
        return max(0, memory_budget_bytes // per_block)


class PagedKVCache:
    """基于物理块池的 PagedAttention KV Cache。

    张量布局：
    - ``k_cache``: ``[num_layers, num_blocks, block_size, num_kv_heads, head_dim]``
    - ``v_cache``: ``[num_layers, num_blocks, block_size, num_kv_heads, head_dim]``

    将 ``(block_id, block_offset)`` 展平为线性槽位 ``slot_id = block_id * block_size + block_offset``，
    即可在写入阶段用一次向量化索引完成整个变长 batch 的 K/V 落盘。
    """

    def __init__(self, config: KVCacheConfig) -> None:
        self.config = config
        shape = (
            config.num_layers,
            config.num_blocks,
            config.block_size,
            config.num_kv_heads,
            config.head_dim,
        )
        self.k_cache = torch.empty(shape, dtype=config.dtype, device=config.device)
        self.v_cache = torch.empty(shape, dtype=config.dtype, device=config.device)

    @property
    def device(self) -> torch.device:
        return self.k_cache.device

    @property
    def dtype(self) -> torch.dtype:
        return self.k_cache.dtype

    def compute_slot_mapping(
        self,
        seqs: list[OmniSequence],
        is_prefill: bool,
    ) -> torch.Tensor:
        """根据各序列的 block_table 计算本步待写入 token 的物理槽位索引 ``slot_mapping``。

        - Prefill：仅写入未命中前缀缓存的新 token ``[num_cached_tokens, len(seq))``；
        - Decode ：每条序列仅写入最新生成的 1 个 token（位于 ``len(seq) - 1``）。
        """
        block_size = self.config.block_size
        slots: list[int] = []
        if is_prefill:
            for seq in seqs:
                for pos in range(seq.num_cached_tokens, len(seq)):
                    block_id = seq.block_table[pos // block_size]
                    offset = pos % block_size
                    slots.append(block_id * block_size + offset)
        else:
            for seq in seqs:
                pos = len(seq) - 1
                block_id = seq.block_table[pos // block_size]
                offset = pos % block_size
                slots.append(block_id * block_size + offset)

        return torch.tensor(slots, dtype=torch.long, device=self.device)

    def write_kv(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """将展平后的新 K/V 向量按 slot_mapping 写入指定层的物理块池。

        参数：
        - ``k``, ``v``：形状 ``[num_tokens, num_kv_heads, head_dim]``
        - ``slot_mapping``：形状 ``[num_tokens]``（``torch.long``）
        """
        num_slots = self.config.num_blocks * self.config.block_size
        k_flat = self.k_cache[layer_idx].view(
            num_slots, self.config.num_kv_heads, self.config.head_dim
        )
        v_flat = self.v_cache[layer_idx].view(
            num_slots, self.config.num_kv_heads, self.config.head_dim
        )
        k_flat[slot_mapping] = k.to(dtype=self.dtype, device=self.device)
        v_flat[slot_mapping] = v.to(dtype=self.dtype, device=self.device)

    def read_kv(
        self,
        layer_idx: int,
        block_table: list[int],
        seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """按物理块表拼出单条序列连续的 K/V（形状 ``[seq_len, num_kv_heads, head_dim]``）。"""
        block_size = self.config.block_size
        num_needed_blocks = (seq_len + block_size - 1) // block_size
        blk_ids = torch.tensor(
            block_table[:num_needed_blocks], dtype=torch.long, device=self.device
        )
        # 取出形状 [num_needed_blocks, block_size, num_kv_heads, head_dim] 后展平并截断到 seq_len
        k = self.k_cache[layer_idx].index_select(0, blk_ids).reshape(
            -1, self.config.num_kv_heads, self.config.head_dim
        )[:seq_len]
        v = self.v_cache[layer_idx].index_select(0, blk_ids).reshape(
            -1, self.config.num_kv_heads, self.config.head_dim
        )[:seq_len]
        return k, v

    def paged_attention(
        self,
        layer_idx: int,
        q: torch.Tensor,
        seqs: list[OmniSequence],
        is_prefill: bool,
        scale: float | None = None,
    ) -> torch.Tensor:
        """基于物理块池执行变长 GQA 注意力计算（支持 Prefill 前缀缓存与 Decode）。

        参数：
        - ``q``：展平后的 Query，形状 ``[total_q_tokens, num_q_heads, head_dim]``
          - Prefill 时 ``total_q_tokens = sum(len(s) - s.num_cached_tokens)``
          - Decode  时 ``total_q_tokens = len(seqs)``
        返回：
        - 展平后的 Attention 输出，形状 ``[total_q_tokens, num_q_heads, head_dim]``
        """
        num_q_heads = q.shape[1]
        num_kv_heads = self.config.num_kv_heads
        use_gqa = num_q_heads != num_kv_heads
        outputs: list[torch.Tensor] = []
        q_offset = 0

        for seq in seqs:
            seq_len = len(seq)
            q_len = (seq_len - seq.num_cached_tokens) if is_prefill else 1
            q_seq = q[q_offset : q_offset + q_len]  # [q_len, H_q, D]
            q_offset += q_len

            k_seq, v_seq = self.read_kv(layer_idx, seq.block_table, seq_len)

            # 转换为 SDPA 期望布局 [1, H, L, D]
            q_4d = q_seq.transpose(0, 1).unsqueeze(0)
            k_4d = k_seq.transpose(0, 1).unsqueeze(0)
            v_4d = v_seq.transpose(0, 1).unsqueeze(0)

            if is_prefill:
                if seq.num_cached_tokens == 0:
                    out_4d = F.scaled_dot_product_attention(
                        q_4d,
                        k_4d,
                        v_4d,
                        is_causal=True,
                        scale=scale,
                        enable_gqa=use_gqa,
                    )
                else:
                    # 存在前缀缓存时：新 token i（绝对位置 num_cached + i）可看到 0 .. num_cached + i
                    q_pos = torch.arange(
                        seq.num_cached_tokens, seq_len, device=self.device
                    ).unsqueeze(1)
                    k_pos = torch.arange(0, seq_len, device=self.device).unsqueeze(0)
                    attn_mask = k_pos <= q_pos  # [q_len, seq_len]，True 表示允许关注
                    out_4d = F.scaled_dot_product_attention(
                        q_4d,
                        k_4d,
                        v_4d,
                        attn_mask=attn_mask,
                        scale=scale,
                        enable_gqa=use_gqa,
                    )
            else:
                # Decode 步仅有 1 个最新 query，可关注全部历史 [0 .. seq_len - 1]
                out_4d = F.scaled_dot_product_attention(
                    q_4d,
                    k_4d,
                    v_4d,
                    is_causal=False,
                    scale=scale,
                    enable_gqa=use_gqa,
                )

            outputs.append(out_4d.squeeze(0).transpose(0, 1))  # [q_len, H_q, D]

        assert q_offset == q.shape[0], f"Query token 数不匹配：{q_offset} != {q.shape[0]}"
        return torch.cat(outputs, dim=0)
