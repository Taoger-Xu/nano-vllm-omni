"""单元测试：验证 PagedKVCache 与稠密参考注意力的数学等价性（涵盖前缀缓存、跨块 Decode 与 GQA）。"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from nano_vllm_omni.stages.ar import BlockManager, KVCacheConfig, OmniSequence, PagedKVCache


def _dense_causal_gqa_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """单条序列的稠密因果 GQA 注意力参考实现，输入形状 [L, H, D]。"""
    q_4d = q.transpose(0, 1).unsqueeze(0)
    k_4d = k.transpose(0, 1).unsqueeze(0)
    v_4d = v.transpose(0, 1).unsqueeze(0)
    use_gqa = q.shape[1] != k.shape[1]
    out_4d = F.scaled_dot_product_attention(
        q_4d, k_4d, v_4d, is_causal=True, enable_gqa=use_gqa
    )
    return out_4d.squeeze(0).transpose(0, 1)


def _get_test_device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def test_kv_cache_memory_estimation_for_qwen25_omni_3b() -> None:
    """校验按 Qwen2.5-Omni-3B 真实维度估算的 KV Cache 块数。"""
    # Thinker: 36 层, 2 kv_heads, head_dim=128, block_size=256, bf16 (2 bytes)
    # 单块大小 = 2 * 36 * 256 * 2 * 128 * 2 = 9,437,184 bytes (9 MB)
    thinker_blocks = KVCacheConfig.estimate_num_blocks(
        memory_budget_bytes=9 * 1024 * 1024 * 100,  # 900 MB
        num_layers=36,
        block_size=256,
        num_kv_heads=2,
        head_dim=128,
        dtype=torch.bfloat16,
    )
    assert thinker_blocks == 100

    # Talker: 24 层, 2 kv_heads, head_dim=64, block_size=256, bf16
    # 单块大小 = 2 * 24 * 256 * 2 * 64 * 2 = 3,145,728 bytes (3 MB)
    talker_blocks = KVCacheConfig.estimate_num_blocks(
        memory_budget_bytes=3 * 1024 * 1024 * 50,  # 150 MB
        num_layers=24,
        block_size=256,
        num_kv_heads=2,
        head_dim=64,
        dtype=torch.bfloat16,
    )
    assert talker_blocks == 50


@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads", "head_dim"),
    [
        (16, 2, 128),  # Qwen2.5-Omni-3B Thinker 真实维度
        (14, 2, 64),   # Qwen2.5-Omni-3B Talker 真实维度
    ],
)
def test_paged_attention_prefill_and_decode_matches_dense(
    num_q_heads: int, num_kv_heads: int, head_dim: int
) -> None:
    """验证变长 Prefill + 多步跨块 Decode 与稠密注意力数值完全等价。"""
    device = _get_test_device()
    dtype = torch.float32
    block_size = 4
    torch.manual_seed(42)

    bm = BlockManager(num_blocks=16, block_size=block_size, enable_prefix_caching=True)
    kv_cfg = KVCacheConfig(
        num_layers=2,
        num_blocks=16,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        device=device,
    )
    kv_cache = PagedKVCache(kv_cfg)

    # 2 条变长序列：s1 长 6，s2 长 3（与 s1 无公共前缀）
    s1 = OmniSequence("s1", [1, 2, 3, 4, 5, 6], block_size=block_size)
    s2 = OmniSequence("s2", [10, 11, 12], block_size=block_size)
    bm.allocate(s1)
    bm.allocate(s2)

    # 预先生成每条序列完整的 Q/K/V（包含 prefill + 3 步 decode）
    q1_full = torch.randn(9, num_q_heads, head_dim, device=device, dtype=dtype)
    k1_full = torch.randn(9, num_kv_heads, head_dim, device=device, dtype=dtype)
    v1_full = torch.randn(9, num_kv_heads, head_dim, device=device, dtype=dtype)

    q2_full = torch.randn(6, num_q_heads, head_dim, device=device, dtype=dtype)
    k2_full = torch.randn(6, num_kv_heads, head_dim, device=device, dtype=dtype)
    v2_full = torch.randn(6, num_kv_heads, head_dim, device=device, dtype=dtype)

    ref1 = _dense_causal_gqa_reference(q1_full, k1_full, v1_full)
    ref2 = _dense_causal_gqa_reference(q2_full, k2_full, v2_full)

    # 1. Prefill 写入与注意力计算
    slots_prefill = kv_cache.compute_slot_mapping([s1, s2], is_prefill=True)
    k_pre = torch.cat([k1_full[:6], k2_full[:3]], dim=0)
    v_pre = torch.cat([v1_full[:6], v2_full[:3]], dim=0)
    q_pre = torch.cat([q1_full[:6], q2_full[:3]], dim=0)

    kv_cache.write_kv(0, k_pre, v_pre, slots_prefill)
    out_pre = kv_cache.paged_attention(0, q_pre, [s1, s2], is_prefill=True)
    assert torch.allclose(out_pre[:6], ref1[:6], atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_pre[6:], ref2[:3], atol=1e-5, rtol=1e-5)

    # 2. 连续 3 步 Decode（跨越 block_size=4 边界）
    for step in range(3):
        s1.append_token(100 + step)
        s2.append_token(200 + step)
        bm.may_append(s1)
        bm.may_append(s2)

        slots_dec = kv_cache.compute_slot_mapping([s1, s2], is_prefill=False)
        k_dec = torch.stack([k1_full[6 + step], k2_full[3 + step]], dim=0)
        v_dec = torch.stack([v1_full[6 + step], v2_full[3 + step]], dim=0)
        q_dec = torch.stack([q1_full[6 + step], q2_full[3 + step]], dim=0)

        kv_cache.write_kv(0, k_dec, v_dec, slots_dec)
        out_dec = kv_cache.paged_attention(0, q_dec, [s1, s2], is_prefill=False)
        assert torch.allclose(out_dec[0], ref1[6 + step], atol=1e-5, rtol=1e-5)
        assert torch.allclose(out_dec[1], ref2[3 + step], atol=1e-5, rtol=1e-5)


def test_paged_attention_with_prefix_cache_hit() -> None:
    """验证命中前缀缓存时仅写入新 token 且偏移因果掩码与全量计算一致。"""
    device = _get_test_device()
    dtype = torch.float32
    block_size = 4
    num_q_heads, num_kv_heads, head_dim = 16, 2, 128
    torch.manual_seed(7)

    bm = BlockManager(num_blocks=16, block_size=block_size, enable_prefix_caching=True)
    kv_cache = PagedKVCache(
        KVCacheConfig(
            num_layers=1,
            num_blocks=16,
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
        )
    )

    prefix = [1, 2, 3, 4]
    # s1 写入共享前缀 [1, 2, 3, 4] + [5, 6]
    s1 = OmniSequence("s1", prefix + [5, 6], block_size=block_size)
    bm.allocate(s1)
    k_prefix = torch.randn(4, num_kv_heads, head_dim, device=device, dtype=dtype)
    v_prefix = torch.randn(4, num_kv_heads, head_dim, device=device, dtype=dtype)
    k1_tail = torch.randn(2, num_kv_heads, head_dim, device=device, dtype=dtype)
    v1_tail = torch.randn(2, num_kv_heads, head_dim, device=device, dtype=dtype)
    kv_cache.write_kv(
        0,
        torch.cat([k_prefix, k1_tail], dim=0),
        torch.cat([v_prefix, v1_tail], dim=0),
        kv_cache.compute_slot_mapping([s1], is_prefill=True),
    )

    # s2 共享同一前缀 [1, 2, 3, 4]，新后缀 [7, 8, 9]（总长 7，cached=4，仅需算 3 个新 token）
    s2 = OmniSequence("s2", prefix + [7, 8, 9], block_size=block_size)
    bm.allocate(s2)
    assert s2.num_cached_tokens == 4

    q2_tail = torch.randn(3, num_q_heads, head_dim, device=device, dtype=dtype)
    k2_tail = torch.randn(3, num_kv_heads, head_dim, device=device, dtype=dtype)
    v2_tail = torch.randn(3, num_kv_heads, head_dim, device=device, dtype=dtype)

    slots_s2 = kv_cache.compute_slot_mapping([s2], is_prefill=True)
    assert slots_s2.numel() == 3  # 仅写入 3 个未缓存 token
    kv_cache.write_kv(0, k2_tail, v2_tail, slots_s2)

    out_paged = kv_cache.paged_attention(0, q2_tail, [s2], is_prefill=True)

    # 对比全量 7 token 稠密参考结果的后 3 位
    q2_dummy_prefix = torch.zeros(4, num_q_heads, head_dim, device=device, dtype=dtype)
    ref_full = _dense_causal_gqa_reference(
        torch.cat([q2_dummy_prefix, q2_tail], dim=0),
        torch.cat([k_prefix, k2_tail], dim=0),
        torch.cat([v_prefix, v2_tail], dim=0),
    )
    assert torch.allclose(out_paged, ref_full[4:], atol=1e-5, rtol=1e-5)
