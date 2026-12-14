"""单元测试：验证视觉/音频多模态占位符融合、多模态前缀缓存隔离与批量并发。"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from nano_vllm_omni.models.qwen2_5_omni.paged_backend import HFQwen25PagedBackend
from nano_vllm_omni.stages.ar import BlockManager, OmniSequence


class _MinimalBackbone(nn.Module):
    def __init__(self, vocab_size: int = 128, hidden_size: int = 16) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList()
        self.norm = nn.Identity()
        self.rotary_emb = nn.Identity()


def test_multimodal_vision_and_audio_placeholder_scatter() -> None:
    """验证图像与音频 Encoder 特征精准原地覆盖占位符位置，且不改动文本 token 嵌入。"""
    torch.manual_seed(0)
    backbone = _MinimalBackbone(vocab_size=128, hidden_size=16)
    lm_head = nn.Linear(16, 128, bias=False)

    IMAGE_PAD = 100
    AUDIO_PAD = 101

    img_feats = torch.full((3, 16), 5.0)
    aud_feats = torch.full((2, 16), -3.0)

    backend = HFQwen25PagedBackend(
        backbone=backbone,
        lm_head=lm_head,
        model_stage="thinker",
        num_q_heads=2,
        num_kv_heads=2,
        head_dim=8,
        image_token_id=IMAGE_PAD,
        audio_token_id=AUDIO_PAD,
        image_encoder_fn=lambda mm: img_feats,
        audio_encoder_fn=lambda mm: aud_feats,
    )

    # 序列布局：[文本 1] + [3 个图像占位符] + [文本 2] + [2 个音频占位符] + [文本 3]
    toks = [1, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, 2, AUDIO_PAD, AUDIO_PAD, 3]
    seq = OmniSequence(
        req_id="mm-1",
        token_ids=toks,
        multi_modal_data={"pixel_values": torch.zeros(1), "input_features": torch.zeros(1)},
    )

    embeds, positions, q_lens = backend.embed_inputs([seq], is_prefill=True)
    assert embeds.shape == (8, 16)
    assert q_lens == [8]
    assert positions.tolist() == list(range(8))

    # 校验图像与音频占位符位置已被精准替换为 Encoder 输出
    assert torch.allclose(embeds[1:4], img_feats)
    assert torch.allclose(embeds[5:7], aud_feats)

    # 校验文本 token 位置与原始词嵌入完全一致
    ref_txt = backbone.embed_tokens(torch.tensor([1, 2, 3], dtype=torch.long))
    assert torch.allclose(embeds[0], ref_txt[0])
    assert torch.allclose(embeds[4], ref_txt[1])
    assert torch.allclose(embeds[7], ref_txt[2])


def test_multimodal_placeholder_mismatch_raises() -> None:
    """占位符数量与视觉特征数量不匹配时应明确报错。"""
    backbone = _MinimalBackbone(vocab_size=128, hidden_size=16)
    backend = HFQwen25PagedBackend(
        backbone=backbone,
        lm_head=nn.Linear(16, 128, bias=False),
        model_stage="thinker",
        num_q_heads=2,
        num_kv_heads=2,
        head_dim=8,
        image_token_id=100,
        image_encoder_fn=lambda mm: torch.ones(4, 16),  # 返回 4 个特征但序列只有 2 个占位符
    )
    seq = OmniSequence(
        req_id="bad-mm",
        token_ids=[1, 100, 100, 2],
        multi_modal_data={"pixel_values": torch.zeros(1)},
    )
    with pytest.raises(ValueError, match="图像占位符数量"):
        backend.embed_inputs([seq], is_prefill=True)


def test_block_manager_skips_prefix_cache_for_multimodal_sequences() -> None:
    """不同图像可能具有完全相同的占位符 token_id，必须禁用前缀哈希避免错误复用 KV Cache。"""
    bm = BlockManager(num_blocks=8, block_size=4, enable_prefix_caching=True)

    # 两条不同图像请求，但 token_ids 完全一致
    s_img1 = OmniSequence("img1", [100, 100, 100, 100, 5], block_size=4, multi_modal_data={"pixel_values": torch.ones(1)})
    s_img2 = OmniSequence("img2", [100, 100, 100, 100, 6], block_size=4, multi_modal_data={"pixel_values": torch.zeros(1)})

    bm.allocate(s_img1)
    bm.allocate(s_img2)
    assert s_img1.num_cached_tokens == 0
    assert s_img2.num_cached_tokens == 0
    assert s_img1.block_table[0] != s_img2.block_table[0]

    # 同一 BlockManager 上，纯文本请求仍然正常享受前缀缓存
    s_txt1 = OmniSequence("txt1", [1, 2, 3, 4, 5], block_size=4)
    s_txt2 = OmniSequence("txt2", [1, 2, 3, 4, 6], block_size=4)
    bm.allocate(s_txt1)
    bm.allocate(s_txt2)
    assert s_txt2.num_cached_tokens == 4
    assert s_txt1.block_table[0] == s_txt2.block_table[0]
