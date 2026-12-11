"""单元测试：验证 Sampler、ARModelRunner、HFQwen25PagedBackend 与 Qwen2.5-Omni 处理器。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from nano_vllm_omni.config import SamplingParams, StageConfig, StageExecutionType
from nano_vllm_omni.models.qwen2_5_omni.paged_backend import HFQwen25PagedBackend, _apply_rotary_emb
from nano_vllm_omni.models.qwen2_5_omni.processor import (
    TALKER_CODEC_END_TOKEN_ID,
    TALKER_CODEC_PAD_TOKEN_ID,
    TALKER_CODEC_START_TOKEN_ID,
    Qwen25Talker2Token2WavProcessor,
    Qwen25Thinker2TalkerProcessor,
    strip_codec_boundaries,
)
from nano_vllm_omni.payload import StageOutput, StagePayload
from nano_vllm_omni.stages.ar import (
    ARModelRunner,
    ARStage,
    KVCacheConfig,
    PagedKVCache,
    Sampler,
)


class _TinyRotaryEmb(nn.Module):
    """极简 1D/3D 兼容旋转位置编码，用于无权重单测验证数学等价性。"""

    def __init__(self, head_dim: int) -> None:
        super().__init__()
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [1, T] 或 [3, 1, T]
        pos = position_ids[0] if position_ids.ndim == 3 else position_ids
        freqs = torch.einsum("bt,d->btd", pos.float(), self.inv_freq.to(pos.device))
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class _TinySelfAttn(nn.Module):
    def __init__(self, hidden_size: int, num_q_heads: int, num_kv_heads: int, head_dim: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, num_q_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_size, bias=False)


class _TinyDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, num_q_heads: int, num_kv_heads: int, head_dim: int) -> None:
        super().__init__()
        self.input_layernorm = nn.RMSNorm(hidden_size)
        self.self_attn = _TinySelfAttn(hidden_size, num_q_heads, num_kv_heads, head_dim)
        self.post_attention_layernorm = nn.RMSNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_size * 2, hidden_size, bias=False),
        )


class _TinyQwenBackbone(nn.Module):
    """结构与 HF Qwen2.5-Omni Thinker/Talker 完全一致的迷你 Transformer。"""

    def __init__(
        self,
        vocab_size: int = 64,
        hidden_size: int = 32,
        num_layers: int = 2,
        num_q_heads: int = 4,
        num_kv_heads: int = 2,
    ) -> None:
        super().__init__()
        head_dim = hidden_size // num_q_heads
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.rotary_emb = _TinyRotaryEmb(head_dim)
        self.layers = nn.ModuleList(
            [_TinyDecoderLayer(hidden_size, num_q_heads, num_kv_heads, head_dim) for _ in range(num_layers)]
        )
        self.norm = nn.RMSNorm(hidden_size)

    def dense_forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """无 KV Cache 的全量稠密因果前向（作为数值对齐参考标尺）。"""
        x = self.embed_tokens(token_ids)  # [T, H]
        T = x.shape[0]
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        cos, sin = self.rotary_emb(x.unsqueeze(0), pos)

        for layer in self.layers:
            residual = x
            normed = layer.input_layernorm(x)
            q = layer.self_attn.q_proj(normed).view(T, self.num_q_heads, self.head_dim)
            k = layer.self_attn.k_proj(normed).view(T, self.num_kv_heads, self.head_dim)
            v = layer.self_attn.v_proj(normed).view(T, self.num_kv_heads, self.head_dim)
            q, k = _apply_rotary_emb(q, k, cos, sin)
            out = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
                is_causal=True,
                enable_gqa=(self.num_q_heads != self.num_kv_heads),
            ).squeeze(0).transpose(0, 1)
            x = residual + layer.self_attn.o_proj(out.reshape(T, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.norm(x)


def test_sampler_greedy_and_seeded_reproducibility() -> None:
    sampler = Sampler()
    logits = torch.tensor([[0.1, 2.5, 1.0, -0.5], [1.0, 1.2, 1.1, 0.9]])

    # Greedy
    greedy_ids = sampler.sample(logits, [SamplingParams(temperature=0.0), SamplingParams(temperature=0.0)])
    assert greedy_ids == [1, 1]

    # 相同 seed 两次采样结果完全一致
    s1 = Sampler()
    s2 = Sampler()
    p = SamplingParams(temperature=0.9, top_k=3, top_p=0.95, seed=123)
    seq1 = [s1.sample(logits[:1], [p], req_ids=["r1"])[0] for _ in range(5)]
    seq2 = [s2.sample(logits[:1], [p], req_ids=["r1"])[0] for _ in range(5)]
    assert seq1 == seq2


def test_hf_paged_backend_matches_dense_forward_across_prefill_and_decode() -> None:
    """验证 HFQwen25PagedBackend + ARModelRunner + ARStage 逐 token 贪心解码与稠密前向完全等价。"""
    torch.manual_seed(0)
    backbone = _TinyQwenBackbone(vocab_size=64, hidden_size=32, num_layers=2, num_q_heads=4, num_kv_heads=2)
    lm_head = nn.Linear(32, 64, bias=False)
    backbone.eval()
    lm_head.eval()

    kv_cache = PagedKVCache(
        KVCacheConfig(
            num_layers=2,
            num_blocks=16,
            block_size=4,
            num_kv_heads=2,
            head_dim=8,
            dtype=torch.float32,
            device="cpu",
        )
    )
    backend = HFQwen25PagedBackend(
        backbone=backbone,
        lm_head=lm_head,
        model_stage="thinker",
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=8,
        emit_aux_hidden=True,
    )
    runner = ARModelRunner(backend=backend, kv_cache=kv_cache)
    stage_cfg = StageConfig(
        stage_id=0,
        model_stage="thinker",
        execution_type=StageExecutionType.AR,
        kvcache_block_size=4,
        default_sampling_params=SamplingParams(temperature=0.0, max_tokens=5),
    )
    stage = ARStage(stage_cfg, model_runner=runner, num_kvcache_blocks=16, enable_prefix_caching=True)

    prompt = [3, 12, 7, 19, 25]
    stage.add_request(StagePayload(req_id="r0", stage_id=0, token_ids=prompt))

    paged_generated: list[int] = []
    paged_hiddens: list[torch.Tensor] = []
    while stage.has_pending():
        outs = stage.step()
        assert len(outs) == 1
        paged_generated.extend(outs[0].payload.token_ids)
        paged_hiddens.append(outs[0].payload.tensors["hidden"])

    # 用稠密参考前向逐步贪心生成 5 个 token，对比 token 序列与全部隐藏状态
    ref_tokens = list(prompt)
    with torch.inference_mode():
        for _ in range(5):
            h = backbone.dense_forward(torch.tensor(ref_tokens, dtype=torch.long))
            next_tok = int(torch.argmax(lm_head(h[-1])).item())
            ref_tokens.append(next_tok)
        ref_full_hidden = backbone.dense_forward(torch.tensor(ref_tokens[:-1], dtype=torch.long))

    assert paged_generated == ref_tokens[len(prompt) :]
    assert torch.allclose(torch.cat(paged_hiddens, dim=0), ref_full_hidden, atol=1e-5, rtol=1e-5)
    assert len(stage.block_manager.free_block_ids) == 16


def test_qwen25_processors_projection_and_boundary_stripping() -> None:
    # 1. 测试 Talker 控制符过滤
    raw_codes = [TALKER_CODEC_START_TOKEN_ID, 10, 20, TALKER_CODEC_PAD_TOKEN_ID, 30, TALKER_CODEC_END_TOKEN_ID]
    assert strip_codec_boundaries(raw_codes) == [10, 20, 30]

    # 2. 测试 Thinker -> Talker 投影处理器（talker_embed_tokens 与 Thinker 同维 16，经 proj 投到 8）
    proj = nn.Linear(16, 8, bias=False)
    talker_emb = nn.Embedding(8448, 16)
    t2t = Qwen25Thinker2TalkerProcessor(
        target_stage_id=1,
        thinker_to_talker_proj=proj,
        talker_embed_tokens=talker_emb,
    )
    out_pre = StageOutput(
        req_id="r1",
        stage_id=0,
        payload=StagePayload(req_id="r1", stage_id=0, token_ids=[1], tensors={"hidden": torch.ones(5, 16)}),
        finished=False,
    )
    out_dec = StageOutput(
        req_id="r1",
        stage_id=0,
        payload=StagePayload(req_id="r1", stage_id=0, token_ids=[2], tensors={"hidden": torch.ones(1, 16)}),
        finished=True,
    )
    assert t2t.process(out_pre) == []
    talker_payloads = t2t.process(out_dec)
    assert len(talker_payloads) == 1
    # 5 个 prefill hidden + 1 个 codec_bos -> [6, 8]
    assert talker_payloads[0].tensors["inputs_embeds"].shape == (6, 8)
    assert talker_payloads[0].metadata["trailing_text_hidden"].shape == (1, 8)

    # 3. 测试 Talker -> Token2Wav 流式过滤与分块
    t2w = Qwen25Talker2Token2WavProcessor(target_stage_id=2, chunk_ramp=(2, 4), left_context=1)
    p1 = t2w.process(
        StageOutput(
            req_id="r1",
            stage_id=1,
            payload=StagePayload(req_id="r1", stage_id=1, token_ids=[TALKER_CODEC_START_TOKEN_ID, 11, 12]),
            finished=False,
        ),
        async_chunk=True,
    )
    assert len(p1) == 1 and p1[0].token_ids == [11, 12]


def test_full_streaming_thinker_to_talker_and_stall_gating() -> None:
    """验证 Thinker->Talker 全链路流式（Prefill 即刻发车 + 提词器空队列挂起 + 动态追加恢复）。"""
    proj = nn.Linear(16, 8, bias=False)
    talker_emb = nn.Embedding(8448, 16)
    tts_eos = torch.ones(1, 8) * 9.0
    tts_pad = torch.ones(1, 8) * 7.0
    t2t = Qwen25Thinker2TalkerProcessor(
        target_stage_id=1,
        thinker_to_talker_proj=proj,
        talker_embed_tokens=talker_emb,
        tts_eos_embed=tts_eos,
        tts_pad_embed=tts_pad,
    )

    # 1. Thinker Prefill 完成（finished=False）-> 立刻吐出 chunk 0 启动 Talker
    p0 = t2t.process(
        StageOutput(
            req_id="rs",
            stage_id=0,
            payload=StagePayload(req_id="rs", stage_id=0, token_ids=[1], tensors={"hidden": torch.ones(4, 16)}),
            finished=False,
        ),
        async_chunk=True,
    )
    assert len(p0) == 1
    assert p0[0].chunk_idx == 0 and p0[0].is_finished is False
    assert p0[0].tensors["inputs_embeds"].shape == (5, 8)  # 4 prefill + 1 bos
    assert p0[0].metadata["streaming_trailing_input"] is True
    assert p0[0].metadata["upstream_finished"] is False

    # 2. 用极简 Runner 验证 ARStage 追尾挂起与 update_request 恢复
    class _StepRunner:
        def run(self, seqs, is_prefill):
            return [500 + s.num_completion_tokens for s in seqs], [{} for _ in seqs]

    stage1 = ARStage(
        StageConfig(
            stage_id=1,
            model_stage="talker",
            execution_type=StageExecutionType.AR,
            kvcache_block_size=4,
            default_sampling_params=SamplingParams(max_tokens=4),
        ),
        model_runner=_StepRunner(),  # type: ignore[arg-type]
        num_kvcache_blocks=8,
        enable_prefix_caching=False,
    )
    stage1.add_request(p0[0])

    # Talker Prefill 立即产出第 1 个音频 token
    outs_prefill = stage1.step()
    assert len(outs_prefill) == 1

    # 此时提词器为空且上游未结束 -> Talker 必须挂起（返回空列表，不报错也不误用 pad）
    assert stage1.step() == []
    assert stage1.has_pending() is True

    # Thinker 吐出第 1 个 Decode 字 -> 追加给 Talker -> Talker 立即恢复推进 1 步
    p1 = t2t.process(
        StageOutput(
            req_id="rs",
            stage_id=0,
            payload=StagePayload(req_id="rs", stage_id=0, token_ids=[2], tensors={"hidden": torch.ones(1, 16)}),
            finished=False,
        ),
        async_chunk=True,
    )
    assert len(p1) == 1 and p1[0].tensors["trailing_text_chunk"].shape == (1, 8)
    stage1.update_request(p1[0])
    assert len(stage1.step()) == 1
    # 再次追尾 -> 再次挂起
    assert stage1.step() == []

    # Thinker 结束（附带 tts_eos）-> 解锁后 Talker 可自由用 tts_pad 跑完剩余 max_tokens
    p2 = t2t.process(
        StageOutput(
            req_id="rs",
            stage_id=0,
            payload=StagePayload(req_id="rs", stage_id=0, token_ids=[3], tensors={"hidden": torch.ones(1, 16)}),
            finished=True,
        ),
        async_chunk=True,
    )
    assert len(p2) == 1 and p2[0].is_finished is True
    assert p2[0].tensors["trailing_text_chunk"].shape == (2, 8)  # 1 decode + 1 tts_eos
    stage1.update_request(p2[0])

    remaining = 0
    while stage1.has_pending():
        remaining += len(stage1.step())
    assert remaining == 2  # 共 max_tokens=4，前面已跑 2 步，剩余 2 步全部跑完
    assert len(stage1.block_manager.free_block_ids) == 8
