"""单元测试：验证 BlockManager、ARScheduler 与 ARStage 端到端集成。"""

from __future__ import annotations

import torch

from nano_vllm_omni.config import PipelineConfig, SamplingParams, StageConfig, StageExecutionType
from nano_vllm_omni.orchestrator import Orchestrator
from nano_vllm_omni.payload import StageOutput, StagePayload
from nano_vllm_omni.processor import BaseStageInputProcessor, TokenChunkRampProcessor
from nano_vllm_omni.stages.ar import (
    ARScheduler,
    ARStage,
    BaseARModelRunner,
    BlockManager,
    OmniSequence,
    SequenceStatus,
)
from nano_vllm_omni.stages.gen_stage import GenStage


class _MockARRunner(BaseARModelRunner):
    """用于单测的轻量 AR 执行器：记录每次调度并输出可控 token 与隐藏状态。"""

    def __init__(self, hidden_size: int = 16, eos_token_id: int = 999) -> None:
        self.hidden_size = hidden_size
        self.eos_token_id = eos_token_id
        self.prefill_cached_record: dict[str, int] = {}

    def run(
        self,
        seqs: list[OmniSequence],
        is_prefill: bool,
    ) -> tuple[list[int], list[dict[str, torch.Tensor]]]:
        token_ids: list[int] = []
        aux_list: list[dict[str, torch.Tensor]] = []
        for seq in seqs:
            if is_prefill:
                self.prefill_cached_record[seq.req_id] = seq.num_cached_tokens
            step_idx = seq.num_completion_tokens
            # 允许通过 metadata["target_len"] 控制每条请求提前遇到 eos
            target_len = seq.metadata.get("target_len")
            if target_len is not None and step_idx + 1 >= int(target_len):
                tok = self.eos_token_id
            else:
                tok = 100 + step_idx
            token_ids.append(tok)
            aux_list.append(
                {
                    "hidden": torch.ones(1, self.hidden_size, dtype=torch.float32) * float(step_idx + 1),
                }
            )
        return token_ids, aux_list


class _AccumulateThinker2TalkerProcessor(BaseStageInputProcessor):
    """模拟 Thinker -> Talker：同步模式下攒完 hidden 后一次性投影给 Talker。"""

    def __init__(self, target_stage_id: int, talker_hidden: int = 8) -> None:
        self.target_stage_id = target_stage_id
        self.talker_hidden = talker_hidden
        self._buf: dict[str, list[torch.Tensor]] = {}

    def process(
        self,
        upstream_output: StageOutput,
        async_chunk: bool = False,
    ) -> list[StagePayload]:
        req_id = upstream_output.req_id
        hidden = upstream_output.payload.tensors.get("hidden")
        if hidden is not None:
            self._buf.setdefault(req_id, []).append(hidden)

        if not upstream_output.finished:
            return []

        stacked = torch.cat(self._buf.get(req_id, []), dim=0)  # [T, H_thinker]
        # 模拟线性投影降维：H_thinker -> H_talker
        projected = stacked[:, : self.talker_hidden].contiguous()
        return [
            StagePayload(
                req_id=req_id,
                stage_id=self.target_stage_id,
                chunk_idx=0,
                is_finished=True,
                tensors={"inputs_embeds": projected},
                metadata={"sample_rate": 24000},
            )
        ]

    def cleanup(self, req_id: str) -> None:
        self._buf.pop(req_id, None)


def test_block_manager_prefix_caching_share_and_resurrect() -> None:
    bm = BlockManager(num_blocks=8, block_size=4, enable_prefix_caching=True)

    # 序列 1：长度 6（第 0 块 [1,2,3,4] 满块会被哈希，第 1 块 [5,6] 未满）
    seq1 = OmniSequence("r1", [1, 2, 3, 4, 5, 6], block_size=4)
    bm.allocate(seq1)
    assert seq1.num_cached_tokens == 0
    assert len(seq1.block_table) == 2
    shared_blk_id = seq1.block_table[0]
    assert bm.blocks[shared_blk_id].ref_count == 1

    # 序列 2 共享前缀 [1,2,3,4]，活跃态直接共享物理块（ref_count 变为 2）
    seq2 = OmniSequence("r2", [1, 2, 3, 4, 7, 8], block_size=4)
    bm.allocate(seq2)
    assert seq2.num_cached_tokens == 4
    assert seq2.block_table[0] == shared_blk_id
    assert bm.blocks[shared_blk_id].ref_count == 2

    # 两条序列都释放后，物理块回到 free_block_ids 但保留哈希
    bm.deallocate(seq1)
    bm.deallocate(seq2)
    assert len(bm.free_block_ids) == 8
    assert bm.blocks[shared_blk_id].ref_count == 0

    # 序列 3 再次命中同一前缀：从空闲队列“复活”复用
    seq3 = OmniSequence("r3", [1, 2, 3, 4, 9], block_size=4)
    bm.allocate(seq3)
    assert seq3.num_cached_tokens == 4
    assert seq3.block_table[0] == shared_blk_id
    assert bm.blocks[shared_blk_id].ref_count == 1
    bm.deallocate(seq3)
    assert len(bm.free_block_ids) == 8


def test_block_manager_decode_append_and_disable_prefix_cache() -> None:
    # 测试开启前缀缓存时 Decode 跨块与填满块的哈希登记
    bm = BlockManager(num_blocks=6, block_size=4, enable_prefix_caching=True)
    seq = OmniSequence("r1", [10, 11, 12], block_size=4)
    bm.allocate(seq)
    assert len(seq.block_table) == 1
    assert bm.blocks[seq.block_table[0]].hash == -1

    # 第 4 个 token 刚好填满第 0 块 -> 自动登记哈希
    seq.append_token(13)
    assert bm.can_append(seq)
    bm.may_append(seq)
    assert bm.blocks[seq.block_table[0]].hash != -1

    # 第 5 个 token 跨块 -> 新开第 1 个物理块
    seq.append_token(14)
    assert bm.can_append(seq)
    bm.may_append(seq)
    assert len(seq.block_table) == 2

    bm.deallocate(seq)
    assert len(bm.free_block_ids) == 6

    # 测试关闭前缀缓存（如 Talker 连续 embedding 输入）
    bm_no_cache = BlockManager(num_blocks=6, block_size=4, enable_prefix_caching=False)
    s_a = OmniSequence("a", [1, 2, 3, 4], block_size=4)
    s_b = OmniSequence("b", [1, 2, 3, 4], block_size=4)
    bm_no_cache.allocate(s_a)
    bm_no_cache.allocate(s_b)
    assert s_b.num_cached_tokens == 0
    assert s_a.block_table[0] != s_b.block_table[0]


def test_scheduler_preemption_and_abort() -> None:
    # 故意只给 3 个块（block_size=2），让 2 条并发序列在 Decode 扩容时触发抢占
    cfg = StageConfig(
        stage_id=0,
        model_stage="thinker",
        execution_type=StageExecutionType.AR,
        max_num_seqs=4,
        max_num_batched_tokens=64,
        kvcache_block_size=2,
    )
    bm = BlockManager(num_blocks=3, block_size=2, enable_prefix_caching=False)
    sched = ARScheduler(cfg, bm, eos_token_id=999)

    # r1 需要 1 块（长 2），r2 需要 1 块（长 2），共占 2 块，仅剩 1 空闲块
    r1 = OmniSequence("r1", [1, 2], SamplingParams(max_tokens=3), block_size=2)
    r2 = OmniSequence("r2", [3, 4], SamplingParams(max_tokens=3), block_size=2)
    sched.add(r1)
    sched.add(r2)

    seqs, is_prefill = sched.schedule()
    assert is_prefill is True
    assert [s.req_id for s in seqs] == ["r1", "r2"]
    assert len(bm.free_block_ids) == 1

    # Prefill 结束各追加 1 个 token -> 长度均变为 3（% 2 == 1），下一轮 Decode 各需新开 1 块
    sched.postprocess(seqs, [10, 20])
    # 仅剩 1 块，r1 先拿走最后 1 块，r2 拿不到块触发抢占（退回 waiting）
    seqs, is_prefill = sched.schedule()
    assert is_prefill is False
    assert [s.req_id for s in seqs] == ["r1"]
    assert r2.status == SequenceStatus.WAITING
    assert len(r2.block_table) == 0

    # 中止 r2，确认队列和块计数无泄漏
    sched.abort("r2")
    assert r2.status == SequenceStatus.FINISHED
    sched.abort("r1")
    assert sched.is_finished()
    assert len(bm.free_block_ids) == 3


def test_4_requests_3stage_ar_omni_pipeline() -> None:
    """用 4 个并发请求跑通 ARStage(Thinker) -> ARStage(Talker) -> GenStage(Token2Wav)。"""
    cfg = PipelineConfig(
        model_path="dummy/qwen2.5-omni-3b",
        model_arch="DummyQwen25Omni",
        async_chunk=True,
        stages=(
            StageConfig(
                stage_id=0,
                model_stage="thinker",
                execution_type=StageExecutionType.AR,
                input_sources=(),
                final_output=True,
                final_output_type="text",
                max_num_seqs=4,
                kvcache_block_size=4,
                default_sampling_params=SamplingParams(max_tokens=5, stop_token_ids=(999,)),
            ),
            StageConfig(
                stage_id=1,
                model_stage="talker",
                execution_type=StageExecutionType.AR,
                input_sources=(0,),
                max_num_seqs=4,
                kvcache_block_size=4,
                default_sampling_params=SamplingParams(max_tokens=6, stop_token_ids=(8294,)),
            ),
            StageConfig(
                stage_id=2,
                model_stage="token2wav",
                execution_type=StageExecutionType.GENERATION,
                input_sources=(1,),
                final_output=True,
                final_output_type="audio",
                max_num_seqs=4,
            ),
        ),
    )

    thinker_runner = _MockARRunner(hidden_size=16, eos_token_id=999)
    talker_runner = _MockARRunner(hidden_size=8, eos_token_id=8294)

    def vocoder_decode(batch: list[StagePayload]) -> list[StagePayload]:
        out: list[StagePayload] = []
        for item in batch:
            ctx = int(item.metadata.get("left_context_len", 0))
            valid = max(0, len(item.token_ids) - ctx)
            out.append(
                StagePayload(
                    req_id=item.req_id,
                    stage_id=2,
                    chunk_idx=item.chunk_idx,
                    is_finished=item.is_finished,
                    tensors={"audio.waveform": torch.ones(valid * 10, dtype=torch.float32)},
                    metadata={"sample_rate": 24000},
                )
            )
        return out

    stage0 = ARStage(
        cfg.get_stage(0),
        model_runner=thinker_runner,
        num_kvcache_blocks=32,
        eos_token_id=999,
        enable_prefix_caching=True,
    )
    stage1 = ARStage(
        cfg.get_stage(1),
        model_runner=talker_runner,
        num_kvcache_blocks=32,
        eos_token_id=8294,
        enable_prefix_caching=False,
    )
    stage2 = GenStage(cfg.get_stage(2), decode_fn=vocoder_decode)

    processors = {
        (0, 1): _AccumulateThinker2TalkerProcessor(target_stage_id=1, talker_hidden=8),
        (1, 2): TokenChunkRampProcessor(target_stage_id=2, chunk_ramp=(2, 4), left_context=1),
    }

    orch = Orchestrator(cfg, stages={0: stage0, 1: stage1, 2: stage2}, processors=processors)

    # 4 个请求：R0 和 R3 共享前缀 [1, 2, 3, 4]，且 R0 仅生成 2 个 token 率先结束
    shared_prefix = [1, 2, 3, 4]
    orch.submit(StagePayload(req_id="R0", stage_id=0, token_ids=shared_prefix + [5], metadata={"target_len": 2}))
    orch.submit(StagePayload(req_id="R1", stage_id=0, token_ids=[10, 11, 12, 13, 14, 15], metadata={"target_len": 4}))
    orch.submit(StagePayload(req_id="R2", stage_id=0, token_ids=[20, 21, 22, 23, 24], metadata={"target_len": 3}))
    orch.submit(StagePayload(req_id="R3", stage_id=0, token_ids=shared_prefix + [6, 7], metadata={"target_len": 5}))

    outputs = list(orch.run_until_complete())

    # 校验前缀缓存命中：R3 复用了 R0 的首个完整块（4 tokens）
    assert thinker_runner.prefill_cached_record["R0"] == 0
    assert thinker_runner.prefill_cached_record["R3"] == 4

    # 校验 4 条请求均完成了文本与音频双输出
    finished_text_reqs = {o.req_id for o in outputs if o.modality == "text" and o.finished}
    finished_audio_reqs = {o.req_id for o in outputs if o.modality == "audio" and o.finished}
    assert finished_text_reqs == {"R0", "R1", "R2", "R3"}
    assert finished_audio_reqs == {"R0", "R1", "R2", "R3"}

    # 校验无 KV 块泄漏：两个 ARStage 的所有物理块全部归还
    assert len(stage0.block_manager.free_block_ids) == 32
    assert len(stage1.block_manager.free_block_ids) == 32
