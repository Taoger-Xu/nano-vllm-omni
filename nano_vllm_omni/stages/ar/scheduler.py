"""ARStage 连续批处理调度器（Prefill 优先 + Decode 显存抢占 + 请求中止）。"""

from __future__ import annotations

from collections import deque

from nano_vllm_omni.config import StageConfig
from nano_vllm_omni.stages.ar.block_manager import BlockManager
from nano_vllm_omni.stages.ar.sequence import OmniSequence, SequenceStatus


class ARScheduler:
    """基于 PagedAttention 的 Continuous Batching 调度器（参考 nano-vllm）。"""

    def __init__(
        self,
        config: StageConfig,
        block_manager: BlockManager,
        eos_token_id: int | None = None,
    ) -> None:
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos_token_id = eos_token_id
        self.block_manager = block_manager

        self.waiting: deque[OmniSequence] = deque()
        self.running: deque[OmniSequence] = deque()
        self._req_index: dict[str, OmniSequence] = {}

    def is_finished(self) -> bool:
        """判断是否已无任何等待中或运行中的序列。"""
        return not self.waiting and not self.running

    def has_pending(self) -> bool:
        return not self.is_finished()

    def get_sequence(self, req_id: str) -> OmniSequence | None:
        """按 req_id 查询仍在等待或运行中的序列（供流式 update_request 使用）。"""
        return self._req_index.get(req_id)

    def add(self, seq: OmniSequence) -> None:
        """将新请求加入 waiting 队列。"""
        if seq.req_id in self._req_index:
            raise ValueError(f"重复提交正在进行的 req_id: {seq.req_id}")
        self.waiting.append(seq)
        self._req_index[seq.req_id] = seq

    def schedule(self) -> tuple[list[OmniSequence], bool]:
        """执行一轮调度，返回 (本步待执行序列列表, is_prefill)。"""
        # 阶段 A：Prefill 优先，在 token 预算和空闲块允许范围内尽可能合批
        scheduled_seqs: list[OmniSequence] = []
        num_seqs = 0
        num_batched_tokens = 0
        while self.waiting and num_seqs < self.max_num_seqs:
            seq = self.waiting[0]
            if (
                num_batched_tokens + len(seq) > self.max_num_batched_tokens
                or not self.block_manager.can_allocate(seq)
            ):
                break
            num_seqs += 1
            self.block_manager.allocate(seq)
            num_batched_tokens += len(seq) - seq.num_cached_tokens
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True

        # 阶段 B：Decode 调度，若物理块不足则从 running 队尾抢占腾出显存
        # 对处于流式追尾等待（can_decode_step() == False）的序列暂时挂起跳过本步
        stalled_seqs: list[OmniSequence] = []
        while self.running and num_seqs < self.max_num_seqs:
            seq = self.running.popleft()
            if not seq.can_decode_step():
                stalled_seqs.append(seq)
                continue
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                num_seqs += 1
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)

        # 将挂起等待上游的序列和本步调度序列归还 running 队列
        if stalled_seqs:
            self.running.extendleft(reversed(stalled_seqs))
        if not scheduled_seqs:
            if stalled_seqs:
                return [], False
            raise RuntimeError(
                "KV Cache 物理块不足，无法调度任何序列；请增大 num_blocks 或减小 max_tokens。"
            )
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: OmniSequence) -> None:
        """抢占一条运行中的序列：释放其全部物理块并插回 waiting 队头等待重算。"""
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(
        self,
        seqs: list[OmniSequence],
        token_ids: list[int],
    ) -> list[bool]:
        """写入本步采样出的 token，并判断各序列是否结束；返回 finished 标志列表。"""
        finished_flags: list[bool] = []
        for seq, token_id in zip(seqs, token_ids):
            seq.append_token(token_id)
            hit_eos = (
                not seq.ignore_eos
                and (
                    (self.eos_token_id is not None and token_id == self.eos_token_id)
                    or token_id in seq.stop_token_ids
                )
            )
            hit_max = seq.num_completion_tokens >= seq.max_tokens
            is_done = hit_eos or hit_max
            finished_flags.append(is_done)
            if is_done:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
                self._req_index.pop(seq.req_id, None)
        return finished_flags

    def abort(self, req_id: str) -> None:
        """中止指定请求，从队列中移除并释放其占用的物理 KV 块。"""
        seq = self._req_index.pop(req_id, None)
        if seq is None:
            return
        if seq.status == SequenceStatus.WAITING:
            self.waiting.remove(seq)
        elif seq.status == SequenceStatus.RUNNING:
            self.running.remove(seq)
            self.block_manager.deallocate(seq)
        seq.status = SequenceStatus.FINISHED
