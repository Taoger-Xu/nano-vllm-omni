"""PagedAttention 物理块管理器（支持自动前缀缓存 Prefix Caching）。"""

from __future__ import annotations

import hashlib
import struct
from collections import deque

from nano_vllm_omni.stages.ar.sequence import OmniSequence


class Block:
    """单个物理 KV Cache 块的元数据。"""

    def __init__(self, block_id: int) -> None:
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids: list[int] = []

    def update(self, block_hash: int, token_ids: list[int]) -> None:
        """块被填满后登记链式前缀哈希与对应 token 序列。"""
        self.hash = block_hash
        self.token_ids = list(token_ids)

    def reset(self) -> None:
        """重新分配该物理块时重置引用计数与缓存标记。"""
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:
    """块级 KV Cache 分配器（参考 nano-vllm，支持按 Stage 开关前缀缓存）。

    - Thinker 等纯 token 驱动的 AR Stage 可开启 ``enable_prefix_caching=True``；
    - Talker 等依赖连续 ``inputs_embeds`` 的 AR Stage 应关闭前缀哈希复用。
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        enable_prefix_caching: bool = True,
    ) -> None:
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks 和 block_size 必须为正整数")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching

        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = {}
        # 空闲块 FIFO 队列：从队头分配、释放时归还队尾，天然形成近似 LRU 驱逐
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1) -> int:
        """计算完整块的 64 位链式前缀哈希（不依赖外部 xxhash 库）。"""
        h = hashlib.blake2b(digest_size=8)
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little", signed=False))
        h.update(struct.pack(f"<{len(token_ids)}q", *token_ids))
        return int.from_bytes(h.digest(), "little", signed=False)

    def _allocate_block(self, block_id: int) -> Block:
        block = self.blocks[block_id]
        assert block.ref_count == 0
        block.reset()
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        return block

    def _deallocate_block(self, block_id: int) -> None:
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        # 故意保留 block.hash 和 block.token_ids，放回队尾等待可能的“复活”复用
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: OmniSequence) -> bool:
        """判断当前空闲块数量是否足以满足整条序列的 Prefill 分配。"""
        return len(self.free_block_ids) >= seq.num_blocks

    def _use_prefix_cache(self, seq: OmniSequence) -> bool:
        """仅对纯 token 序列启用前缀哈希（多模态占位符或连续 embedding 不参与 token 哈希）。"""
        return (
            self.enable_prefix_caching
            and seq.multi_modal_data is None
            and seq.inputs_embeds is None
        )

    def allocate(self, seq: OmniSequence) -> None:
        """为进入 Prefill 的序列分配物理块表（开启前缀缓存时自动复用命中块）。"""
        assert not seq.block_table
        use_cache = self._use_prefix_cache(seq)
        h = -1
        cache_miss = not use_cache

        for i in range(seq.num_blocks):
            token_ids = seq.block(i)
            is_full_block = len(token_ids) == self.block_size
            if use_cache and is_full_block:
                h = self.compute_hash(token_ids, h)
            else:
                h = -1

            block_id = self.hash_to_block_id.get(h, -1) if (not cache_miss and h != -1) else -1
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                cache_miss = True

            if cache_miss:
                block_id = self.free_block_ids[0]
                block = self._allocate_block(block_id)
            else:
                # 前缀命中：跳过这部分 token 的 Prefill 计算
                seq.num_cached_tokens += self.block_size
                if block_id in self.used_block_ids:
                    # 正在被其他活跃请求使用：直接增加引用计数共享
                    block = self.blocks[block_id]
                    block.ref_count += 1
                else:
                    # 已归还到空闲队列但尚未被覆写：从空闲队列中“复活”复用
                    block = self._allocate_block(block_id)

            if use_cache and h != -1:
                block.update(h, token_ids)
                self.hash_to_block_id[h] = block_id
            seq.block_table.append(block_id)

    def deallocate(self, seq: OmniSequence) -> None:
        """释放序列占用的所有物理块（引用计数归零后归还空闲队列队尾）。"""
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: OmniSequence) -> bool:
        """判断 Decode 步是否能为该序列追加新 token（跨块边界时需要 1 个空闲块）。"""
        need_new_block = (len(seq) % self.block_size == 1)
        return len(self.free_block_ids) >= int(need_new_block)

    def may_append(self, seq: OmniSequence) -> None:
        """根据当前序列长度处理 Decode 步的 3 种块边界情况。"""
        use_cache = self._use_prefix_cache(seq)
        block_table = seq.block_table
        last_block = self.blocks[block_table[-1]]

        if len(seq) % self.block_size == 1:
            # 上一块已填满，新开 1 个物理块
            if use_cache:
                assert last_block.hash != -1
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)
            block_table.append(block_id)
        elif len(seq) % self.block_size == 0:
            # 当前最后一块刚好被本步新 token 填满：登记链式前缀哈希供后续复用
            if use_cache:
                assert last_block.hash == -1
                token_ids = seq.block(seq.num_blocks - 1)
                prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1
                h = self.compute_hash(token_ids, prefix)
                last_block.update(h, token_ids)
                self.hash_to_block_id[h] = last_block.block_id
        else:
            # 仍在向未满的当前块写入，无需分配新块也不登记哈希
            if use_cache:
                assert last_block.hash == -1
