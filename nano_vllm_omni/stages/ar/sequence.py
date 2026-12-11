"""Omni 自回归序列状态定义（扩展自 nano-vllm 的 Sequence）。"""

from __future__ import annotations

from enum import Enum, auto
from typing import Any

import torch

from nano_vllm_omni.config import SamplingParams


class SequenceStatus(Enum):
    """自回归序列在调度器中的生命周期状态。"""

    WAITING = auto()   # 等待 Prefill（或被抢占后等待重新分配显存块）
    RUNNING = auto()   # 已分配 KV 显存块，正在执行 Decode
    FINISHED = auto()  # 已命中停止符、达到 max_tokens 或被中止


class OmniSequence:
    """单条 AR 请求的执行状态，包含 PagedAttention 块表与 Omni 扩展字段。"""

    def __init__(
        self,
        req_id: str,
        token_ids: list[int],
        sampling_params: SamplingParams | None = None,
        block_size: int = 256,
        inputs_embeds: torch.Tensor | None = None,
        multi_modal_data: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not token_ids and inputs_embeds is None:
            raise ValueError(f"请求 {req_id} 必须提供 token_ids 或 inputs_embeds")

        self.req_id = req_id
        self.block_size = block_size
        self.status = SequenceStatus.WAITING

        # 如果只给了 inputs_embeds（例如 Talker 仅传连续特征），用 0 占位对齐序列长度
        if token_ids:
            self.token_ids = list(token_ids)
        else:
            assert inputs_embeds is not None
            self.token_ids = [0] * int(inputs_embeds.shape[0])

        self.last_token = self.token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(self.token_ids)
        self.num_cached_tokens = 0
        self.block_table: list[int] = []

        params = sampling_params or SamplingParams()
        self.sampling_params = params
        self.temperature = params.temperature
        self.max_tokens = params.max_tokens
        self.ignore_eos = params.ignore_eos
        self.stop_token_ids = set(params.stop_token_ids)

        # Omni 扩展字段：多模态原始输入、预计算 embedding、以及累计给下游的辅助张量
        self.inputs_embeds = inputs_embeds
        self.multi_modal_data = multi_modal_data
        self.aux_outputs: dict[str, list[torch.Tensor]] = {}
        self.metadata: dict[str, Any] = dict(metadata or {})

    def __len__(self) -> int:
        return self.num_tokens

    def __getitem__(self, key: int | slice) -> Any:
        return self.token_ids[key]

    @property
    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self) -> int:
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self) -> list[int]:
        return self.token_ids[: self.num_prompt_tokens]

    @property
    def completion_token_ids(self) -> list[int]:
        return self.token_ids[self.num_prompt_tokens :]

    @property
    def num_cached_blocks(self) -> int:
        return self.num_cached_tokens // self.block_size

    @property
    def num_blocks(self) -> int:
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self) -> int:
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i: int) -> list[int]:
        """返回第 i 个逻辑块对应的 token_ids 切片。"""
        assert 0 <= i < self.num_blocks
        return self.token_ids[i * self.block_size : (i + 1) * self.block_size]

    def append_token(self, token_id: int) -> None:
        """在 Decode 步末尾追加一个新采样出的 token。"""
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def record_aux_outputs(self, step_aux: dict[str, torch.Tensor]) -> None:
        """记录本步产出的辅助张量（如 hidden_states / embed）。"""
        for key, tensor in step_aux.items():
            self.aux_outputs.setdefault(key, []).append(tensor)

    def can_decode_step(self) -> bool:
        """判断当前序列在流式上游模式下是否已凑够本步 Decode 所需的条件向量。

        用于 Thinker -> Talker 边想边说场景：若 Talker 追尾 Thinker（提词器暂空且上游未结束），
        返回 False 让调度器暂时挂起该序列，避免误用 tts_pad_embed 导致提前截断。
        """
        if not self.metadata.get("streaming_trailing_input", False):
            return True
        if self.metadata.get("upstream_finished", False):
            return True
        trailing = self.metadata.get("trailing_text_hidden")
        if not isinstance(trailing, torch.Tensor):
            return False
        # 第 k 步 Decode（num_completion_tokens == k）需要读取 trailing[k - 1]
        return trailing.shape[0] >= self.num_completion_tokens
