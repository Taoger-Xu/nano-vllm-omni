"""统一的跨 Stage 数据信封与输出契约。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class StagePayload:
    """通过 Connector 在不同 Stage 之间传递的统一数据信封。"""

    req_id: str
    stage_id: int
    chunk_idx: int = 0
    is_finished: bool = True

    # 离散 token 序列（文本 token 或音频 codec token）
    token_ids: list[int] = field(default_factory=list)

    # 命名张量负载（单进程模式下直接传递 GPU Tensor 引用，零拷贝）
    tensors: dict[str, torch.Tensor] = field(default_factory=dict)

    # 原始多模态输入（图像 / 音频 / 视频），通常由入口 Stage 消费
    multi_modal_data: dict[str, Any] | None = None

    # 控制元数据（如 speaker、sample_rate、采样参数覆盖等）
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StageOutput:
    """单个 Stage 一次 step() 调用产出的单条请求结果。"""

    req_id: str
    stage_id: int
    payload: StagePayload
    finished: bool


@dataclass
class OmniOutput:
    """Orchestrator 向用户返回的多模态输出结果。"""

    req_id: str
    modality: str  # 输出模态："text" / "audio" / "image" / "video"
    text: str | None = None
    audio: torch.Tensor | None = None
    sample_rate: int | None = None
    image: Any | None = None
    video: torch.Tensor | None = None
    fps: int | None = None
    token_ids: list[int] = field(default_factory=list)
    chunk_idx: int = 0
    finished: bool = False
