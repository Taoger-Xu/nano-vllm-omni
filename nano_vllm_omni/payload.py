"""统一的跨 Stage 数据信封与输出契约。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final

import torch


class PayloadTensorKeys:
    """StagePayload.tensors 的显式标准键名契约（避免跨 Stage 魔法字符串）。"""

    HIDDEN: Final[str] = "hidden"                          # 上游 AR 隐藏状态（如 Thinker -> Talker）
    INPUTS_EMBEDS: Final[str] = "inputs_embeds"            # 连续向量输入（如 Talker / 多模态融合）
    TRAILING_TEXT_CHUNK: Final[str] = "trailing_text_chunk"  # 流式 0->1 增量提词器特征块
    AUDIO_WAVEFORM: Final[str] = "audio.waveform"          # 1D 音频波形张量
    IMAGE: Final[str] = "image"                            # 2D 图像张量
    VIDEO: Final[str] = "video"                            # 3D 视频张量 [F, H, W, 3]


class PayloadMetaKeys:
    """StagePayload.metadata 的显式标准键名契约（避免跨 Stage 魔法字符串）。"""

    TEXT: Final[str] = "text"
    SAMPLE_RATE: Final[str] = "sample_rate"
    SPEAKER: Final[str] = "speaker"
    LEFT_CONTEXT_LEN: Final[str] = "left_context_len"
    IMAGE: Final[str] = "image"
    FPS: Final[str] = "fps"
    SAMPLING_PARAMS: Final[str] = "sampling_params"
    NUM_CHUNKS: Final[str] = "num_chunks"
    NUM_INFERENCE_STEPS: Final[str] = "num_inference_steps"
    STREAMING_TRAILING_INPUT: Final[str] = "streaming_trailing_input"
    TRAILING_TEXT_HIDDEN: Final[str] = "trailing_text_hidden"
    UPSTREAM_FINISHED: Final[str] = "upstream_finished"
    TTS_PAD_EMBED: Final[str] = "tts_pad_embed"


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
    """一次增量输出。流式解码时 text 仅含新增文字，字符尚未完整时为空串。

    非文本事件或未提供解码器的模型允许 text 为 None。finished 只标记对应
    阶段结束，整条请求以流迭代结束为准。
    """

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
    elapsed_s: float | None = None  # 入口记录的事件交付相对耗时，单位为秒
