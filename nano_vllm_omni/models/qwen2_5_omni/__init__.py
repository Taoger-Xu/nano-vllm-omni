"""Qwen2.5-Omni-3B 三阶段全模态适配模块。"""

from nano_vllm_omni.models.qwen2_5_omni.engine import (
    Qwen25OmniEngine,
    Qwen25OmniRequest,
    Qwen25OmniResult,
)
from nano_vllm_omni.models.qwen2_5_omni.paged_backend import HFQwen25PagedBackend
from nano_vllm_omni.models.qwen2_5_omni.pipeline import build_qwen25_omni_pipeline_config
from nano_vllm_omni.models.qwen2_5_omni.processor import (
    TALKER_CODEC_END_TOKEN_ID,
    TALKER_CODEC_PAD_TOKEN_ID,
    TALKER_CODEC_START_TOKEN_ID,
    Qwen25Talker2Token2WavProcessor,
    Qwen25Thinker2TalkerProcessor,
    strip_codec_boundaries,
)

__all__ = [
    "HFQwen25PagedBackend",
    "Qwen25OmniEngine",
    "Qwen25OmniRequest",
    "Qwen25OmniResult",
    "Qwen25Talker2Token2WavProcessor",
    "Qwen25Thinker2TalkerProcessor",
    "TALKER_CODEC_END_TOKEN_ID",
    "TALKER_CODEC_PAD_TOKEN_ID",
    "TALKER_CODEC_START_TOKEN_ID",
    "build_qwen25_omni_pipeline_config",
    "strip_codec_boundaries",
]
