"""Qwen2.5-Omni-3B 默认三阶段 PipelineConfig 定义。"""

from __future__ import annotations

from nano_vllm_omni.config import (
    PipelineConfig,
    SamplingParams,
    StageConfig,
    StageExecutionType,
)

# Qwen2.5-Omni Talker 音频结束符（对应 vllm-omni 中的 TALKER_CODEC_END_TOKEN_ID）
QWEN25_TALKER_EOS_TOKEN_ID = 8294
# Qwen2.5-Omni Thinker 文本结束符（<|im_end|>）
QWEN25_THINKER_EOS_TOKEN_ID = 151645


def build_qwen25_omni_pipeline_config(
    model_path: str,
    async_chunk: bool = False,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    thinker_max_tokens: int = 128,
    talker_max_tokens: int = 512,
    kvcache_block_size: int = 256,
) -> PipelineConfig:
    """构建 Qwen2.5-Omni-3B 的 3-Stage 拓扑：Thinker(AR) -> Talker(AR) -> Token2Wav(Gen)。"""
    return PipelineConfig(
        model_path=model_path,
        model_arch="Qwen2_5OmniForConditionalGeneration",
        async_chunk=async_chunk,
        dtype=dtype,
        device=device,
        stages=(
            StageConfig(
                stage_id=0,
                model_stage="thinker",
                execution_type=StageExecutionType.AR,
                input_sources=(),
                final_output=True,
                final_output_type="text",
                max_num_seqs=16,
                max_num_batched_tokens=8192,
                kvcache_block_size=kvcache_block_size,
                gpu_memory_utilization=0.35,
                default_sampling_params=SamplingParams(
                    temperature=0.0,
                    max_tokens=thinker_max_tokens,
                    stop_token_ids=(QWEN25_THINKER_EOS_TOKEN_ID,),
                ),
            ),
            StageConfig(
                stage_id=1,
                model_stage="talker",
                execution_type=StageExecutionType.AR,
                input_sources=(0,),
                final_output=False,
                max_num_seqs=16,
                max_num_batched_tokens=8192,
                kvcache_block_size=kvcache_block_size,
                gpu_memory_utilization=0.15,
                default_sampling_params=SamplingParams(
                    temperature=0.9,
                    top_p=0.8,
                    top_k=40,
                    max_tokens=talker_max_tokens,
                    stop_token_ids=(QWEN25_TALKER_EOS_TOKEN_ID,),
                    seed=42,
                ),
            ),
            StageConfig(
                stage_id=2,
                model_stage="token2wav",
                execution_type=StageExecutionType.GENERATION,
                input_sources=(1,),
                final_output=True,
                final_output_type="audio",
                max_num_seqs=8,
            ),
        ),
    )
