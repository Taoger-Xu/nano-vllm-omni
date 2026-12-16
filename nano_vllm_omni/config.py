"""声明式 Stage 与 Pipeline 配置定义。"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any


def _to_json_value(value: Any) -> Any:
    """递归将 dataclass / Enum / tuple 转为纯 JSON 可序列化结构。"""
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _to_json_value(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, (list, tuple)):
        return [_to_json_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_json_value(v) for k, v in value.items()}
    return value


class StageExecutionType(str, Enum):
    """逻辑 Stage 的执行范式。"""

    AR = "ar"                 # 基于 PagedAttention 的自回归阶段（如 Thinker / Talker）
    GENERATION = "generation" # 非自回归的块/静态解码阶段（如 Token2Wav / Code2Wav）
    DIFFUSION = "diffusion"   # 多步去噪生成阶段（如 DiT + VAE）


@dataclass
class SamplingParams:
    """单 Stage 或单请求的采样参数。"""

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    max_tokens: int = 512
    stop_token_ids: tuple[int, ...] = ()
    ignore_eos: bool = False
    seed: int | None = None

    def to_json_dict(self) -> dict[str, Any]:
        """导出纯 JSON 兼容字典，便于实验记录与基准对比。"""
        return _to_json_value(self)


@dataclass
class StageConfig:
    """全模态流水线中单个逻辑 Stage 的配置。"""

    stage_id: int
    model_stage: str
    execution_type: StageExecutionType
    input_sources: tuple[int, ...] = ()
    final_output: bool = False
    final_output_type: str | None = None  # 输出模态："text" / "audio" / "image" / "video"

    # PagedAttention 与批处理配置（ARStage 使用）
    max_num_seqs: int = 16
    max_num_batched_tokens: int = 8192
    kvcache_block_size: int = 256
    gpu_memory_utilization: float = 0.3
    enforce_eager: bool = True

    # 跨 Stage 处理器与默认采样参数
    processor_cls: str | None = None
    default_sampling_params: SamplingParams = field(default_factory=SamplingParams)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        """导出纯 JSON 兼容字典。"""
        return _to_json_value(self)


@dataclass
class PipelineConfig:
    """连接多个异构 Stage 的声明式 DAG 拓扑配置。"""

    model_path: str
    model_arch: str
    stages: tuple[StageConfig, ...]
    async_chunk: bool = False
    dtype: str = "bfloat16"
    device: str = "cuda:0"

    def __post_init__(self) -> None:
        stage_ids = [s.stage_id for s in self.stages]
        if len(stage_ids) != len(set(stage_ids)):
            raise ValueError(f"Duplicate stage_id in PipelineConfig: {stage_ids}")
        known = set(stage_ids)
        for stage in self.stages:
            for src in stage.input_sources:
                if src not in known:
                    raise ValueError(
                        f"Stage {stage.stage_id} references unknown input_source {src}"
                    )
                if src == stage.stage_id:
                    raise ValueError(f"Stage {stage.stage_id} cannot depend on itself")

    def get_stage(self, stage_id: int) -> StageConfig:
        for stage in self.stages:
            if stage.stage_id == stage_id:
                return stage
        raise KeyError(f"Unknown stage_id: {stage_id}")

    def entry_stage_ids(self) -> list[int]:
        return [s.stage_id for s in self.stages if not s.input_sources]

    def downstream_map(self) -> dict[int, list[int]]:
        mapping: dict[int, list[int]] = {s.stage_id: [] for s in self.stages}
        for stage in self.stages:
            for src in stage.input_sources:
                mapping[src].append(stage.stage_id)
        return mapping

    def to_json_dict(self) -> dict[int, Any] | dict[str, Any]:
        """导出完整流水线拓扑的纯 JSON 兼容字典，便于实验与评测归档。"""
        return _to_json_value(self)
