# nano-vllm-omni 核心接口签名（M0 Interface Spec）

本文档定义 `nano-vllm-omni` 在进入 M1 编码前冻结的核心接口签名。
设计目标：
- 直接面向 **Qwen2.5-Omni-3B**（`Thinker[AR] → Talker[AR] → Token2Wav[Gen]`）三阶段全模态流水线；
- `ARStage` 采用与 `nano-vllm` 一致的 **Block-based PagedAttention**（`BlockManager` + `Scheduler` + `Sequence`），同时扩展多模态输入与隐藏状态输出；
- 保持 `BaseStage` 统一契约，确保 M4 接入 `DiffusionStage` 时 `Orchestrator` 与 `Connector` 无需改动。

---

## 1. 配置层（`nano_vllm_omni/config.py`）

```python
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class StageExecutionType(str, Enum):
    AR = "ar"                 # PagedAttention 自回归引擎（Thinker / Talker）
    GENERATION = "generation" # 非自回归前向/块解码引擎（Token2Wav / Code2Wav）
    DIFFUSION = "diffusion"   # 多步去噪引擎（M4 扩展）


@dataclass
class SamplingParams:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    max_tokens: int = 512
    stop_token_ids: tuple[int, ...] = ()
    ignore_eos: bool = False
    seed: int | None = None


@dataclass
class StageConfig:
    stage_id: int
    model_stage: str                           # 如 "thinker" / "talker" / "token2wav"
    execution_type: StageExecutionType
    input_sources: tuple[int, ...] = ()        # 上游 stage_id 列表，空元组表示入口 Stage
    final_output: bool = False                 # 是否向用户暴露最终输出
    final_output_type: str | None = None       # "text" / "audio" / "image"

    # PagedAttention & 调度配置（ARStage 生效）
    max_num_seqs: int = 16
    max_num_batched_tokens: int = 8192
    kvcache_block_size: int = 256
    gpu_memory_utilization: float = 0.3        # 单卡 5090 按 Stage 切分显存预算
    enforce_eager: bool = True                 # M3 开启 CUDA Graph 时设为 False

    # 跨 Stage 转换与流式配置
    processor_cls: str | None = None           # StageInputProcessor 类路径（处理进入本 Stage 的数据）
    default_sampling_params: SamplingParams = field(default_factory=SamplingParams)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineConfig:
    model_path: str
    model_arch: str                            # 如 "Qwen2_5OmniForConditionalGeneration"
    stages: tuple[StageConfig, ...]
    async_chunk: bool = False                  # False=整包同步交接，True=边算边传流式交接
    dtype: str = "bfloat16"
    device: str = "cuda:0"
```

---

## 2. 跨 Stage 数据契约（`nano_vllm_omni/payload.py`）

```python
from dataclasses import dataclass, field
from typing import Any
import torch


@dataclass
class StagePayload:
    """Stage 之间传递的统一数据信封（通过 Connector 运输）。"""
    req_id: str
    stage_id: int                              # 目标或来源 stage_id
    chunk_idx: int = 0                         # 同步模式下恒为 0；async_chunk 下递增
    is_finished: bool = True                   # 当前 chunk 是否为该请求的最后一个块

    # 离散 token（文本 token 或音频 codec token）
    token_ids: list[int] = field(default_factory=list)

    # 张量负载（GPU Tensor 引用，零拷贝传递）：
    # - Thinker -> Talker: {"embed.prefill": [P, H], "hidden.output": [T, H], "ids.prompt": [P], "ids.output": [T]}
    # - Talker  -> Token2Wav: {"codes.audio": [C]}
    # - Token2Wav -> User: {"audio.waveform": [N]}
    tensors: dict[str, torch.Tensor] = field(default_factory=dict)

    # 原始多模态输入（仅入口 Stage 使用，如 {"image": ..., "audio": ..., "video": ...}）
    multi_modal_data: dict[str, Any] | None = None

    # 附加控制信息（如 speaker="Chelsie"、采样参数覆盖、sample_rate=24000）
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StageOutput:
    """单个 Stage 一次 step() 产出的单条请求结果。"""
    req_id: str
    stage_id: int
    payload: StagePayload
    finished: bool                             # 该请求在本 Stage 是否完全结束


@dataclass
class OmniOutput:
    """对外返回给用户的统一结果（支持流式 yield 或最终聚合）。"""
    req_id: str
    modality: str                              # "text" / "audio" / "image"
    text: str | None = None
    audio: torch.Tensor | None = None          # 1D float32 waveform
    sample_rate: int | None = None
    image: Any | None = None
    chunk_idx: int = 0
    finished: bool = False
```

---

## 3. Stage 统一执行抽象（`nano_vllm_omni/stages/base.py`）

```python
from abc import ABC, abstractmethod
from nano_vllm_omni.config import StageConfig
from nano_vllm_omni.payload import StageOutput, StagePayload


class BaseStage(ABC):
    """所有异构 Stage（AR / Generation / Diffusion）的统一执行契约。"""

    def __init__(self, config: StageConfig):
        self.config = config
        self.stage_id = config.stage_id

    @abstractmethod
    def add_request(self, payload: StagePayload) -> None:
        """提交一个新请求进入本 Stage 的等待队列。"""

    def update_request(self, payload: StagePayload) -> None:
        """在 async_chunk 模式下，向已有请求追加新的上游输入块。
        非流式 Stage 默认可抛出 NotImplementedError 或直接按新 chunk 排队。
        """
        raise NotImplementedError

    @abstractmethod
    def step(self) -> list[StageOutput]:
        """推进一步计算：
        - ARStage: 执行 1 个 prefill 或 decode batch step
        - GenStage: 执行 1 个 chunk/batch 声码器解码
        - DiffusionStage: 执行 1 步（或 k 步）去噪
        返回本步产生的新输出（可能是增量 chunk，也可能是 finished 最终输出）。
        """

    @abstractmethod
    def has_pending(self) -> bool:
        """本 Stage 是否还有等待中或运行中的请求。"""

    @abstractmethod
    def abort(self, req_id: str) -> None:
        """取消请求并释放其占用的 KV Cache / 中间缓冲。"""
```

---

## 4. PagedAttention `ARStage` 内部接口（`nano_vllm_omni/stages/ar/`）

沿用 `nano-vllm` 的四件套（`Sequence` / `BlockManager` / `Scheduler` / `ModelRunner`），只做 **3 处面向 Omni 的精准扩展**：
1. `OmniSequence` 支持携带 `inputs_embeds`、`multi_modal_data` 以及累计的 `aux_tensors`（如 Thinker 给 Talker 的 `hidden_states`）；
2. `ARModelRunner.run()` 除了返回采样出的 `token_ids`，还按需返回每条序列本步产生的 `aux_outputs`；
3. `ARStage.step()` 把 `Scheduler` 和 `ModelRunner` 包装成 `BaseStage` 契约。

```python
from collections import deque
from enum import Enum, auto
import torch


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class OmniSequence:
    """扩展自 nano-vllm 的 Sequence，增加多模态输入与跨 Stage 辅助张量缓存。"""
    req_id: str
    status: SequenceStatus
    token_ids: list[int]
    num_prompt_tokens: int
    num_cached_tokens: int
    block_table: list[int]                     # PagedAttention 物理块表

    # Omni 扩展字段
    inputs_embeds: torch.Tensor | None         # Talker 用预计算 embedding 直接进 Transformer
    multi_modal_data: dict[str, Any] | None    # Thinker 用图/音/视频原始输入
    aux_outputs: dict[str, list[torch.Tensor]] # 累计本 Stage 产出（如 hidden_states）
    metadata: dict[str, Any]

    def append_token(self, token_id: int) -> None: ...


class BlockManager:
    """与 nano-vllm 一致的块级 KV Cache 管理器（支持前缀哈希复用与抢占回收）。"""
    def __init__(self, num_blocks: int, block_size: int): ...
    def can_allocate(self, seq: OmniSequence) -> bool: ...
    def allocate(self, seq: OmniSequence) -> None: ...
    def can_append(self, seq: OmniSequence) -> bool: ...
    def may_append(self, seq: OmniSequence) -> None: ...
    def deallocate(self, seq: OmniSequence) -> None: ...


class ARScheduler:
    """Continuous Batching 调度器（Prefill 优先 + Decode 抢占）。"""
    def __init__(self, config: StageConfig, block_manager: BlockManager): ...
    def add(self, seq: OmniSequence) -> None: ...
    def schedule(self) -> tuple[list[OmniSequence], bool]: ...  # (seqs, is_prefill)
    def postprocess(self, seqs: list[OmniSequence], token_ids: list[int]) -> list[bool]: ...
    def abort(self, req_id: str) -> None: ...
    def is_finished(self) -> bool: ...


class ARModelRunner:
    """单卡执行器：管理 Paged KV Cache 显存池、前向推理与采样。"""
    def __init__(self, model: "BaseOmniModel", config: StageConfig): ...
    def allocate_kv_cache(self) -> int: ...    # 按 gpu_memory_utilization 分配并返回 num_blocks
    def run(
        self,
        seqs: list[OmniSequence],
        is_prefill: bool,
    ) -> tuple[list[int], list[dict[str, torch.Tensor]]]:
        """返回 (本步采样出的 token_ids, 每条序列本步的 aux_tensors)。"""
```

---

## 5. 跨 Stage 处理器与连接器（`processor.py` & `connector.py`）

```python
from abc import ABC, abstractmethod
from nano_vllm_omni.payload import StageOutput, StagePayload


class BaseStageInputProcessor(ABC):
    """模型专属的跨 Stage '翻译官'，维护请求级的 chunk 缓冲与感受野状态。"""

    @abstractmethod
    def process(
        self,
        upstream_output: StageOutput,
        async_chunk: bool = False,
    ) -> list[StagePayload]:
        """消费上游某一步的 StageOutput，返回 0 个或多个就绪的下游 StagePayload。
        - 同步模式：仅在 upstream_output.finished == True 时返回 1 个完整 payload；
        - 流式模式：内部按 Chunk Ramp / left_context 攒批，攒够即吐出，不阻塞引擎。
        """

    def cleanup(self, req_id: str) -> None:
        """请求结束或 abort 时清理该请求的缓冲状态。"""


class BaseConnector(ABC):
    """跨 Stage 数据面抽象（V1 为单进程零拷贝队列，V2 可无缝替换为 SHM/CUDA IPC）。"""

    @abstractmethod
    def put(self, from_stage: int, to_stage: int, payload: StagePayload) -> None: ...

    @abstractmethod
    def get_all(self, from_stage: int, to_stage: int) -> list[StagePayload]: ...
```

---

## 6. 模型适配接口（`nano_vllm_omni/models/base.py`）

```python
import torch
import torch.nn as nn


class BaseOmniModel(nn.Module):
    """所有接入模型的基类：按 model_stage 仅加载本阶段权重，不做跨 Stage 路由。"""
    model_stage: str

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        multi_modal_data: dict | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """返回 (hidden_states_or_output, aux_tensors)。
        - Thinker: 返回 (last_hidden, {"embed": input_embeds, "hidden": last_hidden})
        - Talker:  返回 (last_hidden, {})
        - Token2Wav: 返回 (waveform, {"audio.waveform": waveform})
        """

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor: ...
```

---

## 7. 控制面编排器（`nano_vllm_omni/orchestrator.py`）

```python
from collections.abc import Iterator
from nano_vllm_omni.config import PipelineConfig
from nano_vllm_omni.connector import BaseConnector
from nano_vllm_omni.payload import OmniOutput, StagePayload
from nano_vllm_omni.stages.base import BaseStage


class Orchestrator:
    """控制面：按 PipelineConfig 驱动所有 Stage 交替推进，并将最终输出有序交付给用户。"""

    def __init__(
        self,
        pipeline_config: PipelineConfig,
        stages: dict[int, BaseStage],
        processors: dict[tuple[int, int], BaseStageInputProcessor],  # (src, dst) -> processor
        connector: BaseConnector,
    ): ...

    def submit(self, payload: StagePayload) -> str:
        """向入口 Stage（input_sources == ()）提交用户请求，返回 req_id。"""

    def step(self) -> list[OmniOutput]:
        """核心单轮调度（下游优先策略，压低首包延迟 TTFP）：
        1. 按 stage_id 从大到小（下游优先）检查：
           a. 从 Connector 拉取上游发来的新 payload，投递给本 Stage（add_request / update_request）
           b. 若本 Stage 有待处理任务，执行一次 stage.step()
           c. 若本 Stage 是 final_output，封装为 OmniOutput 收集返回
           d. 遍历本 Stage 的下游目标，经由 processor.process() 转换后写入 Connector
        2. 返回本轮收集到的所有 OmniOutput。
        """

    def run_until_complete(self) -> Iterator[OmniOutput]:
        """持续调用 step() 直到所有 Stage 均无 pending 且 Connector 为空，流式 yield 输出。"""

    def abort(self, req_id: str) -> None:
        """广播取消到所有 Stage 与 Processor。"""
```
