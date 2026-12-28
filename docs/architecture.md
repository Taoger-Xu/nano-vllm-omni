---
pageClass: model-guide
description: 从加载模型、构造输入、执行推理和获取结果出发，设计统一的 Omni 用户入口与显式的 Model Pipeline。
---

# User Interface · 用户接口设计

第一次使用 nano-vllm-omni，开发者只需要回答四个问题：**如何加载模型？如何构造输入？如何执行推理？如何获取结果？**

以“请用语音介绍杭州”为例。用户需要选择说话人、读取文字和音频，无需知道哪个阶段生成 Codec Token，或 KV 缓存分配了多少块。

## 1. 第一次调用需要写什么？ {#_1-设计目标与非目标}

### 1.1 当前可用的 Qwen 接口 {#核心目标-保留-vllm-omni-的灵魂}

下面的示例需要 Qwen2.5-Omni-3B 权重和可用的 GPU。模型只加载一次，后续请求复用同一个引擎。

```python
from nano_vllm_omni.models.qwen2_5_omni import Qwen25OmniEngine, Qwen25OmniRequest

# 1. 加载模型
engine = Qwen25OmniEngine(model_path="Qwen/Qwen2.5-Omni-3B")

# 2. 构造输入
request = Qwen25OmniRequest(prompt="介绍一下杭州", speaker="Chelsie")

# 3. 执行推理
result = engine.generate_batch([request])[0]

# 4. 获取结果
print(result.text)
print(result.audio.shape, result.sample_rate)
```

单条请求也可以直接调用 `engine.generate(prompt="介绍一下杭州", speaker="Chelsie")`。它在内部构造同一个请求对象，再交给批量接口。

### 1.2 换一个模型，哪些调用应该保持不变？ {#明确的非目标-刻意砍掉的复杂度}

::: info 接口设计提案
下文的 `Omni`、`AsyncOmni`、`OmniPipeline` 和 `Qwen25OmniPipeline` 是目标接口。当前仓库可运行的写法见上节。
:::

最短的写法是 `Omni(model="Qwen/Qwen2.5-Omni-3B")`。这会把一个决定留给框架：根据模型路径选择哪套输入处理、阶段组合和输出格式？

nano 采用**统一入口、显式装配**的设计。调用方直接导入模型的 Pipeline 类，路径只用来定位权重。读代码时，沿着导入就能找到模型实现。

```python
from nano_vllm_omni import Omni
from nano_vllm_omni.models.qwen2_5_omni import Qwen25OmniPipeline, Qwen25OmniRequest

# 1. 显式选择并加载模型
pipeline = Qwen25OmniPipeline.from_pretrained("Qwen/Qwen2.5-Omni-3B")
omni = Omni(pipeline)

# 2. 用模型专属类型声明输入
request = Qwen25OmniRequest(prompt="介绍一下杭州", speaker="Chelsie")

# 3. 所有模型共享同一个调用形式
result = omni.generate(request)

# 4. 返回类型由传入的 Pipeline 决定
print(result.text)
print(result.audio.shape, result.sample_rate)
```

换成视频模型时，调用仍是 `omni.generate(request)`。变化的是绑定的 Pipeline、允许传入的 Request，以及返回的 Result。

| 目标 Pipeline | 输入与特有参数 | 结果与可读字段 |
|---|---|---|
| `Qwen25OmniPipeline` | `Qwen25OmniRequest` · prompt、speaker | `Qwen25OmniResult` · text、audio、sample_rate |
| `LingBotVideoPipeline` | `LingBotVideoRequest` · prompt、num_frames | `LingBotVideoResult` · video、fps |
| `LingBotWorldPipeline` | `LingBotWorldRequest` · prompt、camera_poses | `LingBotWorldResult` · video、fps |

一个 Omni 实例绑定一套 Pipeline。这样，给视频请求误传 `speaker` 时，错误可以在构造输入时暴露。模型专属的类名也让开发者和 Agent 能直接搜索到参数定义。

## 2. 从 generate() 到 step() 经过哪三层？ {#_2-系统分层与核心抽象}

```mermaid
flowchart TB
    subgraph User["User Interface"]
        A["Omni"]
        B["AsyncOmni"]
    end

    subgraph Runtime["Runtime Interface"]
        C["Orchestrator"]
        D["submit()"]
        E["abort()"]
        F["step()"]
        C --> D
        C --> E
        C --> F
    end

    subgraph Execution["Execution Interface"]
        G["BaseStage"]
        H["ARStage"]
        I["DiffusionStage"]
        J["GenStage"]
        G --> H
        G --> I
        G --> J
    end

    A --> C
    B --> C
    D --> G
    E --> G
    F --> G

    style A fill:#e8edfa,color:#24385d
    style B fill:#e8edfa,color:#24385d
    style C fill:#e4f3ed,color:#205440
    style G fill:#fff1d6,color:#795313
    class A,B,C,G request-flow
```

| 层次 | 需要回答的问题 | 杭州语音请求中的例子 |
|---|---|---|
| User Interface | 用户怎样拿到结果？ | 返回完整语音，或逐块交付 |
| Runtime Interface | 这条请求下一步交给谁？ | 将 Thinker 的文字返回用户，同时将隐藏状态送往 Talker |
| Execution Interface | 本阶段怎样推进一步？ | Talker 生成 Codec Token，Token2Wav 解码成波形 |

图中的三层描述运行时调用关系。**Pipeline 负责在加载时把这些组件装配起来，在请求进出时转换数据。** 进入调度循环后，编排器只调用统一的阶段接口。

## 3. 为什么需要 Model Pipeline？ {#pipeline}

如果 Omni 直接处理 `speaker`、相机轨迹和视频帧率，每增加一种模型就要修改入口。把模型差异留在请求进入和结果离开的位置，调度逻辑就能复用。

```mermaid
flowchart TB
    Q["ModelRequest"] --> U["Omni.generate()"]
    U --> P["Pipeline.prepare_request()"]
    P --> S["StagePayload"]
    S --> O["Orchestrator"]
    O -->|"0..N per step"| E["OmniOutput"]
    E -->|"group by req_id"| B["Pipeline.build_result()"]
    B --> R["ModelResult"]
    style U fill:#e8edfa,color:#24385d
    style O fill:#e4f3ed,color:#205440
    style P fill:#fff1d6,color:#795313
    style B fill:#fff1d6,color:#795313
    class U,O,P,B request-flow
```

### 3.1 如何获得已经装配好的流水线？

`PipelineConfig` 描述阶段和依赖。模型 Pipeline 的 `from_pretrained()` 加载权重，构造实际 Stage、Processor 和 Connector，最后装配 `Orchestrator`。Omni 通过 `pipeline.orchestrator` 取得这个实例，后续请求复用已加载的权重。

### 3.2 如何把用户请求转换为 StagePayload？ {#add-request}

Omni 分配 `req_id`，再调用 `prepare_request(request, req_id)`。Qwen 适配层编码提示词，处理图片和音频，将说话人写入元数据。返回的 `StagePayload` 携带请求 ID、Token 和多模态输入，可以直接交给 `submit()`。

这里有两个不同的转换位置。**prepare_request** 处理用户输入到入口阶段的转换。**StageInputProcessor** 处理两个阶段之间的转换，例如把 Thinker 的隐藏状态投影成 Talker 的输入。

### 3.3 如何把多次输出还原成一个 Result？

假设连续三次收到下面的结果。A 请求文字和语音，B 是另一条请求。

| 到达顺序 | 事件 | 入口如何处理 |
|---|---|---|
| 1 | A 的文字结束 | 保存文字，继续等 A 的音频 |
| 2 | B 的音频块 | 归入 B，不能混入 A |
| 3 | A 的最后一块音频 | A 的两条输出路径均已结束，可以构造结果 |

Omni 按 `req_id` 分组，确认请求所需的输出阶段都完成后，把该请求的输出交给 `build_result()`。Qwen 适配层解码文本、拼接波形并填入采样率。视频适配层则按块序号组合帧并返回帧率。

## 4. 怎样用 Protocol 约束不同 Pipeline？ {#protocol}

统一入口只依赖上面的三个能力。加载方式由具体模型决定，因此 `from_pretrained()` 无需成为运行时契约的一部分。

```python
from typing import Protocol, TypeVar

from nano_vllm_omni import OmniOutput, Orchestrator, StagePayload

RequestT = TypeVar("RequestT", contravariant=True)
ResultT = TypeVar("ResultT", covariant=True)


class OmniPipeline(Protocol[RequestT, ResultT]):
    """统一入口依赖的模型适配契约。"""

    @property
    def orchestrator(self) -> Orchestrator:
        """返回已经装配好的编排器。"""
        ...

    def prepare_request(self, request: RequestT, req_id: str) -> StagePayload:
        """将模型专属请求转换为入口载荷。"""
        ...

    def build_result(self, outputs: list[OmniOutput]) -> ResultT:
        """将同一请求的有序输出组装为模型专属结果。"""
        ...
```

具体 Pipeline 实现这三个成员即可。统一入口用泛型把参数与返回值关联起来，下面只列出同步入口的类型签名。

```python
from typing import Generic

Req = TypeVar("Req")
Res = TypeVar("Res")


class Omni(Generic[Req, Res]):
    def __init__(self, pipeline: OmniPipeline[Req, Res]) -> None:
        self.pipeline = pipeline

    def generate(self, request: Req) -> Res:
        return self.generate_batch([request])[0]

    def generate_batch(self, requests: list[Req]) -> list[Res]:
        """按输入顺序返回每条请求的结果。"""
        ...
```

当 Qwen Pipeline 的方法标注明确时，类型检查器可以推断 `generate(Qwen25OmniRequest) → Qwen25OmniResult`。这让 IDE 能补全 `result.audio`，也能提前报告把视频请求传给语音 Pipeline 的错误。

## 5. 同步、异步与手动调度怎么选？ {#step}

| 场景 | 调用方式 | 调用方拿到什么 |
|---|---|---|
| 单条离线推理 | `omni.generate(request)` | 一个模型专属 Result |
| 批量评测 | `omni.generate_batch(requests)` | 与输入顺序一致的结果列表 |
| 同步流式输出 | `for event in omni.stream(request)` | 当前请求的增量事件 |
| 在线并发服务 | `async for event in async_omni.generate(request)` | 后台循环分发的增量事件 |
| 框架调试 | `orchestrator.step()` | 本轮所有请求的零到多个 OmniOutput |

完整结果需要聚合，流式接口可以在每个块就绪时交付。两种接口可复用同一套阶段实现。对同一个编排器，应由一个执行者推进调度，避免两个调用方取走彼此的输出。详见[谁驱动推理？](./review#entrypoints)。

### 如何提交、取消和推进请求？ {#abort-request}

下面是现有 nano 代码里的两层方法。概念接口中的 `abort_request()` 在这两层都叫 `abort()`。

| 操作 | 整条流水线 · `Orchestrator` | 单个阶段 · `BaseStage` |
|---|---|---|
| 加入 | `submit(payload) → str`，返回请求 ID | `add_request(payload)` 创建本阶段的状态 |
| 取消 | `abort(req_id)` 通知所有可能持有状态的组件 | `abort(req_id)` 回收该阶段的请求资源 |
| 推进 | `step() → list[OmniOutput]` | `step() → list[StageOutput]` |
| 查询 | `has_pending()` 检查所有阶段与连接队列 | `has_pending()` 检查阶段内部的工作 |

### 五个核心组件契约 {#五个核心组件契约}

| 抽象 | 它负责的决策 | 为什么单独拆出 |
|---|---|---|
| `PipelineConfig` / `StageConfig` | 谁依赖谁，哪些阶段向用户输出 | 改变连接关系时，模型的前向计算可以保持不变 |
| `StagePayload` / `StageOutput` | 数据属于哪个请求、哪一块，当前阶段是否结束 | 同一轮可以返回不同请求的多个结果 |
| `BaseStage` | 一步推进多少，保留哪些状态 | 生成一个 Token、更新 latent 和解码波形可共用调度循环 |
| `StageInputProcessor` | 怎样把上游结果转换为下游输入 | 隐藏状态投影、分块和上下文拼接由具体模型决定 |
| `Connector` | 数据沿哪条边排队，如何按请求清理 | 下游可以在下一轮取走数据，无需上游直接调用它 |

### 如何从现有代码读到这套设计？ {#verification}

打开 `nano_vllm_omni/models/qwen2_5_omni/engine.py`，按下面的顺序追踪一条请求。

| 当前实现 | 可提取的职责 |
|---|---|
| `Qwen25OmniEngine.__init__()` | 加载模型，装配 Pipeline |
| `_build_multimodal_inputs()` 与载荷构造 | 实现 `prepare_request()` |
| `generate_batch()` 中的 ID 分配、提交与循环 | 统一入口负责请求管理 |
| 文本解码、波形拼接与结果构造 | 实现 `build_result()` |

检查分层是否清楚，可以问一个问题：接入另一种视频模型时，能否只增加显式的 Pipeline、Request、Result 和相应计算模块，同时保持通用入口无需导入新模型？

继续阅读：[推理系统总览](./review) · [核心接口](./interfaces) · [Qwen2.5-Omni 接入实战](./Qwen2.5-Omni-3B-practice)

## 附录 · RTX 5090（32GB）显存预算规划 {#_3-目标模型与-rtx-5090-32gb-显存预算规划}

下表是容量规划示例，未经过统一配置下的显存峰值实测。实际占用还取决于精度、上下文长度、批大小和中间张量。

| 阶段 | 目标模型 | Stage 拓扑 | 权重显存估算 | 5090 显存预算分配（32GB） |
| :--- | :--- | :--- | :--- | :--- |
| **M1** | `DummyOmni`（内置合成模型） | `AR → AR → Gen` | < 50 MB | 零下载，CPU/GPU 秒跑单测 |
| **M2** | `Qwen3-TTS-1.7B` | `Talker(AR) → Code2Wav(Gen)` | 约 4 GB | Talker 权重+KV 约 12GB，Code2Wav 约 2GB |
| **M3** | `Qwen2.5-Omni-3B` | `Thinker(AR) → Talker(AR) → Token2Wav(Gen)` | 约 7–8 GB | Thinker 约 14GB，Talker 约 6GB，Token2Wav 约 2GB |
| **M4** | 轻量 Diffusion（如 `SD3.5-Medium` / `FLUX.1-schnell` FP8） | `Diffusion` 或 `AR(Prompt 扩写) → Diffusion` | 约 6–12 GB | DiT + Text Encoder + VAE 约 18GB（可按需 offload） |

### RTX 5090 工程约定 {#rtx-5090-blackwell-sm-120-工程约定}

优先在单进程中按阶段估算权重、KV 和临时张量的峰值。实际部署前用目标输入长度与分辨率复测，避免把各阶段的静态权重之和当作整条流水线的峰值。
