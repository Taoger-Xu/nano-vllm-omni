---
pageClass: model-guide
description: 从加载模型到获取结果，推导 Omni、模型专属请求和显式 Pipeline 的接口边界，再追踪一次生成如何落到 Stage。
---

# Pipeline 契约与内部实现

[用户接口设计](./user-interface) · 第 4 篇　已有同步调用经验的读者可以直接从 [Protocol 与泛型](#protocol) 或 [请求生命周期](#lifecycle) 开始。

假设你要做一个语音导游。用户输入“介绍一下杭州”，程序需要显示回答，同时播放语音。第二天，你想给这段介绍配一段西湖视频。**从生成语音换到生成视频，调用代码里哪些地方应该变？**

[第一部分 · 接口设计动机](#_1-设计目标与非目标) ｜ [第二部分 · 用户接口设计](#pipeline) ｜ [第三部分 · 内部实现机制](#_2-系统分层与核心抽象)

::: tip 阅读示例
同步入口 `Omni` 已支持 Qwen2.5-Omni。[AsyncOmni](./user-interface-async) 已支持异步调用，视频 Pipeline 仍是设计示例。实际调用见[第 5 章的 Qwen 示例](#核心目标-保留-vllm-omni-的灵魂)。
:::

## 1. 从第一性原理理解用户接口 {#_1-设计目标与非目标}

把“介绍杭州”换成“介绍苏州”，模型权重可以复用，提示词和生成结果却必须换一份。由此可以把用户操作分成两组：**加载时决定用什么模型，每次调用时决定让它做什么。**

| 用户的问题 | 语音导游中的选择 | 生命周期 |
|---|---|---|
| 如何加载模型？ | 选择 Qwen2.5-Omni、权重路径和设备 | 加载一次，多次复用 |
| 如何构造输入？ | 填写提示词和说话人 | 每条请求独立 |
| 如何执行推理？ | 单条生成、批量生成或逐块接收 | 每次调用选择 |
| 如何获取结果？ | 读取文字、音频波形和采样率 | 按请求交付 |

```mermaid
flowchart TB
    M["Load Model Once"] --> E["Shared Model"]
    A["Request A · Hangzhou"] --> Q["Generate"]
    B["Request B · Suzhou"] --> Q
    E --> Q
    Q --> X["Result A"]
    Q --> Y["Result B"]
    style M fill:#e8edfa,color:#24385d
    style Q fill:#e4f3ed,color:#205440
    style A fill:#fff1d6,color:#795313
    style B fill:#fff1d6,color:#795313
    class M,Q,A,B request-flow
```

这里有两个约束。加载模型的成本不应随请求数重复发生。即使苏州的回答先生成，用户也必须拿到与自己输入对应的结果。

## 2. 一个理想的推理接口 {#明确的非目标-刻意砍掉的复杂度}

先写出调用方最希望看到的形式。下面是用来分析设计取舍的假想接口。

```python
from nano_vllm_omni import Omni

omni = Omni(model="Qwen/Qwen2.5-Omni-3B")
result = omni.generate(prompt="介绍一下杭州", speaker="Chelsie")

print(result.text)
print(result.audio, result.sample_rate)
```

调用只有几行，却把两个问题留给了框架。给定权重路径，怎样选出正确的模型实现？给定 `generate()`，怎样知道哪些参数有效、返回值有哪些字段？

| 模型类别 | 用户需要指定什么 | 用户期望得到什么 |
|---|---|---|
| 全模态语音 · Qwen2.5-Omni | 提示词、说话人 | 文字、波形、采样率 |
| 图像扩散 · FLUX | 提示词、宽高 | 图像 |
| 视频扩散 · LingBot-Video | 场景描述、帧数 | 视频、帧率 |
| 理解与生成 · BAGEL | 文本或图像条件、任务类型 | 文本或图像 |
| 世界模型 · LingBot-World | 场景条件、相机轨迹 | 连续视频块 |
| 视觉语言动作 · π0.5 | 观测、指令、机器人状态 | 动作序列 |

若把所有参数都放进同一个 `generate(**kwargs)`，给视频模型传入 `speaker` 在调用处也看不出错。若按模型名查找隐藏的注册表，读者还得沿着字符串映射寻找实际加载代码。

## 3. 哪些部分应该统一？ {#boundary}

用一个具体改动检验边界：把“用 Chelsie 的声音介绍杭州”换成“生成 81 帧西湖日出”。两次任务都需要提交、推进、收集结果，但只有语音请求需要说话人，只有视频请求需要帧数。

```mermaid
flowchart TB
    Q["Qwen Pipeline + Voice Request"] --> O["Omni.generate(request)"]
    V["Video Pipeline + Video Request"] --> O
    O -->|"Qwen instance"| A["Text + Audio"]
    O -->|"Video instance"| B["Video + FPS"]
    style Q fill:#e8edfa,color:#24385d
    style V fill:#e8edfa,color:#24385d
    style O fill:#e4f3ed,color:#205440
    style A fill:#fff1d6,color:#795313
    style B fill:#fff1d6,color:#795313
    class Q,V,O,A,B request-flow
```

图中是两个分别绑定模型的实例。**统一的是调用方式，每个实例接受的输入和交付的结果由绑定的模型决定。** 用户显式导入模型类，开发者和 Agent 都能从类名直接定位参数定义与装配代码。

## 4. Pipeline、Request、Omni、Result 各负责什么？ {#pipeline}

```mermaid
flowchart TB
    W["Model Weights"] --> P["ModelPipeline"]
    P --> O["Omni"]
    I["User Input"] --> R["ModelRequest"]
    R --> G["generate(request)"]
    O --> G
    G --> T["ModelResult"]
    style P fill:#e8edfa,color:#24385d
    style R fill:#e8edfa,color:#24385d
    style O fill:#e4f3ed,color:#205440
    style T fill:#fff1d6,color:#795313
    class P,R,O,T request-flow
```

### 4.1 Pipeline · 如何加载模型？

`Qwen25OmniPipeline.from_pretrained(...)` 负责加载权重、构造 Thinker、Talker 和 Token2Wav，再将各阶段及其输入转换器交给编排器。`PipelineConfig` 只描述连接关系，实际装配后的 Pipeline 才持有可执行对象。

### 4.2 Request · 如何构造输入？

把一次任务所需的参数放在模型专属请求中。同一个导游应用可以复用各自加载的模型，分别构造语音和视频任务。

```python
voice = Qwen25OmniRequest(prompt="介绍一下杭州", speaker="Chelsie")
video = LingBotVideoRequest(prompt="西湖日出，晨雾散去", num_frames=81)
```

说话人属于语音请求。设备和权重路径在加载时已确定，无需随每条请求重复传入。

### 4.3 Omni · 如何执行推理？

Omni 为请求分配 ID，调用 Pipeline 转换输入，驱动编排器，再按 ID 收集结果。选哪种方法取决于调用方什么时候需要结果。

| 场景 | 调用方式 | 调用方拿到什么 |
|---|---|---|
| 单条离线推理 | `omni.generate(request)` | 一个模型专属 Result |
| 批量评测 | `omni.generate_batch(requests)` | 与输入顺序一致的结果列表 |
| 同步流式输出 | `for event in omni.stream(request)` | 当前请求的增量事件 |
| 在线并发服务 | `async for event in async_omni.generate(request)` | 后台循环分发的增量事件 |

### 4.4 Result · 如何获取结果？

语音播放器需要波形和采样率，视频播放器需要帧序列和帧率。把这些字段放进模型专属 Result，可以从返回类型直接看出如何消费结果。

| 目标 Pipeline | 输入与特有参数 | 结果与可读字段 |
|---|---|---|
| `Qwen25OmniPipeline` | `Qwen25OmniRequest` · prompt、speaker | `Qwen25OmniResult` · text、audio、sample_rate |
| `LingBotVideoPipeline` | `LingBotVideoRequest` · prompt、num_frames | `LingBotVideoResult` · video、fps |
| `LingBotWorldPipeline` | `LingBotWorldRequest` · prompt、camera_poses | `LingBotWorldResult` · video、fps |

`OmniOutput` 是运行时交付的一次事件，`Result` 是一条请求聚合后的完整结果。语音导游要边生成边播放，就应消费流式事件；要保存整段讲解，则等待完整 Result。

## 5. 完整的用户调用过程 {#usage}

### 5.1 Qwen · 显式装配，统一调用 {#核心目标-保留-vllm-omni-的灵魂}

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

下面的视频示例展示目标接口。换成视频模型时，只需要换掉加载类、请求类型和结果读取方式。中间仍然调用 `generate(request)`。

```python
from nano_vllm_omni.models.lingbot_video import LingBotVideoPipeline, LingBotVideoRequest

video_omni = Omni(LingBotVideoPipeline.from_pretrained("/models/LingBot-Video"))
request = LingBotVideoRequest(prompt="西湖日出，晨雾散去", num_frames=81)
result = video_omni.generate(request)
print(result.video.shape, result.fps)
```

### 5.2 批量生成与流式读取

复用上面的 Qwen 实例。批量调用按输入顺序返回完整结果。逐块读取时，文字结束后仍可能收到音频。需要提前停止时，用 `closing` 保证离开作用域时取消未完成的工作。

```python
from contextlib import closing

requests = [Qwen25OmniRequest(prompt=city) for city in ("介绍杭州", "介绍苏州")]
results = omni.generate_batch(requests)

with closing(omni.stream(requests[0])) as events:
    for event in events:
        print(event.modality, event.chunk_idx, event.finished)
```

若要让 Talker 提前消费文字条件，加载时设置 `async_chunk=True`。同一个编排器必须先结束当前调用，再启动下一次生成。

## 6. Protocol 与泛型设计 {#protocol}

既然 Omni 不导入具体模型，它凭什么知道怎样运行一个 Pipeline？把一次调用展开，可以看到入口只需要向模型适配层索取三项能力。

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

| 入口需要什么 | Pipeline 提供什么 | 在 Qwen 中做什么 |
|---|---|---|
| 已装配的运行时 | `orchestrator` | 复用已加载的三个阶段 |
| 能提交的输入 | `prepare_request(request, req_id)` | 编码提示词，准备多模态输入和说话人信息 |
| 模型专属的完整结果 | `build_result(outputs)` | 解码文字、拼接波形、写入采样率 |

### 6.1 Protocol 约束模型提供的能力

`from_pretrained()` 发生在创建 Omni 之前。测试也可以直接传入一个已装配的 CPU 小模型，所以协议无需规定权重从哪里加载。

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

`OmniRequestOutputs` 是按请求收集的事件列表，另存 `req_id` 和整批耗时 `total_s`。即便一个请求没有产生事件，模型仍能构造带 ID 的结果。

### 6.2 泛型保留输入与输出的对应关系

下面是类型签名示意，省略批量调度实现。`Req` 和 `Res` 由构造时传入的 Pipeline 确定。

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

当 Qwen Pipeline 的类型标注完整时，静态检查器可以推断 `generate(Qwen25OmniRequest) → Qwen25OmniResult`，也能提前发现把视频请求传给语音实例的错误。运行时仍需由模型校验帧数、图像尺寸等具体取值。

## 7. User / Runtime / Execution Interface {#_2-系统分层与核心抽象}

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

### 五个核心组件怎样分工？ {#五个核心组件契约}

| 抽象 | 它负责的决策 | 为什么单独拆出 |
|---|---|---|
| `PipelineConfig` / `StageConfig` | 谁依赖谁，哪些阶段向用户输出 | 改变连接关系时，模型的前向计算可以保持不变 |
| `StagePayload` / `StageOutput` | 数据属于哪个请求、哪一块，当前阶段是否结束 | 同一轮可以返回不同请求的多个结果 |
| `BaseStage` | 一步推进多少，保留哪些状态 | 生成一个 Token、更新 latent 和解码波形可共用调度循环 |
| `StageInputProcessor` | 怎样把上游结果转换为下游输入 | 隐藏状态投影、分块和上下文拼接由具体模型决定 |
| `Connector` | 数据沿哪条边排队，如何按请求清理 | 下游可以在下一轮取走数据，无需上游直接调用它 |

这里有两次输入转换。`prepare_request()` 把用户的提示词变成入口载荷，`StageInputProcessor` 把 Thinker 的隐藏状态变成 Talker 的条件。前者在请求进入流水线前执行，后者在阶段之间执行。

## 8. 请求生命周期：submit、step、abort 如何协作？ {#lifecycle}

```mermaid
flowchart TB
    A["submit(A)"] --> P["Pending"]
    P --> S["step()"]
    S --> O["Deliver 0..N Outputs"]
    O -.->|"more work"| P
    O -->|"all requested outputs done"| F["Complete A"]
    P -->|"abort(A)"| X["Cancel A"]
    F --> R["Release Request State"]
    X --> R
    style A fill:#e8edfa,color:#24385d
    style S fill:#e4f3ed,color:#205440
    style F fill:#fff1d6,color:#795313
    style X fill:#fff1d6,color:#795313
    class A,S,F,X request-flow
```

### 8.1 submit · 请求从哪里进入？ {#add-request}

`submit(payload)` 找到所有没有上游的入口阶段。杭州语音请求先进入 Thinker。Talker 在首次收到条件时调用 `add_request()`，收到后续文本条件时用 `update_request()` 追加到同一条序列。

### 8.2 step · 第一个结果到达时能否返回？ {#step}

一次 `Orchestrator.step()` 可能返回零个或多个请求的结果。假设 A 要同时生成文字和语音，B 是另一个用户的请求。

| 到达顺序 | 事件 | 入口如何处理 |
|---|---|---|
| 1 | A 的文字结束 | 保存文字，继续等 A 的音频 |
| 2 | B 的音频块 | 归入 B，不能混入 A |
| 3 | A 的最后一块音频 | A 的两条输出路径均已结束，可以构造结果 |

`finished=True` 只说明当前阶段已经结束。A 的文字完成后仍要等音频；A 的所有目标输出都结束后，也不必等 B。批量接口还要按原始请求顺序排列完整结果。

### 8.3 abort · 用户中途退出怎么办？ {#abort-request}

如果 A 已收到文字却不再需要声音，`abort(A)` 会移除队列中 A 的数据，通知各阶段释放请求状态，并清理分块器中尚未交付的编码。B 可以继续复用模型权重。

| 操作 | 整条流水线 · `Orchestrator` | 单个阶段 · `BaseStage` |
|---|---|---|
| 加入 | `submit(payload) → str`，返回请求 ID | `add_request(payload)` 创建本阶段的状态 |
| 取消 | `abort(req_id)` 通知所有可能持有状态的组件 | `abort(req_id)` 回收该阶段的请求资源 |
| 推进 | `step() → list[OmniOutput]` | `step() → list[StageOutput]` |
| 查询 | `has_pending()` 检查所有阶段与连接队列 | `has_pending()` 检查阶段内部的工作 |

在现有运行时中，可以手动调用这三个方法。若后台循环已接管编排器，应由它统一推进，避免多个调用方取走彼此的输出。详见[用户接口层](./review#entrypoints)。

## 9. 模型接入与扩展 {#verification}

### 9.1 从已有实现提取模型适配层

`entrypoints/omni.py` 管理批量执行，`models/qwen2_5_omni/pipeline.py` 实现模型适配。

| 当前实现 | 职责 |
|---|---|
| `Qwen25OmniPipeline.from_pretrained()` | 加载模型，装配 Pipeline |
| `prepare_request()` | 调用 `_build_multimodal_inputs()` 并构造载荷 |
| `Omni.generate_batch()` | 分配 ID、提交请求、记录每次输出的相对耗时并按请求分组 |
| `build_result()` | 解码文本、拼接波形，根据事件耗时还原首字与首段音频延迟 |

### 9.2 接入视频模型时需要增加什么？

以目标接口 `LingBotVideoPipeline` 为例，先定义输入和结果，再决定如何装配执行阶段。

```mermaid
flowchart TB
    R["LingBotVideoRequest"] --> P["prepare_request()"]
    P --> S["StagePayload"]
    S --> O["Orchestrator"]
    O --> D["DiffusionStage"]
    D -->|"StageOutput"| E["OmniOutput"]
    E --> B["build_result()"]
    B --> V["LingBotVideoResult"]
    style R fill:#e8edfa,color:#24385d
    style P fill:#e4f3ed,color:#205440
    style O fill:#fff1d6,color:#795313
    class R,P,O request-flow
```

1. **定义类型。** 在模型包中声明带模型前缀的 Request 和 Result，明确帧数、分辨率、视频张量与帧率。
2. **装配计算。** 复用已有去噪调度，将模型特有的条件编码、Transformer 前向和解码留在适配层。
3. **实现转换。** 将每次请求的参数写入约定的载荷字段，按请求 ID 和块序号组装结果。新增跨阶段键时在 `payload.py` 中显式声明。
4. **验证隔离。** 用 CPU 迷你权重提交 A、B 两条请求。让 B 先结束，检查返回顺序；再取消 A，确认 B 的输出和缓存不受影响。

若现有阶段契约足以表达模型的计算过程，新增模型无需修改 Omni，也无需把模型名加入字符串注册表。模型接入者可以从显式导入一路追到权重加载、输入转换和结果构造。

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
