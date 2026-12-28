---
pageClass: model-guide
description: 从同步调用和异步服务进入推理引擎，沿着 Qwen 语音和 LingBot 视频追踪请求、阶段调度与结果交付。
---

# vLLM-Omni 如何用同一套抽象支持六类模型？

你向语音助手提问，屏幕上已经出现完整回答，扬声器还在播放第一句话。这时能释放请求吗？换成视频生成，连续三次调用 `step()` 都没有返回画面，是否说明引擎停了？

两个问题都要先分清 **一次计算、一次输出和一个请求** 的边界。框架统一管理请求的提交、推进、交付与取消。模型决定每步计算什么、需要保存哪些状态，以及什么时候能交付一段有用的结果。

## 1. 六类模型给推理框架出了什么题？ {#overview}

六类是 nano 为学习推理系统选取的分类。同一类模型可以有不同拆法。先观察用户拿到的结果，再沿着结果往回找计算边界。

| 模型类别 | 代表模型 | 需要框架回答的问题 |
|---|---|---|
| 全模态语音 | Qwen2.5-Omni | 文字能否一边返回用户，一边驱动语音生成？ |
| 图像扩散 | FLUX.2-klein-4B | 去噪途中没有可展示的图，怎样保留进度？ |
| 视频扩散 | LingBot-Video | 带时间轴的 latent 由谁更新，何时解码？ |
| 统一理解与生成 | BAGEL | 理解阶段产生的上下文如何交给生成阶段？ |
| 自回归扩散与世界模型 | LingBot-World | 当前片段交付后，下一段如何延续历史？ |
| 视觉语言动作（VLA） | π0.5 | 同一次观测能否供多次动作去噪复用？ |

先记住一个拆分原则。**当两个组件需要独立调度、交接数据或分别交付结果时，才值得考虑把它们拆成不同的 Stage。** 同一段视频可以在一个阶段内多次输出，语音模型的一个阶段也可以同时向用户和下游输出。

## 2. 一张图看懂推理系统 {#architecture}

![推理框架目标架构。左侧离线调用经 Omni，右侧服务经 AsyncOmni 和后台循环，两条路径汇入编排器，再由执行单元推进三种 Stage。](/omni-runtime.svg)

[放大查看架构图](/omni-runtime.svg) · <a href="./omni-runtime.drawio" download>下载可编辑的 Draw.io 源图</a>

沿左列读，离线脚本提交一批输入，主动取回结果。沿右列读，服务持续接收请求，后台循环推进计算并分发结果。两条路径从编排层开始共享调度逻辑。图中箭头表示请求向下传递，结果沿调用链返回。

::: tip 如何对应源码
这是 nano 的目标分层图。图中的 OmniStage 和 StageWorker 沿用接口设计图的角色名。本文对照的[上游编排器](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/engine/orchestrator.py)使用 Stage Pool 管理执行。nano 的可运行入口是模型专属的 `Qwen25OmniEngine`，编排器直接调用 `BaseStage`。统一入口、服务和独立 Worker 在下文作为设计讲解。
:::

| 读者角色 | 最关心的问题 | 从哪里看起 |
|---|---|---|
| 模型使用者 | 怎样一次提交多个提示词？ | [Omni](#entrypoints) |
| 应用开发者 | 多个用户如何独立等待和取消？ | [AsyncOmni](#async) |
| API 服务开发者 | 如何将模型输出发送给 HTTP 客户端？ | [OpenAI API Server](#server) |
| 推理框架开发者 | 下一段输入交给谁？ | [Orchestrator、OmniStage](#abstractions) |
| 执行系统开发者 | 模型由哪个线程、进程或设备执行？ | [StageWorker](#worker) |
| 推理算法开发者 | 每步如何调度序列、管理 KV 或更新噪声？ | [LLMEngine、DiffusionEngine 对应的执行职责](#step) |

## 3. 七个概念分别在描述什么？ {#concepts}

设请求 A 生成语音。第一段声音还没出来，请求 B 到达。下面七个词分别描述这段时间里可以发生的事。

| 概念 | 英文 | 用 A 和 B 判断 |
|---|---|---|
| 同步 | Synchronous | 调用方是否要等本次调用返回才能继续？ |
| 异步 | Asynchronous | A 等待结果时，事件循环能否继续接收 B？ |
| 流式 | Streaming | A 完成前，用户能否先听到第一段？ |
| 批处理 | Batching | A 和 B 能否合在一次模型计算中？ |
| 连续批处理 | Continuous Batching | A 生成到一半，B 能否进入后续批次？ |
| 流水线 | Pipelining | Talker 能否先消费前半句，Thinker 随后继续生成？ |
| 并行 | Parallelism | 两段计算有没有在硬件上同时发生？ |

### 同步和异步看谁在等待，流式看何时交付

同步迭代器每次只等待下一项。异步迭代器在等待下一项时，允许事件循环运行其他就绪任务。两种接口都能在拿到全部结果后一次返回，也都能逐段返回。

| 调用方式 | 一次取完整结果 | 分次取结果 |
|---|---|---|
| 同步 | `result = run()` | `for chunk in stream()` |
| 异步 | `result = await run_async()` | `async for chunk in stream_async()` |

表中是 Python 调用形式。迭代器的每一项可能是一条完整请求，也可能是一个音频块。判断用户能否提前听到声音，要看每一项装的是什么。

### 批处理与连续批处理看谁能加入下一轮

假设一批最多容纳两条序列。A 需要四轮，B 需要两轮，C 在第二轮到达，也需要两轮。下表忽略预填充开销和显存限制。

| 策略 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 | 第 5 轮 | 第 6 轮 |
|---|---|---|---|---|---|---|
| 固定批次 | A B | A B | A | A | C | C |
| 连续批处理 | A B | A B | A C | A C | — | — |

差异出现在第 3 轮。B 结束后，调度器可以重新选择就绪序列。真实的 AR 调度还要检查 Token 预算与 KV 块。服务已经接收 C，只代表 C 进入了系统，能否加入本轮前向计算由阶段内部决定。

### 流水线与并行看计算能否重叠

```text
时间向右       1       2       3       4
单执行者     上游甲   下游甲   上游乙   下游乙

执行者一     上游甲   上游乙
执行者二              下游甲   下游乙
```

甲、乙是相邻数据块。上图两种安排都让下游提前消费甲。第二种安排还给“上游乙”和“下游甲”提供了同时计算的机会。是否真的重叠需要看设备时间线，单看 Worker 数量或累计耗时无法判断。

## 4. 谁在驱动推理？ {#entrypoints}

### Omni 与离线批量推理

上游 [Omni.generate](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/entrypoints/omni.py) 支持收集列表或通过生成器取结果。沿 nano 的 `Qwen25OmniEngine.generate_batch()` 往下读，可以把核心循环简化成下面几行。假设输入已转换为 StagePayload。

```python
for payload in payloads:
    orchestrator.submit(payload)

for output in orchestrator.run_until_complete():
    print(output.req_id, output.modality, output.chunk_idx)
```

每次取下一项都会驱动编排器，可能经过多轮计算才拿到输出。Qwen 的便捷入口还会按请求聚合文本与音频，所以调用它的用户拿到的是整批结果。

### AsyncOmni 与后台循环 {#async}

在线服务中，A 的客户端可能很慢，B 却在等待第一段音频。让每个客户端各自调用同一个编排器的 `step()` 会带来一个问题：一次调用可能取到另一个用户的结果。上游 [AsyncOmni](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/entrypoints/async_omni.py) 提供异步生成与取消接口。下面用简化的后台循环说明如何按请求分发。

```mermaid
flowchart TB
    A["客户端 A"] --> Q["提交与取消队列"]
    B["客户端 B"] --> Q
    Q --> L["后台循环 · 接收命令"]
    L --> O["推进一轮编排"]
    O --> D["按 req_id 分发零到多个输出"]
    D --> QA["A 的输出队列"]
    D --> QB["B 的输出队列"]
    D -.->|"仍有工作"| L
```

A 执行 `await queue.get()` 时，如果队列为空，当前协程挂起，事件循环可以接收 B。若后台任务直接在事件循环线程里执行耗时的同步计算，B 依旧要等待。因此需要给阻塞计算安排独立执行环境，并让同一个执行者按顺序修改引擎状态。

空闲时，循环等待新命令。运行时，队列要有容量限制和慢客户端处理策略。若分发器一直等待 A 的满队列，B 也会被拖住。异常与取消同样要通知等待者，否则它们可能一直等不到下一项。

### OpenAI API Server 与网络交付 {#server}

HTTP 层负责解析请求、校验参数、选择响应格式。对于支持流式响应的接口，它可以把输出编码成 SSE 事件。客户端断开后，服务通过请求 ID 发出取消命令，执行层清理对应状态。自定义服务也可以直接消费异步输出流。

沿这条路径可以区分三个开关。**AsyncOmni** 决定如何接收和分发多个请求，**async_chunk** 决定上游何时向下游移交部分数据，**HTTP 流式响应** 决定客户端何时收到结果。即使前两个都开启，服务端仍然可以收齐结果后一次发送。

## 5. 编排器怎样把输出变成下一个阶段的输入？ {#abstractions}

在 [vLLM-Omni 的配置](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/config/stage_config.py)中，模型拓扑和设备部署可以分开描述。nano 将执行路径缩到单进程，模型适配层显式创建 Stage 实例和边上的 Processor。

```mermaid
flowchart TB
    subgraph Build["装配时 · 模型适配层"]
        C["PipelineConfig<br/>StageConfig 与 input_sources"]
        S["Stage 实例表<br/>stage_id → BaseStage"]
        P["Processor 实例表<br/>源、目标 → 转换函数"]
    end
    C --> O["Orchestrator"]
    S --> O
    P --> O
    R["请求 → StagePayload"] --> O
    O -->|"add_request / update_request"| A["当前 Stage"]
    A -->|"step 返回 0 到多个结果"| Y["StageOutput"]
    Y -->|"final_output"| U["OmniOutput → 用户"]
    Y -->|"存在下游"| T["StageInputProcessor"]
    T -->|"0 到多个 StagePayload"| K["Connector · 按边排队"]
    K -->|"下一次轮询目标 Stage"| O
    class O,A,T focus
    class K,U history
```

**配置描述连接，实例执行计算。** 仅写 `execution_type=DIFFUSION` 不会自动加载 Transformer。nano 在装配时把具体实例传给 `Orchestrator`，并检查实例 ID 与配置一致。

| 问题 | vLLM-Omni | nano 对应实现 |
|---|---|---|
| 谁依赖谁？ | `PipelineConfig`、`StagePipelineConfig` | `config.py` 中的 `StageConfig.input_sources` |
| 谁推进计算？ | [异步 Orchestrator 与 Stage Pool](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/engine/orchestrator.py#L2716-L2751) | `orchestrator.py` 逐个调用 `BaseStage.step()` |
| 数据如何适配？ | 模型拓扑指定的输入处理函数 | `processor.py`，按 `(src_id, dst_id)` 选择 Processor |
| 数据如何送达？ | 按部署方式配置传输路径 | `connector.py` 的 `InProcessQueueConnector` |
| 用户收到什么？ | 上游跟踪多个输出 Stage 的完成状态 | `payload.py` 的 `OmniOutput`，按模态逐次返回 |

nano 按 Stage ID 从大到小轮询。在 Qwen 中，先看 Token2Wav 有没有音频可解码，再看 Talker，最后推进 Thinker。若 Thinker 在本轮末尾送出数据，Talker 要到下一轮才会取到。下游首次收到某个请求时调用 `add_request()`，后续数据由 `update_request()` 补充到同一请求。

`trace_summary()` 能帮助区分两种等待。若下游步数为零，先检查上游是否已交付以及 Processor 是否还在攒块。若下游步数持续增加但输出数为零，先看它需要几步才产生一次结果。

## 6. 为什么要区分逻辑阶段与执行环境？ {#worker}

假设把 Talker 从主线程移到独立进程。它仍然接收 Thinker 的文本条件，仍然生成 Codec Token。变化的是模型在哪里加载、张量如何送达、异常怎样返回。把这些问题分开，就得到图中的两个角色。

| 角色 | 管理什么 | 迁移 Talker 时需要关注什么 |
|---|---|---|
| OmniStage | 阶段身份、输入依赖、输出路由 | 保持阶段 ID 与输入输出契约稳定 |
| StageWorker | 模型实例、执行环境、命令和结果 | 初始化设备，传递输入，返回结果或错误，释放资源 |

在 nano 中，`StageConfig` 描述逻辑关系，`Orchestrator` 持有实际 Stage 并直接调用。可以沿着下面两条路径理解执行边界。

```text
进程内直接执行    编排器 → ARStage.step() → ModelRunner
独立执行环境      编排器 → 阶段代理 → Worker → ARStage.step() → ModelRunner
```

直接调用便于单卡调试。独立线程可以让事件循环及时响应请求，但仍需约束共享状态访问。独立进程可以隔离模型生命周期，同时引入进程通信、显存归属和故障恢复问题。若 A 已取消，Worker 稍后返回 A 的旧结果，分发器还要识别并丢弃它。只有明确这些语义，迁移执行环境才不会改变用户看到的结果。

## 7. 三种执行范式怎样共享同一个 step()？ {#step}

接口图里的 LLMEngine 负责选择序列、组织前向计算和维护 KV，DiffusionEngine 负责衔接相邻的去噪步。nano 把这些职责放在 AR 和扩散执行路径中，并用 GenStage 表达按块解码。一次块解码内部仍可包含多次模型调用。

`BaseStage` 提供 `add_request`、`update_request`、`has_pending`、`step` 和 `abort`。其中 `step()` 返回一个列表，**空列表表示本轮没有可交付结果**。只要还有待处理请求，编排器就能继续推进。

```mermaid
flowchart TB
    S["BaseStage.step()"] --> A["ARStage"]
    S --> G["GenStage"]
    S --> D["DiffusionStage"]
    S --> C["CausalDiffusionStage"]
    A --> A1["Scheduler 选序列<br/>Runner 做 Prefill / Decode"]
    G --> G1["取出就绪的 Codec Chunk<br/>调用 decode_fn"]
    D --> D1["活跃请求各去噪一步<br/>达到目标步数后解码"]
    C --> C1["推进当前 Chunk 一步<br/>末步提交历史并解码"]
    A1 --> O["list of StageOutput"]
    G1 --> O
    D1 --> O
    C1 --> O
    class S focus
    class O history
```

| 执行类型 | nano 实例 | 跨 Step 保留什么 | 何时返回结果 |
|---|---|---|---|
| AR | `ARStage` | Sequence、采样进度、Paged KV | 本轮产生可交付的 Token |
| GENERATION | `GenStage` | 待解码的输入队列 | 一批输入完成解码 |
| DIFFUSION | `DiffusionStage` | Latent、Timestep、条件 | 整个请求完成去噪 |
| DIFFUSION | `CausalDiffusionStage` | Chunk 进度、Session、历史 KV | 每个 Chunk 完成去噪 |

这解释了 nano 为什么有 **3 个枚举值、4 种 Stage 实现**。上游 [LingBot-World 拓扑](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/model_executor/models/lingbot_world/pipeline.py)也只声明一个 `DIFFUSION` Stage。nano 用独立的 `CausalDiffusionStage` 表达跨 Chunk 的调度规则。

## 8. 六类模型怎样组合这些阶段？ {#models}

```mermaid
flowchart TB
    O["Orchestrator<br/>按拓扑路由请求与结果"] --> A["AR<br/>自回归生成"]
    O --> G["GENERATION<br/>直接解码"]
    O --> D["DIFFUSION<br/>迭代去噪"]
    A --> Q["01 · 全模态语音<br/>Thinker → Talker"]
    Q -->|"Codec Tokens"| W["Token2Wav"]
    G --> W
    A -.-> U["04 · 统一理解与生成<br/>AR → Diffusion"]
    D -.-> U
    D --> I["02 / 03 · 图像与视频<br/>一次生成完整结果"]
    D --> V["05 · AR-Diffusion<br/>逐 Chunk 生成视频"]
    D --> P["06 · VLA<br/>生成连续动作"]
    class A,G,D focus
    class W,I,V,P history
```

图中上半部分是执行类型，下半部分是组合示例。六类是 nano 的学习分类。虚线表示候选拓扑，具体模型的拆分取决于它需要在哪些边界交接数据。

| 类别 | 模型示例 | 如何安排计算 |
|---|---|---|
| 01 全模态语音 | [Qwen2.5-Omni](./Qwen2.5-Omni-3B-practice) | 两个 AR Stage 分别生成文本和 Codec Token，GenStage 解码音频 |
| 02 图像扩散 | FLUX.2-klein-4B | 复用 `DiffusionStage`，由模型适配层处理 Latent Packing 和位置编码 |
| 03 视频扩散 | LingBot-Video | 一个 DiffusionStage 更新带时间轴的视频 Latent |
| 04 统一理解与生成 | BAGEL-7B-MoT | 可让 ARStage 生成上下文 KV，DiffusionStage 复用 KV 去噪 |
| 05 AR-Diffusion | [LingBot-World](./LingBot-World)、[Vidu-S3](./Vidu-S3/model) | 在单个扩散 Stage 内保留历史，逐 Chunk 输出 |
| 06 VLA | [π0.5](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/deploy/pi05.yaml) | 上游用单个 Diffusion Stage 完成视觉语言编码和动作去噪 |

读表时留意两组对照。图像和视频都能按去噪时间步调度，张量布局与时空位置编码交给模型。语音和世界模型都能逐块交付，但前者在阶段之间移交数据，后者在阶段内部延续历史。模型验证范围见[路线图](./roadmap)。

### 换模型时，哪些逻辑必须留在模型侧？ {#boundary}

即使都生成视频，KV 的写回时机也可能不同。让 Stage 依赖“当前 Chunk 是否完成”这个结果，就能把具体采样算法留给 Pipeline。

| 模型 | 一次计算复用的上下文 | 模型自己的更新规则 |
|---|---|---|
| [LingBot-World](./LingBot-World-model#chunk-forward) | 已提交的视频 KV | 标准路径做 4 次 Probe，再用 Clean Latent 写回 |
| [Vidu-S3 Editing Mini](./Vidu-S3/model#sampling) | 静态参考图与文本 KV、当前 Source KV、历史 Target KV | 两次 Euler 更新，保留第二次前向的 Target KV |
| [π0.5](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/recipes/lerobot/Pi05.md) | 一次观测得到的 Prefix KV | Action Expert 多次去噪，返回连续动作序列 |

**Step 的粒度也要对齐。** 上游 [Vidu-S3 的 denoise_step](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L1290-L1311) 一次处理整个窗口。nano 的 LingBot 路径按单次 Probe 调度。接入 Vidu-S3 时，若沿用整窗调用，Stage 每个 Chunk 的调度步数就应设为 1，内部仍执行两次 Euler 更新。

### 如何判断下一种模型的阶段边界？ {#checklist}

```mermaid
flowchart TB
    M["列出模型输入、输出和中间状态"] --> Q{"组件之间需要独立调度吗？"}
    Q -->|"需要"| A["拆为多个 Stage<br/>声明 input_sources 与 Processor"]
    Q -->|"不需要"| B["保留单 Stage<br/>内部调用多个模型组件"]
    A --> C["为每个 Stage 选择执行方式"]
    B --> C
    C --> D["确定 step 的粒度与 finished 边界"]
    D --> S["区分共享权重与请求私有状态"]
    S --> O["显式装配 Orchestrator"]
    O --> T["验证输出顺序、取消回收与请求隔离"]
    class C,D,S focus
    class T history
```

## 9. 追踪一次请求，从提交到释放 {#lifecycle}

### Qwen2.5-Omni · 文字已经结束，为什么还要继续调度？ {#qwen}

用户要求“用语音介绍杭州”。下面用 A 表示这次请求。为便于看清每条消息的去向，图中略去没有输出的轮次，入口可以是离线调用方，也可以是后台循环。

```mermaid
sequenceDiagram
    participant U as 入口
    participant O as 编排器
    participant T as Thinker
    participant K as Talker
    participant V as Token2Wav
    U->>O: 提交 A
    O->>T: 添加输入并推进
    T-->>O: 文本与隐藏状态
    O-->>U: A 的文字
    O->>K: 经 Processor 交付文本条件
    K-->>O: Codec Token
    O->>V: 分块后交付
    V-->>O: 音频块
    O-->>U: A 的声音
    Note over U,O: 所需输出全部结束后关闭 A 的结果流
```

[上游 Qwen 拓扑](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/model_executor/models/qwen2_5_omni/pipeline.py)与 nano 的 `models/qwen2_5_omni/pipeline.py` 具有相同的两条输出路径。

| Stage | input_sources | final_output | 返回给用户 | 传给下游 |
|---|---|---|---|---|
| Thinker | `()` | True | 文本 | Talker 输入 |
| Talker | `(0,)` | False | — | Codec Token |
| Token2Wav | `(1,)` | True | 音频 | — |

#### 结果能否返回、是否结束，是两个判断

- **`final_output`** 属于 Stage 配置。Thinker 即使还有下游，也可以直接返回文本。
- **`finished`** 属于本次 StageOutput。Thinker 已完成时，Talker 和 Token2Wav 仍可能有工作。

#### Processor 和 Connector 各做什么？

以 `async_chunk=True` 为例，第一次收到 Thinker Hidden States 时，Processor 准备 Talker 的 Prefill 输入。后续增量到达时，同一个请求可以继续补充文本条件。

```mermaid
flowchart TB
    A["Thinker 的 StageOutput"] --> P["Qwen25Thinker2TalkerProcessor"]
    P -->|"首次"| F["inputs_embeds<br/>投影后的特征 + Codec BOS"]
    P -->|"后续"| T["增量文本条件"]
    F --> Q["Connector · 队列 0 → 1"]
    T --> Q
    Q --> C{"Talker 是否已持有请求 A？"}
    C -->|"否"| N["add_request"]
    C -->|"是"| U["update_request"]
    N --> R["同一 Talker 序列"]
    U --> R
    class P,C focus
    class R history
```

Processor 决定内容和分组，Connector 只负责排队交付。比如 Talker 刚生成一个 Codec Token，分块器可以先返回空列表，等到满足 Chunk 长度再向下游发送。

### LingBot · 为什么单个 Stage 也能流式输出？ {#lingbot}

普通视频扩散与 AR-Diffusion 都可以使用一个 Stage。差别出现在去噪结束的那个时刻。

```mermaid
flowchart TB
    A["完成一次去噪更新"] --> B{"本轮采样完成？"}
    B -->|"否"| N["暂不输出 · 等下一 Step"]
    B -->|"是"| D["DiffusionStage<br/>整段 Latent 解码"]
    B -->|"是"| C["CausalDiffusionStage<br/>当前 Chunk 写回与解码"]
    D --> F["返回完整视频 · finished=True"]
    C --> L{"最后一个 Chunk？"}
    L -->|"否"| H["返回 Chunk · finished=False<br/>保留 Session"]
    L -->|"是"| E["返回 Chunk · finished=True<br/>释放 Session"]
    class D,C focus
    class H,F,E history
```

左、右路径代表装配时选定的两种实现。普通扩散由 `prepare_fn`、`denoise_step_fn`、`decode_fn` 提供计算。因果扩散还要处理下一个 Chunk 的条件与历史。

#### 33 帧示例 · 12 次调度，3 次输出

下图对应 nano 的 `tests/test_ar_diffusion_integration.py`。它用简化 Pipeline 验证真实的调度、Binding 和 KV 读写，14B 权重的数值对齐另行验证。

```mermaid
flowchart TB
    R["请求 A · 3 Chunks × 4 Steps"] --> A["第 1–3 次 · 无输出"]
    A --> B["第 4 次 · Chunk 0<br/>9 帧 · finished=False"]
    B --> C["第 5–7 次 · 无输出"]
    C --> D["第 8 次 · Chunk 1<br/>12 帧 · finished=False"]
    D --> E["第 9–11 次 · 无输出"]
    E --> F["第 12 次 · Chunk 2<br/>12 帧 · finished=True"]
    class B,D,F history
```

这里没有跨 Stage 的边。每个 Chunk 直接经 `StageOutput → OmniOutput` 返回。**跨 Stage 的 Async Chunk 和单 Stage 的多次输出可以独立使用。**

#### 谁负责在下一步恢复现场？

```mermaid
flowchart TB
    S["CausalDiffusionStage<br/>选择 req_id、chunk_idx、step_in_chunk"] --> E["ARDiffusionEngine"]
    E --> R["ARDiffusionModelRunner"]
    R --> SE["按 req_id 查找 Session"]
    SE --> M["model_state<br/>Latent、Timestep、Generator"]
    SE --> K["kv_state<br/>历史 KV 与已提交长度"]
    SE --> X["expected_position<br/>校验命令顺序"]
    M -->|"显式传入"| P["共享 Pipeline"]
    K -.->|"本次 Step 临时绑定"| P
    P --> D["模型计算 · 更新请求状态"]
    D --> U["退出 Binding<br/>Session 继续持有 KV"]
    class S,R,P focus
    class SE,K,U history
```

取消请求时，nano 的 `Orchestrator.abort()` 丢弃队列中该请求的数据，通知 Stage 终止并清理 Processor。Runner 关闭模型状态并释放 KV。其他请求继续使用同一个 Pipeline。

读代码时，可以从这三个入口跟踪同一条请求。

| 入口 | 关注点 |
|---|---|
| `nano_vllm_omni/orchestrator.py` | `submit` 找入口，`step` 按 Stage ID 从大到小轮询，`_deliver_incoming` 区分首次与增量输入 |
| `nano_vllm_omni/models/qwen2_5_omni/processor.py` | 隐藏状态怎样变成 Talker 输入，Codec Token 怎样按 Chunk 交付 |
| `tests/test_ar_diffusion_integration.py` | 跟踪第 4、8、12 次调度，检查输出与历史长度，确认结束后 Session 已回收 |

[六类模型全景](./model_landscape_and_agent_native) · [核心接口](./interfaces) · [LingBot-World 接入实战](./LingBot-World-practice)

**判断请求是否结束，要看它承诺交付的结果。** 对语音请求 A，最后一个文本 Token 只结束了文字分支。对 33 帧视频，第 4 次调度只完成了首段。前者还要等音频，后者还要保留历史。编排器能够复用，正是因为这些差异由阶段自己的状态和输出标记表达。
