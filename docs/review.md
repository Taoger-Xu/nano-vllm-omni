---
pageClass: model-guide
description: 从同步调用和异步服务进入推理引擎，沿着 Qwen 语音和 LingBot 视频追踪请求、阶段调度与结果交付。
---

# vLLM-Omni 如何用同一套抽象支持六类模型？

Qwen2.5-Omni 生成一句语音，要经过 Thinker、Talker 和 Token2Wav 三个阶段。LingBot-World 生成多段视频，一个扩散阶段就能连续输出。为什么两者可以共用同一个编排器？

**编排器只管请求交给谁、结果发往哪里、什么时候结束。每一步怎么算、下一步要保留什么，由具体阶段决定。**

**第一部分 · 认识推理系统**

## 1. 六类模型带来了什么挑战？ {#overview}

如果把推理接口写成 `next_token()`，图像去噪就很难接入。若改成一次返回完整结果的 `generate()`，语音用户又要等整句合成完才能听到第一个字。六类模型的差异集中在三个地方。

| 差异 | 两个例子 | 框架需要提供什么 |
|---|---|---|
| 计算单位 | 语言模型追加 Token，图像扩散更新整张图的潜变量 | 让每个阶段自行定义一步计算 |
| 状态寿命 | 视频片段之间保留历史，动作生成在多次去噪中复用同一次观测 | 按请求保存状态，在完成或取消时释放 |
| 交付边界 | 语音模型同时输出文字和声音，理解与生成模型还要在内部传递上下文 | 分别声明哪些结果给用户，哪些交给下游 |

这也是 nano 采用 `Stage.step() → 一组输出` 的原因。一次调用可以暂时没有结果，也可以同时返回多个请求的结果。

## 2. 一张图看懂 vLLM-Omni {#architecture}

![左侧是用户接口。同步调用从 Omni 直接进入编排器，异步服务由后台循环驱动。右侧是开发者接口，从编排器向下依次为逻辑阶段、执行环境和模型计算。](/omni-runtime.svg)

[放大查看架构图](/omni-runtime.svg) · <a href="./omni-runtime.drawio" download>下载可编辑的 Draw.io 源图</a>

**横向看职责。** 左边解决用户怎么提交请求、怎么取结果。右边解决请求交给哪个阶段、由谁执行。底部是阶段之间交接数据的路径。

**纵向看调用方式。** 左上角的离线脚本调用 Omni。左下角的在线服务通过 AsyncOmni 接入，后台循环可以在用户等待时接收新请求。两条路径共用右侧的编排和执行逻辑。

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

## 3. 理解推理系统的七个基本概念 {#concepts}

| 概念 | 英文 | 解决的问题 |
|---|---|---|
| 同步 | Synchronous | 调用方等本次调用返回后再执行下一句 |
| 异步 | Asynchronous | 一个请求等待时，事件循环可以处理其他任务 |
| 流式 | Streaming | 在整个请求结束前交付部分结果 |
| 批处理 | Batching | 将多个请求合并到一次模型计算中 |
| 连续批处理 | Continuous Batching | 在生成过程中重新选择参与下一轮计算的请求 |
| 流水线 | Pipelining | 上游还在生成时，下游就能消费已完成的数据块 |
| 并行 | Parallelism | 让多段计算在硬件上同时执行 |

### 3.1 同步与异步，用户 B 何时能提交请求？

假设用户 A 的请求耗时三秒，用户 B 在第一秒到达。只有一个服务线程时，两种写法会产生不同的等待。

```text
时间                  0 秒       1 秒       2 秒       3 秒
同步阻塞同一线程       提交 A ──────── 等待 A ────────── 返回 A → 处理 B
异步等待结果           提交 A ──┐                          ↑
事件循环                       └ 接收 B → 处理其他任务 → 唤醒 A
```

当 A 执行 `await queue.get()` 且队列为空时，当前协程让出执行权。事件循环这时可以处理 B。若在同一线程中直接调用耗时的同步模型函数，即使外面包了 `async def`，B 仍要等它返回。**异步改变了谁可以继续工作，GPU 能否同时计算 A 和 B 取决于执行层。**

### 3.2 同步也能流式返回吗？

能。同步迭代器每次等待下一块，异步迭代器允许其他协程在这段时间运行。下面四种 Python 写法展示了两个独立选择。

| 调用方式 | 一次取完整结果 | 分次取结果 |
|---|---|---|
| 同步 | `result = run()` | `for chunk in stream()` |
| 异步 | `result = await run_async()` | `async for chunk in stream_async()` |

表中是 Python 调用形式。迭代器的每一项可能是一条完整请求，也可能是一个音频块。判断用户能否提前听到声音，要看每一项装的是什么。

### 3.3 提交一批请求和连续批处理有什么区别？

离线调用 `generate_batch([A, B])`，调用方可以同步等待，模型仍能把 A、B 合并计算。连续批处理进一步允许调度器在 A 还没结束时接纳 C。

假设 A 和 B 已完成预填充，B 在第 2 轮结束，C 在第 3 轮开始前到达。P 表示处理输入上下文的 Prefill，D 表示生成后续 Token 的 Decode。

| 策略 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 |
|---|---|---|---|---|
| 固定批次 | A、B · D | A、B · D | A · D | A · D |
| nano 连续批处理 | A、B · D | A、B · D | C · P | A、C · D |

nano 的 `ARScheduler.schedule()` 优先处理能放进 Token 预算且有空闲 KV 块的新序列。若 C 在预填充后仍需生成，第 4 轮就能与 A 一起解码。代价是 A 的下一次解码可能推迟一轮。

### 3.4 流水线一定意味着并行吗？

不一定。假设 Thinker 生成甲、乙两块文本条件，Talker 收到甲就能开始工作。

```text
时间向右       1       2       3       4
单执行者     上游甲   下游甲   上游乙   下游乙

执行者一     上游甲   上游乙
执行者二              下游甲   下游乙
```

甲、乙是相邻数据块。上图两种安排都让下游提前消费甲。第二种安排还给“上游乙”和“下游甲”提供了同时计算的机会。是否真的重叠需要看设备时间线，单看 Worker 数量或累计耗时无法判断。

**第二部分 · 拆解推理框架**

## 4. 用户接口层：Omni、AsyncOmni 和 API Server 如何协作？ {#entrypoints}

### 4.1 Omni 怎样完成一次批量推理？

上游 [Omni.generate](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/entrypoints/omni.py) 支持收集列表或通过生成器取结果。沿 nano 的 `Qwen25OmniEngine.generate_batch()` 往下读，可以把核心循环简化成下面几行。假设输入已转换为 StagePayload。

```python
for payload in payloads:
    orchestrator.submit(payload)

for output in orchestrator.run_until_complete():
    print(output.req_id, output.modality, output.chunk_idx)
```

每次取下一项都会驱动编排器，可能经过多轮计算才拿到输出。Qwen 的便捷入口还会按请求聚合文本与音频，所以调用它的用户拿到的是整批结果。

### 4.2 AsyncOmni 怎样把结果还给对应用户？ {#async}

一次 `step()` 可能同时返回 A 的文字和 B 的音频。后台循环统一推进引擎，根据 `req_id` 把输出送进各自的队列。上游 [AsyncOmni](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/entrypoints/async_omni.py) 提供异步生成与取消接口，下面是简化的数据流。

```mermaid
flowchart TB
    A["请求 A"] --> Q["提交 / 取消"]
    B["请求 B"] --> Q
    Q --> L["后台循环"]
    L --> O["Orchestrator.step()"]
    O --> D["按 req_id 分发"]
    D --> QA["队列 A · 文字"]
    D --> QB["队列 B · 音频"]
    QA --> UA["用户 A"]
    QB --> UB["用户 B"]
    D -.->|"还有请求"| L
```

如果 A 读取很慢，分发器一直等待 A 的满队列，B 也会受影响。服务需要给每个队列设置容量和超时策略。A 断开时，只取消 A，清理其状态并唤醒等待者，B 继续生成。

### 4.3 为什么还需要 API Server？ {#server}

`AsyncOmni` 接收 Python 请求，网络客户端发送 HTTP 消息。API Server 在两者之间转换格式，校验参数，并在客户端断开时触发取消。支持流式返回的接口可以用 SSE 逐条发送事件。

| 开关 | 哪两个对象之间发生变化？ | 打开后用户一定能提前听到语音吗？ |
|---|---|---|
| AsyncOmni | 应用与推理引擎 | 不一定。应用仍可等待整句结果 |
| async_chunk | 上游与下游 Stage | 不一定。服务端仍可缓存全部音频 |
| HTTP 流式响应 | 服务端与客户端 | 还需要模型及时交付可播放的音频块 |

## 5. 编排与数据传输层：多阶段模型如何传递数据？ {#abstractions}

### 5.1 谁决定下一步执行哪个阶段？

`PipelineConfig` 声明依赖，`Orchestrator` 按依赖路由数据。以 Qwen 为例，逻辑顺序是 Thinker → Talker → Token2Wav，nano 每轮按阶段编号从大到小检查，先让下游消费已有输入。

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

如果 Thinker 在本轮末尾交出首块条件，Talker 下一轮才会看到它。这样一来，每轮都有机会处理已就绪的音频块，无需等 Thinker 写完整段文字。

### 5.2 Processor 和 Connector 各做什么？

以 Thinker → Talker 为例。`StageInputProcessor` 将隐藏状态转换成 Talker 需要的输入，`StagePayload` 携带请求 ID、块序号和张量，`Connector` 将它送到对应的队列。Talker 首次收到请求时创建序列，后续数据追加到同一序列。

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

### 5.3 打开 async_chunk 后，第一段声音为什么能更早生成？

```text
关闭   Thinker 完成整句 → Talker 收到完整条件 → 合成音频
开启   Thinker 完成预填充 → Talker 启动预填充 → 等待或消费增量条件
                          后续文本持续送入 ↗
```

Talker 生成一个 Codec Token 后，分块器可以先攒够一块再交给 Token2Wav。要定位首段延迟，可先看 `trace_summary()`。若 Talker 已经多次输出，Token2Wav 的步数仍为零，就检查分块阈值与队列交付。

## 6. Stage 与 Worker：为什么要分离逻辑阶段和物理执行？ {#worker}

假设把 Talker 从主线程移到独立进程。它仍然接收 Thinker 的文本条件，仍然生成 Codec Token。变化的是模型在哪里加载、张量如何送达、异常怎样返回。把这些问题分开，就得到图中的两个角色。

| 角色 | 管理什么 | 迁移 Talker 时需要关注什么 |
|---|---|---|
| OmniStage | 阶段身份、输入依赖、输出路由 | 保持阶段 ID 与输入输出契约稳定 |
| StageWorker | 模型实例、执行环境、命令和结果 | 初始化设备，传递输入，返回结果或错误，释放资源 |

### 6.1 同一个 Talker 可以怎样部署？

```text
直接调用    Orchestrator → ARStage → ModelRunner
独立执行    Orchestrator → 阶段代理 → Worker → ARStage → ModelRunner
```

| 执行方式 | 解决的问题 | 需要额外处理什么 |
|---|---|---|
| 进程内直接调用 | 单卡调试时沿调用栈追踪一次计算 | 耗时调用会占用当前线程 |
| 独立线程 | 把阻塞计算移出事件循环 | 共享状态由谁修改，异常如何送回 |
| 独立进程 | 分开管理模型实例和设备生命周期 | 张量传输、显存归属与进程退出 |

### 6.2 nano 为什么能直接调用 Stage？

单进程内，`StageConfig` 已经描述阶段身份，编排器可以直接拿到 `BaseStage` 实例并调用 `step()`。拆出 Worker 后，取消与返回可能交错。例如 A 已取消，旧计算才返回，分发器必须丢弃这个迟到的结果。执行边界越独立，越需要明确命令和结果的归属。

## 7. 三种执行范式如何统一？ {#step}

### 7.1 LLMEngine、DiffusionEngine 和 GenStage 每步分别做什么？

- **AR** 先通过 Prefill 建立上下文，再在 Decode 中读取 KV、预测下一个 Token 并追加到序列。调度器决定本轮处理哪些序列。
- **Diffusion** 在时间步 t 用 Transformer 预测更新量，由采样器更新整块 latent。中间结果通常留在请求状态里，直到达到解码条件。
- **Generation** 消费一块就绪输入。例如 Token2Wav 把 Codec Token 解码成波形。解码器内部即使多次调用模型，编排器仍可把一次块解码视为一步。

### 7.2 编排器怎样判断该继续还是结束？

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

`has_pending()` 判断阶段是否还有工作，`finished` 标记当前请求在这个阶段是否结束。取消时按 `req_id` 调用 `abort()`。这三个判断分别对应阶段、请求和取消命令。

**第三部分 · 统一抽象与架构演进**

## 8. 同一套抽象如何支持六类模型？ {#models}

六类是 nano 的学习分类。下图按计算依赖排列，虚线表示可选的阶段拆分。

```mermaid
flowchart LR
    Q["01 语音 · Thinker / AR"] --> T["Talker / AR"] --> W["Token2Wav / GEN"]
    I["02 图像 · 图像 latent"] --> D["DiffusionStage"] --> R["整图或整段视频"]
    V["03 视频 · 时空 latent"] --> D
    B["04 理解与生成 · AR"] -.->|"上下文 KV"| G["扩散生成"]
    C["05 世界模型 · 历史 KV"] --> H["因果扩散"] --> F["视频块"]
    H -.->|"提交历史"| C
    P["06 VLA · 视觉语言条件"] --> A["动作去噪"] --> M["动作序列"]
```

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

先问两个组件是否需要独立调度。Thinker 可以先返回文字，Talker 可以继续生成，所以拆成两个阶段。再问中间状态是否必须跨阶段传输。若同一个动作生成器反复读取同一次观测的特征，可以把它留在阶段内部。最后为每条输出路径明确完成标志，并验证取消 A 不会清掉 B 的状态。

## 9. 追踪一次完整的推理请求 {#lifecycle}

### 9.1 Qwen2.5-Omni 的文字已经结束，为什么还要继续调度？ {#qwen}

用户 A 说“请用语音介绍杭州”。假设这次请求需要文字和两块音频。下面按一种可能的到达顺序画出在线路径，省略没有输出的轮次。

```mermaid
sequenceDiagram
    participant U as 用户 A
    participant S as API Server
    participant L as AsyncOmni
    participant O as 编排器
    participant W as 执行阶段
    U->>S: 请求文字和语音
    S->>L: generate(A)
    L->>O: submit(A)
    O->>W: 推进 Thinker
    W-->>O: 文字与隐藏状态
    O-->>L: 文字结束
    L-->>S: A 的文字
    S-->>U: 返回文字，保持连接
    O->>W: 隐藏状态转成 Talker 输入
    W-->>O: Codec Token
    loop 每个就绪的音频块
        O->>W: Token2Wav 解码
        W-->>O: 波形与完成标志
        O-->>L: A 的音频
        L-->>S: 取出下一块
        S-->>U: 发送音频
    end
    L-->>S: 两条输出路径都已结束
    S-->>U: 关闭响应流
```

[上游 Qwen 拓扑](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/model_executor/models/qwen2_5_omni/pipeline.py)与 nano 的 `models/qwen2_5_omni/pipeline.py` 具有相同的两条输出路径。

| Stage | input_sources | final_output | 返回给用户 | 传给下游 |
|---|---|---|---|---|
| Thinker | `()` | True | 文本 | Talker 输入 |
| Talker | `(0,)` | False | — | Codec Token |
| Token2Wav | `(1,)` | True | 音频 | — |

`final_output=True` 表示该阶段可以向用户交付结果。`finished=True` 表示这个请求在当前阶段已经结束。入口可以维护一组尚未完成的输出类型。

| A 收到的事件 | 还要等什么 | 能否关闭响应？ |
|---|---|---|
| 文字，finished=True | 音频 | 否 |
| 第 1 块音频，finished=False | 音频 | 否 |
| 第 2 块音频，finished=True | 无 | 是 |

### 9.2 LingBot 为什么一个 Stage 就能流式输出？ {#lingbot}

普通视频扩散在整段采样结束时解码。因果扩散每完成一段就能解码一次，并为下一段保留历史。即使没有下游 Stage，也能多次交付视频。

nano 的 `tests/test_causal_diffusion_stage.py::test_stream_three_chunks` 用模拟 Pipeline 验证调度行为。三段各去噪四步，十二次调用只有三次产生输出。

| 调用轮次 | 新交付的帧数 | 累计帧数 | 是否保留会话 |
|---|---|---|---|
| 1～3 | 0 | 0 | 是 |
| 4 | 9 | 9 | 是 |
| 5～7 | 0 | 9 | 是 |
| 8 | 12 | 21 | 是 |
| 9～11 | 0 | 21 | 是 |
| 12 | 12 | 33 | 否 |

### 9.3 两个视频请求交错执行，下一步怎样恢复各自的历史？

Runner 按请求 ID 查找 Session，每次计算只绑定当前请求的 KV。退出本次计算时解除绑定，Session 继续持有历史，直到请求完成或取消。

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

## 10. 从 nano 到完整推理系统 {#evolution}

| 设计阶段 | 当前要解决的问题 | 增加的能力 | 如何判断它起作用了？ |
|---|---|---|---|
| V1 · 统一入口 | A 还在生成，B 怎样进入同一个引擎？ | Omni、AsyncOmni、后台循环和按请求分发的队列 | A、B 各自取回结果，取消 A 后 B 继续生成 |
| V2 · 在线服务 | 远程用户怎样逐块收到结果？ | API Server、流式响应、断开检测 | 客户端收到首块后可以断开，服务端回收该请求 |
| V3 · 执行隔离 | Talker 移到独立执行环境后，怎样保持调用接口稳定？ | StageWorker、执行命令与结果回传 | 替换执行方式后，阶段依赖、输出顺序约束和取消语义保持一致 |

三步分别改变请求入口、网络交付和执行环境。每一步都沿用同一个阶段契约。实际接入与验证进度见[路线图](./roadmap)。

[六类模型全景](./model_landscape_and_agent_native) · [核心接口](./interfaces) · [LingBot-World 接入实战](./LingBot-World-practice)
