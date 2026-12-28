---
pageClass: model-guide
description: 从同步调用和异步服务进入推理引擎，沿着 Qwen 语音和 LingBot 视频追踪请求、阶段调度与结果交付。
---

# vLLM-Omni 如何用同一套抽象支持六类模型？

**一次计算可以没有输出，一次输出也可以不结束请求。** 视频去噪三步可能还没有画面。语音助手已经说出第一句话，后面还有音频要合成。

因此，框架需要分别回答三个问题：**下一步算什么？结果交给谁？哪些状态还要保留？**

## 1. 六类模型为什么能共用一个推理框架？ {#overview}

把模型看成一个可暂停的计算过程。每一步读取输入和已有状态，更新状态，交出零个或多个结果。

```mermaid
flowchart TB
    I["New Input"] --> F["BaseStage.step()"]
    S["Request State"] --> F
    F --> O["0..N Outputs"]
    F --> N["Updated State"]
    N -.->|"next step"| S
    style I fill:#e8edfa,color:#24385d
    style S fill:#e8edfa,color:#24385d
    style F fill:#e4f3ed,color:#205440
    style O fill:#fff1d6,color:#795313
    class I,S,F,O request-flow
```

| 模型 | 一步推进什么 | 下一步还需要什么 |
|---|---|---|
| 全模态语音 | 生成文字、语音编码或解码一块音频 | Token 序列、KV 缓存、未解码的编码 |
| 图像扩散 | 更新图像潜变量 | 当前 latent 和时间步 |
| 视频扩散 | 更新一段视频的时空潜变量 | 视频 latent 和条件特征 |
| 统一理解与生成 | 用理解阶段的上下文引导生成 | 可复用的上下文特征 |
| 世界模型 | 更新当前视频块 | 已提交的历史和当前块的进度 |
| 视觉语言动作模型 | 根据观测更新动作序列 | 观测特征和当前动作估计 |

这六类是 nano 的学习分类。编排器可以统一调用 `step()`，因为它只依赖输出与完成标志。模型内部的张量形状和采样算法由各阶段管理。

## 2. 一张图看懂 vLLM-Omni {#architecture}

```mermaid
flowchart TB
    U["Omni"] --> O["Orchestrator"]
    H["OpenAI API Server"] --> A["AsyncOmni"]
    C["Custom Server"] --> A
    A --> L["Background Engine Loop"]
    L --> O
    O --> S["OmniStage"]
    S --> W["StageWorker"]
    W --> R["ARStage"]
    W --> D["DiffusionStage"]
    W --> G["GenStage"]
    style U fill:#e8edfa,color:#24385d
    style A fill:#e8edfa,color:#24385d
    style O fill:#e4f3ed,color:#205440
    style W fill:#fff1d6,color:#795313
    class U,A,O,W request-flow
```

**从上往下读**，离线脚本和在线服务在编排器汇合。**从下往上读**，换掉模型的计算方式，只要保持阶段契约，调用方仍能用原来的方式取结果。

| 角色 | 需要决定什么 | 对应接口 |
|---|---|---|
| 模型使用者 | 一次提交哪些输入 | [Omni](#entrypoints) |
| 应用开发者 | 谁等待结果，谁可以取消 | [AsyncOmni](#async) |
| API 开发者 | 怎样把输出交给远程客户端 | [API Server](#server) |
| 框架开发者 | 阶段之间怎样连接 | [Orchestrator](#abstractions)、OmniStage |
| 执行系统开发者 | 模型实例在哪运行 | [StageWorker](#worker) |
| 推理算法开发者 | 如何调度序列、管理 KV 或推进去噪 | [LLMEngine 与 DiffusionEngine 的执行职责](#step) |

**源码边界**　图中 OmniStage 和 StageWorker 表示逻辑职责。对照的[上游编排器](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/engine/orchestrator.py)使用 Stage Pool。nano 的 `Qwen25OmniEngine` 通过编排器直接调用 `BaseStage`。统一入口、网络服务和独立 Worker 属于[目标设计](#evolution)。

[放大查看架构图](/omni-runtime.svg) · <a href="./omni-runtime.drawio" download>下载可编辑的 Draw.io 源图</a>

## 3. 七个概念分别改变了什么？ {#concepts}

| 概念 | 英文 | 解决的问题 |
|---|---|---|
| 同步 | Synchronous | 调用方等本次调用返回后再执行下一句 |
| 异步 | Asynchronous | 一个请求等待时，事件循环可以处理其他任务 |
| 流式 | Streaming | 在整个请求结束前交付部分结果 |
| 批处理 | Batching | 将多个请求合并到一次模型计算中 |
| 连续批处理 | Continuous Batching | 在生成过程中重新选择参与下一轮计算的请求 |
| 流水线 | Pipelining | 上游还在生成时，下游就能消费已完成的数据块 |
| 并行 | Parallelism | 让多段计算在硬件上同时执行 |

### 3.1 同步也能流式输出吗？

```mermaid
flowchart TB
    S["Sync Caller"] --> I["next()"]
    A["Async Caller"] --> J["await anext()"]
    I -->|"wait"| P["Next Chunk"]
    J -->|"resume when ready"| P
    J -.->|"while waiting"| E["Run Other Tasks"]
    style S fill:#e8edfa,color:#24385d
    style A fill:#e8edfa,color:#24385d
    style I fill:#e4f3ed,color:#205440
    style J fill:#e4f3ed,color:#205440
    style P fill:#fff1d6,color:#795313
    class S,A,I,J,P request-flow
```

两种调用都能逐块取结果。区别在等待期间：同步调用占用当前线程，异步任务在等待尚未就绪的结果时可以交回执行权。若事件循环直接执行长时间的同步计算，其他任务仍要等。

| 调用方式 | 一次取完整结果 | 分次取结果 |
|---|---|---|
| 同步 | `result = run()` | `for chunk in stream()` |
| 异步 | `result = await run_async()` | `async for chunk in stream_async()` |

### 3.2 连续批处理在哪一步改变了批次？

A、B 正在解码，B 在第 2 轮结束，C 随后到达。假设 A 还需要多轮解码，C 也有足够的 KV 空间。

```mermaid
flowchart TB
    R["Round 2 · Decode A + B"] -->|"B done"| F["Fixed Batch"]
    R -->|"C arrives"| P["Round 3 · Prefill C"]
    F --> X["Round 3 · Decode A"]
    X --> Y["Round 4 · Decode A"]
    P --> D["Round 4 · Decode A + C"]
    style R fill:#e8edfa,color:#24385d
    style P fill:#e4f3ed,color:#205440
    style D fill:#fff1d6,color:#795313
    class R,P,D request-flow
```

固定批次等 A 结束再接纳 C。nano 的 `ARScheduler.schedule()` 优先做新请求的预填充（Prefill），再让 C 和 A 一起解码（Decode）。C 能提前开始，代价是 A 的下一步可能推迟。**异步入口决定何时接收 C，调度器决定何时计算 C。**

### 3.3 流水线一定会并行吗？

```mermaid
flowchart TB
    A["Thinker · Chunk 1"] --> B["Talker · Chunk 1"]
    A --> C["Thinker · Chunk 2"]
    B --> D["Talker · Chunk 2"]
    C --> D
    style A fill:#e8edfa,color:#24385d
    style B fill:#e4f3ed,color:#205440
    style C fill:#e4f3ed,color:#205440
    style D fill:#fff1d6,color:#795313
    class A,B,C,D request-flow
```

第一块就绪后，两个绿色节点都能执行。单个执行者可以依次运行它们，这已经允许下游提前开始。只有设备时间线显示两段计算重叠，才能确认它们并行执行。

## 4. 用户接口层：谁驱动推理？ {#entrypoints}

### 4.1 Omni 怎样处理一批请求？

```mermaid
flowchart TB
    B["Input Batch"] --> Q["Submit Requests"]
    Q --> S["Orchestrator.step()"]
    S --> R["Collect Outputs"]
    R -.->|"pending"| S
    R -->|"all done"| E["Return Results"]
    style B fill:#e8edfa,color:#24385d
    style S fill:#e4f3ed,color:#205440
    style R fill:#fff1d6,color:#795313
    class B,S,R request-flow
```

上游 [Omni.generate](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/entrypoints/omni.py) 可以返回列表或迭代器。图中是 nano 的 `Qwen25OmniEngine.generate_batch()` 路径。调用方提交整批请求，持续取出结果，最后按请求聚合文本和音频。某一轮没有输出时，只要还有工作就继续推进。

### 4.2 AsyncOmni 怎样把结果还给对应用户？ {#async}

```mermaid
flowchart TB
    A["Request A"] --> Q["Request Queue"]
    B["Request B"] --> Q
    C["Request C"] --> Q

    Q --> L["Background Engine Loop"]
    L --> O["Orchestrator.step()"]
    O --> R["Output Dispatcher"]

    R --> QA["Output Queue A"]
    R --> QB["Output Queue B"]
    R --> QC["Output Queue C"]

    O -.-> L

    style L fill:#e8edfa,color:#24385d
    style O fill:#e4f3ed,color:#205440
    style R fill:#fff1d6,color:#795313
    class L,O,R request-flow
```

一次 `step()` 可能同时交出 A 的文字和 B 的音频。按 `req_id` 分发后，A 和 B 各取自己的结果，C 继续等待。虚线表示还有工作时继续调度。无请求时，后台循环应等待新命令，避免空转。

[AsyncOmni](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/entrypoints/async_omni.py) 还提供取消接口。若分发器一直等待 A 的满队列，B、C 也会被拖住。因此服务需要限制队列容量，并为慢客户端设置超时或取消策略。

### 4.3 API Server 为什么单独一层？ {#server}

```mermaid
flowchart TB
    U["HTTP Client"] -->|"request"| S["API Server"]
    S -->|"generate"| A["AsyncOmni"]
    A -->|"outputs"| S
    S -->|"SSE"| U
    S -.->|"disconnect"| C["abort(req_id)"]
    C --> A
    style U fill:#e8edfa,color:#24385d
    style A fill:#e4f3ed,color:#205440
    style S fill:#fff1d6,color:#795313
    class U,A,S request-flow
```

HTTP 连接可能先于推理结束。服务端负责把连接映射到请求 ID，断开时取消对应请求。换成自定义协议，只需替换这一层，模型无需处理 HTTP 或 SSE。

## 5. 编排与数据传输层：一次输出有几条去路？ {#abstractions}

```mermaid
flowchart TB
    S["StageOutput"] -->|"final_output"| U["OmniOutput"]
    S -->|"downstream edge"| P["StageInputProcessor"]
    P -->|"0..N payloads"| C["Connector"]
    C -->|"first payload"| A["add_request()"]
    C -->|"later payloads"| B["update_request()"]
    style S fill:#e8edfa,color:#24385d
    style P fill:#e4f3ed,color:#205440
    style U fill:#fff1d6,color:#795313
    style C fill:#fff1d6,color:#795313
    class S,P,U,C request-flow
```

**两条路径可以同时成立。** Thinker 的文字可以立即返回，隐藏状态还要送给 Talker。`PipelineConfig` 声明依赖，编排器按边选择 Processor，把转换后的 `StagePayload` 放入 Connector。首次输入创建序列，后续输入更新同一条序列。

### 5.1 为什么要把转换和传输分开？

从 Talker 到 Token2Wav，单个 Codec Token 通常不够解码一块音频。Processor 负责过滤和攒块，输入不足时可以返回空列表。Connector 只负责交付已经准备好的块。更换传输方式时，分块规则可以保留。

### 5.2 async_chunk 怎样缩短首段等待？

```mermaid
flowchart TB
    T["Thinker Prefill"] --> D["Thinker Decode"]
    D -->|"async_chunk = false"| F["Full Context"]
    F --> A["Talker Prefill"]
    T -->|"async_chunk = true"| P["Initial Context"]
    P --> A
    D -.->|"incremental updates"| U["Talker Decode"]
    A --> U
    style T fill:#e8edfa,color:#24385d
    style P fill:#e4f3ed,color:#205440
    style A fill:#fff1d6,color:#795313
    class T,P,A request-flow
```

关闭时，Talker 等整句条件。开启时，Thinker 预填充完成后就能准备首批输入，后续条件增量送达。nano 每轮先检查 Token2Wav，再检查 Talker，最后推进 Thinker。因此本轮末尾产生的新条件，最早在下一轮被 Talker 消费。

**三个时间点要分开测。** AsyncOmni 影响新请求何时进入系统，async_chunk 影响下游何时开始，HTTP 流式响应影响客户端何时收到第一块。

## 6. Stage 与 Worker 为什么分开？ {#worker}

```mermaid
flowchart TB
    S["OmniStage · Talker"] --> W["StageWorker"]
    W --> I["In Process"]
    W --> T["Thread"]
    W --> P["Process"]
    style S fill:#e8edfa,color:#24385d
    style W fill:#e4f3ed,color:#205440
    style I fill:#fff1d6,color:#795313
    style T fill:#fff1d6,color:#795313
    style P fill:#fff1d6,color:#795313
    class S,W,I,T,P request-flow
```

把 Talker 移到独立进程，它的上游仍是 Thinker，下游仍是 Token2Wav。**Stage 定义依赖，Worker 管理执行环境。** 图中三种方式任选其一。

| 执行方式 | 收益 | 必须处理的问题 |
|---|---|---|
| 进程内直接调用 | 单卡调试可沿调用栈跟踪 | 耗时计算占用调用线程 |
| 独立线程 | 将阻塞调用移出事件循环 | 共享状态由谁修改 |
| 独立进程 | 隔离模型和设备生命周期 | 张量传输、失败回传和资源释放 |

例如用户取消 A 后，独立 Worker 可能才返回旧结果。分发器需要识别已取消的请求并丢弃迟到输出，否则已经关闭的流会再次收到数据。

## 7. 三种执行方式怎样共用 step()？ {#step}

```mermaid
flowchart TB
    S["BaseStage.step()"] --> A["ARStage"]
    S --> D["DiffusionStage"]
    S --> G["GenStage"]
    A --> T["Prefill / Decode"]
    D --> L["Update Latent"]
    G --> W["Decode Chunk"]
    T --> R["0..N StageOutputs"]
    L --> R
    W --> R
    style S fill:#e8edfa,color:#24385d
    style A fill:#e4f3ed,color:#205440
    style D fill:#e4f3ed,color:#205440
    style G fill:#e4f3ed,color:#205440
    style R fill:#fff1d6,color:#795313
    class S,A,D,G,R request-flow
```

- **AR**　LLMEngine 要选择序列并维护 KV。nano 的 ARScheduler 选出本轮序列，ModelRunner 执行预填充或解码。
- **Diffusion**　DiffusionEngine 要保存采样进度。Transformer 预测更新量，采样器更新 latent，未到解码时机就保留状态。
- **Generation**　一次消费一块就绪输入。Token2Wav 内部即使执行多次模型调用，编排器也只调度一次块解码。

普通扩散在整段采样完成时交付，`CausalDiffusionStage` 每完成一个视频块就能交付。两者都在更新 latent，因此 nano 用 **3 种执行类型、4 个 Stage 实现** 表达这些差异。

## 8. 六类模型如何组合 Stage？ {#models}

**01～03 · 哪些计算可以独立推进？** 语音沿三个阶段传递。图像和视频虽然输入形状不同，却能共用同一种去噪循环。

```mermaid
flowchart TB
    Q["01 · Thinker"] --> T["Talker"] --> W["Token2Wav"]
    I["02 · Image Latent"] --> D["DiffusionStage"]
    V["03 · Video Latent"] --> D
    D --> R["Image / Video"]
    style Q fill:#e8edfa,color:#24385d
    style D fill:#e4f3ed,color:#205440
    style T fill:#e4f3ed,color:#205440
    style W fill:#fff1d6,color:#795313
    style R fill:#fff1d6,color:#795313
    class Q,D,T,W,R request-flow
```

**04～06 · 哪些状态需要复用？** 理解阶段提供上下文，世界模型累积历史，动作模型复用观测。

```mermaid
flowchart TB
    B["04 · AR Context"] -->|"KV"| G["Image Diffusion"]
    C["05 · History"] --> H["Causal Diffusion"] --> F["Video Chunk"]
    H -.->|"commit KV"| C
    P["06 · Observation"] --> A["Action Denoising"] --> M["Action Chunk"]
    style B fill:#e8edfa,color:#24385d
    style C fill:#e8edfa,color:#24385d
    style P fill:#e8edfa,color:#24385d
    style G fill:#e4f3ed,color:#205440
    style H fill:#e4f3ed,color:#205440
    style A fill:#e4f3ed,color:#205440
    style F fill:#fff1d6,color:#795313
    style M fill:#fff1d6,color:#795313
    class B,C,P,G,H,A,F,M request-flow
```

### 8.1 哪些组件值得单独调度？ {#checklist}

| 模型 | 阶段边界及原因 |
|---|---|
| [Qwen2.5-Omni](./Qwen2.5-Omni-3B-practice) | Thinker、Talker 和 Token2Wav 的就绪条件不同，拆成 AR → AR → GEN |
| FLUX.2-klein | 图像打包和位置编码随模型变化，去噪循环可复用一个扩散阶段 |
| LingBot-Video | 增加时间维度改变张量布局，仍可在一个阶段更新整段 latent |
| BAGEL | 若理解和生成需要分别调度，可拆成 AR → Diffusion，并明确上下文 KV 的交接方式 |
| [LingBot-World](./LingBot-World) | 同一阶段反复交付视频块，跨块历史保存在请求会话中 |
| [π0.5](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/deploy/pi05.yaml) | 同一次观测反复用于动作去噪，上游将条件编码与动作生成放在一个扩散阶段 |

### 8.2 哪些逻辑必须留在模型侧？ {#boundary}

[LingBot-World](./LingBot-World-model#chunk-forward) 和 [Vidu-S3](./Vidu-S3/model#sampling) 都逐块生成视频。前者在多次预测后用干净 latent 写回历史，后者保留第二次前向的目标 KV。若编排器统一规定“最后一次去噪就写回”，就会混淆两种算法。模型负责提交正确的历史，阶段只报告当前块是否完成。

## 9. 追踪一次完整的推理请求 {#lifecycle}

### 9.1 文字已经结束，为什么还不能关流？ {#qwen}

假设请求 A 要求同时返回文字和语音。入口为 A 记录两个待完成的输出阶段：Thinker 和 Token2Wav。

```mermaid
flowchart TB
    A["Request A"] --> T["Thinker"]
    T -->|"text"| X["Text Output A"]
    T -->|"hidden states"| K["Talker"]
    K -->|"codec tokens"| V["Token2Wav"]
    V -->|"waveform"| Y["Audio Output A"]
    X -->|"text finished"| J["All requested outputs done?"]
    Y -->|"audio finished"| J
    J -->|"yes"| E["Close Stream A"]
    J -.->|"no"| N["Continue Scheduling"]
    style A fill:#e8edfa,color:#24385d
    style T fill:#e4f3ed,color:#205440
    style K fill:#e4f3ed,color:#205440
    style V fill:#e4f3ed,color:#205440
    style X fill:#fff1d6,color:#795313
    style Y fill:#fff1d6,color:#795313
    class A,T,K,V,X,Y request-flow
```

`final_output=True` 表示该阶段可以向用户交付结果。`finished=True` 表示这个请求在当前阶段已经结束。入口可以维护一组尚未完成的输出类型。

| A 收到的事件 | 还要等什么 | 能否关闭响应？ |
|---|---|---|
| 文字，finished=True | 音频 | 否 |
| 第 1 块音频，finished=False | 音频 | 否 |
| 第 2 块音频，finished=True | 无 | 是 |

若看到第一条 `finished=True` 就关闭连接，整段语音都会丢失。反过来，若等全局 `has_pending()` 变成假才关闭，用户 A 又要等其他用户结束。**关流条件只取决于 A 请求的输出阶段。**

### 9.2 一个阶段为什么可以连续交付三段视频？ {#lingbot}

```mermaid
flowchart TB
    S["Session A"] --> D["Denoise Step"]
    D -.->|"more steps"| D
    D -->|"chunk ready"| K["Commit History"]
    K --> O["Emit Video Chunk"]
    O -->|"last chunk"| E["Release Session A"]
    O -.->|"next chunk"| S
    style S fill:#e8edfa,color:#24385d
    style D fill:#e4f3ed,color:#205440
    style K fill:#e4f3ed,color:#205440
    style O fill:#fff1d6,color:#795313
    style E fill:#fff1d6,color:#795313
    class S,D,K,O,E request-flow
```

内层循环决定一块视频何时可用，外层循环决定整个请求何时结束。`tests/test_causal_diffusion_stage.py::test_stream_three_chunks` 用模拟 Pipeline 验证三块视频，每块四步。

| 调用轮次 | 本轮输出 | finished | 会话 |
|---|---|---|---|
| 1～3 | 空列表 | 无输出标志 | 保留 |
| 4 | 9 帧 | False | 保留 |
| 8 | 12 帧 | False | 保留 |
| 12 | 12 帧 | True | 释放 |

第 5～7、9～11 轮也只更新状态。总计 12 步、3 次输出、33 帧。这里没有跨阶段数据传输，流式输出来自同一个 Stage 的多次交付。

### 9.3 A 和 B 共用模型，怎样避免混用历史？

```mermaid
flowchart TB
    A["Session A · KV A"] --> R["ModelRunner"]
    B["Session B · KV B"] --> R
    R -->|"bind by req_id"| P["Shared Pipeline"]
    P --> U["Unbind"]
    U -.->|"next step"| R
    style A fill:#e8edfa,color:#24385d
    style B fill:#e8edfa,color:#24385d
    style R fill:#e4f3ed,color:#205440
    style P fill:#fff1d6,color:#795313
    class A,B,R,P request-flow
```

权重可以共享，历史属于请求。Runner 每次只绑定当前请求的 KV，退出计算后解除绑定。若中途取消 A，`Orchestrator.abort(A)` 清理 A 的待交付数据、阶段状态和 Processor 缓存，B 仍可从自己的历史继续。

## 10. 从 nano 到完整推理系统 {#evolution}

| 设计阶段 | 当前要解决的问题 | 增加的能力 | 如何判断它起作用了？ |
|---|---|---|---|
| V1 · 统一入口 | A 还在生成，B 怎样进入同一个引擎？ | Omni、AsyncOmni、后台循环和按请求分发的队列 | A、B 各自取回结果，取消 A 后 B 继续生成 |
| V2 · 在线服务 | 远程用户怎样逐块收到结果？ | API Server、流式响应、断开检测 | 客户端收到首块后可以断开，服务端回收该请求 |
| V3 · 执行隔离 | Talker 移到独立执行环境后，怎样保持调用接口稳定？ | StageWorker、执行命令与结果回传 | 替换执行方式后，阶段依赖、输出顺序约束和取消语义保持一致 |
实际接入进度见[路线图](./roadmap)。进一步阅读：[六类模型全景](./model_landscape_and_agent_native) · [核心接口](./interfaces) · [LingBot-World 接入实战](./LingBot-World-practice)
