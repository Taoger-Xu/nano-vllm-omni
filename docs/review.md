---
pageClass: model-guide
description: 用 Qwen2.5-Omni、LingBot-Video 和 LingBot-World 追踪一套 Stage 契约如何支持不同拓扑、执行步长和输出节奏。
---

# vLLM-Omni 如何用同一套抽象支持六类模型？

Qwen2.5-Omni 可以先返回文字，再连续输出语音。LingBot-World 要做多次去噪才返回一个视频 Chunk。**编排器只需要知道把请求交给谁、什么时候有输出、输出交给谁。一次计算推进多少，由具体 Stage 决定。**

## 1. 六类模型，三种执行类型 {#overview}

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

| 类别 | 模型示例 | 如何安排计算 | nano 当前状态 |
|---|---|---|---|
| 01 全模态语音 | [Qwen2.5-Omni](./Qwen2.5-Omni-3B-practice) | 两个 AR Stage 分别生成文本和 Codec Token，GenStage 解码音频 | 真权重已跑通 |
| 02 图像扩散 | FLUX.2-klein-4B | 复用 `DiffusionStage`，由模型适配层处理 Latent Packing 和位置编码 | 模型适配待实现 |
| 03 视频扩散 | LingBot-Video | 一个 DiffusionStage 更新带时间轴的视频 Latent | 已有拓扑和 DiT 测试 |
| 04 统一理解与生成 | BAGEL-7B-MoT | ARStage 生成上下文 KV，DiffusionStage 复用 KV 去噪 | 规划中 |
| 05 AR-Diffusion | [LingBot-World](./LingBot-World)、[Vidu-S3](./Vidu-S3/model) | 在单个扩散 Stage 内保留历史，逐 Chunk 输出 | 通用运行时已验证，模型接入程度不同 |
| 06 VLA | [π0.5](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/deploy/pi05.yaml) | 上游用单个 Diffusion Stage 完成视觉语言编码和动作去噪 | 尚需动作输入输出契约 |

## 2. 从上游到 nano，哪些接口保持稳定？ {#abstractions}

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

## 3. 同一个 step()，里面做什么？ {#step}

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

## 4. Qwen2.5-Omni · 为什么文字能同时交给用户和 Talker？ {#qwen}

输入一张猫的照片，用户问“它在做什么？” Thinker 生成“它在睡觉”，Talker 还需要 Thinker 的隐藏状态来生成语音。

```mermaid
flowchart TB
    R["图片 + 问题 · req_id=A"] --> S0["Stage 0 · Thinker<br/>ARStage"]
    S0 -->|"文本 Token"| T["OmniOutput · text"]
    S0 -->|"Hidden States"| P1["Thinker → Talker Processor<br/>投影并拼接 Codec BOS"]
    P1 --> Q1["Connector · 0 → 1"]
    Q1 --> S1["Stage 1 · Talker<br/>ARStage"]
    S1 -->|"Codec Token"| P2["Talker → Token2Wav Processor<br/>过滤边界标记并分组"]
    P2 --> Q2["Connector · 1 → 2"]
    Q2 --> S2["Stage 2 · Token2Wav<br/>GenStage"]
    S2 --> W["OmniOutput · audio"]
    class S0,S1,S2 focus
    class T,W history
```

[上游 Qwen 拓扑](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/model_executor/models/qwen2_5_omni/pipeline.py)与 nano 的 `models/qwen2_5_omni/pipeline.py` 具有相同的两条输出路径。

| Stage | input_sources | final_output | 返回给用户 | 传给下游 |
|---|---|---|---|---|
| Thinker | `()` | True | 文本 | Talker 输入 |
| Talker | `(0,)` | False | — | Codec Token |
| Token2Wav | `(1,)` | True | 音频 | — |

### 结果能否返回、是否结束，是两个判断

- **`final_output`** 属于 Stage 配置。Thinker 即使还有下游，也可以直接返回文本。
- **`finished`** 属于本次 StageOutput。Thinker 已完成时，Talker 和 Token2Wav 仍可能有工作。

### Processor 和 Connector 各做什么？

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

## 5. LingBot · 为什么单个 Stage 也能流式输出？ {#lingbot}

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

### 33 帧示例 · 12 次调度，3 次输出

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

### 谁负责在下一步恢复现场？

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

## 6. 换模型时，哪些逻辑必须留在模型侧？ {#boundary}

即使都生成视频，KV 的写回时机也可能不同。让 Stage 依赖“当前 Chunk 是否完成”这个结果，就能把具体采样算法留给 Pipeline。

| 模型 | 一次计算复用的上下文 | 模型自己的更新规则 |
|---|---|---|
| [LingBot-World](./LingBot-World-model#chunk-forward) | 已提交的视频 KV | 标准路径做 4 次 Probe，再用 Clean Latent 写回 |
| [Vidu-S3 Editing Mini](./Vidu-S3/model#sampling) | 静态参考图与文本 KV、当前 Source KV、历史 Target KV | 两次 Euler 更新，保留第二次前向的 Target KV |
| [π0.5](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/recipes/lerobot/Pi05.md) | 一次观测得到的 Prefix KV | Action Expert 多次去噪，返回连续动作序列 |

**Step 的粒度也要对齐。** 上游 [Vidu-S3 的 denoise_step](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L1290-L1311) 一次处理整个窗口。nano 的 LingBot 路径按单次 Probe 调度。接入 Vidu-S3 时，若沿用整窗调用，Stage 每个 Chunk 的调度步数就应设为 1，内部仍执行两次 Euler 更新。

## 7. 在 nano 中如何接入下一种模型？ {#checklist}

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

读代码时，可以从这三个入口跟踪同一条请求。

| 入口 | 关注点 |
|---|---|
| `nano_vllm_omni/orchestrator.py` | `submit` 找入口，`step` 按 Stage ID 从大到小轮询，`_deliver_incoming` 区分首次与增量输入 |
| `nano_vllm_omni/models/qwen2_5_omni/processor.py` | 隐藏状态怎样变成 Talker 输入，Codec Token 怎样按 Chunk 交付 |
| `tests/test_ar_diffusion_integration.py` | 跟踪第 4、8、12 次调度，检查输出与历史长度，确认结束后 Session 已回收 |

[六类模型全景](./model_landscape_and_agent_native) · [核心接口](./interfaces) · [LingBot-World 接入实战](./LingBot-World-practice)
