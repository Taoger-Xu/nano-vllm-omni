---
description: LingBot-World 2.0 Causal Fast 的 Block-Causal Attention、DMD 采样、KV 写回、流式 VAE 与 vLLM-Omni 单阶段执行。
---

<script setup>
import LingBotFlow from './components/LingBotFlow.vue'
import ARDiffusionArchitecture from './components/ARDiffusionArchitecture.vue'
import WorldSequence from './components/WorldSequence.vue'
import WorldFigure from './components/WorldFigure.vue'
</script>

# LingBot-World 2.0：AR-Diffusion 与实时交互

LingBot-World 2.0 根据首帧、文本和相机轨迹连续生成视频。本文跟踪一个 **33 帧、3 个 Chunk** 的请求，从模型计算推导调度、缓存和交互接口，再对照 vLLM-Omni 与 nano 的实现边界。

## 1. 模型架构

### 模型选择：LingBot-World 2.0 Causal Fast

本次选用 **[LingBot-World 2.0 Causal Fast 14B](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers/tree/59cccf49f2d2dd27418ae7a04b82b10868d455c2)**，作为 nano 第五类模型（世界模型）的接入目标。

| 选择依据 | 能验证的推理能力 |
|---|---|
| Causal：按 Chunk 生成 | 当前 Chunk 只依赖已有历史与当前条件，可以在后续 Chunk 引入新的相机动作 |
| Fast：四步 DMD 采样 | 每个 Chunk 执行四次预测，仅提交一次历史 KV，单独测量写回成本 |
| 上游提供离线和实时两条路径 | 先用固定轨迹对齐数值，再用同一组动作验证运行时更新 |

本文对应 [vLLM-Omni `a252332` 的部署配置与模型说明](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/recipes/Robbyant/LingBot-World-2.0.md)，权重为 `robbyant/lingbot-world-v2-14b-causal-fast-diffusers`。以下参数限定于该版本的标准写回路径。

### 1.1 整体架构 {#chunk-loops}

**Chunk 间自回归，Chunk 内扩散。** 每个 Chunk 包含 3 个 Latent Frame。F0–F8 表示 Latent Frame 的时间索引。四次去噪保持索引不变，提交历史后才推进到下一个 Chunk。

<LingBotFlow kind="chunks" />

**模型数据流** · 橙色回路更新当前 Latent，绿色回路将历史 KV 传给下一个 Chunk。

<LingBotFlow kind="model" />

| 路径 | 注入位置 |
|---|---|
| 首帧 | Wan VAE 输出 16 通道，连同 4 通道掩码和 16 通道带噪 Latent 拼成 36 通道输入 |
| 相机 | 位姿与内参确定像素射线。原点 $o$ 和方向 $d$ 编码为六维 Plücker 特征 $(o \times d,d)$，用于每层的相机调制 |
| 文本 | UMT5 提供 4096 维文本特征，供交叉注意力读取 |
| 历史 | 每层自注意力读取之前已提交的视频 KV |

### 1.2 单层 Transformer Block

以 480 × 832 视频为例，VAE 压缩后的空间尺寸为 60 × 104。按 `1 × 2 × 2` 进行 Patch Embedding 后，每个 Chunk 有 $3\times30\times52=4680$ 个 Token，每个 Token 的隐藏维度为 $40\times128=5120$。

<LingBotFlow kind="block" />

时间步控制归一化后的缩放、偏移和残差门控。相机条件在自注意力残差之后注入，再由文本交叉注意力更新语义特征。图中结构依次执行 40 层。

[相机编码源码](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/camera.py) · [Transformer 实现](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/transformer.py)

### 1.3 Self-Attention：当前 Chunk 如何读取历史

生成 Chunk 1 时，查询来自当前 Chunk，键和值包含 Chunk 0 的历史与 Chunk 1 的临时特征。下图省略批次维，Q、K、V 按单头标注。

<LingBotFlow kind="attention" />

$$
Y_1 = \operatorname{Attention}(Q_1, [K_0; K_1], [V_0; V_1]).
$$

拼接只增加可查询的历史长度。输出仍对应当前 Chunk 的 4680 个位置。同一 Chunk 内的 Token 相互可见，不同 Chunk 之间遵循因果顺序。

<WorldFigure kind="mask" />

### 1.4 Cross-Attention 与相机调制

| 操作 | 当前视频提供 | 条件分支提供 |
|---|---|---|
| 自注意力 | Q、当前 K/V | 历史视频 K/V |
| 文本交叉注意力 | Q | 文本 K/V，Prompt 固定时可复用 |
| 相机调制 | 隐藏状态 $X$ | 逐位置缩放与偏移，$X'=(1+\gamma)\odot X+\beta$ |

## 2. 一个请求的旅程

### 2.1 AR-Diffusion 推理机制

请求指定首帧、Prompt、随机种子和 33 帧输出。外层循环推进 Chunk，内层循环更新当前 Latent。每个 Chunk 内的四次预测读取同一份已提交历史。

<LingBotFlow kind="ar" />

### 2.2 从提交到最后一帧

nano 计划在每个 Chunk 开始时锁定条件。Chunk 1 去噪期间收到右转指令，Chunk 2 才应用。前 2 个 Chunk 输出后保留请求，最后一个 Chunk 返回时释放状态。

<WorldSequence />

<div id="放大一块-四步去噪-五次前向，" style="scroll-margin-top: 100px"></div>
<div id="放大一块-四步去噪-五次前向" style="scroll-margin-top: 100px"></div>

### 2.3 每个 Chunk 为什么需要五次前向？ {#chunk-forward}

第四次预测计算的 KV 对应更新前的 Latent。调度器完成最后一次更新后，[LingBotDMDBlockRunner](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/dmd_block.py)用干净 Latent 再执行一次前向，只提交一次历史 KV。流式 VAE 同时保留自己的时序特征，供下一个 Chunk 解码。

### 单步演示 {#demo}

<WorldFigure kind="demo" />

| 执行范围 | Latent Frame索引 | 输出帧数 | DiT 前向次数 |
|---|---|---:|---:|
| Chunk 0 | 0–2 | 1 + 2 × 4 = 9 | 4 + 1 |
| Chunk 1 | 3–5 | 3 × 4 = 12 | 4 + 1 |
| Chunk 2 | 6–8 | 3 × 4 = 12 | 4 + 1 |
| 合计 | 0–8 | 33 | 15 |

因果 VAE 首次解码单独处理首帧，后续每个 Latent Frame 还原 4 帧。解码器跨 Chunk 保留时间卷积特征，避免每个 Chunk 都重复首帧初始化。演示只模拟执行顺序，未加载权重。

## 3. 推理框架需要解决的问题

**一次 Step 借用当前 Session 的 KV，一次 Chunk 提交一段历史，一个 Request 持有这段历史直到释放。** 这三个边界分别决定何时绑定、何时可读、何时回收。

### 3.1 谁负责调度、计算与存储？ {#m2-runtime}

<!--@include: ./LingBot-World-integration.md#runtime-roles-->

#### M2.1～M2.6 的组件依赖

```mermaid
flowchart TB
    S["CausalDiffusionStage"] -->|StepCommand| E["ARDiffusionEngine"]
    E -->|ARDiffusionExecutor| R["ARDiffusionModelRunner"]
    R -->|按 req_id 查找| SE["ARDiffusionSession"]
    R -->|调用| P["ARDiffusionPipelineProtocol"]
    SE -->|持有| M["model_state"]
    SE -.->|M2.6 分配| K["M2.4 · ARDiffusionKVState"]
    K -->|cache| C["M2.2 · VideoKVCache"]
    C -->|连续存储| D["M2.3 · DenseVideoKVCache"]
    D -->|形状与精度| SP["M2.1 · ARDiffusionKVCacheSpec"]
    K -.->|M2.5 · Step 内绑定| P
    style K fill:#fef3c7,color:#111
    style D fill:#dbeafe,color:#111
```

| 边界 | 谁做决定 | 完成后发生什么 |
|---|---|---|
| Step | Pipeline 更新 Latent，Runner 返回 `chunk_finished` | Stage 校验 Step 进度，未完成时继续调度 |
| Chunk | Pipeline 完成 Clean KV Commit 和 Decode | Stage 输出一个 Chunk，保留后续计算需要的 Session |
| Request | Stage 判断是否为最后一个 Chunk，或收到取消、异常 | Runner 清理 Session，释放模型状态与 KV |

**实现进度**：nano 已实现 M2.1～M2.5 的组件与接口。图中虚线表示 M2.6 需要在 Runner 中接通的路径。Clean Forward 和 Streaming Decode 属于待接入的 LingBot-World Pipeline。

### 3.2 M2.1 · KV 需要多少显存？ {#m2-spec}

`ARDiffusionKVCacheSpec` 描述每层 KV 的形状、精度与提交粒度。以 480 × 832、BF16、单卡完整权重为例：

```mermaid
flowchart TB
    R["480 × 832"] -->|VAE 空间压缩 8 倍| V["60 × 104"]
    V -->|Patch 2 × 2| T["30 × 52 = 1,560 Tokens / Frame"]
    T --> C["3 Latent Frames = 4,680 Tokens / Chunk"]
    L["40 Layers · 40 KV Heads · Head Dim 128"] --> B["K + V · BF16 · 800 KiB / Token"]
    B --> SIZE["3.57 GiB / Chunk"]
    C --> SIZE
    style SIZE fill:#fef3c7,color:#111
```

每个 Token 占用 `2 × 40 × 40 × 128 × 2 = 819,200` 字节。为 3 个 Chunk 预分配连续 KV 需要 **10.71 GiB**，另计模型权重、临时 Tensor、文本 KV 和 VAE 特征。

### 3.3 M2.2～M2.3 · 四次 Probe 如何共享同一段历史？ {#m2-commit}

`VideoKVCache` 规定读写语义，`DenseVideoKVCache` 用两块连续 Tensor 保存 K 和 V。每块 Tensor 的布局为 `[num_layers, capacity_tokens, num_kv_heads, head_dim]`。

假设 Chunk 0 已提交，正在计算 Chunk 1。四次 Probe 都读取前 4,680 个 Token，当前 Chunk 的临时 KV 只参与本次 Attention。

```mermaid
flowchart TB
    H["Chunk 0 · committed_tokens = 4,680"] -->|read 每层历史| P["Chunk 1 · Probe × 4"]
    P --> CL["Clean Latent"]
    CL --> F["Clean Forward · begin_chunk"]
    F --> W["write_layer · 暂存到 Token 区间 4,680 至 9,359"]
    W --> Q{"40 层全部写入成功？"}
    Q -->|是| C["commit_chunk"]
    Q -->|中途失败| D["discard_chunk"]
    C --> A["可读历史 9,360 Tokens"]
    D --> B["可读历史仍为 4,680 Tokens"]
    style H fill:#dbeafe,color:#111
    style C fill:#dcfce7,color:#111
    style D fill:#fee2e2,color:#111
```

**Pipeline 决定何时写，Cache 决定何时可见。** `read(layer_idx)` 只返回该层的已提交前缀。即使第 20 层写入失败，前 19 层的 Pending KV 也不会进入历史。丢弃 Pending 后，执行失败的 Session 仍需清理。

### 3.4 M2.4～M2.5 · 共享 Pipeline 如何隔离 Request？ {#m2-binding}

Runner 按 `req_id` 查找 `ARDiffusionSession`。Session 保存跨 Step 的状态，Pipeline 只在执行当前 Step 时持有对应的 KV 引用。

```mermaid
flowchart TB
    SE["ARDiffusionSession"] --> MS["model_state"]
    SE --> KV["kv_state"]
    SE --> EP["expected_position"]
    MS --> M["Latent · Timestep · Camera"]
    KV --> K["ARDiffusionKVState"]
    EP --> E["校验 Chunk 与 Step 顺序"]
    K --> C["Session 独立的 Cache"]
    C --> T["committed_tokens"]
    T --> F["committed_frames"]
    F --> CH["committed_chunks"]
    style KV fill:#fef3c7,color:#111
```

| 跨 Chunk 状态 | 保存位置 | 更新时机 |
|---|---|---|
| Self-Attention KV | Session 的 KVState | Clean Forward 完整提交后 |
| Cross-Attention KV（可选） | 模型状态 | 首次投影或文本条件变化时 |
| Streaming VAE 特征 | 模型状态 | 每次时序解码后 |

当历史有 9,360 个 Token 时，KVState 推导出 6 个 Latent Frame、2 个已提交 Chunk。Stage 可以继续推进下一次 Probe，直到下一次 Commit，历史长度保持不变。

`ARDiffusionKVCapability` 让 Pipeline 声明 Spec 和绑定入口。默认的 `bind_ar_diffusion_state` 校验 Session ID、拒绝重复绑定，并在正常返回或异常退出时清空临时引用。共享 Pipeline 当前只支持同步绑定。

### 3.5 M2.6 · Runner 如何接通 KV 生命周期？ {#m2-runner}

以下是 [Runner 集成](./LingBot-World-integration#runner) 的目标时序。只对实现 KVCapability 的 Pipeline 启用这条路径。

```mermaid
sequenceDiagram
    participant S as Stage
    participant R as Runner
    participant P as Pipeline
    participant K as Session KV
    S->>R: initialize_request
    R->>P: initialize_state / 查询 Spec
    R->>K: 分配 Dense Cache，保存 KVState
    loop 每个 Step
        S->>R: StepCommand
        R->>P: 绑定当前 Session 的 KVState
        P->>K: 读取已提交的历史
        P->>P: Probe + Scheduler
        opt Chunk 末步
            P->>K: Clean Forward + Commit
            P->>P: Streaming Decode
        end
        R->>P: 解除绑定
        R-->>S: StepResult
    end
    S->>R: release_request
    R->>P: close_session
    R->>K: release
```

- **正常完成**：每个 Step 退出时解绑。最后一个 Chunk 完成后释放 Cache。
- **取消或异常**：清理已分配的资源。即使 `close_session` 抛出异常，也要释放 Cache。
- **验收目标**：3 个 Chunk 共 12 次调度、12 次 Probe、3 次 Clean Forward、3 次 Commit。历史长度依次为 `0 → 4,680 → 9,360 → 14,040`。

### 3.6 动作在去噪过程中到达怎么办？

同一个 Chunk 的预测和最终写回应使用一致的相机条件。框架需要区分“收到事件”和“应用事件”。选择不同到达时机，观察首个受影响的帧。

<WorldFigure kind="control" />

速度指令通常保留最新值，位姿增量需要按顺序合成。即使生成速度达到 24 FPS，每个后续 Chunk 仍覆盖 500 ms 的播放时间。等待 Chunk 边界和播放器缓冲都可能增加动作响应延迟。

### 3.7 长请求怎样控制显存？

当前 Dense Cache 容量固定，空间不足时拒绝开启下一个 Chunk。以下是后续扩展方案。

**窗口决定哪些历史可见，页表决定它们存在哪里。** Attention Sink 固定保留早期位置，滑动窗口保留近期位置。实际窗口大小和相机历史检索策略取决于模型配置。

<WorldFigure kind="pages" />

对单请求、单分支、各层布局相同的自注意力，设层数为 $L$，可见历史为 $F$ 个 Latent Frame，每帧 $P$ 个 Token，每层有 $H$ 个 KV 头，每头维度 $D$，每个元素占 $b$ 字节。历史 KV 的有效数据量为

$$
M_{KV} = 2 L F P H D b.
$$

系数 2 来自 K 和 V。分辨率增大时，每帧的 Patch 数 $P$ 增加。延长历史时，$F$ 增加。分页能减少按最大长度预留的浪费，无法降低这些有效数据本身的大小。

显存预算还要另计临时空间、文本 KV、相机历史、VAE 特征与物理页取整开销。排查显存增长时，应分别记录已生成的总帧数和仍驻留在缓存中的帧数。

## 4. 工程与抽象 {#architecture}

### 4.1 从 User Request 到 Video Chunk {#nano-runtime}

下图展示 M2.6 与模型适配完成后的目标架构。

<LingBotFlow kind="runtime" />

- **调度** · `LingBotWorldEngine` 装配模型并提交请求。Orchestrator 推进 Stage，Stage 维护 Chunk 编号和去噪进度。
- **执行** · `ARDiffusionEngine` 通过 [Executor 契约](./LingBot-World-integration#executor) 调用后端。单卡首版可由 Runner 直接承担 LocalExecutor 的职责。`ARDiffusionModelRunner` 根据 `ARDiffusionKVCacheSpec` 分配缓存。每次执行只绑定当前请求的 `ARDiffusionKVState`。解绑后历史仍保留，结束、取消或失败时才释放。
- **计算** · `LingBotDMDBlockRunner` 调用 Transformer 与 Scheduler，完成采样和 Clean KV Commit。`WanStreamingDecoder` 保留时序状态并输出 Video Chunk。

### 4.2 Pipeline 的复用边界

<ARDiffusionArchitecture />

图中蓝色的 `ARDiffusionPipelineProtocol` 是 Python 类型契约。运行时，Runner 直接调用具体 Pipeline，没有额外一次网络计算或消息转发。虚线只描述接口与实现的关系，Vidu S3 与 DreamZero 是后续验证接口通用性的候选。

| 抽象 | 解决的问题 | 以 Chunk 1 为例 |
|---|---|---|
| `Orchestrator` | 哪个请求可以推进，输出交给谁 | 路由动作，转发未结束的视频输出 |
| `CausalDiffusionStage` | 该继续去噪、交付一个 Chunk 还是结束请求 | 第四次更新后触发写回和解码 |
| `CausalDiffusionRequestState` | 两次调度之间保留什么进度 | `chunk_idx=1`，`step_in_chunk=2` 表示 Chunk 1 已完成两步 |
| `VideoKVCache` | 哪些历史能被后续计算读取 | 四次预测都读取 Chunk 0 的 KV |
| `LingBotWorldPipeline` | 模型怎样计算 | 把位姿转为射线特征，执行 DMD 采样并解码 |

### 4.3 为什么单个 forward 不够？

仓库现有的 [DiffusionTransformerProtocol](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/diffusion_stage.py) 约定一次主干前向。普通扩散请求完成整轮去噪后就能结束。视频世界模型每轮完成后还要提交历史、输出部分结果，并继续处理下一个 Chunk。

如果把这些步骤直接放进通用 Stage，Stage 就必须理解相机投影、DMD 更新公式和 Wan VAE 的卷积缓存。将它们留在 Pipeline，Runner 通过以下六个方法推进模型。

| nano 拟议方法 | 调用边界 | LingBot-World 的实现职责 |
|---|---|---|
| `prepare_encode` | 一个请求一次 | 编码文本和图像，准备 Chunk 0 |
| `prepare_next_chunk` | 每个后续 Chunk 一次 | 读取最新相机条件，选取当前噪声切片 |
| `denoise_step` | 每次预测 | 调用 DiT，读取已提交历史 |
| `step_scheduler` | 每次预测后 | 更新 Latent，递增 Chunk 内进度 |
| `post_decode` | 当前 Chunk 去噪完成 | 提交干净 KV，推进流式 VAE 并返回视频 |
| `close_session` | 结束、取消或异常 | 清理模型侧状态，Runner 回收缓存资源 |

以 Chunk 1 的第二次预测为例，Stage 从请求状态读到 `chunk_idx=1`、`step_in_chunk=1`，将请求交给 Runner。Runner 绑定 KV 后调用 `pipeline.denoise_step(state)`。具体 Pipeline 取出相机条件、当前 Latent 和已提交 KV，完成一次 DiT 前向。随后 `step_scheduler` 把 Chunk 内进度推进到 2。此时没有视频输出，也不增加持久历史长度。

## 5. vLLM-Omni 的特性

### 单 Stage 与分步执行

[拓扑配置](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/model_executor/models/lingbot_world/pipeline.py)仅声明 `stage_id=0`。[模型 Pipeline](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/pipeline.py) 将生成拆成准备、预测、更新、解码等操作。

<WorldFigure kind="stage" />

LingBot-World 的自回归单位是 Chunk。扩散路径已经负责下一个 Chunk 的生成，因此拓扑中没有额外的语言模型 ARStage。Orchestrator 路由请求，`ARDiffusionEngine` 选择执行后端，`ARDiffusionModelRunner` 绑定会话缓存，`LingBotWorldCausalDMDPipeline` 完成模型计算。

### 分页 KV 与状态绑定

模型通过 `ARDiffusionKVCacheSpec` 声明层数、KV 头数、每帧 Token 数、提交粒度、窗口和临时空间需求。Runner 管理物理页，只在执行期间向 Pipeline 绑定 KV 视图。[缓存契约](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/docs/design/ar_diffusion_pipeline_capability.md) · [分页后端](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/docs/design/feature/ar_diffusion_kv_backends.md)

### 离线回放与实时控制

| 模式 | 请求边界 | 控制输入 |
|---|---|---|
| LingBot 离线回放 | 一次请求生成整段视频 | `poses.npy [F,4,4]` 和 `intrinsics.npy [F,4]` |
| LingBot 实时 Stepwise | 一个长请求，多次输出 | `WS /v1/realtime/video` 接收 `session.interaction` |
| 上游通用 Tick | 每个 Chunk 一次请求，跨请求保留 Session | 通过独立 `session_id` 关联历史 |

实时路径由客户端将按键转换成 SE(3) 平移和旋转。LingBot v2 使用请求 ID 关联相机、KV 和 VAE 状态，生命周期随请求结束。[实时会话说明](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/docs/design/feature/realtime_ar_diffusion.md)

LingBot-World v2 的实时路径使用 Stepwise。表中的 Tick 是上游为其他模型提供的跨请求模式。排查控制问题时，先用固定轨迹检查按 Chunk 输出，再通过实时接口向同一请求注入动作。

::: details 查看上游 session.interaction 控制消息
下面是上游实时协议中的速度控制示例。客户端将按键转换为平移向量和旋转四元数。此处沿正 Z 方向移动，旋转保持不变。

```json
{
  "type": "session.interaction",
  "interaction": {
    "event_id": "forward-1",
    "event": {
      "multi_modal_data": {
        "camera": {
          "mode": "velocity",
          "data": {
            "translation": [0.0, 0.0, 0.05],
            "rotation": [0.0, 0.0, 0.0, 1.0]
          }
        }
      }
    }
  }
}
```
:::

### 上游源码阅读顺序

| 入口 | 建议跟踪的对象 |
|---|---|
| [部署 YAML](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/deploy/lingbot_world_v2_stepwise.yaml) → [Stage 配置](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/model_executor/models/lingbot_world/pipeline.py) | 单阶段拓扑和执行参数 |
| [Pipeline](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/pipeline.py) → [DMD Block](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/dmd_block.py) | 一次预测、一次更新和一次 KV 提交 |
| [动作解析](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/actions.py) → [相机编码](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/camera.py) | 控制事件到射线特征的转换 |
| [Runner 契约](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/docs/design/ar_diffusion_pipeline_capability.md) → [KV 后端](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/docs/design/feature/ar_diffusion_kv_backends.md) | 请求绑定、缓存所有权和异常释放 |

## 6. nano 的特性与接入计划

仓库已具备逐步调度、部分输出和取消接口。LingBot-World 尚处于接入设计阶段，首版目标为单卡、单活跃请求、连续 KV 和同步 Python 控制。

| vLLM-Omni 的实际组件 | nano 如何保留这项能力 |
|---|---|
| `ARDiffusionEngine` 与 `ARDiffusionModelRunner` | 保留轻量 Engine 选择后端，Runner 管理执行和 KV |
| `SupportsARDiffusionPipeline` 与分步执行接口 | 提取执行方法到拟议 Protocol，缓存规格和绑定另行处理 |
| `LingBotWorldCausalDMDPipeline` | 用模型包实现条件编码、DMD 和流式解码 |
| `close_ar_diffusion_session` | 由 nano 的 `close_session` 统一触发模型清理 |

上游组件和 nano 类型并非逐个对应。尤其要区分图中的**通用执行层**与模型内部的多个神经网络模块。只有需要独立调度和传输中间结果时，才考虑把 VAE 拆到单独的 GenStage。

### 复用现有接口，按 Chunk 调度

现有 `DiffusionStage.step()` 在整轮去噪结束后设置 `finished=True`。世界模型需要区分两个事件：**Chunk 完成时返回视频，请求完成时才释放全部状态**。现有 `OmniOutput` 已经携带 `video`、`fps`、`chunk_idx` 和 `finished`，输出格式可以沿用。

`BaseStage.update_request()` 为运行中更新预留了入口。还需要把用户的控制事件送到活跃请求，并实现模型侧的条件更新。

```python
# nano 调度伪代码，省略初始化、取消和异常清理
if state.step_in_chunk == 0:
    apply_pending_updates(state)

# Runner 绑定当前请求的 KV，并通过 Pipeline 完成一次预测与更新
result = engine.execute_step(make_command(state))
if not result.chunk_finished:
    return []

return emit_and_advance(state, result.video)
```

`emit_and_advance` 先用当前 Chunk 编号构造输出。还有下一个 Chunk 时，保留请求和 KV，递增 Chunk 编号并将去噪计数归零。最后一个 Chunk、异常和取消路径都必须释放资源。

包含 3 个 Chunk 的请求共调用 **12 次 Stage.step()、15 次 DiT 前向、3 次 VAE 解码**。三次输出依次包含 9、12、12 帧，只有第三次标记 `finished=True`。这是最小 CPU 回归测试可以直接核对的执行记录。

### 对齐实验

| 实验 | 验收条件 |
|---|---|
| CPU 迷你权重，连续 3 个 Chunk | 3 秒内输出 9、12、12 帧，历史提交 3 次，取消后无残留 |
| 固定首帧与噪声，仅改变 Chunk 2 动作 | 前 2 个 Chunk 保持一致，Chunk 2 使用新相机条件 |
| 连续 KV 与分页 KV | 相同位置、因果掩码、历史选择下逐个 Chunk 比较数值 |
| 离线与流式回放同一轨迹 | 保持初始噪声和重加噪采样顺序一致，比较拼接帧与整段解码结果 |

### 单卡性能预算

用 `trace_summary()` 检查 Stage 步数和耗时。另记录首个 Chunk 的输出延迟（TTFC）、P95 Chunk 延迟、峰值显存与动作到画面延迟。以 24 FPS 播放时，后续每个 Chunk 12 帧，平均交付间隔需控制在 **500 ms 以内**。动作延迟还包含等待生效和播放缓冲。

14B 参数按 BF16 粗估仅权重约 26 GiB，未计入文本编码器、VAE、KV 和临时张量。单卡验证应先测峰值显存，再确定分辨率和历史长度。

### 如何定位差异

- **Chunk 0 就不一致**：先核对首帧预处理、相机坐标系和初始噪声。上游有限长度请求先生成完整初始噪声再逐个 Chunk 切片，重加噪也使用同一个生成器。仅固定 Seed 不能保证两条路径的随机数顺序相同。
- **从 Chunk 1 开始偏离**：逐层比较第一次提交的 KV、时间偏移和下一个 Chunk 的相机条件。若 Latent 一致但像素在接缝处异常，再检查 VAE 解码状态。
- **超过窗口后才偏离**：记录每个逻辑位置对应的物理页，检查固定保留位置、最近窗口和相机历史选择。

下一步阅读 [接入设计与验收计划](./LingBot-World-integration)，核对 36 通道输入、每个 Chunk 4680 个 Token 的推导、显存估算器及 M1–M5 验收标准。
