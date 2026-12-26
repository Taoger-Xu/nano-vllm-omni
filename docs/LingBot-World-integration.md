---
description: LingBot-World 2.0 Causal Fast 14B 的张量契约、单阶段 AR-Diffusion 调度、视频 KV 显存估算与 nano 接入验收计划。
---

<script setup>
import LingBotJourney from './components/LingBotJourney.vue'
import LingBotFlow from './components/LingBotFlow.vue'
import LingBotBudget from './components/LingBotBudget.vue'
</script>

# LingBot-World 2.0 接入设计与验收计划

**设计目标**　LingBot-World 2.0 Causal Fast 14B 在单个请求内连续生成多个 Chunk。每个 Chunk 包含 3 个 Latent Frame，经过 4 步 DMD 采样、1 次 Clean KV Commit 和 1 次流式解码。

[模型原理](./LingBot-World) · nano 方案处于设计阶段，首版以单卡、单活跃请求和 Dense KV 为基线。

[总图](#architecture) · [内部状态机](#state-machine) · [执行后端](#executor) · [Runner](#runner) · [KV 管理](#cache) · [模型适配](#pipeline) · [33 帧请求时序](#journey)

## 1. 参考版本与执行边界

| 基线 | 固定版本 | 用途 |
|---|---|---|
| 官方权重 | [robbyant/lingbot-world-v2-14b-causal-fast-diffusers · 59cccf4](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers/blob/59cccf49f2d2dd27418ae7a04b82b10868d455c2/transformer/config.json) | 读取主干参数、Chunk 和窗口配置 |
| vLLM-Omni | [Recipe · a252332](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/recipes/Robbyant/LingBot-World-2.0.md) | 对齐四步 DMD、完整干净 KV 写回和流式解码 |
| 原始模型 | [LingBot-World v2](https://github.com/Robbyant/lingbot-world-v2) | 核对相机轨迹和参考推理 |

[上游拓扑](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/model_executor/models/lingbot_world/pipeline.py)采用单个 Diffusion Stage。nano 的 CausalDiffusionStage 在 Chunk 内调度去噪，在 Chunk 间保留历史 KV 和 VAE 状态。

## 2. 目标架构：六层职责 {#architecture}

<LingBotFlow kind="runtime" />

| 层次 | 组件 | 职责 |
|---|---|---|
| 用户接口 | LingBotWorldEngine | 装配模型，接收请求与相机控制，返回视频 |
| 编排与调度 | Orchestrator、CausalDiffusionStage | 路由请求，推进采样，判定请求结束 |
| 执行后端 | ARDiffusionEngine、Executor | 选择设备与执行方式，分发命令 |
| 模型运行 | ARDiffusionModelRunner | 管理 Session，绑定当前请求的 KV |
| 缓存管理 | KVCacheSpec、KVState、VideoKVCache | 定义容量、可见历史和物理存储 |
| 模型算法 | Pipeline、BlockRunner、DiT、VAE | 编码条件、采样、写回与解码 |

## 3. 用户入口与 Stage 编排

### LingBotWorldEngine：装配与用户 API

<LingBotFlow kind="entry" />

| 操作 | 语义 |
|---|---|
| generate | 按固定相机轨迹生成并拼接全部 Chunk |
| stream | 每完成一个 Chunk 就返回一次视频 |
| update_camera | 更新下一个尚未开始的 Chunk 的相机条件 |
| abort | 终止请求并回收 Session |

### Orchestrator 的路由边界

<LingBotFlow kind="topology" />

Orchestrator 按请求 ID 将控制事件路由到活跃 Stage。Stage 暂存事件，Camera Processor 将相机位姿和内参转换为模型条件。

[上游实时会话](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/docs/design/feature/realtime_ar_diffusion.md) 通过 WebSocket 接收 SE(3) 控制。nano 首版采用进程内事件。

## 4. CausalDiffusionStage 与请求状态

### 4.1 调度粒度

| 粒度 | 完成条件 | 结果 |
|---|---|---|
| Step | DiT 完成一次预测，DMD 更新 Latent | 前三步保留中间 Latent，第四步进入提交阶段 |
| Chunk | Clean KV 已提交，VAE 已解码 | 输出一次视频，判断是否继续 |
| Request | 最后一个 Chunk 已输出，或请求被取消、执行失败 | 释放 Session |

### 4.2 内部状态机 {#state-machine}

**Chunk 完成后，Stage 根据剩余 Chunk 数选择下一状态。** 继续生成时保留历史 KV、相机位姿、随机数生成器和 VAE 时间卷积状态，仅重置当前 Chunk 的采样进度。

<LingBotFlow kind="lifecycle" />

```text
每次调度：
    若收到取消事件 → 终止请求并释放 Session
    若当前 Chunk 尚未开始 → 锁定相机条件，准备初始 Latent
    执行一次 DiT 预测和 DMD 更新
    若仍有去噪步骤 → 保留 Latent，等待下次调度

    用 Clean Latent 提交历史 KV
    流式解码并输出当前 Chunk
    若仍有 Chunk → 推进 Chunk 序号，重置采样进度，转入 Preparing
    否则 → 标记请求完成，释放 Session
```

**控制边界**　Preparing 消费待处理事件。速度取最新值，位姿增量按到达顺序合成。去噪期间到达的事件留给下一个 Chunk。

**失败边界**　任一阶段失败均终止请求。提交中断时丢弃未提交的 KV。提交后解码失败时直接释放 Session，避免重复写回。

### 4.3 状态归属

<LingBotFlow kind="states" />

Stage 保存调度进度，Runner 管理请求的 KV，Pipeline 维护模型条件与中间张量。三类状态通过请求 ID 关联。

## 5. ARDiffusionEngine 与 Executor {#executor}

### 模型入口与执行后端

<LingBotFlow kind="backend" />

| 组件 | 调用者 | 创建和管理的对象 |
|---|---|---|
| `LingBotWorldEngine` | 用户 | 模型配置、请求、Pipeline 装配、Orchestrator |
| `ARDiffusionEngine` | CausalDiffusionStage | 执行后端选择、初始化、调用与关闭 |

[上游 ARDiffusionEngine](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/experimental/ar_diffusion/engine.py) 指定 Runner，[DiffusionEngine](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/diffusion_engine.py) 初始化 Executor。nano 将后端选择集中在 ARDiffusionEngine，Stage 的调度规则与设备数量解耦。

### Executor 的执行边界

<LingBotFlow kind="ranks" />

Executor 统一处理请求初始化、单步执行和资源回收。多卡模式下，各 Rank 按相同顺序执行命令，独立持有本地权重和 KV。任一 Rank 失败时，Executor 协调所有 Rank 退出。

| 模式 | 执行层变化 | 计算层变化 |
|---|---|---|
| 单卡 | 一个本地 Runner | 完整模型与 Dense KV |
| TP | 多 Rank 同步推进 | Linear、Attention Head 和 FFN 分片，按实际布局分配 KV |
| Ulysses SP | 建立 SP 通信组 | 按 Token 分片，Attention 前后执行 All-to-All |

## 6. ARDiffusionModelRunner：运行时绑定 {#runner}

### Stage、Runner、Pipeline 与 Cache 的职责

<!-- #region runtime-roles -->
```mermaid
flowchart TB
    subgraph Stage["Stage · 调度"]
        direction TB
        A["Waiting Queue"]
        B["Chunk Progress"]
        C["Step Progress"]
        D["Streaming Output"]
    end

    subgraph Runner["Runner · 资源管理"]
        direction TB
        E["Session Table"]
        F["KV Allocation"]
        G["Runtime Binding"]
        H["KV Release"]
    end

    subgraph Pipeline["Pipeline · 模型计算"]
        direction TB
        I["Condition Encoding"]
        J["DMD Sampling"]
        K["Clean Forward"]
        L["Streaming Decode"]
    end

    subgraph Cache["Cache · 存储管理"]
        direction TB
        M["Tensor Storage"]
        N["History Read"]
        O["Pending Write"]
        P["Commit / Discard"]
    end

    Stage --> Runner
    Runner --> Pipeline
    Runner --> Cache
    Pipeline --> Cache

    style A fill:#dcfce7,color:#111
    style B fill:#dcfce7,color:#111
    style C fill:#dcfce7,color:#111
    style D fill:#dcfce7,color:#111
    style E fill:#dcfce7,color:#111
    style F fill:#fef3c7,color:#111
    style G fill:#fef3c7,color:#111
    style H fill:#fef3c7,color:#111
    style M fill:#dcfce7,color:#111
    style N fill:#dcfce7,color:#111
    style O fill:#dcfce7,color:#111
    style P fill:#dcfce7,color:#111
```

**图例**　绿色表示已实现，黄色表示 M2.6 待接入 Runner 的 KV 操作，默认色表示待实现的 LingBot-World 模型计算。
<!-- #endregion runtime-roles -->

Runner 为 Session 分配和释放 KV Cache。Pipeline 在 Clean Forward 中逐层写入 KV，所有 Layer 写入成功后才提交整个 Chunk。

### 单次 Step 的执行与绑定

<LingBotFlow kind="runner" />

Runner 按请求 ID 选择 Session，校验当前 Chunk 和采样进度，再将 KV 绑定到 Pipeline。

```text
请求开始 → 按模型规格分配 KV，初始化模型状态
单步执行 → 绑定请求 KV → 执行 Pipeline → 解除绑定
请求结束 → 释放 KV 和模型状态
```

**解除绑定只结束本次访问。** 同一请求下次调度仍可读取已提交的历史。[上游能力契约](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/docs/design/ar_diffusion_pipeline_capability.md)

## 7. KV 规格、运行状态与物理存储 {#cache}

### ARDiffusionKVCacheSpec：本地缓存规格

<LingBotFlow kind="spec-fields" />

每个 Rank 按本地 KV Head 数计算存储需求。下表按 18 个 Latent Frame 的历史容量估算。

| 480 × 832，BF16 | 单卡 | TP2 每个 Rank（按 KV Head 均分） |
|---|---:|---:|
| 层数 / Head Dim | 40 / 128 | 40 / 128 |
| KV Heads | 40 | 20 |
| 每帧 Token / 每 Chunk 帧数 | 1560 / 3 | 1560 / 3 |
| Sink / 近期窗口 | 9 / 9 | 9 / 9 |
| 历史 Token 容量 | 28080 | 28080 |
| 历史 KV 理论容量 | 21.42 GiB | 10.71 GiB |

TP2 一列仅说明分片后的本地几何。SP 的缓存布局取决于 Attention Backend，不能直接将单卡容量除以 SP Size。

<LingBotFlow kind="spec" />

### ARDiffusionKVState：请求级缓存状态

<LingBotFlow kind="session-state" />

例如，Chunk 0 已提交，Chunk 1 即将执行第三次 Probe。此时 `expected_position = (1, 2)`，`kv_state` 中的历史仍为 1 个 Chunk、3 个 Latent Frame，共 4680 个 Token。

<LingBotFlow kind="sessions" />

累计提交帧数决定后续 Chunk 的时间位置。窗口滚动只改变驻留帧集合，累计进度持续递增。

### DenseVideoKVCache 与 PagedVideoKVCache

Dense KV 的 K、V 分别采用 `[Layers, Capacity Tokens, KV Heads, Head Dim]` 布局。每层写入完成后更新 `_written_layers`，全部 Layer 写完后统一推进 `_committed_tokens`。

<LingBotFlow kind="dense-kv" />

Paged KV 通过页表把逻辑 Token 位置映射到物理页。两种布局应提供相同的可见历史。

<LingBotFlow kind="pages" />

### 历史如何更新

| 状态 | 读写约束 |
|---|---|
| 已提交的自注意力 KV | 四次预测读取同一份可见历史。所有层写回成功后统一推进逻辑长度 |
| 当前 Chunk 临时 KV | 每次预测可覆盖，禁止追加到持久历史 |
| 文本交叉注意力 KV | 固定 Prompt 可复用，文本改变时失效 |
| 相机历史 | 模型侧维护位姿和检索所需特征，单独核算显存 |
| VAE 编码和解码状态 | 各自跨 Chunk 维护时间卷积特征，结束、异常或取消时清理 |

[上游窗口](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/pipeline.py) 共容纳 18 个 Latent Frame。前 9 帧固定为 Sink，另外 9 帧保留最近历史。例如提交 Chunk 0–6 后，窗口保留 Chunk 0–2 和 4–6，淘汰 Chunk 3。

### 估算单请求显存

对单分支、未分片的 BF16 自注意力缓存，每个历史帧需要存储 40 层 K 和 V，每层有 1560 个 Token、40 个头，每头 128 个元素。每个元素占 2 字节。

$$
M_{KV}(F)=\frac{2\times40\times F\times1560\times40\times128\times2}{2^{30}}\ \mathrm{GiB}
$$

<LingBotBudget />

满窗口历史 KV 约 21.42 GiB，14B 主干权重约 26.08 GiB。合计 **47.50 GiB**，尚未计入临时 KV、文本编码器、相机历史、VAE、激活和分页取整。

| 可用设备 | 建议验证内容 |
|---|---|
| CPU | 迷你模型、状态机、异常清理 |
| L4 24 GB、RTX 5090 32 GB | 模块验证，评估卸载、量化和缩小计算规模 |
| 80 GB 级 GPU | 优先尝试完整 BF16 对齐，记录分阶段显存峰值 |

## 8. 两个 Protocol 与模型适配 {#pipeline}

<LingBotFlow kind="protocols" />

| 契约 | 调用者 | 变化来源 |
|---|---|---|
| `ARDiffusionExecutor` | ARDiffusionEngine | 本地或多进程、设备及通信 |
| `ARDiffusionPipelineProtocol` | ARDiffusionModelRunner | 条件编码、去噪算法、KV 绑定与解码 |

ARDiffusionPipelineProtocol 约定模型如何声明缓存需求、接收 KV、准备条件、推进采样和解码。具体的相机几何与 DMD 规则由 LingBotWorldPipeline 定义。

### LingBotWorldPipeline：组织模型计算

<LingBotFlow kind="pipeline" />

| 组件 | 输入 → 输出 | 更新时机 |
|---|---|---|
| UMT5 Text Encoder | Prompt → 文本向量 | 请求初始化，固定条件可缓存 |
| Wan VAE Encoder | 首帧 → 图像 Latent 与掩码 | 首次编码，后续推进条件状态 |
| Camera Processor | Poses、Intrinsics → 相机特征 | 每个 Chunk 开始时 |
| Causal Video Transformer | Latent、条件、KV → Prediction | 每次预测和 Clean Forward |
| DMD Scheduler | Prediction、Sigma → 更新后的 Latent | 每次采样更新 |
| WanStreamingDecoder | Clean Latent → RGB Frames | 每次提交后 |

### 从权重配置推导张量形状

以下取单请求、画面高 480、宽 832。视频张量按 `[B,C,T,H,W]` 排列。Wan VAE 将空间尺寸压缩为 60 × 104，每个 Chunk 包含 3 个 Latent Frame。

| 计算位置 | 形状 | 检查点 |
|---|---|---|
| 当前带噪 Latent | `[1,16,3,60,104]` | 每次采样更新这 16 个通道 |
| 时间掩码与图像条件 | `[1,4,3,60,104]` + `[1,16,3,60,104]` | 掩码标识首帧条件，后续 Chunk 推进编码状态 |
| 沿通道拼接 | `[1,36,3,60,104]` | 依次为噪声、掩码、图像条件 |
| 3D Patch 投影 | `[1,5120,3,30,52]` | 卷积核和步幅均为 `[1,2,2]` |
| 展平时空位置 | `[1,4680,5120]` | 每帧 30 × 52 = 1560 个 Token |
| 单层 Q、K、V 各自的逻辑形状 | `[1,4680,40,128]` | 每头 128 维，共 40 头 |
| 输出投影与还原 | `[1,16,3,60,104]` | 与当前带噪 Latent 同形 |

**相机与文本都不计入 36 个输入通道。** 文本由 UMT5 编码为 4096 维特征，通过交叉注意力注入。相机内外参生成每个像素的 Plücker 射线特征，重排到视频网格后，为各层生成缩放量和偏移量。

在单卡、单 Session 下，`write_layer` 接收的 K、V 形状均为 `[4680, 40, 128]`。提交两个 Chunk 后，`read` 返回的 K、V 形状均为 `[9360, 40, 128]`。

<LingBotFlow kind="video-kv" />

### 单层计算顺序

以下按[上游 Transformer 常规路径](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/transformer.py)整理。40 层依次执行，隐藏维度为 5120，FFN 中间维度为 13824。

<LingBotFlow kind="block" />

### LingBotDMDBlockRunner：单个 Chunk 的算法

<LingBotFlow kind="dmd" />

[DMD 采样](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/dmd_block.py) 的第四次预测使用更新前的 Latent。第五次 DiT 前向使用更新后的 Clean Latent，生成下一个 Chunk 可读取的 KV。

| 操作 | 每 Chunk 次数 | 对已提交历史的影响 |
|---|---:|---|
| 去噪预测 | 4 | 读取历史，预测当前 Latent |
| DMD 更新 | 4 | 更新采样状态，按计划重加噪 |
| Clean KV Commit | 1 | 对最终 Latent 执行前向并提交 |

### WanStreamingDecoder：跨 Chunk 解码

<LingBotFlow kind="vae" />

WanStreamingDecoder 在同一请求内延续时间卷积特征。首个 Chunk 解码为 9 帧，后续每个 Chunk 解码为 12 帧。

## 9. 一次 33 帧请求的完整旅程 {#journey}

<LingBotJourney />

**33 帧 = 9 + 12 + 12**，对应 3 个 Chunk、12 次 Stage 调度、15 次 DiT 前向和 3 次视频输出。

| nano 拟议调度步 | Chunk | 本步工作 | 累计提交 Chunk 数 | 视频输出 |
|---|---:|---|---:|---|
| 1–3 | 0 | 每步一次预测与更新 | 0 | 无 |
| 4 | 0 | 第四次更新、写回、解码 | 1 | 9 帧 |
| 5–7 | 1 | 固定读取 Chunk 0 的历史 | 1 | 无 |
| 8 | 1 | 写回 Chunk 1，沿用解码状态 | 2 | 12 帧 |
| 9–11 | 2 | 读取 Chunk 0、1 的历史 | 2 | 无 |
| 12 | 2 | 写回 Chunk 2，解码后结束请求 | 3 | 12 帧 |

每个 Chunk 的第 4 次调度包含最后一次去噪、Clean KV Commit 和 VAE 解码。第 4、8 次调度输出后继续生成，第 12 次输出后释放 Session。

## 10. 首版范围与扩展顺序

| 变化方向 | 首版 | 通过基线验证后 |
|---|---|---|
| 调度 | 复用 Orchestrator，新增 CausalDiffusionStage 和 RequestState | 并发 Session、独立 Scheduler |
| 执行 | ARDiffusionEngine、Executor Protocol、单进程 Runner | 分布式 Worker、TP / SP 算子与通信 |
| 运行状态 | Runner 按请求绑定 KVState 和模型状态 | 多 Session 容量管理 |
| 存储 | 不可变 Spec、DenseVideoKVCache | 窗口、分页、低精度 KV |
| 模型 | LingBotWorldPipeline、DMD、相机、DiT，复用 UMT5 和 Wan VAE | 用第二个模型检验接口通用性 |

## 11. 开发里程碑与验收

| 阶段 | 交付内容 | 验收条件 |
|---|---|---|
| M1 | 迷你 DiT、相机调制、DMD 更新 | 单个 Chunk 前向形状正确，输出有限，修改相机条件能改变预测 |
| M2 | CausalDiffusionStage、连续 KV | 3 个 Chunk 共 12 次调度、15 次主干前向、3 次提交，历史长度只在提交时变化 |
| M3 | 动作更新与流式 VAE | CPU 迷你闭环在 3 秒内输出 9、12、12 帧，取消后新请求状态独立 |
| M4 | 14B 权重、位置与窗口、相机历史 | 固定官方轨迹逐层对齐，覆盖 Chunk 1 及第一次窗口淘汰 |
| M5 | 分页 KV、性能分析 | 同一条件下验证输出一致性，再比较峰值显存、吞吐和延迟 |

### 最小回归集

| 场景 | 验收条件 |
|---|---|
| 单 Chunk | 第 4 次调度输出 9 帧，释放一次 Session |
| 连续 3 个 Chunk | 前两次输出后保留历史，末次输出后释放，拼接得到 33 帧 |
| 相机更新 | 固定噪声，在 Chunk 1 去噪期间改变动作。Chunk 0、1 保持一致，Chunk 2 响应新条件 |
| 缓存与解码 | 缓存复用与历史重算对齐，逐 Chunk 解码拼接与完整因果解码对齐 |
| 取消与异常 | 在去噪、提交和解码阶段分别中断。无重复提交、无额外输出、后续请求无残留状态 |

### 真权重差异定位

按下列顺序逐点保存和比较中间张量，记录形状、数据类型、最大绝对误差及相对误差。判定容差随精度和参考实现确定。

1. 文本向量、图像 Latent、时间掩码、相机射线特征。
2. Patch 投影、首层注意力、第一次去噪预测。
3. Chunk 0 最终 Latent、逐层干净 KV、Chunk 1 位置偏移。
4. 窗口首次淘汰前后的可见位置、相机历史选择。
5. 流式 VAE 拼接结果与离线视频。

有限请求要对齐随机数消耗顺序。上游先生成整段初始噪声，再逐个 Chunk 切片，重加噪继续使用同一生成器。仅设置相同 Seed 无法消除采样顺序造成的差异。

### 性能记录

记录首个 Chunk 延迟、P95 Chunk 间隔、稳态 FPS、动作到首个受影响画面的延迟和峰值显存。

以 24 FPS 播放时，12 帧对应 500 ms。稳态平均交付间隔超过这一预算会消耗播放缓冲。即使吞吐达标，动作仍可能因等待下一个 Chunk 和播放队列产生额外延迟，需单独测量。

[返回原理篇](./LingBot-World) · [上游 Runner 能力契约](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/docs/design/ar_diffusion_pipeline_capability.md) · [KV 后端设计](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/docs/design/feature/ar_diffusion_kv_backends.md)
