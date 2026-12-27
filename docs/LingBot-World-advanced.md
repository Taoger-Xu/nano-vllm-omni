---
description: LingBot-World 的分页 KV、长程记忆、实时控制、并行推理与单卡预算。
---

<script setup>
import LingBotFlow from './components/LingBotFlow.vue'
import LingBotBudget from './components/LingBotBudget.vue'
import WorldFigure from './components/WorldFigure.vue'
</script>

# LingBot-World 2.0 高级特性

以下区分 vLLM-Omni 的已有能力和 nano 的候选扩展。nano 当前以单卡、Dense KV 和固定动作脚本为接入目标。

## 1. vLLM-Omni 的特性

<LingBotFlow kind="omni-features" />

本节对照 [vLLM-Omni 5e59ee8df 的 LingBot-World 2.0 Recipe](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/recipes/Robbyant/LingBot-World-2.0.md)。以下区分单卡默认配置、可选部署方案和实验功能。

### 1.1 单 Stage 与分步执行 {#单-stage-与分步执行}

[模型拓扑](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/model_executor/models/lingbot_world/pipeline.py)只声明一个 Diffusion Stage。Chunk 间的自回归由视频 Pipeline 自己推进，因此无需为这个模型另设语言模型 ARStage。启用 Stepwise 后，一个长请求可以多次返回视频。

<WorldFigure kind="stage" />

| 执行位置 | 输入与职责 | 交给下一步的结果 |
|---|---|---|
| Omni / AsyncOmni 与 Orchestrator | 接收请求，路由到 Stage 0 | 请求 ID、采样配置和多模态输入 |
| ARDiffusionEngine 与 Executor | 按部署配置组织单步执行，分发到对应设备 | 当前 Step 的执行任务 |
| ARDiffusionModelRunner | 根据请求 ID 管理 Session，按显存预算管理缓存并绑定当前视图 | 模型状态与当前可见的 KV |
| LingBotWorldCausalDMDPipeline | 组织条件编码、预测、DMD 更新及解码 | 未完成时保留状态，Chunk 完成时返回增量结果 |

[Stepwise 部署文件](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/deploy/lingbot_world_v2_stepwise.yaml)需要显式选择。其单卡基线为 BF16、Eager、480 × 832、4 步采样，开启 `step_execution` 和 `streaming_output`。该配置只有一个副本，`max_num_seqs=1`，一次只推进一个活跃序列。Session 管理本身不代表支持多请求连续批处理。

### 1.2 模型计算与增量解码

沿着 Chunk 1 的执行顺序，可以看出哪些计算需要重复，哪些结果能跨 Step 或 Chunk 复用。

| 时机 | 模型组件 | 计算与复用 |
|---|---|---|
| 请求开始 | Tokenizer、UMT5、Wan VAE Encoder | 编码 Prompt 和首帧，为有限长度请求准备整段初始噪声 |
| Chunk 开始 | Camera Processor、Condition Encoder | 根据位姿和内参生成相机条件，选取噪声切片，保留增量编码所需的时序特征 |
| 每次 Probe | 40 层 Causal Video DiT | Self-Attention 读取历史，Cross-Attention 读取文本。相机条件固定时，同一 Chunk 的多次前向可复用相机投影 |
| 每次预测后 | LingBotDMDBlockRunner | 按当前噪声水平和下一步参数更新 Latent |
| Chunk 末步 | Clean Forward、WanStreamingDecoder | 提交最终 Latent 对应的 KV，利用上一段的卷积特征解码新增帧 |

**为什么生成历史和解码历史要分开？** 视频 KV 供下一次 DiT 前向读取。VAE 的时序特征决定下一段 RGB 帧如何衔接。即使 KV 完整，重置解码器也会丢失前一段的卷积上下文。首个 Chunk 输出 9 帧，后续各新增 12 帧，累计为 9、21、33 帧。

[标准 DMD 路径](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/diffusion/models/lingbot_world/dmd_block.py)每个 Chunk 执行 4 次 Probe 和 1 次 Clean Forward。实验选项 `lingbot_reuse_last_step_kv` 可以复用最后一次 Probe 的 KV，省去一次前向。它使用最后一次更新前的 Latent，可能改变后续历史，默认关闭。

### 1.3 分页 KV 与状态绑定 {#pages}

<LingBotFlow kind="history-policy" />

<WorldFigure kind="pages" />

::: details 查看物理页与逻辑位置的映射
<LingBotFlow kind="pages" />
:::

[Pipeline 声明缓存规格](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L877)，[Runner](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/experimental/ar_diffusion/runner.py) 据此管理显存与 Session。绑定时，Pipeline 获得当前请求的可读历史和本次计算所需的临时空间。

| 状态 | 存放什么 | 何时变化 |
|---|---|---|
| Video KV | 各层已提交的视频 K、V | 标准路径在 Clean Forward 后推进 |
| Scratch KV | Probe 产生的临时 K、V | 供本次 Attention 使用，下一次预测可复用空间 |
| Text KV | 文本 Cross-Attention 的 K、V | 同一文本条件下复用，条件改变后重建 |
| Camera Cache | 相机投影和调制特征 | 同一 Chunk 内复用，切换轨迹或 Chunk 后更新 |
| VAE Cache | 条件编码器与视频解码器各自的时序特征 | 随对应的时序卷积推进 |

#### 生成 40 个 Chunk，需要保存全部历史吗？

[Transformer 默认配置](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/diffusion/models/lingbot_world/transformer.py#L1127)的可见窗口为 18 个 Latent Frame，其中 9 个留给早期 Sink。窗口填满后，其余 9 个位置容纳近期和当前内容。以生成 Chunk 39 为例，6 个 Chunk 的可见范围是开头的 0–2、近期的 37–38 和当前的 39。

[框架篇](./LingBot-World#memory)给出 KV 容量公式。

按 480 × 832、40 层、40 个 KV Head、BF16 计算，完整保存 40 个 Chunk 约为 **142.82 GiB**，6 个 Chunk 的逻辑 KV 约为 **21.42 GiB**。这是张量体积估算，实际峰值还受页池、临时空间、模型权重和其他缓存影响。

[分页后端](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/docs/design/feature/ar_diffusion_kv_backends.md)用页表把逻辑位置映射到物理页，回收不再需要的页。窗口限制参与计算的历史数量，分页负责这些数据的存放与复用。只做分页、保留全部历史时，数据量仍会随请求增长。

### 1.4 WorldKV · 相机回到旧位置时如何找回历史？ {#worldkv}

假设相机在 Chunk 12 经过一扇门，到 Chunk 39 又转身看向这里。Chunk 12 已离开近期窗口，也不属于 Sink。实验性的 [WorldKV](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/experimental/ar_diffusion/worldkv.py) 允许模型根据相机位姿检索这段历史。

<LingBotFlow kind="world-memory" />

1. **写入**。Sink 之后的 Chunk 完成提交时，系统把 KV 复制到 CPU Bank，用该 Chunk 中间帧的相机位姿建立索引。
2. **检索**。准备新 Chunk 时，只考虑已离开可见窗口的候选，按平移与旋转距离排序，在预算内选择完整 Chunk。
3. **组装**。检索结果保留原始时间位置，与 Sink、近期历史和当前 KV 一起参与 Attention。可选压缩和异步预取分别减少存储量和等待时间。

该版本的 [WorldKV 使用限制](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/docs/design/feature/realtime_ar_diffusion.md#experimental-worldkv-memory-for-lingbot-world)包括单 Rank、单序列、Eager 和 Clean Latent 提交。它需要显式开启，不能直接套用上一节的原生窗口预算。

### 1.5 离线回放与实时控制 {#离线回放与实时控制}

| 输入方式 | 谁提供控制信息 | Pipeline 何时使用 |
|---|---|---|
| 录制轨迹 | 客户端提供 `poses.npy` 和 `intrinsics.npy` | 按当前帧段读取位姿和内参 |
| 预设动作脚本 | 请求中的 `camera_action_script` | 每个 Chunk 取出对应按键状态并积分成轨迹 |
| 实时控制 | 客户端向 `WS /v1/realtime/video` 发送 `session.interaction` | 交互协调器按事件时机解析动作，Pipeline 准备目标 Chunk 的相机条件 |

离线请求可以一次生成整段视频。LingBot-World 的实时 Stepwise 模式在同一请求内持续输出，使用请求 ID 关联相机、KV 和 VAE 状态。上游另有跨请求续接 Session 的 Tick 模式，详见[实时会话设计](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/docs/design/feature/realtime_ar_diffusion.md)。

#### 生成比播放快，为什么也会影响交互？

如果服务器已经算好后面几秒的视频，刚收到的右转动作只能影响更晚的画面。Pipeline 通过 [peek_chunk_media](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L2455) 提供下一段的帧数和帧率。启用 Playback Pacing 后，服务端根据客户端播放进度限制提前生成的时长，待播放进度追上再继续。该功能默认关闭。

[WebSocket 输出协议](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/docs/serving/streaming_video_output_api.md)把视频增量封装为连续的 fMP4 流。客户端按接收顺序拼接片段，按媒体时间戳反馈播放位置。这里的传输片段与模型内部的 Chunk 分属不同层次。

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

### 1.6 性能优化与部署条件 {#omni-optimization}

| 瓶颈 | 上游方案 | 需要核对的条件 |
|---|---|---|
| 重复投影 | Packed QKV、Text KV 与 Camera Projection Cache | 文本、相机条件或时空位置变化后，旧结果是否仍有效 |
| 长序列 Attention | Paged Attention、可选 SageAttention | 页表布局、序列长度、内核和设备支持 |
| DiT 线性层 | 选择性 FP8 GEMM | 相机注入等敏感层保留 BF16，视频 KV 的精度另行配置 |
| 多次前向的启动开销 | 编译执行、CUDA Graph | 检查形状、缓冲区地址与执行模式。配置预热参数不等于实际启用图回放 |
| 单卡计算与 KV 容量 | Ulysses Sequence Parallelism | 在 Rank 间交换序列和头维度，通信成本会影响收益 |
| VAE 解码与输出 | 空间分片、像素汇集 | 各 Rank 解码局部空间区域，再拼接输出，需要核对分片边界 |
| 常驻权重 | 部分部署支持 Text Encoder Offload | 权重搬运也会引入延迟，需测量首个 Chunk 耗时 |

例如，40 个视频 KV Head 均匀分配到 2 个 Rank 后，每个 Rank 保存 20 个头，18 个 Latent Frame 的逻辑视频 KV 从单卡的 21.42 GiB 降到每卡约 10.71 GiB。4 个 Rank 时为每卡约 5.36 GiB。文本 Cross-Attention 的头布局独立，整机显存和延迟不能按相同比例折算。

[部署配置](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/deploy/lingbot_world_v2_stepwise.yaml)中，单卡基线设置 `enforce_eager: true`。兼容的 2 卡或 4 卡 SM90 环境可选编译执行、选择性 FP8 与 SageAttention，需满足依赖条件。ROCm 和 Ascend 有各自的平台配置，详见 [Recipe](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/recipes/Robbyant/LingBot-World-2.0.md)。

### 上游源码阅读顺序

| 顺序 | 入口 | 建议跟踪的数据 |
|---|---|---|
| 1 | [Pipeline](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L2102) → [DMD Block](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/diffusion/models/lingbot_world/dmd_block.py) → [Transformer](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/diffusion/models/lingbot_world/transformer.py) | Latent 从第一次预测到 Clean Forward 的变化 |
| 2 | [KV Spec](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L877) → [Runner](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/experimental/ar_diffusion/runner.py) → [KV Backend](https://github.com/vllm-project/vllm-omni/tree/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/experimental/ar_diffusion/kv_cache) | 每个 Rank 的 KV 形状、页表和会话释放 |
| 3 | [Coordinator](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/diffusion/interaction/coordinator.py) → [Actions](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/diffusion/models/lingbot_world/actions.py) → [Camera](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/diffusion/models/lingbot_world/camera.py) | 控制事件如何变成相机位姿和射线特征 |
| 4 | [Streaming VAE](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/diffusion/distributed/autoencoders/wan_streaming_decode.py) → [视频服务](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/entrypoints/openai/serving_video_output_stream.py) | 从时序特征到客户端可播放的片段 |
| 5 | [WorldKV](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/experimental/ar_diffusion/worldkv.py) · [FP8](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/diffusion/models/lingbot_world/aten_fp8.py) | 分别观察历史选择和线性层计算如何改变 |

## 2. nano 可以跟进哪些能力？

| 顺序 | 设计选择 | 验收重点 |
|---|---|---|
| 限制历史长度 | 先实现 Sink、Sliding Window 和 Scratch KV，再考虑环形缓冲、页分配、页表与 Paged Attention | 第一次淘汰前后逐层核对历史位置。使用相同窗口和掩码比较连续与分页结果 |
| 接收实时动作 | 让预设脚本与实时事件共用位姿积分和相机编码，按请求 ID 暂存事件，在 Chunk 边界取用 | 只在 Chunk 1 中途注入右转，前两段保持一致，Chunk 2 首次响应 |
| 交付与播放 | 将增量帧接到 WebSocket，按客户端播放反馈限制提前生成量 | 记录事件到达、条件生效、首个受影响帧显示三个时刻 |
| 定位性能瓶颈 | 先测文本与相机投影复用，再评估编译、CUDA Graph、FP8、Ulysses SP 和 VAE 分片 | 每次只改变一项配置，同时对比数值误差、延迟和峰值显存 |
| 探索长期记忆 | 视角回访时评估 WorldKV，再测试压缩、CPU 存储和异步预取 | 使用相同往返轨迹，比较重访画面一致性、检索开销与主机内存 |

### Executor 的执行边界

<LingBotFlow kind="ranks" />

Executor 统一处理请求初始化、单步执行和资源回收。多卡模式下，各 Rank 按相同顺序执行命令，独立持有本地权重和 KV。任一 Rank 失败时，Executor 协调所有 Rank 退出。

| 模式 | 执行层变化 | 计算层变化 |
|---|---|---|
| 单卡 | 一个本地 Runner | 完整模型与 Dense KV |
| TP | 多 Rank 同步推进 | Linear、Attention Head 和 FFN 分片，按实际布局分配 KV |
| Ulysses SP | 建立 SP 通信组 | 按 Token 分片，Attention 前后执行 All-to-All |

### 单卡显存预算 {#budget}

<LingBotBudget />

滑块按完整 Transformer 的 BF16 权重与可见历史估算。实际峰值还包含文本编码器、VAE、激活、临时 KV 与页表开销。

用 `trace_summary()` 检查 Stage 步数和耗时。另记录首个 Chunk 的输出延迟（TTFC）、P95 Chunk 延迟、峰值显存与动作到画面延迟。以 24 FPS 播放时，后续每个 Chunk 12 帧，平均交付间隔需控制在 **500 ms 以内**。动作延迟还包含等待生效和播放缓冲。



#### 如何定位差异

- **Chunk 0 就不一致**：先核对首帧预处理、相机坐标系和初始噪声。上游有限长度请求先生成完整初始噪声再逐个 Chunk 切片，重加噪也使用同一个生成器。仅固定 Seed 不能保证两条路径的随机数顺序相同。
- **从 Chunk 1 开始偏离**：逐层比较第一次提交的 KV、时间偏移和下一个 Chunk 的相机条件。若 Latent 一致但像素在接缝处异常，再检查 VAE 解码状态。
- **超过窗口后才偏离**：记录每个逻辑位置对应的物理页，检查固定保留位置、最近窗口和相机历史选择。

[模型架构](./LingBot-World-model) · [推理框架设计](./LingBot-World) · [接入实战](./LingBot-World-practice) · [高级特性](./LingBot-World-advanced)
