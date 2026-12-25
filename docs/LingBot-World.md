---
description: LingBot-World 2.0 Causal Fast 的分块因果注意力、DMD 采样、KV 写回、流式 VAE 与 vLLM-Omni 单阶段执行。
---

<script setup>
import ARDiffusionArchitecture from './components/ARDiffusionArchitecture.vue'
import WorldSequence from './components/WorldSequence.vue'
import WorldFigure from './components/WorldFigure.vue'
</script>

# LingBot-World 2.0：分块扩散与实时交互

LingBot-World 2.0 根据首帧、文本和相机轨迹连续生成视频。本文跟踪一个 **33 帧、3 个视频块** 的请求，从模型计算推导调度、缓存和交互接口，再对照 vLLM-Omni 与 nano 的实现边界。

## 1. 模型架构

### 模型选择：LingBot-World 2.0 Causal Fast

本次选用 **[LingBot-World 2.0 Causal Fast 14B](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers/tree/59cccf49f2d2dd27418ae7a04b82b10868d455c2)**，作为 nano 第五类模型（世界模型）的接入目标。

| 选择依据 | 能验证的推理能力 |
|---|---|
| Causal：按时间块生成 | 当前块只依赖已有历史与当前条件，可以在后续块引入新的相机动作 |
| Fast：四步 DMD 采样 | 区分块内多次预测与块末一次历史提交，单独测量写回成本 |
| 上游提供离线和实时两条路径 | 先用固定轨迹对齐数值，再用同一组动作验证运行时更新 |

本文对应 [vLLM-Omni `a252332` 的部署配置与模型说明](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/recipes/Robbyant/LingBot-World-2.0.md)，权重为 `robbyant/lingbot-world-v2-14b-causal-fast-diffusers`。以下参数限定于该版本的标准写回路径。

### 模型数据流

**块间自回归，块内扩散。** 主干每次生成一组连续的压缩视频帧，称为一个 Chunk。当前块通过多步去噪得到，下一块通过注意力读取已经生成的历史。

<WorldFigure kind="model" />

| 输入 | 编码与使用方式 |
|---|---|
| 文本 | UMT5 编码场景描述。固定文本的交叉注意力 KV 可跨块复用 |
| 首帧 | Wan VAE 编码图像，条件编码器保留跨块时序状态 |
| 相机 | 每帧位姿 `[4, 4]` 和内参 `[fx, fy, cx, cy]` 确定像素射线。六维 Plücker 特征按 Latent 网格重排后注入 DiT |
| 视频历史 | 各层自注意力读取已提交的 K、V，当前块使用独立的临时计算空间 |

### 相机动作怎样进入 DiT

以“先沿道路前进，再原地右转”为例。前进改变相机中心，原地右转改变相机朝向。每个像素对应一条从相机中心出发、穿过成像平面的射线。内参决定像素在相机坐标系中的方向，位姿把它变换到场景坐标系。

设射线原点为 $o$，单位方向为 $d$，一种 Plücker 表示为 $(o \times d, d)$。每个像素因此得到六个数。模型将射线特征按视频压缩后的空间网格重排，使相机条件与对应的图像区域对齐。

### 视频如何进入 Transformer

Latent 是 VAE 使用的压缩视频表示，形状写作 `[B, C, T, H, W]`。沿时间轴取出一个块后，DiT 还要把它切成多个空间 Patch。因此 **Chunk 是生成单位，Patch Token 是注意力计算单位**。缓存容量要按 Token 数估算。

以 480 × 832 为例，VAE 将空间尺寸压缩到 60 × 104。每块 3 个 Latent 帧，16 个噪声通道、4 个掩码通道和 16 个图像条件通道沿通道维拼接。

```text
[1, 36, 3, 60, 104]   当前块与图像条件
          ↓  1 × 2 × 2 Patch 投影
[1, 5120, 3, 30, 52]  时空特征网格
          ↓  展平时间和空间维度
[1, 4680, 5120]       每帧 1560 个 Token
          ↓  40 层因果视频 Transformer
[1, 16, 3, 60, 104]   还原为当前块的去噪预测
```

每层的自注意力读取可见视频历史，相机特征调制隐藏状态，交叉注意力读取文本，FFN 更新各位置的特征。相机和文本条件通过独立路径进入主干。

[相机编码源码](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/camera.py) · [Transformer 实现](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/transformer.py)

### 分块因果注意力

生成块 1 时，各层 Attention 的查询 $Q_1$ 来自当前块，键和值包含可见历史和当前块。省略位置编码和掩码，可写为

$$
Y_1 = \operatorname{Attention}(Q_1, [K_0; K_1], [V_0; V_1]).
$$

分号表示沿序列维拼接。块内各位置共同去噪，块间保持因果顺序。已经完成的块 0 无需读取块 1，因此它的 KV 可以复用。

<WorldFigure kind="mask" />

## 2. 一个请求的旅程

请求携带首帧、Prompt、随机种子和目标帧数 33。下面用“静止、前进、右转”三段动作跟踪同一个请求。时序图采用 nano 拟议的块首锁定规则，块内到达的事件从下一块开始生效。

### 从提交到最后一帧

1. **初始化**。编码文本和首帧，建立请求独立的随机数生成器、相机位姿、历史 KV 和 VAE 状态。
2. **块 0，帧 0–8**。没有已提交的视频历史。以初始位姿生成首块，提交一次 KV，解码并返回 9 帧。请求保持活跃。
3. **块 1，帧 9–20**。应用前进动作，读取块 0 的 KV。第一次预测后收到右转指令，先保存事件，当前块仍按前进条件完成。
4. **块 2，帧 21–32**。准备条件时合入右转，读取前两块历史。返回最后 12 帧并标记请求结束，释放该请求的资源。

<WorldSequence />

### 放大一块：四步去噪，五次前向

以下是执行语义的伪代码。外层每轮推进视频时间，内层只改变当前块的噪声水平。

```python
for chunk_idx in range(num_chunks):
    condition = prepare_condition(chunk_idx, text, image, camera)
    x = initial_noise_for(chunk_idx)
    for t in schedule:
        pred = dit.probe(x, t, condition, history_kv)
        x = scheduler.transition(x, pred, t)

    dit.commit_clean_kv(x, condition, history_kv)
    yield vae.decode_chunk(x, decoder_state)
```

这里有两条独立的跨块依赖。DiT 读取历史来预测下一段内容，VAE 使用前一段的解码特征还原连续画面。已经展示给用户的 RGB 帧无需重新编码后再送回主干。

当前块包含 **3 个 Latent 帧**。每次去噪都会改变当前 Latent，因此四次预测产生的临时 KV 不能作为四段历史追加。[DMD 块执行器](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/dmd_block.py)在最后一次更新后，用干净 Latent 再做一次前向计算，提交一次历史 KV。

DMD（Distribution Matching Distillation）蒸馏让该权重使用四步采样。第四次预测读取的是**最后一次更新之前**的输入。此时 Attention 算出的 KV 对应这个输入，而调度器随后才算出最终 Latent。两者在计算顺序上相差一次更新。

| 阶段 | DiT 的输入 | 持久历史 |
|---|---|---|
| Probe 1–4 | 当前噪声水平下的 Latent | 读取之前的块，当前块的临时结果不追加 |
| 最后一次调度器更新 | 无 DiT 调用，利用第四次预测得到干净 Latent | 不变 |
| Clean KV Commit | 最终 Latent 与同一块条件 | 所有层写回后，逻辑时间推进 3 个 Latent 帧 |

因此“4 步采样”和“5 次 DiT 前向”可以同时成立。估算首块延迟时，条件编码、第五次前向和 VAE 解码都要计入。

### 单步演示 {#demo}

<WorldFigure kind="demo" />

| 执行范围 | Latent 帧索引 | 输出帧数 | DiT 前向次数 |
|---|---|---:|---:|
| 首块 | 0–2 | 1 + 2 × 4 = 9 | 4 + 1 |
| 第二块 | 3–5 | 3 × 4 = 12 | 4 + 1 |
| 第三块 | 6–8 | 3 × 4 = 12 | 4 + 1 |
| 三块合计 | 0–8 | 33 | 15 |

因果 VAE 首次解码单独处理首帧，后续每个 Latent 帧还原 4 帧。解码器跨块保留时间卷积特征，避免每块都重复首帧初始化。演示只模拟执行顺序，未加载权重。

## 3. 推理框架需要解决的问题

### 怎样区分一步、一块和一次请求？

如果沿用整段扩散的完成条件，第一块返回时就会释放请求，后续 24 帧失去上下文。框架需要分别跟踪三种进度。

| 边界 | 完成信号 | 下一步 |
|---|---|---|
| 去噪步 | 当前 Latent 更新完成 | 推进块内步数，允许接收动作 |
| 视频块 | 干净 KV 已提交，视频已解码 | 向用户交付部分结果，保留跨块状态 |
| 请求 | 达到目标长度、取消或异常 | 停止调度，回收状态和缓存 |

### 动作在去噪过程中到达怎么办？

同一个块的预测和最终写回应使用一致的相机条件。框架需要区分“收到事件”和“应用事件”。选择不同到达时机，观察首个受影响的帧。

<WorldFigure kind="control" />

速度指令通常保留最新值，位姿增量需要按顺序合成。即使生成速度达到 24 FPS，每个后续块仍覆盖 500 ms 的播放时间。等待块边界和播放器缓冲都可能增加动作响应延迟。

### 哪些状态必须跨块保留？

| 状态 | 何时更新 | 何时失效 |
|---|---|---|
| 视频自注意力 KV | 每块完成一次提交 | 超出保留窗口或请求结束 |
| 当前块临时 KV | 每次预测 | 当前计算结束后可复用空间 |
| 文本交叉注意力 KV | 首次投影文本条件 | 条件改变或请求结束 |
| VAE 编码与解码特征 | 随对应时序卷积推进 | 序列重置或请求结束 |

一次请求的历史不能被另一请求读取。若第 20 层写回失败，前 19 层暂存的 KV 也不能提前对后续块可见。所有层成功后再统一推进逻辑长度，失败则回收未完成的状态。

### 长请求怎样控制显存？

**窗口决定哪些历史可见，页表决定它们存在哪里。** Attention Sink 固定保留早期位置，滑动窗口保留近期位置。实际窗口大小和相机历史检索策略取决于模型配置。

<WorldFigure kind="pages" />

对单请求、单分支、各层布局相同的自注意力，设层数为 $L$，可见历史为 $F$ 个 Latent 帧，每帧 $P$ 个 Token，每层有 $H$ 个 KV 头，每头维度 $D$，每个元素占 $b$ 字节。历史 KV 的有效数据量为

$$
M_{KV} = 2 L F P H D b.
$$

系数 2 来自 K 和 V。分辨率增大时，每帧的 Patch 数 $P$ 增加。延长历史时，$F$ 增加。分页能减少按最大长度预留的浪费，无法降低这些有效数据本身的大小。

显存预算还要另计临时空间、文本 KV、相机历史、VAE 特征与物理页取整开销。排查显存增长时，应分别记录已生成的总帧数和仍驻留在缓存中的帧数。

## 4. 工程与抽象 {#architecture}

把上面的执行边界映射到 nano，可以将职责拆成三部分：Stage 决定何时推进，模型 Pipeline 实现具体计算，缓存接口控制历史的可见性。下图展示的是 **nano 接入设计**，上游的实际组件见第五节。

<ARDiffusionArchitecture />

**读图时先沿中间一条路径走。** Orchestrator 调用 Stage 的 `step()`，Stage 通过约定的方法调用已注入的 `LingBotWorldPipeline`。Pipeline 再组织相机处理、DiT 和流式 VAE。两侧的请求状态和 KV 由 Stage 持有，跨多次调度复用。

图中蓝色的 `ARDiffusionPipelineProtocol` 是 Python 类型契约。运行时，Stage 直接调用具体 Pipeline，没有额外一次网络计算或消息转发。虚线只描述接口与实现的关系，Vidu S3 与 DreamZero 是后续验证接口通用性的候选。

| 抽象 | 解决的问题 | 以第二块为例 |
|---|---|---|
| `Orchestrator` | 哪个请求可以推进，输出交给谁 | 路由动作，转发未结束的视频输出 |
| `CausalDiffusionStage` | 该继续去噪、交付一块还是结束请求 | 第四次更新后触发写回和解码 |
| `CausalDiffusionRequestState` | 两次调度之间保留什么进度 | `chunk_idx=1`，`step_in_chunk=2` 表示第二块已完成两步 |
| `VideoKVCache` | 哪些历史能被后续计算读取 | 四次预测都读取第一块的 KV |
| `LingBotWorldPipeline` | 模型怎样计算 | 把位姿转为射线特征，执行 DMD 采样并解码 |

### 为什么单个 forward 不够？

仓库现有的 [DiffusionTransformerProtocol](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/diffusion_stage.py) 约定一次主干前向。普通扩散请求完成整轮去噪后就能结束。视频世界模型每轮完成后还要提交历史、输出部分结果，并继续处理下一块。

如果把这些步骤直接放进通用 Stage，Stage 就必须理解相机投影、DMD 更新公式和 Wan VAE 的卷积缓存。将它们留在 Pipeline，Stage 只依赖下面六个操作。

| nano 拟议方法 | 调用边界 | LingBot-World 的实现职责 |
|---|---|---|
| `prepare_encode` | 一个请求一次 | 编码文本和图像，准备首块 |
| `prepare_next_chunk` | 每个后续块一次 | 读取最新相机条件，选取当前噪声切片 |
| `denoise_step` | 每次预测 | 调用 DiT，读取已提交历史 |
| `step_scheduler` | 每次预测后 | 更新 Latent，递增块内进度 |
| `post_decode` | 当前块去噪完成 | 提交干净 KV，推进流式 VAE 并返回视频 |
| `close_session` | 结束、取消或异常 | 清理模型侧状态，Stage 回收缓存资源 |

以块 1 的第二次预测为例，Stage 从请求状态读到 `chunk_idx=1`、`step_in_chunk=1`，调用 `pipeline.denoise_step(state)`。具体 Pipeline 取出相机条件、当前 Latent 和已提交 KV，完成一次 DiT 前向。随后 `step_scheduler` 把块内进度推进到 2。此时没有视频输出，也不增加持久历史长度。

## 5. vLLM-Omni 的特性

### 单 Stage 与分步执行

[拓扑配置](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/model_executor/models/lingbot_world/pipeline.py)仅声明 `stage_id=0`。[模型 Pipeline](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/pipeline.py) 将生成拆成准备、预测、更新、解码等操作。

<WorldFigure kind="stage" />

LingBot-World 的自回归单位是视频块。扩散路径已经负责下一块的生成，因此拓扑中没有额外的语言模型 ARStage。Orchestrator 路由请求，`ARDiffusionEngine` 选择执行后端，`ARDiffusionModelRunner` 绑定会话缓存，`LingBotWorldCausalDMDPipeline` 完成模型计算。

### 分页 KV 与状态绑定

模型通过 `ARDiffusionKVCacheSpec` 声明层数、KV 头数、每帧 Token 数、提交粒度、窗口和临时空间需求。Runner 管理物理页，只在执行期间向 Pipeline 绑定 KV 视图。[缓存契约](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/docs/design/ar_diffusion_pipeline_capability.md) · [分页后端](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/docs/design/feature/ar_diffusion_kv_backends.md)

### 离线回放与实时控制

| 模式 | 请求边界 | 控制输入 |
|---|---|---|
| LingBot 离线回放 | 一次请求生成整段视频 | `poses.npy [F,4,4]` 和 `intrinsics.npy [F,4]` |
| LingBot 实时 Stepwise | 一个长请求，多次输出 | `WS /v1/realtime/video` 接收 `session.interaction` |
| 上游通用 Tick | 每块一次请求，跨请求保留 Session | 通过独立 `session_id` 关联历史 |

实时路径由客户端将按键转换成 SE(3) 平移和旋转。LingBot v2 使用请求 ID 关联相机、KV 和 VAE 状态，生命周期随请求结束。[实时会话说明](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/docs/design/feature/realtime_ar_diffusion.md)

LingBot-World v2 的实时路径使用 Stepwise。表中的 Tick 是上游为其他模型提供的跨请求模式。排查控制问题时，先用固定轨迹检查分块输出，再通过实时接口向同一请求注入动作。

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
| [Pipeline](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/pipeline.py) → [DMD Block](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/dmd_block.py) | 一次预测、一次更新和一次块末提交 |
| [动作解析](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/actions.py) → [相机编码](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/camera.py) | 控制事件到射线特征的转换 |
| [Runner 契约](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/docs/design/ar_diffusion_pipeline_capability.md) → [KV 后端](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/docs/design/feature/ar_diffusion_kv_backends.md) | 请求绑定、缓存所有权和异常释放 |

## 6. nano 的特性与接入计划

仓库已具备逐步调度、部分输出和取消接口。LingBot-World 尚处于接入设计阶段，首版目标为单卡、单活跃请求、连续 KV 和同步 Python 控制。

| vLLM-Omni 的实际组件 | nano 如何保留这项能力 |
|---|---|
| `ARDiffusionEngine` 与 `ARDiffusionModelRunner` | 首版由一个 Stage 承担执行和请求资源管理 |
| `SupportsARDiffusionPipeline` 与分步执行接口 | 提取执行方法到拟议 Protocol，缓存规格和绑定另行处理 |
| `LingBotWorldCausalDMDPipeline` | 用模型包实现条件编码、DMD 和流式解码 |
| `close_ar_diffusion_session` | 由 nano 的 `close_session` 统一触发模型清理 |

上游组件和 nano 类型并非逐个对应。尤其要区分图中的**通用执行层**与模型内部的多个神经网络模块。只有需要独立调度和传输中间结果时，才考虑把 VAE 拆到单独的 GenStage。

### 复用现有接口，补充块级调度

现有 `DiffusionStage.step()` 在整轮去噪结束后设置 `finished=True`。世界模型需要区分两个事件：**块完成时返回视频，请求完成时才释放全部状态**。现有 `OmniOutput` 已经携带 `video`、`fps`、`chunk_idx` 和 `finished`，输出格式可以沿用。

`BaseStage.update_request()` 为运行中更新预留了入口。还需要把用户的控制事件送到活跃请求，并实现模型侧的条件更新。

```python
# nano 调度伪代码，省略初始化、取消和异常清理
if state.step_in_chunk == 0:
    apply_pending_updates(state)
    if state.chunk_idx == 0:
        pipeline.prepare_encode(state)
    else:
        pipeline.prepare_next_chunk(state)

pred = pipeline.denoise_step(state)
pipeline.step_scheduler(state, pred)
if state.step_in_chunk < len(state.timesteps):
    return []

video = pipeline.post_decode(state)
return emit_and_advance(state, video)
```

`emit_and_advance` 先用当前块编号构造输出。还有下一块时，保留请求和 KV，递增块编号并将去噪计数归零。末块、异常和取消路径都必须释放资源。

三块请求共调用 **12 次 Stage.step()、15 次 DiT 前向、3 次 VAE 解码**。三次输出依次包含 9、12、12 帧，只有第三次标记 `finished=True`。这是最小 CPU 回归测试可以直接核对的执行记录。

### 对齐实验

| 实验 | 验收条件 |
|---|---|
| CPU 迷你权重，连续三块 | 3 秒内输出 9、12、12 帧，历史提交 3 次，取消后无残留 |
| 固定首帧与噪声，仅改变第三块动作 | 前两块保持一致，第三块使用新相机条件 |
| 连续 KV 与分页 KV | 相同位置、因果掩码、历史选择下逐块比较数值 |
| 离线与流式回放同一轨迹 | 保持初始噪声和重加噪采样顺序一致，比较拼接帧与整段解码结果 |

### 单卡性能预算

用 `trace_summary()` 检查 Stage 步数和耗时。另记录首块延迟、P95 块延迟、峰值显存与动作到画面延迟。以 24 FPS 播放时，后续每块 12 帧，平均交付间隔需控制在 **500 ms 以内**。动作延迟还包含等待生效和播放缓冲。

14B 参数按 BF16 粗估仅权重约 26 GiB，未计入文本编码器、VAE、KV 和临时张量。单卡验证应先测峰值显存，再确定分辨率和历史长度。

### 如何定位差异

- **首块就不一致**：先核对首帧预处理、相机坐标系和初始噪声。上游有限长度请求先生成完整初始噪声再逐块切片，重加噪也使用同一个生成器。仅固定 Seed 不能保证两条路径的随机数顺序相同。
- **从第二块开始偏离**：逐层比较第一次提交的 KV、时间偏移和下一块相机条件。若 Latent 一致但像素在接缝处异常，再检查 VAE 解码状态。
- **超过窗口后才偏离**：记录每个逻辑位置对应的物理页，检查固定保留位置、最近窗口和相机历史选择。

下一步阅读 [接入设计与验收计划](./LingBot-World-integration)，核对 36 通道输入、每块 4680 个 Token 的推导、显存估算器及 M1–M5 验收标准。
