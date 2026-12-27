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

前四节的模型示例对应 [vLLM-Omni `a252332` 的部署配置与模型说明](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/recipes/Robbyant/LingBot-World-2.0.md)，权重为 `robbyant/lingbot-world-v2-14b-causal-fast-diffusers`。[第 6 节](#_5-vllm-omni-的特性)按上游版本 `5e59ee8df` 梳理部署能力。本文采用标准写回路径，每个 Chunk 的四次预测之后另做一次 Clean Forward。除非特别说明，示例中帧、Chunk 和 Step 的索引从 0 开始，“第几次调度”从 1 开始计数。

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

以 480 × 832 视频为例，VAE 压缩后的空间尺寸为 60 × 104。按 `1 × 2 × 2` 进行 Patch Embedding 后，每个 Chunk 有 $3\times30\times52=4680$ 个 Token，Transformer 将每个 Token 投影到 5120 维。自注意力将这 5120 维拆成 40 个头，每头 128 维。这里的头数和模型的 40 层深度是两个独立参数。

<LingBotFlow kind="block" />

时间步控制归一化后的缩放、偏移和残差门控。相机条件在自注意力残差之后注入，再由文本交叉注意力更新语义特征。图中结构依次执行 40 层。

[相机编码源码](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/camera.py) · [Transformer 实现](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/transformer.py)

### 1.3 Self-Attention：当前 Chunk 如何读取历史

生成 Chunk 1 时，查询来自当前 Chunk，键和值包含 Chunk 0 的历史与 Chunk 1 的临时特征。下图省略批次维，Q、K、V 按单头标注。

<LingBotFlow kind="attention" />

$$
Y_1 = \operatorname{Attention}(Q_1, [K_0; K_1], [V_0; V_1]).
$$

方括号表示沿 Token 维度合并可见的 K、V，具体后端可以直接读取缓存。Chunk 1 的每个头有 4,680 个 Query，可访问 9,360 个 Key。输出行数由 Query 决定，仍为 4,680。同一 Chunk 内的 Token 相互可见，不同 Chunk 之间遵循因果顺序。

<WorldFigure kind="mask" />

### 1.4 Cross-Attention 与相机调制

| 操作 | 当前视频提供 | 条件分支提供 |
|---|---|---|
| 自注意力 | Q、当前 K/V | 历史视频 K/V |
| 文本交叉注意力 | Q | 文本 K/V，Prompt 固定时可复用 |
| 相机调制 | 隐藏状态 $X$ | 逐位置缩放与偏移，$X'=(1+\gamma)\odot X+\beta$ |

## 2. 一个请求的旅程

### 2.1 AR-Diffusion 推理机制

#### 输入请求

给定一张森林道路的首帧，生成 33 帧视频。相机先静止，再沿道路前进，最后向右转。

下面是 nano 的**请求格式示意**。`LingBotWorldRequest` 和动作名称用于说明参数含义，尚未提供可运行的 API。

```python
request = LingBotWorldRequest(
    image="forest.png",
    prompt="A forest road surrounded by tall trees.",
    height=480,
    width=832,
    num_frames=33,
    num_inference_steps=4,
    seed=42,
    camera_actions=["static", "forward", "turn_right"],
)
```

| 参数 | 在推理过程中的作用 |
|---|---|
| `image`、`prompt` | 提供初始场景和文本条件 |
| `height`、`width` | 决定输出分辨率和每帧的 Token 数 |
| `num_frames` | 决定外层循环需要生成多少个 Chunk |
| `num_inference_steps` | 决定每个 Chunk 内的去噪次数 |
| `seed` | 初始化随机数生成器，整段初始噪声和 DMD 重加噪依次使用它 |
| `camera_actions` | 本例按 Chunk 依次提供静止、前进、右转三个动作 |

#### Offline Replay · 离线动作回放 {#offline-replay}

本例在提交请求时就确定了全部相机动作。每个 Chunk 开始时，外层循环按索引读取 `request.camera_actions[chunk]`。例如，Chunk 2 的右转来自列表中的第三项。这里用动作名简写相机轨迹。上游 [Pipeline](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/pipeline.py) 用 `camera_action_script` 表示整段动作脚本，`camera_actions` 表示单个 Chunk 的按键状态。

<LingBotFlow kind="offline-replay" />

**流式输出和实时输入是两种独立的能力。** 本例用 `yield` 逐个返回 Chunk，但生成期间不会接收新动作。第 2.2 节将同一个右转动作改为用户在生成途中发出的指令。

#### 33 帧如何划分为 3 个 Chunk？

因果 VAE 单独处理首帧，剩余 32 帧每 4 帧对应 1 个 Latent Frame。因此需要 `1 + (33 − 1) / 4 = 9` 个 Latent Frame。每 3 个组成一个 Chunk，所以请求需要 3 个 Chunk。这个版本要求输出帧数减 1 后能被 4 整除，换算出的 Latent Frame 数还要能被 3 整除。不满足条件时上游会拒绝请求，直接向下取整会丢帧。

<LingBotFlow kind="frame-plan" />

#### 双层循环如何执行？

**外层推进视频时间，内层更新同一段画面。** 对于给定总长度的请求，Pipeline 先生成整段初始噪声。外层每次取出连续 3 个 Latent Frame 的噪声，并准备对应的相机条件。内层用 4 次预测逐步去噪，始终读取同一份已提交历史。去噪结束后，再用最终的 Clean Latent 执行一次 Clean Forward，提交历史并解码。

下面的伪代码展开两个循环。`probe` 只读取历史，`clean_forward_and_commit` 合并了最后一次前向和逐层 KV 写入。条件切片、相机轨迹编码和 DMD 更新公式已省略。

```python
def generate(request):
    text = text_encoder(request.prompt)
    image = vae.encode(request.image)
    rng = Generator(seed=request.seed)
    decoder = StreamingVAEDecoder()
    schedule = dmd_schedule(request.num_inference_steps)

    validate_frame_count(request.num_frames)
    latent_frames = 1 + (request.num_frames - 1) // 4
    num_chunks = latent_frames // 3
    history = create_kv_cache(num_chunks)
    noise = sample_noise(frames=latent_frames, generator=rng)

    for chunk in range(num_chunks):  # 外层：沿视频时间推进
        camera = prepare_camera(request.camera_actions[chunk])
        cond = prepare_condition(text, image, camera, chunk)
        start = 3 * chunk
        latent = noise[:, :, start:start + 3]  # [B, C, T, H, W]，沿时间维切片

        for step in schedule:  # 内层：对同一个 Chunk 去噪 4 次
            prediction = probe(latent, step.timestep, cond, history)
            latent = dmd_update(latent, prediction, step, rng)

        clean_forward_and_commit(latent, timestep=0, cond=cond, history=history)
        yield decoder.decode(latent)
```

#### 跟踪一次输出

第一次执行到 `yield` 时，用户收到帧 0–8。恢复执行后，外层循环进入 Chunk 1，取出前进动作和索引 3–5 的初始噪声。此时 History KV 和解码器仍保留 Chunk 0 的状态。

<LingBotFlow kind="ar" />

本例每个 Chunk 追加 4,680 个 Token。下表按完整保留历史、每个 Chunk 单独执行 Clean Forward 的路径统计。

| Chunk | 动作 | Probe | Clean Forward | 提交后历史 Token 数 | 输出帧索引 |
|---|---|---:|---:|---:|---|
| 0 | 静止 | 4 | 1 | 4,680 | 0–8 |
| 1 | 前进 | 4 | 1 | 9,360 | 9–20 |
| 2 | 右转 | 4 | 1 | 14,040 | 21–32 |

整个请求共 **12 次去噪、15 次 DiT 前向、3 次 KV 提交、3 次流式解码**。每个 Chunk 的前 3 次调度各执行一次 Probe。第 4 次调度先执行最后一次 Probe 和 DMD 更新，再执行 Clean Forward，所以 4 次调度共有 5 次 DiT 前向。

#### 如何把双层循环交给推理框架？

上面的生成器在每个 Chunk 末尾交付结果。若要在两次去噪之间检查取消信号，框架还需要在每个 Step 后拿回控制权。为此，nano 把循环中的位置和计算状态分别保存起来。

<LingBotFlow kind="loop-runtime" />

例如，Chunk 1 的第二次去噪完成后，Stage 记住下一步是 `(chunk_idx=1, step_in_chunk=2)`。Runner 通过 Session 的模型状态保留更新后的 Latent，Cache 里仍只有 Chunk 0 的历史。下一次调度直接执行第三次去噪。


### 2.2 从提交到最后一帧

现在把请求中预设的右转改为实时输入。nano 计划在每个 Chunk 开始时锁定条件。Chunk 1 去噪期间收到右转指令，Chunk 2 才应用。前 2 个 Chunk 输出后保留请求，最后一个 Chunk 返回时释放状态。

<WorldSequence />

<div id="放大一块-四步去噪-五次前向，" style="scroll-margin-top: 100px"></div>
<div id="放大一块-四步去噪-五次前向" style="scroll-margin-top: 100px"></div>

### 2.3 每个 Chunk 为什么需要五次前向？ {#chunk-forward}

第四次预测计算的 KV 对应更新前的 Latent。调度器完成最后一次更新后，[LingBotDMDBlockRunner](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/dmd_block.py)用干净 Latent 再执行一次前向，只提交一次历史 KV。流式 VAE 同时保留自己的时序特征，供下一个 Chunk 解码。

### 单步演示 {#demo}

<WorldFigure kind="demo" />

因果 VAE 首次解码单独处理首帧，后续每个 Latent Frame 还原 4 帧。解码器跨 Chunk 保留时间卷积特征，避免每个 Chunk 都重复首帧初始化。演示只模拟执行顺序，未加载权重。

## 3. 推理框架需要解决的问题

按上面的 33 帧示例，第 4 次调度完成去噪、历史提交和解码，用户收到前 9 帧。此时还差 24 帧。**下一步该从哪里继续？** 模型已经算出了当前 Chunk，框架还要记住生成进度、保留场景历史，并决定下一条相机指令何时生效。

以下按 nano 的目标架构说明各组件如何协作。开发中的 Runner 已接通 KV 分配、逐步绑定和释放。LingBot-World 的模型计算仍待接入。

### 3.1 如何一边生成，一边交付？ {#m2-runtime}

在 Omni 中，**Stage 是框架可以调度的执行单元**。LingBot-World 的多个 Chunk 可以由同一个 Stage 连续生成。Orchestrator 每轮调用一次有待处理请求的 Stage。Stage 每次推进一个去噪 Step，收到 Runner 的结果后，按下表决定下一步。

<LingBotFlow kind="request-progress" />

| 执行结果 | Stage 的下一步 |
|---|---|
| 当前 Chunk 还要去噪 | 保持 Chunk 编号，推进 Step，暂不输出 |
| 当前 Chunk 完成，后面还有 Chunk | 交付已解码帧，切换到下一个 Chunk，从 Step 0 开始 |
| 最后一个 Chunk 完成 | 标记请求结束，释放资源，交付最后一批帧 |

Runner 在解码后返回 `chunk_finished=True`。Stage 用 `chunk_idx + 1 == num_chunks` 判断请求是否结束。例如第一次输出时，`0 + 1 < 3`，因此用户能收到前 9 帧，输出上的 `finished` 仍为 `False`。

#### 一次调度由谁完成？

Stage 发出请求 ID、Chunk 编号和 Step 编号。**Runner** 找到这个请求的状态，调用 **Pipeline** 执行模型计算。Pipeline 通过 **Cache** 读取前面 Chunk 的 Attention 历史，完成后把结果经 Runner 返回给 Stage。

<LingBotFlow kind="roles" />

#### Stage 如何把一步计算交给 Runner？

以请求 A 为例。第 5 次调度准备生成 Chunk 1。Stage 从请求进度中取出 `(A, 1, 0)`，表示请求 A、Chunk 1、Step 0。Engine 将命令交给执行后端。nano 单卡路径由 Runner 直接实现 Executor 接口。

<LingBotFlow kind="dispatch" />

这一步返回 `chunk_finished=False`，Stage 将下一条命令推进到 `(A, 1, 1)`。直到第 8 次调度，Runner 才返回 Chunk 1 的 12 帧。

#### 为什么把执行后端单独抽象出来？

Stage 需要知道这一步是否完成了当前 Chunk，以及有没有可交付的输出。把后端操作固定下来，以后将计算分发到多个设备时，Stage 仍能发送相同的命令、读取相同的结果。

<LingBotFlow kind="executor-api" />

### 3.2 下一步如何接着上一次计算？ {#m2-binding}

假设请求 A 已生成前 9 帧，请求 B 刚提交。两者可以复用同一套模型权重，但 B 的第一帧不应该看到 A 的场景。Runner 为每个请求建立独立的 **Session**，用请求 ID 找回它。

#### Runner 如何找到正确的状态？

<LingBotFlow kind="runner-tree" />

**Model State** 保存模型继续计算所需的数据，**KV State** 指向已提交的历史。**Expected Position** 用于校验命令顺序。若 Runner 预期执行 `(1, 0)` 却收到 `(1, 1)`，它会拒绝跳过第一步。

图中 A、B 展示 Runner 的隔离能力。nano 当前的 Stage 每次只调度一个活跃请求。

| 需要恢复什么 | 用途 | 保留多久 |
|---|---|---|
| 当前 Latent、Timestep | 继续上一次去噪 | 当前 Chunk |
| 相机轨迹、文本条件 | 确定视角和画面内容 | 跨 Chunk 保留，按条件更新 |
| Self-Attention 的 Key 和 Value（KV） | 让新 Chunk 读取已有场景 | 保留可见历史 |
| VAE 时序特征 | 让解码器接着上一帧输出 | 跨 Chunk 保留到请求结束 |

#### 共享 Pipeline 如何只访问当前请求的 KV？ {#kv-binding-scope}

第 5 次调度要为 A 生成 Chunk 1。Runner 已经找到了 A 的 Session，但执行去噪的 Pipeline 只有一份。如果上次计算留下的 KV 引用没有清除，下次执行 B 时就可能读到 A 的场景。

**KV 的所有权属于 Session，KV 的临时访问权通过 Binding 提供给 Pipeline，Binding 的生命周期由 Runner 控制。**

<LingBotFlow kind="step-binding" />

#### 一次 Step 中，绑定何时生效、何时解除？

Runner 用 Python 的 `with` 限定绑定范围。对声明了 KV 能力的 Pipeline，Runner 在校验命令顺序后进入下方的绑定范围。未声明这一能力时，Runner 跳过绑定，照常执行模型。

```python
session = sessions[command.req_id]
with pipeline.bind_ar_diffusion_state(session.req_id, session.kv_state):
    return execute_pipeline_step(session, command)
```

<LingBotFlow kind="binding-scope" />

1. **进入**。默认绑定实现检查 Session ID 和重复绑定，再令 `pipeline._kv_state = session.kv_state`。两者指向同一个对象，无需复制 K、V Tensor。
2. **执行**。准备条件、去噪和采样更新都能访问这份历史。Chunk 末步还会在同一次绑定中提交 Clean KV 并解码。
3. **退出**。即使在 `with` 内直接 `return`，Python 也会先执行清理，将 `pipeline._kv_state` 设回 `None`。若模型抛出异常，Runner 在解绑后回收失败的 Session。

**解绑后，下一步还能读到什么？** 第 5 次调度只做了一次预测。第 6 次调度重新绑定 A 时，仍能读取 Chunk 0 的 4,680 个 Token。只有[释放请求](#m2-runner)才会回收这份 Cache。

nano 通过可选的 `ARDiffusionKVCapability` 约定绑定入口。默认实现只允许同一个 Pipeline 同时绑定一个 Session，适用于同步执行。

#### 哪些计算交给模型实现？

Runner 只安排调用时机。Pipeline 实现条件编码、去噪、采样更新和解码。接口按调用时机分成三组。

<LingBotFlow kind="pipeline-steps" />

以第 5 次调度为例，Pipeline 先准备 Chunk 1 的相机条件并取出对应的初始噪声切片，再执行一次预测并更新 Latent。第 6 次调度直接从更新后的 Latent 继续，重复准备噪声会丢失上一步的结果。

### 3.3 开始生成前，如何为历史预留显存？ {#m2-spec}

**每个 Chunk 的 KV 占多少空间，由模型结构和视频尺寸决定。总共预留几个 Chunk，由请求长度决定。** Runner 在初始化 Session 时才把这两项合起来。

#### Runner 从哪里获得 Chunk 数量？

用户提交的是 `num_frames=33`。按 nano 的接入设计，LingBot-World 适配层负责校验帧数，按[第 2.1 节](#_2-1-ar-diffusion-推理机制)的 VAE 和 Chunk 规则换算出 `num_chunks=3`，再把它和每个 Chunk 的去噪步数写入 `StagePayload.metadata`。这一步模型适配仍待实现。下面只展示与调度有关的字段。

```python
metadata = {
    PayloadMetaKeys.NUM_CHUNKS: 3,           # 请求总长度，单位为 Chunk
    PayloadMetaKeys.NUM_INFERENCE_STEPS: 4,  # 每个 Chunk 的去噪次数
}
```

<LingBotFlow kind="chunk-capacity" />

| 时机 | 谁读取什么 | 用于什么 |
|---|---|---|
| 请求入队 | Stage 从 Metadata 读取 `num_chunks=3` 和 `num_inference_steps=4` | 确认两者均为正整数。前者用于判断请求是否结束，后者用于核对 Chunk 是否按预期完成 |
| 请求首次执行 | Stage 将保留了这些字段的 Payload 经 Engine 交给 Runner | Runner 从同一份请求参数读取 `num_chunks`，计算连续 KV 的容量 |
| 每次执行 Step | Runner 从命令读取请求 ID 和当前两个索引 | 查找 Session、校验顺序，复用已分配的 Cache |

通用 Stage 在缺少 `num_chunks` 时默认生成 **1 个 Chunk**。即使请求另有 `num_frames=33`，Stage 和 Runner 也不会自动换算出 3。动作列表的长度同样不参与调度计算。

#### 每个 Chunk 的规格从哪里来？

在当前固定分辨率方案中，Runner 初始化时先检查 Pipeline 是否支持 KV 管理。若支持，Runner 调用 Pipeline 的 `ar_diffusion_kv_cache_spec()`。Pipeline 根据 Transformer 配置、VAE 压缩倍率和 Patch 尺寸构造 `ARDiffusionKVCacheSpec`。多个请求可共享这份规格，各自的 K、V Tensor 单独分配。下面按 480 × 832、BF16、单卡保留全部历史计算。

<LingBotFlow kind="spec-fields" />

| 推导步骤 | 计算 | 结果 |
|---|---|---|
| 每个 Latent Frame 有多少 Token？ | VAE 空间压缩 8 倍，再按 2 × 2 划分 Patch | 30 × 52 = 1,560 |
| 每个 Chunk 追加多少 Token？ | 3 × 1,560 | 4,680 |
| 每个 Token 保存多少 KV？ | K 和 V × 40 层 × 40 个头 × 128 维 × 2 字节 | 800 KiB |
| 33 帧需要多少历史空间？ | 3 个 Chunk × 4,680 × 800 KiB | 约 10.71 GiB |

Runner 将 `capacity_tokens = num_chunks × spec.tokens_per_chunk`、Spec 和设备传给 `DenseVideoKVCache`。Cache 分别为 K、V 分配形状为 `[40, 14040, 40, 128]` 的 Tensor，四个维度依次是层数、Token 容量、KV Head 数和每头维度。

**预留容量和可读历史是两个量**。初始化时已预留 14,040 个 Token 的空间，但 `committed_tokens` 仍为 0。

**实时输入也可以有固定长度。** 按实时控制方案，用户在这 33 帧生成期间改变视角时，预留容量保持不变。若要一直生成到用户主动停止，还需调整[存储策略](#_3-7-长请求怎样控制显存)和 Stage 的结束条件。

#### 规格、状态和存储如何连接？

Session 通过 KV State 访问 Cache。模型使用统一的读写接口（Protocol），具体的存储实现负责定位 K 和 V。这样将连续存储换成分页存储时，模型仍能沿用同一套提交规则。

<LingBotFlow kind="cache-tree" />

### 3.4 同一个 Chunk 算了五次，为什么历史只增长一次？ {#m2-commit}

生成 Chunk 1 时，Chunk 0 已经留下 4,680 个 Token。前四次预测（Probe）反复修改同一个 Chunk 的 Latent。如果每次都追加 KV，下一次预测就会把同一时间段的旧版本当成过去的场景。

#### Cache 需要提供哪些操作？

<LingBotFlow kind="video-kv" />

#### 哪一步改变可读历史？

<LingBotFlow kind="history-boundary" />

1. **读取历史**。四次 Probe 都用 `read` 读取 Chunk 0。每次预测产生的临时 KV 只供当次 Attention 使用。
2. **暂存写入**。最后一次去噪更新完成后，Pipeline 调用 `begin_chunk` 开启写入。在 Clean Forward 中，各层根据 Clean Latent 计算 KV，并通过 `write_layer` 暂存到 Chunk 1 的位置。
3. **统一提交**。40 层全部成功后，`commit_chunk` 将可读长度从 4,680 推进到 9,360。下一次 Attention 才能看到完整的 Chunk 1。

如果第 20 层写入失败，调用方用 `discard_chunk` 丢弃本次待提交的写入，可读长度仍为 4,680。这样每一层看到的历史都会结束在同一个 Chunk 边界。

### 3.5 什么时候可以释放资源？ {#m2-runner}

第 4 次调度结束时，Runner 解除临时绑定，Session 继续保存 KV 和 VAE 特征。第 12 次调度时，Stage 收到最后一个 Chunk 的结果，先构造输出，再经 Engine 通知 Runner 释放 Session，最后把输出返回给 Orchestrator。

<LingBotFlow kind="release-paths" />

如果用户取消仍在等待的请求，Stage 直接将它移出队列。此时 Runner 尚未创建 Session，也没有 KV 需要回收。

[查看 Runner 的接入设计与验收计划](./LingBot-World-integration#runner)

### 3.6 动作在去噪过程中到达怎么办？

按 nano 的实时控制设计，如果用户在 Chunk 1 的第二次去噪时按下右转，请求入口先把事件按请求 ID 暂存。Chunk 1 的四次预测和 Clean Forward 使用同一组相机条件。准备 Chunk 2 时再应用右转，因此最早改变的是第 22 帧（索引 21）。下图可以切换动作到达的时机。

<LingBotFlow kind="action-path" />

<WorldFigure kind="control" />

速度指令通常保留最新值，位姿增量需要按顺序合成。按 24 FPS 播放时，后续每个 Chunk 的 12 帧对应 500 ms 播放时长。实际计算耗时取决于设备和模型。等待 Chunk 边界和播放器缓冲都可能增加动作响应延迟。

### 3.7 长请求怎样控制显存？

当前 Dense Cache 在初始化时一次性分配全部容量。每次开启写入时，Cache 检查剩余空间能否容纳一个完整 Chunk。容量不足会报错。后续可以按以下两个维度扩展。

**窗口决定哪些历史可见，页表决定它们存在哪里。** Attention Sink 固定保留早期位置，滑动窗口保留近期位置。实际窗口大小和相机历史检索策略取决于模型配置。

<LingBotFlow kind="history-policy" />

<WorldFigure kind="pages" />

对单请求、单分支、各层布局相同的自注意力，设层数为 $L$，可见历史为 $F$ 个 Latent Frame，每帧 $P$ 个 Token，每层有 $H$ 个 KV 头，每头维度 $D$，每个元素占 $b$ 字节。历史 KV 的有效数据量为

$$
M_{KV} = 2 L F P H D b.
$$

系数 2 来自 K 和 V。分辨率增大时，每帧的 Patch 数 $P$ 增加。延长历史时，$F$ 增加。按需分页可以推迟分配，但保留全部历史时，占用仍随生成长度增长。要限制长期显存占用，还需决定哪些历史可淘汰，并在页池耗尽时执行回收或停止生成。

显存预算还要另计临时空间、文本 KV、相机历史、VAE 特征与物理页取整开销。排查显存增长时，应分别记录已生成的总帧数和仍驻留在缓存中的帧数。

## 4. 工程与抽象 {#architecture}

| 职责 | 核心问题 | 当前验证范围 |
|---|---|---|
| [调度与执行](#runtime-m1) | 如何执行一步、返回一个 Chunk、结束一个请求？ | 已用测试 Pipeline 验证调度和输出时机 |
| [请求上下文的保存与恢复](#runtime-m2) | 如何找回上次的计算状态和已提交历史？ | 已用两层 CPU Attention 验证真实 KV 读写和回收 |
| [模型适配](#runtime-m3) | 如何接入相机条件、DiT、DMD 与流式 VAE？ | 待实现，先对齐固定轨迹，再验证实时输入 |

### 总体架构：从 User Request 到 Video Chunk {#nano-runtime}

<LingBotFlow kind="runtime" />

图中 `LocalExecutor` 代表单卡执行路径，nano 由 Runner 直接实现 Executor 接口。虚线连接的 `DistributedExecutor` 和 `PagedVideoKVCache` 留作扩展。下方的 LingBot-World 模型适配层待实现。

### 4.1 调度与执行 {#runtime-m1}

[第 2 节的双层循环](#_2-1-ar-diffusion-推理机制)每完成一个 Chunk 才交出控制权。Stage 将循环位置保存在 `CausalDiffusionRequestState` 中，让 Orchestrator 每次调用 Stage 时只推进一个去噪 Step。

#### 一条命令如何往返？

| 顺序 | 组件 | 以第 6 次调度为例 |
|---|---|---|
| 1 | `CausalDiffusionStage` | 从请求 A 的进度生成 `StepCommand(A, 1, 1)`，执行 Chunk 1 的第二次预测 |
| 2 | `ARDiffusionEngine` | 通过 [Executor 接口](./LingBot-World-integration#executor) 将命令交给单卡 Runner |
| 3 | `ARDiffusionModelRunner` | 按 A 查找 Session，校验位置，调用 Pipeline 完成预测和 Latent 更新 |
| 4 | `ARDiffusionStepResult` | Runner 返回 `chunk_finished=False`，没有输出 Payload |
| 5 | `CausalDiffusionStage` | 将下一步更新为 `(1, 2)`，本轮向 Orchestrator 返回空列表 |

第 8 次调度时，Pipeline 完成 Chunk 1 的最后一次更新和解码。Runner 返回 `chunk_finished=True` 和 Payload。Stage 交付帧 9–20，保留 Session，下一次从 `(2, 0)` 开始。

#### 哪些职责可以跨模型复用？

<ARDiffusionArchitecture />

`ARDiffusionPipelineProtocol` 约定 Runner 可以调用哪些方法。运行时 Runner 直接调用具体 Pipeline。图中的 Vidu S3 和 DreamZero 是候选适配对象。

### 4.2 请求上下文的保存与恢复 {#runtime-m2}

第 5 次调度结束时，请求 A 已完成 Chunk 1 的第一次去噪。第 6 次调度只收到 `(A, 1, 1)`，命令里没有 Latent，也没有 KV Tensor。**Runner 如何让共享的 Pipeline 从上一步继续计算？**

#### 用请求 ID 找回 Session

首次执行 A 时，Runner 调用 `pipeline.initialize_state(payload)` 创建 Model State，为 A 分配 KV Cache，并把两者关联到同一个 `ARDiffusionSession`。之后每次执行，Runner 用 `req_id` 查表取回这个对象。这里的恢复发生在同一进程、同一请求的两次调度之间。

<LingBotFlow kind="resume-request" />

| Session 字段 | 第 6 次调度开始时保存的内容 | Runner 如何使用 |
|---|---|---|
| `expected_position` | 下一条合法命令的位置 `(1, 1)` | 与 Stage 发来的 Chunk、Step 索引核对，防止跳步或重复执行 |
| `model_state` | 第一次去噪更新后的 Latent、下一时间步、当前相机条件，以及跨 Chunk 保留的 VAE 特征 | 作为参数传入 Pipeline，模型直接更新这份状态 |
| `kv_state` | A 的 Cache 引用和可读历史长度。此时只有 Chunk 0 的 4,680 个 Token | 在本次 Step 内绑定到 Pipeline，供各层 Attention 读取 |

#### 显式传入 Model State，临时绑定 KV State

```python
session = sessions[command.req_id]
check_position(command, session.expected_position)

with pipeline.bind_ar_diffusion_state(session.req_id, session.kv_state):
    state = session.model_state
    prediction = pipeline.denoise_step(state)
    chunk_finished = pipeline.step_scheduler(state, prediction)
```

这段伪代码只展开第 6 次调度。它位于 Chunk 中间，因此沿用上一步的 Latent 和相机条件。退出绑定时，Pipeline 清空临时 KV 引用，Session 继续持有更新后的模型状态和原来的 Cache。

#### 哪些状态每步更新，哪些只在 Chunk 末尾更新？

| 调度结束时 | 下次执行位置 | Model State | 已提交历史 |
|---|---|---|---:|
| 第 5 次 | `(1, 1)` | Chunk 1 第一次更新后的 Latent | 4,680 Tokens |
| 第 6 次 | `(1, 2)` | Chunk 1 第二次更新后的 Latent | 4,680 Tokens |
| 第 8 次 | `(2, 0)` | Chunk 1 已解码，保留 VAE 特征供下一次解码使用 | 9,360 Tokens |

第 8 次调度中，Runner 在解除绑定前调用 `post_decode`，Pipeline 完成 Clean Forward、提交历史并解码。第 9 次调度才调用 `prepare_next_chunk`，为 Chunk 2 取出新的噪声切片和相机条件。

<LingBotFlow kind="runner" />

#### 从存储规格到资源释放

| 抽象 | 谁负责 | 何时生效 |
|---|---|---|
| [KV 规格与容量](#m2-spec) | Pipeline 提供 `ARDiffusionKVCacheSpec`，Runner 从请求读取目标 Chunk 数 | Runner 初始化时获取规格，请求首次执行时分配 `DenseVideoKVCache` |
| [Session 与绑定](#kv-binding-scope) | Session 持有 `ARDiffusionKVState`，Runner 通过 `ARDiffusionKVCapability` 让 Pipeline 临时访问它 | 每步进入时绑定，正常返回或异常退出时解绑 |
| [读写与提交](#m2-commit) | Pipeline 决定何时写入，`VideoKVCache` 规定读写接口，Dense 实现检查各层是否写齐 | Probe 只能读已提交历史，Clean Forward 逐层暂存，全部成功后统一提交 |
| [资源回收](#m2-runner) | Runner 关闭模型状态并释放 Cache | 请求完成、取消、执行失败或关闭执行后端时 |

#### 如何验证读到的确实是上一段历史？

开发工作区的 `tests/test_ar_diffusion_integration.py` 用两层 CPU Attention 跑通同一条调度路径。每次 Clean Forward 保存一份独立的 K、V 快照。后续每次前向都把 Cache 返回的历史与这些快照逐层、逐元素比较。

| 输入规模 | 每个 Chunk 的 Token 数 | 三次提交后的可读 Token 数 |
|---|---:|---|
| CPU 测试，4 Tokens / Latent Frame | 12 | 12 → 24 → 36 |
| 480 × 832 模型设计值，1,560 Tokens / Latent Frame | 4,680 | 4,680 → 9,360 → 14,040 |

CPU 测试记录了 12 次 Probe、3 次 Clean Forward 和 3 次提交。测试用简化采样和解码产生 9、12、12 帧，验证了数据流和输出形状。真实画面的数值与时序连续性需要在接入真实模型后验证。

### 4.3 模型适配 {#runtime-m3}

普通扩散的 [DiffusionTransformerProtocol](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/diffusion_stage.py) 描述一次主干前向。LingBot-World 还要在首个 Chunk 编码条件、在后续 Chunk 更新相机、在末步提交历史并连续解码。这些操作由模型适配层实现，Stage 继续使用相同的单步命令和结果。

<LingBotFlow kind="pipeline" />

#### 第一步：将模型配置和用户请求交给框架

- `LingBotWorldEngine` 负责装配 Pipeline 和 Stage。适配层将 33 帧换算成 3 个 Chunk，把目标长度和每个 Chunk 的去噪步数写入 `StagePayload.metadata`。
- `LingBotWorldPipeline` 根据模型配置和输入尺寸声明 KV 规格，并提供绑定入口。DiT 的每层 Attention 从绑定状态中取得当前层的历史，遵循 VideoKVCache 的读写与提交规则。

#### 第二步：实现 Pipeline 的七个方法

| nano Pipeline 接口 | 调用边界 | LingBot-World 的实现职责 |
|---|---|---|
| `initialize_state` | 请求首次执行时 | 根据 Payload 创建独立的模型状态，交给 Runner 存入 Session |
| `prepare_encode` | 首个 Chunk 的 Step 0 | 编码文本和图像，准备 Chunk 0 |
| `prepare_next_chunk` | 每个后续 Chunk 一次 | 读取最新相机条件，选取当前噪声切片 |
| `denoise_step` | 每次预测 | 调用 DiT，读取已提交历史 |
| `step_scheduler` | 每次预测后 | 更新 Latent，向 Runner 返回本轮去噪是否完成 |
| `post_decode` | 当前 Chunk 去噪完成 | 提交干净 KV，推进流式 VAE 并返回视频 |
| `close_session` | 结束、取消或异常 | 清理模型侧状态，Runner 回收缓存资源 |

#### 第三步：用相同请求验证模型行为

先固定首帧、初始噪声和相机轨迹，检查每个 Chunk 的 Latent、提交的 KV 和解码帧。再只改变 Chunk 2 的相机动作，验证前两个 Chunk 保持不变、第三个 Chunk 的预测发生变化。最后将预设动作换成运行时输入，检查动作是否在约定的 Chunk 边界生效。

[上游 Pipeline](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/pipeline.py) 与 [DMD Block](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/dmd_block.py) 提供模型计算的参考实现。14B 权重的逐层数值对齐属于后续里程碑。

## 5. 如何接入一个 Pipeline {#pipeline-integration}

### 5.1 Config 层：哪些参数决定 KV 规格和容量？ {#pipeline-config}

接入 `LingBotWorldPipeline` 时，先确定两个量。**每个 Chunk 写入多少 Token** 由模型结构和运行分辨率决定。**一个请求需要保存多少个 Chunk** 由请求帧数、VAE 时间压缩倍率和 Chunk 长度决定。

下图是 nano 的接入设计。模型侧的 Config、Pipeline 和 Request 待实现，Runner 与 Dense KV 已支持按请求分配。

```mermaid
flowchart TB
    subgraph Static["模型结构参数"]
        C["LingBotWorldConfig"]
        C --> L["num_layers"]
        C --> H["num_attention_heads"]
        C --> P["patch_size"]
        C --> F["frames_per_chunk"]
    end

    subgraph Runtime["运行参数"]
        R["Pipeline"]
        R --> RES["height / width"]
        R --> DT["dtype"]
        R --> DEV["device"]
    end

    subgraph Request["请求参数"]
        REQ["LingBotWorldRequest"]
        REQ --> PROMPT["prompt"]
        REQ --> SEED["seed"]
        REQ --> NF["num_frames"]
        REQ --> CAM["camera_actions"]
    end

    C --> SPEC["ARDiffusionKVCacheSpec"]
    RES --> SPEC
    DT --> SPEC
    NF --> NC["num_chunks"]
    SPEC --> RUN["ARDiffusionModelRunner"]
    NC --> RUN
    RUN --> CACHE["DenseVideoKVCache"]

    style C fill:#dbeafe,color:#111
    style R fill:#ede9fe,color:#111
    style REQ fill:#ffedd5,color:#111
    style SPEC fill:#fef3c7,color:#111
    style CACHE fill:#dcfce7,color:#111
```

#### 从 Checkpoint 读取模型结构

`LingBotWorldConfig` 只描述模型结构。读取 [Transformer 配置](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers/blob/59cccf49f2d2dd27418ae7a04b82b10868d455c2/transformer/config.json)和 [VAE 配置](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers/blob/59cccf49f2d2dd27418ae7a04b82b10868d455c2/vae/config.json)即可确定下列参数，无需加载权重。

| 来源 | 14B 配置 | 在 nano 中的用途 |
|---|---|---|
| Transformer | `num_layers=40`，`num_attention_heads=40`，`attention_head_dim=128` | 推导 `hidden_size=5120`，单卡下每层保存 40 个 KV Head |
| Patch Embedding | `patch_size=(1, 2, 2)` | 时间维保持不变，每个 2 × 2 空间区域对应一个 Token |
| Causal DiT | `num_frames_per_block=3` | 对应框架的 `frames_per_chunk=3`，单位为 Latent Frame |
| VAE | 空间压缩 8 倍，时间压缩 4 倍 | 空间倍率用于计算 Token 数，时间倍率用于换算请求长度 |

#### Pipeline 初始化时声明 KV Spec

沿用 [vLLM-Omni 的规格推导方式](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/pipeline.py)，Pipeline 将 Config 与运行分辨率、KV dtype 合并。nano 首版按单卡、固定分辨率设计。Runner 初始化时调用一次 `ar_diffusion_kv_cache_spec()`，因此同一实例的请求共享一份 Spec。

下面是该方法的单卡伪代码。首版要求时间方向的 Patch 大小为 1，且空间尺寸能整除，避免向下取整丢失 Token。

```python
cfg = self.config
pt, ph, pw = cfg.patch_size
stride = cfg.vae_scale_factor_spatial
assert pt == 1
assert self.height % (stride * ph) == 0
assert self.width % (stride * pw) == 0

rows = self.height // (stride * ph)
cols = self.width // (stride * pw)
return ARDiffusionKVCacheSpec(
    num_layers=cfg.num_layers,
    num_kv_heads=cfg.num_attention_heads,
    head_dim=cfg.attention_head_dim,
    tokens_per_frame=rows * cols,
    frames_per_chunk=cfg.frames_per_chunk,
    dtype=self.dtype,
)
```

`dtype` 决定每个 KV 元素的字节数。`device` 在装配时传给 Runner，决定 Cache 分配在哪个设备上。两者都无需写入模型结构配置。

#### 请求到达后确定 Cache 容量

以 480 × 832 为例，Patch Grid 为 30 × 52，每个 Chunk 有 `30 × 52 × 3 = 4680` 个 Token。保持分辨率不变，只修改输出帧数，观察同一份 Spec 如何服务两个请求。

| 请求 | VAE 换算后的 Latent Frame 数 | 适配层写入的 `num_chunks` | Runner 分配的 `capacity_tokens` |
|---|---:|---:|---:|
| 33 帧 | (33 − 1) ÷ 4 + 1 = 9 | 9 ÷ 3 = 3 | 14,040 |
| 69 帧 | (69 − 1) ÷ 4 + 1 = 18 | 18 ÷ 3 = 6 | 28,080 |

首帧单独计数，后续每 4 帧对应一个 Latent Frame。适配层校验完整 Chunk 后，将数量写入 [StagePayload.metadata](#m2-spec)。Runner 读取该值，为每个 Session 独立分配 `DenseVideoKVCache`。改变 Prompt、Seed 或相机动作会改变生成内容，以上容量保持不变。

## 6. vLLM-Omni 的特性 {#_5-vllm-omni-的特性}

前面的 33 帧示例只需保存 3 个 Chunk。如果相机持续前进、转身，又回到起点，框架还要处理三个问题：**什么时候采用新动作，哪些历史值得保留，生成速度如何跟上播放？**

<LingBotFlow kind="omni-features" />

本节对照 [vLLM-Omni 5e59ee8df 的 LingBot-World 2.0 Recipe](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/recipes/Robbyant/LingBot-World-2.0.md)。以下区分单卡默认配置、可选部署方案和实验功能。

### 6.1 单 Stage 与分步执行 {#单-stage-与分步执行}

[模型拓扑](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/model_executor/models/lingbot_world/pipeline.py)只声明一个 Diffusion Stage。Chunk 间的自回归由视频 Pipeline 自己推进，因此无需为这个模型另设语言模型 ARStage。启用 Stepwise 后，一个长请求可以多次返回视频。

<WorldFigure kind="stage" />

| 执行位置 | 输入与职责 | 交给下一步的结果 |
|---|---|---|
| Omni / AsyncOmni 与 Orchestrator | 接收请求，路由到 Stage 0 | 请求 ID、采样配置和多模态输入 |
| ARDiffusionEngine 与 Executor | 按部署配置组织单步执行，分发到对应设备 | 当前 Step 的执行任务 |
| ARDiffusionModelRunner | 根据请求 ID 管理 Session，按显存预算管理缓存并绑定当前视图 | 模型状态与当前可见的 KV |
| LingBotWorldCausalDMDPipeline | 组织条件编码、预测、DMD 更新及解码 | 未完成时保留状态，Chunk 完成时返回增量结果 |

[Stepwise 部署文件](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/deploy/lingbot_world_v2_stepwise.yaml)需要显式选择。其单卡基线为 BF16、Eager、480 × 832、4 步采样，开启 `step_execution` 和 `streaming_output`。该配置只有一个副本，`max_num_seqs=1`，一次只推进一个活跃序列。Session 管理本身不代表支持多请求连续批处理。

### 6.2 模型计算与增量解码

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

### 6.3 分页 KV 与状态绑定 {#分页-kv-与状态绑定}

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

[第 3.7 节](#_3-7-长请求怎样控制显存)展示了窗口与页表的分工。

按 480 × 832、40 层、40 个 KV Head、BF16 计算，完整保存 40 个 Chunk 约为 **142.82 GiB**，6 个 Chunk 的逻辑 KV 约为 **21.42 GiB**。这是张量体积估算，实际峰值还受页池、临时空间、模型权重和其他缓存影响。

[分页后端](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/docs/design/feature/ar_diffusion_kv_backends.md)用页表把逻辑位置映射到物理页，回收不再需要的页。窗口限制参与计算的历史数量，分页负责这些数据的存放与复用。只做分页、保留全部历史时，数据量仍会随请求增长。

### 6.4 WorldKV · 相机回到旧位置时如何找回历史？ {#worldkv}

假设相机在 Chunk 12 经过一扇门，到 Chunk 39 又转身看向这里。Chunk 12 已离开近期窗口，也不属于 Sink。实验性的 [WorldKV](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/vllm_omni/experimental/ar_diffusion/worldkv.py) 允许模型根据相机位姿检索这段历史。

<LingBotFlow kind="world-memory" />

1. **写入**。Sink 之后的 Chunk 完成提交时，系统把 KV 复制到 CPU Bank，用该 Chunk 中间帧的相机位姿建立索引。
2. **检索**。准备新 Chunk 时，只考虑已离开可见窗口的候选，按平移与旋转距离排序，在预算内选择完整 Chunk。
3. **组装**。检索结果保留原始时间位置，与 Sink、近期历史和当前 KV 一起参与 Attention。可选压缩和异步预取分别减少存储量和等待时间。

该版本的 [WorldKV 使用限制](https://github.com/vllm-project/vllm-omni/blob/5e59ee8df3a3f13289a79ac65bf22a0bdf5c3055/docs/design/feature/realtime_ar_diffusion.md#experimental-worldkv-memory-for-lingbot-world)包括单 Rank、单序列、Eager 和 Clean Latent 提交。它需要显式开启，不能直接套用上一节的原生窗口预算。

### 6.5 离线回放与实时控制 {#离线回放与实时控制}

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

### 6.6 性能优化与部署条件 {#omni-optimization}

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

## 7. nano 的特性与接入计划 {#_6-nano-的特性与接入计划}

**下一步先让小型 LingBot-World Transformer 读取当前 Session 的历史 KV。** 第 4 节的 CPU 测试已验证调度和存储，接下来要验证真实的相机调制、Attention 和 DMD 更新能否产生正确的下一段 Latent。

<LingBotFlow kind="nano-plan" />

### 7.1 当前实现与上游的差距

下表限定在 LingBot-World 路径，包含本地开发工作区的实现。仓库中已有的 LingBot-Video 适配属于另一个模型。

| 能力 | nano 已验证 | 接入 LingBot-World 还缺什么 |
|---|---|---|
| 调度与执行 | Stage、Engine、本地 Runner、Step 命令与逐 Chunk 返回 | 具体模型入口、请求参数转换与 Pipeline 装配 |
| Session 与历史 | KV 规格、Dense 存储、绑定、逐层写入、提交、异常与取消回收 | 真实各层 K/V、窗口读取、分页与设备显存预算 |
| 模型计算 | 两层 CPU Attention 读写真实 Tensor，采样与解码简化 | Checkpoint 加载、UMT5、首帧编码、相机调制、Causal DiT、DMD |
| 视频输出 | 通过 StagePayload 传递帧，Orchestrator 返回 OmniOutput | VAE 时序缓存、增量解码、视频编码与 fMP4 传输 |
| 实时交互 | 通用请求更新接口已预留 | 动作脚本、运行时事件队列、相机位姿积分、播放反馈 |
| 性能与验证 | CPU 回归、Stage 计时、理论 KV 字节估算 | GPU 峰值显存、上游数值对齐、实时延迟与视频质量评测 |

### 7.2 先接通最小模型计算路径

先固定输入和相机轨迹，在 CPU 上缩小网络宽度和深度。建议使用 2 层、4 个头、每头 32 维，隐藏维度为 128。保留每个 Chunk 的 3 个 Latent Frame、4 次预测和一次 Clean Forward。

<LingBotFlow kind="mini-world-path" />

| 步骤 | 需要实现 | 如何判断正确 |
|---|---|---|
| 配置与状态 | 从模型配置推导 KV Spec，为每个请求保存 Latent、时间步、条件和随机数生成器 | 核对 Patch 数、Attention 头数及 K/V 形状 |
| Transformer | 按层接入 Self-Attention、文本 Cross-Attention、时空位置编码和相机调制 | 固定噪声，只改相机条件，预测应改变且保持有限值 |
| DMD 与历史 | 用实际时间步更新 Latent，最后一次前向逐层写回 Dense KV | 3 个 Chunk 共 12 次调度、15 次 DiT 前向、3 次提交。改变历史 K/V 会改变后续预测 |
| 流式解码 | 为每个 Session 保存 VAE 时序特征 | 新增帧数依次为 9、12、12，并与同条件整段解码对齐 |
| 真实权重 | 加载官方 14B Checkpoint，对齐文本、图像和相机预处理 | 固定初始噪声及重加噪顺序，逐层比较预测、Clean Latent、历史 KV 和 RGB 帧 |

### 7.3 从固定轨迹扩展到实时服务

| 顺序 | 设计选择 | 验收重点 |
|---|---|---|
| 限制历史长度 | 先实现 Sink、Sliding Window 和 Scratch KV，再考虑环形缓冲、页分配、页表与 Paged Attention | 第一次淘汰前后逐层核对历史位置。使用相同窗口和掩码比较连续与分页结果 |
| 接收实时动作 | 让预设脚本与实时事件共用位姿积分和相机编码，按请求 ID 暂存事件，在 Chunk 边界取用 | 只在 Chunk 1 中途注入右转，前两段保持一致，Chunk 2 首次响应 |
| 交付与播放 | 将增量帧接到 WebSocket，按客户端播放反馈限制提前生成量 | 记录事件到达、条件生效、首个受影响帧显示三个时刻 |
| 定位性能瓶颈 | 先测文本与相机投影复用，再评估编译、CUDA Graph、FP8、Ulysses SP 和 VAE 分片 | 每次只改变一项配置，同时对比数值误差、延迟和峰值显存 |
| 探索长期记忆 | 视角回访时评估 WorldKV，再测试压缩、CPU 存储和异步预取 | 使用相同往返轨迹，比较重访画面一致性、检索开销与主机内存 |

::: details 按 Step 调度，按 Chunk 输出

Stage 首次执行请求时，把入队时保留的 Payload 交给 Engine 初始化 Session。之后每轮只发送一步命令。下面的伪代码展示正常路径，省略步数校验、取消和异常处理。

```python
result = engine.execute_step(state.make_command())
if not result.chunk_finished:
    state.step_in_chunk += 1
    return []

finished = state.chunk_idx + 1 == state.num_chunks
output = make_stage_output(result.payload, state.chunk_idx, finished)
if finished:
    engine.release_request(state.req_id)
else:
    state.chunk_idx += 1
    state.step_in_chunk = 0
return [output]
```

`make_stage_output` 表示用当前 Chunk 编号封装结果。对标记为最终输出的 Stage，Orchestrator 从 Payload 取出视频和帧率，连同 `chunk_idx`、`finished` 一起返回。前两次输出的 `finished=False`，第三次为 `True`。

实时输入还需接通 `BaseStage.update_request()` 与模型侧的动作处理。按[第 3 节](#m2-runtime)的设计，请求入口先记录事件，Pipeline 在准备下一个 Chunk 时取用。

:::

### 7.4 单卡性能预算与误差定位

用 `trace_summary()` 检查 Stage 步数和耗时。另记录首个 Chunk 的输出延迟（TTFC）、P95 Chunk 延迟、峰值显存与动作到画面延迟。以 24 FPS 播放时，后续每个 Chunk 12 帧，平均交付间隔需控制在 **500 ms 以内**。动作延迟还包含等待生效和播放缓冲。

14B 参数按 BF16 粗估仅权重约 26 GiB，未计入文本编码器、VAE、KV 和临时张量。单卡验证应先测峰值显存，再确定分辨率和历史长度。

#### 如何定位差异

- **Chunk 0 就不一致**：先核对首帧预处理、相机坐标系和初始噪声。上游有限长度请求先生成完整初始噪声再逐个 Chunk 切片，重加噪也使用同一个生成器。仅固定 Seed 不能保证两条路径的随机数顺序相同。
- **从 Chunk 1 开始偏离**：逐层比较第一次提交的 KV、时间偏移和下一个 Chunk 的相机条件。若 Latent 一致但像素在接缝处异常，再检查 VAE 解码状态。
- **超过窗口后才偏离**：记录每个逻辑位置对应的物理页，检查固定保留位置、最近窗口和相机历史选择。

下一步阅读 [接入设计与验收计划](./LingBot-World-integration)，核对 36 通道输入、每个 Chunk 4680 个 Token 的推导、显存估算器及 各阶段验收标准。
