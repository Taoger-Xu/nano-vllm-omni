---
description: LingBot-World 的请求调度、Session、KV Binding、历史提交与资源回收。
---

<script setup>
import LingBotFlow from './components/LingBotFlow.vue'
import ARDiffusionArchitecture from './components/ARDiffusionArchitecture.vue'
import LingBotJourney from './components/LingBotJourney.vue'
import WorldSequence from './components/WorldSequence.vue'
import WorldFigure from './components/WorldFigure.vue'
</script>

# LingBot-World 2.0 推理框架设计

## 1. 单 Stage 如何执行多个 Chunk？ {#topology}

[模型架构](./LingBot-World-model)决定了两层循环。nano 由 Stage 推进 Step，Runner 恢复 Session，Pipeline 执行一次模型计算。请求完成一个 Chunk 就可以返回一次输出。

<LingBotFlow kind="topology" />

<LingBotFlow kind="entry" />

### Stage 内部状态机 {#state-machine}

<LingBotFlow kind="lifecycle" />

<LingBotFlow kind="states" />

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

[三个 Chunk 的模型计算图](./LingBot-World-model#chunk-forward)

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

::: details 查看从用户请求到 KV Commit 的完整时序
<LingBotJourney />
:::

每个 Chunk 的 4 次调度包含 5 次前向，详见[Clean KV 写回与解码](./LingBot-World-model#chunk-forward)。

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

::: details 展开 Session 的模型状态、KV 状态与执行位置
<LingBotFlow kind="session-state" />
:::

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

**实时输入也可以有固定长度。** 按实时控制方案，用户在这 33 帧生成期间改变视角时，预留容量保持不变。若要一直生成到用户主动停止，还需调整[存储策略](#memory)和 Stage 的结束条件。

#### 规格、状态和存储如何连接？

Session 通过 KV State 访问 Cache。模型使用统一的读写接口（Protocol），具体的存储实现负责定位 K 和 V。这样将连续存储换成分页存储时，模型仍能沿用同一套提交规则。

<LingBotFlow kind="cache-tree" />

<LingBotFlow kind="dense-kv" />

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

[查看 Runner 如何恢复请求上下文](#runtime-m2)

### 3.6 动作在去噪过程中到达怎么办？

按 nano 的实时控制设计，如果用户在 Chunk 1 的第二次去噪时按下右转，请求入口先把事件按请求 ID 暂存。Chunk 1 的四次预测和 Clean Forward 使用同一组相机条件。准备 Chunk 2 时再应用右转，因此最早改变的是第 22 帧（索引 21）。下图可以切换动作到达的时机。

<LingBotFlow kind="action-path" />

<WorldFigure kind="control" />

速度指令通常保留最新值，位姿增量需要按顺序合成。按 24 FPS 播放时，后续每个 Chunk 的 12 帧对应 500 ms 播放时长。实际计算耗时取决于设备和模型。等待 Chunk 边界和播放器缓冲都可能增加动作响应延迟。

### 3.7 长请求怎样控制显存？ {#memory}

当前 Dense Cache 在初始化时一次性分配全部容量。每次开启写入时，Cache 检查剩余空间能否容纳一个完整 Chunk。容量不足会报错。后续可以按以下两个维度扩展。

**窗口决定哪些历史可见，页表决定它们存在哪里。** Attention Sink 固定保留早期位置，滑动窗口保留近期位置。实际窗口大小和相机历史检索策略取决于模型配置。

[滑动窗口与分页示意图](./LingBot-World-advanced#pages)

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
| [模型适配](#runtime-m3) | 如何接入相机条件、DiT、DMD 与流式 VAE？ | 已完成 Config、Model State 与 Patch Embedding，完整 Pipeline 待接入 |

### 总体架构：从 User Request 到 Video Chunk {#nano-runtime}

<LingBotFlow kind="runtime" />

图中 `LocalExecutor` 代表单卡执行路径，nano 由 Runner 直接实现 Executor 接口。虚线连接的 `DistributedExecutor` 和 `PagedVideoKVCache` 留作扩展。下方的 LingBot-World 模型适配层待实现。

### 4.1 调度与执行 {#runtime-m1}

[第 2 节的双层循环](#_2-1-ar-diffusion-推理机制)每完成一个 Chunk 才交出控制权。Stage 将循环位置保存在 `CausalDiffusionRequestState` 中，让 Orchestrator 每次调用 Stage 时只推进一个去噪 Step。

#### 一条命令如何往返？

| 顺序 | 组件 | 以第 6 次调度为例 |
|---|---|---|
| 1 | `CausalDiffusionStage` | 从请求 A 的进度生成 `StepCommand(A, 1, 1)`，执行 Chunk 1 的第二次预测 |
| 2 | `ARDiffusionEngine` | 通过 [Executor 接口](#executor) 将命令交给单卡 Runner |
| 3 | `ARDiffusionModelRunner` | 按 A 查找 Session，校验位置，调用 Pipeline 完成预测和 Latent 更新 |
| 4 | `ARDiffusionStepResult` | Runner 返回 `chunk_finished=False`，没有输出 Payload |
| 5 | `CausalDiffusionStage` | 将下一步更新为 `(1, 2)`，本轮向 Orchestrator 返回空列表 |

第 8 次调度时，Pipeline 完成 Chunk 1 的最后一次更新和解码。Runner 返回 `chunk_finished=True` 和 Payload。Stage 交付帧 9–20，保留 Session，下一次从 `(2, 0)` 开始。

#### 哪些职责可以跨模型复用？ {#executor}

<LingBotFlow kind="backend" />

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

<LingBotFlow kind="protocols" />

模型内部计算见[整体架构](./LingBot-World-model#architecture)。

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

<span id="pipeline-integration"></span>
<span id="pipeline-config"></span>

模型适配的第一步见 [LingBot-World 2.0 接入实战 · Config 层](./LingBot-World-practice#pipeline-config)。


[模型架构](./LingBot-World-model) · [推理框架设计](./LingBot-World) · [接入实战](./LingBot-World-practice) · [高级特性](./LingBot-World-advanced)
