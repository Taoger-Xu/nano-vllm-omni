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
| `seed` | 在请求开始时初始化随机数生成器，后续 Chunk 依次取样 |
| `camera_actions` | 本例按 Chunk 依次提供静止、前进、右转三个动作 |

#### Offline Replay · 离线动作回放 {#offline-replay}

本例在提交请求时就确定了全部相机动作。每个 Chunk 开始时，外层循环按索引读取 `request.camera_actions[chunk]`。例如，Chunk 2 的右转来自列表中的第三项。

<LingBotFlow kind="offline-replay" />

**流式输出和实时输入是两种独立的能力。** 本例用 `yield` 逐个返回 Chunk，但生成期间不会接收新动作。第 2.2 节将同一个右转动作改为用户在生成途中发出的指令。

#### 33 帧如何划分为 3 个 Chunk？

因果 VAE 单独处理首帧，剩余 32 帧每 4 帧对应 1 个 Latent Frame。因此需要 `1 + (33 − 1) / 4 = 9` 个 Latent Frame。每 3 个组成一个 Chunk，所有索引从 0 开始。

<LingBotFlow kind="frame-plan" />

#### 双层循环如何执行？

**外层推进视频时间，内层更新同一段画面。** 外层每次准备 3 个新 Latent Frame 的噪声和相机条件。内层用 4 次预测逐步去噪，始终读取同一份已提交历史。去噪结束后，再用最终的 Clean Latent 执行一次 Clean Forward，提交历史并解码。

下面的伪代码展开两个循环。`probe` 只读取历史，`clean_forward_and_commit` 合并了最后一次前向和逐层 KV 写入。条件切片、相机轨迹编码和 DMD 更新公式已省略。

```python
def generate(request):
    text = text_encoder(request.prompt)
    image = vae.encode(request.image)
    rng = Generator(seed=request.seed)
    history = create_kv_cache()
    decoder = StreamingVAEDecoder()
    schedule = dmd_schedule(request.num_inference_steps)

    latent_frames = 1 + (request.num_frames - 1) // 4
    num_chunks = latent_frames // 3  # 本例恰好整除

    for chunk in range(num_chunks):  # 外层：沿视频时间推进
        camera = prepare_camera(request.camera_actions[chunk])
        cond = prepare_condition(text, image, camera, chunk)
        latent = sample_noise(frames=3, generator=rng)

        for step in schedule:  # 内层：对同一个 Chunk 去噪 4 次
            prediction = probe(latent, step.timestep, cond, history)
            latent = dmd_update(latent, prediction, step, rng)

        clean_forward_and_commit(latent, timestep=0, cond=cond, history=history)
        yield decoder.decode(latent)
```

#### 跟踪一次输出

第一次执行到 `yield` 时，用户收到帧 0–8。恢复执行后，外层循环进入 Chunk 1，取出前进动作并采样新噪声。此时 History KV 和解码器仍保留 Chunk 0 的状态。

<LingBotFlow kind="ar" />

本例每个 Chunk 追加 4,680 个 Token。下表按完整保留历史、每个 Chunk 单独执行 Clean Forward 的路径统计。

| Chunk | 动作 | Probe | Clean Forward | 提交后历史 Token 数 | 输出帧索引 |
|---|---|---:|---:|---:|---|
| 0 | 静止 | 4 | 1 | 4,680 | 0–8 |
| 1 | 前进 | 4 | 1 | 9,360 | 9–20 |
| 2 | 右转 | 4 | 1 | 14,040 | 21–32 |

整个请求共 **12 次去噪、15 次 DiT 前向、3 次 KV 提交、3 次流式解码**。第 5 次前向与当前 Chunk 的第 4 次去噪在同一次调度内完成。

#### 如何把双层循环交给推理框架？

上面的生成器在每个 Chunk 末尾交付结果。若要在两次去噪之间检查取消信号，框架还需要在每个 Step 后拿回控制权。为此，nano 把循环中的位置和计算状态分别保存起来。

<LingBotFlow kind="loop-runtime" />

例如，Chunk 1 的第二次去噪完成后，Stage 记住下一步是 `(chunk_idx=1, step_in_chunk=2)`。Runner 保留更新后的 Latent，Cache 里仍只有 Chunk 0 的历史。下一次调度直接执行第三次去噪。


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

第 4 次调度完成去噪、历史提交和解码，用户收到了前 9 帧。此时还差 24 帧。**下一步该从哪里继续？** 模型已经算出了当前 Chunk，框架还要记住生成进度、保留场景历史，并决定下一条相机指令何时生效。

以下按 nano 的目标架构说明各组件如何协作。开发中的 Runner 已接通 KV 分配、逐步绑定和释放。LingBot-World 的模型计算仍待接入。

### 3.1 如何一边生成，一边交付？ {#m2-runtime}

在 Omni 中，**Stage 是框架可以调度的执行单元**。LingBot-World 的多个 Chunk 可以由同一个 Stage 连续生成。每次调度推进一个去噪 Step，Stage 根据返回结果做三个决定。

<LingBotFlow kind="request-progress" />

| 执行结果 | Stage 的下一步 |
|---|---|
| 当前 Chunk 还要去噪 | 保持 Chunk 编号，推进 Step，暂不输出 |
| 当前 Chunk 完成，后面还有 Chunk | 交付已解码帧，切换到下一个 Chunk，从 Step 0 开始 |
| 最后一个 Chunk 完成 | 标记请求结束，释放资源，交付最后一批帧 |

这里要分开记录 **Chunk 完成**和**请求完成**。如果只用一个结束信号，第 9 帧输出时就可能把生成后续 24 帧所需的历史一起释放。

#### 一次调度由谁完成？

Stage 发出请求 ID、Chunk 编号和 Step 编号。**Runner** 找到这个请求的状态，调用 **Pipeline** 执行模型计算。Pipeline 通过 **Cache** 读取前面 Chunk 的 Attention 历史，完成后把结果经 Runner 返回给 Stage。

<LingBotFlow kind="roles" />

#### Stage 如何把一步计算交给 Runner？

第 5 次调度准备生成 Chunk 1。Stage 从请求进度中取出 `(A, 1, 0)`，表示请求 A、Chunk 1、Step 0。Engine 将命令交给执行后端。nano 单卡路径由 Runner 直接实现 Executor 接口。

<LingBotFlow kind="dispatch" />

这一步返回 `chunk_finished=False`，Stage 将下一条命令推进到 `(A, 1, 1)`。直到第 8 次调度，Runner 才返回 Chunk 1 的 12 帧。

#### 为什么把执行后端单独抽象出来？

Stage 只关心一步计算何时完成。把后端操作固定下来，以后将计算分发到多个设备时，Stage 仍能发送相同的命令、读取相同的结果。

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

Runner 用 Python 的 `with` 限定绑定范围。下面的伪代码省略了命令校验和异常清理。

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

以第 5 次调度为例，Pipeline 先准备 Chunk 1 的相机条件和噪声，再执行一次预测并更新 Latent。第 6 次调度直接从更新后的 Latent 继续，重复准备噪声会丢失上一步的结果。

### 3.3 开始生成前，如何为历史预留显存？ {#m2-spec}

Pipeline 知道模型有多少层、每层有多少个 KV Head。Runner 知道请求需要生成多少个 Chunk。两者通过一份 **KV 规格**确定存储大小。以 480 × 832、BF16、单卡保留全部历史为例：

<LingBotFlow kind="spec-fields" />

| 推导步骤 | 计算 | 结果 |
|---|---|---|
| 每个 Latent Frame 有多少 Token？ | VAE 空间压缩 8 倍，再按 2 × 2 划分 Patch | 30 × 52 = 1,560 |
| 每个 Chunk 追加多少 Token？ | 3 × 1,560 | 4,680 |
| 每个 Token 保存多少 KV？ | K 和 V × 40 层 × 40 个头 × 128 维 × 2 字节 | 800 KiB |
| 33 帧需要多少历史空间？ | 3 个 Chunk × 4,680 × 800 KiB | 约 10.71 GiB |

最简单的实现是分别为 K、V 分配连续 Tensor。**预留容量和可读历史是两个量**。即使已经为 14,040 个 Token 分配空间，请求刚开始时仍然只能读到 0 个历史 Token。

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
2. **暂存写入**。最后一次去噪更新完成后，用 Clean Latent 再执行一次前向（Clean Forward），用 `begin_chunk` 开始一次写入，再用 `write_layer` 逐层暂存 Chunk 1 的 KV。
3. **统一提交**。40 层全部成功后，`commit_chunk` 将可读长度从 4,680 推进到 9,360。下一次 Attention 才能看到完整的 Chunk 1。

如果第 20 层写入失败，调用方用 `discard_chunk` 丢弃本次待提交的写入，可读长度仍为 4,680。这样每一层看到的历史都会结束在同一个 Chunk 边界。

### 3.5 什么时候可以释放资源？ {#m2-runner}

第 4 次调度结束时，Runner 解除临时绑定，Session 继续保存 KV 和 VAE 特征。第 12 次调度结束时，后续已无 Chunk 需要这些状态，Runner 才能清理整个 Session。

<LingBotFlow kind="release-paths" />

如果用户取消仍在等待的请求，Stage 直接将它移出队列。此时 Runner 尚未创建 Session，也没有 KV 需要回收。

[查看 Runner 的接入设计与验收计划](./LingBot-World-integration#runner)

### 3.6 动作在去噪过程中到达怎么办？

如果用户在 Chunk 1 的第二次去噪时按下右转，框架先记录动作。Chunk 1 的四次预测和 Clean Forward 使用同一组相机条件。准备 Chunk 2 时再应用右转，因此最早改变的是第 22 帧（索引 21）。下图可以切换动作到达的时机。

<LingBotFlow kind="action-path" />

<WorldFigure kind="control" />

速度指令通常保留最新值，位姿增量需要按顺序合成。即使生成速度达到 24 FPS，每个后续 Chunk 仍覆盖 500 ms 的播放时间。等待 Chunk 边界和播放器缓冲都可能增加动作响应延迟。

### 3.7 长请求怎样控制显存？

当前 Dense Cache 容量固定，空间不足时拒绝开启下一个 Chunk。以下是后续扩展方案。

**窗口决定哪些历史可见，页表决定它们存在哪里。** Attention Sink 固定保留早期位置，滑动窗口保留近期位置。实际窗口大小和相机历史检索策略取决于模型配置。

<LingBotFlow kind="history-policy" />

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
| `SupportsARDiffusionPipeline` 与分步执行接口 | 用 `ARDiffusionPipelineProtocol` 定义计算接口，用 `ARDiffusionKVCapability` 声明规格与[绑定入口](#kv-binding-scope) |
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
