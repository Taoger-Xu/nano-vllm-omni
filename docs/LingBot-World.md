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

单请求生成脚本中，局部变量就能保存推理进度。当森林和城市两个请求共享同一套权重，框架还要知道**正在执行哪个请求、上次停在哪里、这一步能读取哪份历史**。

## 1. 从单请求推理到多请求调度 {#topology}

### 1.1 单请求如何连续生成三个 Chunk？ {#_2-1-ar-diffusion-推理机制}

以[模型篇的 33 个 RGB Frame 请求](./LingBot-World-model#chunk-forward)为例。给定初始图像、Prompt 和三个预设动作，生成器可以直接保存整个请求的状态。

```python
def generate(request):
    state = prepare_conditions(request)
    cache = allocate_history(request)
    try:
        for action in request.camera_actions:
            latent = sample_noise(state.generator)
            for t in timesteps:
                prediction = predict(latent, t, state, action, cache)
                latent = scheduler.step(prediction, t, latent)
            commit_clean_history(latent, state, action, cache)
            yield decode(latent, state)
    finally:
        cache.release()
```

每次 `yield` 后，生成器仍持有 Latent、随机数状态和历史 KV。下次迭代直接继续同一请求。这个场景下，局部变量就够用，可以省去独立的 Runner、Session 和 Binding。

::: details Offline Replay · 三个动作如何对应 33 个 RGB Frame？
<span id="offline-replay"></span>
<LingBotFlow kind="offline-replay" />
<LingBotFlow kind="frame-plan" />
:::

### 1.2 两个请求共享什么？

请求 A 的初始图像是森林，相机向前移动。请求 B 从城市街道开始，相机向右转。两者可以使用同一套模型权重，但 B 的第一个 Chunk 必须从空历史开始。

```mermaid
flowchart TB
    subgraph Shared["模型级共享资源"]
        P["LingBotWorldPipeline"]
        P --> T["Transformer Weights"]
        P --> E["UMT5 Encoder"]
        P --> V["Wan VAE"]
    end
    subgraph A["Request A · 森林"]
        LA["Latent A"]
        PA["Prompt A"]
        CA["Camera A"]
        KA["KV Cache A"]
    end
    subgraph B["Request B · 城市"]
        LB["Latent B"]
        PB["Prompt B"]
        CB["Camera B"]
        KB["KV Cache B"]
    end
    A -.-> P
    B -.-> P
    style P fill:#e8edfa,color:#24385d
    style KA fill:#e4f3ed,color:#205440
    style KB fill:#fff1d6,color:#795313
```

| 生命周期 | 可复用或必须隔离的资源 |
|---|---|
| 模型加载到卸载 | 共享 Transformer、UMT5、VAE 权重，以及固定运行配置下的 KV 规格 |
| 请求创建到释放 | 独立保存 Latent、文本与相机条件、Generator、History KV、VAE 时序特征 |

### 1.3 在两次去噪之间交还控制权

上面的生成器在每个 Chunk 末尾交付结果。若要在两次去噪之间检查取消信号，框架还需要在每个 Step 后拿回控制权。为此，nano 把循环中的位置和计算状态分别保存起来。

<LingBotFlow kind="loop-runtime" />

例如，Chunk 1 的第二次去噪完成后，Stage 记住下一步是 `(chunk_idx=1, step_in_chunk=2)`。Runner 通过 Session 的模型状态保留更新后的 Latent，Cache 里仍只有 Chunk 0 的历史。下一次调度直接执行第三次去噪。

## 2. 请求状态管理 {#runtime-m2}

### 2.1 ARDiffusionSession · 让请求能暂停和恢复 {#m2-binding}

设 Runner 按 A → B → A 的顺序执行。第二次收到 A 的命令时，Runner 用请求 ID 找回 A 的 Session。下面是不同请求在同一个进程内复用 Pipeline 的方式。

<LingBotFlow kind="runner-tree" />

<LingBotFlow kind="session-state" />

| Session 字段 | 要回答的问题 | Chunk 1 完成两次 Probe 后的 A |
|---|---|---|
| `model_state` | 模型从什么输入继续？ | 已更新的 Latent、下一 Timestep、相机条件 |
| `kv_state` | 哪些历史可读？ | 只有 Chunk 0 的 4,680 个 Token |
| `expected_position` | 下一条命令是否合法？ | 只接受 `(1, 2)` |

A → B → A 用来说明 Runner 的状态隔离。当前 nano 的 Stage 只保留一个活跃请求，未实现并发批处理。

### 2.2 Model State · 保存模型计算进度

Pipeline 创建和更新 Model State，Runner 只负责保存并原样传回。更新一次 Latent 后可以切换请求，不必重新编码 Prompt 或重新采样噪声。具体字段见[接入实战 · Model State](./LingBot-World-practice#model-state)。

### 2.3 KV State · 保存已提交历史

`ARDiffusionKVState` 记录 Session ID 并引用该请求的 Cache。以 14B、480 × 832 为例，`committed_tokens ÷ 1560` 得到累计 Latent Frame 数，再除以 3 得到已提交的 Chunk 数。Runner 可以独立分配和释放这份存储。

### 2.4 Expected Position · 拒绝重复或跳步

Stage 决定下一条命令，Runner 用 Session 中的预期位置校验。若 A 正等待 `(1, 2)`，重发 `(1, 1)` 会重复去噪，提前发送 `(1, 3)` 会跳步。Runner 在进入 Pipeline 前拒绝这两种命令。

::: details 跟踪请求 A 的第 5、6、8 次调度

<LingBotFlow kind="resume-request" />

| Session 字段 | 第 6 次调度开始时保存的内容 | Runner 如何使用 |
|---|---|---|
| `expected_position` | 下一条合法命令的位置 `(1, 1)` | 与 Stage 发来的 Chunk、Step 索引核对，防止跳步或重复执行 |
| `model_state` | 第一次去噪更新后的 Latent、下一时间步、当前相机条件，以及跨 Chunk 保留的 VAE 特征 | 作为参数传入 Pipeline，模型直接更新这份状态 |
| `kv_state` | A 的 Cache 引用和可读历史长度。此时只有 Chunk 0 的 4,680 个 Token | 在本次 Step 内绑定到 Pipeline，供各层 Attention 读取 |

| 调度结束时 | 下次执行位置 | Model State | 已提交历史 |
|---|---|---|---:|
| 第 5 次 | `(1, 1)` | Chunk 1 第一次更新后的 Latent | 4,680 Tokens |
| 第 6 次 | `(1, 2)` | Chunk 1 第二次更新后的 Latent | 4,680 Tokens |
| 第 8 次 | `(2, 0)` | Chunk 1 已解码，保留 VAE 特征供下一次解码使用 | 9,360 Tokens |

第 8 次调度中，Runner 在解除绑定前调用 `post_decode`，Pipeline 完成 Clean Forward、提交历史并解码。第 9 次调度才调用 `prepare_next_chunk`，为 Chunk 2 取出新的噪声切片和相机条件。

:::

## 3. 调度与执行 {#architecture}

### 3.1 从请求到输出 {#nano-runtime}

<LingBotFlow kind="runtime" />

图中的 LocalExecutor 表示本地执行路径。nano 由 Runner 直接实现 Executor 接口，分布式执行和分页存储属于扩展方向。完整 LingBot-World Pipeline 仍在接入中。

<LingBotFlow kind="roles" />

::: details 单 Stage 拓扑与请求入口
<LingBotFlow kind="topology" />
<LingBotFlow kind="entry" />
:::

### 3.2 CausalDiffusionStage · 每次推进一个 Step {#runtime-m1}

<span id="m2-runtime"></span>

在 Omni 中，**Stage 是框架可以调度的执行单元**。LingBot-World 的多个 Chunk 可以由同一个 Stage 连续生成。Orchestrator 每轮调用一次有待处理请求的 Stage。Stage 每次推进一个去噪 Step，收到 Runner 的结果后，按下表决定下一步。

<LingBotFlow kind="request-progress" />

| 执行结果 | Stage 的下一步 |
|---|---|
| 当前 Chunk 还要去噪 | 保持 Chunk 编号，推进 Step，暂不输出 |
| 当前 Chunk 完成，后面还有 Chunk | 交付已解码的 RGB Frame，切换到下一个 Chunk，从 Step 0 开始 |
| 最后一个 Chunk 完成 | 标记请求结束，释放资源，交付最后一批 RGB Frame |

Runner 在解码后返回 `chunk_finished=True`。Stage 用 `chunk_idx + 1 == num_chunks` 判断请求是否结束。例如第一次输出时，`0 + 1 < 3`，因此用户能收到前 9 个 RGB Frame，输出上的 `finished` 仍为 `False`。

#### Stage 内部状态机 {#state-machine}

<LingBotFlow kind="states" />

::: details 请求从等待到结束的完整过程
<LingBotFlow kind="lifecycle" />
:::

### 3.3 ARDiffusionEngine · 转交命令与结果

以请求 A 为例。第 5 次调度准备生成 Chunk 1。Stage 从请求进度中取出 `(A, 1, 0)`，表示请求 A、Chunk 1、Step 0。Engine 将命令交给执行后端。nano 单卡路径由 Runner 直接实现 Executor 接口。

<LingBotFlow kind="dispatch" />

这一步返回 `chunk_finished=False`，Stage 将下一条命令推进到 `(A, 1, 1)`。直到第 8 次调度，Runner 才返回 Chunk 1 的 12 个 RGB Frame。

### 3.4 Executor · 固定执行接口 {#executor}

Stage 需要知道这一步是否完成了当前 Chunk，以及有没有可交付的输出。把后端操作固定下来，以后将计算分发到多个设备时，Stage 仍能发送相同的命令、读取相同的结果。

<LingBotFlow kind="executor-api" />

::: details 本地与分布式执行路径
<LingBotFlow kind="backend" />
:::

### 3.5 ARDiffusionModelRunner · 管理 Session {#m2-runner}

首次执行 A 时，Runner 调用 `pipeline.initialize_state(payload)` 创建 Model State，为 A 分配 KV Cache，并把两者关联到同一个 `ARDiffusionSession`。之后每次执行，Runner 用 `req_id` 查表取回这个对象。这里的恢复发生在同一进程、同一请求的两次调度之间。

<LingBotFlow kind="runner" />

::: details 按请求 ID 恢复状态与单步命令往返

| 顺序 | 组件 | 以第 6 次调度为例 |
|---|---|---|
| 1 | `CausalDiffusionStage` | 从请求 A 的进度生成 `StepCommand(A, 1, 1)`，执行 Chunk 1 的第二次预测 |
| 2 | `ARDiffusionEngine` | 通过 [Executor 接口](#executor) 将命令交给单卡 Runner |
| 3 | `ARDiffusionModelRunner` | 按 A 查找 Session，校验位置，调用 Pipeline 完成预测和 Latent 更新 |
| 4 | `ARDiffusionStepResult` | Runner 返回 `chunk_finished=False`，没有输出 Payload |
| 5 | `CausalDiffusionStage` | 将下一步更新为 `(1, 2)`，本轮向 Orchestrator 返回空列表 |

第 8 次调度时，Pipeline 完成 Chunk 1 的最后一次更新和解码。Runner 返回 `chunk_finished=True` 和 Payload。Stage 交付 RGB Frame 9–20，保留 Session，下一次从 `(2, 0)` 开始。

:::

第 4 次调度结束时，Runner 解除临时绑定，Session 继续保存 KV 和 VAE 特征。第 12 次调度时，Stage 收到最后一个 Chunk 的结果，先构造输出，再经 Engine 通知 Runner 释放 Session，最后把输出返回给 Orchestrator。

<LingBotFlow kind="release-paths" />

如果用户取消仍在等待的请求，Stage 直接将它移出队列。此时 Runner 尚未创建 Session，也没有 KV 需要回收。

## 4. KV Cache 存储管理 {#m2-spec}

### 4.1 ARDiffusionKVCacheSpec · 从规格到容量

**每个 Chunk 的 KV 占多少空间，由模型结构和视频尺寸决定。总共预留几个 Chunk，由请求长度决定。** Runner 在初始化 Session 时才把这两项合起来。

#### Runner 从哪里获得 Chunk 数量？

用户提交的是 `num_frames=33`。按 nano 的接入设计，LingBot-World 适配层负责校验 RGB Frame 数量，按[模型篇](./LingBot-World-model#chunk-forward)的 VAE 和 Chunk 规则换算出 `num_chunks=3`，再把它和每个 Chunk 的去噪步数写入 `StagePayload.metadata`。这一步模型适配仍待实现。下面只展示与调度有关的字段。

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
| 33 个 RGB Frame 需要多少历史空间？ | 3 个 Chunk × 4,680 × 800 KiB | 约 10.71 GiB |

Runner 将 `capacity_tokens = num_chunks × spec.tokens_per_chunk`、Spec 和设备传给 `DenseVideoKVCache`。Cache 分别为 K、V 分配形状为 `[40, 14040, 40, 128]` 的 Tensor，四个维度依次是层数、Token 容量、KV Head 数和每头维度。

### 4.2 VideoKVCache · 约定可见性 {#m2-commit}

调用方通过 `read(layer_idx)` 读取一层的已提交历史。当前 Chunk 写入到什么位置、哪些内容已经可读，由 Cache 统一管理。

<LingBotFlow kind="video-kv" />

### 4.3 DenseVideoKVCache · 预留连续存储

Session 通过 KV State 访问 Cache。模型使用统一的读写接口（Protocol），具体的存储实现负责定位 K 和 V。这样将连续存储换成分页存储时，模型仍能沿用同一套提交规则。

<LingBotFlow kind="cache-tree" />

<LingBotFlow kind="dense-kv" />

### 4.4 Pending、Commit 与 Discard

<LingBotFlow kind="history-boundary" />

| 操作 | 对存储的影响 | 每层可读 Token 数 |
|---|---|---:|
| `begin_chunk()` | 检查容量，开始记录写入的层 | 4,680 |
| `write_layer(i, k, v)` | 将第 i 层的 KV 复制到预留区，拒绝重复写入 | 4,680 |
| `commit_chunk()` | 检查全部 40 层已写入，统一推进可见边界 | 9,360 |
| 若中途失败，改用 `discard_chunk()` | 撤销本次写入记录，保留上次提交边界 | 4,680 |

Pending 与 Committed 可以共用同一块连续存储。提交只更新可读长度，撤销也不需要把未提交区域清零。具体调用时机见[实战篇的 Clean Forward](./LingBot-World-practice#clean-forward)。

### 4.5 可见窗口与物理容量 {#memory}

当前 Dense Cache 在初始化时一次性分配全部容量。每次开启写入时，Cache 检查剩余空间能否容纳一个完整 Chunk。容量不足会报错。后续可以按以下两个维度扩展。

**窗口决定哪些历史可见，页表决定它们存在哪里。** Attention Sink 固定保留早期位置，滑动窗口保留近期位置。实际窗口大小和相机历史检索策略取决于模型配置。

[滑动窗口与分页示意图](./LingBot-World-advanced#pages)

对单请求、单分支、各层布局相同的自注意力，设层数为 $L$，可见历史为 $F$ 个 Latent Frame，每个 Latent Frame  $P$ 个 Token，每层有 $H$ 个 KV 头，每头维度 $D$，每个元素占 $b$ 字节。历史 KV 的有效数据量为

$$
M_{KV} = 2 L F P H D b.
$$

系数 2 来自 K 和 V。分辨率增大时，每个 Latent Frame 的 Patch 数 $P$ 增加。延长历史时，$F$ 增加。按需分页可以推迟分配，但保留全部历史时，占用仍随生成长度增长。要限制长期显存占用，还需决定哪些历史可淘汰，并在页池耗尽时执行回收或停止生成。

显存预算还要另计临时空间、文本 KV、相机历史、VAE 特征与物理页取整开销。排查显存增长时，应分别记录已生成的累计 Latent Frame 数和仍驻留在缓存中的 Latent Frame 数。

## 5. Runtime Binding {#kv-binding-scope}

### 5.1 共享 Pipeline 如何访问当前请求的 KV？

Runner 已经找到了 A 的 Session。接下来要把模型状态和 KV 状态交给同一个 Pipeline。显式传递两个参数也能实现隔离。nano 将 KV 作为可选能力，让不使用 KV 的模型保留相同的 `denoise_step(state)` 接口。

**Session 持有 KV，Pipeline 在绑定期间临时访问 KV，Runner 控制绑定的生命周期。**

```mermaid
flowchart TB
    R["Runner"] --> S["Session A"]
    S --> M["Model State A"]
    S --> K["KV State A"]
    M -->|"函数参数"| D["denoise_step(state)"]
    K -->|"Runtime Binding"| B["pipeline._kv_state"]
    D --> P["同一次模型计算"]
    B --> P
    style M fill:#e8edfa,color:#24385d
    style K fill:#e4f3ed,color:#205440
    style B fill:#fff1d6,color:#795313
```

### 5.2 一次绑定覆盖一个 Step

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

### 5.3 请求切换时，哪份状态仍然存在？

<LingBotFlow kind="step-binding" />

```python
# 同步绑定的核心逻辑，省略重复绑定和 Session ID 检查
@contextmanager
def bind(pipeline, kv_state):
    pipeline._kv_state = kv_state
    try:
        yield
    finally:
        pipeline._kv_state = None
```

A 解绑后，B 可以访问自己的 Cache。再次绑定 A 时，Runner 取回原来的 Cache。只有请求结束或失败后执行的 `release()` 才会回收存储。

## 6. ARDiffusionPipelineProtocol {#runtime-m3}

### 6.1 Runner 可以调用哪些方法？

<ARDiffusionArchitecture />

<LingBotFlow kind="protocols" />

Pipeline 的七个方法负责模型计算。需要独立 KV 的 Pipeline 另外声明规格和绑定入口，两者由 `ARDiffusionKVCapability` 约定。

| nano Pipeline 接口 | 调用边界 | LingBot-World 的实现职责 |
|---|---|---|
| `initialize_state` | 请求首次执行时 | 根据 Payload 创建独立的模型状态，交给 Runner 存入 Session |
| `prepare_encode` | 首个 Chunk 的 Step 0 | 编码文本和图像，准备 Chunk 0 |
| `prepare_next_chunk` | 每个后续 Chunk 一次 | 读取最新相机条件，选取当前噪声切片 |
| `denoise_step` | 每次预测 | 调用 DiT，读取已提交历史 |
| `step_scheduler` | 每次预测后 | 更新 Latent，向 Runner 返回本轮去噪是否完成 |
| `post_decode` | 当前 Chunk 去噪完成 | 提交干净 KV，推进流式 VAE 并返回视频 |
| `close_session` | 结束、取消或异常 | 清理模型侧状态，Runner 回收缓存资源 |

### 6.2 一次 Step 如何结束？

<LingBotFlow kind="pipeline-steps" />

普通 Step 更新 Latent 后返回。Chunk 的末步还会执行 `post_decode`，随后 Runner 解除绑定。模型在这次绑定里如何组织两次 Forward，见[接入实战 · ForwardContext](./LingBot-World-practice#forward-context)。

### 6.3 完整请求生命周期

以固定的 33 个 RGB Frame 为例，三个 Chunk 共需 12 个 Step，返回三次输出。下图同时展示未来实时输入在 Chunk 边界更新条件的时机。

<WorldSequence />

::: details 从请求到 KV Commit 的完整时序
<LingBotJourney />
:::

## 7. vLLM-Omni 的执行路径

上游的 [Pipeline](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/pipeline.py) 组织请求条件和增量解码，[DMD Block](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/dmd_block.py) 组织采样和历史更新。分页 KV、相机历史检索与并行部署见[高级特性](./LingBot-World-advanced)。

::: details 实时输入示例 · 在哪个 Chunk 应用动作？

按 nano 的实时控制设计，如果用户在 Chunk 1 的第二次去噪时按下右转，请求入口先把事件按请求 ID 暂存。Chunk 1 的四次预测和 Clean Forward 使用同一组相机条件。准备 Chunk 2 时再应用右转，因此最早改变的是RGB Frame 21（从 0 开始）。下图可以切换动作到达的时机。

<LingBotFlow kind="action-path" />

<WorldFigure kind="control" />

速度指令通常保留最新值，位姿增量需要按顺序合成。按 24 FPS 播放时，后续每个 Chunk 的 12 个 RGB Frame 对应 500 ms 播放时长。实际计算耗时取决于设备和模型。等待 Chunk 边界和播放器缓冲都可能增加动作响应延迟。

:::

## 8. nano 的实现边界

| 能力 | 当前范围 |
|---|---|
| 调度与执行 | 单活跃请求，Runner 可分别恢复多个 Session |
| 存储与绑定 | Dense KV、Step 级绑定、全层提交与异常回滚 |
| 模型适配 | Mini 测试已串起 Runner 和两层 Self-Attention，完整采样与解码仍待接入 |

<span id="pipeline-integration"></span>
<span id="pipeline-config"></span>

从[声明 KV 规格](./LingBot-World-practice#pipeline-config)开始接入模型，或直接查看[一次绑定如何服务两次 Forward](./LingBot-World-practice#forward-context)。

[模型架构](./LingBot-World-model) · [推理框架设计](./LingBot-World) · [接入实战](./LingBot-World-practice) · [高级特性](./LingBot-World-advanced)
