---
description: LingBot-World 2.0 Causal Fast 14B 的张量契约、单阶段 AR-Diffusion 调度、视频 KV 显存估算与 nano 接入验收计划。
---

<script setup>
import LingBotJourney from './components/LingBotJourney.vue'
import LingBotFlow from './components/LingBotFlow.vue'
import LingBotBudget from './components/LingBotBudget.vue'
</script>

# LingBot-World 2.0 接入设计与验收计划

**状态：设计阶段。** 首个交付目标是让 CPU 迷你模型通过同一个请求连续生成 3 个 Chunk，验证因果注意力、历史写回和流式输出。14B 真权重对齐与性能优化分开验收。

[原理篇：AR-Diffusion 与实时交互](./LingBot-World) 提供注意力矩阵和分步演示。本篇给出实现时需要遵守的张量形状、状态边界和测试条件。下文的 nano 新接口均为拟议设计。

[总图](#architecture) · [执行后端](#executor) · [Runner](#runner) · [KV 管理](#cache) · [模型适配](#pipeline) · [33 帧请求时序](#journey)

## 1. 参考版本与执行边界

| 基线 | 固定版本 | 用途 |
|---|---|---|
| 官方权重 | [robbyant/lingbot-world-v2-14b-causal-fast-diffusers · 59cccf4](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers/blob/59cccf49f2d2dd27418ae7a04b82b10868d455c2/transformer/config.json) | 读取主干参数、Chunk 和窗口配置 |
| vLLM-Omni | [Recipe · a252332](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/recipes/Robbyant/LingBot-World-2.0.md) | 对齐四步 DMD、完整干净 KV 写回和流式解码 |
| 原始模型 | [LingBot-World v2](https://github.com/Robbyant/lingbot-world-v2) | 核对相机轨迹和参考推理 |

[上游拓扑](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/model_executor/models/lingbot_world/pipeline.py)只声明一个 `DIFFUSION` Stage。Chunk 之间存在自回归依赖，但每个新 Chunk 由 DiT 在连续 Latent 上生成，没有词表采样环节。因此 nano 保留 Diffusion 类型，新增 `CausalDiffusionStage` 负责 Chunk 间推进，首版将流式 VAE 留在模型 Pipeline 内。

| 上游能力 | nano 首版决策 | 原因 |
|---|---|---|
| 一个长请求持续输出 Chunk | 用 `req_id` 关联全部状态，单活跃请求 | 暂无需跨请求 Session 表和淘汰策略 |
| Runner 绑定 KV，Pipeline 解释模型条件 | Stage 调度，独立 Runner 通过 Protocol 调用模型 | 区分调度进度与 KV 生命周期 |
| Paged KV、Sink、近期窗口 | 先用连续张量建立参考，再复现窗口 | 可以独立检查历史选择和物理映射 |
| 视频流输出与实时控制 | 先固定轨迹，再注入结构化相机事件 | 同一轨迹可同时验证离线和在线路径 |
| 多卡并行、编译与低精度优化 | 延后到单卡基线通过 | 避免数值差异与调度错误相互干扰 |

## 2. 目标架构：六层职责 {#architecture}

<LingBotFlow kind="runtime" />

先沿左侧的实线读一次调用，再看右侧的资源归属。图中的 LocalExecutor 表示本地执行路径。首版让 Runner 直接满足 Executor Protocol，省去纯转发类。DistributedExecutor 和 PagedVideoKVCache 属于后续扩展。

| 层次 | 组件 | 要解决的问题 |
|---|---|---|
| 用户接口 | LingBotWorldEngine | 如何把 Prompt、首帧、相机动作转换成请求？ |
| 编排与调度 | Orchestrator、CausalDiffusionStage | 哪个请求可以继续？何时返回部分结果？ |
| 执行后端 | ARDiffusionEngine、Executor | 使用本地调用还是分发给多个 Worker？ |
| 模型运行 | ARDiffusionModelRunner | 当前 Rank 应绑定哪个请求的状态？ |
| 缓存管理 | KVCacheSpec、KVState、VideoKVCache | 需要多少空间？哪些历史可见？数据在哪里？ |
| 模型算法 | Pipeline、BlockRunner、DiT、VAE | 条件如何注入？怎样采样、提交和解码？ |

## 3. 用户入口与 Stage 编排

### LingBotWorldEngine：装配与用户 API

<LingBotFlow kind="entry" />

用户只需指定模型、输入与输出目标。模型包负责参数校验、构造 `LingBotWorldRequest`、转换 `StagePayload` 和还原结果。下面的 Python 示例描述目标接口，尚不能直接运行。

```python
engine = LingBotWorldEngine.from_pretrained(model_path, device="cuda:0")
request = LingBotWorldRequest(
    prompt="A forest with a narrow road.",
    image="forest.png",
    action_path="actions/",
    num_frames=33,
    seed=42,
)
for output in engine.stream(request):
    display(output.video)
```

### 离线、流式和交互共用一条路径

| 拟议 API | 输入与输出 |
|---|---|
| `engine.generate(request)` | 读取固定轨迹，顺序拼接所有输出的 Chunk |
| `engine.stream(request)` | 逐个 Chunk 交付 `OmniOutput` |
| `submit / update_camera / step / abort` | 在同一请求中接收控制事件并逐步推进 |

固定轨迹使用 `poses.npy [F,4,4]` 与 `intrinsics.npy [F,4]`。实时路径需给 Orchestrator 增加从外部请求 ID 到活跃 Stage 的更新路由，复用 `BaseStage.update_request()`。首版约定在 Chunk 开始时锁定条件，Chunk 内到达的新速度保留最新值，位姿增量按顺序合成。

上游使用 `WS /v1/realtime/video` 和 `session.interaction` 接收结构化 SE(3) 控制。nano 先使用同步 Python 调用验证同一语义，暂缓 WebSocket、多进程和跨请求 Tick 会话。详见[上游会话契约](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/docs/design/feature/realtime_ar_diffusion.md)。

### Orchestrator：统一不同拓扑

<LingBotFlow kind="topology" />

| 入口 | 作用 |
|---|---|
| `submit(payload)` | 提交新请求，分配或沿用请求 ID |
| `step()` | 按依赖推进 Stage，路由部分结果 |
| `has_pending()`、`run_until_complete()` | 查询或持续推进活跃任务 |
| `abort(req_id)` | 通知相关 Stage 取消并释放资源 |
| `trace_summary()` | 汇总 Stage 调度次数和耗时 |
| 拟新增 `update_request(req_id, payload)` | 将运行中的控制事件路由到活跃 Stage |

相机更新沿 `LingBotWorldEngine.update_camera → Orchestrator.update_request → CausalDiffusionStage.update_request` 传递。Orchestrator 只识别请求、Stage、Payload 和 Output，相机坐标变换留在模型包。

## 4. CausalDiffusionStage 与请求状态

现有 `DiffusionStage.step()` 完成一轮扩散就设置 `finished=True`。世界模型需在此处分支，决定继续准备下一个 Chunk 还是释放请求。[现有接口](./interfaces)中的 `OmniOutput.video`、`fps`、`chunk_idx` 和 `finished` 已能表达流式视频结果。

<LingBotFlow kind="lifecycle" />

Stage 负责队列、Pending Actions、调度与输出。去噪尚未完成时返回空列表。完成一个 Chunk 后产生 StageOutput，只有最后一个 Chunk 设置 `finished=True`。首版仅允许单活跃请求，后续多请求调度再引入独立 Scheduler。

### 三类状态的所有权

<LingBotFlow kind="states" />

```python
@dataclass
class CausalDiffusionRequestState:
    """保存可跨执行后端传递的调度进度。"""

    req_id: str
    num_chunks: int
    num_steps: int
    chunk_idx: int = 0
    step_in_chunk: int = 0
    pending_updates: list[StagePayload] = field(default_factory=list)
    finished: bool = False
```

例如 `chunk_idx=2, step_in_chunk=2` 表示 Chunk 0、1 已完成，Chunk 2 正等待第三次预测。Stage 根据成功返回的 StepResult 推进计数。Runner 将 Latent、采样时间表、随机数生成器和模型特有条件保留在本地。执行命令只需携带请求 ID、预期进度和新增事件，避免反复跨进程搬运历史。

## 5. ARDiffusionEngine 与 Executor {#executor}

### 两个 Engine 有什么区别？

<LingBotFlow kind="backend" />

| 组件 | 调用者 | 创建和管理的对象 |
|---|---|---|
| `LingBotWorldEngine` | 用户 | 模型配置、请求、Pipeline 装配、Orchestrator |
| `ARDiffusionEngine` | CausalDiffusionStage | 执行后端选择、初始化、调用与关闭 |

[上游 ARDiffusionEngine](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/experimental/ar_diffusion/engine.py) 主要指定默认 Runner，[DiffusionEngine](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/diffusion_engine.py) 负责 Executor 初始化。nano 拟用轻量 Engine 收拢这两项职责。Engine 不保管逐层 KV，也不解释相机控制。

### Executor Protocol：隔离进程与设备

```python
class ARDiffusionExecutor(Protocol):
    """本地调用与多进程执行共享的生命周期。"""

    def initialize_request(self, request): ...
    def execute_step(self, command): ...
    def release_request(self, req_id): ...
    def shutdown(self): ...
```

单卡时显式装配 `ARDiffusionEngine(executor=runner)`。若本地执行需要单独的设备初始化或输入转换，可用 LocalExecutor 包装 Runner。请求结束仅调用 `release_request`，整个引擎退出才调用 `shutdown`。

### DistributedExecutor：多卡扩展

<LingBotFlow kind="ranks" />

DistributedExecutor 负责创建 Worker、分配 Rank 与设备、初始化通信组、广播命令、汇总输出及协调失败。每个 Rank 拥有本地 Runner、Pipeline 和 KV。某个 Rank 执行失败时需要协调其余 Rank 停止，避免其他进程继续等待集合通信。

| 模式 | 执行层变化 | 计算层变化 |
|---|---|---|
| 单卡 | 一个本地 Runner | 完整模型与 Dense KV |
| TP | 多 Rank 同步推进 | Linear、Attention Head 和 FFN 分片，按实际布局分配 KV |
| Ulysses SP | 建立 SP 通信组 | 按 Token 分片，Attention 前后执行 All-to-All |

首版 `ParallelConfig` 仅接受 `tensor_parallel_size=1` 和 `sequence_parallel_size=1`，其他组合显式报错。仅切换 Executor 无法实现 TP 或 SP。[上游部署示例](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/deploy/lingbot_world_v2_stepwise.yaml) 中的 SP2、SP4 可用于后续对照。

## 6. ARDiffusionModelRunner：运行时绑定 {#runner}

<LingBotFlow kind="runner" />

Runner 初始化时读取模型声明的缓存规格，创建请求时分配 KVState 与模型状态。每次调用按 `req_id` 找到 Session，绑定 KV 视图并执行 Pipeline。

**Unbind** 结束本次调用，下一次预测仍可读取相同历史。**Release** 发生在正常结束、取消或失败时，释放请求持有的缓存与模型状态。上游约束见 [AR-Diffusion Pipeline Capability](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/docs/design/ar_diffusion_pipeline_capability.md)。

### Stage 与 Runner 如何协作

以下伪代码只展示正常推进与清理。StepCommand 携带当前进度和新控制，StepResult 返回完成标记及可选的视频。Stage 在提交前固定本轮命令，Runner 先校验进度，再进行实际计算。

```python
# CausalDiffusionStage.step
def step(self):
    state = self.current
    try:
        command = self.make_command(state)
        result = self.engine.execute_step(command)
        if not result.chunk_finished:
            state.step_in_chunk += 1
            return []

        state.finished = state.chunk_idx + 1 == state.num_chunks
        output = self.make_output(state, result.video, finished=state.finished)
        if state.finished:
            self.release(state)
        else:
            state.chunk_idx += 1
            state.step_in_chunk = 0
        return [output]
    except Exception:
        self.release(state)
        raise
```

```python
# ARDiffusionModelRunner.execute_step
def execute_step(self, command):
    session = self.sessions[command.req_id]
    session.check_progress(command)
    state = session.model_state
    with self.pipeline.bind_ar_diffusion_state(session.kv_state):
        if command.step_in_chunk == 0:
            state.apply_updates(command.updates)
            if command.chunk_idx == 0:
                self.pipeline.prepare_encode(state)
            else:
                self.pipeline.prepare_next_chunk(state)

        pred = self.pipeline.denoise_step(state)
        self.pipeline.step_scheduler(state, pred)
        if not state.chunk_finished:
            return StepResult(chunk_finished=False)
        video = self.pipeline.post_decode(state)
        return StepResult(chunk_finished=True, video=video)
```

首个 `prepare_encode` 已准备 Chunk 0，后续才调用 `prepare_next_chunk`。Runner 推进本地采样状态，Stage 更新调度计数，两者不在同一对象上重复递增。取消与异常复用幂等清理路径。若解码在提交后失败，终止请求，避免重试造成重复提交。

## 7. KV 规格、运行状态与物理存储 {#cache}

### ARDiffusionKVCacheSpec：描述本地几何

<LingBotFlow kind="spec" />

```python
@dataclass(frozen=True)
class ARDiffusionKVCacheSpec:
    """当前 Rank 的不可变缓存规格。"""

    num_layers: int
    num_kv_heads: int
    head_dim: int
    tokens_per_frame: int
    frames_per_block: int
    sink_frames: int
    window_frames: int  # 扣除 Sink 后的近期窗口
    dtype: torch.dtype

    @property
    def tokens_per_block(self):
        return self.tokens_per_frame * self.frames_per_block

    @property
    def history_tokens(self):
        return (self.sink_frames + self.window_frames) * self.tokens_per_frame
```

| 480 × 832，BF16 | 单卡 | TP2 每个 Rank（按 KV Head 均分） |
|---|---:|---:|
| 层数 / Head Dim | 40 / 128 | 40 / 128 |
| KV Heads | 40 | 20 |
| 每帧 Token / 每 Chunk 帧数 | 1560 / 3 | 1560 / 3 |
| Sink / 近期窗口 | 9 / 9 | 9 / 9 |
| 历史 Token 容量 | 28080 | 28080 |
| 历史 KV 理论容量 | 21.42 GiB | 10.71 GiB |

TP2 一列仅说明分片后的本地几何。SP 的缓存布局取决于 Attention Backend，不能直接将单卡容量除以 SP Size。

### ARDiffusionKVState：描述一个请求的缓存

<LingBotFlow kind="sessions" />

```python
@dataclass
class ARDiffusionKVState:
    """请求独立的缓存引用与已提交进度。"""

    spec: ARDiffusionKVCacheSpec
    cache: VideoKVCache
    committed_frames: int = 0
    scratch_kv: object | None = None
    cross_attention_kv: dict = field(default_factory=dict)
```

`committed_frames` 记录累计提交的 Latent Frame 数。窗口滚动后，实际驻留帧数可以小于累计帧数。每层存储位置由缓存后端维护。

### DenseVideoKVCache 与 PagedVideoKVCache

首版每层 K、V 分别采用逻辑形状 `[History Tokens, KV Heads, Head Dim]`。三个 Chunk 对应 14040 个历史 Token，可用 PyTorch SDPA 建立参考。分页后端通过页表映射逻辑位置，先验证等价性，再测量分配开销。

<LingBotFlow kind="pages" />

```python
class VideoKVCache(Protocol):
    """隔离历史访问和物理存储。"""

    def read(self, layer_idx): ...
    def begin_chunk(self, num_tokens): ...
    def write_layer(self, layer_idx, key, value): ...
    def commit_chunk(self): ...
    def release(self): ...
```

Probe 只读历史，临时结果进入 Scratch。Clean Forward 前预留空间，逐层写入后统一提交。中途失败时丢弃未提交数据。分页后端的 `read` 可返回页表和张量视图，Attention Backend 按映射读取，避免每步都拼接完整历史。

### 历史如何更新

| 状态 | 读写约束 |
|---|---|
| 已提交的自注意力 KV | 四次预测读取同一份可见历史。所有层写回成功后统一推进逻辑长度 |
| 当前 Chunk 临时 KV | 每次预测可覆盖，禁止追加到持久历史 |
| 文本交叉注意力 KV | 固定 Prompt 可复用，文本改变时失效 |
| 相机历史 | 模型侧维护位姿和检索所需特征，单独核算显存 |
| VAE 编码和解码状态 | 各自跨 Chunk 维护时间卷积特征，结束、异常或取消时清理 |

配置中的 `sliding_window_num_frames=18` 和 `sink_size=9` 均以 **Latent Frame** 为单位。[Pipeline](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/pipeline.py) 从总窗口中扣除 9 帧 Sink，得到 9 帧近期窗口。两部分各相当于 3 个 Chunk。窗口移动时复用存储，时间位置按模型规则推进，不能直接用物理页号代替位置。

### 估算单请求显存

对单分支、未分片的 BF16 自注意力缓存，每个历史帧需要存储 40 层 K 和 V，每层有 1560 个 Token、40 个头，每头 128 个元素。每个元素占 2 字节。

$$
M_{KV}(F)=\frac{2\times40\times F\times1560\times40\times128\times2}{2^{30}}\ \mathrm{GiB}
$$

<LingBotBudget />

满 18 帧时，历史 KV 约 21.42 GiB，14B 主干权重约 26.08 GiB。两项合计约 47.50 GiB。**这个数值不能当作峰值显存。** 还需计入当前 Chunk 临时空间、文本编码器、交叉注意力缓存、相机历史、VAE、激活和分页取整。

| 可用设备 | 建议验证内容 |
|---|---|
| CPU | 迷你模型、状态机、异常清理 |
| L4 24 GB、RTX 5090 32 GB | 模块验证，评估卸载、量化和缩小计算规模 |
| 80 GB 级 GPU | 优先尝试完整 BF16 对齐，记录分阶段显存峰值 |

分页改善分配与复用，无法直接减少有效 KV 的字节数。首先用连续缓存验证写回，再增加有界窗口，最后以同一轨迹比较分页后端。若要改变历史可见范围或精度，需重新评估输出差异。

## 8. 两个 Protocol 与模型适配 {#pipeline}

<LingBotFlow kind="protocols" />

| 契约 | 调用者 | 变化来源 |
|---|---|---|
| `ARDiffusionExecutor` | ARDiffusionEngine | 本地或多进程、设备及通信 |
| `ARDiffusionPipelineProtocol` | ARDiffusionModelRunner | 条件编码、去噪算法、KV 绑定与解码 |

### ARDiffusionPipelineProtocol

```python
class ARDiffusionPipelineProtocol(Protocol):
    """模型的缓存能力与分步执行契约。"""

    def kv_cache_spec(self): ...
    def bind_ar_diffusion_state(self, kv_state): ...
    def prepare_encode(self, state): ...
    def prepare_next_chunk(self, state): ...
    def denoise_step(self, state): ...
    def step_scheduler(self, state, prediction): ...
    def post_decode(self, state): ...
    def close_session(self, state): ...
```

前两个方法声明资源需求和执行期间的绑定方式。其余六个方法覆盖首个 Chunk、后续 Chunk、单步预测、采样更新、提交与解码、最终清理。上游将这些能力分散在多个接口中，nano 合并为一个显式 Protocol。Pipeline 不应在作用域结束后继续持有绑定视图。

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

### 单层计算顺序

以下按[上游 Transformer 常规路径](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/transformer.py)整理。40 层依次执行，隐藏维度为 5120，FFN 中间维度为 13824。

<LingBotFlow kind="block" />

首个数值检查点放在 Patch 投影之后。若此处已偏离，先检查通道顺序和时间、行、列的展平顺序。若 Chunk 0 一致、Chunk 1 才偏离，优先检查跨 Chunk 位置偏移和历史 KV。

### LingBotDMDBlockRunner：单个 Chunk 的算法

<LingBotFlow kind="dmd" />

`ARDiffusionModelRunner` 管理 Session 和设备资源。`LingBotDMDBlockRunner` 只组织模型侧计算，使用已绑定的 KV。对应[上游 DMD 源码](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/dmd_block.py)的三个操作如下。

| 操作 | 每 Chunk 次数 | 对已提交历史的影响 |
|---|---:|---|
| `probe_step` | 4 | 读取历史，预测当前 Latent |
| `apply_transition` | 4 | 更新采样状态，按计划重加噪 |
| `commit_block_kv` | 1 | 对最终 Latent 执行前向并提交 |

探索 Last-step KV Reuse 时要单独测量精度变化，保留完整写回作为对照。

### WanStreamingDecoder：跨 Chunk 解码

<LingBotFlow kind="vae" />

复用 Wan VAE 网络，适配器提供初始化、`decode_chunk` 和重置。请求 A 的时间卷积特征只供 A 的后续解码使用，不能混入请求 B，也不能用 Transformer 的 KV 替代。

## 9. 一次 33 帧请求的完整旅程 {#journey}

<LingBotJourney />

图中用一条跨列箭头表示 Engine 和 Executor 对命令的逐层转发。若 Runner 直接满足 Executor Protocol，对应两列指向同一实例。最终结果交给上层前需确保输出已脱离待释放的缓存。实际实现可在构造最终 StageOutput 后立即清理，无需等待调用者再次迭代。

[上游 DMD 执行器](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/dmd_block.py)对同一 Chunk 执行四次预测。第四次预测使用更新前的输入，调度器随后才得到干净 Latent。标准路径还要用最终 Latent 做第五次 DiT 前向，保存供下一个 Chunk 读取的 KV。

| nano 拟议调度步 | Chunk | 本步工作 | 累计提交 Chunk 数 | 视频输出 |
|---|---:|---|---:|---|
| 1–3 | 0 | 每步一次预测与更新 | 0 | 无 |
| 4 | 0 | 第四次更新、写回、解码 | 1 | 9 帧 |
| 5–7 | 1 | 固定读取 Chunk 0 的历史 | 1 | 无 |
| 8 | 1 | 写回 Chunk 1，沿用解码状态 | 2 | 12 帧 |
| 9–12 | 2 | 重复四步，末步完成请求 | 3 | 12 帧 |

3 个 Chunk 对应 **12 次 Stage 调度、15 次 DiT 前向、3 次输出**。仅最后一次输出的 `finished` 为真。因果 VAE 在 Chunk 0 输出 1 + 2 × 4 = 9 帧，后续每个 Chunk 输出 3 × 4 = 12 帧。因此标准有限请求生成 $N$ 个 Chunk 时，帧数为 $9+12(N-1)$。81 帧需要 7 个 Chunk、35 次 DiT 前向。

[逐步演示](./LingBot-World#demo)把第四次更新与写回分开显示，便于观察两次前向的输入差异。图中的点击次数与这里的 Stage 调度步数口径不同。

### 逐层调用次数

| 层次 | 方法或事件 | 正常完成 33 帧的预期次数 |
|---|---|---:|
| 入口 | `submit`、`add_request`、`initialize_request` | 各 1 |
| 调度 | `Stage.step` | 12 |
| 执行 | Engine、Executor、Runner 的 `execute_step` | 各 12 个逻辑调用 |
| 绑定 | Bind、Unbind | 各 12 |
| 条件 | `prepare_encode` / `prepare_next_chunk` | 1 / 2 |
| 预测 | `denoise_step`、`step_scheduler` | 各 12 |
| 提交 | `post_decode`、KV Commit、VAE Chunk Decode | 各 3 |
| 主干 | `Transformer.forward` | 12 + 3 = 15 |
| 输出 | StageOutput、OmniOutput | 各 3 |
| 回收 | `release_request`、`close_session` | 各 1 |

表中按请求统计，模型规格可在装配阶段缓存。多 Rank 验证时应分别统计每个 Runner 的调用，用户侧仍只接收三次输出。

## 10. 首版范围与扩展顺序

| 变化方向 | 首版 | 通过基线验证后 |
|---|---|---|
| 调度 | 复用 Orchestrator，新增 CausalDiffusionStage 和 RequestState | 并发 Session、独立 Scheduler |
| 执行 | ARDiffusionEngine、Executor Protocol、单进程 Runner | 分布式 Worker、TP / SP 算子与通信 |
| 运行状态 | Runner 按请求绑定 KVState 和模型状态 | 多 Session 容量管理 |
| 存储 | 不可变 Spec、DenseVideoKVCache | 窗口、分页、低精度 KV |
| 模型 | LingBotWorldPipeline、DMD、相机、DiT，复用 UMT5 和 Wan VAE | 用第二个模型检验接口通用性 |

首版限制由配置显式检查。模型按需显式导入，保留全局唯一命名。引入新后端时，先验证同一条执行命令能否产生一致的进度和输出，再考虑吞吐优化。

### 建议目录

```text
nano_vllm_omni/
├── stages/causal_diffusion/
│   ├── engine.py           # 执行后端装配和生命周期
│   ├── executor.py         # Executor Protocol
│   ├── stage.py            # 调度与部分输出
│   ├── model_runner.py     # 请求执行与 KV 绑定
│   ├── protocol.py         # 模型执行契约
│   ├── state.py            # 通用请求进度
│   └── kv_cache.py         # 历史缓存契约和存储
└── models/lingbot_world/
    ├── config.py           # 官方配置与迷你配置
    ├── engine.py           # 请求、结果和引擎
    ├── pipeline.py         # 显式装配与模型状态
    ├── transformer.py      # 视频主干
    ├── attention.py        # 时空位置与历史可见性
    ├── camera.py           # 相机几何与条件
    ├── dmd_block.py        # DMD 预测和历史提交
    ├── scheduler.py        # DMD 采样更新
    └── vae.py              # 有状态编解码
```

配置实现 `.to_json_dict()`，公开类型使用 `LingBotWorld` 前缀，跨 Stage 键统一在 `payload.py` 声明。仅当测量表明解码需要独立调度时，再通过 Connector 将 Latent 传给 GenStage。

## 11. 开发里程碑与验收

| 阶段 | 交付内容 | 验收条件 |
|---|---|---|
| M1 | 迷你 DiT、相机调制、DMD 更新 | 单个 Chunk 前向形状正确，输出有限，修改相机条件能改变预测 |
| M2 | CausalDiffusionStage、连续 KV | 3 个 Chunk 共 12 次调度、15 次主干前向、3 次提交，历史长度只在提交时变化 |
| M3 | 动作更新与流式 VAE | CPU 迷你闭环在 3 秒内输出 9、12、12 帧，取消后新请求状态独立 |
| M4 | 14B 权重、位置与窗口、相机历史 | 固定官方轨迹逐层对齐，覆盖 Chunk 1 及第一次窗口淘汰 |
| M5 | 分页 KV、性能分析 | 同一条件下验证输出一致性，再比较峰值显存、吞吐和延迟 |

迷你配置使用 2 层、4 头、每头 16 维、FFN 128，缩小空间尺寸。保留 36 输入通道、16 输出通道、每个 Chunk 包含 3 个 Latent Frame、四步采样与一次正式提交。迷你模型验证执行机制，视频质量由真权重实验评估。

### 最小回归集

- **因果性**：固定初始噪声，仅修改 Chunk 2 动作。前 2 个 Chunk 保持一致，Chunk 2 响应新条件。
- **缓存正确性**：在相同掩码和位置编码下，对比历史重算与缓存复用。人为中断某层写回，确认未提交的 Chunk 不可见。
- **解码连续性**：相同 Latent 按 Chunk 解码后拼接，与完整因果解码比较，单独检查 Chunk 0 边界。
- **隔离与回收**：分别在去噪中、写回中和 Chunk 结束时取消或注入异常。后续请求不能读取前一请求的状态。
- **分层约束**：运行 `PYTHONPATH=. pytest -v tests/`，包含 AST 导入护栏与新增模型测试。

### 真权重差异定位

按下列顺序逐点保存和比较中间张量，记录形状、数据类型、最大绝对误差及相对误差。判定容差随精度和参考实现确定。

1. 文本向量、图像 Latent、时间掩码、相机射线特征。
2. Patch 投影、首层注意力、第一次去噪预测。
3. Chunk 0 最终 Latent、逐层干净 KV、Chunk 1 位置偏移。
4. 窗口首次淘汰前后的可见位置、相机历史选择。
5. 流式 VAE 拼接结果与离线视频。

有限请求要对齐随机数消耗顺序。上游先生成整段初始噪声，再逐个 Chunk 切片，重加噪继续使用同一生成器。仅设置相同 Seed 无法消除采样顺序造成的差异。

### 性能记录

使用 `orchestrator.trace_summary()` 统计 Stage 步数和耗时。在基准脚本中记录 TTFC、P95 Chunk 延迟、稳态 FPS、动作到首个受影响画面的延迟和峰值显存。GPU 计时需处理异步执行，避免把提交 Kernel 的时间当成完整计算耗时。

以 24 FPS 播放时，12 帧对应 500 ms。稳态平均交付间隔超过这一预算会消耗播放缓冲。即使吞吐达标，动作仍可能因等待下一个 Chunk 和播放队列产生额外延迟，需单独测量。

[返回原理篇](./LingBot-World) · [上游 Runner 能力契约](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/docs/design/ar_diffusion_pipeline_capability.md) · [KV 后端设计](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/docs/design/feature/ar_diffusion_kv_backends.md)
