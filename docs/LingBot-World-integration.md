---
description: LingBot-World 2.0 Causal Fast 14B 的张量契约、单阶段 AR-Diffusion 调度、视频 KV 显存估算与 nano 接入验收计划。
---

<script setup>
import LingBotFlow from './components/LingBotFlow.vue'
import LingBotBudget from './components/LingBotBudget.vue'
</script>

# LingBot-World 2.0 接入设计与验收计划

**状态：设计阶段。** 首个交付目标是让 CPU 迷你模型通过同一个请求连续生成 3 个 Chunk，验证因果注意力、历史写回和流式输出。14B 真权重对齐与性能优化分开验收。

[原理篇：AR-Diffusion 与实时交互](./LingBot-World) 提供注意力矩阵和分步演示。本篇给出实现时需要遵守的张量形状、状态边界和测试条件。下文的 nano 新接口均为拟议设计。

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

## 2. 从权重配置推导张量形状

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

```text
输入 X
  ↓ 归一化与扩散时间步调制
  ↓ Q/K/V 投影，QK RMSNorm，时空 RoPE
  ↓ 自注意力：当前 Chunk 查询可见历史及当前 Chunk
  ↓ 门控残差
  ↓ 相机调制：X ← (1 + scale) ⊙ X + shift
  ↓ 文本交叉注意力与残差
  ↓ 归一化与时间步调制
  ↓ FFN：5120 → 13824 → 5120，门控残差
下一层
```

首个数值检查点放在 Patch 投影之后。若此处已偏离，先检查通道顺序和时间、行、列的展平顺序。若 Chunk 0 一致、Chunk 1 才偏离，优先检查跨 Chunk 位置偏移和历史 KV。

## 3. 一个 Chunk 需要多少次计算？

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

## 4. 历史 KV 与单卡预算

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

## 5. nano 的接口与状态机

### 对照现有代码

现有 `DiffusionStage.step()` 完成一轮扩散就设置 `finished=True`。世界模型需在此处分支，决定继续准备下一个 Chunk 还是释放请求。[现有接口](./interfaces)中的 `OmniOutput.video`、`fps`、`chunk_idx` 和 `finished` 已能表达流式视频结果。

| 新增抽象 | 职责 |
|---|---|
| `CausalDiffusionRequestState` | 保存请求 ID、Chunk 编号、Chunk 内步数、当前 Latent、时间表、随机数生成器和模型状态引用 |
| `ARDiffusionPipelineProtocol` | 约定条件准备、预测、更新、解码与关闭方法 |
| `ARDiffusionModelRunner` | 初始化请求资源，每步绑定 KV 并执行 Pipeline，结束时回收资源 |
| `ARDiffusionKVCacheSpec` | 声明层数、头数、每帧 Token 数、窗口和 dtype |
| `ARDiffusionKVState` | 持有请求独立的缓存引用、已提交长度和临时状态 |
| `VideoKVCache` | 读取历史、预留当前 Chunk、逐层暂存、按 Chunk 提交与释放 |
| `CausalDiffusionStage` | 推进状态机，输出部分结果，处理取消和异常 |

`LingBotWorldState` 放在模型包里，保存文本、图像条件、相机位姿、检索历史和 VAE 状态。通用层不解释相机坐标，也不依赖特定的采样公式。后续接入 Vidu S3 时优先验证生命周期能否复用，再决定是否增加公共接口。

### ARDiffusionPipelineProtocol 在架构中的位置

<LingBotFlow kind="runtime" />

`ARDiffusionModelRunner` 管理请求资源并调用具体 Pipeline。`LingBotDMDBlockRunner` 只负责模型侧的 DMD 预测、采样更新和 Clean KV Commit。前者按请求管理缓存，后者使用绑定的缓存视图。

### 一次调度的伪代码

上游 `prepare_encode()` 会准备 Chunk 0。下面的 nano 方案沿用这个约定，仅在后续 Chunk 开始时调用 `prepare_next_chunk()`。Chunk 0 准备时需包含初始相机条件。

```python
def step(self):
    state = self.current
    try:
        if state.step_in_chunk == 0:
            self.apply_pending_updates(state)
        video = self.runner.execute_step(state)
        if video is None:
            return []

        last = state.chunk_idx + 1 == state.num_chunks
        output = self.make_output(state, video, finished=last)
        if last:
            self.release(state)
        else:
            state.chunk_idx += 1
            state.step_in_chunk = 0
        return [output]
    except Exception:
        self.release(state)
        raise
```

Runner 每次执行时临时绑定 KV。下例的绑定作用域结束后，请求仍拥有历史 KV。

```python
def execute_step(self, state):
    kv_state = self.sessions[state.req_id]
    with self.pipeline.bind_ar_diffusion_state(kv_state):
        if state.step_in_chunk == 0:
            if state.chunk_idx == 0:
                self.pipeline.prepare_encode(state)
            else:
                self.pipeline.prepare_next_chunk(state)

        pred = self.pipeline.denoise_step(state)
        self.pipeline.step_scheduler(state, pred)
        if state.step_in_chunk < len(state.timesteps):
            return None
        return self.pipeline.post_decode(state)
```

`release()` 应可重复调用。写回途中失败时丢弃未提交的状态，关闭请求并回收缓存。若解码在提交后失败，同样终止请求，避免重试时重复提交。

### 离线、流式和交互共用一条路径

| 拟议 API | 输入与输出 |
|---|---|
| `engine.generate(request)` | 读取固定轨迹，顺序拼接所有输出的 Chunk |
| `engine.stream(request)` | 逐个 Chunk 交付 `OmniOutput` |
| `submit / update_camera / step / abort` | 在同一请求中接收控制事件并逐步推进 |

固定轨迹使用 `poses.npy [F,4,4]` 与 `intrinsics.npy [F,4]`。实时路径需给 Orchestrator 增加从外部请求 ID 到活跃 Stage 的更新路由，复用 `BaseStage.update_request()`。首版约定在 Chunk 开始时锁定条件，Chunk 内到达的新速度保留最新值，位姿增量按顺序合成。

上游使用 `WS /v1/realtime/video` 和 `session.interaction` 接收结构化 SE(3) 控制。nano 先使用同步 Python 调用验证同一语义，暂缓 WebSocket、多进程和跨请求 Tick 会话。详见[上游会话契约](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/docs/design/feature/realtime_ar_diffusion.md)。

### 建议目录

```text
nano_vllm_omni/
├── stages/causal_diffusion/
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

## 6. 开发里程碑与验收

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
