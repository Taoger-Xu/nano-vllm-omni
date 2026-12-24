---
description: LingBot-World 2.0 Causal Fast 的分块因果注意力、DMD 采样、KV 写回、流式 VAE 与 vLLM-Omni 单阶段执行。
---

<script setup>
import WorldFigure from './components/WorldFigure.vue'
</script>

# LingBot-World 2.0：分块扩散与实时交互

**块间自回归，块内扩散。** vLLM-Omni 用一个 Diffusion Stage 执行整段生成。一个长请求持续接收相机控制，每完成一个块就返回一组视频帧。

本文对应 [vLLM-Omni `ac8feb0` 的部署配置与模型说明](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/recipes/Robbyant/LingBot-World-2.0.md)，权重为 `robbyant/lingbot-world-v2-14b-causal-fast-diffusers`。以下参数限定于该版本的标准写回路径。

## 从视频生成到可交互生成

普通整段视频扩散在采样开始时确定输出时间范围，所有时间位置一起去噪。即使把完成的视频分段发送给客户端，之后收到的动作也无法改变已生成的内容。LingBot-World 将时间轴划分为连续的 **Chunk（视频块）**。上一块完成后，模型可以结合最新相机条件生成下一块。

| 模型 | 一轮生成的对象 | 下一轮需要保留什么 |
|---|---|---|
| [Qwen2.5-Omni](./Qwen2.5-Omni-3B) 的语言主干 | 一个文本 Token | 之前位置的 Attention KV |
| LingBot-Video 的整段扩散 | 整段视频的一次去噪更新 | 更新后的整段 Latent、采样进度 |
| LingBot-World 2.0 | 一个块内多次去噪，再推进视频时间 | 已提交的视频 KV、相机状态、VAE 时序特征 |

[初代 LingBot-World](https://github.com/Robbyant/lingbot-world) 包含 Base 与 Fast 等版本。本文讨论的 [v2 Causal Fast](https://github.com/Robbyant/lingbot-world-v2) 支持相机控制下的因果分块生成。这里的“交互”具体指改变观察位置和方向，模型根据视觉历史预测新视角的画面。物体能否在长时间遮挡后准确重现，仍需用回访轨迹验证。

## 1. 模型结构与输入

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

### 两层循环分别推进什么

Latent 是 VAE 使用的压缩视频表示，形状写作 `[B, C, T, H, W]`。沿时间轴取出一个块后，DiT 还要把它切成多个空间 Patch。因此 **Chunk 是生成单位，Patch Token 是注意力计算单位**。缓存容量要按 Token 数估算。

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

[相机编码源码](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/diffusion/models/lingbot_world/camera.py) · [Transformer 实现](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/diffusion/models/lingbot_world/transformer.py)

## 2. 块内去噪与历史提交

生成块 1 时，各层 Attention 的查询 $Q_1$ 来自当前块，键和值包含可见历史和当前块。省略位置编码和掩码，可写为

$$
Y_1 = \operatorname{Attention}(Q_1, [K_0; K_1], [V_0; V_1]).
$$

分号表示沿序列维拼接。块内各位置共同去噪，块间保持因果顺序。已经完成的块 0 无需读取块 1，因此它的 KV 可以复用。

<WorldFigure kind="mask" />

当前块包含 **3 个 Latent 帧**。每次去噪都会改变当前 Latent，因此四次预测产生的临时 KV 不能作为四段历史追加。[DMD 块执行器](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/diffusion/models/lingbot_world/dmd_block.py)在最后一次更新后，用干净 Latent 再做一次前向计算，提交一次历史 KV。

### 第四次预测为何还不能直接写回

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
| 前七块合计 | 0–20 | 9 + 6 × 12 = 81 | 35 |

因果 VAE 首次解码单独处理首帧，后续每个 Latent 帧还原 4 帧。解码器跨块保留时间卷积特征，避免每块都重复首帧初始化。演示只模拟执行顺序，未加载权重。

## 3. 历史窗口与分页

**窗口决定哪些历史可见，页表决定它们存在哪里。** Attention Sink 固定保留早期位置，滑动窗口保留近期位置。实际窗口大小和相机历史检索策略取决于模型配置。

<WorldFigure kind="pages" />

模型通过 `ARDiffusionKVCacheSpec` 声明层数、KV 头数、每帧 Token 数、提交粒度、窗口和临时空间需求。Runner 管理物理页，只在执行期间向 Pipeline 绑定 KV 视图。[缓存契约](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/docs/design/ar_diffusion_pipeline_capability.md) · [分页后端](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/docs/design/feature/ar_diffusion_kv_backends.md)

### 缓存容量怎样估算

对单请求、单分支、各层布局相同的自注意力，设层数为 $L$，可见历史为 $F$ 个 Latent 帧，每帧 $P$ 个 Token，每层有 $H$ 个 KV 头，每头维度 $D$，每个元素占 $b$ 字节。历史 KV 的有效数据量为

$$
M_{KV} = 2 L F P H D b.
$$

系数 2 来自 K 和 V。分辨率增大时，每帧的 Patch 数 $P$ 增加。延长历史时，$F$ 增加。分页能减少按最大长度预留的浪费，无法降低这些有效数据本身的大小。

| 状态 | 何时更新 | 何时失效 |
|---|---|---|
| 视频自注意力 KV | 每块完成一次提交 | 超出保留窗口或请求结束 |
| 当前块临时 KV | 每次预测 | 当前计算结束后可复用空间 |
| 文本交叉注意力 KV | 首次投影文本条件 | 条件改变或请求结束 |
| VAE 编码与解码特征 | 随对应时序卷积推进 | 序列重置或请求结束 |

显存预算还要另计临时空间、文本 KV、相机历史、VAE 特征与物理页取整开销。排查显存增长时，应分别记录已生成的总帧数和仍驻留在缓存中的帧数。

## 4. vLLM-Omni 的单 Stage 执行

### 自回归为什么没有单独的 ARStage

这里没有独立的词表采样步骤。产生下一块所需的预测、采样更新和历史写回都由同一套视频扩散计算完成。若把外层循环拆成语言模型的 ARStage，就要额外适配 Token ID、Logits、采样器和按 Token 追加的缓存接口。

上游以可单独调度的执行边界划分 Stage。Orchestrator 路由请求和输出，Runner 管理缓存的分配与绑定，Pipeline 解释相机条件并调用具体网络。网络模块数量不决定 Stage 数量。

<WorldFigure kind="stage" />

[拓扑配置](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/model_executor/models/lingbot_world/pipeline.py)仅声明 `stage_id=0`。[模型 Pipeline](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/diffusion/models/lingbot_world/pipeline.py) 的执行顺序如下。

| 时机 | 方法 | 状态变化 |
|---|---|---|
| 请求开始 | `prepare_encode` | 编码静态条件，准备首块 |
| 每次预测 | `denoise_step` | 读取历史 KV，预测当前块的去噪结果 |
| 每次更新 | `step_scheduler` | 更新 Latent，递增 `step_in_chunk` |
| 块末 | `post_decode` | 提交干净 KV，更新 VAE 状态，输出视频 |
| 继续生成 | `prepare_next_chunk` | 推进时间位置，准备下一块条件与噪声 |
| 结束或失败 | `close_ar_diffusion_session` | 清理模型状态，Runner 释放缓存 |

## 5. 实时交互与会话生命周期

| 模式 | 请求边界 | 控制输入 |
|---|---|---|
| LingBot 离线回放 | 一次请求生成整段视频 | `poses.npy [F,4,4]` 和 `intrinsics.npy [F,4]` |
| LingBot 实时 Stepwise | 一个长请求，多次输出 | `WS /v1/realtime/video` 接收 `session.interaction` |
| 上游通用 Tick | 每块一次请求，跨请求保留 Session | 通过独立 `session_id` 关联历史 |

实时路径由客户端将按键转换成 SE(3) 平移和旋转。LingBot v2 使用请求 ID 关联相机、KV 和 VAE 状态，生命周期随请求结束。[实时会话说明](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/docs/design/feature/realtime_ar_diffusion.md)

### 一条控制事件如何影响输出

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

一次交互涉及三个不同的进度。事件 ID 标识输入，`chunk_idx` 标识输出时间段，`step_in_chunk` 标识当前去噪进度。一块生成期间可能收到多个事件，也可能没有新事件。服务需要保留相机状态，才能把事件转换成连续轨迹。

流式输入和流式输出可以分别验证。先回放固定轨迹，检查每完成一块就能收到视频。再保持请求活跃，在运行中改变相机方向，检查后续块是否使用更新后的条件。只做第一项无法验证交互。

## 6. nano 接入方案（规划）

首版采用单请求、单 Stage、连续 KV。沿用 [BaseStage 与 Orchestrator 接口](./interfaces)，将相机几何、DMD 和 VAE 留在模型目录。

### 现有接口与缺口

现有 `DiffusionStage.step()` 在整轮去噪结束后设置 `finished=True`。世界模型需要区分两个事件：**块完成时返回视频，请求完成时才释放全部状态**。现有 `OmniOutput` 已经携带 `video`、`fps`、`chunk_idx` 和 `finished`，输出格式可以沿用。

`BaseStage.update_request()` 为运行中更新预留了入口。还需要把用户的控制事件送到活跃请求，并实现模型侧的条件更新。以下类型名和接口属于 nano 设计建议，尚未接入真权重。

| 模块 | 最小改动 |
|---|---|
| Engine / Orchestrator | 将外部动作按 `req_id` 路由到 `update_request()` |
| `CausalDiffusionStage` | 维护 `chunk_idx` 和 `step_in_chunk`。前三步返回空列表，第四步后写回、解码、输出，仅末块标记 `finished=True` |
| `ARDiffusionPipelineProtocol` | 对齐上游准备、预测、更新、解码与清理方法 |
| `VideoKVCache` | 分离历史读取和块末提交。先验证连续张量，再加入窗口和分页 |
| `LingBotWorldState` | 保存条件、相机位姿、随机数生成器和 VAE 状态。结束、异常或取消时清理 |

**动作生效规则建议**：块开始时固定条件，块内新事件留给下一块。速度取最新值，位姿增量按顺序合成。只有需要独立调度解码时，再拆成 `CausalDiffusionStage → GenStage`。

<WorldFigure kind="control" />

### 一次 step 的执行边界

下列伪代码保留现有逐步调度方式。每次调用只做一次去噪预测。块末调用额外完成写回和解码，外层在两次调用之间可以接收动作。

```python
def step(self):
    state = self.current
    if state.step_in_chunk == 0:
        self.pipeline.prepare_next_chunk(state, self.take_updates())

    pred = self.pipeline.denoise_step(state)
    self.pipeline.step_scheduler(state, pred)  # 更新 Latent 并递增块内步数
    if state.step_in_chunk < len(state.schedule):
        return []

    video = self.pipeline.post_decode(state)  # 提交一次历史并解码
    last = state.chunk_idx + 1 == state.num_chunks
    output = self.make_output(state, video, finished=last)
    if last:
        self.release(state)
    else:
        state.chunk_idx += 1
        state.step_in_chunk = 0
    return [output]
```

这里假定请求初始化只准备静态条件，由首次 `step()` 准备块 0。实现时必须避免首块被准备两次。取消、异常与正常结束应共用释放逻辑，清除待处理动作、KV、VAE 状态和随机数生成器引用。

### 目录与演进顺序

```text
nano_vllm_omni/
├── stages/causal_diffusion/
│   ├── stage.py       # 通用块进度、执行协议与生命周期
│   └── kv_cache.py    # 历史读取、提交与释放
└── models/lingbot_world/
    ├── engine.py      # 请求、控制更新与输出
    ├── pipeline.py    # 条件、采样和解码装配
    ├── camera.py      # 相机轨迹与几何编码
    ├── transformer.py # 因果视频主干
    ├── scheduler.py   # DMD 采样更新
    └── vae.py         # 时序编解码状态
```

1. **连续 KV**。用单请求和固定轨迹跑通三个块。保留重算历史的参考路径，先验证写回时机。
2. **有界历史**。加入 Sink 和近期窗口，用超过窗口长度的轨迹验证淘汰。物理存储可以复用，但时间位置必须遵循模型的位置编码规则。
3. **分页 KV**。保持读取和提交接口不变，替换存储后端。底层分配器可以评估复用，视频块的临时 KV 和提交逻辑仍独立处理。
4. **按测量结果拆分解码**。如果需要单独调度 VAE，可通过 Connector 传递 Latent，并为 GenStage 增加按请求维护的解码状态。单卡拆分后还要测量是否真正发生计算重叠。

## 7. 正确性与性能验证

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

### 上游源码阅读顺序

| 入口 | 建议跟踪的对象 |
|---|---|
| [部署 YAML](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/deploy/lingbot_world_v2_stepwise.yaml) → [Stage 配置](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/model_executor/models/lingbot_world/pipeline.py) | 单阶段拓扑和执行参数 |
| [Pipeline](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/diffusion/models/lingbot_world/pipeline.py) → [DMD Block](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/diffusion/models/lingbot_world/dmd_block.py) | 一次预测、一次更新和一次块末提交 |
| [动作解析](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/diffusion/models/lingbot_world/actions.py) → [相机编码](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/diffusion/models/lingbot_world/camera.py) | 控制事件到射线特征的转换 |
| [Runner 契约](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/docs/design/ar_diffusion_pipeline_capability.md) → [KV 后端](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/docs/design/feature/ar_diffusion_kv_backends.md) | 请求绑定、缓存所有权和异常释放 |
