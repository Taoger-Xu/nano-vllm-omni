---
description: 从 LLM 自回归和 DiT 去噪出发，逐步理解 LingBot-World 2.0 的相机控制、视频 KV、流式解码和 vLLM-Omni 单 Stage 接入。
---

<script setup>
import WorldFigure from './components/WorldFigure.vue'
</script>

# LingBot-World 2.0 实战：按下方向键后，下一段画面怎样生成？

你面前是一张森林小路的照片。按住 W，路边的树慢慢靠近。松开 W，向右转动鼠标，刚才在画面右侧的树移到了中央。

模型怎么知道那棵树刚才在哪里？如果它已经生成了未来五秒，你现在转动鼠标又能改变哪一帧？

我们用一个三段视频的例子来回答。你只需要了解 LLM 的分词、Attention、FFN、自回归生成，以及 DiT 的基本去噪过程。读到中途，可以[亲手推进这三段视频的计算](#demo)。

::: info 本篇的实战范围
案例采用 [vLLM-Omni 接入的 LingBot-World 2.0 Causal Fast](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/recipes/Robbyant/LingBot-World-2.0.md)。图中演示的是调度过程，不加载模型权重。nano 中的世界模型仍在规划，最后一节给出接入设计和验证方法。
:::

## 一、从生成一个词到生成一段视频

### LLM 增加位置，DiT 更新位置

让语言模型续写“今天天气”。分词器把文字变成 Token ID，Embedding 把每个 ID 变成向量。Attention 让当前位置读取上下文，FFN 再加工各位置的表示。最后，模型给出下一个 Token 的概率。假设采样得到“很”，下一轮就可以接着预测“好”。

图像 DiT 也能用 Attention 和 FFN。把图像表示切成小块（Patch），再把每块投影成一个向量，Transformer 就得到了一串可处理的输入。区别在于每轮计算后，哪些位置会变化。

```text
LLM   第 1 轮   [今天] [天气] → [很]
      第 2 轮   [今天] [天气] [很] → [好]

DiT   初始      [噪声] [噪声] [噪声] [噪声]
      中间      [树冠] [天空] [树干] [小路]  轮廓逐渐清楚
      最后      [树冠] [天空] [树干] [小路]  同一组位置继续细化
```

这里的分词和画面内容仅作示意。DiT 实际预测的是连续数值，采样调度器（Scheduler）根据这些预测和当前噪声强度，算出下一步要送回 DiT 的输入。

### 视频多了时间，为什么还要压缩？

假设每帧只有四个 Patch。把三帧排成一串，就能看到视频 Transformer 要处理的两种关系。

```text
帧 0           帧 1           帧 2
[A0 B0]        [A1 B1]        [A2 B2]
[C0 D0]        [C1 D1]        [C2 D2]

展开 → [A0 B0 C0 D0 | A1 B1 C1 D1 | A2 B2 C2 D2]
```

同一帧里，树干和树冠应该连在一起。跨帧看，相机向前走时，树干应该逐渐变粗。时间和空间位置编码让模型能够区分这些位置，Attention 则让它们交换信息。

真实视频大得多。81 帧、每帧 832 × 480、三个颜色通道，一共约 9704 万个数值。视频模型通常使用 **VAE**，可以先把它理解为学出来的视频压缩器。

| 表示 | 形状示例，按批次、通道、时间、高、宽排列 |
|---|---|
| 原始视频 | `[1, 3, 81, 480, 832]` |
| 压缩表示（Latent） | `[1, 16, 21, 60, 104]` |

示例中空间每边缩小 8 倍，时间上保留首帧，之后每 4 帧对应一个压缩时间位置，所以得到 1 + 80 ÷ 4 = 21 个位置。**一个 Latent 帧和一张可播放画面是不同的单位。**

生成时，VAE 编码器负责压缩给定的首帧。未来画面还不存在，模型从随机的 Latent 噪声开始去噪，最后由 VAE 解码器还原出可播放的像素。

## 二、用户什么时候能改变未来？

假设普通视频 DiT 一次联合生成五秒。观看到第二秒时，你决定右转，但后三秒已经生成了。要让动作影响后续画面，可以把生成过程切成短视频块，称为 **Chunk**。先交付一块，再结合新的相机动作继续生成。

| 比较项 | LLM | LingBot-World |
|---|---|---|
| 已知历史 | 之前的 Token | 之前的视频块及条件 |
| 下一次追加 | 一个 Token | 一组 Latent 帧 |
| 怎样得到它 | 从词表概率采样 | 对当前块多次去噪 |
| 怎样展示 | 将 Token 还原成文字 | 将 Latent 解码成视频 |

类比到这里就够了。一个视频块内部仍然有很多 Patch Token，不能把它当成 Attention 里的单个向量。

下面的伪代码把两层循环放在一起。先看缩进，外层循环决定**生成到哪段时间**，内层循环决定**这一段还有多少噪声**。

```python
for block in range(3):
    camera = prepare_camera(block)
    x = sample_noise()

    for t in timesteps:
        prediction = dit(x, t, history_kv, camera, text, image_condition)
        x = scheduler.step(prediction, t, x)

    commit_clean_kv(x, history_kv)
    yield streaming_vae.decode(x)
```

这种“块间自回归、块内扩散”的组合，在 vLLM-Omni 中叫 **AR-Diffusion**。

## 三、沿着一次右转看模型结构

<WorldFigure kind="model" />

第一块静止，第二块沿小路向前，第三块向右转。准备第三块时，模型需要回答三个问题。

- **这是哪里？** UMT5 文本编码器把“阳光下的森林小路”变成向量，Wan VAE 编码器提供首帧的外观信息。
- **刚才看到了什么？** DiT 的 Attention 从之前提交的历史中读取信息，例如那棵树与小路的相对位置。
- **接下来从哪里看？** 相机处理模块把转动转换成视角条件，注入当前块的计算。

### 从鼠标移动到相机向量

相机的**位姿**描述它在哪里、朝哪看。平移和旋转合起来可以用 SE(3) 刚体变换表示。相机的**内参**描述焦距和成像中心等信息。知道这两组参数，就能计算穿过每个像素、指向场景的空间射线。

想象你站着不动，向右转头。视线的起点没变，方向变了。模型用 Plücker 坐标表示这些射线，再把它们整理成与视频特征对应的向量。这样，向右转这个动作就能影响画面中的不同位置。

在上游实时接口中，客户端把按键或鼠标事件转换成结构化相机控制，通过 `session.interaction` 发送。离线复现则可以直接提供整段位姿与内参轨迹。可对照 [动作处理](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/diffusion/models/lingbot_world/actions.py)和[相机编码](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/diffusion/models/lingbot_world/camera.py)。

模型依靠学到的视觉规律延续场景。转回原处时，那棵树能否保持原样，仍然需要通过轨迹回放检验。

## 四、为什么去噪四次，历史只增加一次？

### 从 LLM 的因果注意力开始

回想 LLM 的 Q、K、V。当前位置用 Q 查询，历史位置提供 K 和 V。因果注意力限制了每个位置能看到的范围。追加“好”以后，前面的“很”仍然看不到“好”，所以可以复用它在每层算好的 K、V。这些保存下来的张量就是 KV Cache。

世界模型把类似的限制放到了视频块之间。读图时，先找到左边的“生成 1”，沿着这一行向右看。

<WorldFigure kind="mask" />

生成块 1 时，块 0 已经完成，可以读取。块 1 内的多个位置正一起去噪，可以相互参考。块 2 的动作尚未决定，不能提前参与计算。

### 当前块的 K、V 还会变

这时要小心套用 LLM 的经验。当前块每次去噪之后，输入都变了，对应的 K、V 也会变。若每次都追加，历史就会把同一段时间记录四遍。

LingBot-World 2.0 Causal Fast 的标准路径使用 DMD 蒸馏模型，以四次去噪预测完成一块。每次预测称为一次 **Probe**。最后一次更新得到干净 Latent 后，再用它做一次前向计算，把对应的 KV 正式写入历史，称为 **Commit**。因此计算开销还要算上这次写回。[查看上游块执行源码](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/diffusion/models/lingbot_world/dmd_block.py)

### 动手试试，什么时候能看到画面？ {#demo}

连续点击四次“下一步”，检查已输出帧数。再点一次，观察历史和画面怎样一起变化。继续推进到右转，看看模型此时能读到几块历史。

<WorldFigure kind="demo" />

每块有 3 个 Latent 帧。首块解码得到 1 + 2 × 4 = 9 帧，后续每块得到 3 × 4 = 12 帧。因此三块一共 33 帧，生成 81 帧则需要 7 块。

**为什么解码也要保存状态？** 视频 VAE 的时间卷积会参考之前的特征。如果每块都从头初始化，块与块的接缝可能出现跳变。流式 VAE 保留上一次解码需要的时间特征。它和 DiT 的 KV 分别服务于像素还原与历史注意力。

## 五、vLLM-Omni 怎样把循环变成可交互的服务？

### 一个 Stage 能包含多少个网络？

可以把 Stage 理解成调度器能够单独推进的计算单元。读过 [Qwen2.5-Omni 实战](./Qwen2.5-Omni-3B) 的读者可能见过 Thinker、Talker、Token2Wav 分阶段执行。LingBot-World 的[上游拓扑配置](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/model_executor/models/lingbot_world/pipeline.py)只声明了 **Stage 0，执行类型为 DIFFUSION**。

```text
用户 ── 首帧、描述、后续相机动作 ──→ 请求入口
                                      ↓
                                Orchestrator
                                      ↓
  ┌──────────── Stage 0 · Diffusion ────────────┐
  │ Runner     绑定本次请求的 KV，管理释放       │
  │ Pipeline   准备条件 → 逐步去噪 → 写回与解码  │
  │                 ↑                  │        │
  │                 └── 准备下一块 ────┘        │
  └──────────────────────┬──────────────────────┘
                         ↓
                    视频块返回用户
```

Orchestrator 负责请求路由和阶段编排。Stage 内部的 Runner 管理缓存资源，模型 Pipeline 负责具体计算。这里的自回归来自反复生成下一块，整个过程无需额外调用一个预测词表概率的语言模型。

打开[模型 Pipeline 源码](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/diffusion/models/lingbot_world/pipeline.py)，按下面的顺序搜索函数，就能把前面的两层循环找回来。

| 搜索函数名 | 观察什么 |
|---|---|
| `prepare_encode` | 请求开始时如何准备文本、首帧和第一块 |
| `denoise_step` | 当前块怎样读历史并执行一次预测 |
| `step_scheduler` | Latent 如何更新，块内步数何时加一 |
| `post_decode` | 干净 KV 在哪里提交，视频在哪里解码 |
| `prepare_next_chunk` | 哪些状态沿用，哪些要为下一块重新准备 |

### Session、Streaming 和 Paged KV 分别解决什么问题？

**Session 管理状态归属。** 两位用户可以共享模型权重，一人在森林，一人在海边。两人的相机、历史 KV、随机数生成器和解码状态必须分开。当前 LingBot-World v2 的 Stepwise 路径用一个长请求覆盖整段生成，Session 随请求结束或失败而释放。上游还有一次请求生成一块的 Tick 模式，阅读其他模型时要注意区分。[会话设计说明](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/docs/design/feature/realtime_ar_diffusion.md)

**Streaming 让输入输出持续流动。** 在 `WS /v1/realtime/video` 上，用户可以边看画面边发送新的相机控制。已经返回的画面不会被改写。动作何时出现在屏幕上，还取决于当前计算进度、传输和播放缓冲。

**Paged KV 管理显存位置。** 把显存划成固定大小的页，按需分配，再用页表记录逻辑顺序。比如历史的前三页可以落在物理页 2、5、8 上。一个视频块可能占用许多页。

分页本身不会限制历史总量。滑动窗口决定保留多少近期历史，Attention Sink 可以保留部分早期参考。模型还可能按相机位置选取历史。具体策略应以权重配置为准。[KV 后端设计](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/docs/design/feature/ar_diffusion_kv_backends.md)

### 播放流畅，为什么转头仍然觉得慢？

假设目标是每秒播放 24 帧，每个后续块包含 12 帧。为了持续播放，平均每 0.5 秒就得交付一块。即使达到了这个速度，用户转头时播放器里可能还排着半秒旧画面。评测时应分别记录首块延迟、稳态帧率，以及从输入动作到第一帧对应画面出现的时间。

## 六、nano 如何用最少的改动验证交互？

先做一个单请求实验。沿用上游单 Diffusion Stage 的拓扑，在 nano 中用一个独立的 `CausalDiffusionStage` 实现分块执行。这个类名是接入建议。模型全景中的“因果扩散 ↔ 流式 VAE”可以先放在同一阶段内，两者各自保存状态。

### 先找已有的接口

| nano 已有能力 | 在世界模型中怎样用 |
|---|---|
| `BaseStage.add_request()` | 初始化首帧、Prompt 和请求状态 |
| `BaseStage.update_request()` | 实现接收待处理动作的逻辑，补上外部路由 |
| `Orchestrator.step()` | 推进计算，允许调用方在两步之间提交动作 |
| `OmniOutput.video / chunk_idx / finished` | 逐块返回视频，仅最后一块结束请求 |
| `abort()` | 清理请求的 KV、相机和 VAE 状态 |

现有 `DiffusionStage` 在一轮去噪完成后返回最终结果。世界模型要区分“这一块完成”和“整个请求完成”。为此保留两个进度变量，`chunk_idx` 记录视频时间，`step_in_chunk` 记录块内去噪进度。可对照[项目接口说明](./interfaces)。

### 用一个小实验检查两种进度

下面是可直接运行的纯 Python 调度实验。它只打印事件，不生成像素。试着把右转动作提前到第二块，观察第一块是否改变。

```python
actions = ["静止", "向前", "右转"]
history = []
frames = 0

for chunk_idx, action in enumerate(actions):
    for step_in_chunk in range(4):
        # 同一块的四次预测都读取同一份已提交历史
        assert len(history) == chunk_idx
        print(chunk_idx, step_in_chunk, action, list(history))

    # 用编号模拟正式提交的历史块
    history.append(chunk_idx)
    frames += 9 if chunk_idx == 0 else 12
    finished = chunk_idx == len(actions) - 1
    print("累计帧数", frames, "请求结束", finished)

assert frames == 33 and history == [0, 1, 2]
```

把这段循环搬进 Stage 时，每次 `step()` 推进一步去噪。前三步返回空列表，第四步完成后做写回和解码，返回一个视频块。若还有下一块，就重置块内进度，保留历史。

第一版建议在每块开始时固定相机条件。块内收到的新动作留到下一块使用。速度控制可以取最新值，位姿增量则要依次合成。这样就能明确回答开头的问题：如果生成第二块期间收到右转，第三块才开始体现它。

### 按什么顺序接入？

1. **先跑通三块。** 用 CPU 迷你权重和固定动作轨迹验证输出顺序、9/12/12 帧和最后一次 `finished=True`。按仓库约定，把端到端测试控制在 3 秒内。
2. **再检查历史。** 先用连续张量保存 KV。对照相同因果掩码下重新计算历史的结果，验证每块只写回一次。再比较流式解码与整段因果解码的结果。
3. **加入交互与取消。** 固定首帧、随机种子和噪声采样顺序，只修改第三块动作。前两块应保持一致。中途取消后，新请求不能读到旧场景。用 `trace_summary()` 核对执行步数。
4. **最后接真权重和分页。** 先回放官方相机轨迹，对齐几何编码、位置、历史选择和采样流程。确认结果正确后，再比较连续 KV 和分页 KV 的显存、速度与输出。只有需要单独调度解码时，再考虑拆出 `GenStage`。

14B 级主干仅按 BF16 参数粗估就约占 26 GiB，此外还有文本编码器、VAE、历史 KV 和临时张量。先用小模型验证调度，可以把显存问题和模型逻辑问题分开排查。

回到森林里的那次右转。**相机条件决定接下来往哪里看，历史 KV 提供之前看到的内容，块内去噪生成新画面，流式 VAE 把它连续地交给用户。** 当你能在上游源码里分别找到这四件事，就可以开始实现 nano 的第一条分块推理测试了。
