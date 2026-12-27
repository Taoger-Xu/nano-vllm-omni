---
pageClass: model-guide
description: 跟踪 LingBot-World 2.0 Causal Fast 从视频 Patch 到输出 Latent 的形状，拆解时间调制、相机条件、文本注意力与历史 KV。
---

<script setup>
import LingBotFlow from './components/LingBotFlow.vue'
import WorldFigure from './components/WorldFigure.vue'
</script>

# LingBot-World 2.0 Causal Fast

给定首帧、Prompt 和相机动作，模型每次生成一个 Chunk。**Chunk 内执行扩散，Chunk 间通过历史 KV 自回归。**

**Offline Replay 示例**　以森林道路的 `demo.png` 为首帧，预设三个 Chunk 的相机动作依次为静止、前进、右转。图中的 `output.mp4` 表示预期输出。

```mermaid
flowchart TB
    I["demo.png<br/>480 × 832"] --> VE["Wan VAE Encoder"]
    T["Text Prompt<br/>森林道路与阳光"] --> TE["UMT5 Text Encoder"]
    A["Camera Actions<br/>Static → Forward → Turn Right"] --> CP["Camera Processor"]

    VE --> IC["Image Condition"]
    TE --> TC["Text Condition"]
    CP --> CC["Camera Condition"]

    IC --> M["LingBot-World 2.0"]
    TC --> M
    CC --> M
    M --> V["output.mp4<br/>33 Frames"]

    class M focus
    class V history
```

以 [14B Checkpoint](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers/blob/59cccf49f2d2dd27418ae7a04b82b10868d455c2/transformer/config.json) 的单卡路径为例。本例只生成一条视频，Batch Size 为 1。视频张量按 `[Batch, Channel, Frame, Height, Width]` 排列。

| Chunk | 相机动作 | Latent Frame 索引 | 输出帧索引 | 本次前向可读的历史 Token |
|---|---|---|---|---:|
| 0 | Static · 静止 | 0–2 | 0–8 | 0 |
| **1** | **Forward · 前进** | **3–5** | **9–20** | **4,680** |
| 2 | Turn Right · 右转 | 6–8 | 21–32 | 9,360 |

下文跟踪 **Chunk 1 的一次 Probe**。相机沿森林道路前进，模型读取 Chunk 0 的历史，预测接下来 12 帧对应的 Latent。

## 1. 模型架构 {#architecture}

一次 Probe 需要五类输入。下表列出每类输入的作用和对应组件。

| 输入 | 需要解决的问题 | 对应组件 |
|---|---|---|
| Noisy Latent + Image Condition | 当前需要去噪的内容是什么 | Patch Embedding |
| Timestep | 当前处于哪个噪声水平 | Time Embedding |
| Prompt | 需要生成什么内容 | Text Embedding |
| Camera Actions | 相机应该如何运动 | Camera Processor |
| History KV | 之前生成了什么 | KV Cache |

<LingBotFlow kind="model" />

### 三种 Embedding 如何进入 DiT？ {#embeddings}

以 Chunk 1 为例，**Patch Embedding 决定要更新的 4680 个视频位置，Timestep Embedding 为每帧提供噪声水平信息，Text Embedding 提供每个位置可以查询的文本特征。**

```mermaid
flowchart TB
    X["Noisy Latent + Image Condition<br/>1 × 36 × 3 × 60 × 104"] --> P["Patch Embedding<br/>Conv3d → Flatten"]
    P --> H["Video Hidden States<br/>1 × 4680 × 5120"]
    T["Timestep · 1 个值"] --> S["逐帧展开 → Sinusoidal<br/>1 × 3 × 256"]
    S --> E["Time Embedding<br/>1 × 3 × 5120"]
    E --> M["Time Projection<br/>1 × 3 × 6 × 5120"]
    U["UMT5 输出<br/>1 × 512 × 4096"] --> TX["Text Embedding<br/>Linear → GELU → Linear"]
    TX --> C["Text Condition<br/>1 × 512 × 5120"]
    H --> B["Transformer Block × 40"]
    M -->|"调制 Self-Attention 和 FFN"| B
    C -->|"Cross-Attention 的 K、V 来源"| B
    B --> O["Output Head"]
    E -->|"调制输出层"| O
    O --> Y["Unpatchify → Prediction<br/>1 × 16 × 3 × 60 × 104"]
    class P,E,TX focus
    class H,M,C history
```

每次 Probe 都更新 Latent 和 Timestep。三个 Chunk 共用同一条 Prompt，因此文本投影和各层的文本 K、V 可以复用。图中省略了[相机调制](#conditions)和[历史 KV](#attention)。

### 一次 Probe 的前向过程 {#probe-forward}

下面用 nano 的方法名表示计算顺序。三个 `embed_*` 方法已实现，Block 和输出路径为伪代码。这里展开文本投影，省略缓存命中分支。

```python
def forward(model_state):
    x = torch.cat([model_state.latents, model_state.image_condition], dim=1)
    hidden_states = transformer.embed_patches(x)

    timestep = torch.as_tensor(model_state.timestep, device=x.device)
    time_embedding, modulation = transformer.embed_timestep(
        timestep, batch_size=1
    )
    text_condition = transformer.embed_text(model_state.prompt_embeds)

    # 每层通过 Runtime Binding 读取本层已提交的历史 KV。
    for block in transformer.blocks:
        hidden_states = block(
            hidden_states, modulation, text_condition,
            model_state.camera_condition,
        )

    patches = transformer.head(hidden_states, time_embedding)
    return unpatchify(patches, grid=(3, 30, 52))
```

40 层 Block 依次更新同一组视频 Token。输出的 Prediction 交给 [DMD Scheduler](#chunk-forward) 更新 Latent，四次 Probe 期间可读的历史始终是 Chunk 0 的 4680 个 Token。

### 两条时间轴 {#chunk-loops}

<LingBotFlow kind="chunks" />

| 轴 | 以 Chunk 1 为例 | 决定什么 |
|---|---|---|
| 视频时间 | Latent Frame 3、4、5 | 3D RoPE 的时间位置与相机轨迹 |
| 扩散时间 | 4 次 Probe 各取一个 Timestep，Clean Forward 用 0 | 本次前向的去噪条件 |

同一个 Chunk 的四次预测都在更新同一组 3 个 Latent Frame。**3 是帧维度，4 是调用次数。**

## 2. 从 demo.png 到视频 Token {#patch}

### Wan VAE Encoder · 首帧条件

33 帧对应 `1 + (33 − 1) / 4 = 9` 个 Latent Frame。首帧提供图像信息，其余位置用零帧构造条件。空间压缩 8 倍后，高宽为 `60 × 104`。

```mermaid
flowchart TB
    I["demo.png · RGB<br/>1 × 3 × 1 × 480 × 832"] --> E["Wan VAE Encoder<br/>跨 Chunk 保留编码状态"]
    Z["后续位置 · 零帧"] --> E
    E --> L["每个 Chunk 的 Image Latent<br/>1 × 16 × 3 × 60 × 104"]
    M["Temporal Mask<br/>1 × 4 × 3 × 60 × 104"] --> C["Image Condition<br/>1 × 20 × 3 × 60 × 104"]
    L --> C
    class E focus
    class C history
```

[Temporal Mask](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L1314-L1321) 只在 Chunk 0 的首个 Latent Frame 置 1。Chunk 1 的 Mask 全为 0，Image Condition 仍保留 20 个通道。

### Patch Embedding · 切分当前 Chunk

初始噪声覆盖整段视频，形状为 `[1,16,9,60,104]`。Chunk 1 取时间切片 `3:6`，与对应的 Image Condition 沿通道拼接。

```mermaid
flowchart TB
    X["Noisy Latent<br/>1 × 16 × 3 × 60 × 104"] --> C["Channel Concat<br/>1 × 36 × 3 × 60 × 104"]
    I["Image Condition<br/>1 × 20 × 3 × 60 × 104"] --> C
    C --> P["Conv3d · Kernel 与 Stride 均为 1 × 2 × 2"]
    P --> G["1 × 5120 × 3 × 30 × 52"]
    G --> F["Flatten · 1 × 5120 × 4680"]
    F --> T["Transpose · 1 × 4680 × 5120"]
    class P focus
    class T history
```

每个 Patch 覆盖同一 Latent Frame 的 2 × 2 个位置，将 `36 × 1 × 2 × 2 = 144` 个数投影成 5120 维向量。

每帧有 `30 × 52 = 1560` 个 Token。展平顺序为时间、行、列，列变化最快。文本和相机条件走独立分支。

## 3. Timestep Embedding · 去噪进度如何进入 DiT {#timestep}

### 从一个数到每帧一个向量

[上游时间编码](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/lingbot_world/transformer.py#L1499-L1531)在本次 Probe 接收一个值 `t`。Chunk 1 的 Latent Frame 3、4、5 使用相同的 `t`，下一次 Probe 才切换到新的扩散时间步。

```mermaid
flowchart TB
    T["Timestep · [1]"] --> E["Expand · 1 × 3"]
    E --> F["Flatten · [3]"]
    F --> S["Sinusoidal Embedding<br/>128 个 cos + 128 个 sin<br/>3 × 256"]
    S --> M["Time MLP<br/>Linear → SiLU → Linear<br/>3 × 256 → 3 × 5120 → 3 × 5120"]
    M --> U["Timestep Embedding<br/>1 × 3 × 5120"]
    U --> H["Output Head · Shift / Scale<br/>各 1 × 3 × 1 × 5120"]
    U --> P["Time Projection<br/>SiLU → Linear<br/>1 × 3 × 30720"]
    P --> A["Unflatten · 1 × 3 × 6 × 5120"]
    A --> D["40 个 Block 各自加入可学习参数"]
    class S,M,P focus
    class U,A history
```

**Sinusoidal Embedding** 用 128 个频率编码同一个时间值。上游以 FP64 计算相位，随后转为 FP32 运行两个时间投影模块。Time MLP 的结果恢复帧轴后，分别送往 Output Head 和 Time Projection。

### Time Modulation · 为什么有六组参数？

[每层](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/lingbot_world/transformer.py#L860-L874)将自己的可学习参数与 Time Projection 相加，再拆成两组 Shift、Scale、Gate。每个向量在同一帧的 1560 个 Token 上共享。

```mermaid
flowchart TB
    T["1 × 3 × 6 × 5120"] --> A["Self-Attention<br/>Shift · Scale · Gate"]
    T --> F["FFN<br/>Shift · Scale · Gate"]
    A --> N["Shift 与 Scale 调制归一化结果"]
    F --> N
    N --> B["执行对应分支"]
    B --> R["Gate 控制分支写回残差的幅度"]
    class T focus
    class R history
```

对任一分支，`X` 临时视为 `[1, 3, 1560, 5120]`，每个调制张量为 `[1, 3, 1, 5120]`。以 Self-Attention 为例：

$$
Z=(1+\mathrm{scale})\odot\mathrm{Norm}(X)+\mathrm{shift}
$$

$$
Y=X+\mathrm{gate}\odot\mathrm{SelfAttention}(Z)
$$

## 4. Transformer Block · 单层数据流 {#block}

<LingBotFlow kind="block" />

在 Chunk 1 的四次 Probe 中，每次都要执行 40 层。40 层串行执行，每层输入和输出都是 `[1, 4680, 5120]`。**40 层**表示网络深度，**40 个 Head** 表示一层内部的注意力划分。

### Self-Attention · 3D RoPE 与历史 KV {#attention}

Q、K、V 分别从 `[1, 4680, 5120]` 拆成 `[1, 4680, 40, 128]`。Q、K 经过归一化和 3D RoPE，用时间、行、列编码位置。本例的 3D RoPE 时间坐标为 3–5，行坐标为 0–29，列坐标为 0–51。旋转前后形状不变。

<LingBotFlow kind="attention" />

| 当前层 · Forward 动作 | 形状 |
|---|---|
| 当前 Q、K、V 各自 | `[1,4680,40,128]` |
| Chunk 0 历史与当前 K、V 合并后，各自 | `[1,9360,40,128]` |
| 每个 Head 的逻辑注意力矩阵 | `[4680,9360]` |
| 40 个 Head 合并并投影 | `[1,4680,5120]` |

到 Chunk 2 右转时，每个 Query 可见的 Key 增至 `9360 + 4680 = 14040` 个。Query 数量仍为 4680。

<WorldFigure kind="mask" />

同一 Chunk 内相互可见，跨 Chunk 只能读取已提交的历史。这就是 **Block-Causal Attention**。

### Camera Modulation · Forward 如何改变视角 {#conditions}

相机从 Chunk 0 的位姿向前移动。每个像素的 Plücker Ray 有 6 个分量，分别描述射线的力矩和方向。

```mermaid
flowchart TB
    P["Forward · 位姿与内参"] --> R["3 个时间位置的射线<br/>1 × 6 × 3 × 480 × 832"]
    R --> C["8 × 8 空间重排<br/>1 × 384 × 3 × 60 × 104"]
    C --> V["2 × 2 Camera Patch<br/>1 × 4680 × 1536"]
    V --> E["Camera Embedding<br/>1 × 4680 × 5120"]
    E --> S["每层 Scale 与 Shift<br/>各 1 × 4680 × 5120"]
    X["Self-Attention 残差输出<br/>1 × 4680 × 5120"] --> M["Camera Modulation<br/>1 × 4680 × 5120"]
    S --> M
    class E,M focus
    class S history
```

`384 = 6 × 8 × 8`，`1536 = 384 × 2 × 2`。相机特征和视频特征按 4680 个位置一一对应。Time Modulation 每帧共享参数，Camera Modulation 逐 Token 调整特征。

### Text Cross-Attention · 森林道路与阳光 {#text}

[上游文本编码](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L1696-L1724)将「森林道路与阳光」补齐至 `L = 512` 个位置，包含 Padding。UMT5 输出每个位置的 4096 维特征，`embed_text()` 将它投影到 5120 维。

```mermaid
flowchart TB
    X["Video Hidden States<br/>1 × 4680 × 5120"] --> Q["Query<br/>1 × 4680 × 40 × 128"]
    T["Text Condition<br/>1 × L × 5120"] --> K["Key<br/>1 × L × 40 × 128"]
    T --> V["Value<br/>1 × L × 40 × 128"]
    Q --> A["Cross-Attention<br/>每个 Head · 4680 × L"]
    K --> A
    V --> A
    A --> O["合并 Head → 输出投影<br/>1 × 4680 × 5120"]
    style X fill:#e8edfa,stroke:#879bc9,color:#24385d
    style T fill:#e4f3ed,stroke:#79aa97,color:#205440
    style A fill:#fff1d6,stroke:#cda75a,color:#795313
```

**为什么输出仍有 4680 个位置？** 每个视频 Query 对 512 个文本 Key 计算权重，再对对应的 Value 加权求和，得到一个输出向量。合并 40 个 Head 后，每个位置恢复到 `40 × 128 = 5120` 维，可以与视频输入做残差相加。

| Chunk 1 的 Attention | Query 来源 | Key、Value 来源 | 每个 Head 的分数矩阵 |
|---|---|---|---|
| Self-Attention | 当前视频 Token | Chunk 0 历史 + Chunk 1 当前 Token | `4680 × 9360` |
| Cross-Attention | 相机调制后的视频 Token | 固定 Prompt 的文本特征 | `4680 × 512` |

### FFN 与 Output Head {#head}

| 位置 | 维度变化 | 作用 |
|---|---|---|
| 每层 FFN | `[1,4680,5120] → [1,4680,13824] → [1,4680,5120]` | 独立变换每个 Token 的特征 |
| 最后一层之后 | `[1,4680,5120]` | 用 Timestep Embedding 调制归一化结果 |
| Output Projection | `[1,4680,64]` | 每个 Token 预测 `1 × 2 × 2 × 16` 个数 |
| Unpatchify | `[1,16,3,60,104]` | 还原为与 Noisy Latent 同形的 Prediction |

## 5. DMD 与 Streaming VAE {#chunk-forward}

<LingBotFlow kind="dmd" />

**Chunk 1 的四次更新**中，Noisy Latent、Prediction 和更新后的 Latent 都是 `[1,16,3,60,104]`。标准写回路径中，第四次 Probe 读取更新前的 Latent。DMD 更新后，用 Clean Latent 在 `t = 0` 再执行一次前向，生成下一 Chunk 可读的 KV。

<LingBotFlow kind="ar" />

### Streaming VAE · 时序特征如何跨 Chunk 传递

<LingBotFlow kind="vae" />

| 动作 | Clean Latent | RGB 输出（按 NCTHW 表示） |
|---|---|---|
| Static | `[1,16,3,60,104]` | `[1,3,9,480,832]` |
| Forward | `[1,16,3,60,104]` | `[1,3,12,480,832]` |
| Turn Right | `[1,16,3,60,104]` | `[1,3,12,480,832]` |

首个 Latent Frame 还原首帧，此后每个还原 4 帧。沿时间轴拼接得到 `[1,3,33,480,832]`，按帧编码为 `output.mp4`。

### 逐步演示 {#demo}

<WorldFigure kind="demo" />

演示只模拟计算顺序。实际请求的调度与资源管理见[推理框架设计](./LingBot-World)。

[Transformer 源码](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/lingbot_world/transformer.py) · [DMD 源码](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/lingbot_world/dmd_block.py) · [接入实战](./LingBot-World-practice)
