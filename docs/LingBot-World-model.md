---
pageClass: model-guide
description: 跟踪 LingBot-World 2.0 Causal Fast 从视频 Patch 到输出 Latent 的形状，拆解时间调制、相机条件、文本注意力与历史 KV。
---

<script setup>
import LingBotFlow from './components/LingBotFlow.vue'
import WorldFigure from './components/WorldFigure.vue'
</script>

# LingBot-World 2.0 Causal Fast

**Chunk 间自回归，Chunk 内执行扩散。** 本文以生成 33 个 RGB Frame 的请求为例。DiT 依次生成 3 个 Chunk，每个 Chunk 包含 3 个 Latent Frame。Streaming VAE 在每个 Chunk 完成后解码，依次输出 9、12、12 个 RGB Frame。

```mermaid
flowchart TB
    subgraph Latent["Latent Space · 9 Latent Frames"]
        C0["Chunk 0<br/>3 Latent Frames"]
        C1["Chunk 1<br/>3 Latent Frames"]
        C2["Chunk 2<br/>3 Latent Frames"]
    end
    C0 --> V0["Streaming VAE"]
    C1 --> V1["Streaming VAE"]
    C2 --> V2["Streaming VAE"]
    V0 --> F0["9 RGB Frames"]
    V1 --> F1["12 RGB Frames"]
    V2 --> F2["12 RGB Frames"]
    F0 --> OUT["output.mp4<br/>33 RGB Frames"]
    F1 --> OUT
    F2 --> OUT
    style C0 fill:#e8edfa,color:#24385d
    style C1 fill:#e8edfa,color:#24385d
    style C2 fill:#e8edfa,color:#24385d
    style OUT fill:#e4f3ed,color:#205440
```

**为什么 Chunk 0 只输出 9 个 RGB Frame？** Wan VAE 的时间压缩倍率为 4。第一个 Latent Frame 对应 1 个 RGB Frame，此后每个 Latent Frame 对应 4 个 RGB Frame。因此 Chunk 0 输出 `1 + 2 × 4 = 9` 个 RGB Frame，整个请求输出 `1 + (9 − 1) × 4 = 33` 个 RGB Frame。

先跟踪 Chunk 1 的一次 Transformer Forward，再看整个请求如何生成视频。

## 1. 模型概览 {#architecture}

### 1.1 输入与输出

```mermaid
flowchart TB
    I["demo.png · 480 × 832"] --> M["LingBot-World 2.0<br/>Causal Fast"]
    T["阳光穿过森林，一条道路向远处延伸"] --> M
    A["Static → Forward → Turn Right"] --> M
    M --> V["output.mp4 · 33 RGB Frames"]
    class M focus
    class V history
```

### 1.2 模型整体架构

Chunk 1 对应相机前进的 12 个 RGB Frame。此时 Chunk 0 已生成，当前 Latent 仍带有噪声。一次去噪前向（Probe）根据以下五类输入预测当前 Chunk 的更新方向。

| 输入 | 需要解决的问题 | 对应组件 |
|---|---|---|
| Noisy Latent + Image Condition | 当前需要去噪的内容是什么 | Patch Embedding |
| Timestep | 当前处于哪个噪声水平 | Time Embedding |
| Prompt | 需要生成什么内容 | Text Embedding |
| Camera Actions | 相机应该如何运动 | Camera Processor |
| History KV | 之前生成了什么 | KV Cache |

<LingBotFlow kind="model" />

### 1.3 模型核心参数

以 [14B Checkpoint](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers/blob/59cccf49f2d2dd27418ae7a04b82b10868d455c2/transformer/config.json) 的单卡路径为例。本例只生成一条视频，Batch Size 为 1。视频张量按 `[Batch, Channel, Time, Height, Width]` 排列。DiT 的时间轴计数单位为 Latent Frame，解码视频的时间轴计数单位为 RGB Frame。

| 参数 | 14B Causal Fast |
|---|---|
| Transformer Layers / Attention Heads | 40 层，每层 40 个 Head |
| Head Dimension / Hidden Size | 128 / 5120 |
| FFN Dimension | 13824 |
| Text Dimension / Frequency Dimension | 4096 / 256 |
| Patch Size | 1 × 2 × 2 |
| Input Channels / Output Channels | 36 / 16 |
| Latent Frames Per Chunk | 3 |
| 本例 Tokens Per Latent Frame / Chunk | 1560 / 4680 |

## 2. Input Embedding {#embeddings}

视频、时间、文本和相机分别编码。只有视频 Token 沿 40 层主干持续更新，另外三路提供条件。

```mermaid
flowchart TB
    V["Noisy Latent + Image Condition"] --> P["Patch Embedding<br/>1 × 4680 × 5120"]
    T["Timestep"] --> E["Time Embedding<br/>1 × 3 × 5120"]
    E --> M["Time Projection<br/>1 × 3 × 6 × 5120"]
    Q["Prompt → UMT5"] --> X["Text Embedding<br/>1 × 512 × 5120"]
    A["Camera Actions → Plücker Rays"] --> C["Camera Embedding<br/>1 × 4680 × 5120"]
    P --> B["Transformer Block × 40"]
    M --> B
    X --> B
    C --> B
    B --> H["Output Head"]
    E --> H
    style P fill:#e8edfa,color:#24385d
    style M fill:#fff1d6,color:#795313
    style X fill:#e4f3ed,color:#205440
    style C fill:#f0eafa,color:#513a78
```

### 2.1 Patch Embedding {#patch}

**Wan VAE Encoder · 初始 RGB Frame 条件**

33 个 RGB Frame 对应 `1 + (33 − 1) / 4 = 9` 个 Latent Frame。第一个 RGB Frame 提供图像信息，其余位置用全零 RGB Frame构造条件。空间压缩 8 倍后，高宽为 `60 × 104`。

```mermaid
flowchart TB
    I["demo.png · RGB<br/>1 × 3 × 1 × 480 × 832"] --> E["Wan VAE Encoder<br/>跨 Chunk 保留编码状态"]
    Z["后续位置 · 全零 RGB Frame"] --> E
    E --> L["每个 Chunk 的 Image Latent<br/>1 × 16 × 3 × 60 × 104"]
    M["Temporal Mask<br/>1 × 4 × 3 × 60 × 104"] --> C["Image Condition<br/>1 × 20 × 3 × 60 × 104"]
    L --> C
    class E focus
    class C history
```

[Temporal Mask](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L1314-L1321) 只在 Chunk 0 的首个 Latent Frame 置 1。Chunk 1 的 Mask 全为 0，Image Condition 仍保留 20 个通道。

**Conv3d · 切分当前 Chunk**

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

每个 Latent Frame 有 `30 × 52 = 1560` 个 Token。展平顺序为时间、行、列，列变化最快。文本和相机条件走独立分支。

### 2.2 Timestep Embedding {#timestep}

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

**Sinusoidal Embedding** 用 128 个频率编码同一个时间值。上游以 FP64 计算相位，随后转为 FP32 运行两个时间投影模块。Time MLP 的结果恢复 Latent Frame 维度后，分别送往 Output Head 和 Time Projection。

### 2.3 Text Embedding

[上游文本编码](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L1696-L1724)将本例的 Prompt补齐至 `L = 512` 个位置，包含 Padding。UMT5 输出每个位置的 4096 维特征，Text MLP 将它投影到 5120 维。

```mermaid
flowchart TB
    T["Prompt"] --> ID["Input IDs · Attention Mask<br/>各 1 × 512"]
    ID --> U["UMT5 Encoder<br/>1 × 512 × 4096"]
    U --> L["Linear · 4096 → 5120"]
    L --> G["GELU → Linear · 5120 → 5120"]
    G --> X["Text Condition · 1 × 512 × 5120"]
    class U focus
    class X history
```

### 2.4 Camera Embedding

相机从 Chunk 0 的位姿向前移动。[Camera Processor](./LingBot-World-practice#camera) 为每个像素生成 6 个分量，依次为射线原点 XYZ 和单位方向 XYZ。

```mermaid
flowchart TB
    P["Forward · 位姿与内参"] --> R["3 个 Latent Frame 的射线<br/>3 × 6 × 480 × 832"]
    R --> C["8 × 8 空间重排<br/>1 × 384 × 3 × 60 × 104"]
    C --> V["2 × 2 Camera Patch<br/>1 × 4680 × 1536"]
    V --> E["Camera Embedding<br/>1 × 4680 × 5120"]
    class E focus
```

每个 8 × 8 像素区域重排为 `6 × 8 × 8 = 384` 个通道，再把 2 × 2 个位置拼成 1536 维特征。投影后，相机和视频的 4680 个 Token 一一对应。

### 2.5 输入维度汇总

| Tensor | Shape | 使用位置 |
|---|---|---|
| Video Hidden States | `[1,4680,5120]` | Block 主干 |
| Time Embedding | `[1,3,5120]` | Time Projection、Output Head |
| Time Modulation | `[1,3,6,5120]` | Self-Attention、FFN |
| Text Condition | `[1,512,5120]` | Cross-Attention |
| Camera Embedding | `[1,4680,5120]` | Camera Modulation |

## 3. Causal Video Transformer {#block}

### 3.1 Transformer Block

<LingBotFlow kind="block" />

在 Chunk 1 的四次 Probe 中，每次都要执行 40 层。40 层串行执行，每层输入和输出都是 `[1, 4680, 5120]`。**40 层**表示网络深度，**40 个 Head** 表示一层内部的注意力划分。

### 3.2 Time Modulation

[每层](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/lingbot_world/transformer.py#L860-L874)将自己的可学习参数与 Time Projection 相加，再拆成两组 Shift、Scale、Gate。每个向量在同一个 Latent Frame的 1560 个 Token 上共享。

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

### 3.3 QKV Projection

每层对调制后的视频特征分别执行三个线性投影。每个投影保持 5120 维，再拆成 `40 × 128`。

```mermaid
flowchart TB
    X["Video Hidden States · 1 × 4680 × 5120"] --> Q["Q Projection → Q Norm"]
    X --> K["K Projection → K Norm"]
    X --> V["V Projection"]
    Q --> R["3D RoPE · Q、K"]
    K --> R
    R --> A["Self-Attention"]
    V --> A
    class R focus
```

### 3.4 3D RoPE {#rope}

**每个 Token 在哪里？** Patch Embedding 把三维网格展平为 4680 个 Token，每个 Token 有 5120 维特征。3D RoPE 沿用同一展平顺序，为每个位置确定时间、行、列三个坐标。

```mermaid
flowchart TB
    A["Latent Input<br/>1 × 36 × 3 × 60 × 104"] --> B["Conv3d<br/>Patch Size = 1 × 2 × 2"]
    B --> C["Patch Grid<br/>1 × 5120 × 3 × 30 × 52"]
    C --> T["Temporal<br/>3"]
    C --> H["Height<br/>30"]
    C --> W["Width<br/>52"]
    T --> F["Flatten + Transpose"]
    H --> F
    W --> F
    F --> O["Hidden States<br/>1 × 4680 × 5120"]
    style C fill:#e8edfa,color:#24385d
    style T fill:#fff1d6,color:#795313
    style H fill:#e4f3ed,color:#205440
    style W fill:#f0eafa,color:#513a78
```

Chunk 1 从 Latent Frame 3 开始。对 Chunk 内的展平索引 `i`，列变化最快，每 52 个 Token 换行，每 1560 个 Token 进入下一个 Latent Frame。

```python
t = start_frame + i // (30 * 52)  # Chunk 1 的 start_frame 为 3
h = (i // 52) % 30
w = i % 52
```

| 索引 | 坐标 (T, H, W) | 位置 |
|---:|---|---|
| 0 | (3, 0, 0) | Latent Frame 3 的第一个 Patch |
| 1559 | (3, 29, 51) | Latent Frame 3 的最后一个 Patch |
| **1560** | **(4, 0, 0)** | **Latent Frame 4 的第一个 Patch** |
| 4679 | (5, 29, 51) | Latent Frame 5 的最后一个 Patch |

**三个坐标如何作用于 Q、K？** 每个 Head 的 128 维按时间、行、列分成三段。每两个相邻通道组成一对，在对应坐标决定的角度上旋转。

```mermaid
flowchart TB
    D["Head Dimension<br/>128"]
    D --> T["Temporal RoPE<br/>44 维"]
    D --> H["Height RoPE<br/>42 维"]
    D --> W["Width RoPE<br/>42 维"]
    T --> TP["22 对旋转分量"]
    H --> HP["21 对旋转分量"]
    W --> WP["21 对旋转分量"]
    TP --> R["64 对旋转分量"]
    HP --> R
    WP --> R
    style T fill:#e8edfa,stroke:#879bc9,color:#24385d
    style H fill:#e4f3ed,stroke:#79aa97,color:#205440
    style W fill:#f0eafa,stroke:#a28ac6,color:#513a78
    style R fill:#fff1d6,stroke:#cda75a,color:#795313
```

以索引 1560 为例，时间分量按位置 4 旋转，行、列坐标均为 0，空间分量保持不变。将三个轴的旋转参数拼接，得到两张 `[4680,64]` 的 Cos、Sin 表，40 个 Head 共享。

Q、K 旋转前后均为 `[1,4680,40,128]`，V 不参与旋转。同一 Chunk 的四次 Probe 和一次 Clean Forward 共用位置表，扩散 Timestep 随调用变化。

### 3.5 Causal Self-Attention {#attention}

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

### 3.6 Camera Modulation {#conditions}

每层从相机特征生成自己的 Scale 和 Shift。Time Modulation 在同一个 Latent Frame 内共享参数，Camera Modulation 逐 Token 调整 Self-Attention 的残差输出。

```mermaid
flowchart TB
    C["Camera Embedding · 1 × 4680 × 5120"] --> S["Scale"]
    C --> T["Shift"]
    S --> M["Y = (1 + Scale) × X + Shift"]
    T --> M
    X["Self-Attention 残差输出 X"] --> M
    M --> Y["Cross-Attention 输入 · 1 × 4680 × 5120"]
    class M focus
```

### 3.7 Text Cross-Attention {#text}

本例文本长度 `L = 512`。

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

### 3.8 FFN

FFN 对每个位置独立执行 `5120 → 13824 → 5120` 的特征变换。以下伪代码串起一层 Block，省略广播和精度转换。

```python
def block(x, modulation, camera, text, history, positions):
    s1, a1, g1, s2, a2, g2 = split_six(modulation + layer_modulation)
    h = norm1(x) * (1 + a1) + s1
    q, k, v = project_qkv(h)
    q, k = rope_3d(q_norm(q), k_norm(k), positions)
    x = x + g1 * attention_with_history(q, k, v, history)

    scale, shift = camera_projection(camera)
    x = (1 + scale) * x + shift
    x = x + cross_attention(cross_norm(x), text)
    h = norm2(x) * (1 + a2) + s2
    return x + g2 * ffn(h)
```

## 4. Output Head {#head}

### 4.1 Output Projection

最后一层输出仍有 4680 个位置。Output Head 用 Time Embedding 调制归一化结果，再将每个位置投影为 `16 × 1 × 2 × 2 = 64` 个数。

```mermaid
flowchart TB
    X["Block 40 输出<br/>1 × 4680 × 5120"] --> N["Normalization + Modulation"]
    E["Time Embedding<br/>1 × 3 × 5120"] --> N
    N --> L["Linear · 5120 → 64"]
    L --> P["Patch Prediction<br/>1 × 4680 × 64"]
    P --> U["Unpatchify"]
    U --> Y["Prediction<br/>1 × 16 × 3 × 60 × 104"]
    class E focus
    class Y history
```

### 4.2 Unpatchify

先把 4680 个位置还原为 `3 × 30 × 52` 的网格，再把每个 Patch 的 2 × 2 个位置放回空间轴。输出恢复到 `60 × 104`，保留 16 个待更新的 Latent 通道。20 个 Image Condition 通道只参与输入。

### 4.3 一次完整 Forward {#probe-forward}

下面展开 Chunk 1 的一次 Probe。每层读取自己的历史 KV。固定 Prompt 时，文本投影和各层文本 K、V 可以复用。

```mermaid
flowchart TB
    X["Noisy Latent + Image Condition<br/>1 × 36 × 3 × 60 × 104"] --> P["Patch Embedding<br/>Conv3d → Flatten"]
    P --> H["Video Hidden States<br/>1 × 4680 × 5120"]
    T["Timestep · 1 个值"] --> S["按 Latent Frame 展开 → Sinusoidal<br/>1 × 3 × 256"]
    S --> E["Time Embedding<br/>1 × 3 × 5120"]
    E --> M["Time Projection<br/>1 × 3 × 6 × 5120"]
    U["UMT5 输出<br/>1 × 512 × 4096"] --> TX["Text Embedding<br/>Linear → GELU → Linear"]
    TX --> C["Text Condition<br/>1 × 512 × 5120"]
    H --> B["Transformer Block × 40"]
    M -->|"调制 Self-Attention 和 FFN"| B
    C -->|"Cross-Attention 的 K、V 来源"| B
    CAM["Camera Embedding"] -->|"Camera Modulation"| B
    KV["History KV"] -->|"Self-Attention"| B
    B --> O["Output Head"]
    E -->|"调制输出层"| O
    O --> Y["Unpatchify → Prediction<br/>1 × 16 × 3 × 60 × 104"]
    class P,E,TX focus
    class H,M,C history
```

```python
def forward(latent, image, t, prompt_embeds, camera, history, positions):
    x = embed_patches(concat_channels(latent, image))
    time, modulation = embed_timestep(t)
    text = embed_text(prompt_embeds)

    for layer, kv in zip(blocks, history):
        x = layer(x, modulation, camera, text, kv, positions)

    patches = head(x, time)
    return unpatchify(patches, grid=(3, 30, 52))
```

一次 Forward 返回 Prediction。下一步由 DMD Scheduler 计算新的 Latent。

## 5. AR-Diffusion 推理机制 {#chunk-forward}

### 5.1 Chunk 间自回归 {#chunk-loops}

<LingBotFlow kind="chunks" />

| 轴 | 以 Chunk 1 为例 | 决定什么 |
|---|---|---|
| 视频时间 | Latent Frame 3、4、5 | 3D RoPE 的时间位置与相机轨迹 |
| 扩散时间 | 4 次 Probe 各取一个 Timestep，Clean Forward 用 0 | 本次前向的去噪条件 |

同一个 Chunk 的四次预测都在更新同一组 3 个 Latent Frame。**3 是 Latent Frame 数量，4 是调用次数。**

### 5.2 Chunk 内扩散

```mermaid
flowchart TB
    N["Random Noise"] --> P1["Probe 1"]
    P1 -->|"DMD 更新"| P2["Probe 2"]
    P2 -->|"DMD 更新"| P3["Probe 3"]
    P3 -->|"DMD 更新"| P4["Probe 4"]
    H["Chunk 0 · History KV"] --> P1
    H --> P2
    H --> P3
    H --> P4
    P4 -->|"DMD 更新"| C["Clean Latent"]
    C --> CF["Clean Forward · t = 0"]
    H --> CF
    CF --> K["Commit Chunk 1 KV"]
    C --> V["Streaming VAE"]
    class H focus
    class K,C history
```

### 5.3 DMD Sampling

<LingBotFlow kind="dmd" />

四次 Probe 各使用一个 Timestep。每次根据当前 Latent 和 Prediction 估计 Clean Latent。前三次按下一个噪声水平构造下一次输入，第四次保留最终的 Clean Latent。

### 5.4 Probe 与 Clean Forward

**Chunk 1 的四次更新**中，Noisy Latent、Prediction 和更新后的 Latent 都是 `[1,16,3,60,104]`。标准写回路径中，第四次 Probe 读取更新前的 Latent。DMD 更新后，用 Clean Latent 在 `t = 0` 再执行一次前向，生成下一 Chunk 可读的 KV。

<LingBotFlow kind="ar" />

### 5.5 History KV 与 Sliding Window

本例只有 9 个 Latent Frame，全部落在默认的 18 个 Latent Frame 的窗口内。更长的请求保留开头 9 个 Latent Frame 作为 Attention Sink，其余 9 个 Latent Frame 留给近期历史与当前 Chunk。

| 当前 Chunk | Sink | 近期历史 | 当前输入 |
|---|---|---|---|
| 5 | 0–2 | 3、4 | 5 |
| 6 | 0–2 | 4、5 | 6 |

生成 Chunk 6 时，Chunk 3 首次退出窗口。详见[滑动窗口示意图](./LingBot-World-advanced#pages)。

## 6. 一个完整请求的旅程

### 6.1 Offline Replay

**Offline Replay 示例**　将森林道路的 `demo.png` 作为第一个 RGB Frame，预设三个 Chunk 的相机动作依次为静止、前进、右转。图中的 `output.mp4` 表示预期输出。

```mermaid
flowchart TB
    I["demo.png<br/>480 × 832"] --> VE["Wan VAE Encoder"]
    T["Text Prompt<br/>阳光穿过森林，一条道路向远处延伸"] --> TE["UMT5 Text Encoder"]
    A["Camera Actions<br/>Static → Forward → Turn Right"] --> CP["Camera Processor"]

    VE --> IC["Image Condition"]
    TE --> TC["Text Condition"]
    CP --> CC["Camera Condition"]

    IC --> M["LingBot-World 2.0"]
    TC --> M
    CC --> M
    M --> V["output.mp4<br/>33 RGB Frames"]

    class M focus
    class V history
```

### 6.2 Chunk、Latent Frame 与 RGB Frame 的对应关系

| Chunk | 相机动作 | Latent Frame 索引 | RGB Frame 索引 | 本次前向可读的历史 Token |
|---|---|---|---|---:|
| 0 | Static · 静止 | 0–2 | 0–8 | 0 |
| **1** | **Forward · 前进** | **3–5** | **9–20** | **4,680** |
| 2 | Turn Right · 右转 | 6–8 | 21–32 | 9,360 |

```mermaid
flowchart TB
    R["demo.png + Prompt + Camera Actions"] --> E["Condition Encoding"]
    E --> A["Chunk 0 · Static"]
    A -->|"History KV"| B["Chunk 1 · Forward"]
    B -->|"History KV"| C["Chunk 2 · Turn Right"]
    A --> F["9 RGB Frames"]
    B --> G["12 RGB Frames"]
    C --> H["12 RGB Frames"]
    F --> O["output.mp4 · 33 RGB Frames"]
    G --> O
    H --> O
    class E focus
    class O history
```

### 6.3 双循环推理伪代码

固定相机动作在请求开始时给定。外层推进三个 Chunk，内层执行四次 Probe。标准写回路径合计执行 `3 × (4 + 1) = 15` 次 Transformer Forward。

```python
prompt_embeds = encode_prompt(request.prompt)
images = encode_image_conditions(request.image, num_frames=33)
noise = sample_noise(seed=request.seed, latent_frames=9)
history = empty_history_per_layer()

for i, action in enumerate(request.camera_actions):
    camera = camera_processor.advance(action)
    positions = grid_positions(start_frame=3 * i, grid=(3, 30, 52))
    latent = noise[:, :, 3*i : 3*i+3]
    conditions = (prompt_embeds, camera, history, positions)

    for t in timesteps:
        prediction = forward(latent, images[i], t, *conditions)
        latent = scheduler.step(prediction, t, latent)

    # 用最终 Latent 在 t = 0 重算各层 KV，再统一提交。
    pending = clean_forward_kv(latent, images[i], 0, *conditions)
    history.commit(pending)
    yield streaming_vae.decode(latent)
```

### 6.4 Streaming VAE Decode

<LingBotFlow kind="vae" />

| 动作 | Clean Latent | RGB Frame 序列（NCTHW） |
|---|---|---|
| Static | `[1,16,3,60,104]` | `[1,3,9,480,832]` |
| Forward | `[1,16,3,60,104]` | `[1,3,12,480,832]` |
| Turn Right | `[1,16,3,60,104]` | `[1,3,12,480,832]` |

将三个 Chunk 的 RGB Frame 沿时间轴拼接得到 `[1,3,33,480,832]`，编码为 `output.mp4`。

### 逐步演示 {#demo}

<WorldFigure kind="demo" />

演示只模拟计算顺序。实际请求的调度与资源管理见[推理框架设计](./LingBot-World)。

[Transformer 源码](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/lingbot_world/transformer.py) · [DMD 源码](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/lingbot_world/dmd_block.py) · [接入实战](./LingBot-World-practice)

::: details LingBot-World 专题导航

```mermaid
flowchart TB
    L["LingBot-World 2.0"] --> A["模型架构"]
    L --> B["推理框架设计"]
    L --> C["接入实战"]
    L --> D["高级特性"]
    A --> A1["Embedding · Transformer<br/>AR-Diffusion"]
    B --> B1["Stage · Runner · Session<br/>KV Cache · Binding"]
    C --> C1["Config · Model State<br/>Pipeline"]
    D --> D1["Paged KV · 并行<br/>实时交互"]
    class A focus
    class B history
```

[模型架构](#architecture) · [推理框架设计](./LingBot-World) · [接入实战](./LingBot-World-practice) · [高级特性](./LingBot-World-advanced)
:::
