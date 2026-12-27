---
pageClass: lingbot-guide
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

以 [14B Checkpoint](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers/blob/59cccf49f2d2dd27418ae7a04b82b10868d455c2/transformer/config.json) 的单卡路径为例。分辨率为高 480 × 宽 832，`B` 表示 Batch Size，`L` 表示文本序列长度。

## 1. 模型架构 {#architecture}

<LingBotFlow kind="model" />

### 两条时间轴 {#chunk-loops}

<LingBotFlow kind="chunks" />

| 轴 | 以 Chunk 1 为例 | 决定什么 |
|---|---|---|
| 视频时间 | Latent Frame 3、4、5 | 3D RoPE 的时间位置与相机轨迹 |
| 扩散时间 | 4 次 Probe 各取一个 Timestep，Clean Forward 用 0 | 本次前向的去噪条件 |

同一个 Chunk 的四次预测都在更新同一组 3 个 Latent Frame。**3 是帧维度，4 是调用次数。**

## 2. Patch Embedding · 视频如何变成 Token {#patch}

```mermaid
flowchart TB
    X["Noisy Latent · 16"] --> C["Channel Concat<br/>B × 36 × 3 × 60 × 104"]
    M["Mask · 4"] --> C
    I["Image Latent · 16"] --> C
    C --> P["Conv3d · Kernel 与 Stride 均为 1 × 2 × 2"]
    P --> G["B × 5120 × 3 × 30 × 52"]
    G --> F["Flatten · B × 5120 × 4680"]
    F --> T["Transpose · B × 4680 × 5120"]
    class P focus
    class T history
```

VAE 将空间压缩 8 倍。每个 Patch 覆盖同一 Latent Frame 的 2 × 2 个位置，将 `36 × 1 × 2 × 2 = 144` 个数投影成 5120 维向量。

每帧有 `30 × 52 = 1560` 个 Token。展平顺序为时间、行、列，列变化最快。文本和相机条件走独立分支。

::: details Mini 配置的 Patch Embedding
```mermaid
flowchart TB
    X["Noisy Latent · 16"] --> CAT["按通道拼接 · DMD 负责"]
    M["Mask · 4"] --> CAT
    I["Image Latent · 16"] --> CAT
    CAT --> IN["Mini · B × 36 × 3 × 8 × 8"]
    IN --> P["patch_embedding · Conv3d<br/>Kernel = Stride = 1 × 2 × 2"]
    P --> G["B × 128 × 3 × 4 × 4"]
    G --> T["Flatten → Transpose"]
    T --> O["B × 48 × 128"]
    class P,T focus
    class O history
```

:::

## 3. Timestep Embedding · 去噪进度如何进入 DiT {#timestep}

### 从一个数到每帧一个向量

[上游时间编码](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/lingbot_world/transformer.py#L1499-L1531)接受每个样本一个 Timestep，也支持直接传入每帧的值。标准 DMD 路径中，同一次 Probe 的 3 帧共用一个值。

```mermaid
flowchart TB
    T["Timestep · B"] --> E["Expand · B × 3"]
    E --> F["Flatten · 3B"]
    F --> S["Sinusoidal Embedding<br/>128 个 cos + 128 个 sin → 3B × 256"]
    S --> M["Time MLP<br/>Linear → SiLU → Linear<br/>256 → 5120 → 5120"]
    M --> U["Timestep Embedding<br/>B × 3 × 5120"]
    U --> H["Output Head<br/>Shift · Scale"]
    U --> P["Time Projection<br/>SiLU → Linear<br/>B × 3 × 30720"]
    P --> A["Unflatten · B × 3 × 6 × 5120"]
    A --> D["40 个 Block 各自加入可学习参数"]
    class S,M,P focus
    class U,A history
```

**Sinusoidal Embedding** 用 128 个频率编码同一个时间值。上游以 FP64 计算相位，随后转为 FP32 运行两个时间投影模块。展平的 `3B` 只合并 Batch 与帧轴。

### Time Modulation · 为什么有六组参数？

[每层](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/lingbot_world/transformer.py#L860-L874)将自己的可学习参数与 Time Projection 相加，再拆成两组 Shift、Scale、Gate。每个向量在同一帧的 1560 个 Token 上共享。

```mermaid
flowchart TB
    T["B × 3 × 6 × 5120"] --> A["Self-Attention<br/>Shift · Scale · Gate"]
    T --> F["FFN<br/>Shift · Scale · Gate"]
    A --> N["Shift 与 Scale 调制归一化结果"]
    F --> N
    N --> B["执行对应分支"]
    B --> R["Gate 控制分支写回残差的幅度"]
    class T focus
    class R history
```

对任一分支，`X` 临时视为 `[B, 3, 1560, 5120]`，每个调制张量为 `[B, 3, 1, 5120]`。以 Self-Attention 为例：

$$
Z=(1+\mathrm{scale})\odot\mathrm{Norm}(X)+\mathrm{shift}
$$

$$
Y=X+\mathrm{gate}\odot\mathrm{SelfAttention}(Z)
$$

## 4. Transformer Block · 单层数据流 {#block}

<LingBotFlow kind="block" />

::: details 对照 Mini DiT 的两层前向路径
```mermaid
flowchart TB
    N["Noisy Latent · 16"] --> X["Channel Concat · 36"]
    I["Mask · 4<br/>Image Latent · 16"] --> X
    X --> P["3D Patch Embedding<br/>B × 48 × 128"]
    P --> A["Block-Causal Self-Attention<br/>QK Norm · 3D RoPE"]
    K["History KV"] --> A
    T["Timestep"] --> M["Time Modulation"]
    M --> A
    A --> C["Camera Modulation"]
    C --> CA["Text Cross-Attention"]
    TXT["Prompt Embeddings"] --> CA
    CA --> F["FFN · 128 → 256 → 128"]
    M --> F
    F -->|"完成 2 层 Block"| O["Output Projection · Unpatchify"]
    O --> Y["Prediction · B × 16 × 3 × 8 × 8"]
    class P,A,CA,F focus
    class K,Y history
```
:::


40 层串行执行，每层输入和输出都是 `[B, 4680, 5120]`。**40 层**表示网络深度，**40 个 Head** 表示一层内部的注意力划分。

### Self-Attention · 3D RoPE 与历史 KV {#attention}

Q、K、V 分别从 `[B, 4680, 5120]` 拆成 `[B, 4680, 40, 128]`。Q、K 经过归一化和 3D RoPE，用时间、行、列编码位置。旋转前后形状不变。

<LingBotFlow kind="attention" />

Chunk 1 的每个 Head 有 4680 个 Query，能读取 Chunk 0 的 4680 个历史 Key 和当前 4680 个 Key。输出长度由 Query 决定，仍是 4680。

<WorldFigure kind="mask" />

同一 Chunk 内相互可见，跨 Chunk 只能读取已提交的历史。这就是 **Block-Causal Attention**。

### Camera Modulation 与 Text Cross-Attention {#conditions}

```mermaid
flowchart TB
    P["位姿 + 内参"] --> R["Plücker Ray · 每像素 6 维"]
    R --> C["空间重排 · 6 × 8 × 8 = 384 通道"]
    C --> V["Camera Patch · 384 × 2 × 2 = 1536"]
    V --> E["Camera Embedding · B × 4680 × 5120"]
    E --> S["每层生成逐 Token 的 Scale 与 Shift"]
    X["Self-Attention 残差输出"] --> M["Camera Modulation"]
    S --> M
    M --> Q["视频 Q · B × 4680 × 40 × 128"]
    T["UMT5 · B × L × 4096"] --> TX["Text Projection · Linear → GELU → Linear<br/>4096 → 5120 → 5120"]
    TX --> K["文本 K / V · B × L × 40 × 128"]
    Q --> A["Cross-Attention · B × 4680 × 5120"]
    K --> A
    class M,TX focus
    class E,A history
```

每条 Plücker Ray 由方向与力矩组成。相机条件与视频 Token 逐位置对齐。文本长度 `L` 可以与视频 Token 数不同，Cross-Attention 用每个视频 Query 从文本中读取信息。



::: details 从动作脚本到 Camera Condition
```mermaid
flowchart TB
    A["camera_actions"] --> C["按 committed_chunks 取动作"]
    C --> P["更新 Camera Pose"]
    H["上一 Chunk 的 Pose"] --> P
    P --> E["Plücker Embedding"]
    I["相机内参"] --> E
    E --> M["Camera Condition"]
    M --> D["DiT · Camera Modulation"]
    class M,D focus
    class H history
```
:::

### FFN 与 Output Head {#head}

| 位置 | 维度变化 | 作用 |
|---|---|---|
| 每层 FFN | `5120 → 13824 → 5120` | 独立变换每个 Token 的特征 |
| 最后一层之后 | `[B,4680,5120]` | 用 Timestep Embedding 调制归一化结果 |
| Output Projection | `[B,4680,64]` | 每个 Token 预测 `1 × 2 × 2 × 16` 个数 |
| Unpatchify | `[B,16,3,60,104]` | 还原为与 Noisy Latent 同形的 Prediction |

## 5. DMD 与 Streaming VAE {#chunk-forward}

<LingBotFlow kind="dmd" />

标准写回路径中，第四次 Probe 读取更新前的 Latent。DMD 更新后，用 Clean Latent 在 `t = 0` 再执行一次前向，生成下一 Chunk 可读的 KV。

<LingBotFlow kind="ar" />

### Streaming VAE · 时序特征如何跨 Chunk 传递

<LingBotFlow kind="vae" />

::: details 33 帧如何由三次解码得到
```mermaid
flowchart TB
    A["Chunk 0"] --> D0["Decode · 1 + 2 × 4"]
    B["Chunk 1"] --> D1["Decode · 3 × 4"]
    C["Chunk 2"] --> D2["Decode · 3 × 4"]
    D0 -.->|"VAE Cache"| D1
    D1 -.->|"VAE Cache"| D2
    D0 --> F0["9 帧"]
    D1 --> F1["12 帧"]
    D2 --> F2["12 帧"]
    F0 --> O["33 帧"]
    F1 --> O
    F2 --> O
    class D0,D1,D2 focus
    class O history
```
:::


首帧单独解码，之后每个 Latent Frame 对应 4 帧。33 帧由 `9 + 12 + 12` 组成。解码器保留时间卷积特征，Transformer 保留历史 KV。

### 逐步演示 {#demo}

<WorldFigure kind="demo" />

演示只模拟计算顺序。实际请求的调度与资源管理见[推理框架设计](./LingBot-World)。

[Transformer 源码](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/lingbot_world/transformer.py) · [DMD 源码](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/lingbot_world/dmd_block.py) · [接入实战](./LingBot-World-practice)
