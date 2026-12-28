---
pageClass: model-guide
description: 从 1 秒语音追踪 Vidu-S3 Avatar Pro 的三路 Token、Block-causal Joint Attention 和 MoE，再看 Editing Mini 如何编辑 33 个 RGB Frame。
---

# Vidu-S3 模型架构

**给定一张人像和 1 秒语音，模型怎样让人物跟着声音说话，同时保持外观和动作连贯？**

以 `portrait.png`、`hello.wav` 和 Prompt「面向镜头，微笑着打招呼」为例。Avatar Pro 把视频、语音和文本分别投影到 4096 维。当前视频 Token 通过 Joint Attention 读取语音与文本条件，并通过历史 KV 延续前一个 Chunk 的动作。

## 1. Avatar Pro · 模型架构 {#avatar}

[![Vidu-S3 Avatar Pro 架构图。视频、语音和文本分别投影，经 Block-causal Joint Attention 后进入各自的 FFN。](/vidu-s3-avatar.svg)](/vidu-s3-avatar.svg)

[放大查看 SVG](/vidu-s3-avatar.svg) · [Avatar Pro 权重配置](https://huggingface.co/GensPI/Vidu-S3/blob/main/avatar-pro/backbone/quantized/config.json) · [vLLM-Omni MoE Backbone](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py)

[Vidu-S3](https://huggingface.co/GensPI/Vidu-S3) 有 Avatar 和 Editing 两类任务，各有 Pro、Mini 两种 Backbone。上图展开 Avatar Pro 的一次 DiT Forward，后半篇用 [Editing Mini](#architecture) 展示另一条路径。

| 本文示例 | 哪些输入决定动作？ | 视频 FFN |
|---|---|---|
| [Avatar Pro](#avatar) | 外部语音驱动口型和节奏，Prompt 描述动作，初始人像提供外观 | 第 1 层 Dense，第 2–29 层 MoE |
| [Editing Mini](#architecture) | 源视频提供运动，参考图和 Prompt 指定编辑内容 | 24 层 Dense |

### 1.1 一次请求如何生成 25 个 RGB Frame？ {#avatar-request}

```mermaid
flowchart TB
    I["portrait.png"] --> V["Wan VAE Encoder"]
    V --> H["Prefill · 1 个 Latent Frame"]
    A["hello.wav · 1 秒"] --> S["DAC + Wav2Vec2"]
    S -->|静音前缀 · 8 个位置| H
    S -->|前 0.5 秒 · 25 个位置| C1["Chunk 1 · 3 个 Latent Frame"]
    S -->|后 0.5 秒 · 25 个位置| C2["Chunk 2 · 3 个 Latent Frame"]
    H -->|历史 KV| C1
    C1 -->|历史 KV| C2
    H --> R1["首次 Refiner + LightVAE"]
    C1 --> R1
    C2 --> R2["后续 Refiner + LightVAE"]
    R1 --> F1["1 + 12 个 RGB Frame"]
    R2 --> F2["12 个 RGB Frame"]
    F1 --> O["avatar.mp4 · 25 个 RGB Frame"]
    F2 --> O
    style H fill:#e8edfa,color:#24385d
    style C1 fill:#fff1d6,color:#795313
    style C2 fill:#fff1d6,color:#795313
    style O fill:#e4f3ed,color:#205440
```

按 [Avatar Pipeline](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py) 的计数规则，24 FPS 下每 0.5 秒生成 12 个 RGB Frame。首轮把初始人像和第一个生成 Chunk 一起交给 Refiner，因此总数为 `1 + 2 × 12 = 25`。

## 2. 三路输入如何变成 Token？ {#projections}

跟踪 **Chunk 1**。假设 Backbone 输入为 512 × 512，Latent 空间网格为 32 × 32。以下均为拆分到不同设备之前的逻辑形状，省略展平后的单请求 Batch 维。

### 2.1 Video Projection · 哪些位置需要去噪？

```mermaid
flowchart TB
    I["初始人像 · Prefill"] --> P["1 × 48 × 1 × 32 × 32"]
    N["当前 Chunk · 随机噪声"] --> X["1 × 48 × 3 × 32 × 32"]
    P --> F["1024 × 48"]
    X --> G["3072 × 48"]
    F --> L["共享 Video Projection<br/>Linear 48 → 4096 + RMSNorm"]
    G --> L
    L -->|Prefill| H["人像历史 · 1024 个位置"]
    L -->|当前 Forward| T["Video Tokens · 3072 × 4096"]
    class L focus
    class H,T history
```

每个 Latent 空间位置对应一个 Token。初始人像在 Prefill 中写入历史，当前 Chunk 从噪声开始更新。架构图中的 Reference Latent 还可以表示额外参考图，它们复用相同投影权重，Attention 单独读取 Reference KV。

### 2.2 Audio Projection · 为什么同时使用 DAC 和 Wav2Vec2？

```mermaid
flowchart TB
    A["当前 0.5 秒语音<br/>48 kHz · 24000 个采样点"] --> D["DAC · 声学特征<br/>1 × 64 × 25"]
    A --> W["Wav2Vec2 · 语音特征<br/>1 × 768 × 25"]
    D --> C["沿通道拼接<br/>1 × 832 × 25"]
    W --> C
    C --> U["转置 · 25 × 832"]
    U --> P["Linear 832 → 4096 + RMSNorm"]
    P --> S["Speech Tokens · 25 × 4096"]
    class D,W focus
    class S history
```

[音频编码器](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/models/vidu_s3/conditioning.py) 将两路特征对齐到每秒 50 个位置。同一时刻的 64 维 DAC 特征和 768 维 Wav2Vec2 特征拼成一个向量，因此时间长度仍为 25。整条请求的音频条件共有 `8 + 25 + 25 = 58` 个位置，其中前 8 个用于 Prefill。

### 2.3 Text Projection · Prompt 在哪里参与计算？

```mermaid
flowchart LR
    P["微笑着打招呼"] --> E["T5Gemma<br/>L × 3584"]
    E --> C["Caption Projection<br/>3584 → 4096"]
    C --> T["Text Tokens<br/>L × 4096"]
    style T fill:#f0eafa,color:#513a78
```

`L` 是有效文本 Token 数。三路投影统一了特征宽度，保留各自的序列长度。语音和视频通过 Attention 建立联系，无需将 25 个语音位置复制成 3072 个视频位置。

## 3. 一个 DiT Block 如何融合三路信息？ {#joint-attention}

### 3.1 Block-causal Joint Attention

**哪些 Token 可以互相读取？** 以上游 `MoEAttention.avatar()` 为准，每条分支使用自己的 Query，并按下表选择可见的 Key 和 Value。

| Query | 当前可见的 KV | 可读的历史 |
|---|---|---|
| Video | Video、Speech、Text、可选 Reference | Video 与 Speech |
| Speech | Speech、Text | Speech |
| Text | Text | 固定 Prompt 可复用文本 KV |
| 额外 Reference | Reference | 固定参考图可复用参考 KV |

```mermaid
flowchart TB
    X["当前 Video Tokens"] --> Q["Video Q<br/>3072 × 32 × 128"]
    X --> V["当前 Video KV · 3072"]
    H["Prefill 历史<br/>1024 Video + 8 Speech"] --> K["沿序列维拼接可见 K、V"]
    V --> K
    A["当前 Speech KV · 25"] --> K
    T["Text KV · L"] --> K
    K --> M["每个 Head 的注意力范围<br/>3072 × (4129 + L)"]
    Q --> M
    M --> O["Video 输出 · 3072 × 4096"]
    class H,A,T history
    class Q,M focus
```

本例没有额外参考图。每个视频 Query 可读 `1024 + 8 + 3072 + 25 + L` 个位置。因果边界落在 Chunk 之间，Chunk 1 看不到 Chunk 2 的视频或语音。Chunk 1 内的 3072 个视频位置可以互相读取。

### 3.2 Timestep 与 FFN · 哪些 Token 进入专家网络？ {#moe}

```mermaid
flowchart TB
    T["扩散 Timestep"] --> M["Video Scale 与 Gate"]
    M --> A["RMSNorm + 调制 → Joint Attention"]
    A --> R["门控残差"]
    R --> V{"Video FFN"}
    V -->|Block 1| D["Dense · 4096 → 24576 → 4096"]
    V -->|Block 2–29| G["Router · 每个 Token 选择 8 / 256 个专家"]
    G --> E["单个专家 · 4096 → 1920 → 4096"]
    E --> W["加权合并"]
    D --> O["门控残差 → 下一层"]
    W --> O
    M --> O
    style M fill:#fff1d6,color:#795313
    style A fill:#e8edfa,color:#24385d
    style G fill:#f0eafa,color:#513a78
    style O fill:#e4f3ed,color:#205440
```

Timestep 控制视频去噪阶段，历史 KV 描述已经生成的内容。两者分别参与调制和注意力。语音、文本分支使用 Dense FFN，中间宽度为 16320。最后一层无需再更新文本分支，复用文本 KV 时也可以跳过文本侧的重复计算。

## 4. 从一次 Forward 到连续视频 {#avatar-sampling}

```mermaid
flowchart TB
    N["当前视频 Latent · 3072 × 48"] --> B["Token Projections + 29 个 DiT Block"]
    B --> F["Final Layer · 4096 → 48"]
    F --> V["速度预测 · 3072 × 48"]
    V --> E["Euler 更新当前 Latent"]
    E -->|仍需去噪| B
    E -->|完成| R["Avatar Refiner + 当前 DAC 条件"]
    R --> D["LightVAE → RGB Frames"]
    B -->|提交时| H["各层 Video / Speech KV"]
    H --> NEXT["下一 Chunk"]
    class B,F focus
    class H,D history
```

[Avatar Pro 默认时间表](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py) 为 `1 → 0.953125 → 0.75 → 0`，每次更新使用 `x_next = x + (t_next - t) × velocity`。默认窗口中，第一个生成 Chunk 与初始人像组成长期保留的 Sink。该 Chunk 在更新后额外执行一次 `t = 0` 的 Clean Forward 写入历史，后续普通 Chunk 在最后一次速度预测时提交。

---

## 5. Editing Mini · 把道路上的白车换成红车 {#architecture}

现在改用源视频控制运动。Editing Mini 通过 Source KV 跟随原始轨迹，保留参考图和文本条件，视频 FFN 全部采用 Dense。下面沿用 [Editing Mini 权重](https://huggingface.co/GensPI/Vidu-S3/tree/main/editing-mini)，单独推导这条路径的形状。

`road.mp4` 中有一辆白车沿森林道路行驶。把它替换成 `red-car.png` 中的红车，保留原来的行驶轨迹与镜头运动。

```mermaid
flowchart TB
    S["road.mp4<br/>33 个 RGB Frame · 24 FPS"] --> V["Wan 2.2 VAE Encoder"]
    R["red-car.png"] --> I["Wan 2.2 VAE Encoder"]
    P["Prompt<br/>将白车替换为参考图中的红车"] --> T["T5Gemma Encoder"]
    V --> X["Source Latent<br/>逐 Chunk 取用"]
    I --> F["Reference Tokens"]
    T --> C["Caption Tokens"]
    F --> K["Prefill · 缓存每层条件 KV"]
    C --> K
    X --> B["Dense Backbone · 24 层"]
    K --> B
    N["随机噪声"] --> B
    B --> L["低分辨率 Latent"]
    B --> H["Target KV"]
    H -->|"下一 Chunk"| B
    L --> U["Latent Upscaler · 空间 ×2"]
    U --> D["Dense Refiner · 24 层"]
    D --> A["LightVAE Decoder"]
    A --> O["edited.mp4 · 33 个 RGB Frame"]
    class B,U,D focus
    class K,H,O history
```

[Editing Pipeline](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L982-L1067) 接受 1–2 张参考图和一段静态 Prompt。这里使用一张方形参考图、方形源视频和 `backbone_resolution="512"`。下文为单卡形状推导，文件名和编辑效果是示例。

| [Checkpoint](https://huggingface.co/GensPI/Vidu-S3/tree/main) | Dense Backbone | Dense Refiner |
|---|---:|---:|
| 权重目录 | `editing-mini/backbone/quantized` | `refiner/editing/quantized` |
| Transformer 层数 | 24 | 24 |
| Hidden Size | 4096 | 4096 |
| Heads × Head Dim | 32 × 128 | 32 × 128 |
| FFN Hidden Size | 10880 | 10880 |
| Latent Channels | 48 | 48 |
| GEMM Backend | INT8 | INT8 |

**Backbone** 根据源视频和条件生成编辑结果。**Refiner** 将低分辨率 Latent 放大并补充细节。两者使用独立权重。

## 6. 三路条件如何变成 Token？ {#inputs}

### Source · 源视频

视频张量按 `[Batch, Channel, Frame, Height, Width]` 排列。Wan VAE 在空间上压缩 16 倍，时间上保留首个 RGB Frame，此后每 4 个 RGB Frame 对应 1 个 Latent Frame。

```mermaid
flowchart TB
    A["33 个 RGB Frame<br/>1 × 3 × 33 × 512 × 512"] --> B["Wan VAE Encoder<br/>1 × 48 × 9 × 32 × 32"]
    B --> C["取 Chunk 1 · 对应源视频 RGB Frame 1–4<br/>1 × 48 × 1 × 32 × 32"]
    C --> D["Flatten + Transpose<br/>1024 × 48"]
    D --> E["Linear + RMSNorm<br/>1024 × 4096"]
    class B,E focus
    class C history
```

[源视频预处理](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L1747-L1768)会按需重复末尾 RGB Frame，补到至少 9 个 RGB Frame 且满足 `1 + 4n`。本例无需补齐 RGB Frame，得到 **9 个 Chunk，每个 Chunk 只有 1 个 Latent Frame**。

### Reference 与 Caption · 参考图和指令

```mermaid
flowchart TB
    I["red-car.png"] --> V["Wan VAE Encoder<br/>1 × 48 × 1 × 32 × 32"]
    V --> R["Reference · 1024 × 48"]
    R --> RE["Linear + RMSNorm<br/>1024 × 4096"]
    P["编辑指令"] --> T["T5Gemma · 1 × L × 3584"]
    T --> C["保留有效 Token<br/>L × 3584"]
    C --> CE["Caption Projection<br/>L × 4096"]
    RE --> F["24 层静态 Prefill"]
    CE --> F
    F --> RK["Reference K、V 各<br/>1024 × 32 × 128"]
    F --> CK["Caption K、V 各<br/>L × 32 × 128"]
    class F focus
    class RK,CK history
```

`L` 是有效文本 Token 数。配置中的 `caption_length=4096` 是容量上限。参考图按自身宽高比计算网格，本例恰好与源视频同形。

在[静态 Prefill](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/vidu_s3/dense_backbone.py#L1136-L1161) 中，参考图 Query 读取图像和文本，文本 Query 读取文本。每层留下两组 KV，供全部 9 个 Chunk 复用。

## 7. Dense Backbone · 一层如何编辑视频？ {#backbone}

跟踪 **Chunk 1**。源视频的白车正在前进，目标分支从新的噪声开始。此时 Chunk 0 已提供 1024 个历史 Token。

### Target Attention · 一组 Query，五组 KV

```mermaid
flowchart TB
    X["Target · 带噪 Latent<br/>1024 × 48"] --> E["Linear + RMSNorm<br/>1024 × 4096"]
    E --> Q["Target Q · 1024 × 32 × 128"]
    E --> K["当前 Target KV<br/>1024"]
    S["当前 Source KV<br/>1024"] --> CAT["沿 Token 轴拼接 K、V"]
    R["Reference KV<br/>1024"] --> CAT
    C["Caption KV<br/>L"] --> CAT
    H["Chunk 0 历史 KV<br/>1024"] --> CAT
    K --> CAT
    CAT --> A["Attention · 每个 Head<br/>1024 × (4096 + L)"]
    Q --> A
    A --> O["合并 32 个 Head 并投影<br/>1024 × 4096"]
    class Q,A focus
    class H,R,C history
```

[Target Attention](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/vidu_s3/dense_backbone.py#L1163-L1212) 一次读取五组 KV。Source 分支只对自身做 Attention，因此同一 Chunk 的两次去噪可以共用 Source KV。

### Timestep Embedding 与单层 Block

```mermaid
flowchart TB
    T["Euler 时间值 t"] --> F["t × 1000 · 128 对 cos / sin<br/>256 维"]
    F --> M["Linear → SiLU → Linear<br/>256 → 4096 → 4096"]
    M --> D["每层四组调制向量<br/>4 × 4096"]
    X["Target · 1024 × 4096"] --> A["RMSNorm × Attention Scale"]
    D --> A
    A --> Q["QK Norm · RoPE · Attention"]
    Q --> R["归一化、门控与残差"]
    X --> R
    R --> N["RMSNorm × FFN Scale"]
    D --> N
    N --> G["SwiGLU FFN<br/>4096 → 10880 → 4096"]
    G --> Y["归一化、门控与残差<br/>1024 × 4096"]
    R --> Y
    class M,D,Q,G focus
    class Y history
```

[时间编码](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/vidu_s3/layers.py)提供 Attention 和 FFN 各自的 Scale 与 Gate。24 层之后，Final Layer 将 `[1024,4096]` 投影为 `[1024,48]` 的速度预测。

## 8. 两次 Euler 更新，哪次保存 KV？ {#sampling}

[Editing Mini 默认时间表](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/vidu_s3/dense_backbone.py#L113-L115)按 `1 → 0.75 → 0` 执行。每次用预测速度更新 Target，形状始终是 `[1024,48]`。

```mermaid
flowchart TB
    N["随机噪声 · t = 1"] --> A["第一次前向<br/>计算 Source KV 和速度 v₁"]
    A --> U["x₀.₇₅ = x₁ − 0.25 v₁"]
    A --> S["暂存每层 Source KV"]
    S --> B["第二次前向 · t = 0.75"]
    U --> B
    B --> K["保留本次 Target KV"]
    B --> F["x₀ = x₀.₇₅ − 0.75 v₀.₇₅"]
    K --> H["采样成功后追加历史"]
    F --> L["低分辨率 Latent<br/>1 × 48 × 1 × 32 × 32"]
    class A,B focus
    class S,H,L history
```

**写回边界**　[第二次前向](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/vidu_s3/dense_backbone.py#L777-L800)保存的是最后一次更新前的 Target KV。与 [LingBot-World 标准路径](../LingBot-World-model#chunk-forward)相比，这里省去了额外的 Clean Forward。

| 缓存 | 保存多久 | 本例中的用途 |
|---|---|---|
| Reference / Caption KV | 整个请求 | 红车外观与编辑指令 |
| Source KV | 当前 Chunk | 第二次前向复用源视频特征 |
| Target KV | 跨 Chunk 滚动保留 | 延续已生成的视频内容 |

[默认历史窗口](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/vidu_s3/kv_history.py)保留 1 个 Sink 和最近 6 个 Chunk。生成 Chunk 8 时读取 Chunk 0 和 2–7，共 7168 个历史 Token。

## 9. Refiner · 如何从 512 放大到 1024？ {#refiner}

Backbone 交付一个低分辨率 Latent。以 Chunk 1 为例，[Refiner](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/vidu_s3/dense_refiner.py#L189-L250) 还会读入前一个低分辨率 Latent，以及上一段最后一个 RGB Frame 重新编码得到的高分辨率条件。

```mermaid
flowchart TB
    A["Chunk 0 · LR"] --> W["拼接时间轴<br/>1 × 48 × 2 × 32 × 32"]
    B["Chunk 1 · LR"] --> W
    W --> U["Latent Upscaler<br/>256 通道 · Pixel Shuffle ×2"]
    U --> H["1 × 48 × 2 × 64 × 64"]
    P["上一段末尾 RGB Frame 重新编码<br/>1 × 48 × 1 × 64 × 64"] --> C["替换首个位置<br/>仅对新位置加噪"]
    H --> C
    C --> D["Refiner · 24 层<br/>1 × 8192 × 4096"]
    D --> O["只更新并返回新位置<br/>1 × 48 × 1 × 64 × 64"]
    class U,D focus
    class P,O history
```

首个 Chunk 没有前缀，只处理 `64 × 64 = 4096` 个 Token。后续每次处理 `2 × 4096 = 8192` 个 Token。新位置先混合等比例的上采样结果与噪声，再减去预测速度的 0.5 倍。

## 10. LightVAE · 输出 33 个 RGB Frame {#decode}

```mermaid
flowchart TB
    X["每次输入 1 个 HR Latent Frame<br/>1 × 48 × 1 × 64 × 64"] --> V["LightVAE Decoder"]
    V --> A["Chunk 0<br/>1 × 3 × 1 × 1024 × 1024"]
    V --> B["Chunk 1–8 · 每次<br/>1 × 3 × 4 × 1024 × 1024"]
    A --> O["1 + 8 × 4 = 33 个 RGB Frame<br/>edited.mp4"]
    B --> O
    V --> L["非末段 · 取最后一个 RGB Frame"]
    L --> E["Wan VAE Encoder"]
    E --> R["下一次 Refiner 的 HR 条件"]
    class V,E focus
    class R,O history
```

[LightVAE](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/vidu_s3/vae.py#L335-L349) 保留解码历史。[上一段末尾 RGB Frame](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L1233-L1241)用于延续相邻画面，用户提供的红车参考图则用于 Backbone 的静态 Prefill。

**整段请求**　1 次静态 Prefill，9 个 Chunk，18 次 Backbone 去噪前向，9 次 Refiner 更新，9 次流式解码。
