---
pageClass: model-guide
description: 以一次 33 帧车辆替换为例，跟踪 Vidu-S3 Editing Mini 的源视频、参考图、文本条件、两步 Euler、历史 KV、Refiner 和 LightVAE。
---

# Vidu-S3 Editing Mini

**输入一段视频、一张参考图和一条编辑指令，输出编辑后的视频。** 本篇按 AR-Diffusion 执行方式归入 Category 5，聚焦 [Vidu-S3](https://huggingface.co/GensPI/Vidu-S3) 的 `editing-mini` 分支。

## 1. 模型架构 {#architecture}

`road.mp4` 中有一辆白车沿森林道路行驶。把它替换成 `red-car.png` 中的红车，保留原来的行驶轨迹与镜头运动。

```mermaid
flowchart TB
    S["road.mp4<br/>33 帧 · 24 FPS"] --> V["Wan 2.2 VAE Encoder"]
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
    A --> O["edited.mp4 · 33 帧"]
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

## 2. 三路条件如何变成 Token？ {#inputs}

### Source · 源视频

视频张量按 `[Batch, Channel, Frame, Height, Width]` 排列。Wan VAE 在空间上压缩 16 倍，时间上保留首帧，此后每 4 帧对应 1 个 Latent Frame。

```mermaid
flowchart TB
    A["33 帧 RGB<br/>1 × 3 × 33 × 512 × 512"] --> B["Wan VAE Encoder<br/>1 × 48 × 9 × 32 × 32"]
    B --> C["取 Chunk 1 · 对应源视频帧 1–4<br/>1 × 48 × 1 × 32 × 32"]
    C --> D["Flatten + Transpose<br/>1024 × 48"]
    D --> E["Linear + RMSNorm<br/>1024 × 4096"]
    class B,E focus
    class C history
```

[源视频预处理](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L1747-L1768)会按需重复末帧，补到至少 9 帧且满足 `1 + 4n`。本例无需补帧，得到 **9 个 Chunk，每个 Chunk 只有 1 个 Latent Frame**。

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

## 3. Dense Backbone · 一层如何编辑视频？ {#backbone}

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

## 4. 两次 Euler 更新，哪次保存 KV？ {#sampling}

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

## 5. Refiner · 如何从 512 放大到 1024？ {#refiner}

Backbone 交付一个低分辨率 Latent。以 Chunk 1 为例，[Refiner](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/vidu_s3/dense_refiner.py#L189-L250) 还会读入前一个低分辨率 Latent，以及上一段最后一帧重新编码得到的高分辨率条件。

```mermaid
flowchart TB
    A["Chunk 0 · LR"] --> W["拼接时间轴<br/>1 × 48 × 2 × 32 × 32"]
    B["Chunk 1 · LR"] --> W
    W --> U["Latent Upscaler<br/>256 通道 · Pixel Shuffle ×2"]
    U --> H["1 × 48 × 2 × 64 × 64"]
    P["上一段末帧重新编码<br/>1 × 48 × 1 × 64 × 64"] --> C["替换首个位置<br/>仅对新位置加噪"]
    H --> C
    C --> D["Refiner · 24 层<br/>1 × 8192 × 4096"]
    D --> O["只更新并返回新位置<br/>1 × 48 × 1 × 64 × 64"]
    class U,D focus
    class P,O history
```

首个 Chunk 没有前缀，只处理 `64 × 64 = 4096` 个 Token。后续每次处理 `2 × 4096 = 8192` 个 Token。新位置先混合等比例的上采样结果与噪声，再减去预测速度的 0.5 倍。

## 6. LightVAE · 输出 33 帧 {#decode}

```mermaid
flowchart TB
    X["每次输入 1 个 HR Latent<br/>1 × 48 × 1 × 64 × 64"] --> V["LightVAE Decoder"]
    V --> A["Chunk 0<br/>1 × 3 × 1 × 1024 × 1024"]
    V --> B["Chunk 1–8 · 每次<br/>1 × 3 × 4 × 1024 × 1024"]
    A --> O["1 + 8 × 4 = 33 帧<br/>edited.mp4"]
    B --> O
    V --> L["非末段 · 取最后一帧"]
    L --> E["Wan VAE Encoder"]
    E --> R["下一次 Refiner 的 HR 条件"]
    class V,E focus
    class R,O history
```

[LightVAE](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/vidu_s3/vae.py#L335-L349) 保留解码历史。[上一段末帧](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L1233-L1241)用于延续相邻画面，用户提供的红车参考图则用于 Backbone 的静态 Prefill。

**整段请求**　1 次静态 Prefill，9 个 Chunk，18 次 Backbone 去噪前向，9 次 Refiner 更新，9 次流式解码。
