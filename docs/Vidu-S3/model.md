---
pageClass: model-guide
description: 从 1 秒语音追踪 Vidu-S3 Avatar Pro 的三路 Token、Block-causal Joint Attention 和 MoE，再看 Editing Mini 如何编辑 33 个 RGB Frame。
---

# Vidu-S3 模型架构

**给定一张人像和 1 秒语音，模型怎样让人物跟着声音说话，同时保持外观和动作连贯？**

以 `portrait.png`、`hello.wav` 和 Prompt「面向镜头，微笑着打招呼」为例。Avatar Pro 把视频、语音和文本分别投影到 4096 维。当前视频 Token 通过 Joint Attention 读取语音与文本条件，并通过历史 KV 延续前一个 Chunk 的动作。

```mermaid
flowchart TB
    I["portrait.png · 人物照片"] --> V["Wan VAE Encoder"]
    A["hello.wav · 1 秒语音"] --> S["DAC + Wav2Vec2"]
    P["面向镜头，微笑着打招呼"] --> T["T5Gemma"]
    V --> X["人像 Latent"]
    S --> Y["语音条件"]
    T --> Z["文本条件"]
    X --> M["Vidu-S3 Avatar Pro"]
    Y --> M
    Z --> M
    M --> O["avatar.mp4 · 25 个 RGB Frame · 24 FPS"]
    style M fill:#e8edfa,color:#24385d
    style O fill:#e4f3ed,color:#205440
```

和 [LingBot-World](../LingBot-World-model) 一样，Vidu-S3 在 Chunk 内去噪，在 Chunk 间复用历史 KV。本文先跟踪 Avatar Pro 的一次 Forward，再把它放回完整的生成过程。

## 1. Vidu-S3 模型家族 {#family}

[Vidu-S3](https://huggingface.co/GensPI/Vidu-S3) 有 Avatar 和 Editing 两类任务，各有 Pro、Mini 两种 Backbone。

```mermaid
flowchart TB
    S["Vidu-S3"] --> A["Avatar · 语音驱动人物生成"]
    S --> E["Editing · 参考图引导视频编辑"]
    A --> AP["Avatar Pro · MoE"]
    A --> AM["Avatar Mini · Dense"]
    E --> EP["Editing Pro · MoE"]
    E --> EM["Editing Mini · Dense"]
    AP --> AR["Avatar Refiner"]
    AM --> AR
    EP --> ER["Editing Refiner"]
    EM --> ER
    AR --> V["LightVAE Decoder"]
    ER --> V
    style A fill:#e4f3ed,color:#205440
    style E fill:#f0eafa,color:#513a78
    style AP fill:#fff1d6,color:#795313
    style EM fill:#fff1d6,color:#795313
```

| 本文示例 | 哪些输入决定动作？ | 视频 FFN |
|---|---|---|
| [Avatar Pro](#avatar) | 外部语音驱动口型和节奏，Prompt 描述动作，初始人像提供外观 | 第 1 层 Dense，第 2–29 层 MoE |
| [Editing Mini](#architecture) | 源视频提供运动，参考图和 Prompt 指定编辑内容 | 24 层 Dense |

## 2. 一个请求的旅程 {#avatar-request}

```python
# 示意请求，文件名和 Prompt 用于跟踪数据流
request = {
    "image": "portrait.png",
    "audio": "hello.wav",
    "prompt": "面向镜头，微笑着打招呼",
    "num_frames": 25,
    "fps": 24,
    "seed": 42,
}
```

```mermaid
flowchart TB
    subgraph Enc["Condition Encoding"]
        I["人物照片"] --> V["Wan VAE → 初始 Latent"]
        A["语音"] --> D["DAC"]
        A --> W["Wav2Vec2"]
        T["Prompt"] --> E["T5Gemma"]
    end
    V -->|Prefill| H["History KV"]
    H --> B["DiT Backbone"]
    N["当前 Chunk 的随机噪声"] --> B
    D --> B
    W --> B
    E --> B
    B -->|速度预测| S["Euler Scheduler"]
    S -->|下一次去噪| B
    B -->|提交时| H
    S -->|完成| L["低分辨率 Latent"]
    L --> R["Refiner · 空间分辨率 ×2"]
    D --> R
    R --> HR["高分辨率 Latent"]
    HR --> O["LightVAE → RGB Video"]
    style B fill:#e8edfa,color:#24385d
    style S fill:#fff1d6,color:#795313
    style H fill:#e4f3ed,color:#205440
    style R fill:#f0eafa,color:#513a78
```

### 2.1 RGB Frame、Latent Frame 与 Speech Token

视频每秒 24 个 RGB Frame，音频特征每秒 50 个位置。每个生成 Chunk 覆盖 0.5 秒。初始人像先通过 Prefill 建立历史。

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

| 时间段 | Latent Frame 数 | Speech Token 数 | RGB Frame 数 |
|---|---:|---:|---:|
| Prefill · 初始人像与静音前缀 | 1 | 8 | 1 |
| Chunk 1 · 0–0.5 s | 3 | 25 | 12 |
| Chunk 2 · 0.5–1 s | 3 | 25 | 12 |
| 合计 | 7 | 58 | 25 |

## 3. DiT Backbone 模型架构 {#avatar}

放大 **Chunk 1 的第一次去噪**。此时人物外观已写入历史，模型要根据前半秒语音与 Prompt 预测视频 Latent 的更新方向。

[![Vidu-S3 Avatar Pro 架构图。视频、语音和文本分别投影，经 Block-causal Joint Attention 后进入各自的 FFN。](/vidu-s3-avatar.svg)](/vidu-s3-avatar.svg)

[放大查看 SVG](/vidu-s3-avatar.svg) · [Avatar Pro 权重配置](https://huggingface.co/GensPI/Vidu-S3/blob/main/avatar-pro/backbone/quantized/config.json) · [vLLM-Omni MoE Backbone](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py)

| Avatar Pro 参数 | 数值 |
|---|---:|
| Transformer Block 数 | 29 |
| Hidden Size | 4096 |
| Attention Heads × Head Dimension | 32 × 128 |
| Video Latent Channels | 48 |
| DAC / Wav2Vec2 Channels | 64 / 768 |
| Text Dimension | 3584 |
| Experts / Top-K | 256 / 8 |
| Expert Hidden Size | 1920 |

| 输入 | 提供的信息 | 对应组件 |
|---|---|---|
| Noisy Video Latent | 当前需要去噪的视频位置 | Video Projection |
| 初始人像与可选参考图 | 人物外观 | Video Projection |
| Driving Audio | 语音内容和节奏 | Audio Projection |
| Prompt | 表情和动作要求 | Text Projection |
| History KV | 前面 Chunk 的视频和语音 | Joint Attention |
| Timestep | 当前噪声水平 | Timestep Embedding |

## 4. Token Projections {#projections}

跟踪 **Chunk 1**。假设 Backbone 输入为 512 × 512，Latent 空间网格为 32 × 32。以下均为拆分到不同设备之前的逻辑形状，省略展平后的单请求 Batch 维。

```mermaid
flowchart TB
    V["Video · 48"] --> VP["Video Projection"]
    A["Speech · 832"] --> AP["Audio Projection"]
    T["Text · 3584"] --> TP["Text Projection"]
    VP --> VT["3072 × 4096"]
    AP --> AT["25 × 4096"]
    TP --> TT["L × 4096"]
    VT --> B["DiT Block × 29"]
    AT --> B
    TT --> B
    style VT fill:#e4f3ed,color:#205440
    style AT fill:#fff1d6,color:#795313
    style TT fill:#f0eafa,color:#513a78
    style B fill:#e8edfa,color:#24385d
```

### 4.1 Video Projection · 哪些位置需要去噪？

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

### 4.2 Audio Projection · 为什么同时使用 DAC 和 Wav2Vec2？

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

### 4.3 Text Projection · Prompt 在哪里参与计算？

```mermaid
flowchart LR
    P["微笑着打招呼"] --> E["T5Gemma<br/>L × 3584"]
    E --> C["Caption Projection<br/>3584 → 4096"]
    C --> T["Text Tokens<br/>L × 4096"]
    style T fill:#f0eafa,color:#513a78
```

`L` 是有效文本 Token 数。三路投影统一了特征宽度，保留各自的序列长度。语音和视频通过 Attention 建立联系，无需将 25 个语音位置复制成 3072 个视频位置。

### 4.4 Timestep Embedding · 当前处于什么噪声水平？

```mermaid
flowchart TB
    T["扩散 Timestep · t"] --> S["t × 1000 → 128 对 cos / sin"]
    S --> M["Time MLP · 256 → 4096 → 4096"]
    M --> A["AdaLN · SiLU + Linear → 4 × 4096"]
    A --> AS["Attention Scale"]
    A --> AG["Attention Gate"]
    A --> FS["FFN Scale"]
    A --> FG["FFN Gate"]
    style M fill:#e8edfa,color:#24385d
    style A fill:#fff1d6,color:#795313
```

[时间调制](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/models/vidu_s3/layers.py)为视频分支提供四个向量。Scale 调整归一化后的输入，Gate 控制子层输出写入残差的幅度。它们随去噪步骤变化，不增加序列长度。

### 4.5 输入维度汇总

| 分支 | 投影前 | 投影后 |
|---|---|---|
| Video | `[3072,48]` | `[3072,4096]` |
| Speech | `[25,832]` | `[25,4096]` |
| Text | `[L,3584]` | `[L,4096]` |

## 5. 深入理解 Transformer Block {#joint-attention}

### 5.1 单层 Transformer Block

**3072 个 Video Token 怎样使用 25 个 Speech Token？** Joint Attention 让每个视频位置读取相关的语音特征，随后各模态分别通过自己的 FFN。

```mermaid
flowchart TB
    V["Video Tokens"] --> VN["RMSNorm + 调制"]
    A["Speech Tokens"] --> AN["RMSNorm + 调制"]
    T["Text Tokens"] --> TN["RMSNorm + 调制"]
    VN --> J["Block-causal Joint Attention"]
    AN --> J
    TN --> J
    H["History KV"] --> J
    R["可选 Reference KV"] --> J
    J --> VR["Video 门控残差"]
    J --> AR["Audio 门控残差"]
    J --> TR["Text 门控残差"]
    VR --> VF["Video FFN · Dense / MoE"]
    AR --> AF["Audio FFN · Dense"]
    TR --> TF["Text FFN · Dense"]
    VF --> VO["Video Output"]
    AF --> AO["Audio Output"]
    TF --> TO["Text Output"]
    style J fill:#e8edfa,color:#24385d
    style VF fill:#e4f3ed,color:#205440
    style AF fill:#fff1d6,color:#795313
    style TF fill:#f0eafa,color:#513a78
```

图中展开需要更新三路特征的中间层，省略了 FFN 前的归一化和输出门控残差。最后一层只需要视频预测，不再更新文本分支。

### 5.2 Joint Attention · 三种模态如何交互？

```mermaid
flowchart TB
    V["Video"] --> VQ["Video Q"]
    V --> VK["Video KV"]
    A["Speech"] --> AQ["Speech Q"]
    A --> AK["Speech KV"]
    T["Text"] --> TQ["Text Q"]
    T --> TK["Text KV"]
    VQ --> VA["Video Attention"]
    VK --> VA
    AK --> VA
    TK --> VA
    AQ --> AA["Speech Attention"]
    AK --> AA
    TK --> AA
    TQ --> TA["Text Attention"]
    TK --> TA
    style VA fill:#e4f3ed,color:#205440
    style AA fill:#fff1d6,color:#795313
    style TA fill:#f0eafa,color:#513a78
```

图中只画当前输入。加入历史和参考图后，`MoEAttention.avatar()` 按 Query 分支选择可见的 KV。

| Query ↓ / KV → | Video | Speech | Text | 历史 Video | 历史 Speech | Reference |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Video | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Speech | | ✓ | ✓ | | ✓ | |
| Text | | | ✓ | | | |
| Reference | | | | | | ✓ |

### 5.3 Video Attention · 一次计算有多少位置？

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

### 5.4 Block-causal Attention · 哪些时间位置可见？ {#mask}

[![按 Query 所在 Chunk 展示可见的历史、当前和未来 KV](/vidu-s3-mask.svg)](/vidu-s3-mask.svg)

```mermaid
flowchart LR
    P["Prefill"] -->|历史 KV| C1["Chunk 1"]
    C1 -->|历史 KV| C2["Chunk 2"]
    P -->|历史 KV| C2
    style P fill:#e8edfa,color:#24385d
    style C1 fill:#e4f3ed,color:#205440
    style C2 fill:#fff1d6,color:#795313
```

每一行对应一个 Video Query 所在的时间段。Chunk 2 可以同时读取初始人像和 Chunk 1 的历史。长视频还受历史窗口限制，图中只展示这次 1 秒请求。

### 5.5 Mixture of Experts · 每个 Token 选择哪些专家？ {#moe}

```mermaid
flowchart TB
    T["扩散 Timestep"] --> M["Video Scale 与 Gate"]
    M --> A["RMSNorm + 调制 → Joint Attention"]
    A --> R["门控残差"]
    R --> V{"Video FFN"}
    V -->|Block 1| D["Dense · 4096 → 24576 → 4096"]
    V -->|Block 2–29| G["Router · 每个 Token 选择 8 / 256 个专家"]
    G --> E["选中专家 1"]
    G --> E2["选中专家 2"]
    G --> EN["… 选中专家 8"]
    E2 --> W
    EN --> W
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

每个视频 Token 独立路由。每个被选中的专家执行 `4096 → 1920 → 4096` 变换，8 个输出按路由权重相加，视频序列仍为 `[3072,4096]`。

## 6. AR-Diffusion 推理机制 {#avatar-sampling}

### 6.1 Chunk 间自回归，Chunk 内扩散

```mermaid
flowchart TB
    P["初始人像 Prefill"] --> K["History KV"]
    K --> D1
    subgraph C1["Chunk 1 · 前半秒"]
        N1["随机噪声"] --> D1["DiT Forward"]
        D1 --> U1["Euler 更新"]
        U1 -->|继续去噪| D1
    end
    U1 -->|完成| L1["Clean Latent 1"]
    L1 --> F["Clean Forward → 提交 KV"]
    F --> D2
    subgraph C2["Chunk 2 · 后半秒"]
        N2["新的随机噪声"] --> D2["DiT Forward"]
        D2 --> U2["Euler 更新"]
        U2 -->|继续去噪| D2
    end
    U2 -->|完成| L2["Clean Latent 2"]
    class K,F history
    class D1,D2 focus
```

### 6.2 Euler Scheduler · 三次更新

```mermaid
flowchart LR
    X["t = 1"] -->|第 1 次| A["0.953125"]
    A -->|第 2 次| B["0.75"]
    B -->|第 3 次| C["0"]
    style X fill:#e8edfa,color:#24385d
    style A fill:#f0eafa,color:#513a78
    style B fill:#fff1d6,color:#795313
    style C fill:#e4f3ed,color:#205440
```

[Avatar Pro 默认时间表](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py) 为 `1 → 0.953125 → 0.75 → 0`，每次更新使用 `x_next = x + (t_next - t) × velocity`。每次更新都保持 Latent 形状不变。一次 Forward 的速度预测和历史写入分两条路径传递。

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

### 6.3 KV Cache · 哪一次 Forward 写回历史？ {#commit}

[![LingBot-World 和 Avatar Pro 的去噪与 KV 写回时序](/vidu-s3-commit.svg)](/vidu-s3-commit.svg)

默认配置保留开头 4 个 Latent Frame 作为 Sink，即初始人像加 Chunk 1。Chunk 1 在三次更新后，用干净的 Latent 再做一次 Forward。普通 Chunk 直接保留第三次速度预测产生的 KV，此时最后一次 Euler 更新尚未执行。

| 机制 | [LingBot-World Causal Fast](../LingBot-World-model#chunk-forward) | Avatar Pro |
|---|---|---|
| 每个生成 Chunk | 3 个 Latent Frame | 3 个 Latent Frame |
| 去噪次数 | 4 | 3 |
| 跨 Chunk 动态历史 | Video KV | Video KV 和 Speech KV |
| 标准路径写回 | Clean Forward | 首个生成 Chunk 用 Clean Forward，后续用最后一次预测 |

## 7. Refiner 与 LightVAE {#avatar-refiner}

以下展开 Chunk 2。第一轮已输出 13 个 RGB Frame，第二轮沿用上一段的末尾位置作为前缀。

```mermaid
flowchart TB
    X["当前低分辨率 Latent<br/>1 × 48 × 3 × 32 × 32"] --> C["时间轴拼接"]
    L["上一段末尾 LR Latent"] --> C
    C --> U["Latent Upscaler ×2<br/>1 × 48 × 4 × 64 × 64"]
    U --> P["替换首个位置"]
    H["上一段末尾 RGB Frame<br/>重新编码为 HR 条件"] --> P
    P --> R["Avatar Refiner"]
    A["当前 DAC 条件"] --> R
    R --> Y["返回 3 个新位置<br/>1 × 48 × 3 × 64 × 64"]
    Y --> V["LightVAE Decoder"]
    V --> O["12 个 RGB Frame · 1024 × 1024"]
    style U fill:#e8edfa,color:#24385d
    style R fill:#f0eafa,color:#513a78
    style V fill:#fff1d6,color:#795313
    style O fill:#e4f3ed,color:#205440
```

[Refiner](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/models/vidu_s3/dense_refiner.py) 使用高分辨率前缀延续画面，只返回新生成的位置。LightVAE 将它们解码为后半秒的 12 个 RGB Frame。两次输出合计 `13 + 12 = 25`。

## 8. Editing Mini · 模型结构差异 {#architecture}

| 组件 | Avatar Pro | Editing Mini |
|---|---|---|
| 运动条件 | 语音与 Prompt | 源视频 |
| Backbone | 29 层，视频分支从第 2 层使用 MoE | 24 层 Dense |
| Hidden Size | 4096 | 4096 |
| 生成 Chunk | 3 个 Latent Frame | 1 个 Latent Frame |
| Euler 更新 | 3 次 | 2 次 |
| 语音编码器 | DAC 和 Wav2Vec2 | 无 |
| 细化阶段 | Avatar Refiner | Editing Refiner |

### 8.1 车辆替换请求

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

### 8.2 三路条件如何变成 Token？ {#inputs}

#### Source · 源视频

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

#### Reference 与 Caption · 参考图和指令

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

### 8.3 Dense Backbone · 一层如何编辑视频？ {#backbone}

跟踪 **Chunk 1**。源视频的白车正在前进，目标分支从新的噪声开始。此时 Chunk 0 已提供 1024 个历史 Token。

#### Target Attention · 一组 Query，五组 KV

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

#### Timestep Embedding 与单层 Block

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

### 8.4 两次 Euler 更新，哪次保存 KV？ {#sampling}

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

### 8.5 Refiner · 如何从 512 放大到 1024？ {#refiner}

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

### 8.6 LightVAE · 输出 33 个 RGB Frame {#decode}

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

---

**回顾整条计算路径**

```mermaid
flowchart LR
    A["模型解决<br/>什么问题"] --> B["输入如何<br/>编码"]
    B --> C["一次 Forward<br/>如何计算"]
    C --> D["多次 Forward<br/>生成 Chunk"]
    D --> E["多个 Chunk<br/>生成视频"]
    style A fill:#e8edfa,color:#24385d
    style B fill:#e4f3ed,color:#205440
    style C fill:#fff1d6,color:#795313
    style D fill:#f0eafa,color:#513a78
    style E fill:#e8edfa,color:#24385d
```
