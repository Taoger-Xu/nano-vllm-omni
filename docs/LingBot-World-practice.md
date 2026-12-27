---
pageClass: model-guide
description: 从 Config、Session 到 Causal DiT、DMD 和 Streaming VAE，分八步接入 LingBot-World 2.0 Causal Fast。
---

# LingBot-World 2.0 接入实战

**目标**　用 CPU Mini Model 跑通一次 33 个 RGB Frame 的请求。Mini DiT 已验证连续三个 Chunk 的 Forward 和 KV 提交。动作编码、DMD 采样与视频解码仍待接入。

## 接入顺序 {#pipeline-integration}

```mermaid
flowchart TB
    A["01 · Config<br/>推导 KV Spec"] --> B["02 · Model State<br/>隔离请求状态"]
    B --> C["03 · Causal DiT<br/>预测当前 Chunk"]
    B --> D["04 · Camera Processor<br/>生成相机条件"]
    C --> E["05 · DMD<br/>去噪与 KV Commit"]
    D --> E
    E --> F["06 · Streaming VAE<br/>连续解码"]
    F --> G["07 · Pipeline<br/>适配 Runner"]
    G --> H["08 · Engine<br/>接收请求与输出视频"]
    class A,B,C history
    class D focus
```

总览中绿色为已完成步骤，蓝色为进行中的步骤。

## 01 · Config：声明 KV 规格 {#pipeline-config}

`models/lingbot_world/config.py` · 模型结构决定每层 KV 的形状，运行分辨率决定 Token 数，RGB Frame 数决定 Session 容量。

```mermaid
flowchart TB
    T["transformer/config.json<br/>Layers · Heads · Patch"] --> C["LingBotWorldConfig"]
    V["vae/config.json<br/>空间 ×8 · 时间 ×4"] --> C
    M["mini()"] --> C
    C --> B["build_lingbot_world_kv_spec"]
    R["运行参数<br/>height · width · dtype"] --> B
    B --> S["ARDiffusionKVCacheSpec"]
    S --> RUN["ARDiffusionModelRunner"]
    Q["请求 · num_frames"] --> N["适配层 · num_chunks"]
    N --> RUN
    DEV["device"] --> RUN
    RUN --> K["DenseVideoKVCache"]
    class C,B focus
    class S,K history
```

### 先算单个 Chunk，再算整个请求

```mermaid
flowchart TB
    I["480 × 832"] --> L["VAE · 60 × 104"]
    L --> P["Patch · 30 × 52"]
    P --> T["1,560 Tokens / Latent Frame"]
    T --> C["3 Latent Frames<br/>4,680 Tokens / Chunk"]
    A["33 RGB Frame → 9 Latent Frames"] --> X["3 Chunks"]
    B["69 RGB Frame → 18 Latent Frames"] --> Y["6 Chunks"]
    C --> K1["14,040 Tokens"]
    X --> K1
    C --> K2["28,080 Tokens"]
    Y --> K2
    class C focus
    class K1,K2 history
```

同一 Pipeline 共享一份 Spec。每个请求按 `num_chunks × tokens_per_chunk` 单独分配 Dense KV。

::: details 运行 Mini 与 14B 配置检查
```python
import torch
from nano_vllm_omni.models.lingbot_world import (
    LingBotWorldConfig,
    build_lingbot_world_kv_spec,
)

config = LingBotWorldConfig.mini()
spec = build_lingbot_world_kv_spec(
    config, height=64, width=64, dtype=torch.float32,
)
assert spec.tokens_per_frame == 16
assert spec.tokens_per_chunk == 48
assert spec.estimate_bytes(3) == 294_912
```
```python
config = LingBotWorldConfig.from_pretrained(
    "~/models/lingbot-world-v2-14b-causal-fast-diffusers"
)
spec = build_lingbot_world_kv_spec(
    config, height=480, width=832, dtype=torch.bfloat16,
)
assert config.hidden_size == 5120
assert spec.tokens_per_frame == 1560
assert spec.tokens_per_chunk == 4680
```

第二段接着第一段运行，需要本地 Checkpoint 的两个 JSON 文件。只计算规格，不加载权重。VAE 未声明倍率时沿用[上游 Pipeline](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/pipeline.py)的默认值。
:::

## 02 · Model State：恢复请求上下文 {#model-state}

`models/lingbot_world/state.py` · Runner 按请求 ID 找到 Session。模型计算、KV 历史和执行校验分别由三个字段负责。

```mermaid
flowchart TB
    R["ARDiffusionModelRunner"] --> S["ARDiffusionSession"]
    S --> MS["LingBotWorldModelState"]
    S --> KV["ARDiffusionKVState"]
    S --> EP["expected_position"]
    MS --> L["Latent<br/>Timestep"]
    MS --> C["Camera<br/>Condition"]
    MS --> G["Generator<br/>VAE Cache"]
    KV --> K["History KV"]
    KV --> F["Committed<br/>Frames · Chunks"]
    EP --> CI["Expected<br/>Chunk · Step"]
    class S,MS focus
    class KV,K,F history
```

### 一次 Step 如何恢复和归还状态？

```mermaid
flowchart TB
    CMD["请求 A · Chunk 0 · Step 1"] --> R["Runner 校验 expected_position"]
    R --> S["Session A"]
    S --> MS["model_state"]
    S --> KV["kv_state"]
    MS -->|"显式传参"| P["共享 Pipeline"]
    KV -.->|"临时 Binding"| P
    P --> D["denoise_step → step_scheduler"]
    D --> UP["advance_step 更新 Latent 与采样索引"]
    UP --> U["解除 Binding · Session A 保留 KV"]
    U --> B["可切换到请求 B"]
    class P,UP focus
    class KV,U history
```

### 切换 Chunk 时保留什么？

```mermaid
flowchart TB
    S["LingBotWorldModelState"] --> A["跨 Chunk 保留"]
    S --> B["start_chunk 重新设置"]
    A --> E["Prompt Embeddings<br/>Image Condition"]
    A --> H["Camera Pose<br/>VAE Cache"]
    A --> G["Generator<br/>延续随机序列"]
    B --> L["新 Latent<br/>新 Camera Condition"]
    B --> I["step_in_chunk = 0"]
    class A history
    class B focus
```

**已验证**　交替执行 A → B → A，两个请求分别恢复各自的 Latent 和随机序列。释放 A 并复用其 ID，B 仍可继续执行。

## 03 · Causal Video DiT：预测当前 Chunk {#dit}

### 3.1 Patch Embedding · 已实现

`LingBotWorldTransformer.embed_patches()` 接收拼好的 36 通道 Latent。通道顺序对齐[上游 DMD 输入](https://github.com/vllm-project/vllm-omni/blob/8e71d4464f6d8cb24e685d45efeca79566f4ad9b/vllm_omni/diffusion/models/lingbot_world/dmd_block.py#L177)。

[Patch Embedding 维度图](./LingBot-World-model#patch) · `embed_patches()` 只接收完整 Chunk。用非方形网格逐 Patch 对照，验证 Token 顺序和 KV Spec。

### 3.2 Timestep 与 Text Embedding · 已实现

```mermaid
flowchart TB
    T["Timestep · B"] --> F["按 Latent Frame 展开 · B × 3"]
    F --> S["Sinusoidal · B × 3 × 32"]
    S --> E["Time MLP · B × 3 × 128"]
    E --> H["Output Head"]
    E --> M["Time Projection · B × 3 × 6 × 128"]
    M --> B["Block 调制"]
    P["Prompt Embeddings · B × L × 64"] --> X["Text MLP · B × L × 128"]
    X --> C["Cross-Attention"]
    style E fill:#e8edfa,color:#24385d
    style M fill:#fff1d6,color:#795313
    style X fill:#e4f3ed,color:#205440
```

图中使用 Mini 维度。每次 Probe 和 Clean Forward 调用 `embed_timestep()`，相位用 FP64 计算，时间投影用 FP32。固定 Prompt 的 `embed_text()` 结果可在同一请求内复用。参见 [14B 时间分支](./LingBot-World-model#timestep)。

### 3.3 Causal Self-Attention · 当前 Chunk 能看到哪些 Token？

以 14B 的 Chunk 1 为例。当前 Chunk 提供 4,680 个 Query，每个 Query 可以访问 Chunk 0 和 Chunk 1 合计 9,360 个位置。

```mermaid
flowchart TB
    X["Hidden States<br/>1 × 4680 × 5120"] --> QK["Q、K Projection → RMSNorm"]
    X --> V["V Projection → Split Heads"]
    QK --> R["Split Heads → 3D RoPE<br/>1 × 4680 × 40 × 128"]
    R -->|Q| A["Self-Attention"]
    R -->|K| KV["可见 K、V<br/>历史 4680 + 当前 4680"]
    V --> KV
    H["cache.read(layer_idx)<br/>Chunk 0"] --> KV
    KV --> A
    A --> O["Merge Heads → Output Projection<br/>1 × 4680 × 5120"]
    class X,R,A focus
    class H,KV history
```

因果边界由可见的 KV 决定。同一 Chunk 内允许双向注意力，因此 SDPA 使用 `is_causal=False`。历史超过窗口时保留 Sink 和最近的历史，详见[可见窗口与物理容量](./LingBot-World#memory)。

Mini 测试中每层 Q、K、V 的形状均为 `[1,48,4,32]`。对照[模型篇的 Self-Attention](./LingBot-World-model#attention)可查看完整维度推导。

### 3.4 ForwardContext · 一次 Forward 共享哪些信息？ {#forward-context}

[Runtime Binding](./LingBot-World#kv-binding-scope) 决定当前 Step 使用哪个请求的 KV。即使请求没变，同一个 Step 内也可能先只读历史，再写入新的 KV。Transformer 在每次 Forward 入口统一决定读写模式。

```mermaid
flowchart TB
    R["ARDiffusionModelRunner"] --> S["ARDiffusionSession"]
    S --> M["model_state"]
    S --> K["kv_state"]
    M -->|显式参数| P["Pipeline.denoise_step"]
    K -->|Runtime Binding| B["Pipeline._kv_state"]
    P --> F["transformer.forward_context"]
    B --> F
    F --> C["LingBotWorldForwardContext"]
    C --> T["timestep<br/>Time Embedding"]
    C --> E["rotary_emb<br/>旋转 Q、K"]
    C --> H["cache<br/>按 layer_idx 读取历史"]
    C --> U["update_cache<br/>是否写入 Pending KV"]
    class S,F focus
    class H,K,B history
    style C fill:#fff1d6,color:#795313
```

进入 Forward 时，先核对请求 ID、Chunk 序号、Latent 网格和 KV 规格。Chunk 1 开始时，`committed_chunks = 1`，`committed_frames = 3`。从 3 开始生成位置 3、4、5 的 RoPE，供本次 Forward 的全部 40 层复用。

```python
# Pipeline 在一次 Forward 内使用当前请求的 KV
with self.transformer.forward_context(state, self._kv_state) as ctx:
    prediction = self.transformer(state, ctx)
```

Block 直接调用 Self-Attention，从 Context 取出位置编码、Cache 和读写模式。每层用自己的 `layer_idx` 访问 KV。

#### 最后一个 Step 为什么有两次 Forward？ {#clean-forward}

第四次 Probe 的 K、V 来自更新前的 Latent。DMD 更新后才得到 Clean Latent，需要再执行一次 Forward 才能得到对应的历史 KV。

```mermaid
flowchart TB
    B["Runner 绑定 Session A · Chunk 1 / Step 3"]
    subgraph Step["同一次 Runtime Binding"]
        P["Context 1 · Probe 4<br/>update_cache = False"] --> D["DMD 更新 Latent → advance_step"]
        D --> C["Context 2 · Clean Forward<br/>timestep = 0 · update_cache = True"]
        C --> W["begin_chunk → 各层 write_layer"]
        W -->|全层完成| OK["commit_chunk<br/>4680 → 9360 Tokens"]
        W -->|异常或缺层| ERR["discard_chunk<br/>保留原提交边界"]
    end
    B --> P
    OK --> V["Streaming Decode"] --> U["Runner 解绑"]
    ERR --> U
    class B,P,U focus
    class OK,V history
    style C fill:#fff1d6,color:#795313
```

是否进入 Clean Forward 取决于 `step_in_chunk == len(timesteps)`。即使 Probe 的 Timestep 为 0，它仍然只读历史。异常退出时 Runner 解绑并清理失败的 Session。

[上游 Transformer](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/models/lingbot_world/transformer.py) 使用 `update_cache` 控制写入。nano 将该标志封装进 ForwardContext。`tests/test_lingbot_world_binding.py` 用两个 Session 和两层 Self-Attention 验证绑定路径。图中的完整 DMD 采样与解码仍待接入。

### 3.5 Cross-Attention · QKV Projection

`LingBotWorldCrossAttention.project_qkv()` 接收视频 Hidden States 和经过 Text Embedding 的文本条件。Q、K 在拆分 Head 前执行 RMSNorm，V 直接拆分。该路径无需视频 RoPE 或历史 KV。

| Mini 输入 | 投影 | 输出 |
|---|---|---|
| 视频 `[1,48,128]` | Q | `[1,48,4,32]` |
| 文本 `[1,L,128]` | K、V | 各为 `[1,L,4,32]` |

每个视频 Query 对全部文本位置执行 SDPA。合并 Head 后通过 `cross_attn.o` 恢复为 `[1,48,128]`。当前每次 Forward 重新投影文本 K、V。

### 3.6 Transformer Block 与 Output Head

```mermaid
flowchart TB
    X["Latent + Image Condition<br/>1 × 36 × 3 × 8 × 8"] --> P["Patch Embedding"]
    P --> N["LayerNorm + 时间调制"]
    subgraph Block["Transformer Block × 2"]
        N --> S["Self-Attention → 门控残差"]
        S --> M["Camera Scale + Shift"]
        M --> C["Cross-Attention → 残差"]
        C --> F["LayerNorm + 时间调制<br/>FFN 128 → 256 → 128 → 门控残差"]
    end
    K["ForwardContext"] --> S
    A["Camera Condition<br/>1 × 384 × 3 × 8 × 8"] --> E["Camera Patch Embedding"] --> M
    T["Text Condition"] --> C
    F --> H["Output Head + 时间调制<br/>1 × 48 × 64"]
    H --> U["Unpatchify<br/>1 × 16 × 3 × 8 × 8"]
    class S,C,H focus
    class U,K history
    style M fill:#fff1d6,color:#795313
```

每个 Token 预测 `2 × 2 × 16` 个值。`unpatchify()` 按行、列、通道还原 Patch，输出 FP32 预测。DMD Scheduler 负责用预测更新 Latent。

`tests/test_lingbot_world_forward.py` 用非方形网格验证 FP32 和 BF16 的 15 次 Forward。测试用简单更新代替 DMD。即使所有 Layer 都已写入 Pending KV，Output Head 抛出异常时，本次写入仍会回滚。

## 04 · Camera Processor：从动作到相机条件 {#camera}

**用户按下 W 键之后，LingBot-World 如何让画面产生向前移动的效果？**

```mermaid
flowchart LR
    A["Camera Actions<br/>用户想做什么"]
    B["Camera Pose<br/>相机在哪里，朝向哪里"]
    C["Camera Condition<br/>Transformer 接收什么"]

    A --> B --> C

    style A fill:#e8edfa,color:#24385d
    style B fill:#fff1d6,color:#795313
    style C fill:#e4f3ed,color:#205440
```

W 让相机沿当前朝向在水平面上前进。Camera Processor 将相邻位姿的变化编码成每个像素的射线。Transformer 在每层 Self-Attention 之后，用相机特征逐 Token 调整视频特征，引导去噪过程生成向前移动的视角。

沿用 `demo.png`、森林道路的 Prompt 和固定 Seed。**Offline Replay** 用预设脚本模拟按键，生成目标为 33 个 RGB Frame。以 Chunk 1 为例，输入和目标张量如下。

```python
# 用户为整个 Request 指定三个 Chunk 的动作
camera_actions = ("static", "forward", "turn_right")

# Transformer 每次只接收当前 Chunk 的相机条件（480 × 832）
camera_condition.shape  # [1, 384, 3, 60, 104]
```

nano 已实现动作解析和 [Transformer 的相机调制](#dit)。中间的位姿积分与射线编码待接入，实时键盘输入留到后续实现。

### 4.1 从 forward 到 W · 如何读取动作脚本？

`parse_camera_action_script()` 将每个 Chunk 的简写展开成上游 [actions.py](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/models/lingbot_world/actions.py) 使用的逐 Latent Frame 按键序列。

```python
from nano_vllm_omni.models.lingbot_world.camera import parse_camera_action_script

camera_actions = ("static", "forward", "turn_right")
script = parse_camera_action_script(camera_actions, frames_per_chunk=3)

script             # 整个 Request
script[1]          # Chunk 1 的三组按键 (("w",), ("w",), ("w",))
script[1][0]       # Latent Frame 3 的全部按键 ("w",)
script[1][0][0]    # 第一个按键 "w"
```

索引从 0 开始。Chunk 0 占用 Latent Frame 0–2，所以 Chunk 1 的第一个位置对应全局索引 `1 × 3 + 0 = 3`。这里的 `"forward"` 表示连续三个 Latent Frame 都按住 W。


```mermaid
flowchart LR
    A["Offline Replay"] --> C0["Chunk 0 · Static"]
    A --> C1["Chunk 1 · Forward"]
    A --> C2["Chunk 2 · Turn Right"]
    C0 --> L0["Latent Frame 0–2<br/>9 RGB Frames"]
    C1 --> L1["Latent Frame 3–5<br/>12 RGB Frames"]
    C2 --> L2["Latent Frame 6–8<br/>12 RGB Frames"]
    class C0,C1,C2 focus
    class L0,L1,L2 history
```

| 按键 | 每个 Latent Frame 的动作 |
|---|---|
| `()` | 保持位姿 |
| `w / s`、`a / d` | 前进 / 后退、左移 / 右移，每个方向移动 0.05 |
| `j / l` | 向左 / 向右旋转，Yaw 变化 6° |
| `i / k` | 抬头 / 低头，Pitch 变化 4°，跳过会超出 ±85° 的变化 |

同一组可以包含多个按键。例如 `("w", "l")` 先右转，再沿新朝向在水平面前进。示例中 Chunk 2 只右转，累计旋转 18°。

### 4.2 位姿连续性 · 为什么要多传一个 Pose？

`CameraTrajectory` 保存绝对位姿 `poses [3,4,4]` 和内参 `intrinsics [3,4]`。每个 C2W 矩阵包含旋转 R 和平移 t。控制器用 FP64 累积位姿，输出的是每次动作**执行后**的 C2W。

以 Chunk 1 为例，三个绝对位姿只能计算两次相邻变化。还需要 Chunk 0 的最后一个位姿，才能恢复第一个前进动作。

```mermaid
flowchart TB
    A["Anchor · Pose 2<br/>Z ≈ 0"] --> D3["Pose 2⁻¹ × Pose 3"]
    B["Pose 3<br/>Z ≈ 0.05"] --> D3
    B --> D4["Pose 3⁻¹ × Pose 4"]
    C["Pose 4<br/>Z ≈ 0.10"] --> D4
    C --> D5["Pose 4⁻¹ × Pose 5"]
    D["Pose 5<br/>Z ≈ 0.15"] --> D5
    D3 --> R["3 个相对位姿<br/>归一化前每次 ΔZ ≈ 0.05"]
    D4 --> R
    D5 --> R
    D --> NEXT["Chunk 2 的 Anchor"]
    class D3,D4,D5 focus
    class R,NEXT history
    style A fill:#fff1d6,color:#795313
```

Chunk 0 使用单位矩阵作为 Anchor。生成射线后移除 Anchor 对应的时间位置，最终仍保留三个 Latent Frame。

**平移归一化**　按上游 [Pipeline 的相机准备逻辑](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/models/lingbot_world/pipeline.py)，首版动作脚本按当前 Chunk 的最大平移步长归一化，全静止时跳过除法。后续实时输入使用固定单位 0.05。两种策略在斜向移动时可能产生不同的条件值，需分别测试。

### 4.3 像素射线 · 384 个通道从哪里来？

沿用 480 × 832 的控制器内参 `[fx, fy, cx, cy] = [500, 500, 416, 240]`。对每个像素中心 `(u, v)`，用相对位姿计算射线。

```mermaid
flowchart TB
    P["像素中心 u, v"] --> BP["反投影<br/>((u − cx) / fx, (v − cy) / fy, 1)"]
    I["相机内参"] --> BP
    BP --> N["单位化 → 旋转 R → 单位化"]
    T["相对平移 t"] --> O["Origin · 3 通道"]
    N --> D["Direction · 3 通道"]
    O --> CAT["按通道拼接<br/>3 × 6 × 480 × 832"]
    D --> CAT
    CAT --> U["Pixel Unshuffle<br/>3 × 384 × 60 × 104"]
    U --> C["调整维度顺序并添加 Batch<br/>1 × 384 × 3 × 60 × 104"]
    class BP,N focus
    class C history
    style CAT fill:#fff1d6,color:#795313
```

上游 [camera.py](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/models/lingbot_world/camera.py) 的函数名为 `build_plucker_embedding`。Checkpoint 要求六个通道依次为 **Origin XYZ、Direction XYZ**，前三个通道直接使用相对平移 t。这里不能代入经典 Plücker 坐标中的力矩 `t × d`。

```python
# rays 的维度顺序为 Latent Frame、通道、高度、宽度
folded = F.pixel_unshuffle(rays, downscale_factor=8)
condition = folded.permute(1, 0, 2, 3).unsqueeze(0).contiguous()
```

每个 8 × 8 区域的 6 个分量重排为 384 个通道。Transformer 再将相邻 2 × 2 个位置拼成 1536 维向量，投影到 5120 维，与视频的 4680 个 Token 逐一对齐。

#### 从脚本到 Transformer 的完整路径

```mermaid
flowchart TB
    A["script[1] · 三组 W"] --> B["每个 Latent Frame 一组按键"]
    subgraph CP["Camera Processor · 待实现"]
        B --> P["积分得到 3 个绝对位姿"]
        P --> D["计算相邻位姿的变化"]
        D --> R["生成像素射线"]
        K["相机内参"] --> R
        R --> F["Pixel Unshuffle × 8"]
    end
    F --> S["Model State · camera_condition<br/>1 × 384 × 3 × 60 × 104"]
    S --> E["Transformer.embed_camera · 已实现<br/>1 × 4680 × 5120"]
    E --> M["各层 Camera Modulation"]
    class A,E,M history
    class P,D,R,F focus
    style S fill:#fff1d6,color:#795313
```

### 4.4 状态归属 · 哪些值跨 Chunk 保存？

```mermaid
flowchart TB
    R["ARDiffusionSession"] --> S["LingBotWorldModelState"]
    S --> A["camera_actions<br/>请求脚本"]
    S --> P["camera_pose · camera_pitch<br/>上一 Chunk 的终点"]
    A -->|取当前三组动作| CP["共享 LingBotWorldCameraProcessor"]
    P --> CP
    CP --> NEXT["末尾 Pose 和累计 Pitch<br/>保存到当前请求"]
    CP --> C["camera_condition<br/>只在当前 Chunk 复用"]
    C --> F["Probe 1–4"]
    C --> G["Clean Forward"]
    class S,CP focus
    class F,G history
    style C fill:#fff1d6,color:#795313
```

现有 Model State 已有 `camera_actions`、`camera_pose` 和 `camera_condition`。计划新增 `camera_pitch`，初值为 0，单位为弧度。Processor 只持有配置和分辨率，两个 Session 各自保存运动进度。

```python
# 计划接口，首次准备和后续 Chunk 共用
condition, pose, pitch = processor.prepare_chunk(
    actions=script[state.chunk_idx + 1],
    previous_pose=state.camera_pose,
    previous_pitch=state.camera_pitch,
    device=latents.device,
    dtype=latents.dtype,
)
state.start_chunk(latents, condition)
state.camera_pose, state.camera_pitch = pose, pitch
```

`chunk_idx` 初值为 -1，`start_chunk()` 内部递增。只在 Chunk 边界推进动作。四次 Probe 和一次 Clean Forward 复用相同的输入条件，Transformer 内部仍会重新计算 Camera Embedding。

### 4.5 实现顺序与验收 {#camera-plan}

| 步骤 | 实现内容 | 验收用例 |
|---|---|---|
| 1 | 动作解析与校验（已实现） | 展开简写，支持组合键，拒绝未知按键和长度错误的 Chunk |
| 2 | 位姿积分与 `CameraTrajectory` | 静止保持单位矩阵，连续前进三次约 0.15，验证旋转与 Pitch 限制 |
| 3 | Anchor 与相对位姿 | 跨 Chunk 第一次移动不丢失，静止时无 NaN，组合动作验证归一化 |
| 4 | 内参与射线编码 | 与上游同输入逐通道对照，验证原点、方向顺序和单位向量长度 |
| 5 | 空间重排 | 用 `pixel_shuffle` 逆变换还原原始射线，检查非方形网格 |
| 6 | 接入 Model State | A → B → A 交替执行，检查位姿隔离及每个 Chunk 只积分一次 |
| 7 | 联合 Mini Transformer | 固定输入与随机种子，只改变 Chunk 2 的动作，前两个 Chunk 的预测保持一致，Chunk 2 的预测发生变化 |

**首版边界**　先用预设动作完成上述验证。后续在 Chunk 边界接入实时动作，复用相同的几何计算。外部轨迹插值、WebSocket 和 Camera Modulation 缓存单独规划。

## 05 · DMD：四次 Probe，一次 Commit {#dmd}

**计划**　由 DMD 更新 Latent。最后一次 `advance_step()` 返回 True 后，Pipeline 才执行 Clean Forward。

```mermaid
flowchart TB
    X["start_chunk"] --> P["Probe · DiT Forward"]
    H["Committed KV"] -->|"只读"| P
    P --> D["DMD Scheduler"]
    D --> A["advance_step"]
    A -->|"还有 Timestep"| P
    A -->|"4 次预测完成"| L["Clean Latent"]
    L --> W["begin_chunk → Clean Forward"]
    W --> K["逐层 write_layer"]
    K -->|"全部 Layer 写入成功"| C["commit_chunk"]
    K -->|"写入失败"| B["discard_chunk"]
    C --> N["下一 Chunk 可读"]
    class P,D,A focus
    class H,C,N history
```

单个 Chunk 执行 5 次 DiT Forward，历史长度只增加 1 个 Chunk。

## 06 · Streaming VAE：连续解码 {#streaming-vae}

**计划**　每次解码 3 个 Latent Frame。首个 Chunk 单独处理第一个 RGB Frame，后续 Chunk 复用同一请求的 VAE Cache。

按[解码时序](./LingBot-World-model#streaming-vae)断言三次返回 9、12、12 RGB Frame，再检查新请求的 VAE Cache 为空。

## 07 · Pipeline：实现 Runner 的执行契约 {#pipeline}

**计划**　`LingBotWorldPipeline` 实现七个模型方法。Runner 负责绑定和释放 KV，Stage 决定请求何时结束。

```mermaid
flowchart TB
    R["Runner 创建 Session"] --> I["initialize_state"]
    I --> A["prepare_encode · 首个 Chunk"]
    A --> D["denoise_step"]
    D --> S["step_scheduler"]
    S -->|"下一 Step"| D
    S -->|"当前 Chunk 完成"| P["post_decode · Commit + Decode"]
    P -->|"下一 Chunk"| N["prepare_next_chunk"]
    N --> D
    P -->|"最后一个 Chunk"| C["close_session"]
    X["取消或异常 · 已创建 Session"] --> C
    C --> K["Runner 释放 KV"]
    class D,S,P focus
    class K history
```

## 08 · Engine：跑通一次请求 {#engine}

**计划**　`LingBotWorldEngine` 装配执行链路，将请求转换为 StagePayload。

```mermaid
flowchart TB
    U["LingBotWorldRequest<br/>初始图像 · Prompt · Seed · 33 RGB Frame"] --> E["LingBotWorldEngine"]
    E --> M["3 Chunks · 每个 Chunk 4 Steps"]
    M --> O["Orchestrator"]
    O --> S["CausalDiffusionStage"]
    S --> R["ARDiffusionEngine → Runner"]
    R --> P["LingBotWorldPipeline"]
    P --> V["StagePayload · Video Chunk"]
    V --> ST["stream · 9 / 12 / 12 RGB Frame"]
    V --> G["generate · 33 RGB Frame"]
    class E,S,P focus
    class ST,G history
```

**CPU 验收目标**　3 秒内完成 12 次 Probe、3 次 Clean Forward 和 3 次 Commit。取消后新请求的状态独立。

[模型架构](./LingBot-World-model) · [推理框架设计](./LingBot-World) · [接入实战](./LingBot-World-practice) · [高级特性](./LingBot-World-advanced)
