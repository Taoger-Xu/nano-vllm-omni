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

## 04 · Camera Processor {#camera}

**用户按下 W 键之后，LingBot-World 如何让画面产生向前移动的效果？**

以森林道路为例。用户预设三个 Chunk 的动作，先静止，再前进，最后右转。下面跟踪 Chunk 1 的三次 W，看看按键如何变成 Transformer 能使用的空间条件。

```mermaid
flowchart TB
    S["CameraActionScript<br/>整个 Request 的用户操作"]
    S --> F["CameraActionFrames<br/>当前 Chunk 的用户操作"]
    F --> T["CameraTrajectory<br/>当前 Chunk 的相机轨迹"]
    T --> C["Camera Condition<br/>Transformer 的输入"]

    style S fill:#e8edfa,color:#24385d
    style F fill:#e4f3ed,color:#205440
    style T fill:#fff1d6,color:#795313
    style C fill:#f0eafa,color:#513a78
```

**实现进度**　nano 已实现动作脚本解析和 [Transformer 相机调制](#dit)。下文用伪代码展示请求与 Pipeline 的接入设计，轨迹计算和射线编码仍待实现。

### 4.1 CameraActionScript · 整个 Request 的操作

假设用户提供首张图像 `demo.png`，希望生成 33 个 RGB Frame。这里采用 Offline Replay，提前指定每个 Chunk 的动作。

```python
request = LingBotWorldRequest(
    image="demo.png",
    prompt="A forest road in the sunlight",
    num_frames=33,
    camera_actions=(
        "static",
        "forward",
        "turn_right",
    ),
)
```

33 个 RGB Frame 对应 9 个 Latent Frame，每 3 个 Latent Frame 组成一个 Chunk。

| Chunk | Latent Frame | Camera Actions |
|---|---|---|
| Chunk 0 | 0、1、2 | 保持静止 |
| Chunk 1 | 3、4、5 | 向前移动 |
| Chunk 2 | 6、7、8 | 向右旋转 |

解析器把动作别名展开为按键组合。外层 Tuple 按 Chunk 排列，每个元素都是一组 `CameraActionFrames`。

```python
CameraActionFrames = tuple[tuple[str, ...], ...]
CameraActionScript = tuple[CameraActionFrames, ...]

script = parse_camera_action_script(request.camera_actions, frames_per_chunk=3)
```

解析后的 `script` 如下。

```python
script = (
    ((), (), ()),
    (("w",), ("w",), ("w",)),
    (("l",), ("l",), ("l",)),
)
```

### 4.2 CameraActionFrames · 当前 Chunk 的操作

生成 Chunk 1 时，取出 `script[1]`。其中三个元素依次对应 Latent Frame 3、4、5。

```mermaid
flowchart TB
    S["CameraActionScript<br/>整个 Request 的用户操作"]
    S --> F["CameraActionFrames<br/>当前 Chunk 的用户操作"]
    F --> T["CameraTrajectory<br/>当前 Chunk 的相机轨迹"]
    T --> C["Camera Condition<br/>Transformer 的输入"]

    style S fill:#e8edfa,color:#24385d
    style F fill:#e4f3ed,color:#205440
    style T fill:#fff1d6,color:#795313
    style C fill:#f0eafa,color:#513a78
```

```python
actions = script[1]  # (("w",), ("w",), ("w",))
actions[0]           # ("w",) · Latent Frame 3 的全部按键
actions[0][0]        # "w" · 第一个按键
```

**为什么每个 Latent Frame 还要用一层 Tuple？** 同一时刻可以没有按键，也可以同时按下多个键。例如，把后两次前进改成前进并右转，就可以写成下面这样。

```python
combined_actions = (
    ("w",),
    ("w", "l"),
    ("w", "l"),
)
```

回到原来的三次 W。按键只给出了运动指令。**连续按下三次 W 之后，相机究竟移动到了什么位置？**

<span id="camera-plan"></span>

### 4.3 CameraTrajectory · 三次 W 让相机移动到了哪里？

按 [vLLM-Omni 的运动规则](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/models/lingbot_world/actions.py)，每次 W 沿相机前方在水平面上的投影移动约 0.05 个单位。Chunk 0 结束时相机位于原点，朝向 +Z，因此 Chunk 1 只有 Z 坐标变化。

```mermaid
flowchart LR
    A["Latent Frame 2<br/>Z = 0"] -->|W| B["Latent Frame 3<br/>Z ≈ 0.05"]
    B -->|W| C["Latent Frame 4<br/>Z ≈ 0.10"]
    C -->|W| D["Latent Frame 5<br/>Z ≈ 0.15"]
    style A fill:#e8edfa,color:#24385d
    style B fill:#e4f3ed,color:#205440
    style C fill:#e4f3ed,color:#205440
    style D fill:#fff1d6,color:#795313
```

现在可以把三次操作对应的位置写出来。

```python
positions = (
    (0, 0, 0.05),  # Latent Frame 3
    (0, 0, 0.10),  # Latent Frame 4
    (0, 0, 0.15),  # Latent Frame 5
)
```

只保存位置会丢失转向信息。例如，Chunk 2 在原地右转，三个位置相同，画面却会随相机朝向变化。要确定每个像素看向哪里，还需要镜头的投影参数。

**CameraTrajectory 按 Latent Frame 的时间顺序，逐一保存相机位姿和对应的内参。**

```python
@dataclass(frozen=True)
class CameraTrajectory:
    poses: torch.Tensor       # [3, 4, 4]
    intrinsics: torch.Tensor  # [3, 4]
```

```mermaid
flowchart TB
    T["CameraTrajectory"]
    T --> P["poses<br/>3 × 4 × 4"]
    T --> I["intrinsics<br/>3 × 4"]
    P --> P0["Pose 0<br/>Latent Frame 3"]
    P --> P1["Pose 1<br/>Latent Frame 4"]
    P --> P2["Pose 2<br/>Latent Frame 5"]
    P0 --> R["Rotation<br/>3 × 3"]
    P0 --> V["Translation<br/>3"]
    I --> FX["fx"]
    I --> FY["fy"]
    I --> CX["cx"]
    I --> CY["cy"]
    style T fill:#fff1d6,color:#795313
    style P fill:#e8edfa,color:#24385d
    style I fill:#e4f3ed,color:#205440
```

#### 为什么 poses 的形状是 `[3, 4, 4]`？

一个 Camera Pose 用一个 4 × 4 的 Camera-to-World（C2W）矩阵表示。它将相机坐标系中的点变换到世界坐标系。

$$
P =
\begin{bmatrix}
r_{00} & r_{01} & r_{02} & t_x\\
r_{10} & r_{11} & r_{12} & t_y\\
r_{20} & r_{21} & r_{22} & t_z\\
0 & 0 & 0 & 1
\end{bmatrix}
$$

```mermaid
flowchart TB
    P["Camera Pose<br/>4 × 4"]

    P --> R["Rotation<br/>3 × 3"]
    P --> T["Translation<br/>3 × 1"]
    P --> H["Homogeneous Row<br/>0 · 0 · 0 · 1"]

    R --> D["相机朝向"]
    T --> POS["相机位置"]

    style P fill:#e8edfa,color:#24385d
    style R fill:#e4f3ed,color:#205440
    style T fill:#fff1d6,color:#795313
```

左上角的 3 × 3 矩阵记录相机朝向，最后一列的前三项记录相机在世界坐标系中的位置。

```python
rotation = pose[:3, :3]
position = pose[:3, 3]
```

Chunk 1 开始前，相机位于原点且没有旋转，初始位姿是单位矩阵。第一次 W 只改变 Z 坐标。下面的数值取两位小数。

$$
P_{\text{初始}} =
\begin{bmatrix}
1&0&0&0\\
0&1&0&0\\
0&0&1&0\\
0&0&0&1
\end{bmatrix}
\quad \xrightarrow{W} \quad
P_{3} =
\begin{bmatrix}
1&0&0&0\\
0&1&0&0\\
0&0&1&0.05\\
0&0&0&1
\end{bmatrix}
$$

再按两次 W，同一个矩阵元素依次变为 0.10 和 0.15。把三次操作**之后**的位姿按时间堆叠，得到当前 Chunk 的 `poses`。

```python
poses = torch.stack([pose_3, pose_4, pose_5])  # [3, 4, 4]
poses[:, 2, 3]  # Z ≈ [0.05, 0.10, 0.15]
```

#### 为什么 intrinsics 的形状是 `[3, 4]`？

即使位置和朝向完全相同，广角镜头和长焦镜头拍到的森林范围也不同。相机内参描述三维空间中的点如何投影到图像平面。

$$
K =
\begin{bmatrix}
f_x & 0 & c_x\\
0 & f_y & c_y\\
0 & 0 & 1
\end{bmatrix}
$$

| 参数 | 含义 |
|---|---|
| `fx` | 水平方向焦距，以像素为单位 |
| `fy` | 垂直方向焦距，以像素为单位 |
| `cx` | 主点的水平坐标 |
| `cy` | 主点的垂直坐标 |

```mermaid
flowchart TB
    I["Camera Intrinsics"]

    I --> F["Focal Length<br/>焦距"]
    I --> P["Principal Point<br/>主点"]

    F --> FX["fx"]
    F --> FY["fy"]

    P --> CX["cx"]
    P --> CY["cy"]

    FX --> FOV["影响视野范围"]
    FY --> FOV

    CX --> CENTER["确定光轴在图像平面上的位置"]
    CY --> CENTER

    style I fill:#e8edfa,color:#24385d
    style F fill:#e4f3ed,color:#205440
    style P fill:#fff1d6,color:#795313
```

在这个针孔相机模型中，每个 Latent Frame 只需保存 `[fx, fy, cx, cy]`。以 480 × 832 的图像为例，控制器使用 500 像素的焦距，主点位于图像中心 `(832 / 2, 480 / 2)`。

```python
intrinsics = torch.tensor([500., 500., 416., 240.]).repeat(3, 1)
```

三次 W 改变了位姿，镜头参数保持不变。因此三行内参相同。

```python
tensor([
    [500., 500., 416., 240.],
    [500., 500., 416., 240.],
    [500., 500., 416., 240.],
])
```

同一索引下的两个字段共同描述一台相机。例如，`poses[0]` 和 `intrinsics[0]` 都属于 Latent Frame 3。

### 4.4 Camera Condition · Transformer 如何感知前进？

把前面的数据结构串起来，计算 Chunk 1 的轨迹还需要 Chunk 0 的末尾位姿。

```mermaid
flowchart TB
    REQ["LingBotWorldRequest"]

    REQ --> RAW["camera_actions<br/>static · forward · turn_right"]

    RAW --> PARSE["parse_camera_action_script()"]

    PARSE --> SCRIPT["CameraActionScript<br/>整个 Request"]

    SCRIPT --> C0["Chunk 0"]
    SCRIPT --> C1["Chunk 1<br/>CameraActionFrames"]
    SCRIPT --> C2["Chunk 2"]

    C1 --> ACTION["w · w · w"]

    ACTION --> INT["integrate_camera_actions()"]

    PREV["上一 Chunk 的 Camera Pose"] --> INT
    PARAM["Camera Parameters"] --> INT

    INT --> TRAJ["CameraTrajectory"]

    TRAJ --> POSE["poses<br/>3 × 4 × 4"]
    TRAJ --> INTR["intrinsics<br/>3 × 4"]

    POSE --> REL["Relative Pose"]
    PREV --> REL
    REL --> RAY["Plücker Embedding"]
    INTR --> RAY

    RAY --> COND["Camera Condition<br/>1 × 384 × 3 × 60 × 104"]

    style SCRIPT fill:#e8edfa,color:#24385d
    style C1 fill:#e4f3ed,color:#205440
    style TRAJ fill:#fff1d6,color:#795313
    style COND fill:#f0eafa,color:#513a78
```

内参决定每个像素对应的射线方向，相对位姿把射线变换到相应的坐标系。[上游射线编码](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/models/lingbot_world/camera.py) 为每条射线保存 3 个原点分量和 3 个单位方向分量。

```mermaid
flowchart TB
    T["CameraTrajectory"] --> P["Relative Pose"]
    T --> I["Intrinsics"]
    P --> R["Ray Features<br/>3 × 6 × 480 × 832"]
    I --> R
    R --> S["每个 8 × 8 区域重排到通道维<br/>6 × 8 × 8 = 384"]
    S --> C["Camera Condition<br/>1 × 384 × 3 × 60 × 104"]
    C --> E["Camera Embedding<br/>1 × 4680 × 5120"]
    E --> B["Transformer Block<br/>Self-Attention 后调制视频特征"]
    style T fill:#fff1d6,color:#795313
    style R fill:#e4f3ed,color:#205440
    style C fill:#f0eafa,color:#513a78
    style B fill:#e8edfa,color:#24385d
```

同一 Chunk 的四次 Probe 和一次 Clean Forward 复用同一份 Camera Condition。下图展示预期的前进效果，路边近处的树逐渐变大并向画面两侧移动。

[![从 W 键到相机前进，展示三个 Latent Frame 的位姿、射线编码和森林道路视角变化](/lingbot-camera-forward.svg)](/lingbot-camera-forward.svg)

### 4.5 CameraTrajectory 与 Model State · 哪些数据需要跨 Chunk 保存？

Chunk 2 从 Z ≈ 0.15 处开始右转。为了保持运动连续，每个请求需要保存上一 Chunk 的末尾位姿和累计 Pitch。完整轨迹只在构造当前 Chunk 的 Camera Condition 时使用。

```mermaid
flowchart TB
    subgraph Persistent["Request 生命周期"]
        S["LingBotWorldModelState"]
        S --> A["CameraActionScript"]
        S --> P["camera_pose"]
        S --> PI["camera_pitch"]
    end

    subgraph Temporary["当前 Chunk 的临时计算"]
        F["CameraActionFrames"]
        T["CameraTrajectory"]
        R["Plücker Embedding"]

        F --> T --> R
    end

    A --> F
    P --> T
    PI --> T

    T -.->|"保存末尾 Pose"| P
    P -->|"上一 Chunk 的末尾位姿"| R

    R --> C["camera_condition"]

    C --> D["4 次 Probe"]
    C --> W["Clean Forward"]

    style S fill:#e8edfa,color:#24385d
    style T fill:#fff1d6,color:#795313
    style C fill:#f0eafa,color:#513a78
```

下面的接入伪代码中，先用旧位姿计算相对运动，再保存新位姿。这样才能保留当前 Chunk 第一次按键产生的位移。

```python
# Request 级别
state.camera_action_script = parse_camera_action_script(
    request.camera_actions,
    frames_per_chunk=3,
)

# Chunk 级别
state.camera_pose = torch.eye(4, dtype=torch.float64)
state.camera_pitch = 0.0
for chunk_idx in range(num_chunks):

    actions = state.camera_action_script[chunk_idx]

    trajectory, pitch = integrate_camera_actions(
        actions=actions,
        initial_pose=state.camera_pose,
        initial_pitch=state.camera_pitch,
    )

    camera_condition = build_camera_condition(
        trajectory,
        previous_pose=state.camera_pose,
    )

    state.camera_pose = trajectory.poses[-1]
    state.camera_pitch = pitch

    state.start_chunk(
        latents=sample_noise(),
        camera_condition=camera_condition,
    )
    run_chunk(state)  # 四次 Probe 和一次 Clean Forward
```

| 数据结构 | 生命周期 | 用途 |
|---|---|---|
| `CameraActionScript` | Request | 保存完整动作脚本 |
| `CameraActionFrames` | 当前 Chunk | 提供当前动作 |
| `CameraTrajectory` | 当前 Chunk 的预处理阶段 | 计算相机几何信息 |
| `camera_pose` | Request | 保持跨 Chunk 的位置与朝向连续 |
| `camera_pitch` | Request | 保存累计俯仰角 |
| `camera_condition` | 当前 Chunk | 供四次 Probe 和一次 Clean Forward 复用 |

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
