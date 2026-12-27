---
pageClass: lingbot-practice
description: 从 Config、Session 到 Causal DiT、DMD 和 Streaming VAE，分八步接入 LingBot-World 2.0 Causal Fast。
---

# LingBot-World 2.0 接入实战

**目标**　用 CPU Mini Model 跑通一次 33 帧请求。当前已完成 Config 和 Model State，下一步实现 Causal Video DiT。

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
    class A,B history
    class C focus
```

总览中绿色为已完成步骤，蓝色为下一步。

## 01 · Config：声明 KV 规格 {#pipeline-config}

`models/lingbot_world/config.py` · 模型结构决定每层 KV 的形状，运行分辨率决定 Token 数，输出帧数决定 Session 容量。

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
    A["33 帧 → 9 Latent Frames"] --> X["3 Chunks"]
    B["69 帧 → 18 Latent Frames"] --> Y["6 Chunks"]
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

**下一步**　先用 Mini 配置验证一次前向。64 × 64 输入对应 48 个 Token，Hidden Size 为 128。

```mermaid
flowchart TB
    N["Noisy Latent · 16"] --> X["Channel Concat · 36"]
    I["Image Latent · 16<br/>Mask · 4"] --> X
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

验收时检查 Prediction 与 Noisy Latent 同形、数值有限，Probe 前后 `committed_tokens` 不变。

## 04 · Camera Processor：注入当前动作 {#camera}

**计划**　先实现 Offline Replay。固定 Prompt、首帧和 Seed，只修改 Chunk 2 的动作。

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

预期 Chunk 0、1 的结果保持一致，Chunk 2 的预测发生变化。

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

**计划**　每次解码 3 个 Latent Frame。首个 Chunk 单独处理首帧，后续 Chunk 复用同一请求的 VAE Cache。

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
    U["LingBotWorldRequest<br/>首帧 · Prompt · Seed · 33 帧"] --> E["LingBotWorldEngine"]
    E --> M["3 Chunks · 每个 Chunk 4 Steps"]
    M --> O["Orchestrator"]
    O --> S["CausalDiffusionStage"]
    S --> R["ARDiffusionEngine → Runner"]
    R --> P["LingBotWorldPipeline"]
    P --> V["StagePayload · Video Chunk"]
    V --> ST["stream · 9 / 12 / 12 帧"]
    V --> G["generate · 33 帧"]
    class E,S,P focus
    class ST,G history
```

**CPU 验收目标**　3 秒内完成 12 次 Probe、3 次 Clean Forward 和 3 次 Commit。取消后新请求的状态独立。

[通用框架能力](./LingBot-World) · [接入设计与验收计划](./LingBot-World-integration) · [开发路线图](./roadmap)

<style>
.lingbot-practice .mermaid-flow {
  padding: 18px 12px 8px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 12px;
  background: var(--vp-c-bg-soft);
}
.lingbot-practice .mermaid-flow > button > span:first-child {
  overflow-x: auto;
}
.lingbot-practice .mermaid-flow > button svg {
  width: max(100%, 580px);
}
.lingbot-practice .mermaid-flow .node rect {
  rx: 7px;
  fill: var(--vp-c-bg) !important;
  stroke: var(--vp-c-divider) !important;
}
.lingbot-practice .mermaid-flow .node.focus rect {
  fill: var(--vp-c-indigo-soft) !important;
  stroke: var(--vp-c-indigo-1) !important;
}
.lingbot-practice .mermaid-flow .node.history rect {
  fill: var(--vp-c-green-soft) !important;
  stroke: var(--vp-c-green-1) !important;
}
.lingbot-practice .mermaid-flow svg text,
.lingbot-practice .mermaid-flow svg tspan {
  fill: var(--vp-c-text-1) !important;
  font-family: var(--vp-font-family-base) !important;
}
.lingbot-practice .mermaid-flow svg .flowchart-link { stroke: var(--vp-c-text-3) !important }
.lingbot-practice .mermaid-flow svg marker path { fill: var(--vp-c-text-3) !important; stroke: none !important }
.lingbot-practice .mermaid-flow svg .edgeLabel rect { fill: var(--vp-c-bg-soft) !important; opacity: 1 !important }
</style>
