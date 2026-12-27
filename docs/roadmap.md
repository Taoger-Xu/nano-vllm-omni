# nano-vllm-omni 开发计划

**当前主线 · LingBot-World 2.0**　[Model State](./LingBot-World-practice#model-state) 已完成。Causal Video DiT 已完成 Patch Embedding，下一步实现 Condition Embedding。

## 六类模型与通用框架

```mermaid
flowchart TB
    O["Orchestrator · Stage · Connector"]
    O --> AR["ARStage + GenStage"]
    O --> DIF["DiffusionStage"]
    O --> CA["CausalDiffusionStage"]
    AR --> Q["01 · 全模态语音<br/>Qwen2.5-Omni-3B<br/>真权重流式推理已跑通"]
    DIF --> V["03 · 视频扩散<br/>LingBot-Video-1.3B<br/>DiT 接入中"]
    CA --> W["05 · 交互式世界模型<br/>LingBot-World 2.0<br/>模型适配中"]
    CA -.-> VS["05 · AR-Diffusion<br/>Vidu-S3 Editing Mini"]
    DIF -.-> PI["06 · VLA<br/>π0.5 · 规划"]
    AR -.-> B["04 · 理解与生成<br/>BAGEL-7B-MoT<br/>跨 Stage KV Transfer"]
    DIF -.-> B
    DIF -.-> I["02 · 图像扩散<br/>MiniMax-H3-Image<br/>文生图与图像编辑"]
    classDef core fill:#dbeafe,stroke:#93b4db,color:#1e3a5f
    classDef done fill:#dcfce7,stroke:#86b99a,color:#14532d
    classDef active fill:#fef3c7,stroke:#d4af61,color:#78350f
    classDef later fill:#f1f5f9,stroke:#94a3b8,color:#334155
    class O,AR,DIF,CA core
    class Q done
    class V,W active
    class B,I,VS,PI later
```

[核心架构](./architecture) · [Qwen2.5-Omni 接入实战](./Qwen2.5-Omni-3B-practice) · [六类模型全景](./model_landscape_and_agent_native)

## LingBot-World 2.0 接入路线

```mermaid
flowchart TB
    M1["M1 · 调度与执行　✓<br/>Stage → Engine → Runner"]
    M2["M2 · 请求上下文　✓<br/>Session · Dense KV · Runtime Binding"]
    M3["M3 · 模型适配　进行中<br/>CPU Mini Model · 33 帧"]
    M4["M4 · 14B 真权重对齐<br/>固定相机轨迹 · 首次窗口淘汰"]
    M5["M5 · 性能优化<br/>Paged KV · 峰值显存 · 吞吐与延迟"]
    M1 --> M2 --> M3 --> M4 --> M5
    classDef done fill:#dcfce7,stroke:#86b99a,color:#14532d
    classDef active fill:#fef3c7,stroke:#d4af61,color:#78350f
    classDef later fill:#f1f5f9,stroke:#94a3b8,color:#334155
    class M1,M2 done
    class M3 active
    class M4,M5 later
```

## M3 · 从 Config 到首个视频请求

```mermaid
flowchart TB
    C["3.1 · Config → KV Spec　✓"]
    S["3.2 · Model State　✓"]
    T["3.3 · Causal Video DiT　进行中"]
    A["3.4 · Camera Processor"]
    D["3.5 · DMD Sampling<br/>4 次 Probe + 1 次 Clean Forward"]
    V["3.6 · Streaming VAE"]
    P["3.7 · Pipeline"]
    E["3.8 · Engine"]
    C --> S
    S --> T
    S --> A
    T --> D
    A --> D
    D --> P
    S --> V --> P
    P --> E
    E --> F["CPU 验收 · 3 秒内输出 3 个 Chunk<br/>9 + 12 + 12 = 33 帧"]
    style C fill:#dcfce7,stroke:#86b99a,color:#14532d
    style S fill:#dcfce7,stroke:#86b99a,color:#14532d
    style T fill:#fef3c7,stroke:#d4af61,color:#78350f
    classDef later fill:#f1f5f9,stroke:#94a3b8,color:#334155
    class A,D,V,P,E later
    style F fill:#dbeafe,stroke:#93b4db,color:#1e3a5f
```

[模型架构](./LingBot-World-model) · [推理框架设计](./LingBot-World) · [接入实战](./LingBot-World-practice) · [高级特性](./LingBot-World-advanced)
