<script setup>
import ModelLandscape from './components/ModelLandscape.vue'
</script>

# nano-vllm-omni 六类模型全景与 Agent-Native 架构

**nano-vllm-omni 是一个保留 vLLM-Omni 核心架构抽象，面向多模态、多阶段、异步调度与双卡并行设计的极简 Agent-Native 全模态推理框架。**

当前可以在单卡上运行 Qwen2.5-Omni-3B。接下来要让多个请求独立进入和退出流水线，并让不同阶段在单机两张 GPU 上重叠执行。

## 一次请求为什么需要多个阶段？

下图与后文的 `Omni`、`OmniPipeline` 和对应测试对应当前同步接口。主分支的单卡推理示例见 `examples/run_qwen25_omni.py`。

用户发来一张图片，希望同时看到文字、听到回答。Thinker 每次预测文本 Token，Talker 根据文本和隐藏状态生成音频码，Token2Wav 将一组音频码解码成波形。三个阶段推进计算的单位不同，因此需要分别管理状态和调度时机。

```mermaid
flowchart TB
    R["Request · 图片与问题"] --> O["Omni"]
    O --> P["Pipeline.prepare_request"]
    P -->|"StagePayload"| C["Orchestrator.submit / step"]
    C --> T["Thinker · ARStage"]
    T -->|"文本事件"| X["OmniOutput"]
    T -->|"Token 与隐藏状态"| A["Talker · ARStage"]
    A -->|"音频码分块"| V["Token2Wav · GenStage"]
    V -->|"音频事件"| X
    X -->|"stream"| S["逐块交付"]
    X -->|"generate"| B["Pipeline.build_result"]
    B --> Y["Result · 文本与语音"]
    style O fill:#e8edfa,color:#24385d
    style C fill:#e4f3ed,color:#205440
    style X fill:#fff1d6,color:#795313
```

图中的阶段连线表示数据依赖。每轮由 `Orchestrator` 优先推进下游，`Connector` 暂存阶段间的 `StagePayload`，`StageInputProcessor` 负责转换输入。即使 Thinker 已输出最后一个文本 Token，声码器仍可能有音频块需要解码。

换成视频模型，每次计算推进的是去噪时间步。接入时先确定**每个阶段的一步做什么、保留什么状态、何时能向下游交付数据**，就能判断哪些执行逻辑可以复用。

<ModelLandscape />

**DreamZero** 连接两条学习路线。沿 [LingBot-World](./LingBot-World-model) 学习视频预测，沿 π0.5 学习动作预测，再研究两者如何联合生成。

## 一、六类模型与 Stage 拓扑

六类模型按计算方式归类。下表给出已有实现或候选拓扑，具体接入进度见[开发路线图](./roadmap)。

| 类别 | 架构范式 | 图中代表模型 | `nano-vllm-omni` 对应 Stage 拓扑 | nano 学习目标 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 全模态语音/交互模型** | 多段 AR + 声码器 | Qwen-Omni、MiMo、StepFun、Mistral (Voxtral)、GLM (GLM-TTS) | `ARStage → ARStage → GenStage` | **`Qwen2.5-Omni-3B`**（已接入✅） |
| **2. 纯图像扩散模型** | DiT + VAE | FLUX.2-klein-4B、Qwen-Image、Z-Image-Turbo | `DiffusionStage` | [FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)（规划） |
| **3. 视频 & 音视频扩散模型** | 3D DiT + 3D VAE（+ Audio DiT） | Wan、LongCat-Video、MiniMax-H3 | `DiffusionStage (5D Latents)` | **`LingBot-Video-1.3B`**（模型适配中） |
| **4. 统一理解+生成混合模型** | Unified AR + Diffusion / 3D | BAGEL、Hunyuan Image 3 / 3D、GLM-Image | `ARStage → DiffusionStage` | [BAGEL-7B-MoT](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT)（规划） |
| **5. AR-Diffusion** | Chunk 间自回归，Chunk 内扩散 | LingBot-World、Vidu-S3 | `CausalDiffusionStage` | [LingBot-World](./LingBot-World-model) / [Vidu-S3](./Vidu-S3/model) |
| **6. VLA** | 视觉、语言与机器人状态 → 动作 | π0、π0.5、GR00T | π0.5 可参考单个 `DiffusionStage` | π0.5（规划） |

::: details 查看 vLLM-Omni 模型家族全景
![vLLM-Omni Broad Model Support](../assets/omni_model_landscape.png)
:::

## 二、六类模型结构图与核心优化技术

下文列出每类模型可采用的优化方向。多卡方案属于设计参考，当前单卡验证范围见 [Qwen 接入实战](./Qwen2.5-Omni-3B-practice)。

### 类别 1：全模态语音 / 音频交互模型（Multi-Stage AR + Vocoder）

#### 模型结构图

![Category 1: Multi-Stage Omni Audio Model](../assets/diagrams/arch_1_omni_audio.png)

#### 核心优化技术
- **单卡优化**：
  - **PagedKVCache + Prefix Caching**：Thinker 与 Talker 独立管理物理显存块，避免长对话与多模态输入产生显存碎片。
  - **全链路 Async Chunk 流式重叠**：Thinker 每 Decode 出若干文本 token 就喂给 Talker，Talker 每产出 4/8/16 个音频码本就喂给 Token2Wav，在一组 Colab L4 测试中将首包语音延迟从 23.86 秒降到 3.00 秒。
  - **Chunk Ramp + Left Context**：首块用小窗口（4 token）降低首包延迟，后续放大到 16 token 提升吞吐，靠 `left_context` 减轻块边界不连续。
- **多卡优化**：
  - **Stage 级流水线并行（Pipeline Parallel）**：可将 Thinker 放在第一张卡，Talker 和 Token2Wav 放在第二张卡，测量跨卡传输与计算重叠的收益。
  - **AR 侧 Tensor Parallel (TP)**：大模型（如 Qwen3-Omni-30B）在 Thinker 内部做列/行切分。

---

### 类别 2：纯图像扩散模型（2D Diffusion / MMDiT）

**FLUX.2-klein-4B · 规划中**　选用[蒸馏版 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)。先跑通 4 步文生图，再参考 [vLLM-Omni 的单图编辑示例](https://github.com/vllm-project/vllm-omni/blob/main/recipes/black-forest-labs/FLUX.2-klein.md) 加入参考图。

```mermaid
flowchart TB
    P["Prompt"] --> T["Qwen3 Text Encoder"]
    N["随机噪声"] --> L["Latent Packing"]
    I["参考图 · 仅编辑"] -.-> E["VAE Encoder"]
    E -.-> R["参考图 Tokens"]
    subgraph D["DiffusionStage · 每次 step 推进一个去噪步"]
        B["Double Stream Blocks<br/>图文独立投影 · Joint Attention"]
        B --> S["Single Stream Blocks<br/>图文合并为一个序列"]
        S --> F["目标图像预测 → Flow Matching Scheduler"]
        F -->|"下一步的目标图像 Tokens"| B
    end
    T --> B
    L --> B
    R -.-> B
    F -->|"采样完成"| U["Latent Unpacking → VAE Decoder"]
    U --> O["输出图像"]
    style B fill:#e8edfa,color:#24385d
    style S fill:#f0eafa,color:#513a78
    style F fill:#fff1d6,color:#795313
    style O fill:#e4f3ed,color:#205440
```

| nano 执行入口 | 模型适配层职责 |
|---|---|
| `prepare_fn` | 编码 Prompt，初始化噪声、位置索引和采样时间表。编辑请求额外编码参考图。 |
| `denoise_step_fn` | 用多轴 RoPE 编码位置，执行 DiT。每步只更新目标图像，参考图条件保持固定。 |
| `decode_fn` | 将目标图像 Tokens 还原为空间网格，交给 VAE 解码。 |

::: details 通用图像扩散架构
![Category 2: 2D Image Diffusion Model](../assets/diagrams/arch_2_image_diffusion.png)
:::

---

### 类别 3：视频 & 音视频联合扩散模型（3D Video / AV Diffusion）

#### 模型结构图

![Category 3: 3D Video & Audio-Video Diffusion](../assets/diagrams/arch_3_video_diffusion.png)

#### 核心优化技术
- **单卡优化**：
  - **严格混合精度保护（FP32 Guard）**：主干走 BF16，但 `time_embedder`、`scale_shift_table`、QK-Norm、AdaLN 调制保持 FP32，防止长序列去噪梯度/数值漂移。
  - **顺序组件卸载（Sequential Offload）+ 分块 VAE 解码（Tiled 3D VAE）**：解决 3D VAE 解码长视频时的显存峰值 OOM。
  - **Few-Step 蒸馏 / 高阶求解器**：使用 `FlowUniPC` 或 DMD 蒸馏将 50 步压缩至 4–20 步。
- **多卡优化**：
  - **Ulysses SP + Ring Attention**：视频时空 token 数高达 50,000+，必须沿序列维切分到 4–8 卡，通过 `All-to-All` 或环状 KV 传递分摊显存与计算。
  - **VAE Patch Parallel**：将 5D Latents 按空间/时间带 Halo 边界切块并行解码。
  - **CFG-P × SP 正交组合**：如 8 卡配 `CFG=2 × SP=4`。

---

### 类别 4：统一理解 + 生成混合模型（Unified AR + Diffusion / 3D）

#### 模型结构图

![Category 4: Unified AR + Diffusion](../assets/diagrams/arch_4_unified_ar_diff.png)

#### 核心优化技术
- **单卡优化**：
  - **双专家权重共享/按需切换（MoT, Mixture of Transformers）**：理解与生成共用 Attention 拓扑但使用独立 FFN/Norm 权重，统一 KV Cache 布局避免重复 Prefill。
  - **Hybrid Attention Mask**：文本 token 用因果掩码（Causal），图像去噪 token 内部用双向掩码（Bidirectional）且可见前置文本 KV Cache。
- **多卡优化**：
  - **解耦部署（Disaggregated AR + Diffusion）**：AR 阶段（访存密集）与 Diffusion 阶段（计算密集）分卡部署，通过 Connector 传递 Prefill 后的 KV Cache 或条件特征。

---

### 类别 5：AR-Diffusion 与世界模型

#### 模型结构图

![Category 5: World Models & Embodied VLA](../assets/diagrams/arch_5_world_model.png)

#### 核心优化技术
- **单卡优化**：
  - **DiT Causal KV Cache + Sliding Window**：历史帧块的 Key/Value 缓存下来不重算，只对当前新块做 2–4 步少步去噪，把视频生成从“离线批处理”变成“实时交互帧率”。
  - **流式 Causal 3D VAE**：逐块解码像素帧并维护时间维卷积缓存，无需等整段视频结束。
  - **Plücker Ray / Action 条件轻量注入**：相机外参和机器人动作通过轻量 MLP/ControlNet 旁路注入，不破坏主干权重。
- **多卡优化**：
  - **帧内 Ulysses SP + 低延迟通信**：单块生成追求极低单步延迟（<100ms），采用通信-计算重叠的 Ulysses SP 或 MoE EP（如 LingBot-World-14B）。

---

### 类别 6：视觉语言动作模型（VLA）

```mermaid
flowchart TB
    I["相机观测"] --> V["VLM Prefill"]
    L["语言指令与机器人状态"] --> V
    V --> K["Prefix KV"]
    K --> A["Action Expert"]
    N["Action Noise"] --> A
    A --> F["Flow Matching"]
    F -->|"继续去噪"| A
    F --> O["Action Chunk"]
```

[π0.5 的上游部署](https://github.com/vllm-project/vllm-omni/blob/main/recipes/lerobot/Pi05.md)在一次动作预测中复用 Prefix KV，输出连续动作序列。

---

## 三、从单卡分块到双卡并行

分块、异步调度和双卡分别解决三个问题。以用户 A 正在听回答、用户 B 刚提交图片为例。

| 能力 | 用户能观察到什么 | 框架需要解决什么 | 进度 |
|---|---|---|---|
| 阶段间分块 | A 可以提前听到第一段语音 | 下游何时可以消费上游的部分结果 | 单卡已验证 |
| 异步请求调度 | B 可以中途加入，取消 A 不影响 B | 后台推进推理，按请求分发事件、判断完成并清理资源 | 已通过 CPU 测试 |
| 双卡阶段并行 | 生成 A 的音频时可以同时处理 B 的图片 | 分配设备、传输张量、同步依赖并重叠计算 | 规划中 |

### 双卡部署如何验证？

```mermaid
flowchart TB
    O["Orchestrator · 调度就绪阶段"] --> W["StageWorker · 按设备执行"]
    subgraph G0["GPU 0"]
        T["Thinker · 请求 A"] --> B["Thinker · 请求 B"]
    end
    subgraph G1["GPU 1"]
        A["Talker · 请求 A"] --> V["Token2Wav · 请求 A"]
    end
    W --> T
    W --> A
    T -->|"Connector · 跨卡传输"| A
    B -.->|"可与音频生成重叠"| V
    style O fill:#e4f3ed,color:#205440
    style B fill:#e8edfa,color:#24385d
    style V fill:#fff1d6,color:#795313
```

上图是目标部署。先在模型装配时指定每个阶段的设备，让 `Omni.generate()`、`stream()` 和模型专属 Request 保持稳定。再用两条并发请求检查 GPU 时间线，确认两张卡的计算区间确实重叠。仅看到两张卡都占用显存，只能证明权重已经分开放置。

比较单卡和双卡时，固定模型、输入、生成长度和并发数，记录首包语音延迟、吞吐量、每卡峰值显存和传输耗时。若瓶颈位于单个视频阶段内部，再评估按序列切分 Attention 的方案。

## 四、Agent-Native 如何体现在代码里？

假设要为一个模型增加新的输入类型。开发者和 Agent 都可以沿以下路径定位改动，并逐层验证。

| 要回答的问题 | 从哪里开始 | 怎样验证 |
|---|---|---|
| 用户可以传什么？ | `models/<模型>/pipeline.py` 中带模型前缀的 Request | 构造最小输入，检查必填字段与默认值 |
| 输入怎样进入模型？ | `pipeline.py` 的 `OmniPipeline` 协议和具体的 `prepare_request()` | 检查请求 ID、张量形状和设备 |
| 数据如何跨阶段传递？ | `payload.py` 的显式键名、`processor.py` 和 `connector.py` | 检查分块顺序、结束标记与取消清理 |
| 输出怎样交给用户？ | `entrypoints/omni.py` 与模型的 `build_result()` | 对照流式事件和完整结果，检查批量请求顺序 |
| 通用层是否依赖了具体模型？ | `tests/test_import_layers.py` | 运行 AST 分层检查，保持显式导入与装配 |

### 如何验证一次改动？

```bash
# 先检查模块依赖方向
PYTHONPATH=. pytest -q tests/test_import_layers.py

# 验证统一入口和 Qwen 流水线
PYTHONPATH=. pytest -q tests/test_omni_pipeline.py tests/test_qwen25_omni_pipeline.py
```

CPU 测试覆盖调度、数据转换和清理逻辑。涉及权重、精度或设备的改动，还需要用 GPU 真权重对照文本 Token、音频码、波形误差与运行耗时。可通过 `orchestrator.trace_summary()` 定位耗时较长的阶段。

### 怎样保持核心代码可读？

长期目标是用**约 5,000 行通用 Python 代码**覆盖多阶段执行、异步调度和单机双卡并行。统计范围包含入口、编排、传输、通用 Stage 与并行模块，排除空行、独立注释和文档字符串。模型适配、测试和示例单独统计。新增模型时优先在模型目录完成装配，遇到多个模型共享的执行需求再扩展通用层。

继续阅读 [用户接口设计](./user-interface)、[请求生命周期](./review) 和 [开发路线图](./roadmap)。
