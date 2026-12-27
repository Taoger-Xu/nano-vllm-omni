<script setup>
import ModelLandscape from './components/ModelLandscape.vue'
</script>

# nano-vllm-omni 六类模型全景与 Agent-Native 架构

<ModelLandscape />

**DreamZero** 连接两条学习路线。沿 [LingBot-World](./LingBot-World-model) 学习视频预测，沿 π0.5 学习动作预测，再研究两者如何联合生成。

## 一、六类模型与 Stage 拓扑

这是 nano 的学习分类。箭头表示能力之间的联系，具体接入进度见[开发路线图](./roadmap)。

| 类别 | 架构范式 | 图中代表模型 | `nano-vllm-omni` 对应 Stage 拓扑 | nano 学习目标 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 全模态语音/交互模型** | 多段 AR + 声码器 | Qwen-Omni、MiMo、StepFun、Mistral (Voxtral)、GLM (GLM-TTS) | `ARStage → ARStage → GenerationStage` | **`Qwen2.5-Omni-3B`**（已接入✅） |
| **2. 纯图像扩散模型** | DiT + VAE | FLUX.2-klein-4B、Qwen-Image、Z-Image-Turbo | `DiffusionStage` | [FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)（规划） |
| **3. 视频 & 音视频扩散模型** | 3D DiT + 3D VAE（+ Audio DiT） | Wan、LongCat-Video、MiniMax-H3 | `DiffusionStage (5D Latents)` | **`LingBot-Video-1.3B`**（准备接入🚧） |
| **4. 统一理解+生成混合模型** | Unified AR + Diffusion / 3D | BAGEL、Hunyuan Image 3 / 3D、GLM-Image | `ARStage → DiffusionStage` | [BAGEL-7B-MoT](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT)（规划） |
| **5. AR-Diffusion** | Chunk 间自回归，Chunk 内扩散 | LingBot-World、Vidu-S3 | `CausalDiffusionStage` | [LingBot-World](./LingBot-World-model) / [Vidu-S3](./Vidu-S3/model) |
| **6. VLA** | 视觉、语言与机器人状态 → 动作 | π0、π0.5、GR00T | π0.5 可参考单个 `DiffusionStage` | π0.5（规划） |

::: details 查看 vLLM-Omni 模型家族全景
![vLLM-Omni Broad Model Support](../assets/omni_model_landscape.png)
:::

## 二、六类模型结构图与核心优化技术

### 类别 1：全模态语音 / 音频交互模型（Multi-Stage AR + Vocoder）

#### 模型结构图

![Category 1: Multi-Stage Omni Audio Model](../assets/diagrams/arch_1_omni_audio.png)

#### 核心优化技术
- **单卡优化**：
  - **PagedKVCache + Prefix Caching**：Thinker 与 Talker 独立管理物理显存块，避免长对话与多模态输入产生显存碎片。
  - **全链路 Async Chunk 流式重叠**：Thinker 每 Decode 出若干文本 token 就喂给 Talker，Talker 每产出 4/8/16 个音频码本就喂给 Token2Wav，将首包语音延迟（TTFP）压缩 5x–8x。
  - **Chunk Ramp + Left Context**：首块用小窗口（4 token）极致压低首包延迟，后续放大到 16 token 提升吞吐，靠 `left_context` 消除块边界爆音。
- **多卡优化**：
  - **Stage 级流水线并行（Pipeline Parallel）**：Thinker / Talker / Token2Wav 分别驻留不同 GPU，通过 SHM / NIXL / ZMQ Connector 异步传输，彻底消除单卡串行争抢。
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

## 三、原五类模型的代码量估算

以下保留早期规划基线，未计入新增的 VLA 方向。

估算时 `nano-vllm-omni` 全仓为 **24 个文件 / 2,966 行**。如果为前 5 类模型各接入 1 个高质量单卡代表，代码量增长非常可控，**完全不会像 `vLLM-Omni` 那样膨胀到 10 万+ 行**：

| 模块 | 当前行数 | 接入 5 类代表后的预估行数 | 增量说明 |
| :--- | :---: | :---: | :--- |
| **核心引擎底座** (`payload`, `config`, `connector`, `processor`, `orchestrator`, `stages/base`, `gen_stage`) | ~850 | ~1,100 | 新增 `CausalDiffusionStage`（跨块 KV Cache 扩展）、图像/动作字段支持 |
| **AR 子系统** (`stages/ar/*`: PagedKVCache, BlockManager, Scheduler, Runner) | ~1,120 | ~1,300 | 补充 Hybrid Mask / 跨 Stage KV 导出接口（供第 4 类 BAGEL 使用） |
| **Diffusion 通用积木** (`stages/diffusion_stage.py` + 通用 `offload` / `teacache` / `cfg_utils`) | ~120 | ~550 | 抽取 2D/3D/World 共用的 Offload 管理器、CFG 助手、简易 TeaCache |
| **模型 1：`Qwen2.5-Omni-3B`**（全模态语音） | ~876 | ~876 | 已完成 ✅ |
| **模型 2：纯图像扩散代表**（`FLUX.2-klein-4B`） | 0 | ~450 | 复用 `DiffusionStage`，实现 Latent Packing、DiT 和采样流程 |
| **模型 3：`LingBot-Video-1.3B`**（3D 视频扩散） | 0 | ~600 | `pipeline.py` (~45) + `transformer.py` (~280) + `engine.py` (~260) |
| **模型 4：统一 AR+Diffusion 代表**（`BAGEL-7B-MoT`） | 0 | ~700 | `ARStage → DiffusionStage` 桥接 Processor + MoT 适配层 |
| **模型 5：世界模型代表**（如 `LingBot-World` / 因果块视频） | 0 | ~750 | 相机位姿注入 + 因果块 KV Cache 滚动循环 + 流式 VAE |
| **单卡全量合计（不含多卡并行）** | **2,966** | **~6,300 行** | **大约膨胀为现在的 2.1 倍** |
| *（可选）教学级多卡并行模块*（CFG-P + Ulysses SP + 跨进程 IPC Connector） | 0 | *+700 ~ 1,200* | 按需叠加，保持单文件可读 |
| **最终全仓规模（含可选教学并行）** | **2,966** | **~7,000 – 7,500 行** | **比 PithTrain (~11K 行) 更紧凑，AI Agent 可一次性通读全仓！** |

## 四、仿照 `mlc-ai/pith-train` 打造 Agent-Native 的 `nano-vllm-omni`

![nano-vllm-omni Agent-Native Overview](../assets/diagrams/nano_omni_agent_native.png)

[mlc-ai/pith-train](https://github.com/mlc-ai/pith-train)（CMU / Tianqi Chen 团队，~11K 行 Python）提出的核心理念非常精准：**传统生产框架为了人类团队协作引入的插件系统、字符串注册表、深层继承和隐式魔法，恰恰是 AI Coding Agent 最难导航和最容易改坏的障碍。**

好消息是：`nano-vllm-omni` 的核心架构与 `vLLM-Omni` 保持高度一致（`Orchestrator` + `Stage` + `Connector` + `Processor` + `Payload`），**我们完全不需要破坏这套核心抽象**，只需做以下 **6 项低侵入、高收益的 Agent-Native 改造**：

### 1. 零隐式间接层 + 显式 Protocol 契约（保持与 vLLM-Omni 对齐）
- **保留**：`BaseStage`、`BaseConnector`、`BaseStageInputProcessor`、`BasePagedDecoderBackend`、`StagePayload`、`Orchestrator` 与 `vLLM-Omni` 一一对应。
- **坚持不引入**：绝不引入 `@register_model("...")` 字符串注册表、动态 `importlib` 反射或 Metaclass 魔法。所有模型在 `models/<model_name>/` 下显式导入、显式组合，Agent 通过静态跳转 100% 可追踪调用链。
- **新增显式 Protocol**：在 `stages/diffusion_protocol.py` 中定义 `DiffusionTransformerProtocol` 和 `CausalDiffusionProtocol`（仿照 PithTrain 的 `LayerProtocol`），让新接入的图像/视频/世界模型一眼明确必须实现的输入输出张量契约。

### 2. 全局唯一、一搜即中的命名规范（One-Shot Greppable Naming）
- 仿照 PithTrain 要求 `PretrainLMCfg` 而非裸 `Cfg`：
  - 所有模型专属配置与请求对象使用唯一描述性名称（如 `Qwen25OmniRequest`、`LingBotVideoRequest`、`LingBotVideoTransformer3DModel`、`BagelPipelineConfig`），避免出现多个同名 `Config` / `Engine` / `Model`；
  - 保证 Agent 任意一次 `grep` 都能精准定位所有引用，不会产生歧义。

### 3. AST 自动架构边界护栏（`tests/test_import_layers.py`）
- 仿照 PithTrain 最惊艳的工程实践之一：新增一个**纯 CPU、毫秒级运行的 AST 静态单测** `tests/test_import_layers.py`，用代码强制锁定分层依赖规则：
  1. `config.py` / `payload.py` 只能依赖标准库和 `torch`；
  2. `stages/` 禁止反向 `import nano_vllm_omni.models.*`（防止核心调度器被具体模型污染）；
  3. `models/<A>/` 禁止跨模型 `import nano_vllm_omni.models.<B>`；
  4. `orchestrator.py` 只能依赖抽象基类（`BaseStage` / `BaseConnector` / `BaseStageInputProcessor`）。
- 这样任何 AI Agent 在新增第 2/3/4/5 类模型时，只要破坏了与 `vLLM-Omni` 对齐的分层边界，`pytest` 会立刻报错拦住。

### 4. 为仓库配备专属 `AGENTS.md` + 活的 Agent Skills（`.agents/skills/`）
仿照 PithTrain 在仓库根目录直接交付 Agent 导航地图与可复用技能包：
- **根目录 `AGENTS.md`**：写清仓库结构地图、单测命令、分层规则、以及 **`Testing Gotchas`（踩坑清单）**——比如我们已经踩过的真实坑：
  - `transformers 5.x` 中 Thinker backbone 路径是 `thinker.model.language_model`；
  - `token2wav` ODE 求解器必须保持 `float32`；
  - `LingBot-Video` 的 `scale_shift_table` / `time_embedder` / `norm*` 在 BF16 下必须保持 `float32`。
- **`.agents/skills/` 内置 5 个高频工作流技能**：
  1. `add-new-omni-model`：按 5 大类模板（AR+Gen / 2D Diff / 3D Diff / AR+Diff / World）新增模型的标准化步骤与检查清单；
  2. `validate-hf-parity`：将 `nano` 引擎输出与 HuggingFace / `vllm-omni` 参考实现做逐 token / 逐像素 / 音频波形数值对齐验证；
  3. `benchmark-latency`：自动测量并对比 `TTFT`、`TTFP`、`E2EL`、`RTF` 和峰值显存，支持 `--base <git-ref>` 检测性能回退（超过 5% 自动 exit 1）；
  4. `profile-stage-timeline`：导出每个 Stage 的 step 耗时与流式重叠时间线，定位瓶颈在 Thinker、Talker 还是 VAE；
  5. `run-on-colab-gpu`：标准化通过 `colab ssh` 同步代码、缓存权重并运行端到端 GPU 验证的流程。

### 5. 统一任务入口与配置序列化（`SlottedDefault` 风格 + `benchmarks/`）
- 所有 `Config` / `Request` 数据类支持 `.to_json_dict()`，方便实验日志与自动化评测脚本一键归档；
- `examples/` 下的脚本提供统一的命令行参数风格（`--model-path`、`--seed`、`--benchmark-json`），让 Agent 可以无摩擦地批量跑回归与性能对比。

### 6. 迷你权重合成测试（Synthetic Tiny-Weight Testing）
- 每个新模型都配套一个**纯 CPU 3 秒内可跑完的迷你权重单测**（如 `depth=2, hidden_size=64`），验证完整 `Stage → Connector → Processor → Orchestrator` 数据流与张量维度；
- 让 Agent 在没有 GPU 的本地开发机上也能 100% 验证逻辑正确性，再推送到 Colab / 5090 做真权重校验。

---

### 总结对比：改造前 vs Agent-Native 改造后

| 维度 | 当前 `nano-vllm-omni` | Agent-Native `nano-vllm-omni` |
| :--- | :--- | :--- |
| **核心引擎抽象** | `Orchestrator` + `Stage` + `Connector` + `Processor`（对齐 `vLLM-Omni`） | **完全保持一致**，零破坏性重写 |
| **代码规模** | ~2,966 行（仅第 1 类） | ~6,300–7,500 行（覆盖前 5 类 + 可选教学并行） |
| **架构约束** | 靠人工文档约定 | **`tests/test_import_layers.py` AST 强制守护** |
| **Agent 协作** | 靠对话临时说明上下文 | **仓库自带 `AGENTS.md` + `.agents/skills/` 标准化技能** |
| **验证闭环** | 手动跑 `pytest` + 手动看日志 | **迷你权重 CPU 闭环 + `--base` 性能回退门禁 + HF 数值对齐** |
