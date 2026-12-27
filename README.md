## nano-vllm-omni

<p align="center">
  <img src="assets/logo.png" alt="nano-vllm-omni" width="60%">
</p>

<p align="center">
  <a href="https://taoger-xu.github.io/nano-vllm-omni/">
    <img src="https://img.shields.io/badge/Docs-VitePress%20Site-3b82f6?style=flat&logo=vitepress&logoColor=white" alt="Docs"/>
  </a>
  <a href="https://colab.research.google.com/github/Taoger-Xu/nano-vllm-omni/blob/main/notebooks/colab_runner.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/>
  </a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Core%20LOC-~3.0K-10b981?style=flat" alt="Core LOC"/>
  <img src="https://img.shields.io/badge/Tests-28%20passed-22c55e?style=flat" alt="Tests"/>
</p>

面向单卡 **RTX 5090 (32GB) / Colab L4 (24GB) / A100** 的极简、可读、**Agent-Native** 全模态推理引擎。

本项目在核心抽象上 **100% 对齐 [vLLM-Omni](https://github.com/vllm-project/vllm-omni)**，吸收 [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) 的极简实现哲学与 [PithTrain](https://github.com/mlc-ai/pith-train) 的 **Agent-Native** 工程理念——剥离多机分布式与复杂运维样板，用 **~3,000 行全中文注释的纯 Python 代码** 完整跑通真实多模态权重推理与全链路流式加速。

<p align="center">
  <img src="assets/diagrams/nano_omni_agent_native.png" alt="nano-vllm-omni Agent-Native Overview" width="100%">
</p>

---

## 核心特性

- **声明式 Stage DAG（`PipelineConfig`）**：将异构全模态模型拆解为独立的逻辑阶段，零隐式注册表魔法。
- **三类核心 Stage 积木**：
  - `ARStage`：自回归解码阶段，内置 **PagedKVCache**、**BlockManager**（64-bit Prefix Caching + 多模态隔离保护）、**ARScheduler**（Prefill 优先 + Decode 抢占 + 流式阻塞门控）。
  - `GenerationStage`：非自回归单次/分块前向解码阶段（如 Token2Wav 声码器、流式 VAE）。
  - `DiffusionStage`：按去噪步推进的扩散阶段（支持 `timesteps` / `generator` 状态管理、CFG 与视频输出）。
- **控制面与数据面解耦**：
  - `Orchestrator`：下游优先（Downstream-First）主循环编排，优先消化下游数据压低首包延迟；
  - `Connector` + `StageInputProcessor`：支持 **全链路 `Async Chunk` 流式重叠**（`0→1` 与 `1→2`）以及 **`Chunk Ramp (4→8→16) + left_context`** 滑窗切块。
- **真权重实测验证（`Qwen2.5-Omni-3B`）**：支持纯文本、图像（Vision + 3D MRoPE）与多请求混批（`generate_batch`），输出 token 与 24kHz 音频采样点（`245,760`）与 HuggingFace 参考实现 **100% 严格一致**。

---

## 实测性能（`Qwen2.5-Omni-3B`）

| 运行模式 | 硬件 | 文本 Token / 音频采样点 | TTFT | TTFP（首包语音） | E2EL | 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| HuggingFace Baseline | A100 | 46 / 245,760 (10.24s) | — | — | 15.98s | RTF = 1.56 |
| `nano-vllm-omni`（同步） | A100 | 46 / 245,760 | 0.24s | 15.82s | 15.82s | 逐 token & 波形对齐 |
| `nano-vllm-omni`（同步） | Colab L4 | 46 / 245,760 | 0.22s | 23.86s | 23.86s | 基线对比 |
| **`nano-vllm-omni`（全链路流式 `0→1` + `1→2`）** | **Colab L4** | **46 / 245,760** | **0.22s** | **3.00s** | — | **TTFP 提速 7.95×** 🚀 |

---

## 五大类全模态模型支持规划

> 完整架构图、单/多卡优化技术与代码量演进分析请访问在线文档：[全模态 5 大类模型全景 & Agent-Native](https://taoger-xu.github.io/nano-vllm-omni/model_landscape_and_agent_native)。

| 类别 | 架构范式 | Stage 拓扑 | `nano` 单卡代表 | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| **1. 全模态语音/交互** | 多段 AR + 声码器 | `ARStage → ARStage → GenerationStage` | **`Qwen2.5-Omni-3B`** | ✅ 已跑通 |
| **2. 纯图像扩散** | 2D MMDiT + 2D VAE | `DiffusionStage (4D Latents)` | `SD3.5-Medium` / `FLUX` | 📋 规划中 |
| **3. 视频 / 音视频扩散** | 3D MMDiT + 3D VAE | `DiffusionStage (5D Latents)` | **`LingBot-Video-1.3B`** | 🚧 进行中 |
| **4. 统一理解+生成** | Unified AR + Diffusion | `ARStage → DiffusionStage` | `BAGEL` | 📋 规划中 |
| **5. 世界模型与 VLA** | 因果分块扩散 + 相机/动作 | `CausalDiffusionStage ↔ Streaming VAE` | `LingBot-World` | 🚧 模型适配中 |

---

## 快速开始

### 1. 运行纯 CPU 单元测试（无需 GPU，~4 秒完成）

```bash
PYTHONPATH=. pytest -v tests/
```

### 2. 运行 `Qwen2.5-Omni-3B` 真权重全链路流式推理（GPU）

```bash
python examples/run_qwen25_omni.py \
  --model-path /path/to/Qwen2.5-Omni-3B \
  --prompt "你好，请用简短的中文介绍一下你自己。" \
  --stream \
  --output output.wav
```

> 没有本地 GPU？点击顶部 **Open In Colab** 徽章即可在 Colab L4 / A100 上一键运行并在线试听生成的 `.wav` 音频。

### 3. 本地预览文档网站

```bash
npm install
npm run docs:dev
```

---

## 在线文档与架构索引

🌐 **在线文档站**：**[https://taoger-xu.github.io/nano-vllm-omni/](https://taoger-xu.github.io/nano-vllm-omni/)**

- [全模态 5 大类模型全景 & Agent-Native 规划](docs/model_landscape_and_agent_native.md)：覆盖 5 大类模型的双栏高清架构图、单/多卡优化、代码量演进与仿 PithTrain 改造方案。
- [Qwen2.5-Omni-3B 架构拆解与接入指南](docs/Qwen2.5-Omni-3B.md)：3-Stage 架构图、张量维度变化、6 层正交抽象映射与新模型接入 SOP。
- [Stage 抽象与请求生命周期复盘](docs/review.md)：从纯文本 LLM 到 Omni 模型的 4 步拆解与 4 并发请求维度追踪。
- [核心系统架构设计](docs/architecture.md) & [核心接口契约](docs/interfaces.md)：引擎边界、接口签名与显存预算。
- [项目路线图](docs/roadmap.md)：五类模型进度与 LingBot-World 接入路线。
