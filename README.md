# nano-vllm-omni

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
</p>

**nano-vllm-omni** 是一个面向单机推理的极简全模态框架。它保留 [vLLM-Omni](https://github.com/vllm-project/vllm-omni) 的阶段编排、数据传输和输入转换等核心抽象，让开发者和 AI Agent 能从一次 Python 调用追踪到每个阶段的模型计算。

**今天可以运行**　单卡 Qwen2.5-Omni-3B 真权重推理。输入文本或图片，通过下方命令行示例获取文本和语音，支持批量生成与流式读取。

**下一步**　支持在线请求动态加入、独立取消，以及单机双卡阶段并行。长期目标是把通用核心控制在约 5,000 行 Python，模型实现、测试和示例单独统计。

## 一条请求如何生成文字和语音？

图中使用开发版统一入口展示三个阶段的数据流。

```mermaid
flowchart TB
    R["Qwen25OmniRequest · 文本或图片"] --> O["Omni.generate / stream"]
    O --> P["Pipeline.prepare_request"]
    P --> C["Orchestrator · 推进各阶段"]
    C --> T["Thinker · ARStage"]
    T --> X["文本"]
    T -->|"文本 Token 与隐藏状态"| A["Talker · ARStage"]
    A -->|"音频码分块"| V["Token2Wav · GenStage"]
    V --> Y["语音"]
    style O fill:#e8edfa,color:#24385d
    style C fill:#e4f3ed,color:#205440
    style V fill:#fff1d6,color:#795313
```

`Connector` 传递阶段间的数据，`StageInputProcessor` 将上游输出转换成下游输入。开启 `--async-chunk` 后，下游可以提前消费已生成的块。此时仍由同步入口驱动推理，在线多用户调度由规划中的 `AsyncOmni` 负责。

## 六类模型如何复用框架？

| 模型类别 | 代表模型 | 核心计算 | 当前进度 |
|---|---|---|---|
| 全模态语音交互 | Qwen2.5-Omni-3B | 文本生成 → 音频码生成 → 波形解码 | 单卡真权重验证 |
| 图像扩散 | FLUX.2-klein-4B | 图像潜变量逐步去噪 | 规划中 |
| 视频与音视频扩散 | LingBot-Video | 时空潜变量逐步去噪 | 模型适配中 |
| 统一理解与生成 | BAGEL | 自回归理解 → 扩散生成 | 规划中 |
| AR-Diffusion 与世界模型 | LingBot-World | 块间自回归、块内去噪 | 模型适配中 |
| 视觉语言动作（VLA） | π0.5 | 观测与指令 → 动作序列 | 规划中 |

[查看六类模型结构图与 Agent-Native 设计](https://taoger-xu.github.io/nano-vllm-omni/model_landscape_and_agent_native.html) · [查看开发路线图](docs/roadmap.md)

## 如何定位和扩展代码？

- **追踪一次调用**　从 [Qwen 示例](examples/run_qwen25_omni.py) 追踪到 [Orchestrator](nano_vllm_omni/orchestrator.py)，查看 `submit()`、`step()` 和 `abort()`。
- **接入模型**　按 [用户接口设计](docs/architecture.md) 中的 `OmniPipeline` 协议 显式装配阶段。参考 [Qwen Pipeline](nano_vllm_omni/models/qwen2_5_omni/pipeline.py) 实现输入转换和结果聚合，无需模型注册表。
- **验证改动**　先跑 CPU 迷你权重测试和 [AST 分层检查](tests/test_import_layers.py)，再用 GPU 真权重核对输出与性能。工程约定见 [AGENTS.md](AGENTS.md)。

## 快速开始

### 1. 运行纯 CPU 单元测试（无需 GPU，~4 秒完成）

```bash
PYTHONPATH=. pytest -v tests/
```

### 2. 运行 `Qwen2.5-Omni-3B` 真权重全链路流式推理（GPU）

```bash
PYTHONPATH=. python examples/run_qwen25_omni.py \
  --model-path /path/to/Qwen2.5-Omni-3B \
  --prompt "你好，请用简短的中文介绍一下你自己。" \
  --async-chunk \
  --output-wav output.wav
```

**开发版 Python 接口**　以下示例依赖尚未合入主分支的统一入口。主分支请使用上方命令行示例。开发版使用显式装配的 `Omni`。整批生成用 `omni.generate_batch(requests)`，逐块读取用 `omni.stream(request)`。

```python
from nano_vllm_omni import Omni
from nano_vllm_omni.models.qwen2_5_omni import Qwen25OmniPipeline, Qwen25OmniRequest

pipeline = Qwen25OmniPipeline.from_pretrained("/path/to/Qwen2.5-Omni-3B", async_chunk=True)
omni = Omni(pipeline)
result = omni.generate(Qwen25OmniRequest(prompt="介绍一下杭州", speaker="Chelsie"))
print(result.text, result.audio.shape, result.sample_rate)
```

> 没有本地 GPU？点击顶部 **Open In Colab** 徽章即可在 Colab L4 / A100 上一键运行并在线试听生成的 `.wav` 音频。

### 3. 本地预览文档网站

```bash
npm install
npm run docs:dev
```

---

## 实测性能（`Qwen2.5-Omni-3B`）

以下是固定样例的历史测量。Colab L4 上，分块传输让首包语音从 23.86 秒提前到 3.00 秒。表中的 7.95 倍只衡量首包延迟，流式整段耗时未记录。

| 运行模式 | 硬件 | 文本 Token / 音频采样点 | TTFT | TTFP（首包语音） | E2EL | 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| HuggingFace Baseline | A100 | 46 / 245,760 (10.24s) | — | — | 15.98s | RTF = 1.56 |
| `nano-vllm-omni`（同步） | A100 | 46 / 245,760 | 0.24s | 15.82s | 15.82s | 逐 token & 波形对齐 |
| `nano-vllm-omni`（同步） | Colab L4 | 46 / 245,760 | 0.22s | 23.86s | 23.86s | 基线对比 |
| **`nano-vllm-omni`（全链路流式 `0→1` + `1→2`）** | **Colab L4** | **46 / 245,760** | **0.22s** | **3.00s** | — | **TTFP 提速 7.95×** 🚀 |

---

## 深入阅读

- [用户接口设计](docs/architecture.md) · [请求生命周期](docs/review.md)
- [Qwen2.5-Omni-3B 接入实战](docs/Qwen2.5-Omni-3B-practice.md) · [文档首页](https://taoger-xu.github.io/nano-vllm-omni/)

项目借鉴 [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) 的极简实现和 [PithTrain](https://github.com/mlc-ai/pith-train) 的 Agent-Native 工程实践。
