<p align="center">
  <img src="assets/logo.png" alt="nano-vllm-omni" width="60%">
</p>
<h1 align="center">nano-vllm-omni</h1>
<p align="center"><b>从零读懂全模态推理框架</b></p>
<p align="center">nano-vllm-omni 是一个保留 vLLM-Omni 核心架构抽象，面向多模态、多阶段、异步调度与双卡并行设计的极简 Agent-Native 全模态推理框架。</p>
<p align="center">
  <a href="https://taoger-xu.github.io/nano-vllm-omni/">在线阅读</a> ·
  <a href="#cpu">CPU 实验</a> ·
  <a href="#gpu">GPU 实战</a> ·
  <a href="docs/roadmap.md">路线图</a>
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

## 🎯 项目简介

用户问“介绍一下杭州”。模型已经返回了第一段文字，为什么还听不到声音？如果让声码器提前处理一小段音频码，首包能快多少，整段语音又要生成多久？

**nano-vllm-omni** 从这个问题出发，用一个可以运行的单机全模态推理框架，串起模型结构、Python 用户接口、推理调度和真实模型接入。你可以在 CPU 上逐步执行调度循环，也可以在单张 GPU 上运行 Qwen2.5-Omni-3B，观察文字和声音如何先后到达。

框架保留 [vLLM-Omni](https://github.com/vllm-project/vllm-omni) 的 Stage、Orchestrator、Connector 和阶段输入转换等核心抽象。模型通过 Python 类型显式装配，开发者和 AI Agent 可以从调用入口追到计算代码，再用对应测试验证修改。

> **当前进度**　同步单请求、批量生成、流式文字与音频已接入。`AsyncOmni` 已通过 CPU 测试和 [L4 真权重验证](docs/user-interface-async.md#l4)，覆盖并发、流式与取消，单机双卡阶段并行是后续目标。通用核心的长期预算约为 5,000 行 Python，模型适配、测试和示例单独统计。

## 🧭 从哪里开始？

| 你的目标 | 第一步 | 可以验证的结果 |
|---|---|---|
| 在本机读懂推理循环 | [CPU 快速开始](#cpu) → [两阶段实验](docs/framework-orchestrator.md) | 第一次调度返回空列表，第二次才收到事件 |
| 运行真实模型 | [GPU 快速开始](#gpu) → [Qwen 接入实战](docs/Qwen2.5-Omni-3B-practice.md) | 获得文字回答和一个 WAV 文件 |
| 从源码理解框架 | [同步生成器](docs/user-interface-sync.md) → [框架总览](docs/framework-overview.md) → [编排](docs/framework-orchestrator.md) → [模型执行](docs/framework-runner.md) | 解释一次取值为什么可能触发多轮计算 |
| 接入或扩展模型 | [接口契约](docs/architecture.md) → [模型适配代码](nano_vllm_omni/models/) → [分层检查](tests/test_import_layers.py) | 让模型专属的输入和输出复用统一入口 |

**阅读基础**　熟悉 Python 的类、列表和字典即可开始。阅读模型计算时建议了解 PyTorch 张量、Attention 和自回归生成。第一部分介绍模型差异，第二部分补充生成器与异步调用，第三部分的实验无需下载权重。

## 📖 课程目录

每一部分围绕一个问题展开。章节链接打开讲解，最后一列可直接进入实现或验证代码。

### 一、全景与核心抽象

| 章节 | 核心问题 | 源码与实验 |
|---|---|---|
| [01 · 六类模型全景与 Agent-Native](docs/model_landscape_and_agent_native.md) | 从语音到视频和动作预测，需要保留哪些模型差异？ | [模型目录](nano_vllm_omni/models/) |
| [02 · 一套 Stage 抽象如何支持六类模型](docs/review.md) | 怎样把异构计算组织成一条请求路径？ | [阶段抽象测试](tests/test_stage_abstraction.py) |
| [03 · 核心接口契约](docs/interfaces.md) | 配置、载荷和执行接口怎样分工？ | [配置](nano_vllm_omni/config.py) · [载荷](nano_vllm_omni/payload.py) |

### 二、用户接口设计

| 章节 | 核心问题 | 源码与实验 |
|---|---|---|
| [01 · 使用示例与核心抽象](docs/user-interface.md) | 换一个模型，哪些用户代码可以复用？ | [运行示例](examples/run_qwen25_omni.py) |
| [02 · Omni 与同步推理](docs/user-interface-sync.md) | `next()`、`step()` 和 `yield` 如何协作？ | [同步入口](nano_vllm_omni/entrypoints/omni.py) · [测试](tests/test_omni_pipeline.py) |
| [03 · AsyncOmni 与异步推理](docs/user-interface-async.md) | 用户如何独立加入、接收结果和取消？ | [异步入口](nano_vllm_omni/entrypoints/async_omni.py) · [CPU 测试](tests/test_async_omni.py) |
| [04 · Pipeline 契约与内部实现](docs/architecture.md) | Protocol 怎样关联模型与请求、结果类型？ | [Pipeline 协议](nano_vllm_omni/pipeline.py) |

### 三、推理框架层设计

第 1～10 章沿源码追踪推理与异步调度。第 11～12 章讨论物理执行与双卡并行设计。

| 章节 | 核心问题 | 源码与实验 |
|---|---|---|
| [01 · 多阶段推理系统的抽象：Stage 与 Orchestrator](docs/framework-overview.md) | Stage 如何统一计算，Orchestrator 如何协调阶段？ | [stages/base.py](nano_vllm_omni/stages/base.py) · [orchestrator.py](nano_vllm_omni/orchestrator.py) |
| [02 · Pipeline 与 StageConfig](docs/framework-pipeline.md) | 谁定义阶段依赖，谁装配实例？ | [config.py](nano_vllm_omni/config.py) · [models/qwen2_5_omni/pipeline.py](nano_vllm_omni/models/qwen2_5_omni/pipeline.py) |
| [03 · 数据契约与请求生命周期](docs/framework-contracts.md) | 文字结束后为什么还要等待音频？ | [payload.py](nano_vllm_omni/payload.py) · [pipeline.py](nano_vllm_omni/pipeline.py) |
| [04 · Stage 的统一执行抽象](docs/framework-execution.md) | 三种计算范式如何共用 step()？ | [stages/base.py](nano_vllm_omni/stages/base.py) · [stages/gen_stage.py](nano_vllm_omni/stages/gen_stage.py) |
| [05 · Orchestrator 与多阶段编排](docs/framework-orchestrator.md) | 一轮没有输出，为什么还要继续运行？ | [orchestrator.py](nano_vllm_omni/orchestrator.py) · [tests/test_stage_abstraction.py](tests/test_stage_abstraction.py) |
| [06 · Connector 与 StageInputProcessor](docs/framework-transfer.md) | 如何把七个音频码分成三块并保留左上下文？ | [processor.py](nano_vllm_omni/processor.py) · [connector.py](nano_vllm_omni/connector.py) |
| [07 · Scheduler 与连续批处理](docs/framework-scheduler.md) | 新请求如何加入下一轮计算？ | [stages/ar/scheduler.py](nano_vllm_omni/stages/ar/scheduler.py) · [tests/test_ar_stage.py](tests/test_ar_stage.py) |
| [08 · ModelRunner 与模型执行](docs/framework-runner.md) | 一批变长序列如何得到各自的下一个 Token？ | [stages/ar/model_runner.py](nano_vllm_omni/stages/ar/model_runner.py) · [stages/ar/ar_stage.py](nano_vllm_omni/stages/ar/ar_stage.py) |
| [09 · KV Cache 与显存管理](docs/framework-kv-cache.md) | 900 MiB 能容纳多少个 KV 块？ | [stages/ar/kv_cache.py](nano_vllm_omni/stages/ar/kv_cache.py) · [stages/ar/block_manager.py](nano_vllm_omni/stages/ar/block_manager.py) |
| [10 · Engine Loop 与异步运行时](docs/framework-runtime.md) | 用户暂停读取时谁继续推进推理？ | [engine_loop.py](nano_vllm_omni/engine_loop.py) · [orchestrator.py](nano_vllm_omni/orchestrator.py) |
| [11 · StageWorker 与物理执行（设计）](docs/framework-worker.md) | 阶段逻辑和设备资源怎样分工？ | [stages/base.py](nano_vllm_omni/stages/base.py) · [stages/ar/ar_stage.py](nano_vllm_omni/stages/ar/ar_stage.py) |
| [12 · 双卡流水线并行（设计）](docs/framework-parallel.md) | 如何验证两张 GPU 的计算真的重叠？ | [connector.py](nano_vllm_omni/connector.py) · [orchestrator.py](nano_vllm_omni/orchestrator.py) |

### 四、模型接入实战

| 模型 | 阅读顺序 | 验证入口与进度 |
|---|---|---|
| Qwen2.5-Omni-3B | [通用框架能力](docs/Qwen2.5-Omni-3B.md) → [接入实战](docs/Qwen2.5-Omni-3B-practice.md) | [Pipeline](nano_vllm_omni/models/qwen2_5_omni/pipeline.py) · [参考推理](examples/hf_qwen25_omni_ref.py) |
| LingBot-World 2.0 | [模型架构](docs/LingBot-World-model.md) → [推理框架设计](docs/LingBot-World.md) → [接入实战](docs/LingBot-World-practice.md) → [高级特性](docs/LingBot-World-advanced.md) | [因果扩散阶段测试](tests/test_causal_diffusion_stage.py) · 模型适配中 |
| Vidu-S3 | [模型架构](docs/Vidu-S3/model.md) | 架构研究 |

### 五、开发与规划

| 章节 | 适合什么时候看 | 相关文件 |
|---|---|---|
| [文档开发规范](docs/documentation-guide.md) | 编写新模型的架构、设计与实战文章 | [工程约定](AGENTS.md) |
| [项目路线图](docs/roadmap.md) | 核对接入进度与后续工作 | [测试目录](tests/) |

## 🚀 快速开始

<a id="cpu"></a>

### 1. 在 CPU 上跑通第一条请求

需要 Python 3.10 或更高版本。建议在独立环境中安装项目及测试依赖。

```bash
git clone https://github.com/Taoger-Xu/nano-vllm-omni.git
cd nano-vllm-omni
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_omni_pipeline.py tests/test_stage_abstraction.py
```

先看 [EchoPipeline](tests/test_omni_pipeline.py)，它把字符编码交给轻量阶段，能验证单请求、批量顺序和提前关闭。然后运行 [第 5 章的两阶段实验](docs/framework-orchestrator.md)，观察 Connector 里有数据时 `has_pending()` 为什么仍然为真。完整回归使用 `python -m pytest -q tests/`。

<a id="gpu"></a>

### 2. 在单张 GPU 上生成文字和语音

先准备支持 CUDA 的 PyTorch 环境与 Qwen2.5-Omni-3B 权重。下面的依赖参考 [Colab Notebook](notebooks/colab_runner.ipynb)，请将示例中的目录替换为实际权重路径。

```bash
python -m pip install "transformers>=4.56" accelerate numpy pillow soundfile librosa huggingface_hub
python examples/run_qwen25_omni.py \
  --model-path /path/to/Qwen2.5-Omni-3B \
  --prompt "介绍一下杭州" \
  --async-chunk \
  --output-wav output.wav
```

程序打印回答和时间指标，并生成 `output.wav`。如需对照首包延迟，可使用相同输入再运行一次，去掉 `--async-chunk`，并将输出文件改为 `baseline.wav`。

**Python 接口**　原 `Qwen25OmniEngine` 已移除，请使用显式装配的 `Omni`。整批生成用 `omni.generate_batch(requests)`，逐块读取用 `omni.stream(request)`。

```python
from nano_vllm_omni import Omni
from nano_vllm_omni.models.qwen2_5_omni import Qwen25OmniPipeline, Qwen25OmniRequest

pipeline = Qwen25OmniPipeline.from_pretrained("/path/to/Qwen2.5-Omni-3B", async_chunk=True)
omni = Omni(pipeline)
result = omni.generate(Qwen25OmniRequest(prompt="介绍一下杭州", speaker="Chelsie"))
print(result.text, result.audio.shape, result.sample_rate)
```

### 3. 本地阅读和构建文档

```bash
npm install
npm run docs:dev
```

提交文档前运行 `npm run docs:build`，检查页面能否生成。

## 一条请求如何生成文字和语音？

图中使用统一入口展示三个阶段的数据流。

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

`Connector` 传递阶段间的数据，`StageInputProcessor` 将上游输出转换成下游输入。开启 `--async-chunk` 后，下游可以提前消费已生成的块。此时仍由同步入口驱动推理，在线多用户调度由 `AsyncOmni` 负责。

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

## 实测性能（`Qwen2.5-Omni-3B`）

以下是固定样例的历史测量。Colab L4 上，分块传输让首包语音从 23.86 秒提前到 3.00 秒。表中的 7.95 倍只衡量首包延迟，整段耗时由 23.86 秒增加至 31.24 秒。数据见 [实测基线](docs/Qwen2.5-Omni-3B-practice.md#benchmarks)。

| 运行模式 | 硬件 | 文本 Token / 音频采样点 | TTFT | TTFP（首包语音） | E2EL | 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| HuggingFace Baseline | A100 | 46 / 245,760 (10.24s) | — | — | 15.98s | RTF = 1.56 |
| `nano-vllm-omni`（整段传输） | A100 | 46 / 245,760 | 0.24s | 15.82s | 15.82s | 逐 token & 波形对齐 |
| `nano-vllm-omni`（整段传输） | Colab L4 | 46 / 245,760 | 0.35s | 23.86s | 23.86s | 基线对比 |
| **`nano-vllm-omni`（全链路流式 `0→1` + `1→2`）** | **Colab L4** | **46 / 245,760** | **0.22s** | **3.00s** | 31.24s | **TTFP 提速 7.95×** 🚀 |

---

## 🗂️ 项目结构

```text
nano_vllm_omni/
├── entrypoints/       用户如何发起推理
├── pipeline.py        模型提供哪些输入输出转换能力
├── orchestrator.py    何时推进各阶段
├── connector.py       阶段间数据在哪里等待
├── processor.py       如何把上游输出转换成下游输入
├── payload.py         请求与事件携带哪些数据
├── stages/            自回归、分块解码、扩散与因果扩散
└── models/            具体模型的装配与适配
examples/              实际调用与参考实现
tests/                 CPU 测试与架构约束
docs/                  VitePress 教程
```

## ❓ 常见问题

**没有 GPU 可以学到哪一步？** 前三部分的生成器、编排、分块和缓存容量实验都可以在 CPU 上完成。推理延迟与音频质量需要真权重和相应硬件验证。

**`--async-chunk` 等于异步服务吗？** 它控制相邻阶段何时交换数据。`Omni.stream()` 决定应用何时得到事件。`AsyncOmni` 管理多个请求的独立提交、取消和交付。

**如何判断模型是否已经可以直接运行？** 先看六类模型的进度表，再看是否有对应的加载示例和真权重验证。单个算子或 Stage 的测试通过只说明该部分已验证。

## 🤝 参与贡献

- **追踪一次调用**　从 [Qwen 示例](examples/run_qwen25_omni.py) 追踪到 [Orchestrator](nano_vllm_omni/orchestrator.py)，查看 `submit()`、`step()` 和 `abort()`。
- **接入模型**　按 [用户接口设计](docs/architecture.md) 中的 `OmniPipeline` 协议显式装配阶段。参考 [Qwen Pipeline](nano_vllm_omni/models/qwen2_5_omni/pipeline.py) 实现输入转换和结果聚合，无需模型注册表。
- **验证改动**　先跑 CPU 迷你权重测试和 [AST 分层检查](tests/test_import_layers.py)，再用 GPU 真权重核对输出与性能。工程约定见 [AGENTS.md](AGENTS.md)。

讨论问题时，可以在 [Issues](https://github.com/Taoger-Xu/nano-vllm-omni/issues) 附上最小复现命令、输入、预期结果和实际结果。涉及性能时，请同时注明 GPU、精度与生成长度。

## 致谢

框架设计借鉴 [vLLM-Omni](https://github.com/vllm-project/vllm-omni)，极简实现参考 [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)，Agent-Native 工程实践参考 [PithTrain](https://github.com/mlc-ai/pith-train)。README 的课程目录和学习路径参考 [Datawhale · zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang)。
