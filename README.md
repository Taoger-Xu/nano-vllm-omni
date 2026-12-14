# nano-vllm-omni

<p align="center"><img src="assets/logo.png" alt="nano-vllm-omni" width="60%"></p>

<p align="center">
  <a href="https://colab.research.google.com/github/Taoger-Xu/nano-vllm-omni/blob/main/notebooks/colab_runner.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/>
  </a>
</p>

面向单卡 **RTX 5090 (32GB)** 的极简全模态推理引擎学习与实验项目。

本项目参考 [vLLM-Omni](https://github.com/vllm-project/vllm-omni) 的核心思想，剥离生产级多机分布式、多硬件后端和复杂运维层，用清晰、可读、模块化的 Python 代码复现全模态推理引擎的**核心骨架**：

- **声明式 Stage DAG（`PipelineConfig`）**：把异构模型组件拆分为独立的逻辑执行阶段。
- **三类核心 Stage 运行时**：`ARStage`（自回归）、`GenStage`（非 AR 块解码/声码器）、`DiffusionStage`（去噪生成）。
- **控制面与数据面解耦**：`Orchestrator` 负责跨 Stage 编排与保序，`Connector` 负责张量传递与 `Async Chunk` 流式重叠，`StageInputProcessor` 隔离模型专属的跨阶段张量转换。

## 文档索引

- [Qwen2.5-Omni-3B 架构拆解与接入指南（docs/Qwen2.5-Omni-3B.md）](docs/Qwen2.5-Omni-3B.md)：模型整体架构图、单请求张量维度变化、6 层正交抽象映射与 5 步新模型接入指南。
- [核心概念与架构复盘（docs/review.md）](docs/review.md)：从纯文本 LLM 到 Omni 模型的 4 步拆解、Stage 抽象动机、4 并发请求生命周期与维度变化速查。
- [架构设计（docs/architecture.md）](docs/architecture.md)：设计边界、核心抽象、数据流图与 RTX 5090 显存预算规划。
- [核心接口签名（docs/interfaces.md）](docs/interfaces.md)：M0 冻结的 `PipelineConfig`、`StagePayload`、`BaseStage`、PagedAttention `ARStage` 与 `Orchestrator` 接口契约。
- [开发计划（docs/roadmap.md）](docs/roadmap.md)：分阶段里程碑（M0 → M4）、每阶段交付物与验收标准。

## 当前状态

- [x] M0：确定项目目录、架构边界与分阶段开发计划（当前阶段）
- [ ] M1：核心骨架 + Dummy Omni 端到端跑通（同步 & Async Chunk）
- [ ] M2：接入首个真实语音模型（`Qwen3-TTS-1.7B`）+ 流式首包优化
- [ ] M3：接入三阶段全模态模型（`Qwen2.5-Omni-3B`）+ 单卡性能优化
- [ ] M4：接入 `DiffusionStage`，验证 AR + Diffusion 异构全模态流水线
