# nano-vllm-omni 开发计划（Roadmap）

本项目采用**小步快跑、每阶段可独立验证**的推进方式。每个 Milestone 完成后都必须有可运行的示例脚本和自动化测试，再进入下一阶段。

---

## Milestone 0：项目初始化与设计对齐（当前阶段）

- **目标**：明确架构边界、核心接口契约与开发路线，避免过度设计。
- **交付物**：
  - `README.md`
  - `docs/architecture.md`
  - `docs/roadmap.md`
- **退出条件**：确认核心抽象、目标模型顺序与单进程优先策略。

---

## Milestone 1：极简核心骨架 + `DummyOmni` 端到端闭环

- **目标**：不依赖任何大模型权重下载，先把整套 Stage 抽象、`Orchestrator`、`Connector` 和 `Async Chunk` 跑通并写好单测。
- **计划文件**：
  - `pyproject.toml`
  - `nano_vllm_omni/config.py`（`StageExecutionType`, `StageConfig`, `PipelineConfig`）
  - `nano_vllm_omni/payload.py`（`StagePayload`, `StageOutput`）
  - `nano_vllm_omni/connector.py`（`BaseConnector`, `InProcessQueueConnector`）
  - `nano_vllm_omni/orchestrator.py`（同步全量模式 + `async_chunk` 流式模式）
  - `nano_vllm_omni/stages/base.py`, `ar_stage.py`, `gen_stage.py`
  - `nano_vllm_omni/models/dummy_omni/`（3-Stage 玩具模型：Thinker → Talker → Code2Wav + Chunk Ramp 处理器）
  - `examples/run_dummy_omni.py`
  - `tests/test_pipeline.py`
- **验收标准**：
  - `pytest` 全通过：覆盖同步交接、`async_chunk` 边算边传、Chunk Ramp 窗口递增、多请求并发调度。
  - `python examples/run_dummy_omni.py` 能打印出每个 Stage 的逐步推进时间线，直观看到流式重叠效果。

---

## Milestone 2：首个真实语音模型（`Qwen3-TTS-1.7B`）+ 流式首包优化

- **目标**：把框架接到真实权重上，打通 `Talker (AR) → Code2Wav (Gen)`，并实现可量化的首包延迟（TTFP）优化。
- **关键任务**：
  1. 编写参考脚本：先用 HuggingFace `transformers` 跑通 `Qwen3-TTS-1.7B` 生成基准 `.wav` 作为对齐标尺。
  2. 实现 `nano_vllm_omni/models/qwen3_tts/`：`pipeline.py`、`model.py`（按 `model_stage` 加载 Talker / Code2Wav）、`processor.py`（`talker2code2wav` 同步与流式分块）。
  3. 完善 `ARStage` 的真实 KV Cache（Paged/Block KV 或预分配静态 KV 池）与采样逻辑。
  4. 开启 `Async Chunk` + `Chunk Ramp`（如 `[4, 8, 16, 25]` + `left_context`），对比同步模式与流式模式的 **TTFP / E2EL / RTF**。
- **验收标准**：
  - 生成音频可听且与 HF reference 一致；
  - 流式模式 TTFP 显著低于整句同步模式，给出 5090 实测 Benchmark 数据表。

---

## Milestone 3：三阶段全模态（`Qwen2.5-Omni-3B`）+ 单卡深度优化

- **目标**：扩展到完整 `Thinker (AR + 视觉/音频编码) → Talker (AR) → Token2Wav (Gen)` 三阶段，攻克多模态输入和跨 Stage 隐藏状态传递。
- **关键任务**：
  1. 实现 `nano_vllm_omni/models/qwen2_5_omni/`：支持文本 + 图像/音频输入，双路最终输出（流式文本 + 流式音频）。
  2. 复刻关键单机优化：
     - Thinker → Talker 侧 `hidden_states` 与 `embeddings` 合并（减少搬运量）；
     - `ARStage` Continuous Batching（支持多并发请求）；
     - Decode 阶段 CUDA Graph 捕获与重放；
     - 可选：Thinker Prefix Caching。
- **验收标准**：
  - 5090 上单卡稳定支持图文/语音输入并同步输出文本与语音；
  - 记录开启 Continuous Batching / CUDA Graph / Async Chunk 前后的吞吐与延迟对比。

---

## Milestone 4：异构扩展——接入 `DiffusionStage`

- **目标**：证明同一套 `PipelineConfig` + `Orchestrator` 不仅能跑 AR/Vocoder，也能无缝驱动 Diffusion 范式。
- **关键任务**：
  1. 实现 `nano_vllm_omni/stages/diffusion_stage.py`（支持 step-wise 去噪循环、CFG Batching、可扩展 Step Cache 钩子）。
  2. 接入一个轻量文生图模型（如 `SD3.5-Medium` / `FLUX.1-schnell` FP8），先跑通单 Stage 文生图。
  3. 组合一条 2-Stage 异构流水线：`ARStage (Prompt 扩写) → DiffusionStage (生图)`。
- **验收标准**：
  - 两种流水线均通过同一 `Orchestrator` 驱动，成功出图；
  - 可选补充：100 行 FastAPI 服务（`server.py`）与多进程 SHM/CUDA IPC Connector 实验分支。

---

## 已拍板的技术选型（M0 决策记录）

1. **首个真实目标模型**：直接对准 **`Qwen2.5-Omni-3B`**（3-Stage 完整多模态：`Thinker [AR] → Talker [AR] → Token2Wav [Gen]`）。
2. **ARStage KV Cache 方案**：直接采用与 `/home/xujintao/intro/nano-vllm` 一致的 **Block-based PagedAttention**（`BlockManager` + `ARScheduler` + `OmniSequence`）。
3. **调度主循环策略**：单进程内采用**下游优先（reverse stage order）单步轮询**，优先清空下游声码器与 Talker 队列以压低首包音频延迟（TTFP）。
4. **详细接口契约**：见 [docs/interfaces.md](interfaces.md)。
