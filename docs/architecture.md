# nano-vllm-omni 架构设计（Architecture）

## 1. 设计目标与非目标

### 核心目标（保留 `vllm-omni` 的灵魂）
1. **代码极简可读**：核心引擎控制在 ~1,500–2,500 行 Python，便于逐行阅读与二次实验。
2. **完整的 Stage 抽象**：支持在一个统一框架内组合 `AR`、`Generation (Vocoder)` 和 `Diffusion` 三类异构计算范式。
3. **真实的流式流水线**：支持整包同步交接与 `Async Chunk`（边算边传 + Chunk Ramp），能够实测 TTFT / TTFP / RTF / E2EL。
4. **单卡 RTX 5090 友好**：所有目标模型均可在单张 32GB 显存卡上完整运行并留有批处理空间。

### 明确的非目标（刻意砍掉的复杂度）
- 不做多机分布式（RDMA / Mooncake / NIXL / Ray / Master-Headless Coordinator）。
- 不做跨平台硬件适配（仅聚焦 CUDA / Blackwell `sm_120` + PyTorch 原生/SDPA 路径）。
- 不做 LoRA、投机解码、全双工 WebSocket、多副本容错池与复杂 YAML 继承系统。

---

## 2. 系统分层与核心抽象

```mermaid
flowchart TB
    req["用户请求 (Text / Audio / Image)"] --> orch["Orchestrator<br/>请求状态机 · 跨 Stage 路由 · 输出保序"]
    cfg["PipelineConfig<br/>声明式 Stage DAG 拓扑"] -. 驱动 .-> orch

    orch --> s0["Stage 0: ARStage<br/>(Thinker / Talker)<br/>KV Cache + Continuous Batching"]
    s0 -->|"StageInputProcessor<br/>(full / async_chunk)"| conn01["Connector (0→1)<br/>单进程 Queue / 进阶 SHM"]
    conn01 --> s1["Stage 1: ARStage / DiffusionStage<br/>(Talker / DiT)"]
    s1 -->|"StageInputProcessor<br/>(Chunk Ramp + Left Context)"| conn12["Connector (1→2)"]
    conn12 --> s2["Stage 2: GenStage<br/>(Code2Wav / Token2Wav / VAE)"]

    s0 -. 文本流输出 .-> out["OmniOutput (Text / Audio / Image)"]
    s2 -. 媒体流/结果输出 .-> out
```

### 五个核心组件契约

1. **`PipelineConfig` / `StageConfig`（`config.py`）**
   - 纯 dataclass，描述逻辑拓扑：每个 Stage 的 `stage_id`、`model_stage`、`execution_type`（`AR` / `GENERATION` / `DIFFUSION`）、`input_sources`、`final_output`、数据处理器函数以及单卡显存配额。
   - **不耦合模型代码**：同一套模型代码通过切换 `PipelineConfig` 可以只跑 Thinker，也可以跑完整 3-Stage 流水线。

2. **`StagePayload` & `StageOutput`（`payload.py`）**
   - 统一的跨 Stage 数据信封，承载 `token_ids`、`hidden_states`、`embeddings`、`codec_codes`、`audio_waveform`、`image` 以及流式标记（`is_finished`、`chunk_index`）。

3. **`BaseStage` 与三类特化 Stage（`stages/`）**
   - 统一对外接口：`add_request(req_id, payload)`、`step() -> list[StageOutput]`、`has_pending()`、`abort(req_id)`。
   - **`ARStage`**：极简 KV Cache + Continuous Batching；与纯文本 `nano-vllm` 的核心区别在于 `forward()` 可按配置额外输出中间层 `hidden_states` / `embeddings`。
   - **`GenStage`**：无 KV Cache 的静态/分块前向引擎，专门承接声码器（Code2Wav / Token2Wav）或独立解码器。
   - **`DiffusionStage`**：按去噪步推进（`step()` 执行 1 步或若干步去噪），内置简易 CFG Batching 与可扩展的 Step Cache（如 TeaCache）钩子。

4. **`StageInputProcessor`（`models/<model>/processor.py`）**
   - 模型专属的跨 Stage “翻译官”，与引擎主循环完全解耦。
   - 负责：Thinker `hidden_states` + `embeddings` 合并、Talker codec 按 `Chunk Ramp`（如 `[4, 8, 16, 25]`）与左上下文窗口（`left_context`）切分。

5. **`Connector`（`connector.py`）**
   - 统一 `put(edge, req_id, payload)` / `get(edge, req_id)` 接口。
   - **V1（单进程）**：基于内存队列直接传递 GPU Tensor 引用（零拷贝，最易调试和 Profiling）。
   - **V2（可选进阶）**：基于 `multiprocessing` + SharedMemory / CUDA IPC，复现跨进程流水线隔离。

---

## 3. 目标模型与 RTX 5090（32GB）显存预算规划

| 阶段 | 目标模型 | Stage 拓扑 | 权重显存（BF16） | 5090 显存预算分配（32GB） |
| :--- | :--- | :--- | :--- | :--- |
| **M1** | `DummyOmni`（内置合成模型） | `AR → AR → Gen` | < 50 MB | 零下载，CPU/GPU 秒跑单测 |
| **M2** | `Qwen3-TTS-1.7B` | `Talker(AR) → Code2Wav(Gen)` | ~4 GB | Talker 权重+KV ~12GB，Code2Wav ~2GB，余量充足 |
| **M3** | `Qwen2.5-Omni-3B` | `Thinker(AR) → Talker(AR) → Token2Wav(Gen)` | ~7–8 GB | Thinker ~14GB，Talker ~6GB，Token2Wav ~2GB |
| **M4** | 轻量 Diffusion（如 `SD3.5-Medium` / `FLUX.1-schnell` FP8） | `Diffusion` 或 `AR(Prompt 扩写) → Diffusion` | ~6–12 GB | DiT + Text Encoder + VAE ~18GB（可按需 offload） |

### RTX 5090（Blackwell `sm_120`）工程约定
- **PyTorch / CUDA**：使用支持 CUDA 12.8+ 的 PyTorch；Attention 默认走 `F.scaled_dot_product_attention`（自动调度 FlashAttention / cuDNN），避免前期陷入第三方 CUDA 扩展编译问题。
- **单进程优先**：单卡 32GB 下，每个独立 CUDA 进程会额外占用 ~0.5–1GB Context；前期采用单进程 + 按 Stage 划分显存预算 + 多 CUDA Stream，兼顾显存利用率和代码简洁度。
