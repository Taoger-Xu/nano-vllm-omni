# Qwen2.5-Omni-3B 接入实战

[通用框架能力](./Qwen2.5-Omni-3B)介绍了单请求的张量变化。这里按 `nano_vllm_omni/models/qwen2_5_omni/` 的文件组织，说明如何把三个 Stage 装配为 `Qwen25OmniEngine`。

```mermaid
flowchart TB
    E["Qwen25OmniEngine"] --> O["Orchestrator"]
    P["build_qwen25_omni_pipeline_config"] --> O
    O --> T["Thinker · ARStage"]
    T -->|"Qwen25Thinker2TalkerProcessor"| A["Talker · ARStage"]
    A -->|"Qwen25Talker2Token2WavProcessor"| V["Token2Wav · GenStage"]
    T --> X["Text"]
    V --> Y["Audio"]
    style T fill:#dbeafe,color:#111
    style A fill:#ede9fe,color:#111
    style V fill:#dcfce7,color:#111
```

## 一、接入三个 Stage

### Step 1：声明逻辑拓扑（`pipeline.py`）
编写 `build_qwen25_omni_pipeline_config()`，按计算范式切分 Stage：
- 自回归文本/音频码本预测 → `StageExecutionType.AR`
- 声码器 / 非自回归解码器 → `StageExecutionType.GENERATION`
- 图像/视频去噪生成 → `StageExecutionType.DIFFUSION`
- 明确每个 Stage 的 `input_sources`、`final_output`、`final_output_type`、`default_sampling_params`（特别是 `stop_token_ids`）。

### Step 2：实现模型解码后端（`paged_backend.py`）
继承 `BasePagedDecoderBackend`（用于所有 `ARStage`），只需实现 4 个钩子：
1. **`embed_inputs(seqs, is_prefill)`**：查词嵌入，并在 Prefill 阶段将视觉/音频 Encoder 特征原地覆写进占位符；Decode 阶段处理双轨相加或自定义输入投影。
2. **`forward_layers(hidden_states, positions, seqs, is_prefill, kv_cache, slot_mapping)`**：逐层调用模型权重的 `q/k/v_proj` + RoPE，然后**统一通过 `kv_cache.write_kv()` 和 `kv_cache.paged_attention()` 执行注意力**。
3. **`compute_logits(last_hidden_states)`**：调用 `lm_head` 或 `codec_head`。
4. **`build_aux_outputs(...)`**：若下游需要隐藏状态/词向量，按 `seq_q_lens` 切分并返回 `{"hidden": ..., "embed": ...}`。

### Step 3：实现跨 Stage 翻译器（`processor.py`）
为每条存在格式差异的边 `(src_stage, dst_stage)` 继承 `BaseStageInputProcessor`：
- **AR → AR 边**：封装维度投影、起跑符拼接（如 `codec_bos`）以及 `async_chunk=True` 下的增量 `trailing_text_chunk` 推送；
- **AR → Gen（声码器）边**：先洗掉控制符，再直接组合复用通用组件 `TokenChunkRampProcessor(chunk_ramp=..., left_context=...)`；
- 务必实现 `cleanup(req_id)` 释放请求级缓存。

### Step 4：组装引擎入口（`engine.py`）
1. 加载权重并按需设置模块精度（如 `ARStage` 用 `bfloat16`，声码器 ODE 保持 `float32`）；
2. 为每个 `ARStage` 创建独立的 `PagedKVCache` 与 `ARModelRunner`（纯文本/多模态入口 Stage 开启 `enable_prefix_caching=True`，连续向量驱动的 Talker 关闭前缀缓存）；
3. 用 `GenStage(decode_fn=...)` 或 `DiffusionStage(prepare_fn, denoise_step_fn, decode_fn)` 封装非 AR 组件；
4. 将 `stages`、`processors` 和 `PipelineConfig` 交给 `Orchestrator`，对外暴露 `generate()` / `generate_batch()`。

### Step 5：三层验证清单
1. **数学等价性单测**：用迷你同构网络验证 `PagedBackend + PagedKVCache` 与稠密前向误差 `< 1e-5`，以及请求结束/中止后 `free_block_ids` 100% 归还；
2. **HF Reference 精度对齐**：固定随机种子对比文本 token 和音频总采样点数；
3. **端到端性能对照**：实测同步模式 vs 全链路 `--async-chunk` 模式的 `TTFT`、`TTFP`、`E2EL`、`RTF` 与混合并发 `generate_batch`。

---

## 二、实测基线 {#benchmarks}

| 硬件与模式 | 任务类型 | 文本 / 音频对齐 | TTFT | TTFP（首包音频） | E2EL | 备注 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **A100 · HF Reference** | 单条纯文 | 46 tok / 10.24s (`245,760`) | - | ~15.98s | 15.98s | 原版同步基线 |
| **A100 · nano 同步** | 单条纯文 | 逐字一致 / `245,760` | 0.24s | 15.82s | 15.82s | PagedAttention 对齐 |
| **Colab L4 · nano 同步** | 单条纯文 | 逐字一致 / `245,760` | 0.35s | 23.86s | 23.86s | L4 22.5GB |
| **Colab L4 · 全链路流式** | 单条纯文 | 逐字一致 / `245,760` | 0.22s | **3.00s** | 31.24s | **TTFP 压缩 7.95 倍** |
| **Colab A100 · 全链路流式** | 2 并发混合（图文+纯文） | 蓝底红圆识别准确 / 6.00s | **0.12s** | **2.85s** | 33.00s | `chunk_ramp=(4,8,16,50)`，KV 块 `128/128` 零泄漏 |
