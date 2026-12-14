# Qwen2.5-Omni-3B 架构拆解与 Omni 模型接入指南

本文档以 **Qwen2.5-Omni-3B** 为实战案例，完整梳理：
1. Qwen2.5-Omni-3B 的整体架构与单个请求的张量维度变化；
2. `nano-vllm-omni` 如何用 6 层正交抽象解耦全模态推理复杂性；
3. 如何照这套抽象，按 **5 步标准流程** 接入任意新的 Omni 模型。

---

## 一、Qwen2.5-Omni-3B 整体架构与单请求维度变化

以 1 条真实“蓝底红圆看图说话”请求为例（对应 Colab A100 实测）：
- **输入**：1 张 `224×224×3` 图片（ViT 编码出 `16` 个视觉 token）+ 文本模板，总 Prompt 长 **`P = 80`**；
- **输出**：Thinker 生成 **`T = 23`** 个文本 token，Talker 生成 **`C = 300`** 个有效音频 codec token，Token2Wav 上采样（×480）产出 **`144,000`** 采样点（**`6.00s`**, 24kHz）。

```mermaid
flowchart TB
    subgraph IN["1. 多模态输入与融合 (Prefill 入口)"]
        img["图像 224×224×3<br/>→ ViT Encoder → [16, 2048]"]
        txt["Prompt token_ids [80]<br/>→ embed_tokens → [80, 2048]"]
        fuse["原地覆写 image_pad 位置<br/>fused_embeds: [80, 2048]"]
        img --> fuse
        txt --> fuse
    end

    subgraph S0["2. Stage 0: Thinker (3B 大脑 · ARStage)"]
        t_tf["36 层 Transformer (Q=16, KV=2, D=128)<br/>独立 PagedKVCache (9MB/block, Prefix Cache 开)"]
        t_head["lm_head (2048 → 151936)<br/>Prefill 取末行 [1,2048] · Decode 每步 [1,2048]"]
        t_out["流式输出文本 (23 tokens)"]
        fuse --> t_tf --> t_head --> t_out
    end

    subgraph P01["3. 边 (0→1) 翻译器: Qwen25Thinker2TalkerProcessor"]
        proj_pre["prefill_hidden [80, 2048]<br/>→ Linear(2048→896) → [80, 896]<br/>⊕ codec_bos [1, 896] = inputs_embeds [81, 896]"]
        proj_dec["每步 decode_hidden [1, 2048]<br/>→ Linear(2048→896) → trailing_text_chunk [1, 896]<br/>(结束时追加 tts_eos [1, 896])"]
    end

    t_tf -->|"Prefill 完立刻发车"| proj_pre
    t_tf -->|"Decode 每出 1 字实时推送"| proj_dec

    subgraph S1["4. Stage 1: Talker (0.5B 声带控制器 · ARStage)"]
        k_add["双轨融合 (Decode 第 t 步):<br/>proj(embed(c_t-1)) [1,896] + trailing[t] [1,896]<br/>(24 行用完后加 tts_pad [1,896])"]
        k_tf["24 层 Transformer (Q=14, KV=2, D=64)<br/>独立 PagedKVCache (3MB/block, Prefix Cache 关)"]
        k_head["codec_head (896 → 8448)<br/>逐 step 采样音频码本 c_t (遇 8294 停止)"]
        proj_pre -->|"add_request"| k_tf
        proj_dec -->|"update_request 追加提词器"| k_add
        k_add --> k_tf --> k_head
    end

    subgraph P12["5. 边 (1→2) 翻译器: Qwen25Talker2Token2WavProcessor"]
        strip["洗掉控制符 8292/8293/8294<br/>按 chunk_ramp=(4,8,16,50) + left_context=12 切块<br/>Chunk 0:[4] → Chunk 1:[4+8] → Chunk 2:[12+16] → ..."]
    end

    k_head --> strip

    subgraph S2["6. Stage 2: Token2Wav (非 AR 声码器 · GenStage)"]
        dit["Flow-Matching DiT (10步 ODE, float32)<br/>codes [1, L] + spk_cond + ref_mel → Mel 频谱"]
        voc["BigVGAN 卷积上采样 (×480)<br/>裁掉 left_context 前缀采样点"]
        a_out["流式 24kHz 音频波形<br/>Chunk 0:[1920] → Chunk 1:[3840] → ... 总计 [144000] (6.00s)"]
        strip --> dit --> voc --> a_out
    end
```

### 单请求 5 步张量维度速查

| 步骤 | 所在阶段 | 输入维度 | 核心变换 | 输出维度 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 多模态融合** | Stage 0 Prefill 入口 | 文本 `[80]` + 图像 `224×224×3` | ViT 编码 `[16, 2048]` 原地覆写 `<image_pad>` | `fused_embeds: [80, 2048]` |
| **2. Thinker 推理** | Stage 0 (`ARStage`) | Prefill `[80, 2048]`；Decode 每步 `[1, 2048]` | 36 层 GQA(16/2) + `PagedKVCache` + `lm_head` | 文本 23 tok；`prefill_hidden [80, 2048]` + 23×`[1, 2048]` |
| **3. 0→1 降维发车** | `Processor (0→1)` | `[80, 2048]` 与每步 `[1, 2048]` | `Linear(2048→896)`；Prefill 末尾拼 `codec_bos` | `inputs_embeds [81, 896]` + 逐字 `trailing_chunk [1, 896]` |
| **4. Talker 双轨推理** | Stage 1 (`ARStage`) | Prefill `[81, 896]`；Decode 每步 `音[1,896]+文[1,896]` | 24 层 GQA(14/2) + `PagedKVCache` + `codec_head` | 300 个有效音频码本 ID（遇 `8294` 停止） |
| **5. 1→2 切块出声** | `Processor (1→2)` + Stage 2 (`GenStage`) | 逐个码本 ID | 去控制符 + `ramp(4,8,16,50)` + `ctx=12` → DiT + BigVGAN | Chunk 0 `[1920]` → Chunk 1 `[3840]` → 总计 `[144000]`（6.00s） |

---

## 二、`nano-vllm-omni` 的 6 层正交抽象映射

通用引擎（`stages/` + `orchestrator.py` + `connector.py` + `processor.py`）中**不包含任何特定模型硬编码**，所有模型专属细节全部隔离在 `models/<model_name>/` 内：

| 全模态核心难题 | `nano-vllm-omni` 的抽象解法 | 对应源码 |
| :--- | :--- | :--- |
| **① 异构子模块范式不同**（大 AR / 小 AR / 非 AR 声码器 / 扩散） | `PipelineConfig` + `BaseStage` 统一成 `add_request / update_request / step / abort`，内部特化为 `ARStage` / `GenStage` / `DiffusionStage` | `nano_vllm_omni/config.py`<br/>`nano_vllm_omni/stages/base.py` |
| **② 不同 AR Stage 显存规格与前缀缓存策略不同** | 每个 `ARStage` 持有独立的 `PagedKVCache` + `BlockManager`；Thinker 开前缀缓存（并对多模态占位符自动隔离防碰撞），Talker 关前缀缓存 | `nano_vllm_omni/stages/ar/kv_cache.py`<br/>`nano_vllm_omni/stages/ar/block_manager.py` |
| **③ 多模态特征融合 & 复用真实权重** | `BasePagedDecoderBackend` 将 ViT/Audio 占位符覆写、RoPE/3D MRoPE、双轨相加封装在模型后端，与通用 `ARModelRunner` 解耦 | `nano_vllm_omni/stages/ar/model_runner.py`<br/>`nano_vllm_omni/models/qwen2_5_omni/paged_backend.py` |
| **④ 上游输出下游“吃不下”** | `BaseStageInputProcessor` 把维度投影、控制符过滤、`Chunk Ramp + left_context` 隔离在边 `(src, dst)` 上 | `nano_vllm_omni/processor.py`<br/>`nano_vllm_omni/models/qwen2_5_omni/processor.py` |
| **⑤ 全链路流式“边想边说”追尾同步** | `OmniSequence.can_decode_step()` + `ARScheduler` 挂起门控 + `ARStage.update_request()`，提词器暂空且上游未结束时挂起，不误填 `tts_pad` | `nano_vllm_omni/stages/ar/sequence.py`<br/>`nano_vllm_omni/stages/ar/scheduler.py`<br/>`nano_vllm_omni/stages/ar/ar_stage.py` |
| **⑥ 多 Stage 交替推进 & 压低 TTFP** | 下游优先 `Orchestrator`（逆序扫描 Stage 2→1→0）+ 零拷贝 `InProcessQueueConnector` + `StagePayload` | `nano_vllm_omni/orchestrator.py`<br/>`nano_vllm_omni/connector.py` |

---

## 三、如何利用这套抽象接入一个新的 Omni 模型（5 步标准流程）

当你要接入一个新模型（如 `Qwen3-Omni`、`Qwen3-TTS`、`MiniCPM-o` 或 `AR → Diffusion`）时，**不需要修改任何引擎核心文件**，只需在 `nano_vllm_omni/models/<your_model>/` 下按以下 5 步实现：

### Step 1：声明逻辑拓扑（`pipeline.py`）
编写 `build_<model>_pipeline_config()`，按计算范式切分 Stage：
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

## 四、Qwen2.5-Omni-3B 实测基线汇总

| 硬件与模式 | 任务类型 | 文本 / 音频对齐 | TTFT | TTFP（首包音频） | E2EL | 备注 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **A100 · HF Reference** | 单条纯文 | 46 tok / 10.24s (`245,760`) | - | ~15.98s | 15.98s | 原版同步基线 |
| **A100 · nano 同步** | 单条纯文 | 逐字一致 / `245,760` | 0.24s | 15.82s | 15.82s | PagedAttention 对齐 |
| **Colab L4 · nano 同步** | 单条纯文 | 逐字一致 / `245,760` | 0.35s | 23.86s | 23.86s | L4 22.5GB |
| **Colab L4 · 全链路流式** | 单条纯文 | 逐字一致 / `245,760` | 0.22s | **3.00s** | 31.24s | **TTFP 压缩 7.95 倍** |
| **Colab A100 · 全链路流式** | 2 并发混合（图文+纯文） | 蓝底红圆识别准确 / 6.00s | **0.12s** | **2.85s** | 33.00s | `chunk_ramp=(4,8,16,50)`，KV 块 `128/128` 零泄漏 |
