# Qwen2.5-Omni-3B 通用框架能力

从一条图文请求出发，跟踪 Thinker、Talker 和 Token2Wav 之间的张量变化，再看 Stage、Connector 和 Processor 各自负责什么。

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

<span id="三、如何利用这套抽象接入一个新的-omni-模型-5-步标准流程"></span>
<span id="四、qwen2-5-omni-3b-实测基线汇总"></span>

继续阅读 [Qwen2.5-Omni-3B 接入实战](./Qwen2.5-Omni-3B-practice)，查看五步接入流程和[实测基线](./Qwen2.5-Omni-3B-practice#benchmarks)。
