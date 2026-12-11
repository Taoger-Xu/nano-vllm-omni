# nano-vllm-omni 核心概念与架构复盘（Review）

本文档汇总了项目启动阶段关于 **Omni 模型架构、Stage 抽象、请求生命周期与张量维度变化** 的核心梳理，便于后续实现 `ARStage`（PagedAttention）和接入真实模型时随时回查。

---

## 一、从纯文本 LLM 到 Omni 模型：1 个请求的 4 步旅程

纯文本 LLM 的本质很简单：
```text
文字 → Tokenizer → 词嵌入 [P, H] → LLM (Prefill + Decode) → 下一个词 ID → 输出文字
```

而 **Omni 全模态模型**（以 **Qwen2.5-Omni-3B** 为例）并不是全新的神秘结构，而是 **“入口翻译官（Encoder）+ 2 个你熟悉的 LLM（Thinker / Talker）+ 出口发声器官（Token2Wav）”** 的组合。

以 **1 个真实请求** 为例：
> **输入**：1 张“橘猫睡觉”照片 + 1 段语音提问“这只猫在干嘛？”
> **输出**：屏幕流式打出“它在睡觉。” + 扬声器同步念出“它在睡觉。”

```mermaid
flowchart LR
    img["橘猫照片"] --> ve["Vision Encoder"]
    aud["语音提问"] --> ae["Audio Encoder"]
    txt["模板文字"] --> emb["Embedding 表"]

    ve --> merge["原地替换拼成 [P, 2048]"]
    ae --> merge
    emb --> merge

    merge --> thinker["Stage 0: Thinker<br/>(3B 标准 LLM · 大脑)"]
    thinker --> out_txt["输出文字: 它在睡觉。"]
    thinker -->|"隐藏状态 + 词向量"| talker["Stage 1: Talker<br/>(0.5B 小 LLM · 写声音乐谱)"]
    talker -->|"音频 Codec Token<br/>[1024, 512, ...]"| t2w["Stage 2: Token2Wav<br/>(非 AR 声码器 · 声带)"]
    t2w --> out_aud["输出 24kHz 真实声波 (.wav)"]
```

1. **第 1 步：多模态翻译（Vision / Audio Encoder）**
   - Vision Encoder 把图片编码成 `[64, 2048]` 向量，Audio Encoder 把语音编码成 `[40, 2048]` 向量；
   - 先查文本词嵌入得到 `[P, 2048]`，再把图像/语音向量**原地覆盖**进 `<|vision_pad|>` / `<|audio_pad|>` 占位符位置；
   - 到这一步，输入就是标准 `[P, 2048]` 矩阵，后面与纯文本 LLM 完全一致。
2. **第 2 步：大脑思考（Stage 0: Thinker）**
   - 标准 3B Decoder-only LLM，正常做 Prefill + KV Cache + Decode，逐字输出文字；
   - 唯一额外动作：顺手保留算出来的 **`hidden_states` 和输入 `embed`** 传给下游（纯文字会丢失语气、情绪与视觉上下文）。
3. **第 3 步：编排“声音乐谱”（Stage 1: Talker）**
   - 独立的轻量小 LLM（隐藏维度 `896`），避免与 Thinker 抢容量导致智力下降；
   - 把 Thinker 递来的 `hidden_states` 投影到 `896` 维作为条件，自回归预测离散的**音频 Codec Token**（每秒约 50 个整数，每个代表 ~20ms 声音特征）。
4. **第 4 步：发声还原（Stage 2: Token2Wav）**
   - 非自回归声学解码器（DiT Flow-Matching + BigVGAN 卷积声码器），结合说话人音色把 Codec Token 上采样为 24kHz 连续音频波形 `[N]`；
   - 开启 `Async Chunk` 时，Talker 每吐出一小段 Codec Token 就立刻切块送给 Token2Wav 边算边播，压低首包延迟（TTFP）。

---

## 二、为什么必须有 Stage 抽象？

传统纯文本 LLM 只有**一种计算范式**（AR + 因果注意力 + KV Cache + 统一 Continuous Batching），一套引擎即可通吃。但全模态模型内部是**异构计算范式的拼接**：

| 维度 | Thinker（大 AR） | Talker（小 AR） | Token2Wav（声码器） | DiT（扩散生图/视频） |
| :--- | :--- | :--- | :--- | :--- |
| **参数规模** | 大（3B / 30B-A3B） | 小（0.5B / 3B） | 极小（~200M） | 中～大 |
| **执行范式** | 自回归 + KV Cache | 自回归 + KV Cache | 非 AR 块卷积解码 | 多步去噪循环 |
| **批处理方式** | Continuous Batching | Continuous Batching | Chunk / 静态批处理 | Request / Step Batching |
| **并行/量化** | TP / FP8 友好 | 通常保持 BF16 | 通常保持 BF16 | CFG 并行 / 序列并行 / VAE Patch 并行 |
| **核心指标** | TTFT / TPOT | TTFP / TPOT | RTF / TTFP | E2EL / 吞吐 |

### Stage 的本质定义
> **Stage 是一个“逻辑执行单元（Logical Execution Unit）”，将特定模型子组件、独立执行策略（调度/批处理/注意力/并行/量化）、资源归属和性能目标封装在一起。**

Stage 是**逻辑边界**，不一定等价于“一个进程”或“一张卡”：
- 通过四层解耦：**`Model Structure → PipelineConfig → Stage Runtime Policy → DeployConfig`**，同一套模型代码无需修改即可在“单卡共置（如 RTX 5090 单进程）”与“多机分离部署（Disaggregated + RDMA Connector）”之间切换。
- 运行时遵循三权分立：**`Orchestrator`（控制面编排与保序）**、**`BaseStage`（单阶段执行）**、**`Connector`（跨阶段数据面搬运）**，模型代码本身不做跨 Stage 路由。

### 单机优化 vs 多机优化对照（参考 vLLM-Omni）
- **单机优化**：同机共享内存 / 零拷贝队列 + `Async Chunk` 流式重叠、`Chunk Ramp`（如 `[4, 8, 16, 25]`）首包加速、按 Stage 精细切分显存预算、单 Stage 独立开启 Prefix Caching / CUDA Graph / 算子融合。
- **多机优化**：按 `--stage-id` 拆进程与跨机分离部署（Headless Stage）、数据面无缝替换为 RDMA/分布式存储 Connector（Mooncake / Mori / NIXL / Yuanrong）、瓶颈 Stage 独立扩容多副本 + 请求亲和性（Affinity）路由。

---

## 三、请求的 3 层抽象与 4 并发请求维度变化

一个请求在生命周期内呈现 **3 种形态**：
1. **`StagePayload`**（跨 Stage 流动信封）：`req_id`、`chunk_idx`、`is_finished`、`token_ids`、`tensors`、`multi_modal_data`、`metadata`。
2. **Stage 私有状态**：`ARStage` 中的 `OmniSequence`（`block_table` + `aux_outputs`）、`GenStage` 中的排队 Chunk、`DiffusionStage` 中的 `DiffusionRequestState`（`current_step` + `latents`）。
3. **`OmniOutput`**（用户最终输出）：按 `text` / `audio` / `image` 模态流式交付。

### 4 并发请求（`R0..R3`）在 Qwen2.5-Omni-3B 中的维度变化

假设同时到达 4 个变长请求：`R0`（纯文 `20`）、`R1`（图文 `80`）、`R2`（音文 `50`）、`R3`（纯文 `30`），Thinker $H_0=2048$，Talker $H_1=896$，声码器上采样 `480` samples/token，分块策略 `chunk_ramp=(4, 8, 16), left_context=4`：

| 阶段 | 抽象形态 | 活跃请求动态 | 核心张量维度变化 |
| :--- | :--- | :--- | :--- |
| **入口提交** | `StagePayload` × 4 | `R0, R1, R2, R3` 入队 | `token_ids` 长度：`20 / 80 / 50 / 30` |
| **Stage 0 Prefill** | `OmniSequence` × 4 | 4 条变长压平（Varlen） | `[180]` → 多模态覆写 `[180, 2048]` → 末尾切分 `[4, 2048]` → 采样 `[4]` |
| **Stage 0 Decode** | `OmniSequence` × 4→3 | `R0` 遇 `<eos>` 率先缩批 | `[4, 2048]` → `[3, 2048]`（每步输出文本 token + `[1, 2048]` hidden） |
| **Connector (0→1)** | `StagePayload` | `R0` 无需等他人，立刻交接 | `embed.prefill`: `[20, 2048]`，`hidden.output`: `[10, 2048]` |
| **Stage 1 Talker** | `OmniSequence` × 1→2 | `R0` 先跑，`R3` 随后合批 | 投影 `[32, 896]` → Decode `[1, 896]` → `[2, 896]` → codec token `[2]` |
| **Connector (1→2)** | Chunk `StagePayload` | `TokenChunkRampProcessor` | `R0` Chunk 0: `[4]`；Chunk 1（拼 4 左上下文）: `[12]` |
| **Stage 2 GenStage** | Chunk Batch | 下游优先调度，合并出声 | `[2, 12]` → 声码器上采样 → 裁左上下文得波形 `[3840]` & `[1920]` |
| **最终输出** | `OmniOutput` | 流式按模态返回 | `R0/R3` 音频已开始播放时，`R1/R2` 仍在 Thinker 生成文本 |

---

## 四、`nano-vllm-omni` 已落地的 Stage 骨架索引

- **配置与数据契约**：`nano_vllm_omni/config.py`（`PipelineConfig` / `StageConfig`）、`nano_vllm_omni/payload.py`（`StagePayload` / `StageOutput` / `OmniOutput`）
- **Stage 抽象**：`nano_vllm_omni/stages/base.py`（`BaseStage`）、`gen_stage.py`（`GenStage`）、`diffusion_stage.py`（`DiffusionStage`）
- **数据面与控制面**：`nano_vllm_omni/connector.py`（`InProcessQueueConnector`）、`processor.py`（`PassthroughProcessor` / `TokenChunkRampProcessor`）、`orchestrator.py`（下游优先 `Orchestrator`）
- **验证测试**：`tests/test_stage_abstraction.py`（已验证 3-Stage 同步、3-Stage `Async Chunk` + Ramp、AR→Diffusion 异构流水线、中途 `abort`）
- **下一步**：复盘 `nano-vllm` 的 `BlockManager` 与 `Scheduler`，实现 `nano_vllm_omni/stages/ar/`（PagedAttention `ARStage`）。
