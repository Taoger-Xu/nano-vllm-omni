---
name: validate-hf-parity
description: 将 nano-vllm-omni 引擎输出与 HuggingFace 或 vllm-omni 参考实现进行逐 token / 音频采样 / 视觉输出数值对齐与性能分析。
---

# HF / vLLM-Omni 数值对齐与性能验证 SOP

## 1. 固定确定性基线
- 采样默认使用贪心解码（`temperature=0.0`）或固定 `torch.Generator().manual_seed(42)`；
- 对比双方使用完全一致的 prompt、图像/音频输入、dtype 与推理步数。

## 2. 核对数值一致性指标
- **AR 文本/码本阶段**：比对生成 `token_ids` 序列是否逐 token 100% 一致；
- **音频阶段**：比对输出波形长度（如 `245,760` samples）与采样率（`24000 Hz`），检查流式模式与同步模式是否无爆音/截断；
- **图像/视频扩散阶段**：比对输出张量维度（`[H, W, 3]` 或 `[F, H, W, 3]`）、值域 `[0, 1]` 及无 NaN/Inf。

## 3. 采集统一性能剖面
运行后同时记录：
- 端到端指标：`TTFT`、`TTFP`、`E2EL`、`RTF` 与峰值显存（`torch.cuda.max_memory_allocated()`）；
- 逐 Stage 剖析：直接调用 `engine.orchestrator.trace_summary()` 导出每个 Stage 的 `step_count`、`total_time_s` 与 `avg_step_ms`；
- 结合 `engine.config.to_json_dict()` 归档完整实验配置，便于前后版本对比是否出现性能回退。
