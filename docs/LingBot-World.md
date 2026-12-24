---
description: LingBot-World 2.0 Causal Fast 的分块因果注意力、DMD 采样、KV 写回、流式 VAE 与 vLLM-Omni 单阶段执行。
---

<script setup>
import WorldFigure from './components/WorldFigure.vue'
</script>

# LingBot-World 2.0：分块扩散与实时交互

**块间自回归，块内扩散。** vLLM-Omni 用一个 Diffusion Stage 执行整段生成。一个长请求持续接收相机控制，每完成一个块就返回一组视频帧。

本文对应 [vLLM-Omni `ac8feb0` 的部署配置与模型说明](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/recipes/Robbyant/LingBot-World-2.0.md)，权重为 `robbyant/lingbot-world-v2-14b-causal-fast-diffusers`。以下参数限定于该版本的标准写回路径。

## 1. 模型结构与输入

<WorldFigure kind="model" />

| 输入 | 编码与使用方式 |
|---|---|
| 文本 | UMT5 编码场景描述。固定文本的交叉注意力 KV 可跨块复用 |
| 首帧 | Wan VAE 编码图像，条件编码器保留跨块时序状态 |
| 相机 | 每帧位姿 `[4, 4]` 和内参 `[fx, fy, cx, cy]` 确定像素射线。六维 Plücker 特征按 Latent 网格重排后注入 DiT |
| 视频历史 | 各层自注意力读取已提交的 K、V，当前块使用独立的临时计算空间 |

[相机编码源码](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/diffusion/models/lingbot_world/camera.py) · [Transformer 实现](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/diffusion/models/lingbot_world/transformer.py)

## 2. 块内去噪与历史提交

<WorldFigure kind="mask" />

当前块包含 **3 个 Latent 帧**。每次去噪都会改变当前 Latent，因此四次预测产生的临时 KV 不能作为四段历史追加。[DMD 块执行器](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/diffusion/models/lingbot_world/dmd_block.py)在最后一次更新后，用干净 Latent 再做一次前向计算，提交一次历史 KV。

### 单步演示 {#demo}

<WorldFigure kind="demo" />

| 执行范围 | Latent 帧索引 | 输出帧数 | DiT 前向次数 |
|---|---|---:|---:|
| 首块 | 0–2 | 1 + 2 × 4 = 9 | 4 + 1 |
| 第二块 | 3–5 | 3 × 4 = 12 | 4 + 1 |
| 前七块合计 | 0–20 | 9 + 6 × 12 = 81 | 35 |

因果 VAE 首次解码单独处理首帧，后续每个 Latent 帧还原 4 帧。解码器跨块保留时间卷积特征，避免每块都重复首帧初始化。演示只模拟执行顺序，未加载权重。

## 3. 历史窗口与分页

**窗口决定哪些历史可见，页表决定它们存在哪里。** Attention Sink 固定保留早期位置，滑动窗口保留近期位置。实际窗口大小和相机历史检索策略取决于模型配置。

<WorldFigure kind="pages" />

模型通过 `ARDiffusionKVCacheSpec` 声明层数、KV 头数、每帧 Token 数、提交粒度、窗口和临时空间需求。Runner 管理物理页，只在执行期间向 Pipeline 绑定 KV 视图。[缓存契约](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/docs/design/ar_diffusion_pipeline_capability.md) · [分页后端](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/docs/design/feature/ar_diffusion_kv_backends.md)

## 4. vLLM-Omni 的单 Stage 执行

<WorldFigure kind="stage" />

[拓扑配置](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/model_executor/models/lingbot_world/pipeline.py)仅声明 `stage_id=0`。[模型 Pipeline](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/vllm_omni/diffusion/models/lingbot_world/pipeline.py) 的执行顺序如下。

| 时机 | 方法 | 状态变化 |
|---|---|---|
| 请求开始 | `prepare_encode` | 编码静态条件，准备首块 |
| 每次预测 | `denoise_step` | 读取历史 KV，预测当前块的去噪结果 |
| 每次更新 | `step_scheduler` | 更新 Latent，递增 `step_in_chunk` |
| 块末 | `post_decode` | 提交干净 KV，更新 VAE 状态，输出视频 |
| 继续生成 | `prepare_next_chunk` | 推进时间位置，准备下一块条件与噪声 |
| 结束或失败 | `close_ar_diffusion_session` | 清理模型状态，Runner 释放缓存 |

### 相机控制与会话生命周期

| 模式 | 请求边界 | 控制输入 |
|---|---|---|
| LingBot 离线回放 | 一次请求生成整段视频 | `poses.npy [F,4,4]` 和 `intrinsics.npy [F,4]` |
| LingBot 实时 Stepwise | 一个长请求，多次输出 | `WS /v1/realtime/video` 接收 `session.interaction` |
| 上游通用 Tick | 每块一次请求，跨请求保留 Session | 通过独立 `session_id` 关联历史 |

实时路径由客户端将按键转换成 SE(3) 平移和旋转。LingBot v2 使用请求 ID 关联相机、KV 和 VAE 状态，生命周期随请求结束。[实时会话说明](https://github.com/vllm-project/vllm-omni/blob/ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6/docs/design/feature/realtime_ar_diffusion.md)

## 5. nano 接入方案（规划）

首版采用单请求、单 Stage、连续 KV。沿用 [BaseStage 与 Orchestrator 接口](./interfaces)，将相机几何、DMD 和 VAE 留在模型目录。

| 模块 | 最小改动 |
|---|---|
| Engine / Orchestrator | 将外部动作按 `req_id` 路由到 `update_request()` |
| `CausalDiffusionStage` | 维护 `chunk_idx` 和 `step_in_chunk`。前三步返回空列表，第四步后写回、解码、输出，仅末块标记 `finished=True` |
| `ARDiffusionPipelineProtocol` | 对齐上游准备、预测、更新、解码与清理方法 |
| `VideoKVCache` | 分离历史读取和块末提交。先验证连续张量，再加入窗口和分页 |
| `LingBotWorldState` | 保存条件、相机位姿、随机数生成器和 VAE 状态。结束、异常或取消时清理 |

**动作生效规则建议**：块开始时固定条件，块内新事件留给下一块。速度取最新值，位姿增量按顺序合成。只有需要独立调度解码时，再拆成 `CausalDiffusionStage → GenStage`。

### 验证与性能指标

| 实验 | 验收条件 |
|---|---|
| CPU 迷你权重，连续三块 | 3 秒内输出 9、12、12 帧，历史提交 3 次，取消后无残留 |
| 固定首帧与噪声，仅改变第三块动作 | 前两块保持一致，第三块使用新相机条件 |
| 连续 KV 与分页 KV | 相同位置、因果掩码、历史选择下逐块比较数值 |
| 离线与流式回放同一轨迹 | 保持初始噪声和重加噪采样顺序一致，比较拼接帧与整段解码结果 |

用 `trace_summary()` 检查 Stage 步数和耗时。另记录首块延迟、P95 块延迟、峰值显存与动作到画面延迟。以 24 FPS 播放时，后续每块 12 帧，平均交付间隔需控制在 **500 ms 以内**。动作延迟还包含等待生效和播放缓冲。

14B 参数按 BF16 粗估仅权重约 26 GiB，未计入文本编码器、VAE、KV 和临时张量。单卡验证应先测峰值显存，再确定分辨率和历史长度。
