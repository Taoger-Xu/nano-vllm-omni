---
pageClass: model-guide
description: "三种计算范式如何共用 step()？"
---

# Stage 的统一执行抽象

[推理框架层设计](./framework-overview) · 第 4 篇

源码定位 · [stages/base.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/base.py) · [stages/gen_stage.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/gen_stage.py)

一次 `Orchestrator.step()` 可以检查多个阶段。进入某个阶段后，究竟哪些数据会参与一次计算？先区分两个粒度。编排器决定轮到哪个阶段，阶段内部再决定本轮处理哪些请求。

## 1. 不同阶段怎样共用一个执行接口？

[BaseStage](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/base.py) 定义五个动作。`add_request()` 建立请求状态，支持流式更新的阶段通过 `update_request()` 接受后续数据。`has_pending()` 报告是否仍有任务，`step()` 推进计算并返回 `StageOutput` 列表，`abort()` 按请求释放状态。

| 阶段 | 一步执行什么 | 两步之间要保留什么 |
|---|---|---|
| `ARStage` | 选择一批序列，执行 Prefill 或 Decode | Token 序列、块表与 KV Cache |
| `GenStage` | 从队列取出就绪分块，调用解码函数 | 尚未解码的输入块 |
| `DiffusionStage` | 推进潜变量的一步去噪 | 潜变量、时间步和条件 |
| `CausalDiffusionStage` | 推进当前视频块内的扩散计算 | 当前块的去噪状态与跨块上下文 |

接口统一后，编排器只需要处理每一步的输出。语音解码器可以一次处理整块音频码，扩散模型则可能连续多步都没有面向用户的输出。

## 2. 第一个输入块和后续输入块有什么区别？

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant G as GenStage
    O->>G: add_request(A, 第 0 块)
    O->>G: step()
    G-->>O: StageOutput(A, finished=False)
    O->>G: update_request(A, 第 1 块，末块)
    O->>G: step()
    G-->>O: StageOutput(A, finished=True)
```

图中用请求 ID 和块号简写一个 `StagePayload`。编排器在投递下游输入时记录 `(req_id, stage_id)`。首次投递调用 `add_request()`，后续分块调用 `update_request()`。同一个请求可以同时在不同阶段活跃。只接受完整输入的阶段可沿用基类默认行为，收到追加输入就抛出 `NotImplementedError`。

## 3. 为什么每次只推进一步？

如果 Talker 一直运行到所有音频码生成完毕才返回，编排器就无法在中途把已有分块送给声码器。按步返回让编排器有机会在两轮之间投递数据和处理取消。每步计算量由具体阶段决定，一次 `step()` 可能处理多个请求，也可能暂时没有输出。

要继续追踪阶段内部的行为，可直接查看[调度器](./framework-scheduler)、[模型执行](./framework-runner)与[原有的 900 MiB 缓存实验](./framework-kv-cache#capacity)。

## 4. 读实现时怎样验证判断？

| 想验证的行为 | 源码入口 | 对照测试 |
|---|---|---|
| 缓存不足时的抢占和取消 | [scheduler.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/ar/scheduler.py) | `test_scheduler_preemption_and_abort` |
| 分页注意力与稠密注意力是否一致 | [kv_cache.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/ar/kv_cache.py) | `test_paged_attention_prefill_and_decode_matches_dense` |
| AR 阶段能否接到扩散阶段 | [diffusion_stage.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/diffusion_stage.py) | `test_ar_to_diffusion_heterogeneous_pipeline` |

```bash
python -m pytest -q tests/test_ar_stage.py tests/test_kv_cache.py tests/test_stage_abstraction.py
```

---

上一篇 · [03 · 数据契约与请求生命周期](./framework-contracts)

下一篇 · [05 · Orchestrator 与多阶段编排](./framework-orchestrator)
