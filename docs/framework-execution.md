---
pageClass: model-guide
---
# Stage 执行与显存管理

推理框架层设计 · 第 3 篇　[编排](./framework-orchestrator) → [传输](./framework-transfer) → **执行**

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

## 2. 两个请求进入 ARStage，谁先执行？

```mermaid
flowchart TB
    A["add_request · 新序列进入 waiting"] --> B["ARScheduler.schedule()"]
    B --> C{"本轮接纳了 Prefill 请求？"}
    C -->|"是"| D["执行 Prefill"]
    C -->|"否"| E["检查运行序列、上游数据与可用块"]
    E --> F["为就绪序列安排 Decode"]
    D --> G["ModelRunner.run()"]
    F --> G
    G --> H["postprocess · 更新序列和完成标记"]
    H --> I["StageOutput"]
    style B fill:#e8edfa,color:#24385d
    style E fill:#fff1d6,color:#795313
    style H fill:#e4f3ed,color:#205440
```

假设 A 已经生成了几步，B 正在等待首次计算。当前 [ARScheduler](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/ar/scheduler.py) 优先尝试接纳 Prefill。若 B 满足序列数、Token 预算和缓存块约束，调度器可以先返回 B 所在的 Prefill 批次。没有接纳新序列时，才选择运行中的 Decode 请求。

Decode 也可能要等。缺少上游条件的序列会暂时跳过。需要追加新块但没有空闲块时，调度器可以抢占序列腾出资源。观察这一过程时，分别记录等待队列、运行队列和可用块数，单看用户提交的批次大小无法解释每轮 GPU 的工作量。

## 3. CPU 实验：900 MiB 能存多少个 KV 块？

以 Qwen2.5-Omni-3B 的 Thinker 为例，一个物理块要同时保存所有层的 Key 和 Value。下面用仓库测试中的维度估算容量，无需加载权重。

```python
import torch
from nano_vllm_omni.stages.ar import KVCacheConfig

budget = 900 * 1024**2
blocks = KVCacheConfig.estimate_num_blocks(
    memory_budget_bytes=budget,
    num_layers=36, block_size=256,
    num_kv_heads=2, head_dim=128, dtype=torch.bfloat16,
)
assert blocks == 100
print(blocks, blocks * 256)
```

单块占用 `2 × 36 × 256 × 2 × 128 × 2 = 9,437,184` 字节，即 9 MiB。100 个块提供 25,600 个物理 Token 槽位。这是专门分给 KV 的预算；模型权重、临时张量和其他阶段仍需单独分配显存。

把 `block_size` 减半，块数会翻倍，总槽位保持不变。实际请求可能只用到最后一块的一部分。块越小，尾部空闲槽位越少，但需要管理更多块。相同前缀是否能共享，还取决于缓存策略与多模态条件。

## 4. 读实现时怎样验证判断？

| 想验证的行为 | 源码入口 | 对照测试 |
|---|---|---|
| 缓存不足时的抢占和取消 | [scheduler.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/ar/scheduler.py) | `test_scheduler_preemption_and_abort` |
| 分页注意力与稠密注意力是否一致 | [kv_cache.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/ar/kv_cache.py) | `test_paged_attention_prefill_and_decode_matches_dense` |
| AR 阶段能否接到扩散阶段 | [diffusion_stage.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/diffusion_stage.py) | `test_ar_to_diffusion_heterogeneous_pipeline` |

```bash
python -m pytest -q tests/test_ar_stage.py tests/test_kv_cache.py tests/test_stage_abstraction.py
```

进入第四部分，可以沿两条路径继续。读 [Qwen2.5-Omni](./Qwen2.5-Omni-3B) 观察两个 AR 阶段如何与声码器协作，或读 [LingBot-World](./LingBot-World) 研究视频块之间需要保留哪些状态。
