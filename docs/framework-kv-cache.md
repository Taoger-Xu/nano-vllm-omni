---
pageClass: model-guide
description: "900 MiB 能容纳多少个 KV 块？"
---

# KV Cache 与显存管理

[推理框架层设计](./framework-overview) · 第 9 篇

源码定位 · [stages/ar/kv_cache.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/ar/kv_cache.py) · [stages/ar/block_manager.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/ar/block_manager.py)

生成第 101 个 Token 时，注意力还需要访问之前位置的 Key 和 Value。把它们缓存在显存中可以复用已有计算。请求的长度各不相同，系统如何知道某个位置的数据存在哪里？

## 1. 从逻辑位置找到物理槽位

```mermaid
flowchart TB
    A["序列位置 5 · 每块 4 个槽位"] --> B["逻辑块号 1，块内偏移 1"]
    B --> C["查询 block_table = [7, 2]"]
    C --> D["物理块号 2"]
    D --> E["slot = 2 × 4 + 1 = 9"]
    style B fill:#e8edfa,color:#24385d
    style E fill:#e4f3ed,color:#205440
```

`BlockManager` 负责分配和回收块。`PagedKVCache.compute_slot_mapping()` 将序列位置转换成写入槽位。Prefill 写入未命中前缀缓存的位置，Decode 为每条序列写入最新位置。逻辑位置连续，物理块可以分散。

## 2. CPU 实验：900 MiB 能存多少个 KV 块？ {#capacity}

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

## 3. 如何区分容量不足和计算错误？

```bash
python -m pytest -q tests/test_kv_cache.py tests/test_ar_stage.py
```

容量不足时先看空闲块和抢占次数。结果异常时，对照 `test_paged_attention_prefill_and_decode_matches_dense` 中的稠密注意力结果，再检查缓存命中后写入的位置。即使块数足够，错误的槽位映射也会使一条序列读到其他位置的历史。

---

上一篇 · [08 · ModelRunner 与模型执行](./framework-runner)

下一篇 · [10 · Engine Loop 与异步运行时（设计）](./framework-runtime)
