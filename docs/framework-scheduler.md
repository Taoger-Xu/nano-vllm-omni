---
pageClass: model-guide
description: "新请求如何加入下一轮计算？"
---

# Scheduler 与连续批处理

[推理框架层设计](./framework-overview) · 第 7 篇

源码定位 · [stages/ar/scheduler.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/ar/scheduler.py) · [tests/test_ar_stage.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/tests/test_ar_stage.py)

用户一次提交 8 条请求，GPU 每次一定处理 8 条吗？`generate_batch()` 确定这一批有哪些用户，`ARScheduler.schedule()` 在每轮计算前重新选择就绪序列。两者的批次大小可以不同。

## 1. 两个请求进入 ARStage，谁先执行？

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

## 2. 连续批处理如何改变批次？

假设 A 已在运行，B 随后进入调度器。两条序列都能放入缓存，B 的输出更短。下表演示阶段调度器的行为。当前同步入口仍会拒绝在活跃调用中再次提交一批请求。

| 轮次 | 调度前 waiting | 调度前 running | 本轮选择 | 轮末变化 |
|---|---|---|---|---|
| 1 | A | 空 | Prefill A | A 留在 running |
| 2 | B | A | Prefill B | A 暂停一轮 |
| 3 | 空 | A、B | Decode A、B | B 命中停止条件 |
| 4 | 空 | A | Decode A | 无需为 B 保留批次位置 |

`schedule()` 返回序列列表和 `is_prefill`，当前实现一轮只走一种计算路径。`postprocess()` 根据采样结果更新序列，结束的请求释放块。若不断有可接纳的 Prefill，已有请求的 Decode 间隔可能变长。

## 3. CPU 实验 · 两条请求争一个空闲块

```bash
python -m pytest -q tests/test_ar_stage.py::test_scheduler_preemption_and_abort
```

测试只分配 3 个物理块，每块可放 2 个 Token。两条长度为 2 的提示词各占 1 块，两条序列都要扩容时只剩 1 块。在 `preempt()` 和 `abort()` 处观察 `waiting`、`running` 和块表。抢占会把序列放回等待队列以便重算，取消则移除该请求。

---

上一篇 · [06 · Connector 与 StageInputProcessor](./framework-transfer)

下一篇 · [08 · ModelRunner 与模型执行](./framework-runner)
