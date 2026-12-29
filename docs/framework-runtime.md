---
pageClass: model-guide
description: "用户暂停读取时谁继续推进推理？"
---

# Engine Loop 与异步运行时

[推理框架层设计](./framework-overview) · 第 10 篇

源码定位 · [engine_loop.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/engine_loop.py) · [orchestrator.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/orchestrator.py)

用户 A 播放第一块音频时暂停读取，用户 B 刚刚提交请求。当前同步入口在 `yield` 处交还控制权，只有继续迭代才会调度下一轮。要让 B 独立推进，需要把调度循环和用户读取事件的速度分开。

## 1. 谁拥有编排器？

```mermaid
flowchart TB
    A["提交 A"] --> Q["命令队列"]
    B["提交 B 或取消 B"] --> Q
    Q --> L["后台循环 · 唯一操作编排器"]
    L --> R["登记请求、处理取消"]
    R --> O["Orchestrator.step()"]
    O --> D["按 req_id 分发"]
    D --> QA["A 的输出队列"]
    D --> QB["B 的输出队列"]
    D -.->|"下一轮"| L
    style L fill:#e8edfa,color:#24385d
    style O fill:#e4f3ed,color:#205440
    style D fill:#fff1d6,color:#795313
```

`EngineLoop` 让一个专用执行线程串行操作编排器。同步模型计算可能长时间占用调用线程，直接在 asyncio 事件循环中执行会推迟新请求和取消。后台线程通过 `loop.call_soon_threadsafe()` 将交付动作交回应用事件循环。空闲时等待命令，避免持续空转。

## 2. 为什么每个请求需要独立终态？

A 的 Thinker 已结束，但音频仍在传输。随后 B 先完成。只看 `OmniOutput.finished` 会让 A 提前退出，只看全局 `has_pending()` 又会让 B 等待 A。运行时需要逐请求跟踪预期输出阶段、在途数据和结束状态。

| 情况 | 运行时动作 | 消费者看到什么 |
|---|---|---|
| 正常完成 | 交付最后一个数据事件后发送唯一终态 | 迭代结束 |
| 用户取消 | 停止后续投递，调用 `abort(req_id)` 清理 | 收到取消通知 |
| 执行异常 | 区分可隔离的请求异常与引擎故障 | 所有受影响的等待者收到异常 |

## 3. 怎样验证慢用户不会卡住其他请求？

用一个假阶段交错产生 A1、B1、A2、B2。暂停 A 的消费者，让 A 的有界队列填满。`dispatch_messages()` 对超出缓冲上限的请求报告 `asyncio.QueueFull`，引擎随后取消该请求，避免分发器阻塞或静默丢失音频。验证 B 能按序读到 B1、B2 和一次完成通知，再验证重复取消 A 不会重复释放资源。

在仓库根目录运行 `python -m pytest -q tests/test_engine_loop.py tests/test_async_omni.py`。接口用法见[异步用户接口](./user-interface-async)。这里关注后台驱动、终态和资源回收。

---

上一篇 · [09 · KV Cache 与显存管理](./framework-kv-cache)

下一篇 · [11 · StageWorker 与物理执行（设计）](./framework-worker)
