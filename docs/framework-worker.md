---
pageClass: model-guide
description: "阶段逻辑和设备资源怎样分工？"
---

# StageWorker 与物理执行

[推理框架层设计](./framework-overview) · 第 11 篇

源码定位 · [stages/base.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/base.py) · [stages/ar/ar_stage.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/ar/ar_stage.py)

::: info 设计方案
以下内容讨论目标架构与验证方法。源码链接指向当前单卡同步实现。
:::

把 Thinker 移到 GPU 0，把 Talker 放到 GPU 1。谁初始化设备？谁持有模型权重？一次执行失败后，谁负责清理仍在传输的数据？回答这些问题才能划清物理执行边界。

## 1. 当前的调用在哪里发生？

`Orchestrator.step()` 直接调用本进程中的 `stage.step()`。以 AR 为例，Stage 调用调度器再调用 Runner。单卡下这条路径短，异常沿原调用栈返回。若把阶段放入独立进程，调用方无法直接读取远端 Python 对象，任务提交和结果回收就需要分开。

```mermaid
flowchart TB
    O["Orchestrator · 管理阶段依赖"] -->|"提交工作"| C["执行端接口"]
    C --> L["本地执行 · 直接调用"]
    C -.-> W["候选 Worker · 独立进程"]
    L --> S["本地 Stage.step()"]
    W --> G["目标设备上的 Stage.step()"]
    G --> R["带请求和阶段标识的结果或错误"]
    S --> R
    R --> O
    style O fill:#e4f3ed,color:#205440
    style W fill:#fff1d6,color:#795313
    style C fill:#e8edfa,color:#24385d
```

## 2. 哪些状态跟着 Worker 走？

| 归属 | 需要维护的状态 |
|---|---|
| 编排器 | 阶段依赖、已提交工作、请求终态和下游路由 |
| Worker | 设备上下文、权重、阶段实例及其调度器和缓存 |
| Connector | 传输缓冲、就绪信号和缓冲释放时机 |

一种最小方案是让 Worker 持有完整的 Stage，保留现有 `BaseStage` 接口。编排器可缓存最近一次执行返回的就绪状态，减少跨进程轮询。逻辑阶段与设备无需一一对应，Talker 和 Token2Wav 也可以共用一个执行进程。

## 3. 先用 CPU 验证哪些行为？

让本地执行端和模拟远端执行端处理同样的两个分块，比较 `req_id`、块顺序和结束标记。随后延迟返回第 2 块，在等待期间取消请求。编排器应忽略迟到的结果，并回收在途缓冲。最后模拟 Worker 意外退出，确认所有受影响的请求都能结束等待。

仅把 `stage.step()` 包装成同步远程调用仍会让编排器等待。下一章讨论如何让两张卡同时拥有可执行任务。

---

上一篇 · [10 · Engine Loop 与异步运行时（设计）](./framework-runtime)

下一篇 · [12 · 双卡流水线并行（设计）](./framework-parallel)
