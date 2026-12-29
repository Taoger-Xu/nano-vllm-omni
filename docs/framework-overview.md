---
pageClass: model-guide
description: "为什么一个 forward() 管不了整条流水线？"
---

# 从 Model 到 Stage，再到 Orchestrator

[推理框架层设计](./framework-overview) · 第 1 篇

源码定位 · [stages/base.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/base.py) · [orchestrator.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/orchestrator.py)

运行 `omni.generate(request)` 时，Thinker 已经生成了“杭州”，扬声器却还没有声音。要判断程序是否卡住，先看三个问题。Thinker 还在生成吗？Talker 收到输入了吗？声码器攒够一块音频码了吗？

## 一次前向计算能回答什么？

`Model.forward()` 处理本次输入。要接着生成下一个 Token，程序还得记住每条序列已生成的内容、缓存位置和停止条件。`ARStage` 把这些状态与调度、模型执行组织在一起。调用方只需用 `step()` 请求它向前推进一轮。

```mermaid
flowchart TB
    U["Omni._run()"] -->|"提交请求"| O["Orchestrator"]
    O -->|"推进各阶段"| T["Thinker · ARStage"]
    O --> S["Talker · ARStage"]
    O --> W["Token2Wav · GenStage"]
    T -.->|"文本与条件经处理后传递"| S
    S -.->|"音频码分块"| W
    T --> X["文字事件"]
    W --> Y["音频事件"]
    style O fill:#e4f3ed,color:#205440
    style T fill:#e8edfa,color:#24385d
    style W fill:#fff1d6,color:#795313
```

实线表示调度或事件交付，虚线表示阶段之间的数据依赖。Thinker 无需知道下游有几个消费者。编排器根据配置把同一份阶段输出交给用户和下游处理器。

## 两个 step()，断点应该打在哪里？

| 观察位置 | 一次调用能回答的问题 | 返回值 |
|---|---|---|
| `stage.step()` | 当前阶段为哪些请求算出了结果？ | `list[StageOutput]` |
| `orchestrator.step()` | 这一轮跨阶段调度产生了哪些用户可见事件？ | `list[OmniOutput]` |
| `next(omni.stream(...))` 的首次取值 | 为拿到首个事件推进了多少轮？ | 一个 `OmniOutput`，或迭代结束 |

调试时先保存 `events = omni.stream(request)`，再反复执行 `next(events)`。同一轮可以产生多个事件，所以第二次取值可能直接返回，也可能需要推进多轮。第 5 章用两个 CPU 阶段复现一次空输出。

## 运行时到底在哪里？

`Pipeline` 把阶段和连接装配起来。请求到达后，队列、缓存、分块缓冲和完成状态持续变化。维护这些状态并推进执行的机制合起来就是运行时。当前同步入口驱动生成器，编排器遍历阶段，阶段内部选择本轮任务。暂停消费时，这条调用链也暂停调度。

## 本部分阅读路线

第 1～9 章对照已有实现。第 10～12 章从单卡同步实现出发，讨论尚待实现的设计。

| 章节 | 要回答的问题 |
|---|---|
| [01 · 从 Model 到 Stage，再到 Orchestrator](./framework-overview) | 为什么一个 forward() 管不了整条流水线？ |
| [02 · Pipeline 与 StageConfig](./framework-pipeline) | 谁定义阶段依赖，谁装配实例？ |
| [03 · 数据契约与请求生命周期](./framework-contracts) | 文字结束后为什么还要等待音频？ |
| [04 · Stage 的统一执行抽象](./framework-execution) | 三种计算范式如何共用 step()？ |
| [05 · Orchestrator 与多阶段编排](./framework-orchestrator) | 一轮没有输出，为什么还要继续运行？ |
| [06 · Connector 与 StageInputProcessor](./framework-transfer) | 如何把七个音频码分成三块并保留左上下文？ |
| [07 · Scheduler 与连续批处理](./framework-scheduler) | 新请求如何加入下一轮计算？ |
| [08 · ModelRunner 与模型执行](./framework-runner) | 一批变长序列如何得到各自的下一个 Token？ |
| [09 · KV Cache 与显存管理](./framework-kv-cache) | 900 MiB 能容纳多少个 KV 块？ |
| [10 · Engine Loop 与异步运行时（设计）](./framework-runtime) | 用户暂停读取时谁继续推进推理？ |
| [11 · StageWorker 与物理执行（设计）](./framework-worker) | 阶段逻辑和设备资源怎样分工？ |
| [12 · 双卡流水线并行（设计）](./framework-parallel) | 如何验证两张 GPU 的计算真的重叠？ |

---

上一篇 · [用户接口设计](./user-interface)

下一篇 · [02 · Pipeline 与 StageConfig](./framework-pipeline)
