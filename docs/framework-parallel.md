---
pageClass: model-guide
description: "如何验证两张 GPU 的计算真的重叠？"
---

# 双卡流水线并行

[推理框架层设计](./framework-overview) · 第 12 篇

源码定位 · [connector.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/connector.py) · [orchestrator.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/orchestrator.py)

::: info 设计方案
以下内容讨论目标架构与验证方法。源码链接指向当前单卡同步实现。
:::

把模型分别加载到两张 GPU 可以分摊显存，但如果主线程每次都等待上一个阶段计算完毕，时间线上仍然只有一个阶段在工作。我们先选定一种可以验证的目标，观察不同请求能否跨阶段重叠执行。

## 1. 怎样划分 Qwen 的三个阶段？

```mermaid
flowchart TB
    subgraph G0["GPU 0"]
        T["Thinker · AR"]
    end
    T --> X["文字事件"]
    T --> C["0 → 1 · 传输 Talker 所需条件"]
    subgraph G1["GPU 1"]
        S["Talker · AR"] --> W["Token2Wav · Generation"]
    end
    C --> S
    W --> A["音频事件"]
    style T fill:#e8edfa,color:#24385d
    style C fill:#fff1d6,color:#795313
    style S fill:#e4f3ed,color:#205440
```

这是候选布局。先测两侧权重、缓存和峰值工作区能否放下，再统计 0 → 1 边的张量大小。跨卡传输需要明确目标设备、写入完成信号和源缓冲的释放时机。当前进程内 Connector 传递 Tensor 引用，不能仅靠改变 Stage 编号完成这些工作。

## 2. 哪两个任务可以重叠？

下表假设每个时间窗足够完成对应任务，忽略传输耗时，仅用于展示依赖关系。

| 时间窗 | GPU 0 | GPU 1 |
|---|---|---|
| 1 | Thinker A | 等待 A 的输入 |
| 2 | Thinker B | Talker 与 Token2Wav 处理 A |
| 3 | Thinker C | Talker 与 Token2Wav 处理 B |
| 4 | 空闲 | 完成 C 的音频 |

关键是第 2 个时间窗。A 的条件就绪后，GPU 1 可以处理 A，GPU 0 继续计算 B。若只有一个请求且下游必须等待完整输入，这种跨请求重叠就不会出现。单请求提前出声还取决于对应阶段能否消费分块。

## 3. 如何证明有效？

1. 固定模型、精度、输入长度、采样条件和并发数，预热后比较单卡、双卡串行和双卡允许重叠三组运行。
2. 先验证请求归属、文字和音频完整性，再检查取消后的显存与缓冲是否释放。
3. 记录首文字延迟、首音频延迟、整批吞吐和每张卡的显存峰值。用 GPU 时间线核对 Thinker B 与 A 的语音计算是否有交集，单看主机调用耗时无法确认重叠。

若两侧计算分别耗时 40 ms 和 60 ms，忽略通信的理想稳态下，每 60 ms 才能完成一条请求。首条仍需约 100 ms。这里的数字只用于演算，实际收益需要双卡测量。

进入第四部分，可以沿两条路径继续。读 [Qwen2.5-Omni](./Qwen2.5-Omni-3B) 观察两个 AR 阶段如何与声码器协作，或读 [LingBot-World](./LingBot-World) 研究视频块之间需要保留哪些状态。

---

上一篇 · [11 · StageWorker 与物理执行（设计）](./framework-worker)

下一篇 · [第四部分 · 模型接入实战](./Qwen2.5-Omni-3B-practice)
