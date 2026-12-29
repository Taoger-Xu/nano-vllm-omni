---
pageClass: model-guide
description: "如何把七个音频码分成三块并保留左上下文？"
---

# Connector 与 StageInputProcessor

[推理框架层设计](./framework-overview) · 第 6 篇

源码定位 · [processor.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/processor.py) · [connector.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/connector.py)

Talker 每次可以生成一个音频码，声码器却希望看到一段连续的音频码。谁来决定积累多少个再交给下游？当两条语音同时生成时，又怎样保证它们不会拼在一起？

## 1. 一条阶段连接需要三种职责

```mermaid
flowchart TB
    A["上游 StageOutput"] --> P["Processor · 按请求积累、转换"]
    P -->|"零个或多个 StagePayload"| Q["Connector · 按阶段连接排队"]
    Q --> D{"该请求已进入下游阶段？"}
    D -->|"首次到达"| F["add_request()"]
    D -->|"后续分块"| G["update_request()"]
    style P fill:#fff1d6,color:#795313
    style Q fill:#e8edfa,color:#24385d
```

| 源码 | 管理的内容 | 建议观察的字段或方法 |
|---|---|---|
| [payload.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/payload.py) | 数据属于谁，要交给哪个阶段 | `req_id`、`stage_id`、`chunk_idx`、`is_finished` |
| [processor.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/processor.py) | 上游结果如何转换为下游需要的输入 | `process()`、`cleanup()` |
| [connector.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/connector.py) | 数据在哪里等待下游接收 | `put()`、`get_all()`、`drop_request()` |

默认的 `InProcessQueueConnector` 按源、目标阶段组成的连接维护队列。不同请求可以经过同一条连接，载荷保留各自的 `req_id`。编排器用请求 ID 和目标阶段 ID 一起判断首次加入或追加数据。

## 2. CPU 实验：七个音频码如何切成三块？

先把首块窗口设为 2，之后每块需要 4 个新码。每个后续窗口额外携带 1 个历史码，给解码器提供左侧上下文。实验直接调用通用分块处理器，用整数代替音频码。

```python
from nano_vllm_omni.payload import PayloadMetaKeys, StageOutput, StagePayload
from nano_vllm_omni.processor import TokenChunkRampProcessor

processor = TokenChunkRampProcessor(2, chunk_ramp=(2, 4), left_context=1)
for i in range(1, 8):
    payload = StagePayload("A", 1, token_ids=[i], is_finished=i == 7)
    output = StageOutput("A", 1, payload, finished=i == 7)
    for part in processor.process(output, async_chunk=True):
        context = part.metadata[PayloadMetaKeys.LEFT_CONTEXT_LEN]
        print(part.chunk_idx, part.token_ids, context, part.is_finished)
processor.cleanup("A")
```

```text
0 [1, 2] 0 False
1 [2, 3, 4, 5, 6] 1 False
2 [6, 7] 1 True
```

第一块在第 2 个码到达时交付。第二块的 2 已出现过，它提供历史上下文，新增的是 3 到 6。最后只剩一个新码 7，收到结束信号后立即发出尾块。生成波形时要裁掉历史部分对应的采样点，避免重复播放。

把 `async_chunk=True` 改成 `False` 再运行，观察输出要到第几个码才出现。此时处理器等上游结束，一次交付全部七个码。这里控制的是阶段之间的交付时机；应用使用 `stream()` 还是 `generate()` 则决定用户如何接收结果。

## 3. 如何定位缺块或串音？

1. 在 `process()` 前记录源阶段和 `req_id`，确认各请求使用独立缓冲。
2. 在 `put()` 前观察 `chunk_idx`、左上下文长度和尾块标志。窗口还没有攒满时，处理器可以返回空列表。
3. 在 `_deliver_incoming()` 检查首次提交与追加路径。取消请求后，要同时清掉队列里的载荷与处理器尚未发出的数据。

```bash
python -m pytest -q tests/test_stage_abstraction.py -k "sync_pipeline or async_chunk"
```

---

上一篇 · [05 · Orchestrator 与多阶段编排](./framework-orchestrator)

下一篇 · [07 · Scheduler 与连续批处理](./framework-scheduler)
