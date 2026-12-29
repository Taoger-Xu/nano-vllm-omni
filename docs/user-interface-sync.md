---
pageClass: model-guide
---
# Omni 与同步推理

[用户接口设计](./user-interface) · 第 2 篇

导览应用有三种任务。给一位游客生成完整回答，提前录制多个城市的介绍，或者生成一段就播放一段。下面的示例复用[第一篇创建的 `omni` 和 `request`](./user-interface)。

## 1. 如何选择调用方式？

```mermaid
flowchart TB
    A["这次调用需要什么？"] --> B{"需要提前消费输出吗？"}
    B -->|"需要"| S["stream · 逐事件读取"]
    B -->|"等完整结果"| C{"有几条输入？"}
    C -->|"一条"| G["generate · 单个 Result"]
    C -->|"多条"| M["generate_batch · 按输入顺序返回列表"]
    style S fill:#fff1d6,color:#795313
    style G fill:#e4f3ed,color:#205440
    style M fill:#e8edfa,color:#24385d
```

**同步**描述谁推进计算。调用 `generate()` 时，当前调用会持续推进推理，直到完整结果可用。遍历 `stream()` 时，每次向迭代器取下一个事件，调用方也可能等待模型计算。

**流式**描述何时交付结果。同步脚本同样可以在整段语音生成完之前拿到第一块音频。

## 2. 怎样为三个城市批量生成导览？

```python
cities = ["杭州", "苏州", "南京"]
requests = [
    Qwen25OmniRequest(prompt=f"用两句话介绍{city}", speaker="Chelsie")
    for city in cities
]
results = omni.generate_batch(requests)

for city, answer in zip(cities, results):
    print(city, answer.req_id, answer.text)
```

假设南京的回答最短，它可以先算完，但 `results[0]` 仍然属于杭州。入口为每条请求分配 ID，按 ID 收集事件，最后按提交顺序构造结果。整批返回时，最慢的请求也已经结束。

## 3. 怎样拿到第一块音频就停止？

有时只想检查音色。用 `closing` 包住生成器，提前退出时也能清理剩余计算。

```python
from contextlib import closing

with closing(omni.stream(request)) as events:
    for event in events:
        if event.modality == "audio" and event.audio is not None:
            print("首块采样点数", event.audio.numel())
            break
```

若要播放整段，连续消费音频块直到迭代结束。文本事件上的 `finished=True` 只表示对应阶段完成，后面仍可能收到语音。

### 如何读取增量文字？

Qwen 的文本事件保留本次新增的 `token_ids`，`text` 只包含新解码的文字。一个汉字或表情可能跨多个 Token，字节尚未收齐或只收到特殊 Token 时，`text` 可以是空字符串。继续读取后面的事件即可。

```python
for event in omni.stream(request):
    if event.modality == "text" and event.text:
        print(event.text, end="", flush=True)
```

`Omni` 在每条流开始时向支持 `StreamingTextPipeline` 的模型申请独立解码器。关闭流会释放未完成的字符。音频事件直接交付，完整结果仍由 `build_result()` 聚合。

## 4. 为什么已经开启分块，还要调用 stream？

| 控制项 | 影响范围 | 可以观察到的区别 |
|---|---|---|
| 加载时的 `async_chunk=True` | 模型阶段之间 | 下游可以提前处理已经就绪的数据块 |
| 调用时的 `stream(request)` | 框架到应用 | 每产生一个可交付事件，应用就可以消费它 |

两者可以独立选择。例如，开启分块后调用 `generate()`，应用仍然只拿到一份完整结果。若在同步流里执行耗时的播放操作，下一轮推理也会被推迟。可以先把音频块交给独立播放器，再继续迭代。

当前入口独占编排器。若杭州的流仍在运行，不能直接用同一个入口启动苏州请求。在线服务如何让两位游客独立等待？继续阅读 [第 3 篇 · AsyncOmni 与请求生命周期](./user-interface-async)。
