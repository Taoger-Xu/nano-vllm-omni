---
pageClass: model-guide
---
# AsyncOmni 与请求生命周期

[用户接口设计](./user-interface) · 第 3 篇

源码定位 · [AsyncOmni](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/entrypoints/async_omni.py) · [EngineLoop](./framework-runtime) · [CPU 测试](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/tests/test_async_omni.py)

`AsyncOmni` 与[同步入口](./user-interface-sync)复用同一套 Pipeline 协议。异步入口运行期间独占编排器。以下接口已通过 CPU 测试，真实 GPU 异步推理待验证。

## 1. 为什么需要后台推理循环？

游客 A 正在听杭州介绍，游客 B 刚提交苏州的问题。A 的网络暂时变慢，B 仍应正常收到回答。同步流由调用方逐次取值推进，在线服务需要把推理进度与任意一位游客的读取速度分开。

```mermaid
flowchart TB
    A["请求 A · 杭州"] --> Q["请求队列"]
    B["请求 B · 苏州"] --> Q
    Q --> L["后台推理循环"]
    L --> O["Orchestrator.step()"]
    O --> R["按 req_id 分发事件"]
    R --> QA["输出队列 A"]
    R --> QB["输出队列 B"]
    O -.->|"仍有工作"| L
    style L fill:#e8edfa,color:#24385d
    style O fill:#e4f3ed,color:#205440
    style R fill:#fff1d6,color:#795313
```

后台循环在推理步之间接收新请求、处理取消，再将本轮事件按 ID 分发。无任务时等待唤醒。每条请求要有独立的队列容量限制，避免慢客户端堆积音频、耗尽内存。同步模型计算也需要与应用事件循环隔离。

## 2. 如何同时接待两位游客？

下面的函数接收已经装配好的 Pipeline。杭州需要边生成边交付，苏州只需要保存完整结果。

```python
import asyncio
from nano_vllm_omni import AsyncOmni
from nano_vllm_omni.models.qwen2_5_omni import Qwen25OmniRequest

async def serve(pipeline):
    async with AsyncOmni(pipeline) as omni:
        async def listen():
            request = Qwen25OmniRequest(prompt="介绍杭州")
            async for event in omni.stream(request, req_id="tour-a"):
                print(event.req_id, event.modality, event.chunk_idx)

        other = Qwen25OmniRequest(prompt="介绍苏州")
        _, result = await asyncio.gather(
            listen(), omni.generate(other, req_id="tour-b")
        )
        print(result.text)
```

`asyncio.gather()` 让两个调用可以并发等待。它们是否合并成一次模型前向计算，取决于底层调度器与请求兼容性。这里的 `await generate()` 交付完整结果，`async for` 逐事件读取。

## 3. 一段文字结束，整条请求也结束了吗？

```mermaid
flowchart TB
    Q["请求进入队列"] --> R["运行中"]
    R --> T["文字输出完成"]
    R --> A["音频输出完成"]
    T --> F{"必要阶段均完成且无在途输入？"}
    A --> F
    F -->|"是"| D["完成并通知消费者"]
    F -->|"否"| W["等待其余输出"]
    Q -->|"取消"| C["取消并清理"]
    R -->|"取消"| C
    R -->|"异常"| E["通知失败并清理"]
    style R fill:#e8edfa,color:#24385d
    style D fill:#e4f3ed,color:#205440
    style C fill:#fff1d6,color:#795313
```

生成文字和语音的请求必须等到最后一块语音交付。若未来允许只生成文字，就只等待实际启用的输出分支。运行时应按请求判断完成条件，入口收到完成通知后结束对应的迭代。其他请求是否仍在运行不影响这个决定。

## 4. 取消一条请求与关闭整个服务有什么区别？

游客 A 断开连接时，连接管理代码可以通过已知的 ID 发送取消请求。

```python
await omni.abort("tour-a")
```

| 操作 | 作用范围 | 需要保证的行为 |
|---|---|---|
| `abort("tour-a")` | A 的请求 | 停止后续调度、释放该请求状态、唤醒等待者，B 继续运行 |
| `await omni.shutdown()` 或退出 `async with` | 整个异步入口 | 停止接收新请求，处理未完成请求，等待后台任务退出 |

省略 `req_id` 时入口会生成唯一 ID。显式 ID 在请求存活期间必须唯一。`await omni.abort(req_id)` 等待后台释放该请求的 ID 和并发名额。多个调用方可以同时等待同一条请求，取消其中一个等待任务不会中断其他等待。取消生效后消费者收到 `asyncio.CancelledError`。当前计算步可能先执行完毕，已完成的请求保留结果。

## 5. 只读第一块时，如何提前关闭流？

`stream()` 在首次迭代时提交。提前退出请使用 `aclosing`，保证离开代码块时关闭生成器并取消尚未完成的计算。

```python
from contextlib import aclosing

async with AsyncOmni(pipeline) as omni:
    async with aclosing(omni.stream(request)) as events:
        async for event in events:
            if event.modality == "audio":
                break
```

也可以显式调用 `await omni.start()`，并在 `finally` 中执行 `await omni.shutdown()`。关闭后需要创建新实例。默认允许 256 个在途请求，每条请求最多缓冲 64 个数据事件，分别由 `max_requests` 和 `max_outputs` 控制。达到在途请求上限时，新请求会立即收到 `asyncio.QueueFull`。如果单条流的消费者读取过慢，输出队列溢出时只取消这条请求。消费者可以读完已缓冲的事件，随后收到 `asyncio.QueueFull`。此时可以复用原 ID。

同步和异步入口都要调用同一套模型转换逻辑。继续阅读 [第 4 篇 · Pipeline 契约与内部实现](./architecture#protocol)。
