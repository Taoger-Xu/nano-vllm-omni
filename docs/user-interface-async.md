---
pageClass: model-guide async-guide
description: 从两个并发请求出发，追踪 AsyncOmni 如何提交请求、分发输出、取消计算，并用 Qwen2.5-Omni 在 L4 上验证结果。
---

# AsyncOmni 与异步推理

[用户接口设计](./user-interface) · 第 3 篇

在[同步篇](./user-interface-sync#nested-generators)里，用户通过 `next()` 向生成器取下一个事件。现在把杭州导览交给 A 流式播放，同时为 B 生成一份完整的北京导览。如果 A 播放第一块音频需要 240 ms，B 也得等 240 ms 才能继续生成吗？

**只要应用事件循环能继续分发消息，B 就可以继续生成。** `EngineLoop` 在独立线程上推进推理，A 和 B 各自从队列中读取输出。暂停读取、暂停整个事件循环和取消请求，会产生三种不同的结果。

想先运行代码，可以直接看[第 3 节](#usage)。想追踪数据流，可以从[第 4 节的架构图](#architecture)开始。[第 14 节](#l4)给出了同一对请求在 NVIDIA L4 上的验证结果。

## 源码阅读指南

| 文件 | 带着什么问题读 |
|---|---|
| [async_omni.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/entrypoints/async_omni.py) | `generate()` 和 `stream()` 如何共享一次请求的创建与清理？ |
| [engine_loop.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/engine_loop.py) | 谁接收命令、推进计算、释放 ID？ |
| [client_request_state.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/entrypoints/client_request_state.py) | `dispatch_messages()` 怎样把输出送进正确的队列？ |
| [request.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/request.py) | 每条请求何时完成？终态如何表示？ |
| [orchestrator.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/orchestrator.py) | `step()` 如何推进多个阶段并记录消息？ |
| [pipeline.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/pipeline.py) | 哪些输入转换与结果聚合逻辑由模型提供？ |
| [payload.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/payload.py) | `StagePayload` 和 `OmniOutput` 分别在哪里使用？ |

## 第一部分 · 为什么需要异步推理

### 1. 从 Omni 到 AsyncOmni

<a id="_1-为什么需要后台推理循环"></a>

```python
for output in omni.stream(request):
    play(output)
```

同步流在 `yield` 处把控制权交给 `play()`。用户再次取值时，生成器先交付本轮剩余事件，必要时才调用下一次 `step()`。如果 `play()` 一直没有返回，这条调用链就无法发起下一轮调度。同一个 `Omni` 也会拒绝重叠的推理调用。

```mermaid
flowchart TB
    subgraph S["Omni · 调用方推进"]
        U["用户调用 next()"] --> G["stream → _run"]
        G --> R["run_until_complete()"]
        R -->|"需要更多事件"| P["step()"]
        P --> R
        R -.->|"逐层 yield"| U
    end
    subgraph T["AsyncOmni · 后台推进"]
        L["EngineLoop"] --> O["step()"]
        O -.->|"继续调度"| L
        O -->|"分发事件"| Q["独立输出队列"]
        Q -->|"await queue.get()"| V["用户读取"]
    end
    style U fill:#e8edfa,color:#24385d
    style L fill:#e4f3ed,color:#205440
    style Q fill:#fff1d6,color:#795313
```

在线服务需要允许 B 中途加入、A 暂停读取、任意一方单独退出。设计的关键是把两件事分开。**后台循环决定何时推进下一轮计算，用户决定何时读取下一条事件。**

### 2. 理解 Python 异步编程

先用一个只有两条消息的例子理解 `async for` 到底在等什么。这个实验只需要 Python。

```python
import asyncio

async def produce(queue):
    await asyncio.sleep(0.01)
    await queue.put("杭州")
    await queue.put(None)

async def outputs(queue):
    while True:
        item = await queue.get()
        if item is None:
            return
        yield item

async def main():
    queue = asyncio.Queue()
    task = asyncio.create_task(produce(queue))
    async for text in outputs(queue):
        print(text)
    await task

asyncio.run(main())
```

在 Colab 中，事件循环已经启动。把最后一行换成 `await main()` 即可。

1. **协程与任务。** 调用 `produce(queue)` 创建协程对象。`create_task()` 把它交给事件循环调度。
2. **等待与恢复。** 队列为空时，`await queue.get()` 暂停当前任务，事件循环可以运行生产者。若队列已有数据，读取可能立即完成。
3. **异步生成器。** `async def` 中包含 `yield` 时，调用会得到异步生成器。`async for` 反复等待它的 `__anext__()`，直到迭代结束。示例用 `None` 表示结束，框架用带状态的 `OutputMessage` 区分完成、取消和失败。
4. **并发等待。** `asyncio.gather(a(), b())` 调度两个协程并汇总结果。返回顺序与传参顺序相同，实际完成顺序可以不同。

如果把 `await asyncio.sleep(...)` 换成耗时的同步函数，执行期间同一线程的其他协程也会等待。给 `orchestrator.step()` 外面加一层 `async def` 仍然会占用应用线程。这正是 `EngineLoop` 使用独立线程的原因。

### 3. AsyncOmni 的用户接口 {#usage}

<a id="_2-如何同时接待两位游客"></a>

#### 3.1 加载一次模型，同时服务两个请求

下面的脚本在仓库根目录运行，需要能加载 Qwen2.5-Omni-3B 的 GPU 和模型依赖。A 流式读取文本与音频，B 等待完整结果。两者共用一个入口。

```python
import asyncio
from contextlib import aclosing
from nano_vllm_omni import AsyncOmni
from nano_vllm_omni.models.qwen2_5_omni import (
    Qwen25OmniPipeline, Qwen25OmniRequest,
)

pipeline = Qwen25OmniPipeline.from_pretrained(
    "Qwen/Qwen2.5-Omni-3B", device="cuda:0", async_chunk=True,
)
a = Qwen25OmniRequest(prompt="请用一句话介绍杭州。")
b = Qwen25OmniRequest(prompt="请用一句话介绍北京。")

async def listen(omni):
    async with aclosing(omni.stream(a, req_id="tour-a")) as events:
        async for event in events:
            if event.modality == "text" and event.text:
                print(event.text, end="", flush=True)
            elif event.modality == "audio" and event.audio is not None:
                print("音频采样点", event.audio.numel())

async def serve():
    async with AsyncOmni(pipeline) as omni:
        _, result = await asyncio.gather(
            listen(omni),
            omni.generate(b, req_id="tour-b"),
        )
        print(result.text, result.audio.shape, result.sample_rate)

asyncio.run(serve())
```

Colab 中用 `await serve()` 替换最后一行。`gather()` 等待两项任务都完成，所以最后的 `print` 可能晚于 B 实际完成的时间。希望 B 一完成就显示结果，可以把打印放进负责 B 的协程。

#### 3.2 单请求、并发与流式如何选择？

以下片段都放在已启动的 `async with AsyncOmni(pipeline) as omni:` 内，按需替换上例的调用部分。

```python
# 只需要一个完整结果
result = await omni.generate(a)

# 两条独立请求，各自返回完整结果
hangzhou, beijing = await asyncio.gather(
    omni.generate(a), omni.generate(b),
)

# 每收到一条事件就处理一次
async for event in omni.stream(a):
    print(event.req_id, event.modality, event.chunk_idx)
```

| 需求 | 选择 | 由谁决定 |
|---|---|---|
| 等待时还能服务其他用户 | `await omni.generate(a)` | 应用事件循环调度协程 |
| 多条请求同时在途 | `asyncio.gather(...)` | 各协程分别提交请求 |
| 提前拿到部分结果 | `async for ... in omni.stream(a)` | 入口逐条交付已有事件 |
| 让下游阶段提前开始 | `async_chunk=True` | 流水线按处理器的分块策略传递输入 |

`Omni.generate_batch([a, b])` 一次接收整批输入。`gather()` 中的两个调用独立提交，可能在不同调度轮次进入引擎。它们能否合并为一次前向计算取决于 Stage 调度器。即使使用 `stream()`，若模型只在最后产生一次音频，用户仍只能收到一块音频。

#### 3.3 取消、提前退出和手动关闭

| 使用习惯 | 写法 |
|---|---|
| 连接断开，已知在途请求 ID | `await omni.abort("tour-a")` |
| 应用持有生成任务 | `task.cancel()` 后等待任务退出 |
| 只取第一块音频 | 用 `aclosing` 包住流，读到目标事件后 `break` |
| 服务框架管理启动和退出 | 启动时 `await omni.start()`，退出时 `await omni.shutdown()` |

[第 8 节](#lifetime)展开入口的启动和关闭，[第 11 节](#cancel)给出三种请求清理方式的完整示例。

## 第二部分 · 异步推理的核心抽象

### 4. AsyncOmni 的整体架构 {#architecture}

从上到下追踪一次请求。图的上端和下端是同一个应用事件循环，中间是独占编排器的推理线程。

```mermaid
flowchart TB
    subgraph App["应用线程 · 提交"]
        A["A · stream()"] --> UI["AsyncOmni"]
        B["B · generate()"] --> UI
    end
    UI --> Q["命令队列 SimpleQueue"]
    subgraph Worker["推理线程 · EngineLoop"]
        L["_tick()"] --> O["Orchestrator.step()"]
        O --> S["Thinker / Talker / Token2Wav"]
        S -->|"阶段产生输出"| M["取出消息并发布"]
    end
    Q --> L
    M -->|"call_soon_threadsafe"| D
    subgraph Client["应用线程 · 交付"]
        D["dispatch_messages()"] -->|"tour-a"| QA["A 的输出队列"]
        D -->|"tour-b"| QB["B 的输出队列"]
        QA --> GA["逐条读取"]
        QB --> GB["收集事件"]
    end
    style UI fill:#e8edfa,color:#24385d
    style Q fill:#fff1d6,color:#795313
    style L fill:#e4f3ed,color:#205440
    style D fill:#fff1d6,color:#795313
```

| 执行位置 | 负责的工作 | 这样安排的原因 |
|---|---|---|
| 应用事件循环 | 注册请求、处理分发回调、读取 `asyncio.Queue`、增量解码 | 每条队列都由创建它的事件循环操作 |
| 后台推理线程 | `prepare_request()`、`submit()`、`step()`、`abort()` | 所有改变编排器状态的操作按顺序执行 |
| 默认线程池 | `generate()` 收齐事件后调用 `build_result()` | 完整解码和拼接音频时，应用仍能分发其他请求的消息 |

`AsyncOmni` 启动后独占编排器。同一时间用另一个入口推进同一条流水线，可能把一条请求的消息交给另一个调用方。编排器通过所有权检查拒绝这种访问。服务通常在启动时创建一个入口，所有连接复用它。

### 5. 请求状态与生命周期

<a id="_3-一段文字结束-整条请求也结束了吗"></a>

A 已经收到最后一个文本事件，B 还在生成，A 的音频也在途中。全局的 `has_pending()` 只能说明引擎还有工作。要决定 A 能否返回，需要单独记录 A 的进度。

```mermaid
flowchart TB
    ID["同一个 req_id"] --> C["ClientRequestState"]
    ID --> I["_InFlight"]
    ID --> O["OrchestratorRequestState"]
    C --> C1["用户还能读到什么？"]
    I --> I1["ID 和名额可以复用吗？"]
    O --> O1["哪些阶段仍在工作？"]
    style C fill:#e8edfa,color:#24385d
    style I fill:#fff1d6,color:#795313
    style O fill:#e4f3ed,color:#205440
```

| 状态 | 关键字段 | 存活到什么时候 |
|---|---|---|
| `ClientRequestState` | `req_id`、`submitted_at`、`_queue`、`_status` | 分发器收到终态后移除映射，消费者仍可读取已缓冲的事件 |
| `_InFlight` | `client`、`cancelled`、`released` | 后台终态送达或引擎退出，释放 ID 和并发名额 |
| `OrchestratorRequestState` | `required_stage_ids`、`active_stage_ids`、`finished_stage_ids`、`pending_transfers` | 编排器结束该请求的调度 |

`RequestStatus` 用 `WAITING`、`RUNNING` 表示等待和运行，用 `FINISHED`、`ABORTED`、`FAILED` 表示三种终态。输入转换可能在编排器注册请求前失败，客户端仍须收到失败通知。

#### Thinker 的最后一个 token 到达后，为什么流还没结束？

Qwen2.5-Omni 的 Thinker 交付文本，Talker 生成音频码，Token2Wav 再把音频码还原成波形。文本事件上的 `output.finished` 只说明该阶段已经完成。`request.py` 中的 `can_finish` 还要检查整条请求。

```python
return (
    self.status == RequestStatus.RUNNING
    and self.required_stage_ids <= self.finished_stage_ids
    and not self.active_stage_ids
    and self.pending_transfers == 0
)
```

这里的 `<=` 表示集合包含关系。即使所有对用户可见的输出阶段都已完成，编排器仍要确认必要阶段全部结束、没有活跃阶段、没有等待传递的数据。这样就不会漏掉最后一块音频。

```mermaid
sequenceDiagram
    participant T as Thinker
    participant W as Token2Wav
    participant O as 编排器
    participant Q as A 的队列
    T->>O: 最后一个文本事件
    O->>Q: text · finished=True
    Note over O,Q: 音频仍在生成，继续消费
    W->>O: 最后一块音频
    O->>Q: audio · finished=True
    O->>O: 检查 can_finish
    O->>Q: FINISHED
    Note over O,Q: 用户还可以继续读完队列中的事件
```

图中省略了跨线程分发。**阶段完成、请求终止、消费者读完缓冲**可以发生在三个不同的时间点。

### 6. OutputMessage 与独立输出队列

`OmniOutput` 描述一次生成的内容。如果请求在第一个 token 之前就失败，用户也必须被唤醒。`OutputMessage` 因此允许携带一条数据或一个终态。

```mermaid
flowchart TB
    M["OutputMessage · req_id"] --> D["output"]
    M --> T["status"]
    D --> O["OmniOutput"]
    T --> F["FINISHED"]
    T --> A["ABORTED"]
    T --> E["FAILED + error"]
    style M fill:#e8edfa,color:#24385d
    style D fill:#e4f3ed,color:#205440
    style T fill:#fff1d6,color:#795313
```

`dispatch_messages()` 按 `req_id` 查找消费者。假设引擎先后发出 `A1、B1、A2、B2、B 完成`，分发后两条队列各自保持原来的顺序。

```mermaid
flowchart TB
    M["A1 · B1 · A2 · B2 · B 完成"] --> D["dispatch_messages()"]
    D -->|"tour-a"| A["A1 → A2"]
    D -->|"tour-b"| B["B1 → B2 → FINISHED"]
    A --> S["stream() 交付事件后继续等待"]
    B --> G["generate() 开始聚合结果"]
    style D fill:#fff1d6,color:#795313
    style A fill:#e8edfa,color:#24385d
    style B fill:#e4f3ed,color:#205440
```

每个 `ClientRequestState` 只允许一个消费者同时读取。`outputs()` 等待 `self._queue.get()`，再根据消息内容决定下一步。

| 读到的消息 | `outputs()` 的行为 | 用户看到什么 |
|---|---|---|
| 数据 | `yield message.output` | 流式调用收到事件，完整调用暂存事件 |
| `FINISHED` | 结束迭代 | 流结束，或开始构建结果 |
| `ABORTED` | 抛出 `asyncio.CancelledError` | 调用被取消 |
| `FAILED` | 抛出消息携带的异常 | 调用方可以捕获具体错误 |

## 第三部分 · 从用户调用到后台计算

### 7. EngineLoop 与后台推理循环 {#engine-loop}

同步入口可在一批请求结束后退出 `_run()`。在线服务还要接待未来到达的用户，所以 `EngineLoop._run()` 的退出条件是收到停止信号或遇到无法继续运行的错误。

#### 7.1 为什么需要命令队列？

应用线程把用户意图写入线程安全的 `SimpleQueue`。后台线程在两轮计算之间读取命令，避免请求在一次 `step()` 执行到一半时改变阶段状态。

| 命令 | 携带的信息 | 后台动作 |
|---|---|---|
| `SubmitRequest` | 原始请求、ID、取消信号 | 转换为 `StagePayload`，核对 ID 后提交 |
| `AbortRequest` | ID | 调用 `Orchestrator.abort()` 清理请求 |
| `Shutdown` | 唤醒信号 | 让空闲线程从阻塞读取中返回，配合 `_stop` 退出 |

#### 7.2 一轮 _tick() 做什么？

```mermaid
flowchart TB
    R["_run() 独占编排器"] --> S{"收到停止信号？"}
    S -->|"是"| X["清理剩余请求并退出"]
    S -->|"否"| I{"有活跃请求？"}
    I -->|"否"| W["阻塞等待首条命令"]
    I -->|"是"| C["非阻塞读取命令"]
    W --> H["处理本轮命令并取出消息"]
    C --> H
    H --> P{"仍允许调度且有待执行工作？"}
    P -->|"是"| O["执行一次 step()"]
    O --> D["drain_messages()"]
    D --> M["更新活跃 ID，发布本轮消息"]
    P -->|"否"| M
    M --> S
    style R fill:#e8edfa,color:#24385d
    style O fill:#e4f3ed,color:#205440
    style M fill:#fff1d6,color:#795313
```

`_run()` 在 `torch.inference_mode()` 和 `capture_messages()` 内循环调用 `_tick(active)`。每轮最多处理 `commands_per_step` 条命令，然后按需执行一次 `step()`。默认上限为 16，持续涌入的新命令不会无限推迟已有请求的下一步计算。

- **没有活跃请求时**，首条命令使用阻塞读取，线程可以休眠。
- **已有请求时**，命令队列为空也能继续推进计算。
- **只有命令、没有模型计算时**，仍可能产生取消或输入失败消息，必须照常发布。

#### 7.3 为什么后台线程要等待分发确认？

```mermaid
sequenceDiagram
    participant E as 推理线程
    participant L as 应用事件循环
    participant Q as 请求队列
    participant U as 用户协程
    E->>L: call_soon_threadsafe 调度 _deliver
    L->>Q: put_nowait 写入消息
    L-->>E: ack.set_result(None)
    E->>E: 可以开始下一轮
    U->>Q: await queue.get()
    Q-->>U: 返回已缓冲事件
```

`_publish()` 把 `_deliver()` 安排到应用事件循环中执行。`_deliver()` 记录耗时、按 ID 分发、处理终态和溢出，再通过 `Future` 确认这一批消息已处理。后台最多保留一个等待确认的批次。

这也回答了开篇的问题。A 使用 `await asyncio.sleep(0.24)` 模拟播放时，事件循环仍能给 B 分发消息。若 A 直接调用 `time.sleep(0.24)`，整个事件循环会被阻塞，后台也可能卡在等待确认的位置。实际播放应使用异步接口，或把阻塞操作交给 `asyncio.to_thread()`。

线程所有权和消息传递的进一步实现见[《Engine Loop 与异步运行时》](./framework-runtime)。

### 8. AsyncOmni 的初始化与关闭 {#lifetime}

`__init__()` 保存 Pipeline 并构造 `EngineLoop`。进入 `async with` 时，`__aenter__()` 才调用 `start()`。此时入口绑定当前事件循环、启动线程，等待线程取得编排器所有权并发出就绪通知。`is_running` 可用于检查入口是否接受请求。

```python
async def serve_once(pipeline, request):
    omni = AsyncOmni(pipeline)
    await omni.start()
    try:
        return await omni.generate(request)
    finally:
        await omni.shutdown()
```

这段代码展开了 `async with` 的主要操作。长期运行的服务可以把 `start()` 和 `shutdown()` 分别放到应用启动与退出的回调中。

```mermaid
flowchart TB
    C["CREATED"] -->|"启动就绪"| R["RUNNING"]
    C -->|"启动失败"| F["FAILED"]
    R -->|"后台异常"| F
    R -->|"shutdown()"| S["STOPPING"]
    C -->|"未启动就关闭"| S
    F -->|"shutdown()"| S
    S -->|"等待线程退出"| T["STOPPED"]
    style R fill:#e4f3ed,color:#205440
    style F fill:#fff1d6,color:#795313
    style T fill:#e8edfa,color:#24385d
```

关闭时停止接收请求，唤醒空闲线程，清理仍在执行或等待准入的请求，并等待线程退出。关闭操作可以重复执行，已经关闭的入口无法重新启动。要再次运行需创建新的 `AsyncOmni` 实例。

### 9. 请求提交与 _request()

`generate()` 和 `stream()` 共用下面这段代码。这里省略了类型注解。

```python
@asynccontextmanager
async def _request(self, request, req_id):
    client = self._engine.submit(
        request, uuid4().hex if req_id is None else req_id
    )
    try:
        yield client
    finally:
        await self._engine.abort_and_wait(client.req_id, expected=client)
```

1. **确定 ID。** 省略 `req_id` 时生成 UUID。应用希望按连接取消请求时，可以自己指定 ID。在途请求不能重名。
2. **注册消费者。** `submit()` 创建 `ClientRequestState` 和 `_InFlight`，再将命令放入队列。返回 `client` 时，后台可能还没有转换输入。收到终态前不要修改已提交的请求对象。
3. **交出客户端状态。** `@asynccontextmanager` 把异步生成器包装成上下文管理器。`yield client` 只执行一次，它给 `async with ... as client` 绑定变量。推理事件由后面的 `client.outputs()` 产生。
4. **离开作用域。** 正常完成、解码出错、任务取消或显式关流都会经过 `finally`。若后台已释放该请求，清理调用会直接返回。

为什么还要传 `expected=client`？假设旧流已经收到终态，用户还没读完缓冲。此时新请求可能使用相同的 ID。旧流稍后关闭时，`abort_and_wait()` 会检查当前记录是否仍指向旧的 `client`，避免误取消新请求。

### 10. generate() 与 stream() 如何复用推理逻辑？ {#consume}

```mermaid
flowchart TB
    A["_request()"] --> B["client.outputs()"]
    B --> G["generate()"]
    B --> S["stream()"]
    G --> E["依次收集 OmniOutput"]
    E --> P["收到 FINISHED 后 build_result()"]
    P --> R["Qwen25OmniResult"]
    S --> D["文本按需增量解码，音频直接交付"]
    D --> Y["yield OmniOutput"]
    style B fill:#e8edfa,color:#24385d
    style G fill:#e4f3ed,color:#205440
    style S fill:#fff1d6,color:#795313
```

#### 10.1 generate() 在哪里等待完整结果？

```python
async with self._request(request, req_id) as client:
    events = OmniRequestOutputs(client.req_id)
    async for output in client.outputs():
        events.append(output)
    events.total_s = perf_counter() - client.submitted_at
return await asyncio.to_thread(self.pipeline.build_result, events)
```

`generate()` 按交付顺序保存原始事件。正常终态让循环结束，随后才由模型拼接波形、解码完整文本并返回模型专属结果。失败或取消会中断迭代，调用方不会收到伪装成完整结果的半段回答。

`build_result()` 在默认线程池里运行，多条请求的结果聚合可能重叠。接入新模型时，应让聚合逻辑只操作本条请求的数据，避免多个调用共享可变缓冲区。

#### 10.2 两层异步生成器怎样传递一个事件？

```python
# stream() 内部，省略外层请求上下文
decode = (self.pipeline.create_text_decoder()
          if isinstance(self.pipeline, StreamingTextPipeline) else None)
async for output in client.outputs():
    if decode is not None and output.modality == "text":
        output.text = decode(output.token_ids, output.finished)
    yield output
```

调用 `omni.stream(a)` 只创建生成器。第一次执行 `anext(events)` 或进入 `async for` 时，才会提交请求并为这条流创建解码器。每个解码器独立保留未完整解出的 token，避免两条流的中文字符相互干扰。详见[同步篇的增量反分词](./user-interface-sync#detokenization)。

```mermaid
sequenceDiagram
    participant U as 用户 async for
    participant S as stream()
    participant C as outputs()
    participant Q as asyncio.Queue
    U->>S: 等待下一个事件
    S->>C: 等待下一条数据
    C->>Q: await get()
    Q-->>C: OutputMessage
    C-->>S: yield OmniOutput
    S->>S: 按需解码文本
    S-->>U: yield OmniOutput
```

两层生成器的控制权都从用户往下传，事件从队列往上返回。取一次 `anext()` 可能读到早已缓冲的事件，也可能等待后台推进多轮计算。它与 `step()` 没有一一对应关系。

## 第四部分 · 并发控制与资源管理

### 11. 如何取消一条请求？ {#cancel}

<a id="_4-取消一条请求与关闭整个服务有什么区别"></a>

#### 11.1 已知请求 ID，调用 abort()

下面用首个事件作为已提交的证据。在真实服务中，连接管理协程可以在收到断开通知后发起取消。

```python
async def cancel_after_first(omni, request):
    async with aclosing(omni.stream(request, req_id="tour-a")) as events:
        first = await anext(events)
        await omni.abort(first.req_id)
        try:
            async for event in events:
                print("取消前已缓冲", event.chunk_idx)
        except asyncio.CancelledError:
            print("请求已取消")
```

`abort()` 对不存在或已经结束的请求直接返回。若计算抢先完成，原结果仍然有效。取消生效时，消费者可能先读到已缓冲的数据，再读到 `ABORTED` 并抛出 `CancelledError`。

```mermaid
sequenceDiagram
    participant A as 应用协程
    participant L as 应用事件循环
    participant E as 推理线程
    participant O as 编排器
    A->>L: await abort(id)
    L->>L: 设置 cancelled，排入 AbortRequest
    L->>E: 下一轮读取命令
    E->>O: abort(id)
    O->>O: 清理 Stage、Connector 和 Processor
    O-->>E: ABORTED
    E-->>L: 发布终态
    L->>L: 移除在途记录，released.set()
    L-->>A: 取消等待结束
```

图中是已经进入编排器的请求。尚在排队的请求可以通过 `cancelled` 提前跳过输入转换。转换过程中收到取消，后台会在提交前再次检查。正在进行的 GPU 计算可能先执行完当前步，取消在调度边界生效。

`cancelled` 是跨线程的 `threading.Event`，表达取消意图。`released` 是应用侧的 `asyncio.Event`，通知等待者后台已经释放该 ID 和并发名额。多个协程可以同时等待释放，取消一个等待者不会影响其他等待者。

#### 11.2 持有任务，调用 task.cancel()

```python
async def generate_with_timeout(omni, request, timeout_s):
    task = asyncio.create_task(omni.generate(request))
    try:
        return await asyncio.wait_for(asyncio.shield(task), timeout_s)
    except asyncio.TimeoutError:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        raise
```

这里用 `shield` 让超时后的显式取消过程可见。日常使用可以直接写 `await asyncio.wait_for(omni.generate(request), timeout_s)`，超时会自动取消内部任务并等待它退出。任务在等待输出时被取消，`_request()` 的 `finally` 会发起后台清理。若任务还没开始执行，就没有已提交的请求需要回收。

#### 11.3 只读第一块音频，使用 aclosing()

<a id="_5-只读第一块时-如何提前关闭流"></a>

```python
async def first_audio(omni, request):
    async with aclosing(omni.stream(request)) as events:
        async for event in events:
            if event.audio is not None and event.audio.numel():
                return event.audio
```

`break` 和 `return` 会离开用户循环。`aclosing` 保证退出上下文时立即等待 `events.aclose()`，让生成器进入清理路径。取消 A 只影响 A。退出外层 `async with AsyncOmni(...)` 才会关闭整个入口，并清理其他未完成请求。

### 12. 背压与异常隔离

假设后台每 100 ms 交付一块音频，用户每 240 ms 才读取一块。持续生成时，尚未读取的音频会越积越多。框架同时限制在途请求数和每条请求的缓冲量。

```python
omni = AsyncOmni(
    pipeline,
    max_outputs=64,
    max_requests=256,
    commands_per_step=16,
)
```

| 默认值 | 限制对象 | 到达上限后的行为 |
|---|---|---|
| `max_requests=256` | 整个入口的在途请求 | 新请求立即收到 `asyncio.QueueFull` |
| `max_outputs=64` | 单条请求未读的数据事件数 | 再投递数据时标记该请求失败，并请求后台取消 |
| `commands_per_step=16` | 每轮处理的命令数 | 剩余命令留给后续轮次 |

`max_outputs` 按事件数计量。一块音频和一个文本事件各占一个位置，实际占用字节数可能相差很大。`generate()` 还会在队列外保留已读取的事件，直到完成聚合。

#### 为什么队列容量是 max_outputs + 1？

```mermaid
flowchart TB
    A["A 的数据位置已满"] --> X["下一条数据无法写入"]
    X --> F["预留位置写入 FAILED · QueueFull"]
    X --> C["通知后台清理 A"]
    F --> U["A 读完缓冲后收到异常"]
    C --> R["释放 A 的 ID 与名额"]
    B["B 的队列有空位"] --> V["B 继续接收事件"]
    style F fill:#fff1d6,color:#795313
    style R fill:#e8edfa,color:#24385d
    style V fill:#e4f3ed,color:#205440
```

最后一个位置专门留给终态。即使数据位置已满，消费者也能知道流为何结束。客户端可能先被标记为失败，后台稍后才清理完毕。`_request()` 退出时等待对应的在途记录释放，避免调用方在捕获队列溢出异常后立即复用 ID 却遇到旧请求。

#### 哪些错误会影响其他请求？

| 发生位置 | 处理范围 |
|---|---|
| 重复使用在途 ID、超过准入上限 | 拒绝本次提交，原请求继续 |
| 输入转换失败、流式解码失败、结果聚合失败 | 对应调用收到异常，其他请求可以继续 |
| `step()` 抛错且编排器已记录请求失败消息 | 后台分发已记录的失败消息，继续调度 |
| 后台出现无法归属到请求的致命错误 | 引擎进入 `FAILED`，唤醒尚未结束的等待者，拒绝新提交 |

可以直接复现以上边界。命令在仓库根目录执行，使用轻量 CPU 流水线，不下载模型。

```bash
python3 -m pytest -q tests/test_async_omni.py tests/test_engine_loop.py tests/test_client_request_state.py
```

重点阅读 [test_async_omni.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/tests/test_async_omni.py) 中的 `test_abort_waits_for_overflow_cleanup` 和 `test_mixed_requests_recover_capacity`。前者故意暂停后台清理，检查多个取消等待者何时返回。后者反复混合成功、取消、输入错误和聚合错误，验证下一轮还能用满并发名额。

## 第五部分 · 追踪请求与验证结果

### 13. 追踪一次完整的异步推理请求 {#lifecycle}

回到第 3 节的北京请求。`await omni.generate(b, req_id="tour-b")` 返回前，数据依次经历用户请求、阶段输入、阶段输出、用户事件和完整结果。

```mermaid
sequenceDiagram
    participant U as generate()
    participant C as 应用端与队列
    participant E as EngineLoop
    participant O as 编排器与阶段
    U->>C: submit(b, tour-b)
    C->>C: 注册 client 与在途记录
    C->>E: SubmitRequest
    C-->>U: 返回 client
    U->>C: 等待 outputs()
    E->>E: prepare_request(b, id)
    E->>O: submit(StagePayload)
    loop 每轮调度
        E->>O: step()
        O->>O: 阶段计算产生 StageOutput
        E->>O: drain_messages()
        O-->>E: 本轮 OutputMessage 列表
        opt 有待分发消息
            E->>C: 按 ID 分发
            C-->>E: 确认分发
        end
    end
    C-->>U: 依次读出 OmniOutput，遇 FINISHED 停止
    U->>U: 在线程池调用 build_result()
    Note over U,C: 调用方得到 Qwen25OmniResult
```

图中为节省空间合并了读队列的过程。实际上 `generate()` 从第一条消息到达起就持续收集，`FINISHED` 只负责结束迭代。后台循环也会在 B 完成后继续服务其他请求。

#### 两条请求交错时，谁先结束？

下表是一个示意调度顺序。A 在播放语音，B 中途加入并先完成。每轮可以产生零条、一条或多条用户事件。

| 调度轮次 | 后台分发 | A 的用户代码 | B 的用户代码 |
|---|---|---|---|
| 1 | A1 | 收到首块音频，异步播放 | 尚未提交 |
| 2 | A2、B1 | A2 留在队列 | 收集 B1 |
| 3 | B2、B 的 `FINISHED` | 仍在播放 | 聚合 B1、B2，返回完整结果 |
| 4 | A3、A 的 `FINISHED` | 继续读 A2、A3，随后结束 | 已返回 |

试着在 `listen()` 收到第一块音频后加入 `await asyncio.sleep(0.24)`，并在 B 的协程内部打印结果。可以观察到 A 暂停读取期间 B 仍能收到消息。若改为阻塞应用线程，则会影响所有请求的分发。

### 14. Qwen2.5-Omni 真权重验证 {#l4}

#### 14.1 如何复现？

[验证脚本](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/examples/validate_async_qwen25.py)对同一个 Pipeline 先执行同步基线，再启动异步入口。在已安装项目依赖和 `soundfile` 的 GPU 环境运行以下命令。

```bash
PYTHONPATH=. python3 examples/validate_async_qwen25.py \
    --model-path Qwen/Qwen2.5-Omni-3B \
    --output-dir ./audio
```

使用 [Colab Runner](https://colab.research.google.com/github/Taoger-Xu/nano-vllm-omni/blob/main/notebooks/colab_runner.ipynb) 时，先完成模型下载和仓库准备，在仓库根目录将 `--model-path` 换成 `/content/models/Qwen2.5-Omni-3B`。运行结束可以对照 `sync.wav`、`async.wav`、`stream.wav`。

| 实验项 | 本轮配置 |
|---|---|
| 硬件与软件 | 单张 NVIDIA L4，PyTorch 2.14.1+cu130，Transformers 5.24.1 |
| 模型 | [Qwen2.5-Omni-3B 权重版本](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/tree/f75b40e3da2003cdd6e1829b1f420ca70797c34e) |
| 精度 | Thinker、Talker 使用 BF16，Token2Wav 使用 FP32 |
| 输入 | “请用一句话介绍杭州。”和“请用一句话介绍北京。” |
| 生成配置 | Thinker 最多 24 个 token，Talker 最多 80 个 token，启用 `async_chunk`，随机种子 42 |
| 缓存 | Thinker 和 Talker 各 16 个 KV 块 |

#### 14.2 同步、异步和并发会改变文本吗？

| 对照组 | 本轮观测 |
|---|---|
| 同步单条与异步单条 | 杭州、北京各 24/24 个文本 token 一致 |
| 同步单条与同步批量 | 两条请求各 24/24 一致 |
| 同步批量与异步并发 | 按请求配对，两条各 24/24 一致 |
| 杭州流式与同步单条 | 拼接的 token 序列和增量解码后的全文均一致 |

这些结果比较的是同一实现的不同调用方式。它们只覆盖本次权重、精度和两条短输入，无法据此推断所有硬件、采样设置和批次都能逐 token 对齐。

#### 14.3 三块音频能否还原完整波形？

杭州请求的三种调用都得到 24 kHz 单声道音频，共 38,400 个采样点，时长 1.60 秒。流式调用依次收到以下三块数据。

| 块序号 | 采样点 | 对应的播放区间 |
|---|---:|---|
| 1 | 5,760 | 0～240 ms |
| 2 | 11,520 | 240～720 ms |
| 3 | 21,120 | 720～1,600 ms |

播放区间由采样点数计算，和用户实际收到音频的时间不同。将波形与同步输出逐点比较，异步完整结果最大绝对误差约为 `0.001030`，流式拼接结果约为 `0.000145`。三份波形长度相同，数值存在微小差异。短生成上限也可能截断导览内容。

#### 14.4 取消后可以立即复用 ID 吗？

脚本连续五次使用 `cancel` 作为 ID，读取首个事件后调用 `abort()`，继续读取直到收到 `CancelledError`。随后用相同 ID 生成北京导览，并与北京单请求基线对比。

| 观测点 | PyTorch 已分配显存 |
|---|---:|
| 取消实验前 | 12,350,790,656 字节 |
| 第 1～5 次取消后 | 每次均为 12,350,790,656 字节 |
| 整轮峰值 | 12,408,531,456 字节，约 11.56 GiB |

五次取消后均可复用 ID，采样点上没有观察到已分配显存持续增长。这里测量的是 `torch.cuda.memory_allocated()`，显存池预留量、进程总占用和长期服务中的内存变化仍需分别测量。

#### 14.5 时间主要花在哪里？

| 杭州单请求 | 首个文本事件 | 首个音频包 | 端到端 | RTF |
|---|---:|---:|---:|---:|
| `Omni.generate()` | 789 ms | 4.29 s | 8.86 s | 5.54 |
| `AsyncOmni.generate()` | 50 ms | 2.10 s | 6.66 s | 4.16 |

以上来自结果对象记录的事件到达时间。`generate()` 的调用方要等到最终结果返回才能使用音频。同步基线先运行，包含冷启动开销，两个入口的计时起点也不同。判断性能差异需要统一预热和计时方式，再重复测量。

`orchestrator.trace_summary()` 记录的本轮累计统计如下。

| Stage | 步数 | 累计耗时 | 平均每步 |
|---|---:|---:|---:|
| Thinker | 177 | 8.58 s | 48.46 ms |
| Talker | 564 | 16.12 s | 28.58 ms |
| Token2Wav | 21 | 31.70 s | 1,509.69 ms |

Token2Wav 占三阶段累计耗时约 56%。本轮异步完整结果的 RTF 为 4.16，即生成时间约为音频时长的 4.16 倍。流式交付让用户能提前收到首块音频，持续实时播放还需要更高的生成吞吐。

### 15. Omni 与 AsyncOmni 的设计总结

| 设计维度 | `Omni` | `AsyncOmni` |
|---|---|---|
| 谁推进计算 | 调用方迭代 `_run()` | 后台线程循环执行 `_tick()` |
| 何时加入请求 | 单次调用预先提交输入 | 各任务独立提交，可中途加入 |
| 怎样获取事件 | 同步生成器逐层 `yield` | 独立输出队列与异步生成器 |
| 如何返回完整结果 | 收集后直接调用 `build_result()` | 收集后在线程池调用 `build_result()` |
| 提前退出 | 关闭同步生成器 | `abort()`、取消任务或关闭异步流 |
| 运行周期 | 一次调用推进一条或一批请求 | 从 `start()` 到 `shutdown()`，可服务多轮请求 |

离线评测提前知道整批输入时，`generate_batch()` 能直接保留输入与结果的对应关系。在线服务需要让请求随时加入和退出时，使用长期运行的 `AsyncOmni`。是否要提前显示文本或播放音频，再由 `generate()` 和 `stream()` 决定。

两个入口复用相同的 Pipeline 协议、编排器和 Stage。下一篇[《Pipeline 契约与内部实现》](./architecture#protocol)继续追踪模型如何把 `Request` 转成 `StagePayload`，再把 `OmniOutput` 聚合为模型专属的 `Result`。

<style>
/* 小屏先显示完整图，点击放大后沿用站点的缩放控件。 */
.async-guide.model-guide .mermaid-flow > button svg {
  width: 100%;
}
</style>
