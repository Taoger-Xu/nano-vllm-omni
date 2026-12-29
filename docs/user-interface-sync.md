---
pageClass: model-guide
description: 从 Omni 的同步接口进入编排器，逐次追踪 next、step 和 yield 怎样把多阶段计算变成用户可读的事件流。
---

# Omni 与同步推理

[用户接口设计](./user-interface) · 第 2 篇

上一篇[《使用示例与核心抽象》](./user-interface)介绍了 Pipeline、Request、Omni 和 Result，也演示了 Python 生成器如何暂停和恢复。本篇从 `result = omni.generate(request)` 开始，沿着源码追踪一次同步推理。

`omni.stream(request)` 已经返回了第一个事件。你在循环体里停下来看变量，此时模型还会继续生成吗？再按一次“单步执行”，会不会触发新的 GPU 计算？

读源码时，可以带着五个问题。

1. `Omni`、`Pipeline` 和 `Orchestrator` 各自负责什么？
2. 用户传入的 `Qwen25OmniRequest` 怎样变成编排器接收的 `StagePayload`？
3. `generate()`、`generate_batch()` 和 `stream()` 怎样复用同一段推理逻辑？
4. 调用方取一次 `next()`，编排器会执行几次 `step()`？事件又怎样通过 `yield` 逐层返回？
5. 当一个用户暂停读取，另一个用户还要继续生成时，为什么需要 `AsyncOmni`？

## 源码阅读指南

先打开 **`entrypoints/omni.py`** 和 **`orchestrator.py`**。在前者的 `_run()` 里找到 `for output in self.orchestrator.run_until_complete()`，再跳到后者，看循环怎样把一次 `step()` 返回的列表拆成单个事件。

| 源码文件 | 重点看什么 | 阅读时要弄清的问题 |
| --- | --- | --- |
| [`examples/run_qwen25_omni.py`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/examples/run_qwen25_omni.py#L26) | `main()` | 应用如何装配模型并发起调用？ |
| [`entrypoints/omni.py`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/entrypoints/omni.py#L19) | `Omni`、`_Batch` | 谁分配请求 ID、消费事件、返回结果？ |
| [`pipeline.py`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/pipeline.py#L13) | `OmniPipeline`、`StreamingTextPipeline`、`OmniRequestOutputs` | 入口要求模型提供哪些能力？哪些是可选的？ |
| [`payload.py`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/payload.py#L41) | `StagePayload`、`StageOutput`、`OmniOutput` | 阶段输入、阶段输出和用户事件分别携带什么？ |
| [`orchestrator.py`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/orchestrator.py#L102) | `submit()`、`step()`、`run_until_complete()`、`abort()` | 谁推进计算、交付事件和取消请求？ |
| [`models/qwen2_5_omni/pipeline.py`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/models/qwen2_5_omni/pipeline.py#L436) | `Qwen25OmniPipeline` 的 `prepare_request()`、`create_text_decoder()`、`build_result()` | Qwen 如何转换输入、增量解码和聚合结果？ |

两个 `pipeline.py` 可以对照着读。根目录下的协议规定 `prepare_request()` 要返回 `StagePayload`，模型目录下的实现决定如何把具体请求装进这个对象。下图中的实线表示调用或数据传递，虚线表示协议约定。

```mermaid
flowchart TB
    A["run_qwen25_omni.py · main()"] --> B["entrypoints/omni.py · Omni"]
    B -->|"转换输入、聚合结果"| C["models/qwen2_5_omni/pipeline.py"]
    P["pipeline.py · OmniPipeline"] -.->|"约定模型方法"| C
    C --> D["payload.py · StagePayload"]
    D -->|"由 Omni 提交"| E["orchestrator.py · Orchestrator"]
    E --> F["payload.py · OmniOutput"]
    F -->|"逐个交付"| B
    style B fill:#e8edfa,color:#24385d
    style E fill:#e4f3ed,color:#205440
    style C fill:#fff1d6,color:#795313
```

::: details 展开追踪一次 generate(request) 的调用顺序

```mermaid
flowchart TB
    A["main()"] --> B["Omni.generate(request)"]
    B --> C["generate_batch([request])"]
    C --> D["_make_batch() · 分配请求 ID"]
    D --> E["开始遍历 _run(batch)"]
    E --> F["Pipeline.prepare_request()"]
    F --> G["Orchestrator.submit(payload)"]
    G --> H["run_until_complete()"]
    H --> I{"还有待处理的任务？"}
    I -->|"有"| J["step() · 返回零个或多个事件"]
    J --> K["逐个 yield OmniOutput"]
    K --> L["generate_batch() 按请求 ID 收集"]
    L -.->|"本轮事件已取完"| I
    J -.->|"本轮无事件"| I
    I -->|"没有"| M["Pipeline.build_result()"]
    M --> N["generate() 返回 Qwen25OmniResult"]
    style E fill:#e8edfa,color:#24385d
    style J fill:#e4f3ed,color:#205440
    style L fill:#fff1d6,color:#795313
```

`generate(request)` 把单条请求放进长度为 1 的列表，最后取回第一个结果。换成 `stream(request)`，同样会创建批次并遍历 `_run()`，但每收到一个事件就交给调用方，跳过按请求收集和最终聚合。
:::

熟悉入口的读者可以直接跳到[第 6 节的可运行实验](#step-and-yield)和[第 7 节的生成器调用链](#nested-generators)。关于阶段调度、数据传输和执行细节，见[第三部分 · 推理框架层设计](./framework-orchestrator)。

## 1. Omni 在推理框架中的位置

源码定位 · [`main()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/examples/run_qwen25_omni.py#L26) · [`Omni`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/entrypoints/omni.py#L26) · [`OmniPipeline`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/pipeline.py#L22)

导览应用有三种任务。给一位游客生成完整回答，提前录制多个城市的介绍，或者生成一段就播放一段。下面的示例复用[第一篇创建的 `omni` 和 `request`](./user-interface)。

```python
from nano_vllm_omni import Omni
from nano_vllm_omni.models.qwen2_5_omni import Qwen25OmniPipeline, Qwen25OmniRequest

pipeline = Qwen25OmniPipeline.from_pretrained("Qwen/Qwen2.5-Omni-3B", device="cuda:0")
omni = Omni(pipeline)
request = Qwen25OmniRequest(prompt="介绍杭州")
result = omni.generate(request)
```

```mermaid
flowchart TB
    A["用户"] --> B["Omni"]
    B -->|"转换输入、聚合结果"| C["Qwen25OmniPipeline"]
    B -->|"提交请求、推进调度"| D["Orchestrator"]
    C -->|"装配并提供"| D
    D --> E["Thinker · ARStage"]
    D --> F["Talker · ARStage"]
    D --> G["Token2Wav · GenStage"]
    E -.->|"文字条件"| F
    F -.->|"音频码"| G
    style B fill:#e8edfa,color:#24385d
    style C fill:#fff1d6,color:#795313
    style D fill:#e4f3ed,color:#205440
```

**Pipeline 负责装配，Omni 负责驱动，Orchestrator 负责编排，Stage 负责计算。** 例如模型决定如何把音色写入输入，编排器决定何时让 Talker 消费文字条件，调用入口决定把音频块立即交给用户还是留到最后拼接。

### 如何选择调用方式？ {#_1-如何选择调用方式}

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

## 2. Omni 的代码结构

源码定位 · [`_Batch`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/entrypoints/omni.py#L19) · [`Omni`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/entrypoints/omni.py#L26)

```mermaid
flowchart TB
    subgraph Public["用户公开接口"]
        A["generate()"] --> B["generate_batch()"]
        C["stream()"]
    end
    subgraph Driver["同步推理驱动"]
        D["_make_batch()"] --> E["_Batch"] --> F["_run()"]
    end
    B --> D
    C --> D
    F --> G["Orchestrator"]
    G --> H["submit()"]
    G --> I["step()"]
    G --> J["abort()"]
    style B fill:#e8edfa,color:#24385d
    style C fill:#e8edfa,color:#24385d
    style E fill:#fff1d6,color:#795313
    style F fill:#e4f3ed,color:#205440
```

打开源码，先定位一个内部数据类 `_Batch` 和泛型类 `Omni` 的六个方法。下划线开头的两个内部方法把公共执行逻辑集中在一处。

| 方法 | 接收什么 | 交付什么 |
|---|---|---|
| `__init__` | 模型 Pipeline | 保存引用和初始状态 |
| `generate` | 一条请求 | 一个模型专属结果 |
| `generate_batch` | 有序的请求集合 | 与输入顺序一致的结果列表 |
| `stream` | 一条请求 | 逐个交付 `OmniOutput` 的生成器 |
| `_make_batch` | 请求序列 | 带请求 ID 的 `_Batch` |
| `_run` | 一个 `_Batch` | 经校验并记录耗时的输出事件流 |

## 3. 初始化：绑定模型与编排器

源码定位 · [`Omni.__init__()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/entrypoints/omni.py#L29) · [`OmniPipeline.orchestrator`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/pipeline.py#L26)

```python
class Omni(Generic[Req, Res]):
    """单个同步调用独占编排器，批内请求共享调度。"""

    def __init__(self, pipeline: OmniPipeline[Req, Res]) -> None:
        self.pipeline = pipeline
        self.orchestrator = pipeline.orchestrator
        self._counter = 0
        self._running = False
```

`Req` 和 `Res` 是类型变量。`Generic[Req, Res]` 让类型检查器根据传入的 Pipeline 推断调用关系。在这里，`generate` 接收 `Qwen25OmniRequest` 并返回 `Qwen25OmniResult`。Python 不会凭这个注解自动执行运行时参数校验。

[OmniPipeline 协议](./architecture#protocol) 约定三个成员。`orchestrator` 提供已装配的编排器，`prepare_request()` 把模型请求转换成内部载荷，`build_result()` 把事件聚合成模型结果。通用入口因此无需导入具体模型。

```python
assert omni.pipeline is pipeline
assert omni.orchestrator is pipeline.orchestrator
```

这两行可以验证对象身份。创建 `Omni` 不会再次加载权重。`_counter` 为当前入口分配递增的请求 ID，`_running` 标记当前调用是否还占用编排器。它只是状态检查，不能提供跨线程互斥。

## 4. 请求准备：_Batch 与 _make_batch()

源码定位 · [`_Batch`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/entrypoints/omni.py#L19) · [`_make_batch()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/entrypoints/omni.py#L61)

```python
@dataclass
class _Batch(Generic[Req]):
    """一次调用的请求与整批耗时，不持有输出事件。"""

    requests: dict[str, Req]
    total_s: float = 0.0
```

```python
def _make_batch(self, requests: Sequence[Req]) -> _Batch[Req]:
    """按输入顺序分配 ID，即使某条请求没有输出也保留其位置。"""
    if self._running or self.orchestrator.has_pending():
        raise RuntimeError("编排器已有任务，请先结束当前调用或关闭输出流")
    indexed = {}
    for request in requests:
        self._counter += 1
        indexed[f"req-{self._counter}"] = request
    return _Batch(indexed)
```

假设一次提交三座城市的导览请求。`_make_batch()` 先检查当前调用和底层是否仍有任务，再按输入顺序为每条请求分配 ID。即使某条请求最终没有事件，它在字典中仍有位置。

```mermaid
flowchart TB
    A["杭州、苏州、南京"] --> B["_make_batch()"]
    B --> C["_Batch"]
    C --> D["requests · 按提交顺序"]
    C --> E["total_s · 初始为 0"]
    D --> F["req-1 · 杭州"]
    D --> G["req-2 · 苏州"]
    D --> H["req-3 · 南京"]
    style B fill:#e8edfa,color:#24385d
    style C fill:#fff1d6,color:#795313
```

| 两种批次 | 谁决定成员 | 什么时候变化 |
|---|---|---|
| 用户批次 User Batch | 调用方将三个请求交给 `generate_batch()` | 本次调用的输入固定 |
| 计算批次 Execution Batch | 各阶段的调度器选择本轮参与计算的请求 | 每轮可能变化 |

例如南京已经生成完文字，下一轮 Thinker 只需要计算杭州和苏州。南京仍留在用户批次中，它的语音可能还在下游生成。`_Batch` 只保存请求和整批耗时，完整结果的事件容器由 `generate_batch()` 自己创建。

## 5. 推理驱动：_run()

源码定位 · [`_run()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/entrypoints/omni.py#L71) · [`prepare_request()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/models/qwen2_5_omni/pipeline.py#L436) · [`submit()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/orchestrator.py#L102)

```mermaid
flowchart TB
    A["_Batch"] --> B["检查后的批次开始执行"]
    B --> C["prepare_request()"]
    C --> D["submit()"]
    D -->|"还有请求"| C
    D -->|"全部提交，开始计时"| E["run_until_complete()"]
    E -->|"校验 ID、记录耗时"| F["yield OmniOutput"]
    F -.->|"再次取值"| E
    E -->|"耗尽"| G["记录 total_s"]
    G --> H["恢复空闲状态"]
    C -.->|"异常"| I["取消已提交请求"]
    D -.->|"异常"| I
    F -.->|"提前关闭"| I
    I --> H
    style A fill:#fff1d6,color:#795313
    style E fill:#e8edfa,color:#24385d
    style F fill:#e4f3ed,color:#205440
```

### 5.1 为什么返回 Generator？

```python
def _run(self, batch: _Batch[Req]) -> Generator[OmniOutput, None, None]:
    ...
```

| 类型参数 | 当前值 | 含义 |
|---|---|---|
| YieldType | `OmniOutput` | 每次交付一个事件 |
| SendType | `None` | 调用方无需通过 `send()` 传入数据 |
| ReturnType | `None` | 结束时没有额外返回值 |

若先构造列表再返回，`stream()` 也得等整批算完。使用生成器后，上层可以决定立即交付，或者收集所有事件再聚合。下面按执行顺序阅读同一个函数的代码片段。

::: details 对照源码查看完整的 _run()

```python
def _run(self, batch: _Batch[Req]) -> Generator[OmniOutput, None, None]:
    """提交请求并逐事件交付，正常结束时记录本批耗时。"""
    submitted: list[str] = []
    self._running = True
    try:
        for req_id, request in batch.requests.items():
            payload = self.pipeline.prepare_request(request, req_id)
            if payload.req_id != req_id:
                raise ValueError("prepare_request 必须保留入口分配的 req_id")
            submitted.append(req_id)
            self.orchestrator.submit(payload)

        device = torch.device(self.orchestrator.pipeline_config.device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        for output in self.orchestrator.run_until_complete():
            if output.req_id not in batch.requests:
                raise RuntimeError(f"收到本批次以外的输出：{output.req_id}")
            output.elapsed_s = time.perf_counter() - start
            yield output

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        batch.total_s = time.perf_counter() - start
    except BaseException:
        # 包括调用方关闭生成器触发的 GeneratorExit，以及部分提交后的异常。
        for req_id in submitted:
            self.orchestrator.abort(req_id)
        raise
    finally:
        self._running = False
```

:::

### 5.2 如何初始化运行状态？

```python
submitted: list[str] = []
self._running = True
```

第一次取值才会执行这两行。`submitted` 只跟踪已经进入提交过程的 ID，异常时按该列表清理。接下来的准备、提交、计时和交付都在同一个 `try` 内。

### 5.3 如何将 Request 转换为 StagePayload？

```python
for req_id, request in batch.requests.items():
    payload = self.pipeline.prepare_request(request, req_id)
    if payload.req_id != req_id:
        raise ValueError("prepare_request 必须保留入口分配的 req_id")
```

Qwen 的 `prepare_request()` 应用对话模板、编码 Token，准备可选多模态数据和音色元数据。入口检查转换前后的 ID 是否一致。若发生错配，后续事件就可能被分配给错误的用户。

### 5.4 为什么先记录 ID 再提交？

```python
submitted.append(req_id)
self.orchestrator.submit(payload)
```

`submit()` 将载荷送入入口 Stage。一条请求可能涉及多个入口，提交过程中也可能抛出异常。先记下 ID，即使只有部分入口接收了任务，也能尝试取消。同步入口提交完整个用户批次后才进入调度循环。

### 5.5 为什么在开始计时前同步 CUDA？

```python
device = torch.device(self.orchestrator.pipeline_config.device)
if device.type == "cuda":
    torch.cuda.synchronize(device)
start = time.perf_counter()
```

CUDA 操作可能在 CPU 返回后继续执行。起点前等待当前设备完成之前的工作，避免将前面的 GPU 操作计入本次驱动耗时。这里已经完成输入预处理与提交，所以该指标不覆盖用户调用的全部时间。

### 5.6 如何持续获得 OmniOutput？

```python
for output in self.orchestrator.run_until_complete():
    if output.req_id not in batch.requests:
        raise RuntimeError(f"收到本批次以外的输出：{output.req_id}")
    output.elapsed_s = time.perf_counter() - start
    yield output
```

底层每交付一个事件，`_run()` 就检查它是否属于本批次，记录从 `start` 到当前取到事件的时间，再通过 `yield` 交给上层。此时本地变量仍然保留。下一次取值才会继续循环。

### 5.7 如何记录整批耗时？

```python
if device.type == "cuda":
    torch.cuda.synchronize(device)
batch.total_s = time.perf_counter() - start
```

正常耗尽时等待当前设备完成剩余计算，再写入 `batch.total_s`。它是整批耗时。Qwen 聚合结果时优先使用该请求音频结束事件的时间，缺失时才回退到整批耗时。流式消费者在两次取值间花费的时间也会进入后续时间戳，不能将其直接当成 GPU 计算耗时。


## 6. 多阶段调度：step() 与 run_until_complete() {#step-and-yield}

源码定位 · [`step()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/orchestrator.py#L157) · [`run_until_complete()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/orchestrator.py#L203) · [`OmniOutput`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/payload.py#L73)

### 6.1 一次 step() 会返回什么？

`Orchestrator.step()` 是普通函数，返回 `list[OmniOutput]`。它按下游优先顺序遍历阶段，先接收 Connector 中的输入，跳过没有待处理任务的阶段。对于 Qwen，一轮的检查顺序如下。

```mermaid
flowchart TB
    A["Orchestrator.step()"] --> B["检查 Token2Wav"]
    B --> C["检查 Talker"] --> D["检查 Thinker"]
    D --> E["本轮所有可见事件"] --> F["return list of OmniOutput"]
    style A fill:#e4f3ed,color:#205440
    style E fill:#fff1d6,color:#795313
    style F fill:#e8edfa,color:#24385d
```

为什么先看声码器？若上一轮已经积累了一块音频码，可以先解码它。轮到 Thinker 时新产生的下游数据，会由后续轮次接收。图中是检查顺序，模型数据依然沿 Thinker → Talker → Token2Wav 传递。

只有配置为 `final_output` 的阶段才会产生用户可见事件。Thinker 可以输出文本并继续向下游发送条件，Talker 的音频码供声码器使用。因此本轮即使做了计算，也可能只推进内部状态。

| 本轮结果 | 可能发生的情况 |
|---|---|
| `[]` | 只产生了内部数据，暂时没有可交付事件 |
| `[A1]` | 只有请求 A 产生了可见输出 |
| `[A1, B1]` | 两个请求各产生一个可见事件 |

### 6.2 为什么还需要 run_until_complete()？

```python
def run_until_complete(self) -> Iterator[OmniOutput]:
    """持续推进 step()，直到所有 Stage 和 Connector 队列全部清空，并流式产出结果。"""
    while self.has_pending():
        for output in self.step():
            yield output
```

外层 `while` 检查各 Stage 和 Connector 是否还有工作，决定是否启动下一轮。内层 `for` 遍历本轮已经返回的列表，每次只交付一个元素。

假设 A 和 B 是同一批次的两条请求，数字表示各自的第几个事件。为便于观察，先假定每轮各产生一个事件。

```text
Step 1 → [A1, B1]
Step 2 → [A2, B2]
Step 3 → [A3, B3]
```

```mermaid
flowchart TB
    A["Orchestrator.step()"]

    A --> B["Step 1 · A1, B1"]
    A --> C["Step 2 · A2, B2"]
    A --> D["Step 3 · A3, B3"]

    B --> E["run_until_complete()"]
    C --> E
    D --> E

    E --> F["yield A1"]
    E --> G["yield B1"]
    E --> H["yield A2"]
    E --> I["yield B2"]
    E --> J["yield A3"]
    E --> K["yield B3"]

    style A fill:#e4f3ed,color:#205440
    style E fill:#e8edfa,color:#24385d
```

图中三行输出列表展示的是对应关系。实际执行时，**第一轮返回后先交付 A1，下一次取值交付 B1，再取一次才启动第二轮**。内层循环逐项展开列表，上层看到的就是 `A1 → B1 → A2 → B2 → A3 → B3`。

### 6.3 一次 next() 是否对应一次 step()？

下面直接观察 `run_until_complete()` 的消费者。当前 `Omni.stream()` 一次接收单条请求，这里的双请求示例发生在编排器层。

| 第几次取值 | 是否执行新的 step() | 拿到什么 | 此刻暂停在哪里 |
|---|---|---|---|
| 1 | 是，第 1 轮 | A1 | 第 1 轮列表的第一项 |
| 2 | 否 | B1 | 第 1 轮列表的第二项 |
| 3 | 是，第 2 轮 | A2 | 第 2 轮列表的第一项 |
| 4 | 否 | B2 | 第 2 轮列表的第二项 |
| 5 | 是，第 3 轮 | A3 | 第 3 轮列表的第一项 |
| 6 | 否 | B3 | 第 3 轮列表的第二项 |
| 7 | 否，已无任务 | `StopIteration` | 循环结束 |

```mermaid
sequenceDiagram
    participant U as 消费者
    participant G as run_until_complete
    participant O as Orchestrator.step
    U->>G: 第 1 次 next()
    G->>O: step()
    O-->>G: A1, B1
    G-->>U: yield A1
    U->>G: 第 2 次 next()
    Note over G: 恢复内层 for，列表还有 B1
    G-->>U: yield B1
    U->>G: 第 3 次 next()
    G->>O: step()
    O-->>G: A2, B2
    G-->>U: yield A2
    U->>G: 第 4 次 next()
    G-->>U: yield B2
```

### 6.4 动手验证：在两轮之间插入一个空列表

下面是独立的 Python 实验。用预先写好的列表模拟 `step()` 的结果，保留源码中的两层循环，并在每次计算和交付时记录顺序。无需安装模型。

```python
from collections import deque

rounds = deque([["A1", "B1"], [], ["A2", "B2"], ["A3", "B3"]])

def step():
    events = rounds.popleft()
    print("计算", events)
    return events

def run_until_complete():
    while rounds:
        for event in step():
            yield event

events = run_until_complete()
for i in range(1, 8):
    print("取值", i, next(events, "结束"))
```

```text
计算 ['A1', 'B1']
取值 1 A1
取值 2 B1
计算 []
计算 ['A2', 'B2']
取值 3 A2
取值 4 B2
计算 ['A3', 'B3']
取值 5 A3
取值 6 B3
取值 7 结束
```

第二次取值只消费 B1，触发 **零次** 计算。第三次取值先遇到空列表，内层循环没有机会执行 `yield`，外层继续推进，所以触发 **两次** 计算。从数据里删掉 `[]`，就能复现上一张表。

**`step()` 推进一轮调度，`next()` 请求下一项，`yield` 交付一项并暂停。** 三者的次数可以各不相同。

## 7. 三层生成器如何协作？ {#nested-generators}

源码定位 · [`stream()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/entrypoints/omni.py#L51) · [`_run()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/entrypoints/omni.py#L71) · [`run_until_complete()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/orchestrator.py#L203)

### 7.1 从用户循环找到三层生成器

```mermaid
flowchart TB
    A["用户的 for 循环"] -->|"next()"| B["Omni.stream()"]
    B -->|"next()"| C["Omni._run()"]
    C -->|"next()"| D["Orchestrator.run_until_complete()"]
    D -->|"普通函数调用"| E["Orchestrator.step()"]
    E -.->|"return list"| D
    D -.->|"yield OmniOutput"| C
    C -.->|"yield OmniOutput"| B
    B -.->|"yield OmniOutput"| A
    style B fill:#e8edfa,color:#24385d
    style C fill:#fff1d6,color:#795313
    style D fill:#e4f3ed,color:#205440
    style E fill:#f3e8fa,color:#583275
```

从下往上读，每层都会在交付前做一件事。

| 层次 | 方法 | 在哪里暂停 |
|---|---|---|
| 编排器 | `run_until_complete()` 展开每轮结果 | 交付列表中的一项后 |
| 推理驱动 | `_run()` 校验请求 ID、写入时间戳 | 把这一项交给入口后 |
| 用户接口 | `stream()` 对文本事件做增量反分词 | 把事件交给用户后 |

`step()` 返回列表时这次函数调用就已结束。保存列表遍历位置的是 `run_until_complete()`。

### 7.2 生成器怎么消费另一个生成器？

```python
def inner():
    yield 1
    yield 2

def outer():
    for value in inner():
        yield value * 10

events = outer()
assert next(events) == 10
assert next(events) == 20
```

`outer` 对下层是消费者，对上层是生产者。把它的 `for` 展开，就能看到内外两次取值如何衔接。

```python
def outer():
    source = inner()
    while True:
        try:
            value = next(source)
        except StopIteration:
            return
        yield value * 10
```

第一次取值时，`inner` 停在 `yield 1`，`outer` 停在 `yield value * 10`。第二次取值时，外层恢复循环，继续从原来的 `source` 取值。若在循环中反复创建 `inner()`，就会反复读到第一项。

### 7.3 源码里隐式的 next() 在哪里？

沿着当前的三个 `for` 循环向下找。表中右列只展示单次取值，真实循环还负责处理迭代结束。

| 源码中的消费动作 | 对应的取值动作 |
|---|---|
| 用户遍历 `omni.stream(request)` | `next(stream_generator)` |
| `stream()` 内部的 `for output in events` | `next(events)`，这里的 `events` 是 `_run(batch)` |
| `_run()` 遍历 `orchestrator.run_until_complete()` | `next(engine_generator)` |
| `run_until_complete()` 遍历 `self.step()` | 从本轮列表的迭代器取下一项 |

把前三行放在一起看，下面是只保留第一次取值的伪代码。每段属于不同的函数作用域，实际实现使用循环获取后续事件并处理结束信号。

```python
# 用户循环
stream_generator = omni.stream(request)
output = next(stream_generator)

# stream 内部
events = self._run(batch)
output = next(events)

# _run 内部
engine_generator = self.orchestrator.run_until_complete()
output = next(engine_generator)

# run_until_complete 内部
outputs = self.step()
for output in outputs:
    yield output
```

表格最后一行尤其容易误读。Python 在进入内层 `for` 时求值一次 `self.step()`，之后遍历同一个列表。只有外层 `while` 再次进入时才重新调用 `step()`。

### 7.4 控制权向下，事件向上

```mermaid
sequenceDiagram
    participant U as 用户
    participant S as stream
    participant R as _run
    participant O as run_until_complete
    participant M as step
    participant G as Stage 与模型
    U->>S: next()
    S->>R: next()
    R->>O: next()
    O->>M: step()
    M->>G: 推进就绪阶段
    G-->>M: StageOutput
    M-->>O: 返回事件列表
    O-->>R: yield output
    R->>R: 校验 ID，写入 elapsed_s
    R-->>S: yield output
    S->>S: 文本事件按需反分词
    S-->>U: yield output
    Note over U,O: 用户处理结果，三层生成器暂停
```

可以在三个 `yield output` 上分别设置断点。第一次向上交付时，观察 `output.req_id`、`output.elapsed_s` 和 `output.text`。当前实现沿途传递同一个事件对象，在不同层补充不同字段，三个生成器共享一条同步调用链。

### 7.5 为什么不直接写 yield from？

`yield from inner()` 可以把迭代委托给下层生成器，还能转发关闭等操作。若只逐项转发结果，这会很方便。但 `_run()` 需要给每个事件写入计时信息，`stream()` 还要按模态决定是否解码。保留循环就能在每项交付之前分别执行这些处理。批量入口则可以直接消费 `_run()`，省去逐事件的文本解码。


## 8. 同步单请求与批量推理

源码定位 · [`generate()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/entrypoints/omni.py#L35) · [`generate_batch()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/entrypoints/omni.py#L39) · [`OmniRequestOutputs`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/pipeline.py#L13) · [`build_result()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/models/qwen2_5_omni/pipeline.py#L468)

```python
def generate(self, request: Req) -> Res:
    """返回单条请求的完整结果。"""
    return self.generate_batch([request])[0]
```

`generate()` 把单条请求包装成只有一个元素的序列，随后取回第一个结果。完整生成只有一条执行路径。

```python
def generate_batch(self, requests: Sequence[Req]) -> list[Res]:
    """按请求分组，按提交顺序交给模型聚合。"""
    if not requests:
        return []
    batch = self._make_batch(requests)
    grouped = {rid: OmniRequestOutputs(rid) for rid in batch.requests}
    for output in self._run(batch):
        grouped[output.req_id].append(output)
    for events in grouped.values():
        events.total_s = batch.total_s
    return [self.pipeline.build_result(events) for events in grouped.values()]
```

```mermaid
flowchart TB
    A["_Batch"] --> B["_run()"]
    B --> C["A1"]
    B --> D["B1"]
    B --> E["A2"]
    B --> F["B2"]
    C --> G["grouped · A"]
    E --> G
    D --> H["grouped · B"]
    F --> H
    G -->|"build_result()"| I["Result A"]
    H -->|"build_result()"| J["Result B"]
    style A fill:#fff1d6,color:#795313
    style B fill:#e8edfa,color:#24385d
    style G fill:#e4f3ed,color:#205440
    style H fill:#e4f3ed,color:#205440
```

第 6 节展示了如何把列表展开成事件流。这里再按请求 ID 分组，`A1, B1, A2, B2` 变成 `A: [A1, A2]` 和 `B: [B1, B2]`。同一请求的事件保留交付顺序。

`batch.requests` 保存输入和 ID。`grouped` 只属于完整生成的消费者，值为带 ID 和耗时的 `OmniRequestOutputs`。按输入顺序预先创建容器，哪怕 B 先返回，甚至 A 完全没有事件，A 的位置也不会消失。空请求序列则直接返回空列表。

### 怎样为三个城市批量生成导览？ {#_2-怎样为三个城市批量生成导览}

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

## 9. 同步流式推理

源码定位 · [`stream()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/entrypoints/omni.py#L51) · [`OmniOutput`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/payload.py#L73)

```python
def stream(self, request: Req) -> Generator[OmniOutput, None, None]:
    """逐事件交付，不保留历史块。提前退出时用 close() 或 contextlib.closing。"""
    decode = (self.pipeline.create_text_decoder()
              if isinstance(self.pipeline, StreamingTextPipeline) else None)
    with closing(self._run(self._make_batch([request]))) as events:
        for output in events:
            if decode is not None and output.modality == "text":
                output.text = decode(output.token_ids, output.finished)
            yield output
```

调用 `events = omni.stream(request)` 时只创建生成器。第一次取值才会创建可选解码器、构造批次并进入 `_run()`。每取到一个事件，入口对文字按需解码，直接交付其他模态。它不创建 `grouped`，无需保存整条请求的音频历史。

### 怎样拿到第一块音频就停止？ {#_3-怎样拿到第一块音频就停止}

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

### 为什么已经开启分块，还要调用 stream？ {#_4-为什么已经开启分块-还要调用-stream}

| 控制项 | 影响范围 | 可以观察到的区别 |
|---|---|---|
| 加载时的 `async_chunk=True` | 模型阶段之间 | 下游可以提前处理已经就绪的数据块 |
| 调用时的 `stream(request)` | 框架到应用 | 每产生一个可交付事件，应用就可以消费它 |

两者可以独立选择。例如，开启分块后调用 `generate()`，应用仍然只拿到一份完整结果。若在同步流里执行耗时的播放操作，下一轮推理也会被推迟。可以先把音频块交给独立播放器，再继续迭代。

## 10. 增量反分词 {#detokenization}

源码定位 · [`StreamingTextPipeline`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/pipeline.py#L40) · [`create_text_decoder()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/models/qwen2_5_omni/pipeline.py#L453)

### 10.1 Token ID 怎样变成文字？

Thinker 的自回归解码计算下一个 Token ID。反分词（Detokenization）使用 tokenizer 把这些 ID 转换为可读字符。前者属于模型计算，后者发生在交付文本时。

### 10.2 完整文本与增量文本

完整调用最终由 Qwen 的 `build_result()` 汇集文本 Token 并统一解码。流式调用只应交付这次新增的字符。若先显示“杭州”，再收到“是”，用户自然能拼成“杭州是”。若第二次返回“杭州是”，直接拼接就会重复。

Qwen 的文本事件保留本次新增的 `token_ids`，`text` 只包含新解码的文字。一个汉字或表情可能跨多个 Token，字节尚未收齐或只收到特殊 Token 时，`text` 可以是空字符串。继续读取后面的事件即可。

```python
for event in omni.stream(request):
    if event.modality == "text" and event.text:
        print(event.text, end="", flush=True)
```

`Omni` 在每条流开始时向支持 `StreamingTextPipeline` 的模型申请独立解码器。关闭流会释放未完成的字符。音频事件直接交付，完整结果仍由 `build_result()` 聚合。

### 10.3 为什么不能独立解码每个 Token？

字节级分词可能在字符内部切分。下面直接用字节演示原因，实际 Token 边界由词表决定。

```python
data = "杭".encode("utf-8")
assert data == bytes([0xE6, 0x9D, 0xAD])
print([bytes([b]).decode(errors="replace") for b in data])
print(data.decode())
```

单独解码会得到三个替换字符，三个字节合在一起才能还原“杭”。

### 10.4 中文与 Emoji 的 UTF-8 边界

假设每个 Token 恰好贡献一个字节，且文本阶段尚未结束。

| 新增字节 | 暂存内容 | 本次可交付文字 |
|---|---|---|
| E6 | E6 | 空串 |
| 9D | E6 9D | 空串 |
| AD | E6 9D AD | 杭，随后清空 |
| F0 9F | F0 9F | 空串 |
| 8C 85 | F0 9F 8C 85 | 🌅，随后清空 |

因此收到文本事件却没有可显示的字符是正常情况。空字符串不代表流结束。

### 10.5 哪些模型需要 StreamingTextPipeline？

[可选协议 StreamingTextPipeline](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/pipeline.py) 约定了 `create_text_decoder()`。模型知道自己的分词规则，入口只负责在流开始时创建解码器，再把新增 ID 和阶段结束标志交给它。纯图像模型无需实现这个协议。

### 10.6 create_text_decoder() 如何保存尚未交付的 Token？

```python
def create_text_decoder(self) -> Callable[[list[int], bool], str]:
    """只暂存末尾可能包含不完整 UTF-8 字符的 Token，状态随流释放。"""
    pending: list[int] = []

    def decode(token_ids: list[int], finished: bool) -> str:
        pending.extend(token_ids)
        text = self._decode_text(pending)
        # 字节级分词可能切开汉字或表情，等后续字节到齐再交付。
        if not finished and text.endswith("\ufffd"):
            return ""
        pending.clear()
        return text

    return decode
```

```mermaid
flowchart TB
    A["新增 Token ID"] --> B["pending.extend(token_ids)"]
    B --> C["用模型 tokenizer 解码"]
    C --> D{"末尾是替换字符且尚未结束？"}
    D -->|"是"| E["保留 pending，交付空串"]
    E -.->|"下一次事件"| A
    D -->|"否"| G["清空 pending"] --> H["交付新增文字"]
    style B fill:#fff1d6,color:#795313
    style C fill:#e8edfa,color:#24385d
    style H fill:#e4f3ed,color:#205440
```

Qwen 的实现用末尾的 Unicode 替换字符 `U+FFFD` 判断是否可能缺少后续字节。这是启发式判断。若原文本恰好以真正的替换字符结尾，它也可能延迟交付。文本阶段结束时会交付剩余解码结果，即使最后的字节序列仍不完整。

### 10.7 为什么每个请求需要独立的 Decoder？

如果请求 A 暂存了“杭”的第一个字节，请求 B 的开头绝不能拼到它后面。每次调用工厂都会创建一个新的 `pending` 列表，闭包只维护这条流的状态。权重和 tokenizer 可以复用，关闭当前流也不会把未完成的字符留给下一条请求。

## 11. 异常处理与资源回收

源码定位 · [`stream()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/entrypoints/omni.py#L51) · [`_run()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/entrypoints/omni.py#L71) · [`abort()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/orchestrator.py#L209)

```python
try:
    ...  # 第 5 节的提交、推理与事件交付
except BaseException:
    # 包括调用方关闭生成器触发的 GeneratorExit，以及部分提交后的异常。
    for req_id in submitted:
        self.orchestrator.abort(req_id)
    raise
finally:
    self._running = False
```

### 11.1 为什么需要 _running？

即使最后一个事件已经交付，生成器也可能还没有从 `yield` 恢复。此时底层队列可能已空，但本次调用仍持有编排器。`finally` 在正常耗尽和异常退出时都会恢复空闲标志。

### 11.2 为什么需要 submitted？

若三个请求中第二个在输入转换时失败，第一个已经提交，第三个尚未处理。清理范围只覆盖已进入提交过程的请求。第二个若在 `submit()` 内部失败，也会列入清理范围。

### 11.3 为什么捕获 BaseException？

`GeneratorExit` 直接继承 `BaseException`，普通的 `except Exception` 捕获不到它。这里在清理后用 `raise` 继续传播原始异常。普通推理异常也走同一清理路径。

### 11.4 GeneratorExit 从哪里来？

对已经暂停的生成器调用 `close()`，Python 会在暂停处注入 `GeneratorExit`。若当前暂停在用户收到首个音频事件之后，外层流退出时也需要关闭内层推理生成器。

### 11.5 为什么使用 contextlib.closing？

`break` 只退出循环。如果变量仍然引用生成器，不能依赖它立即销毁。第 9 节试听示例在用户侧用 `closing` 关闭外层流，`stream()` 内部再用 `closing` 关闭 `_run()`。

```mermaid
flowchart TB
    A["试听首块后 break，退出 closing 上下文"] --> B["stream.close()"]
    B --> C["内层 events.close()"]
    C --> D["_run() 收到 GeneratorExit"]
    D --> E["except BaseException"]
    E --> F["Orchestrator.abort(req_id)"]
    F --> G["Connector.drop_request()"]
    G --> H["各 Stage.abort()"]
    H --> I["各 Processor.cleanup()"]
    I --> J["finally · _running = False"]
    style D fill:#fff1d6,color:#795313
    style F fill:#fce8e6,color:#8b3030
    style J fill:#e4f3ed,color:#205440
```

### 11.6 abort() 清理哪些资源？

编排器标记取消的 ID，丢弃 Connector 中等待交付的数据，通知各阶段释放该请求的计算状态，清理处理器缓存并移除活跃阶段记录。验证时可在提前关闭后检查 `not omni.orchestrator.has_pending()`，再提交一条新请求，确认没有遗留事件。

## 12. 追踪一次完整的推理请求

源码定位 · [`main()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/examples/run_qwen25_omni.py#L26) · [`prepare_request()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/models/qwen2_5_omni/pipeline.py#L436) · [`step()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/orchestrator.py#L157) · [`build_result()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/models/qwen2_5_omni/pipeline.py#L468)

```mermaid
flowchart TB
    A["generate()"] --> B["generate_batch()"]
    B --> D["_make_batch()"]
    C["stream()"] --> D
    D --> E["_Batch"] --> F["_run()"]
    F --> G["Pipeline.prepare_request()"] --> H["StagePayload"]
    H --> I["Orchestrator.submit()"] --> J["run_until_complete()"]
    J --> K["Orchestrator.step()"]
    K --> L["ARStage"]
    K --> M["GenStage"]
    L --> N["StageOutput"]
    M --> N
    N -->|"可见输出"| O["OmniOutput"]
    O -->|"完整调用"| P["按请求收集，build_result()"] --> Q["Qwen25OmniResult"]
    O -->|"流式调用"| R["文本按需反分词"] --> S["逐个交付事件"]
    style F fill:#e8edfa,color:#24385d
    style K fill:#e4f3ed,color:#205440
    style O fill:#fff1d6,color:#795313
```

以“介绍杭州”为例，沿图追踪一条请求。首次取值后，入口分配 ID，Pipeline 将提示词和音色转换为载荷，编排器提交给 Thinker。文字事件可以交给用户，生成语音所需的条件也会传给 Talker。最后一段文字结束后，Token2Wav 仍可能继续产出音频。

| 观察位置 | 完整调用 | 流式调用 |
|---|---|---|
| `_run()` 交付事件 | 按 ID 追加到 `grouped` | 逐个交给 `stream()` |
| 文本处理 | 收齐后统一解码 | 增量解码，保留未完成字符 |
| 音频处理 | 汇总波形和采样率 | 立即交付本块 |
| 正常结束 | `build_result()` 构造结果 | 迭代器耗尽 |

图中的两条输出路径代表两种调用选择。先调用 `generate()` 再调用 `stream()` 会运行两次。要验证同一次流式推理的文本，可在测试中收集事件，与同一批 Token 聚合得到的结果对照。

```python
events = list(omni.stream(request))
answer = pipeline.build_result(events)
text = "".join(e.text or "" for e in events if e.modality == "text")
assert text == answer.text
```

这段验证代码会保留所有音频块，日常播放仍可逐块消费。

## 13. 从 Omni 到 AsyncOmni

源码定位 · [`_make_batch()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/entrypoints/omni.py#L61) · [`has_pending()`](https://github.com/Taoger-Xu/nano-vllm-omni/blob/1bdd1cf76defc43db81dcf564a4d7981c421f9e5/nano_vllm_omni/orchestrator.py#L198)

回到开头的断点。用户停在循环体里时，同步驱动暂停。再次取值时，若当前列表还有事件，会先交付它。若列表耗尽，才会检查是否需要继续调度。已提交的 GPU 工作可能继续运行。

在线服务还要解决三个问题。A 正在听导览时，B 怎样中途加入？两个用户怎样独立取回结果？A 暂停读取或断开时，B 怎样继续生成？

```mermaid
flowchart TB
    A["Request A"] --> Q["Request Queue"]
    B["Request B"] --> Q
    C["Request C"] --> Q
    Q --> L["Background Engine Loop"]
    L --> O["Orchestrator.step()"]
    O --> R["Output Dispatcher"]
    R --> QA["Output Queue A"]
    R --> QB["Output Queue B"]
    R --> QC["Output Queue C"]
    O -.->|"仍有工作"| L
    style L fill:#e8edfa,color:#24385d
    style O fill:#e4f3ed,color:#205440
    style R fill:#fff1d6,color:#795313
```

规划中的 `AsyncOmni` 让后台循环在调度步之间接收新请求和取消操作，按请求 ID 分发结果。每位用户消费自己的队列，后台仍可推进其他请求。入口还需要明确慢消费者的处理策略，以及何时能向单个用户发出完成通知。

当前入口独占编排器。若杭州的流仍在运行，不能直接用同一个入口启动苏州请求。在线服务如何让两位游客独立等待？继续阅读 [第 3 篇 · AsyncOmni 与请求生命周期](./user-interface-async)。
