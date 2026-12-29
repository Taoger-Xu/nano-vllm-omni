---
pageClass: model-guide
description: 用 Qwen2.5-Omni 生成一段杭州语音导览，从第一次调用理解用户接口的六个核心概念。
---

# 用户接口设计：使用示例与核心抽象

用户接口设计 · 第 1 篇

## 1. 如何设计一个符合用户使用习惯的推理接口？

假设你第一次使用 `nano-vllm-omni`，希望运行一个 Qwen2.5-Omni 模型。

```python
from nano_vllm_omni import Omni
from nano_vllm_omni.models.qwen2_5_omni import (
    Qwen25OmniPipeline,
    Qwen25OmniRequest,
)

# 1. 加载模型
pipeline = Qwen25OmniPipeline.from_pretrained(
    "Qwen/Qwen2.5-Omni-3B",
    device="cuda:0",
)

# 2. 创建推理入口
omni = Omni(pipeline)

# 3. 构造输入
request = Qwen25OmniRequest(
    prompt="介绍一下杭州",
    speaker="Chelsie",
)

# 4. 执行推理
result = omni.generate(request)

# 5. 获取结果
print(result.text)
print(result.audio, result.sample_rate)
```

对于一个模型使用者而言，使用推理框架通常只需要关心四个问题。

1. **如何加载模型？**
2. **如何构造输入？**
3. **如何执行推理？**
4. **如何获取结果？**

`nano-vllm-omni` 的用户接口围绕这四个问题进行设计。

```mermaid
flowchart TB
    A["User Interface"]

    A --> B["Pipeline"]
    A --> C["Request"]
    A --> D["Omni / AsyncOmni"]
    A --> E["Output / Result"]

    B --> B1["如何加载模型？"]
    C --> C1["如何构造输入？"]
    D --> D1["如何执行推理？"]
    E --> E1["如何获取结果？"]

    style A fill:#e8edfa,color:#24385d
    style B fill:#fff1d6,color:#795313
    style C fill:#fff1d6,color:#795313
    style D fill:#e4f3ed,color:#205440
    style E fill:#fff1d6,color:#795313
```

| 核心抽象 | 职责 | Qwen2.5-Omni 示例 |
|---|---|---|
| `Pipeline` | 加载模型权重，装配推理流水线 | `Qwen25OmniPipeline` |
| `Request` | 描述模型输入与生成参数 | `Qwen25OmniRequest` |
| `Omni` / `AsyncOmni` | 提供统一的同步与异步推理入口 | `omni.generate(request)` |
| `Output` / `Result` | 返回增量输出或完整推理结果 | `OmniOutput`、`Qwen25OmniResult` |

这种设计将模型相关的输入、输出和装配逻辑封装在具体模型中，同时为不同模型提供统一的推理调用方式。

用户无需了解底层的 Stage 划分、KV Cache 管理、请求调度以及跨设备通信，就能够完成一次完整的推理。

以上示例使用开发版同步入口。模型只需加载一次，下次要介绍苏州，复用 `omni`，换一条请求即可。

### 接口设计

不同模型的网络结构、输入参数和输出结果各有差异。对比下面两段代码，看看从语音生成切换到视频生成时，哪些行需要修改，哪些行可以原样保留。示例中的 `model_path` 分别指向对应模型的权重目录。

#### Qwen2.5-Omni · 语音生成

```python
pipeline = Qwen25OmniPipeline.from_pretrained(model_path)
omni = Omni(pipeline)

request = Qwen25OmniRequest(
    prompt="介绍一下杭州",
    speaker="Chelsie",
)

result = omni.generate(request)

print(result.text)
print(result.audio)
```

#### LingBot-Video · 视频生成（目标接口）

以下代码展示计划中的视频模型接口，当前开发版尚未提供这套完整调用方式。

```python
pipeline = LingBotVideoPipeline.from_pretrained(model_path)
omni = Omni(pipeline)

request = LingBotVideoRequest(
    prompt="西湖日出",
    num_frames=81,
)

result = omni.generate(request)

print(result.video)
print(result.fps)
```

两段代码都用 `omni = Omni(pipeline)` 创建入口，用 `result = omni.generate(request)` 执行推理。变化的是选用哪条流水线、向请求传入哪些参数，以及从结果中读取哪些字段。

| 核心抽象 | Qwen2.5-Omni | LingBot-Video（目标接口） | 是否统一 |
|---|---|---|---|
| Pipeline | `Qwen25OmniPipeline` | `LingBotVideoPipeline` | 模型专属 |
| Request | `Qwen25OmniRequest` | `LingBotVideoRequest` | 模型专属 |
| Result | `Qwen25OmniResult` | `LingBotVideoResult` | 模型专属 |
| 推理入口 | `Omni` | `Omni` | 统一 |
| 推理方法 | `generate()` | `generate()` | 统一 |
| 流式输出 | `OmniOutput` | `OmniOutput` | 统一事件类型 |

这两类接口分别承担以下职责。

- **Model-Specific Interface（模型专属接口）** 由具体模型定义。Pipeline 负责加载权重和装配推理阶段，Request 描述输入参数，Result 描述完整结果。
- **Model-Agnostic Interface（模型无关接口）** 由框架统一提供。开发版的 `Omni` 负责同步推理，`stream(request)` 逐个交付 `OmniOutput` 事件。规划中的 `AsyncOmni` 将提供异步推理和独立的请求生命周期管理。

接入新模型时，开发者定义对应的 Pipeline、Request 和 Result，并通过 [**`OmniPipeline` 协议**](./architecture#protocol) 提供已装配的编排器、请求转换和结果聚合逻辑，就能复用现有的推理入口。模型能否逐块输出、每块包含多少数据，取决于具体流水线的实现。

```mermaid
flowchart TB
    A["User Interface"]
    A --> B["Model-Specific Interface"]
    A --> C["Model-Agnostic Interface"]
    B --> D["Pipeline"]
    B --> E["Request"]
    B --> F["Result"]
    C --> G["Omni"]
    C --> H["AsyncOmni"]
    C --> I["OmniOutput"]
    D --> D1["模型加载与装配"]
    E --> E1["模型专属输入"]
    F --> F1["模型专属结果"]
    G --> G1["同步推理"]
    H --> H1["异步推理"]
    I --> I1["统一增量输出"]
    style A fill:#e8edfa,color:#24385d
    style B fill:#fff1d6,color:#795313
    style C fill:#e4f3ed,color:#205440
```

**统一推理调用方式，保留不同模型的输入、输出与计算特性。**

## 2. 用户如何使用 nano-vllm-omni？

在实际应用中，用户还会根据不同场景选择不同的推理方式。

| 使用场景 | 推理方式 | 接口 |
|---|---|---|
| 单次模型推理 | 同步单请求 | `generate()` |
| 离线数据集评测 | 同步批量推理 | `generate_batch()` |
| 实时文字与语音生成 | 同步流式推理 | `stream()` |
| 在线应用 | 异步推理 | `await generate()` |
| 多用户服务 | 异步并发推理 | `asyncio.gather()` |
| 实时交互服务 | 异步流式推理 | `async for` |
| 用户中途断开 | 异步取消请求 | `abort()` |

接下来分别介绍这七种推理方式，以及它们背后的接口设计。前三种使用开发版同步入口，后四种展示规划中的异步接口。

### 2.1 同步单请求推理

第一节的 `omni.generate(request)` 已完成一次推理。下文复用同一个入口，使用时需要包含 `nano_vllm_omni/entrypoints/omni.py` 的开发版。准备好本地权重后，可将第一节的模型名称替换为权重目录。环境准备见 [Qwen 接入实战](./Qwen2.5-Omni-3B-practice)。

```python
print(f"语音时长 {result.audio.numel() / result.sample_rate:.2f} 秒")
```

`result.audio` 是单声道波形。假设得到 48,000 个采样点，采样率为 24,000 Hz，这段语音就有 2 秒。打印张量只会显示数值。要试听，可以让仓库示例直接保存 WAV 文件。

```bash
PYTHONPATH=. python examples/run_qwen25_omni.py \
  --model-path /models/Qwen2.5-Omni-3B \
  --prompt "介绍一下杭州" --speaker Chelsie \
  --async-chunk --output-wav hangzhou.wav
```

### 2.2 同步批量推理

提前知道要为哪些城市制作导览时，把请求一次交给 `generate_batch()`。即使北京的介绍最先生成完，返回列表的第一项仍然对应杭州。

```python
cities = ["杭州", "北京", "上海"]
requests = [Qwen25OmniRequest(prompt=f"介绍{city}") for city in cities]

results = omni.generate_batch(requests)
for city, answer in zip(cities, results):
    print(city, answer.text)
```

### 2.3 同步流式推理

要让模型的下游阶段提前消费分块，可以在第一节加载模型时传入 `async_chunk=True`。

游客想边看字幕边听语音时，改用 `stream()`。每次迭代得到一个 `OmniOutput` 事件。这里用应用提供的 `play_audio` 表示播放函数，传入波形和采样率。没有播放器时，可以将这一行换成 `print(output.audio.shape)`。

```python
for output in omni.stream(request):
    if output.modality == "text":
        print(output.text or "", end="", flush=True)
    elif output.modality == "audio" and output.audio is not None:
        play_audio(output.audio, output.sample_rate)
```

文字结束后仍可能有音频到达，应继续读取直到迭代结束。若只想试听第一块，见[提前关闭输出流](./user-interface-sync#_3-怎样拿到第一块音频就停止)。

### 2.4 异步推理（规划中）

::: info 以下四个示例均为接口设计
开发版尚未提供 `AsyncOmni`。示例复用上面的 `pipeline`、`request` 和 `requests`，每段展示一种独立用法。请在支持顶层 `await` 的 Notebook 中阅读这些调用，写成 Python 脚本时将异步调用放入 `async def main()`，再用 `asyncio.run(main())` 启动。
:::

如果应用还要接收其他游客的消息，等待完整回答时可以用 `await` 让出事件循环。返回值与同步 `generate()` 相同，仍可读取文字、波形和采样率。

```python
import asyncio
from nano_vllm_omni import AsyncOmni

async with AsyncOmni(pipeline) as async_omni:
    result = await async_omni.generate(request)
    print(result.text, result.audio.shape, result.sample_rate)
```

### 2.5 异步并发推理（规划中）

把杭州、北京、上海看作三位游客分别发来的请求。每条请求都可以单独提交，这里用 `asyncio.gather()` 一起等待三个结果。

```python
request_a, request_b, request_c = requests

async with AsyncOmni(pipeline) as async_omni:
    results = await asyncio.gather(
        async_omni.generate(request_a),
        async_omni.generate(request_b),
        async_omni.generate(request_c),
    )
    for city, answer in zip(cities, results):
        print(city, answer.text)
```

`gather()` 管理应用中的并发等待。底层调度器决定哪些请求可以合并计算。若每位游客都要尽早收到回答，可以让各自的处理函数独立等待，无需等三条请求全部完成。

### 2.6 异步流式推理（规划中）

希望生成一块就向客户端发送一块时，用 `async for` 读取事件。等待下一块期间，应用仍可以处理其他连接。

```python
async with AsyncOmni(pipeline) as async_omni:
    async for output in async_omni.stream(request):
        print(output.req_id, output.modality, output.chunk_idx)
```

### 2.7 异步取消请求（规划中）

游客关闭页面时，服务需要知道该停止哪一条请求。提交时指定唯一的 `req_id`，断开时用同一个 ID 调用 `abort()`。下面用一秒延时模拟断开，并等待原任务退出。

```python
async with AsyncOmni(pipeline) as async_omni:
    task = asyncio.create_task(
        async_omni.generate(request, req_id="req-001")
    )
    await asyncio.sleep(1)
    if not task.done():
        await async_omni.abort("req-001")

    try:
        result = await task
    except asyncio.CancelledError:
        print("已取消杭州导览")
```

这里假设被取消的任务以 `CancelledError` 通知调用方，具体行为待实现时确定。在线服务通常在启动时创建一次异步入口，游客离开时仅取消对应请求，服务退出时才关闭整个入口。

**从七种用法可以得到一条设计原则：模型决定输入和结果的类型，应用决定如何等待、何时接收结果。** 从离线录制切换到在线导览，可以复用模型装配和请求类型。需要完整回答时用 `generate()`，需要增量事件时用 `stream()`，是否使用异步入口则取决于等待期间还要处理哪些工作。

## 3. 如何理解生成器与流式推理？ {#generator}

`omni.generate(request)` 和 `omni.stream(request)` 共享相同的底层推理逻辑。模型在推理过程中不断产生新的输出事件，区别在于上层接口如何消费这些事件。

- **完整推理（Non-streaming）**：收集所有输出事件，待推理结束后聚合为完整结果，一次性返回给用户。
- **流式推理（Streaming）**：每产生一个输出事件，就将其交付给用户，允许用户在推理完成前获取部分结果。

```mermaid
sequenceDiagram
    participant M as Model
    participant G as generate()
    participant S as stream()
    participant U as User

    rect rgb(232, 237, 250)
        Note over M,U: 完整推理 · generate()
        M->>G: 杭州
        M->>G: 是
        M->>G: 浙江省
        M->>G: 的省会
        G->>G: 收集并聚合全部输出
        G->>U: 杭州是浙江省的省会
    end

    rect rgb(228, 243, 237)
        Note over M,U: 流式推理 · stream()
        M->>S: 杭州
        S->>U: 杭州
        M->>S: 是
        S->>U: 是
        M->>S: 浙江省
        S->>U: 浙江省
        M->>S: 的省会
        S->>U: 的省会
    end
```

那么，如何设计一套统一的底层推理逻辑，同时支持这两种输出方式？Python 的生成器（Generator）为此提供了一种简洁的实现方式。

### 3.1 return 与 yield

先用生成三个数字的例子观察交付时机。下面两段 Python 不依赖模型和 GPU。

```python
def collect_numbers():
    outputs = []
    for i in range(3):
        print("生成", i)
        outputs.append(i)
    return outputs

print("收到", collect_numbers())
```

程序先打印三次“生成”，最后打印一次 `收到 [0, 1, 2]`。换成生成器函数，调用方可以在下一个数字产生前处理当前数字。

```python
def generate_numbers():
    for i in range(3):
        print("生成", i)
        yield i

for number in generate_numbers():
    print("收到", number)
```

```text
生成 0
收到 0
生成 1
收到 1
生成 2
收到 2
```

```mermaid
flowchart TB
    subgraph R["普通函数 · 收集后返回"]
        A["生成 0"] --> B["生成 1"] --> C["生成 2"]
        C --> D["return 整个列表"] --> E["用户收到 0、1、2"]
    end
    subgraph Y["生成器 · 逐次交付"]
        F["生成 0"] --> G["yield 0"]
        G -.->|"next()"| H["生成 1"] --> I["yield 1"]
        I -.->|"next()"| J["生成 2"] --> K["yield 2"]
    end
    style D fill:#e8edfa,color:#24385d
    style G fill:#e4f3ed,color:#205440
    style I fill:#e4f3ed,color:#205440
    style K fill:#e4f3ed,color:#205440
```

| 观察点 | 示例中的普通函数 | 示例中的生成器 |
|---|---|---|
| 交付时机 | `return` 时交付整个列表 | 每次 `yield` 交付一项 |
| 执行位置 | 返回后这次调用结束 | 暂停在 `yield`，保留局部变量和循环位置 |
| 获取后续结果 | 重新调用函数 | 对同一个对象调用 `next()` |
| 在推理中的用途 | 聚合出完整回答 | 交付文本事件和音频块 |

### 3.2 Generator 的执行机制

重新创建一个生成器，先别写 `for` 循环。试着在下面每一行设置断点。

```python
numbers = generate_numbers()    # 只创建生成器，还没有打印“生成”
first = next(numbers)           # 打印“生成 0”，返回 0
second = next(numbers)          # 从上一次暂停处继续，返回 1
third = next(numbers)           # 返回 2
assert next(numbers, None) is None
```

```mermaid
sequenceDiagram
    participant U as 调用方
    participant G as 生成器
    U->>G: generate_numbers()
    Note over G: 函数体尚未执行
    U->>G: next()
    G-->>U: yield 0
    Note over G: 保存循环位置和局部变量
    U->>G: next()
    G-->>U: yield 1
    U->>G: next()
    G-->>U: yield 2
    U->>G: next()
    G-->>U: StopIteration
```

这体现了生成器的三个特性。**惰性执行**让调用方决定何时开始，**状态保持**让循环可以从暂停处继续，**增量输出**让用户提前拿到部分结果。

注意最后一次取值。交付 2 时，函数还停在 `yield`。再取一次，循环才真正结束。普通的 `next(numbers)` 此时会抛出 `StopIteration`，上例指定了默认值 `None`。推理流同样需要正常读完或主动关闭，才能完成清理。

### 3.3 为什么源码里没有显式调用 next()？

```python
for output in omni.stream(request):
    print(output.modality, output.chunk_idx)
```

`for` 通过迭代器协议自动获取下一项。上面的控制流程可以展开成以下写法。两段代码任选其一，分别运行会发起两次推理。

```python
events = iter(omni.stream(request))
while True:
    try:
        output = next(events)
    except StopIteration:
        break
    print(output.modality, output.chunk_idx)
```

```mermaid
flowchart TB
    A["for output in events"] --> B["iter(events)"]
    B --> C["next(iterator)"]
    C -->|"取得一个事件"| E["执行循环体"]
    E --> C
    C -->|"StopIteration"| F["结束循环"]
    style C fill:#e8edfa,color:#24385d
    style E fill:#e4f3ed,color:#205440
```

当外层函数自己也是生成器时，它可以用 `for` 读取底层事件，处理后再 `yield` 给调用者。这正是 [Omni 的三层生成器](./user-interface-sync#nested-generators) 传递结果的方式。

### 3.4 同步与流式是两个独立概念

```python
import time

for output in omni.stream(request):
    print(output.modality)
    time.sleep(2)
```

上面的脚本会提前收到事件，但每次休眠两秒期间，当前调用链不会主动发起下一轮调度。已经提交给 GPU 的工作仍可能继续。生成器本身不会创建后台线程。

| 概念 | 它回答的问题 |
|---|---|
| 同步 | 获取结果或下一个事件时，调用方会阻塞多久？ |
| 异步 | 等待期间，事件循环能否处理其他任务？ |
| 流式 | 完整结果产生前能否消费部分输出？ |
| 批处理 | 多条请求能否合并计算？ |

| 调用方式 | 获取完整结果 | 逐事件交付 |
|---|---|---|
| 同步 `Omni` | `omni.generate(request)` | `for event in omni.stream(request)` |
| 异步 `AsyncOmni`（规划中） | `await omni.generate(request)` | `async for event in omni.stream(request)` |

读到这里，可以再问一个问题。用户每取一次结果，模型就恰好计算一次吗？第二篇将用[两个请求、三轮调度和六个事件](./user-interface-sync#step-and-yield)逐次验证。


## 4. 从一次调用看六个核心概念

最初的四个问题涵盖了从加载模型到获取结果的过程。看过七种用法后，还需要考虑两个时间范围不同的问题。

- **Request Lifecycle（请求生命周期）**　游客中途离开时，如何只停止他的回答，让其他游客继续收听？
- **Engine Lifecycle（引擎生命周期）**　导览服务何时启动后台推理循环？服务关闭时，如何结束所有后台工作？

加上这两个生命周期，用户接口就从四个基本需求扩展到六个核心概念。

```mermaid
flowchart TB
    A["User Interface"]
    A --> B["Pipeline"]
    A --> C["Request"]
    A --> D["Inference Entry"]
    A --> E["Output / Result"]
    A --> F["Request Lifecycle"]
    A --> G["Engine Lifecycle"]
    B --> B1["加载与装配模型"]
    C --> C1["描述推理输入"]
    D --> D1["Omni / AsyncOmni"]
    E --> E1["获取增量或完整结果"]
    F --> F1["提交、完成、取消"]
    G --> G1["启动与关闭"]
    style A fill:#e8edfa,color:#24385d
    style D fill:#e4f3ed,color:#205440
    style F fill:#fff1d6,color:#795313
    style G fill:#fff1d6,color:#795313
```

| 概念 | 在导览程序里负责什么 | 什么时候变化 |
|---|---|---|
| Pipeline | 加载权重，装配 Thinker、Talker 和 Token2Wav | 换模型或部署设备时 |
| Request | 保存本次提示词、音色和可选的图片等输入 | 每次提问 |
| Inference Entry | 决定由当前调用推进推理，还是由后台循环推进 | 选择离线脚本或在线服务时 |
| Output / Result | 交付一个文本或音频事件，或一条请求的完整回答 | 每次产生事件或完成请求时 |
| Request Lifecycle | 跟踪一位游客的回答，处理完成、取消或失败 | 从提交到该请求结束 |
| Engine Lifecycle | 启动后台循环，关闭时清理仍在等待的工作 | 从服务启动到退出 |

这六项描述职责。写一个单次推理脚本，用到的具体类型只有 `Qwen25OmniPipeline`、`Qwen25OmniRequest`、`Omni` 和返回的 `Qwen25OmniResult`。后台循环与 `AsyncOmni` 属于规划中的在线接口。

## 5. 为什么要显式写出 Pipeline 和 Request？

把“介绍杭州”改为“生成一段西湖日出的视频”，问题就变了。音色对语音有意义，视频关心帧数和分辨率。若把所有参数塞进 `generate()`，调用前很难判断哪些参数对当前模型有效。

显式装配让编辑器能沿着 Pipeline 找到对应的输入和结果类型。框架只需要统一调用方式。

```mermaid
flowchart TB
    P["Qwen25OmniPipeline · 加载一次"] --> O["Omni"]
    R["Qwen25OmniRequest · 每次创建"] --> O
    O -->|"generate(request)"| F["Qwen25OmniResult · 完整文字与语音"]
    O -->|"stream(request)"| S["OmniOutput · 本次产生的文本或音频块"]
    style O fill:#e8edfa,color:#24385d
    style F fill:#e4f3ed,color:#205440
    style S fill:#fff1d6,color:#795313
```

如果应用只需要保存一份完整的导览，选 `generate()`。如果游客希望尽快听到第一句话，选 `stream()`。两条路径各自会执行一次推理，读取已有结果时无需再调用一次。

## 6. 按使用场景继续阅读

| 我现在要做什么 | 对应入口 | 阅读 |
|---|---|---|
| 保存一段语音、批量生成城市介绍、边生成边播放 | 开发版 `Omni` | [第 2 篇 · 同步推理](./user-interface-sync) |
| 同时接待多位游客，允许某一位中途退出 | 规划中的 `AsyncOmni` | [第 3 篇 · 异步请求生命周期](./user-interface-async) |
| 让新模型也能用同一个入口 | `OmniPipeline` 协议 | [第 4 篇 · 契约与内部实现](./architecture#protocol) |
