---
pageClass: model-guide
description: 用 Qwen2.5-Omni 生成一段杭州语音导览，从第一次调用理解用户接口的六个核心概念。
---

# 使用示例与核心抽象

用户接口设计 · 第 1 篇

用户输入“介绍一下杭州”，应用要在屏幕上显示回答，同时播放语音。第一次写这个程序，你需要知道四件事：加载哪个模型、传什么输入、怎样开始推理、从哪里拿到文字和声音。

## 1. 最短的调用能表达什么？

先写出期望的使用方式。读下面几行代码，看看哪些参数在第二次提问时还会用到。

```python
from nano_vllm_omni import Omni

omni = Omni(model="Qwen/Qwen2.5-Omni-3B")
result = omni.generate(prompt="介绍一下杭州", speaker="Chelsie")

print(result.text)
print(result.audio, result.sample_rate)
```

::: info 接口草图
这段简写表达用户意图，当前 `Omni` 构造函数接收 `pipeline`，`generate()` 接收一个请求对象。运行时请使用下一节的显式写法。
:::

下一位游客想听苏州，只需要换提示词。模型和权重可以留在显存里。若游客改用另一种音色，变化的也是本次输入。由此得到第一条边界：**加载一次模型，每次提问创建一条请求。**

## 2. 用户如何使用 nano-omni？

| 使用场景 | 等待完整结果 | 逐块接收 | 多条请求 |
|---|---|---|---|
| 离线脚本 · 开发版 | `generate()` | `for` + `stream()` | `generate_batch()` |
| 在线应用 · 规划中 | `await generate()` | `async for` + `stream()` | 独立提交，可用 `gather()` 等待 |

### 2.1 同步单请求推理

以下示例对应包含 `nano_vllm_omni/entrypoints/omni.py` 的开发版。准备好 GPU 环境与 Qwen2.5-Omni-3B 权重，替换本地目录后，在仓库根目录运行。环境准备见 [Qwen 接入实战](./Qwen2.5-Omni-3B-practice)。

```python
from nano_vllm_omni import Omni
from nano_vllm_omni.models.qwen2_5_omni import (
    Qwen25OmniPipeline,
    Qwen25OmniRequest,
)

# 加载一次，后续请求复用这条流水线
pipeline = Qwen25OmniPipeline.from_pretrained(
    "/models/Qwen2.5-Omni-3B",
    device="cuda:0",
    async_chunk=True,
)
omni = Omni(pipeline)

# 每位游客有自己的问题和音色
request = Qwen25OmniRequest(prompt="介绍一下杭州", speaker="Chelsie")
result = omni.generate(request)

# 文本可直接显示，波形和采样率一起交给播放器
print(result.text)
print(result.audio.shape, result.sample_rate)
print(f"语音时长 {result.audio.numel() / result.sample_rate:.2f} 秒")
```

`result.audio` 是单声道波形。假设得到 48,000 个采样点，采样率为 24,000 Hz，这段语音就有 2 秒。打印张量只会显示数值。要试听，可以让仓库示例直接保存 WAV 文件。

```bash
PYTHONPATH=. python examples/run_qwen25_omni.py \\
  --model-path /models/Qwen2.5-Omni-3B \\
  --prompt "介绍一下杭州" --speaker Chelsie \\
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

游客想边看字幕边听语音时，改用 `stream()`。每次迭代得到一个 `OmniOutput` 事件。这里用应用提供的 `play_audio` 表示播放函数，传入波形和采样率。没有播放器时，可以将这一行换成 `print(output.audio.shape)`。

```python
for output in omni.stream(request):
    if output.modality == "text":
        print(output.text or "", end="", flush=True)
    elif output.modality == "audio" and output.audio is not None:
        play_audio(output.audio, output.sample_rate)
```

文字结束后仍可能有音频到达，应继续读取直到迭代结束。若只想试听第一块，见[提前关闭输出流](./user-interface-sync)。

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

## 3. 从一次调用看六个核心概念

前四项描述一次推理。后两项来自应用持续运行时的两个问题：一位游客离开时，怎么停止他的回答？整个导览服务关机时，怎么结束所有后台工作？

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

## 4. 为什么要显式写出 Pipeline 和 Request？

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

## 5. 按使用场景继续阅读

| 我现在要做什么 | 对应入口 | 阅读 |
|---|---|---|
| 保存一段语音、批量生成城市介绍、边生成边播放 | 开发版 `Omni` | [第 2 篇 · 同步推理](./user-interface-sync) |
| 同时接待多位游客，允许某一位中途退出 | 规划中的 `AsyncOmni` | [第 3 篇 · 异步请求生命周期](./user-interface-async) |
| 让新模型也能用同一个入口 | `OmniPipeline` 协议 | [第 4 篇 · 契约与内部实现](./architecture#protocol) |
