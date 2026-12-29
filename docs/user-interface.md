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

## 2. 用开发版生成第一段语音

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

第二次提问只需两行。这里复用了同一个 `omni`，不会再次加载权重。

```python
suzhou = Qwen25OmniRequest(prompt="介绍一下苏州", speaker="Chelsie")
print(omni.generate(suzhou).text)
```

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
