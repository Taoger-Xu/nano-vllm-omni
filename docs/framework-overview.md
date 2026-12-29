---
pageClass: model-guide
description: 从一次前向计算出发，理解 Stage 如何统一异构计算，Orchestrator 如何协调多阶段推理。
---

# 多阶段推理系统的抽象：Stage 与 Orchestrator

推理框架层设计 · 第 1 篇

运行 `omni.generate(request)` 时，Thinker 已经生成了“杭州”，为什么还听不到声音？要回答这个问题，先看每个阶段算到了哪一步，再看阶段之间的数据有没有送到。

**Stage 管理一个阶段的执行状态，Orchestrator 协调多个阶段的调度与数据流转。**

源码定位 · [stages/base.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/base.py) · [orchestrator.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/orchestrator.py)

## 1. 为什么需要 Stage？

假设我们已经实现了一个 Transformer 模型。最简单的推理过程可以用下面的伪代码表示。

```python
model = load_model()
inputs = preprocess(prompt)
outputs = model.forward(inputs)
result = postprocess(outputs)
```

模型开发者关注如何完成一次前向传播。推理框架开发者还需要考虑以下问题。

- 如何接收多个用户请求？
- 如何将多个请求组成一个 Batch？
- 如何管理计算过程中的中间状态？
- 如何判断请求是否完成？
- 如何取消正在执行的请求？
- 如何释放已经占用的资源？

一次推理可能包含多次模型计算。例如，LLM 在多轮 Decode 之间保留 Token 序列与 KV Cache，扩散模型在迭代去噪时保留当前 Latent 和时间步。为了让同一条请求能从上次停下的位置继续计算，我们引入一个更高层次的执行抽象。

> **Stage 是一个具有独立执行状态、能够接收请求、逐步推进计算并产生输出的逻辑执行单元。**

以自回归阶段为例，调度器从请求队列中选择本轮序列，ModelRunner 组织模型计算。输出处理逻辑更新请求状态，并把本轮结果交给上层。

![自回归 Stage 内部的队列、调度、计算与状态更新](/framework-overview/stage.svg)

## 2. 如何统一不同 Stage 的计算接口？

| 执行范式 | 一轮计算 | 两轮之间保留什么 | 典型组件 |
|---|---|---|---|
| Autoregressive | Prefill 或 Decode | Token 序列、KV Cache | Thinker、Talker |
| Diffusion | 推进一步去噪 | Latent、时间步、条件 | DiT、Video DiT |
| Generation | 处理就绪的输入块 | 待处理分块和必要的上下文 | Token2Wav、VAE Decoder |

从推理框架的视角观察，这三种计算方式都需要考虑五个问题。

| 问题 | 统一接口 |
|---|---|
| 如何接收新的请求？ | `add_request()` |
| 如何追加已有请求的输入？ | `update_request()` |
| 如何推进一轮计算？ | `step()` |
| 如何判断是否还有工作？ | `has_pending()` |
| 如何取消指定请求？ | `abort()` |

这五个问题构成了统一的阶段执行接口 `BaseStage`。

![BaseStage 的五个执行接口](/framework-overview/base.svg)

`Orchestrator` 通过 `BaseStage` 调用 `step()`。三个具体实现各自决定如何推进一轮计算，并返回统一的 `list[StageOutput]`。

![同一个 step 接口分别执行自回归、去噪和块级生成](/framework-overview/dispatch.svg)

| 统一接口 | [ARStage](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/ar/ar_stage.py) | [DiffusionStage](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/diffusion_stage.py) | [GenStage](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/gen_stage.py) |
|---|---|---|---|
| `add_request()` | 初始化生成序列 | 初始化去噪状态 | 加入输入队列 |
| `update_request()` | 追加流式输入 | 当前未实现追加 | 追加输入块 |
| `step()` | 执行 Prefill 或 Decode | 推进一步去噪 | 执行块级生成 |
| `has_pending()` | 检查等待和运行序列 | 检查未完成的扩散请求 | 检查待处理输入块 |
| `abort()` | 释放序列与 KV Cache | 清除 Latent 等请求状态 | 移除待处理输入 |

`update_request()` 是可选接口。基类默认抛出 `NotImplementedError`，需要持续接收上游数据的阶段自行实现。

## 3. 从单个 Stage 到多个 Stage

对于输入已经完整到达的单个 Stage，可以用下面的循环驱动推理。

```python
stage.add_request(payload)

while stage.has_pending():
    outputs = stage.step()
```

Qwen2.5-Omni 包含两个 `ARStage` 和一个 `GenStage`。Thinker 生成文字，Talker 根据上游条件生成音频码，Token2Wav 将音频码解码为波形。

![Qwen2.5-Omni 的三个阶段与两种用户输出](/framework-overview/qwen.svg)

每个 Stage 都能独立管理自己的执行状态。把它们连接起来，还要处理以下协作关系。

| 协作类型 | 具体问题 |
|---|---|
| 请求路由 | 一条请求应该从哪个 Stage 进入？ |
| 阶段依赖 | Talker 需要 Thinker 的哪些输出？ |
| 执行调度 | 每一轮应该按照什么顺序执行各个 Stage？ |
| 数据转换 | Thinker 的输出如何转换成 Talker 的输入？ |
| 数据传输 | 怎样将转换后的数据交给 Talker？ |
| 分块协作 | Talker 产生多少个音频码后可以启动 Token2Wav？ |
| 输出路由 | 哪些阶段的结果需要交付给用户？ |
| 生命周期管理 | 如何判断整条流水线已经完成？如何取消分布在多个阶段中的同一条请求？ |

> **Orchestrator 是负责协调多个 Stage 的执行顺序、数据流转、请求生命周期和输出交付的全局编排器。**

![Omni 通过编排器调度三个阶段，虚线表示数据传递](/framework-overview/control.svg)

实线表示谁调用谁，虚线表示数据依赖。只看数据，就能看到同一份 Thinker 输出有两个去向。

![Thinker 同时输出文字和下游条件，Talker 生成音频码供声码器解码](/framework-overview/data.svg)

## 4. 如何抽象阶段之间的协作？

| 核心问题 | 对应抽象 |
|---|---|
| 多个 Stage 如何组织？ | `PipelineConfig`、`StageConfig` |
| 谁协调多个 Stage 的执行？ | `Orchestrator` |
| 上游输出如何转换成下游输入？ | `BaseStageInputProcessor` |
| 数据如何在不同 Stage 之间传输？ | `BaseConnector` |
| 阶段之间传递什么数据？ | `StagePayload`、`StageOutput` |

![配置、编排、转换、传输和数据契约的分工](/framework-overview/roles.svg)

### 4.1 阶段依赖如何表示？

不同模型的阶段数量、计算类型和连接方式可以不同。下面用三条简化的流水线说明。

![语音、图片和视频生成流水线的阶段组合](/framework-overview/models.svg)

`StageConfig` 描述单个阶段，`PipelineConfig` 描述整条流水线。下面摘取 [Qwen2.5-Omni 配置](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/models/qwen2_5_omni/pipeline.py) 中与拓扑有关的字段。

```python
stages = (
    StageConfig(
        stage_id=0, model_stage="thinker",
        execution_type=StageExecutionType.AR,
        input_sources=(), final_output=True, final_output_type="text",
    ),
    StageConfig(
        stage_id=1, model_stage="talker",
        execution_type=StageExecutionType.AR,
        input_sources=(0,), final_output=False,
    ),
    StageConfig(
        stage_id=2, model_stage="token2wav",
        execution_type=StageExecutionType.GENERATION,
        input_sources=(1,), final_output=True, final_output_type="audio",
    ),
)
```

`stage_id` 标识阶段，`execution_type` 指定执行范式。`submit()` 将请求送入所有 `input_sources` 为空的入口阶段。这里仅有 Thinker 接收原始输入，Talker 和 Token2Wav 分别依赖阶段 0 和阶段 1。

![配置确定三个阶段的输入来源和两个输出分支](/framework-overview/topology.svg)

### 4.2 StageInputProcessor 如何转换数据？

`thinker.step()` 返回的是一组 `StageOutput`，而 `talker.add_request()` 接收一个符合 Talker 输入要求的 `StagePayload`。模型专属处理器负责提取和转换所需的 Token、Embedding 或隐藏状态。

再看 Talker 到 Token2Wav 的连接。Talker 逐个生成音频码，声码器需要一段连续的音频码。处理器按请求累积数据、分块，并保留必要的左侧上下文。图中的四个 Token 仅用于演示。

![处理器把多个音频码合并成一个输入块](/framework-overview/processor.svg)

[BaseStageInputProcessor](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/processor.py) 的核心接口如下。

```python
def process(
    self, upstream_output: StageOutput, async_chunk: bool = False,
) -> list[StagePayload]: ...

def cleanup(self, req_id: str) -> None: ...
```

`process()` 可以返回零个、一个或多个输入块。数据暂时不够时返回空列表，阶段完成或请求取消时由 `cleanup()` 清理缓冲。

### 4.3 Connector 如何传输数据？

![StageInputProcessor 生成载荷，Connector 把载荷送往下游](/framework-overview/connector.svg)

[BaseConnector](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/connector.py) 通过阶段编号区分连接，通过请求 ID 清理在途数据。

```python
def put(self, from_stage: int, to_stage: int, payload: StagePayload) -> None: ...

def get_all(self, from_stage: int, to_stage: int) -> list[StagePayload]: ...

def has_pending(self) -> bool: ...

def drop_request(self, req_id: str) -> None: ...
```

| 部署方式 | 可用的传输机制 |
|---|---|
| 单进程、单 GPU | 内存队列、Tensor 引用，当前由 `InProcessQueueConnector` 实现 |
| 单机、多进程 | 共享内存、CUDA IPC |
| 单机、多 GPU | GPU P2P、NCCL |
| 多机、多 GPU | 网络通信、RDMA 等 |

后三行是可选的扩展方向。当前进程内队列只传递引用。

### 4.4 一次完整的阶段间传递

![编排器转换并投递上游结果，首次输入与后续分块分别进入不同接口](/framework-overview/handoff.svg)

编排器在 `_deliver_incoming()` 中检查 `(req_id, stage_id)` 是否已活跃。首次接收时创建阶段状态，后续输入沿用已有状态。**Processor 决定如何转换，Connector 负责传输，Orchestrator 决定何时交给哪个阶段。**

## 5. 多个 Stage 如何协同计算？

### 5.1 串行执行

等待上游生成完整结果，再启动下游。这样实现简单，但用户需要等到全部音频码生成后，声码器才能开始解码。

![串行执行时每个下游都等待上游完成](/framework-overview/serial.svg)

### 5.2 流水线执行

当处理器可以提前交付分块、下游支持追加输入时，前一阶段还在生成，后一阶段就可以开始处理已经就绪的数据。下面按块示意交付顺序，实际文本、音频码与波形块的数量未必一一对应。

![按块交付时用户可以提前收到第一段音频](/framework-overview/stream.svg)

在 Qwen 的[阶段处理器](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/models/qwen2_5_omni/processor.py)中，`async_chunk=True` 允许 Thinker 完成 Prefill 后就向 Talker 交付首批条件。`omni.stream()` 控制用户怎样取事件，`async_chunk` 控制阶段间何时交付数据。

### 5.3 为什么优先检查下游？

数据从 Thinker 流向 Token2Wav。

![数据方向从阶段 0 到阶段 2](/framework-overview/forward.svg)

当前编排器按阶段 ID 降序检查。Qwen 的阶段编号从上游到下游递增，所以检查顺序恰好相反。

![调度检查顺序从阶段 2 到阶段 0](/framework-overview/reverse.svg)

假设各阶段每轮都能处理一个块，A、B、C 分别表示文本条件、音频码和波形。

| 调度轮次 | Token2Wav | Talker | Thinker |
|---|---|---|---|
| Step 1 | 等待 | 等待 | 生成 A1 |
| Step 2 | 等待 | A1 → B1 | 生成 A2 |
| Step 3 | B1 → C1 | A2 → B2 | 生成 A3 |
| Step 4 | B2 → C2 | A3 → B3 | 已完成 |
| Step 5 | B3 → C3 | 已完成 | 已完成 |

第 3 轮开始时，Token2Wav 先消费已就绪的 B1。Talker 随后产生 B2，此时声码器已检查过，B2 要等到第 4 轮才会被接收。当前单线程依次调用各阶段，表格同一行表示一轮调度。双卡上的计算重叠还需要独立的执行机制。

## 6. 哪些结果需要返回给用户？

同一份 `StageOutput` 可以同时参与下游计算并产生用户可见的事件。编排器分别检查 `final_output` 和下游连接。

![Thinker 的输出同时用于文字交付和语音生成](/framework-overview/outputs.svg)

| Stage | 下游阶段 | `final_output` | `final_output_type` |
|---|---|---|---|
| Thinker | Talker | `True` | `text` |
| Talker | Token2Wav | `False` | 无用户输出 |
| Token2Wav | 无 | `True` | `audio` |

`final_output=True` 表示该阶段产生用户可见的结果。Thinker 仍有下游，所以即使文字事件标记了 `finished=True`，用户也可能还在等待音频。

## 7. 如何管理整条请求的生命周期？

同一条请求可能在多个组件中同时保留状态。

![同一请求在三个阶段、传输队列和分块处理器中的状态](/framework-overview/state.svg)

### 7.1 如何判断推理已经完成？

Thinker 已完成计算，最后一块数据刚进入 Connector，Talker 尚未接收。这一刻，两个阶段可能同时空闲。

![阶段暂时空闲时传输队列仍可能存在数据](/framework-overview/pending.svg)

因此，`has_pending()` 同时检查传输队列和所有阶段。

```python
def has_pending(self) -> bool:
    return self.connector.has_pending() or any(
        stage.has_pending() for stage in self.stages.values()
    )
```

这个方法回答整个系统是否还有工作。多请求并发时，A 可能已完成而 B 仍在生成。异步入口通过 `OutputMessage` 独立接收每条请求的终态。

### 7.2 如何取消请求？

![按请求 ID 清理各阶段、传输队列和处理器缓冲](/framework-overview/abort.svg)

`abort(req_id)` 先标记请求已取消，再清理队列、各阶段及处理器，最后移除对应的活跃阶段记录。后续投递和收集结果时，编排器会跳过已取消的请求。

## 8. Orchestrator 的统一接口

| 问题 | 接口 |
|---|---|
| 如何向多阶段系统提交请求？ | `submit(payload) -> str` |
| 如何推进整个流水线的一轮计算？ | `step() -> list[OmniOutput]` |
| 如何判断整个系统是否仍有任务？ | `has_pending() -> bool` |
| 如何取消指定请求及其关联计算？ | `abort(req_id) -> None` |
| 如何持续推进并逐个交付事件？ | `run_until_complete() -> Iterator[OmniOutput]` |

![编排器的提交、推进、状态检查、取消与持续驱动接口](/framework-overview/orchestrator.svg)

同步入口提交请求后，遍历 `run_until_complete()`。每轮可能没有可见输出，也可能同时产生多条事件。

```python
def run_until_complete(self) -> Iterator[OmniOutput]:
    while self.has_pending():
        for output in self.step():
            yield output
```

## 9. Stage 与 Orchestrator 的抽象关系

两者都维护状态，也都允许调用方逐步推进。区别在于管理范围。

| 操作 | Stage | Orchestrator |
|---|---|---|
| 接收请求 | `add_request()` | `submit()` |
| 追加输入 | `update_request()` | `_deliver_incoming()` 协调投递 |
| 推进计算 | `step()` | `step()` |
| 检查状态 | `has_pending()` | `has_pending()` |
| 取消请求 | `abort()` | `abort()` |
| 输入 | `StagePayload` | `StagePayload` |
| 输出 | `StageOutput` 列表 | `OmniOutput` 列表 |
| 管理范围 | 单个阶段 | 整条流水线 |

![提交进入入口阶段，调度与取消覆盖整条流水线](/framework-overview/layers.svg)

## 两个 step()，断点应该打在哪里？

回到开头的问题。先在 Thinker 的 `step()` 检查有没有产生结果，再在 `_deliver_incoming()` 检查 Talker 是否收到条件，最后看声码器的输入缓冲是否已经成块。

| 观察位置 | 一次调用能回答的问题 | 返回值 |
|---|---|---|
| `stage.step()` | 当前阶段为哪些请求算出了结果？ | `list[StageOutput]` |
| `orchestrator.step()` | 这一轮跨阶段调度产生了哪些用户可见事件？ | `list[OmniOutput]` |
| `next(omni.stream(...))` 的首次取值 | 为拿到首个事件推进了多少轮？ | 一个 `OmniOutput`，或迭代结束 |

调试时先保存 `events = omni.stream(request)`，再反复执行 `next(events)`。同一轮可以产生多个事件，所以第二次取值可能直接返回，也可能需要推进多轮。第 5 章用两个 CPU 阶段复现一次空输出。

## 运行时到底在哪里？

`Pipeline` 把阶段和连接装配起来。请求到达后，队列、缓存、分块缓冲和完成状态持续变化。维护这些状态并推进执行的机制合起来就是运行时。当前同步入口驱动生成器，编排器遍历阶段，阶段内部选择本轮任务。暂停消费时，这条调用链也暂停调度。

## 本部分阅读路线

第 1～10 章对照已有实现。第 11～12 章从单卡同步实现出发，讨论尚待实现的设计。

| 章节 | 要回答的问题 |
|---|---|
| [01 · 多阶段推理系统的抽象：Stage 与 Orchestrator](./framework-overview) | Stage 如何统一计算，Orchestrator 如何协调阶段？ |
| [02 · Pipeline 与 StageConfig](./framework-pipeline) | 谁定义阶段依赖，谁装配实例？ |
| [03 · 数据契约与请求生命周期](./framework-contracts) | 文字结束后为什么还要等待音频？ |
| [04 · Stage 的统一执行抽象](./framework-execution) | 三种计算范式如何共用 step()？ |
| [05 · Orchestrator 与多阶段编排](./framework-orchestrator) | 一轮没有输出，为什么还要继续运行？ |
| [06 · Connector 与 StageInputProcessor](./framework-transfer) | 如何把七个音频码分成三块并保留左上下文？ |
| [07 · Scheduler 与连续批处理](./framework-scheduler) | 新请求如何加入下一轮计算？ |
| [08 · ModelRunner 与模型执行](./framework-runner) | 一批变长序列如何得到各自的下一个 Token？ |
| [09 · KV Cache 与显存管理](./framework-kv-cache) | 900 MiB 能容纳多少个 KV 块？ |
| [10 · Engine Loop 与异步运行时](./framework-runtime) | 用户暂停读取时谁继续推进推理？ |
| [11 · StageWorker 与物理执行（设计）](./framework-worker) | 阶段逻辑和设备资源怎样分工？ |
| [12 · 双卡流水线并行（设计）](./framework-parallel) | 如何验证两张 GPU 的计算真的重叠？ |

---

上一篇 · [用户接口设计](./user-interface)

下一篇 · [02 · Pipeline 与 StageConfig](./framework-pipeline)
