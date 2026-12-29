---
pageClass: model-guide
description: "一轮没有输出，为什么还要继续运行？"
---

# Orchestrator 与多阶段编排

[推理框架层设计](./framework-overview) · 第 5 篇

源码定位 · [orchestrator.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/orchestrator.py) · [tests/test_stage_abstraction.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/tests/test_stage_abstraction.py)

用户调用一次 `generate()`，模型可能执行几十轮计算。上一部分从调用方看 `yield` 怎样交付事件。这一部分进入 [Orchestrator](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/orchestrator.py)，从执行侧看一轮里哪些阶段能运行。

## 1. 先把依赖关系写成配置

在 Qwen2.5-Omni 里，Thinker 的文字既能交给用户，又能参与语音生成。要表达这件事，需要独立回答两个问题。

| 配置 | 它回答的问题 | Qwen 示例 |
|---|---|---|
| `input_sources` | 该阶段从哪里接收数据？ | Talker 接收 Thinker 的输出 |
| `final_output` 和 `final_output_type` | 用户能否直接收到这一阶段的事件？ | Thinker 可以发出 text 事件 |

```mermaid
flowchart TB
    R["submit · 用户载荷"] --> T["0 · Thinker"]
    T -->|"final_output"| X["文字事件"]
    T -->|"0 → 1"| A["1 · Talker"]
    A -->|"1 → 2"| W["2 · Token2Wav"]
    W -->|"final_output"| Y["音频事件"]
    style T fill:#e8edfa,color:#24385d
    style X fill:#e4f3ed,color:#205440
    style Y fill:#e4f3ed,color:#205440
```

因此 `final_output=True` 的阶段仍然可以有下游。收到文字阶段的结束事件时，要继续消费语音事件。

## 2. 为什么从下游开始检查？

当前实现按 Stage ID 降序遍历，Qwen 的编号从上游到下游递增，因此检查顺序为 2 → 1 → 0。每到一个阶段，先投递该阶段的待收载荷，再检查它是否有工作。已经准备好的音频码有机会先解码，刚由 Thinker 产生的条件则要等下一轮 Talker 接收。

```mermaid
flowchart TB
    A["step()"] --> B["取出当前阶段的入队数据"]
    B --> C{"该阶段有工作吗？"}
    C -->|"有"| D["stage.step()"]
    D --> E["收集可见事件，处理并投递下游输入"]
    C -->|"无"| F{"还有阶段吗？"}
    E --> F
    F -->|"有"| B
    F -->|"无"| G["返回本轮事件列表"]
    style D fill:#e4f3ed,color:#205440
    style G fill:#fff1d6,color:#795313
```

下游优先依赖编号约定。装配新模型时要核对实际编号与依赖方向，框架当前没有根据任意依赖图自动推导逆拓扑序。

## 3. CPU 实验：第一轮返回空列表，请求结束了吗？

用两个透传的 `GenStage` 模拟前后两个阶段。只有第二个阶段面向用户输出。下面的代码可在安装项目后直接运行。

```python
from nano_vllm_omni import (
    GenStage, Orchestrator, PipelineConfig, StageConfig,
    StageExecutionType, StagePayload,
)

kind = StageExecutionType.GENERATION
first = StageConfig(0, "source", kind)
last = StageConfig(1, "target", kind, input_sources=(0,),
                   final_output=True, final_output_type="text")
config = PipelineConfig("", "demo", (first, last), device="cpu")
stages = {s.stage_id: GenStage(s, lambda batch: batch) for s in config.stages}
runtime = Orchestrator(config, stages)
runtime.submit(StagePayload("A", 0, token_ids=[42]))

assert runtime.step() == []
assert runtime.has_pending()
events = runtime.step()
assert [(e.req_id, e.token_ids) for e in events] == [("A", [42])]
assert not runtime.has_pending()
print(runtime.trace_summary())
```

| 调度轮次 | 先检查阶段 1 | 再检查阶段 0 | 返回值 |
|---|---|---|---|
| 第一轮 | 尚未收到数据 | 处理 A，写入 Connector | `[]` |
| 第二轮 | 取出 A，交付事件 | 空闲 | A 的事件 |

第一轮结束时，工作留在 Connector 中。`has_pending()` 因此同时检查各阶段和队列。若把第一轮结果为空当成结束条件，唯一的输出就会丢失。

## 4. 提前停止后，哪些状态需要回收？

重新运行上面的例子，在第一次 `step()` 后执行 `runtime.abort("A")`，再检查 `not runtime.has_pending()`。编排器按 ID 清理连接器、阶段、处理器和活跃阶段记录。若多个请求共享流水线，取消其中一条后其他请求仍可能保持活跃。

```bash
python -m pytest -q tests/test_stage_abstraction.py -k "abort or trace"
```

---

上一篇 · [04 · Stage 的统一执行抽象](./framework-execution)

下一篇 · [06 · Connector 与 StageInputProcessor](./framework-transfer)
