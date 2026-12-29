---
pageClass: model-guide
description: "谁定义阶段依赖，谁装配实例？"
---

# Pipeline 与 StageConfig

[推理框架层设计](./framework-overview) · 第 2 篇

源码定位 · [config.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/config.py) · [models/qwen2_5_omni/pipeline.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/models/qwen2_5_omni/pipeline.py)

Qwen2.5-Omni 的 Thinker 和 Talker 都是 `ARStage`，为什么只有 Thinker 的文字会显示在屏幕上？决定输出去向的是阶段配置。执行类型只说明这一阶段怎样计算。

## 先读配置，再看装配

```mermaid
flowchart TB
    A["build_qwen25_omni_pipeline_config()"] --> B["PipelineConfig"]
    B --> C["StageConfig × 3"]
    C --> D["Qwen25OmniPipeline 装配阶段"]
    W["模型权重与解码函数"] --> D
    D --> E["两个 ARStage 和一个 GenStage"]
    E --> O["Orchestrator"]
    F["Processor 与 Connector"] --> O
    style B fill:#e8edfa,color:#24385d
    style D fill:#fff1d6,color:#795313
    style O fill:#e4f3ed,color:#205440
```

`PipelineConfig` 描述设备、分块策略和阶段列表。`StageConfig` 描述一个阶段的输入来源、执行类型、输出和调度预算。模型专属 Pipeline 创建具体对象，再通过 `OmniPipeline.orchestrator` 把已装配的编排器交给入口。

## CPU 实验 · 不加载权重也能检查拓扑

```python
from nano_vllm_omni.models.qwen2_5_omni.pipeline import (
    build_qwen25_omni_pipeline_config,
)

cfg = build_qwen25_omni_pipeline_config("Qwen/Qwen2.5-Omni-3B", device="cpu")
for s in cfg.stages:
    print(s.stage_id, s.model_stage, s.input_sources, s.final_output)

assert [s.stage_id for s in cfg.stages if not s.input_sources] == [0]
assert [s.final_output_type for s in cfg.stages if s.final_output] == ["text", "audio"]
```

| 阶段 | `input_sources` | 用户收到什么 |
|---|---|---|
| 0 · Thinker | `()` | 文字 |
| 1 · Talker | `(0,)` | 音频码只送入下游 |
| 2 · Token2Wav | `(1,)` | 音频 |

## 改一个字段会发生什么？

如果仅关闭 Thinker 的 `final_output`，编排器仍会处理 0 → 1 的连接，但完整结果的聚合器将收不到文字事件。若把 Talker 的 `input_sources` 改为空，它会被当成入口，收到未经 Thinker 转换的用户输入。排查缺少输出与输入格式错误时，应分别检查这两个字段。

---

上一篇 · [01 · 从 Model 到 Stage，再到 Orchestrator](./framework-overview)

下一篇 · [03 · 数据契约与请求生命周期](./framework-contracts)
