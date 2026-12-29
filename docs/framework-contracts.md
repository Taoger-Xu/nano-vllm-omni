---
pageClass: model-guide
description: "文字结束后为什么还要等待音频？"
---

# 数据契约与请求生命周期

[推理框架层设计](./framework-overview) · 第 3 篇

源码定位 · [payload.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/payload.py) · [pipeline.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/pipeline.py)

沿着同一个 `req_id` 追踪一条语音请求。用户传入提示词和音色，Thinker 消费 Token，Talker 产生音频码，应用最终拿到文字和波形。每次跨越接口时，接收方需要的信息都不同。

```mermaid
flowchart TB
    A["Qwen25OmniRequest"] -->|"prepare_request()"| B["StagePayload"]
    B --> C["Stage.step()"]
    C --> D["StageOutput"]
    D -->|"有下游"| P["Processor 与 Connector"]
    P -->|"下一阶段的 StagePayload"| C
    D -->|"final_output 为真"| E["OmniOutput"]
    E --> F["stream() 逐个交付"]
    E -->|"按 req_id 分组"| G["build_result()"]
    G --> H["Qwen25OmniResult"]
    style B fill:#fff1d6,color:#795313
    style D fill:#e8edfa,color:#24385d
    style E fill:#e4f3ed,color:#205440
```

## 转换发生在哪里？

| 源码位置 | 保留或转换的数据 |
|---|---|
| `Omni._make_batch()` | 按提交顺序分配 ID，即使某条请求无输出也保留位置 |
| `prepare_request()` | 编码输入，保留 ID，将音色写入 `metadata` |
| `StageOutput` | 包装本轮载荷，标明来源阶段与该阶段的完成状态 |
| `Orchestrator._to_omni_output()` | 根据配置确定模态，提取 Token、波形或图像等字段 |
| `Omni.stream()` | 有文本解码器时补充增量文字，字符未齐时文字可为空串 |
| `build_result()` | Qwen 聚合文本 Token 并拼接波形，返回模型专属结果 |

## 哪个信号允许停止读取？

假设用户已经收到最后一段文字。此时可能仍有音频码在队列中等待解码。

| 看到的信号 | 可以得出的结论 |
|---|---|
| `StagePayload.is_finished` | 这条输入流已送到末块 |
| `StageOutput.finished` | 该阶段完成了这条请求 |
| `OmniOutput.finished` | 产生该事件的阶段已结束 |
| `orchestrator.has_pending() == False` | 当前所有阶段与传输队列均无待处理任务 |

同步流应当迭代到结束。批量执行还要根据 ID 区分不同请求。若 A 的音频已全部交付而 B 仍在计算，全局忙碌标记不能告诉 A 何时退出。第 10 章会讨论独立的请求终态。

## CPU 实验 · 验证入口边界

```bash
python -m pytest -q tests/test_omni_pipeline.py
```

在 [Omni._run()](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/entrypoints/omni.py) 的提交与交付处比较 `req_id`。请求转换擅自更换 ID 会触发 `ValueError`，返回批次外的事件则触发 `RuntimeError`。两处检查防止结果归到错误的用户。

---

上一篇 · [02 · Pipeline 与 StageConfig](./framework-pipeline)

下一篇 · [04 · Stage 的统一执行抽象](./framework-execution)
