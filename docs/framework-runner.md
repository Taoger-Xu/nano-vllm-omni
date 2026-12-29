---
pageClass: model-guide
description: "一批变长序列如何得到各自的下一个 Token？"
---

# ModelRunner 与模型执行

[推理框架层设计](./framework-overview) · 第 8 篇

源码定位 · [stages/ar/model_runner.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/ar/model_runner.py) · [stages/ar/ar_stage.py](https://github.com/Taoger-Xu/nano-vllm-omni/blob/main/nano_vllm_omni/stages/ar/ar_stage.py)

调度器选中了 A 和 B，A 需要计算 3 个位置，B 需要计算 2 个位置。把它们合成一次前向计算后，如何从 5 行隐藏状态中取出两条请求各自的下一个 Token？

## 1. 从序列列表到模型输入

```mermaid
flowchart TB
    S["ARStage.step()"] --> R["ARModelRunner.run(seqs, is_prefill)"]
    R --> K["compute_slot_mapping · 确定 KV 写入位置"]
    K --> E["embed_inputs · 嵌入、位置、每条序列本轮长度"]
    E --> F["forward_layers · 得到所有位置的隐藏状态"]
    F --> L["每条序列取最后一行"]
    L --> P["compute_logits 与 sample"]
    F --> H["build_aux_outputs · 下游需要的辅助张量"]
    P --> O["按序列顺序返回 token_ids 和 aux_list"]
    H --> O
    style R fill:#e8edfa,color:#24385d
    style F fill:#e4f3ed,color:#205440
    style L fill:#fff1d6,color:#795313
```

通用 Runner 维护批次顺序、槽位和采样流程。模型后端 `BasePagedDecoderBackend` 提供嵌入、逐层计算、词表投影和辅助输出的实现。Thinker 和 Talker 可以共用调度接口，同时保留不同的输入处理逻辑。

## 2. CPU 实验 · 找到每条序列的末行

```python
rows = ["A0", "A1", "A2", "B0", "B1"]
seq_q_lens = [3, 2]
offset = 0
indices = []
for length in seq_q_lens:
    indices.append(offset + length - 1)
    offset += length
assert indices == [2, 4]
assert [rows[i] for i in indices] == ["A2", "B1"]
```

这里的长度只计算本轮送入模型的位置。前缀缓存命中后，历史长度可能远大于本轮长度。若直接取整个张量的最后一行，就只剩 B 的预测。

## 3. 为什么 Runner 还要返回辅助张量？

采样只需要每条序列的最后一行，而下游可能需要多行隐藏状态。`build_aux_outputs()` 可以访问完整的本轮嵌入和隐藏状态。`ARStage.step()` 再将采样结果与辅助数据按序列配对，形成带请求 ID 的 `StageOutput`。

验证时可运行 `python -m pytest -q tests/test_ar_stage.py::test_4_requests_3stage_ar_omni_pipeline`，跟踪四条请求穿过三个阶段时的顺序。

---

上一篇 · [07 · Scheduler 与连续批处理](./framework-scheduler)

下一篇 · [09 · KV Cache 与显存管理](./framework-kv-cache)
