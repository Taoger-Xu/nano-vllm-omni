---
name: add-new-omni-model
description: 按照 nano-vllm-omni 的 Agent-Native 规范，接入第 1~5 类新全模态、扩散或世界模型的标准工作流。
---

# 新增全模态 / 扩散模型标准 SOP

## 模型接入文档

所有模型接入均须先阅读[文档开发规范](../../../docs/documentation-guide.md)，按抽象层次组织为模型架构、推理框架设计、接入实战、高级特性。开发进度归入路线图。

## 1. 明确所属分类与 Stage 拓扑
先对照 `docs/model_landscape_and_agent_native.md` 确认目标模型属于哪一类：
- **Category 1（语音/交互）**：`ARStage -> ARStage -> GenStage`
- **Category 2（2D 图像扩散）**：单 `DiffusionStage`（4D Latents `[B, C, H', W']`）
- **Category 3（3D 视频扩散）**：单 `DiffusionStage`（5D Latents `[B, C, F', H', W']`）
- **Category 4（统一 AR+Diffusion）**：`ARStage -> DiffusionStage`
- **Category 5（世界模型/VLA）**：`CausalDiffusionStage <-> GenStage (Streaming VAE)`

## 2. 创建独立模型目录（禁止跨模型 import）
在 `nano_vllm_omni/models/<model_name>/` 下按需创建：
- `pipeline.py`：提供 `build_<model>_pipeline_config()` 显式声明 Stage DAG（禁止字符串注册表）。
- `transformer.py` / `paged_backend.py`：
  - AR 主干实现 `BasePagedDecoderBackend`；
  - DiT 主干满足 `DiffusionTransformerProtocol`（保留官方 safetensors 权重命名，保护 FP32 敏感层）。
- `processor.py`（如有多 Stage）：实现 `BaseStageInputProcessor`，所有张量/元数据键名优先复用 `PayloadTensorKeys` / `PayloadMetaKeys`。
- `engine.py`：定义全局唯一的 `<Model>Request`、`<Model>Result`、`<Model>Engine`（支持依赖注入微型模块用于 CPU 单测）。
- `__init__.py`：显式导出公开符号。

## 3. 编写迷你权重 CPU 闭环单测与 CLI 示例
- `tests/test_<model_name>.py`：构造微型权重（如 `depth=2, hidden_size=64`），纯 CPU 在 3 秒内验证端到端 `Orchestrator` 维度、数值范围与 `trace_summary()`。
- `examples/run_<model_name>.py`：提供清晰 CLI 参数与输出保存（`.wav` / `.png` / `.mp4`）。

## 4. 验收门禁（全部通过方可提交）
```bash
PYTHONPATH=. pytest -v tests/test_import_layers.py
PYTHONPATH=. pytest -v tests/
```
确认所有新增代码均使用中文 docstring 与注释，且 `test_import_layers.py` 5 条分层护栏 100% 通过。
