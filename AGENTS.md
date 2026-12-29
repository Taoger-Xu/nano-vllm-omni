# AGENTS.md

本文件为 AI Coding Agent 与人类贡献者提供 `nano-vllm-omni` 的导航地图、工程约束与踩坑清单。

## 项目定位

**nano-vllm-omni 是一个保留 vLLM-Omni 核心架构抽象，面向多模态、多阶段、异步调度与双卡并行设计的极简 Agent-Native 全模态推理框架。**

- 当前支持单卡同步推理（RTX 5090 / Colab L4 / A100）。异步调度与单机双卡阶段并行是后续目标。
- 核心架构按职责对齐上游。用 `Orchestrator` 编排 `ARStage`、`DiffusionStage` 和 `GenStage`，通过 `BaseStageInputProcessor` 转换数据，通过 `BaseConnector` 传输 `StagePayload`。
- **代码风格**：全仓保持紧凑（~3K–7K 行纯 Python）、零隐式注册表魔法、**所有 docstring 与注释必须使用中文**。

## 模型接入文档

所有模型接入均须先阅读[文档开发规范](docs/documentation-guide.md)，按抽象层次组织为模型架构、推理框架设计、接入实战、高级特性。开发进度归入路线图。

## 常用命令

```bash
# 1. 运行全量纯 CPU 单元测试（含 AST 架构分层护栏，~4 秒完成）
PYTHONPATH=. pytest -v tests/

# 2. 单独运行 AST 分层护栏检查（毫秒级）
PYTHONPATH=. pytest -v tests/test_import_layers.py

# 3. 本地实时预览 VitePress 文档站
npm run docs:dev

# 4. 本地验证文档站生产构建
npm run docs:build

# 5. 运行 Qwen2.5-Omni-3B 真权重端到端推理（GPU）
python examples/run_qwen25_omni.py --model-path <path> --async-chunk --output-wav out.wav
```

## 分层架构地图（受 `tests/test_import_layers.py` AST 强制守护）

```text
nano_vllm_omni/
├── config.py / payload.py / connector.py / processor.py   # 基础契约层（不得反向 import 上层）
├── stages/                                                # 通用执行层（禁止 import models/）
│   ├── base.py                 # BaseStage 抽象基类
│   ├── ar/                     # ARStage, ARScheduler, BlockManager, PagedKVCache, ARModelRunner
│   ├── diffusion_stage.py      # DiffusionStage, DiffusionRequestState, DiffusionTransformerProtocol
│   └── gen_stage.py            # GenStage（非自回归块解码/声码器）
├── orchestrator.py             # 下游优先编排器 + StageTrace（只依赖抽象基类）
└── models/                     # 具体模型薄适配层（不同模型包之间禁止互相 import）
    └── qwen2_5_omni/           # Category 1 代表（已接入真权重）
```

## Agent-Native 工程规范

1. **零隐式间接层**：禁止引入 `@register_model` 字符串注册表或动态 `importlib` 反射，全部显式导入装配。
2. **一搜即中的全局唯一命名**：模型专属请求/结果/引擎必须带模型前缀（如 `Qwen25OmniRequest`、`LingBotVideoRequest`），由 `test_import_layers.py` 自动校验唯一性。
3. **显式键名与序列化**：跨 Stage 张量/元数据键名统一在 `payload.py` 的 `PayloadTensorKeys` / `PayloadMetaKeys` 声明；配置类统一支持 `.to_json_dict()`。
4. **Protocol 优先于继承**：扩散主干遵循 `DiffusionTransformerProtocol`，避免强制多重继承。
5. **可观测性**：使用 `orchestrator.trace_summary()` 采集各 Stage 步数与耗时，不在模型代码里散写重复计时器。
6. **迷你权重 CPU 闭环**：每个新模型必须附带 3 秒内可在 CPU 跑通的迷你权重端到端单测。

## Testing & Model Gotchas（已踩坑清单，切勿重踩）

- **`transformers 5.x` Qwen2.5-Omni Thinker 路径**：Thinker 语言模型主干位于 `hf_model.thinker.model.language_model`（兼容 fallback 到 `hf_model.thinker.model`）。
- **Talker Embedding 维度**：`talker.model.embed_tokens` 输出为 2048 维，送入 24 层 Talker Transformer 前必须过 `talker.thinker_to_talker_proj`（2048→896）。
- **`token2wav` 数值精度**：Qwen2.5-Omni 的 `token2wav` ODE 求解器与 BigVGAN 必须保持 `float32`（`hf_model.token2wav.float()`），BF16 下会出现数值发散。
- **远端环境缺少 `accelerate`**：加载权重优先使用 `.from_pretrained(..., dtype=torch.bfloat16).to(device)`，避免强依赖 `device_map="auto"`。
- **LingBot-Video BF16 混合精度陷阱**：主干转 BF16 时，`time_embedder`、`time_modulation`、`scale_shift_table` 以及所有 `norm*` 敏感模块必须保持 `float32`。
- **Colab CLI SSH 密钥**：`colab ssh` 拒绝 RSA 密钥，需使用 Ed25519 密钥（`-i ~/.ssh/id_ed25519_colab`）；长时间下载与 GPU 运行优先使用 `colab ssh` 而非 `colab exec`。

## 内置 Agent Skills（`.agents/skills/`）

执行高频任务前，请先阅读对应技能文档：
- `add-new-omni-model`（`.agents/skills/add-new-omni-model/SKILL.md`）：按 5 大类模板接入新全模态/扩散/世界模型的标准 SOP。
- `validate-hf-parity`（`.agents/skills/validate-hf-parity/SKILL.md`）：与 HuggingFace / `vllm-omni` 参考实现做数值对齐与性能回归验证。
