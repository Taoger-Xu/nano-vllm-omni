---
layout: home

hero:
  name: "nano-vllm-omni"
  text: "从零构建全模态推理引擎"
  tagline: "极简、可读、单卡可跑、Agent-Native —— 用 ~3K–7K 行纯 Python 代码拆解 vLLM-Omni 核心原理与六类模型架构。"
  image:
    src: /logo.svg
    alt: nano-vllm-omni logo
  actions:
    - theme: brand
      text: 浏览六类模型全景
      link: /model_landscape_and_agent_native
    - theme: alt
      text: Qwen2.5-Omni-3B 实战
      link: /Qwen2.5-Omni-3B-practice
    - theme: alt
      text: GitHub 仓库
      link: https://github.com/Taoger-Xu/nano-vllm-omni

features:
  - icon: 🧱
    title: 100% 对齐 vLLM-Omni 核心抽象
    details: 完整复现 Orchestrator、ARStage / DiffusionStage / GenerationStage、Connector 与 StageInputProcessor，读懂即可无缝迁移至上游 vLLM-Omni。
  - icon: ⚡
    title: 真权重验证与全链路流式重叠
    details: 内置 PagedKVCache、Prefix Caching、Async Chunk 0→1 & 1→2 流式重叠与 Chunk Ramp，在单卡 L4 上将 Qwen2.5-Omni-3B 首包语音延迟（TTFP）压缩 7.95x。
  - icon: 🌐
    title: 从全模态语音到 VLA
    details: 沿语音、图像扩散、视频扩散、统一理解与生成、AR-Diffusion 和 VLA 六条路线学习模型架构。
  - icon: 🤖
    title: Agent-Native 紧凑架构
    details: 仿照 PithTrain 理念：零隐式注册表魔法、显式 Protocol 契约、AST 分层护栏与 3 秒 CPU 迷你权重测试闭环，让人类与 AI Agent 都能一镜到底通读全仓。
---
