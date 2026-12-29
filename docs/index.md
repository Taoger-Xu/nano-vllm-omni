---
layout: home

hero:
  name: "nano-vllm-omni"
  text: "极简全模态推理框架"
  tagline: "nano-vllm-omni 是一个保留 vLLM-Omni 核心架构抽象，面向多模态、多阶段、异步调度与双卡并行设计的极简 Agent-Native 全模态推理框架。"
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
    title: 一套编排机制，六类模型
    details: 从语音交互到视频生成和动作预测，了解不同模型如何组合自回归、扩散与分块解码阶段。
  - icon: ⚡
    title: 单卡真权重推理
    details: 用 Qwen2.5-Omni-3B 运行图文输入、批量生成和语音流式输出，观察分块对首包延迟的影响。
  - icon: 🔀
    title: 异步与双卡路线
    details: 异步入口支持动态提交与独立取消，已在 L4 上验证 Qwen2.5-Omni-3B。跨卡阶段并行仍在规划中。
  - icon: 🤖
    title: Agent-Native 工程实践
    details: 通过显式 Pipeline、类型协议、AST 分层检查和 CPU 迷你权重测试，让开发者和 Agent 能追踪、修改并验证推理流程。
---
