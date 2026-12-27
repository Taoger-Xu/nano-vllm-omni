# 文档开发规范

**按照抽象所属的层次组织文档，而非完全按照开发时间顺序组织文档。** 所有模型接入都沿用以下阅读顺序。开发里程碑和任务进度统一维护在[路线图](./roadmap)。

```mermaid
flowchart LR
    A["模型架构<br/>理解计算原理"]
    B["推理框架设计<br/>提供通用能力"]
    C["接入实战<br/>使用通用能力"]
    D["高级特性<br/>优化执行效率"]

    A --> B --> C --> D

    style A fill:#e8edfa,color:#24385d
    style B fill:#e4f3ed,color:#205440
    style C fill:#fff1d6,color:#795313
    style D fill:#f0eafa,color:#513a78
```

## 一个抽象写在哪一篇？

| 章节 | 要回答的问题 | LingBot-World 示例 |
| --- | --- | --- |
| [模型架构](./LingBot-World-model) | 给定一次输入，各组件如何变换张量并生成输出？ | 从 Patch 网格推导 3D RoPE，标注 Q、K 的形状 |
| [推理框架设计](./LingBot-World) | 多个请求如何共享资源、隔离状态、调度和回收？ | Runner 管理 Session，按 Step 绑定 KV |
| [接入实战](./LingBot-World-practice) | 模型如何使用框架接口？如何验证结果？ | Transformer 构造 ForwardContext，验证 Probe 和 Clean Forward |
| [高级特性](./LingBot-World-advanced) | 基线瓶颈在哪里？优化改变了什么，代价如何？ | 对比 Dense 与 Paged KV 的分配方式和显存占用 |

## 同一条执行路径如何跨篇讲解？

以历史 KV 为例。框架篇用请求 A、B 切换说明[谁持有 KV、何时绑定和解绑](./LingBot-World#kv-binding-scope)。实战篇沿用同一个请求，展开[一次绑定内的两次 Forward](./LingBot-World-practice#clean-forward)。每个抽象在所属章节完整讲解，其他章节用链接衔接。

## 提交前检查

- 对照 vLLM-Omni 的对应实现，区分上游能力、nano 已验证路径和计划功能。
- 用同一组示例贯穿各篇。标明单位、张量维度和 Mini 测试与实际权重的区别。
- 保留关键架构图和已有锚点。流程图优先展示数据流、资源归属和生命周期，文字补充约束与失败处理。
- 运行 `npm run docs:build`，在浏览器检查图表渲染、移动端布局和跨篇链接。
