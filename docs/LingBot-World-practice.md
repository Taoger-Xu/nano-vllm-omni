# LingBot-World 2.0 接入实战

[通用框架能力](./LingBot-World)介绍了 Stage、Runner 和 Session 的分工。本篇从 `LingBotWorldConfig` 开始，将模型参数转换为 Runner 能直接使用的 KV 规格。

## 1. Config 层：哪些参数决定 KV 规格和容量？ {#pipeline-config}

接入 `LingBotWorldPipeline` 时，先确定两个量。**每个 Chunk 写入多少 Token** 由模型结构和运行分辨率决定。**一个请求需要保存多少个 Chunk** 由请求帧数、VAE 时间压缩倍率和 Chunk 长度决定。

下图是 nano 的接入设计。Config 与 KV Spec 转换已实现。Pipeline 和 Request 仍待接入，Runner 与 Dense KV 已支持按请求分配。

```mermaid
flowchart TB
    subgraph Static["模型结构参数"]
        C["LingBotWorldConfig"]
        C --> L["num_layers"]
        C --> H["num_attention_heads"]
        C --> P["patch_size"]
        C --> F["frames_per_chunk"]
    end

    subgraph Runtime["运行参数"]
        R["Pipeline"]
        R --> RES["height / width"]
        R --> DT["dtype"]
        R --> DEV["device"]
    end

    subgraph Request["请求参数"]
        REQ["LingBotWorldRequest"]
        REQ --> PROMPT["prompt"]
        REQ --> SEED["seed"]
        REQ --> NF["num_frames"]
        REQ --> CAM["camera_actions"]
    end

    C --> SPEC["ARDiffusionKVCacheSpec"]
    RES --> SPEC
    DT --> SPEC
    NF --> NC["num_chunks"]
    SPEC --> RUN["ARDiffusionModelRunner"]
    NC --> RUN
    RUN --> CACHE["DenseVideoKVCache"]

    style C fill:#dbeafe,color:#111
    style R fill:#ede9fe,color:#111
    style REQ fill:#ffedd5,color:#111
    style SPEC fill:#fef3c7,color:#111
    style CACHE fill:#dcfce7,color:#111
```

### 从 Checkpoint 读取模型结构

`LingBotWorldConfig` 只描述模型结构。读取 [Transformer 配置](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers/blob/59cccf49f2d2dd27418ae7a04b82b10868d455c2/transformer/config.json)和 [VAE 配置](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers/blob/59cccf49f2d2dd27418ae7a04b82b10868d455c2/vae/config.json)即可确定下列参数，无需加载权重。

| 来源 | 14B 配置 | 在 nano 中的用途 |
|---|---|---|
| Transformer | `num_layers=40`，`num_attention_heads=40`，`attention_head_dim=128` | 推导 `hidden_size=5120`，单卡下每层保存 40 个 KV Head |
| Patch Embedding | `patch_size=(1, 2, 2)` | 时间维保持不变，每个 2 × 2 空间区域对应一个 Token |
| Causal DiT | `num_frames_per_block=3` | 对应框架的 `frames_per_chunk=3`，单位为 Latent Frame |
| VAE | 空间压缩 8 倍，时间压缩 4 倍 | 空间倍率用于计算 Token 数，时间倍率用于换算请求长度 |

### Pipeline 初始化时声明 KV Spec

沿用 [vLLM-Omni 的规格推导方式](https://github.com/vllm-project/vllm-omni/blob/a25233251b48ae41a9f417cfe911042d63460711/vllm_omni/diffusion/models/lingbot_world/pipeline.py)，Pipeline 将 Config 与运行分辨率、KV dtype 合并。nano 首版按单卡、固定分辨率设计。Runner 初始化时调用一次 `ar_diffusion_kv_cache_spec()`，因此同一实例的请求共享一份 Spec。

当前可以直接调用 `nano_vllm_omni/models/lingbot_world/config.py` 中的转换函数。后续由 Pipeline 的 `ar_diffusion_kv_cache_spec()` 复用它。

```python
import torch
from nano_vllm_omni.models.lingbot_world import (
    LingBotWorldConfig,
    build_lingbot_world_kv_spec,
)

config = LingBotWorldConfig.mini()
spec = build_lingbot_world_kv_spec(
    config, height=64, width=64, dtype=torch.float32,
)
assert spec.tokens_per_frame == 16
assert spec.tokens_per_chunk == 48
assert spec.estimate_bytes(3) == 294_912
```

### 用 14B 配置验证视频几何

`from_pretrained()` 接收本地 Checkpoint 根目录。下面只计算规格，无需分配 GPU 显存。

```python
config = LingBotWorldConfig.from_pretrained(
    "~/models/lingbot-world-v2-14b-causal-fast-diffusers"
)
spec = build_lingbot_world_kv_spec(
    config, height=480, width=832, dtype=torch.bfloat16,
)
assert config.hidden_size == 5120
assert spec.tokens_per_frame == 1560
assert spec.tokens_per_chunk == 4680
```

`tokens_per_frame()` 要求时间方向的 Patch 大小为 1，且高、宽分别能被 VAE 空间倍率与对应 Patch 尺寸的乘积整除。当前 Checkpoint 未显式保存 VAE 倍率，按上游默认值采用空间 8 倍、时间 4 倍。

`dtype` 决定每个 KV 元素的字节数。`device` 在装配时传给 Runner，决定 Cache 分配在哪个设备上。两者都无需写入模型结构配置。

### 请求到达后确定 Cache 容量

以 480 × 832 为例，Patch Grid 为 30 × 52，每个 Chunk 有 `30 × 52 × 3 = 4680` 个 Token。保持分辨率不变，只修改输出帧数，观察同一份 Spec 如何服务两个请求。

| 请求 | VAE 换算后的 Latent Frame 数 | 适配层写入的 `num_chunks` | Runner 分配的 `capacity_tokens` |
|---|---:|---:|---:|
| 33 帧 | (33 − 1) ÷ 4 + 1 = 9 | 9 ÷ 3 = 3 | 14,040 |
| 69 帧 | (69 − 1) ÷ 4 + 1 = 18 | 18 ÷ 3 = 6 | 28,080 |

首帧单独计数，后续每 4 帧对应一个 Latent Frame。适配层校验完整 Chunk 后，将数量写入 [StagePayload.metadata](./LingBot-World#m2-spec)。Runner 读取该值，为每个 Session 独立分配 `DenseVideoKVCache`。改变 Prompt、Seed 或相机动作会改变生成内容，以上容量保持不变。

完整的执行流程和验收条件见[接入设计与验收计划](./LingBot-World-integration)。
