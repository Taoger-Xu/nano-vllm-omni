<script setup>
const source = encodeURIComponent(`flowchart TB
    N["nano-vllm-omni"]
    N --> C1["Category 1<br/>全模态语音"]
    N --> C2["Category 2<br/>图像扩散"]
    N --> C3["Category 3<br/>视频扩散"]
    N --> C4["Category 4<br/>统一理解与生成"]
    N --> C5["Category 5<br/>AR-Diffusion"]
    N --> C6["Category 6<br/>VLA"]

    C1 --> Q["Qwen2.5-Omni"]
    C2 --> H3["MiniMax-H3-Image"]
    C3 --> LV["LingBot-Video"]
    C4 --> B["BAGEL-7B-MoT"]
    C5 --> LW["LingBot-World"]
    C5 --> VS["Vidu-S3"]
    C6 --> PI["π0.5"]

    LW --> DZ["DreamZero"]
    PI --> DZ

    style Q fill:#e4f3ed,color:#205440
    style LV fill:#fff1d6,color:#795313
    style LW fill:#fff1d6,color:#795313
    style H3 fill:#e8edfa,color:#24385d
    style B fill:#e8edfa,color:#24385d
    style VS fill:#e8edfa,color:#24385d
    style PI fill:#e8edfa,color:#24385d
    style DZ fill:#e8edfa,color:#24385d`)
</script>

<template>
  <div class="model-landscape">
    <MermaidDiagram :source="source" />
    <p>绿色表示已跑通，黄色表示接入中，蓝色表示后续研究方向。</p>
  </div>
</template>

<style scoped>
.model-landscape { margin: 20px auto 32px; max-width: 1152px; min-width: 0 }
.model-landscape :deep(figure > button > span:first-child) { overflow-x: auto }
.model-landscape :deep(figure > button svg) { width: max(100%, 720px) }
.model-landscape :deep(foreignObject p) { line-height: 1.5; margin: 0 }
p { text-align: center; color: var(--vp-c-text-2); font-size: 14px }
</style>
