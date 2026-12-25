<script setup>
import { ref, onMounted, onUnmounted, computed } from 'vue'

const root = ref(null)
const narrow = ref(false)
let observer
onMounted(() => {
  observer = new ResizeObserver(([entry]) => { narrow.value = entry.contentRect.width < 555 })
  observer.observe(root.value)
})
onUnmounted(() => observer?.disconnect())

const nodes = computed(() => {
  const small = narrow.value
  const w = small ? 360 : 680
  const boxes = []
  const paths = []
  const box = (x, y, width, label, type = '') => boxes.push({ x, y, width, label, type })
  const edge = (d, dashed = false) => paths.push({ d, dashed })
  const center = w / 2
  box(center - 86, 4, 172, 'Orchestrator')
  edge('M' + center + ' 42 V94')
  box(center - 103, 94, 206, 'CausalDiffusionStage', 'stage')
  if (small) {
    box(64, 154, 276, 'CausalDiffusionRequestState')
    box(64, 208, 276, 'ARDiffusionModelRunner')
    edge('M110 132 V142 H42 V173 H64')
    edge('M42 173 V227 H64')
    edge('M180 246 V298')
  } else {
    box(18, 164, 248, 'CausalDiffusionRequestState')
    box(421, 164, 241, 'ARDiffusionModelRunner')
    edge('M237 113 H142 V164')
    edge('M443 113 H541 V164')
    edge('M541 202 V226 H340 V242')
  }
  const y = small ? 298 : 242
  box(center - 132, y, 264, 'ARDiffusionPipelineProtocol', 'protocol')
  const models = [
    ['LingBotWorldPipeline', 'LingBot Transformer', 'Camera Processor', 'Streaming VAE'],
    ['ViduS3Pipeline', 'Vidu Transformer', 'Refiner'],
    ['DreamZeroPipeline']
  ]
  models.forEach(([name, ...parts], i) => {
    const x = small ? 47 : 16 + i * 218
    const top = y + 108 + (small ? [0, 226, 398][i] : 0)
    const width = small ? 290 : 210
    if (small) edge('M48 317 H20 V' + (top + 19) + ' H47', true)
    else edge('M340 280 V300 H' + (x + width / 2) + ' V350', true)
    box(x, top, width, name, i ? 'candidate' : 'stage')
    parts.forEach((part, j) => {
      const cy = top + 56 + j * 49
      edge('M' + (x + 12) + ' ' + (top + 38) + ' V' + (cy + 19) + ' h15')
      box(x + 27, cy, width - 27, part)
    })
  })
  return { boxes, paths, w, y, height: small ? 864 : 560 }
})
</script>

<template>
  <figure ref="root" class="architecture">
    <svg :viewBox="'0 0 ' + nodes.w + ' ' + nodes.height" role="img"
         aria-label="Orchestrator 调度 CausalDiffusionStage，Stage 维护请求进度，Runner 绑定缓存并按 ARDiffusionPipelineProtocol 调用模型。LingBotWorldPipeline 使用 Transformer、相机处理器与流式 VAE。">
      <defs>
        <marker id="ar-tip" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto">
          <path d="M0 0 L6 3 L0 6Z" fill="var(--vp-c-text-2)" />
        </marker>
      </defs>
      <rect x="2" y="55" :width="nodes.w-4" :height="nodes.y-79" rx="12" class="area" />
      <rect x="2" :y="nodes.y+66" :width="nodes.w-4" :height="nodes.height-nodes.y-68" rx="12" class="area" />
      <text x="14" y="79" class="legend">通用推理执行层</text>
      <text :x="narrow ? 38 : 14" :y="nodes.y+89" class="legend">具体模型适配层</text>
      <path v-for="({d,dashed},i) in nodes.paths" :key="i" :d="d" marker-end="url(#ar-tip)"
            :stroke-dasharray="dashed ? '5 4' : undefined" fill="none" stroke="var(--vp-c-text-2)" stroke-width="1.5" />
      <g v-for="item in nodes.boxes" :key="item.label" :class="item.type" :transform="'translate('+item.x+' '+item.y+')'">
        <rect :width="item.width" height="38" rx="7" />
        <text :x="item.width / 2" y="24" text-anchor="middle">{{ item.label }}</text>
      </g>
    </svg>
    <figcaption>实线表示调用或资源管理，虚线指向可满足契约的实现。绿色为本次接入目标，虚线框为待验证的候选模型。每个请求只使用所选的 Pipeline。</figcaption>
  </figure>
</template>

<style scoped>
.architecture { margin: 20px 0 }
svg { display: block; width: 100%; max-width: 680px; margin: auto }
rect { fill: var(--vp-c-bg); stroke: var(--vp-c-divider) }
.area { fill: var(--vp-c-bg-soft) }
text { font: 14px var(--vp-font-family-base); fill: var(--vp-c-text-1) }
.legend { font-size: 13px; font-weight: 600; fill: var(--vp-c-text-2) }
.stage rect { fill: var(--vp-c-green-soft); stroke: var(--vp-c-green-1) }
.protocol rect { fill: var(--vp-c-brand-soft); stroke: var(--vp-c-brand-1) }
.protocol text, .stage text { font-weight: 650 }
.candidate rect { stroke: var(--vp-c-text-3); stroke-dasharray: 5 3 }
figcaption { margin-top: 10px; font-size: 13px; line-height: 1.65; color: var(--vp-c-text-2) }
</style>
