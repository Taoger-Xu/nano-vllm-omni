<script setup>
import { onMounted, ref, watch } from 'vue'
import { useData } from 'vitepress'

const props = defineProps({ source: String })
const { isDark } = useData()
const chart = ref(null)
const dialog = ref(null)
const canvas = ref(null)
const expanded = ref(false)
const svg = ref('')
const failed = ref(false)
const zoom = ref(100)
const height = ref(0)
const width = ref(900)

onMounted(() => {
  watch([() => props.source, isDark], async ([source, dark], _, cleanup) => {
    let stale = false
    cleanup(() => { stale = true })
    failed.value = false
    try {
      const { default: mermaid } = await import('mermaid')
      if (stale) return
      mermaid.initialize({
        startOnLoad: false, securityLevel: 'strict', suppressErrorRendering: true,
        theme: dark ? 'dark' : 'default',
        flowchart: { htmlLabels: false, subGraphTitleMargin: { top: 8, bottom: 10 }, nodeSpacing: 22, rankSpacing: 42, padding: 12 }
      })
      const id = 'flow-' + Math.random().toString(36).slice(2)
      const result = await mermaid.render(id, decodeURIComponent(source))
      if (!stale) svg.value = result.svg
    } catch (error) {
      if (!stale) failed.value = true
      console.error(error)
    }
  }, { immediate: true })
})
function open() {
  height.value = chart.value.offsetHeight
  width.value = Math.max(900, window.innerWidth * 0.85, chart.value.querySelector('svg').viewBox.baseVal.width)
  zoom.value = 100
  expanded.value = true
  dialog.value.showModal()
}
</script>

<template>
  <figure class="mermaid-flow">
    <pre v-if="failed">{{ decodeURIComponent(source) }}</pre>
    <button v-else-if="svg" type="button" @click="open" aria-label="放大查看流程图">
      <span ref="chart" :style="{ height: expanded ? height + 'px' : undefined, display: 'block' }">
        <Teleport v-if="canvas" :to="canvas" :disabled="!expanded">
          <span v-html="svg"></span>
        </Teleport>
      </span>
      <span>放大查看 ↗</span>
    </button>
    <span v-else>正在绘制流程图…</span>
    <dialog ref="dialog" @close="expanded = false" aria-label="流程图" @click.self="dialog.close()">
      <div class="controls">
        <button :disabled="zoom <= 50" @click="zoom -= 25" aria-label="缩小">−</button>
        {{ zoom }}%
        <button :disabled="zoom >= 250" @click="zoom += 25" aria-label="放大">＋</button>
        <button @click="dialog.close()">关闭 ×</button>
      </div>
      <div class="canvas"><div ref="canvas" :style="{width: width * zoom / 100 + 'px'}"></div></div>
    </dialog>
  </figure>
</template>

<style scoped>
figure { margin:20px 0; text-align:center; color:var(--vp-c-brand-1); font-size:13px }
figure > button { width:100%; cursor:zoom-in }
figure :deep(svg) { display:block; margin:auto; height:auto }
pre { overflow:auto; text-align:left }
dialog { width:96vw; max-width:1440px; border:0; border-radius:12px; margin:auto; background:var(--vp-c-bg); color:var(--vp-c-text-1) }
dialog::backdrop { background:#0009 }
.controls { display:flex; justify-content:flex-end; gap:12px; align-items:center; padding:8px }
.controls button { padding:6px 12px; border-radius:6px; background:var(--vp-c-bg-soft); color:var(--vp-c-brand-1) }
.canvas { overflow:auto; max-height:76vh; padding:12px }
.canvas > div { margin:auto }
.canvas :deep(svg) { width:100%; max-width:none !important }
</style>
