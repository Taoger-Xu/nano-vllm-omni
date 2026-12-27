<script setup>
import { computed, ref } from 'vue'

const blocks = ref(6)
const perFrame = 2 * 40 * 1560 * 40 * 128 * 2 / 2 ** 30
const kv = computed(() => blocks.value * 3 * perFrame)
// Causal Fast 的 Transformer 含相机分支，共 18,544,332,864 个参数。
const weights = 18544332864 * 2 / 2 ** 30
</script>

<template>
  <figure class="budget">
    <label>保留的历史 Chunk 数：{{ blocks }}（{{ blocks * 3 }} 个 Latent Frame）
      <input v-model.number="blocks" type="range" min="1" max="6" step="1" />
    </label>
    <div class="bar" aria-hidden="true">
      <span :style="{ width: weights / 64 * 100 + '%' }">DiT</span>
      <span :style="{ width: kv / 64 * 100 + '%' }">KV</span>
    </div>
    <output aria-live="polite">
      权重 {{ weights.toFixed(2) }} + 历史 KV {{ kv.toFixed(2) }} =
      <b>{{ (weights + kv).toFixed(2) }} GiB</b>
    </output>
    <figcaption>480 × 832，单请求，BF16。横条满量程为 64 GiB。滑块仅改变估算的驻留历史量，不修改模型窗口。</figcaption>
  </figure>
</template>

<style scoped>
.budget { margin: 20px 0; padding: 16px; border: 1px solid var(--vp-c-divider); border-radius: 12px; font-size: 14px }
input { display: block; width: 100%; margin: 14px 0; appearance: auto; accent-color: var(--vp-c-brand-1); cursor: pointer }
.bar { display: flex; background: var(--vp-c-default-soft); border-radius: 6px; overflow: hidden; margin-bottom: 10px }
span { background: #4056a6; color: white; text-align: center; font: 600 12px/32px sans-serif }
span + span { background: #097566 }
figcaption { margin-top: 8px; font-size: 13px; color: var(--vp-c-text-2) }
</style>
