---
layout: page
sidebar: false
search: false
---

<script setup>
import { onMounted } from 'vue'
import { withBase } from 'vitepress'

onMounted(() => {
  const sections = {
    architecture: 'LingBot-World#architecture',
    'state-machine': 'LingBot-World#state-machine',
    executor: 'LingBot-World#executor',
    runner: 'LingBot-World#m2-binding',
    cache: 'LingBot-World#m2-spec',
    pipeline: 'LingBot-World#runtime-m3',
    journey: 'LingBot-World#_2-1-ar-diffusion-推理机制',
  }
  const target = sections[location.hash.slice(1)] || 'LingBot-World-advanced'
  const [page, anchor] = target.split('#')
  location.replace(withBase('/' + page + '.html') + (anchor ? '#' + anchor : ''))
})
</script>

[模型架构](./LingBot-World-model) · [推理框架设计](./LingBot-World) · [接入实战](./LingBot-World-practice) · [高级特性](./LingBot-World-advanced)
