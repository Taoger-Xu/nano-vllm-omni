<script setup>
import ModelLandscape from '../../components/ModelLandscape.vue'
import DefaultTheme from 'vitepress/theme'
import { useData } from 'vitepress'
import { computed, onMounted, ref } from 'vue'

const { frontmatter } = useData()
const compact = ref(false)
const label = computed(() => compact.value ? '显示两侧导航' : '隐藏两侧导航')
const key = 'nano-omni:hide-navigation'
onMounted(() => {
  try { compact.value = localStorage.getItem(key) === '1' } catch {}
})
function toggle() {
  compact.value = !compact.value
  try { localStorage.setItem(key, compact.value ? '1' : '0') } catch {}
}
</script>

<template>
  <DefaultTheme.Layout :class="{ 'wide-reading': compact }">
    <template #home-hero-after>
      <section class="home-landscape">
        <h2>六类模型学习路线</h2>
        <ModelLandscape />
      </section>
    </template>
    <template #nav-bar-content-before>
      <button v-if="!frontmatter.layout || frontmatter.layout === 'doc'" class="nav-toggle"
              :aria-label="label" :title="label" :aria-pressed="compact" @click="toggle">
        <svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true">
          <rect x="2" y="4" width="20" height="16" rx="3"/>
          <path d="M7 4v16M17 4v16" :stroke-dasharray="compact ? '2 2' : undefined"/>
        </svg>
      </button>
    </template>
  </DefaultTheme.Layout>
</template>

<style>
.home-landscape { padding: 0 24px; margin: 32px auto 48px }
.home-landscape h2 { text-align: center; font-size: 24px; font-weight: 600 }
.nav-toggle { display: none }
@media (min-width: 960px) {
  .nav-toggle { display:grid; place-items:center; width:34px; height:34px; flex-shrink:0; border-radius:8px; color:var(--vp-c-text-2) }
  .nav-toggle:hover, .nav-toggle[aria-pressed=true] { color:var(--vp-c-brand-1); background:var(--vp-c-brand-soft) }
  .nav-toggle:focus-visible { outline:2px solid var(--vp-c-brand-1) }
  .wide-reading .VPNavBar.has-sidebar { background-color:var(--vp-nav-bg-color) }
  .wide-reading .VPSidebar, .wide-reading .VPDoc .aside { display:none !important }
  .wide-reading .VPContent.has-sidebar { padding-inline:0 }
  .wide-reading .VPDoc.has-aside .content-container { max-width:1100px }
}
@media (min-width:960px) and (max-width:1199px) {
  .VPNavBar .DocSearch-Button-Keys, .VPNavBar .DocSearch-Button-Placeholder { display:none !important }
  .VPNavBar .VPNavBarSearch { padding-left:8px }
  .VPNavBar .DocSearch-Button { padding:0 6px; min-width:0 }
  .VPNavBar .VPNavBarMenuLink, .VPNavBar .VPNavBarMenuGroup .button { padding-inline:6px }
}
</style>
