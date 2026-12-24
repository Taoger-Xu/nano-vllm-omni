<script setup>
import { ref, computed } from 'vue'
defineProps({ kind: String })
const step = ref(0)
const block = computed(() => Math.floor(step.value / 5))
const phase = computed(() => step.value % 5)
const actions = ['静止', '向前', '右转']
const arrival = ref(1)
const frames = [0, 9, 21, 33]
</script>

<template>
  <figure class="world">
    <template v-if="kind === 'model'">
      <div class="row">
        <div>场景描述<br>↓<br>UMT5<br>↓<br>文本向量</div>
        <div>首帧图像<br>↓<br>Wan VAE 编码<br>↓<br>图像条件</div>
        <div>位姿与内参<br>↓<br>Plücker 编码<br>↓<br>视角条件</div>
      </div>
      <div class="down">↓　　　↓　　　↓</div>
      <div class="main">当前块的噪声 → 因果视频 DiT ⇄ 去噪调度器<br>↑ 读取之前各块的历史 KV</div>
      <div class="down">↓ 得到当前块的干净 Latent ↓</div>
      <div class="row">
        <div class="done">重新计算并保存 KV<br>供下一块读取</div>
        <div>流式 VAE 解码<br>把画面交给用户</div>
      </div>
      <figcaption>图 1 · 条件编码、块内去噪与块末写回。</figcaption>
    </template>
    <template v-else-if="kind === 'mask'">
      <div class="matrix">
        <b>读谁 →</b><b>块 0</b><b>块 1</b><b>块 2</b>
        <template v-for="i in 3" :key="i">
          <b>生成 {{ i - 1 }}</b>
          <span v-for="j in 3" :key="j" :class="{ done: j < i, main: j === i }">
            {{ j < i ? '读历史' : j === i ? '共同去噪' : '不可见' }}
          </span>
        </template>
      </div>
      <figcaption>图 2 · 行表示查询块，列表示键值块。图中假设所有历史均可见。</figcaption>
    </template>
    <template v-else-if="kind === 'pages'">
      <div class="strip">
        <span v-for="n in 10" :key="n" :class="{main: n <= 2, done: n > 6}">{{ n - 1 }}</span>
      </div>
      <div class="row"><div class="main">固定保留 0–1</div><div>淘汰 2–5</div><div class="done">近期 6–9</div></div>
      <div class="down">↓ 页表映射到物理显存 ↓</div>
      <div class="strip">
        <span v-for="(id, i) in [5, 8, 2, 9, 4, 1]" :key="id" :class="i < 2 ? 'main' : 'done'">页 {{ id }}</span>
      </div>
      <figcaption>图 4 · 上排是逻辑历史，下排是物理页号。示例按一格一页绘制，实际每帧可占多页。</figcaption>
    </template>
    <template v-else-if="kind === 'stage'">
      <div class="row"><div>首帧与 Prompt<br>建立长请求</div><div>相机事件<br>更新同一请求</div></div>
      <div class="down">↓ 实时视频入口 → Orchestrator ↓</div>
      <div class="boundary">
        <b>Stage 0 · DIFFUSION</b>
        <div class="down">ARDiffusionEngine ↓</div>
        <div class="main">ARDiffusionModelRunner<br>绑定请求状态 · 分配和释放 KV 页</div>
        <div class="down">↓ 绑定 KV 视图</div>
        <div class="done">LingBotWorldCausalDMDPipeline<br>准备条件 → 去噪 × 4 → 写回 → 解码<br>↺ 未结束时准备下一块</div>
      </div>
      <div class="down">↓ 每完成一块，返回一组视频帧</div>
      <figcaption>图 5 · 单 Stage 执行边界。循环发生在阶段内部，视频块通过同一请求流式返回。</figcaption>
    </template>
    <template v-else-if="kind === 'control'">
      <div class="buttons timing">
        <button v-for="(label, i) in ['块 1 前', '块 1 去噪中', '块 2 去噪中']" :key="i"
          :aria-pressed="arrival === i" @click="arrival = i">{{ label }}</button>
      </div>
      <div class="row" aria-live="polite">
        <div v-for="n in 3" :key="n" :class="n > arrival + 1 ? 'main' : 'done'">
          块 {{ n - 1 }}<br>{{ n === 1 ? '静止' : n > arrival + 1 ? '持续右转' : '向前' }}<br>
          帧 {{ [0, 9, 21][n-1] }}–{{ [8, 20, 32][n-1] }}
        </div>
      </div>
      <p aria-live="polite">{{ arrival === 2 ? '本次请求在块 2 结束，右转未生效。' : '右转从块 ' + (arrival + 1) + ' 开始生效，首个受影响的帧索引为 ' + [9, 21][arrival] + '。' }}</p>
      <figcaption>图 6 · 选择右转速度指令的到达时机。按 nano 拟定的块首锁定规则模拟，帧从 0 编号。</figcaption>
    </template>
    <template v-else>
      <div class="row">
        <div v-for="(action, i) in actions" :key="i" :class="{ done: i < block, main: i === block }">
          块 {{ i }} · {{ action }}<br>
          {{ i < block ? '已提交' : i === block ? '当前块' : '等待中' }}
        </div>
      </div>
      <div class="steps">
        <span v-for="i in 5" :key="i" :class="{done: i <= phase, main: i === phase + 1 && block < 3}">
          {{ i === 5 ? '写回' : '去噪 ' + i }}
        </span>
      </div>
      <div aria-live="polite">
        <strong>历史 KV 已提交 {{ block }} 块 · 已输出 {{ frames[block] }} 帧</strong>
        <div v-if="block === 3">三个块全部完成，长请求结束。</div>
        <div v-else>下一步执行{{ phase === 4 ? '干净 KV 写回和解码，输出 ' + (block ? 12 : 9) + ' 帧' : '块 ' + block + ' 的第 ' + (phase + 1) + ' 次去噪，历史保持不变' }}。</div>
      </div>
      <div class="buttons">
        <button :disabled="!step" @click="step = 0">重置</button>
        <button :disabled="!step" @click="step--">上一步</button>
        <button :disabled="step === 15" @click="step++">下一步 →</button>
      </div>
      <figcaption>图 3 · 逐步演示三个块。蓝色表示下一项计算，绿色表示已完成。写回和解码合并展示，点击次数不代表调度次数或耗时。</figcaption>
    </template>
  </figure>
</template>

<style scoped>
.world { margin: 24px 0; padding: 16px; border: 1px solid var(--vp-c-divider); border-radius: 14px; text-align: center; font-size: 14px; line-height: 1.7 }
.strip, .row, .matrix, .steps, .buttons { display: grid; gap: 6px; grid-auto-flow: column; grid-auto-columns: 1fr }
.strip { gap: 3px; margin: 8px 0 }
.strip span { background: var(--vp-c-default-soft); border-radius: 4px; padding: 5px 0 }
.boundary { border: 1px dashed var(--vp-c-brand-1); border-radius: 10px; padding: 10px; overflow-wrap: anywhere }
.boundary .done { border-radius: 7px; padding: 9px 1px }
.matrix { grid-auto-flow: row; grid-template-columns: repeat(4,1fr); align-items: center }
.row > div, .matrix span, .steps span, .main { background: var(--vp-c-default-soft); border-radius: 7px; padding: 9px 1px }
.world .done { background: var(--vp-c-green-soft); color: var(--vp-c-green-1) }
.world .main { background: var(--vp-c-indigo-soft); color: var(--vp-c-indigo-1); font-weight: 600 }
.down { padding: 6px; color: var(--vp-c-text-2) }
.steps, .buttons { margin: 14px 0 }
button { border: 1px solid var(--vp-c-divider); border-radius: 8px; padding: 8px 0 }
button:last-child:not([aria-pressed]), button[aria-pressed="true"] { color: var(--vp-button-brand-text); background: var(--vp-button-brand-bg) }
button:disabled { opacity: .45; cursor: default }
button:focus-visible { outline: 2px solid var(--vp-c-brand-1) }
figcaption { margin-top: 12px; font-size: 13px; color: var(--vp-c-text-2); text-align: left }
@media (max-width: 520px) { .world { padding: 9px; font-size: 12px } }
</style>
