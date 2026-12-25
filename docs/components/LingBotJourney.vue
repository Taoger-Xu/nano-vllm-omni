<script setup>
import { ref } from 'vue'
const dialog = ref(null)
const actors = ['User','Model API','Orchestrator','Stage','AR Engine','Executor','Runner','Pipeline','KVState']
// 同一行可以穿过多个转发组件，短线标出每次交接。
const rows = [
  [0,1,'stream'], [1,2,'submit'], [2,3,'add_request'],
  [3,6,'initialize_request'], [6,7,'读取 Spec'], [6,8,'创建请求缓存'],
  '每个 Chunk × 3',
  '每个采样 Step × 4',
  [2,3,'step'],[3,6,'execute_step(command)'],[6,8,'Bind'],
  [6,7,'准备条件 ¹'],[6,7,'预测'],[6,7,'更新'],
  '仅在第 4 步执行',
  [6,7,'post_decode'],[7,8,'Commit'],[7,6,'解码结果'],
  '每个 Step 返回',
  [6,8,'Unbind'],[6,3,'StepResult'],
  '仅在 Chunk 完成时输出',
  [3,2,'StageOutput'],[2,1,'OmniOutput'],[1,0,'Video Chunk'],
  '最终清理 · 正常结束、取消或异常',
  [3,6,'release_request'],[6,7,'关闭会话'],[6,8,'Release']
]
const x = i => 65 + i*120
const height = 70 + rows.length*36
</script>

<template>
  <figure class="journey">
    <div class="viewport" tabindex="0" aria-label="请求时序图，可横向滚动">
      <svg :viewBox="'0 0 1090 '+height" role="img" aria-label="33 帧请求从初始化、三轮 Chunk 采样到资源释放">
        <g id="request-journey">
          <g v-for="(actor,i) in actors" :key="actor">
            <rect :x="x(i)-56" y="7" width="112" height="35" rx="6" />
            <text :x="x(i)" y="30">{{ actor }}</text>
            <path :d="'M'+x(i)+' 42 V'+height" class="guide" />
          </g>
          <g v-for="(row,i) in rows" :key="i" :transform="'translate(0 '+(50+i*36)+')'">
            <template v-if="typeof row === 'string'">
              <rect x="6" y="2" width="1078" height="31" rx="4" />
              <text x="545" y="23">{{ row }}</text>
            </template>
            <g v-else :class="row[0] > row[1] ? 'back' : 'call'">
              <text :x="(x(row[0])+x(row[1]))/2" y="17">{{ row[2] }}</text>
              <path v-for="j in Math.abs(row[1]-row[0])" :key="j"
                    :transform="'translate('+x(row[0]+Math.sign(row[1]-row[0])*(j-1))+' 26) scale('+Math.sign(row[1]-row[0])+' 1)'"
                    d="M2 0 H117 M109 -4 L117 0 L109 4" />
            </g>
          </g>
        </g>
      </svg>
    </div>
    <button @click="dialog.showModal()">放大查看 ↗</button>
    <figcaption>¹ 仅在每个 Chunk 第一次预测前准备条件。蓝色为调用，绿色为返回。Model API 指 LingBotWorldEngine，AR Engine 指 ARDiffusionEngine。</figcaption>
    <dialog ref="dialog" @click.self="dialog.close()" aria-label="请求时序图">
      <button @click="dialog.close()">关闭 ×</button>
      <div class="viewport"><svg :viewBox="'0 0 1090 '+height"><use href="#request-journey" /></svg></div>
    </dialog>
  </figure>
</template>

<style scoped>
.journey { margin: 18px 0; font-size: 13px; line-height: 1.6; color: var(--vp-c-text-2) }
.viewport { overflow: auto }
svg { display: block; width: 100%; min-width: 960px }
rect { fill: var(--vp-c-bg-soft); stroke: var(--vp-c-divider) }
text { text-anchor: middle; font: 15px var(--vp-font-family-base); fill: var(--vp-c-text-1) }
path { fill: none; stroke: currentColor; stroke-width: 1.6 }
.guide { stroke: var(--vp-c-divider); stroke-dasharray: 4 4 }
.call { color: var(--vp-c-indigo-1) }
.back { color: var(--vp-c-green-1) }
button { display: block; margin: 6px 0 6px auto; color: var(--vp-c-brand-1) }
dialog { margin: auto; padding: 12px; border: 0; border-radius: 12px; background: var(--vp-c-bg); width: min(96vw,1200px) }
dialog::backdrop { background: #0009 }
dialog .viewport { max-height: 80vh }
dialog svg { min-width: 1090px }
</style>
