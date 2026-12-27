<script setup>
import { ref } from 'vue'
import { drawDesign } from './lingbotDesign.js'

const { kind } = defineProps({ kind: { type: String, required: true } })
const dialog = ref(null)
const nodes = [], edges = [], groups = [], labels = []
const node = (x,y,w,text,tone='plain',h=40) => {
  nodes.push({x:x-w/2,y:y-h/2,w,h,lines:text.split('|'),tone})
}
const wire = (d,tone='base') => edges.push({d,tone})
const label = (x,y,text,tone='base') => labels.push({x,y,text,tone})
const group = (x,y,w,h,text) => groups.push({x,y,w,h,text})
const chain = (x,ys) => ys.slice(1).forEach((y,i)=>wire('M'+x+' '+(ys[i]+20)+' V'+(y-20)))
let height, caption, width = 660
if (kind === 'chunks') {
  height = 424
  caption = '横向看 AR，纵向看 Diffusion。F 表示 Latent Frame 索引。每列的 3 个 Latent Frame 同步更新，只有最终的 Clean KV 会传给后续 Chunk。'
  label(330,19,'视频时间 →  每次推进 3 个 Latent Frame','main')
  for (let i=0; i<3; i++) {
    const x=128+213*i
    group(x-93,36,186,326,'Chunk '+i)
    for (let j=0; j<5; j++) {
      const y=93+j*53
      for (let k=0;k<3;k++) {
        node(x+(k-1)*54,y,48,'F'+(i*3+k),j===4?'cache':'main',32)
      }
      if (j<4) for (const dx of [-54,0,54]) wire('M'+(x+dx)+' '+(y+16)+' v21')
    }
    node(x,341,156,'Clean KV Commit','cache',30)
    wire('M'+x+' 321 V326','cache')
    node(x,401,177,i===0?'9 RGB Frames':'12 RGB Frames','plain',34)
    wire('M'+x+' 356 V384')
    if (i<2) wire('M'+(x+78)+' 341 H'+(x+106)+' V56 H'+(x+120),'cache')
  }
  for (const [i,t] of ['噪声','①','②','③','④'].entries()) label(17,98+i*53,t)
} else if (kind === 'runtime') {
  height=1057
  caption='LingBot-World 的执行链路与资源归属'
  node(188,27,206,'User Request')
  node(188,85,206,'LingBotWorldEngine')
  node(188,143,206,'Orchestrator')
  chain(188,[27,85,143])
  group(10,185,617,498,'通用推理执行层')
  node(188,244,238,'CausalDiffusionStage','main')
  node(470,244,268,'CausalDiffusionRequestState')
  wire('M188 163 V224'); wire('M307 244 H336')
  node(188,306,238,'ARDiffusionEngine','main')
  node(188,368,238,'Executor Protocol','input')
  node(188,432,238,'LocalExecutor')
  node(470,432,268,'DistributedExecutor')
  chain(188,[244,306,368,432,498])
  wire('M307 368 H470 V412','loop')
  wire('M470 452 V464 H286 V478','loop')
  label(467,344,'后续多卡路径','loop')
  node(188,498,238,'ARDiffusionModelRunner','main')
  node(470,498,268,'ARDiffusionKVCacheSpec')
  node(470,560,268,'ARDiffusionKVState','cache')
  wire('M307 498 H336')
  wire('M188 518 V560 H336','cache')
  node(284,644,212,'DenseVideoKVCache','cache')
  node(508,644,204,'PagedVideoKVCache')
  wire('M470 580 V601 H284 V624','cache')
  wire('M470 601 H508 V624','loop')
  wire('M69 498 H38 V704 H186 V725')
  node(186,745,278,'ARDiffusionPipelineProtocol','main')
  group(10,783,617,262,'LingBot-World 模型适配层')
  node(186,840,228,'LingBotWorldPipeline','main')
  wire('M186 765 V820','loop')
  node(470,840,260,'LingBotDMDBlockRunner','main')
  wire('M300 840 H340')
  node(470,912,260,'Causal Video Transformer','cache')
  node(470,988,260,'DMD Scheduler')
  wire('M470 860 V892'); wire('M380 860 V876 H320 V988 H340')
  wire('M604 560 H645 V912 H600','binding')
  label(538,748,'运行时绑定 KV →','cache')
  for(const [i,name] of ['Camera Processor','UMT5 Text Encoder','WanStreamingDecoder'].entries()) {
    node(186,894+i*54,228,name)
    wire('M72 840 H40 V'+(894+i*54)+' H72')
  }
  node(470,1027,168,'Video Chunk','main',28)
  wire('M300 1002 H310 V1027 H386')
} else if (kind === 'model') {
  height = 866
  caption = '整体架构 · 蓝色为当前 Chunk，绿色为跨 Chunk 状态，橙色回路表示同一 Chunk 继续去噪。'
  for (const [x,items] of [
    [110,['Text Prompt','UMT5 Text Encoder','Text Condition']],
    [330,['Initial Image','Wan VAE Encoder','Image Latent + Mask']],
    [550,['Camera Actions','Camera Processor','Plücker Embedding','Camera Condition']]
  ]) {
    const ys = items.map((_,i)=>30+60*i)
    items.forEach((s,i)=>node(x,ys[i],182,s,i===items.length-1?'input':'plain'))
    chain(x,ys)
  }
  node(110,224,164,'Chunk 噪声','input')
  node(330,224,192,'Channel Concat · 36')
  wire('M192 224 H234'); wire('M330 170 V204')
  group(207,265,246,333,'Causal Video DiT')
  node(330,324,208,'3D Patch Embedding')
  node(330,386,208,'Causal Self-Attention','main')
  node(330,444,208,'Camera Modulation','main')
  node(330,502,208,'Text Cross-Attention','main')
  node(330,560,208,'FFN','main')
  chain(330,[224,324,386,444,502,560,632,693,754])
  wire('M19 150 H8 V502 H226','input')
  wire('M550 230 V444 H434','input')
  node(110,386,164,'历史 KV Cache','cache')
  wire('M192 386 H226','cache')
  wire('M434 560 H483 V356 H380 V366','loop')
  label(539,543,'下一层','loop')
  label(539,562,'共 40 层','loop')
  node(330,632,208,'Output Projection')
  node(330,693,208,'DMD Scheduler','main')
  wire('M434 693 H649 V252 H374 V244','loop')
  label(543,680,'继续去噪','loop')
  node(330,754,208,'Clean Latent','main')
  node(110,754,180,'Clean KV Writeback','cache')
  wire('M226 754 H200','cache'); wire('M110 734 V406','cache')
  label(162,622,'下一 Chunk','cache')
  node(508,812,236,'Streaming VAE Decoder','main')
  node(164,812,166,'Chunk','cache')
  wire('M330 774 V784 H508 V792'); wire('M390 812 H247')
} else if (kind === 'block') {
  height=843
  caption='单层 Transformer · 右侧虚线保留残差输入。时间调制还为自注意力和 FFN 提供残差门控。'
  const ys=[32,108,170,232,294,356,418,480,542,604,666,728,803]
  const names=['Hidden States|1 × 4680 × 5120','Norm + Time Modulation','Q / K / V Projection','QK Norm + 3D RoPE','Causal Self-Attention','门控残差  ⊕','Camera Condition Injection','Norm + Cross-Attention','残差  ⊕','Norm + Time Modulation','FFN|5120 → 13824 → 5120','门控残差  ⊕','下一层 / 输出投影']
  names.forEach((s,i)=>node(359,ys[i],250,s,[4,7,10].includes(i)?'main':[5,8,11].includes(i)?'cache':'plain'))
  chain(359,ys)
  node(111,32,192,'Timestep Embedding','input')
  node(111,108,192,'Time Modulation','input')
  chain(111,[32,108]); wire('M207 108 H234','input')
  wire('M111 128 V149 H9 V604 H234','input')
  node(117,294,184,'History KV Cache','cache')
  wire('M209 294 H234','cache')
  node(117,356,184,'Camera Embedding','input')
  node(117,418,184,'Camera Modulation','input')
  chain(117,[356,418]); wire('M209 418 H234','input')
  node(117,480,184,'Text Embeddings','input')
  wire('M209 480 H234','input')
  for(const [start,end] of [[32,356],[418,542],[542,728]]) {
    wire(start===542 ? 'M359 562 V574 H606 V728 H484' : 'M484 '+start+' H561 V'+end+' H484','loop')
  }
  label(602,198,'残差 ①','loop')
  label(602,482,'残差 ②','loop')
  label(551,648,'残差 ③','loop')
} else if (kind === 'attention') {
  height=442
  caption='Chunk 1 的自注意力 · 以 Chunk 0 为历史。每个头的逻辑注意力矩阵有 4680 行、9360 列，实际计算无需物化整张矩阵。'
  node(226,31,316,'当前 Chunk X₁ · 4680 个 Token','main')
  node(552,31,181,'已提交的 Chunk 0','cache')
  for(const [x,t] of [[91,'Q₁'],[281,'K₁'],[461,'V₁']]) {
    node(x,118,130,t+'|4680 × 128','main')
    wire('M226 51 V73 H'+x+' V98')
  }
  wire('M552 51 V76 H646 V161 H327 V185','cache')
  wire('M548 161 V185','cache')
  label(593,149,'K₀、V₀','cache')
  node(297,205,194,'[ K₀ ; K₁ ]|9360 × 128','cache')
  node(505,205,194,'[ V₀ ; V₁ ]|9360 × 128','cache')
  wire('M281 138 V185'); wire('M461 138 V185')
  node(330,290,382,'Attention ( Q₁, [K₀ ; K₁], [V₀ ; V₁] )','main')
  wire('M91 138 V290 H139'); wire('M297 225 V270'); wire('M505 225 V270')
  node(330,352,268,'单头输出 · 4680 × 128')
  node(330,414,344,'40 头拼接与投影 · 4680 × 5120','main')
  chain(330,[290,352,414])
 } else if (kind !== 'ar') {
  const design = drawDesign(kind, { node, wire, label, group, chain })
  height = design[0]
  width = design[2] ?? width
  caption = design[1]
} else {
  height=412
  caption='AR-Diffusion · 横向推进视频时间，纵向推进当前 Chunk 的采样。绿色箭头传递历史 KV，解码器另行保留时序特征。'
  for (const [i,action,frames] of [[0,'静止','0–8'],[1,'前进','9–20'],[2,'右转','21–32']]) {
    const x=110+i*220
    label(x,22,'Chunk '+i+' · '+action,'main')
    node(x,62,178,'噪声 + 当前条件')
    group(x-91,102,182,137,'DMD × 4')
    node(x-7,155,132,'DiT Probe','main')
    node(x-7,211,132,'更新 Latent')
    wire('M'+x+' 82 V135'); wire('M'+x+' 175 V191')
    wire('M'+(x+59)+' 211 h18 V155 h-18','loop')
    node(x,281,178,'Clean KV Commit','cache')
    wire('M'+x+' 231 V261')
    if (i<2) wire('M'+(x+89)+' 281 h20 V155 H'+(x+147),'cache')
    node(x,337,178,'Streaming VAE')
    node(x,392,178,'RGB Frame '+frames,'main',34)
    wire('M'+x+' 301 V317'); wire('M'+x+' 357 V375')
  }
}
const colors = { binding:'var(--vp-c-green-1)', base:'var(--vp-c-text-2)', main:'var(--vp-c-indigo-1)', cache:'var(--vp-c-green-1)', input:'var(--vp-c-text-1)', loop:'var(--vp-c-yellow-1)' }
</script>

<template>
  <figure class="flow">
    <button type="button" class="open" @click="dialog.showModal()" :aria-label="'放大查看：'+caption">
      <svg :viewBox="'0 0 '+width+' '+height" role="img" :aria-label="caption">
        <defs>
          <marker v-for="(color,key) in colors" :key="key" :id="kind+'-'+key" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto">
            <path d="M0 0 L6 3 L0 6Z" :fill="color" />
          </marker>
        </defs>
        <g :id="'chart-'+kind">
          <g v-for="g in groups" :key="g.text">
            <rect :x="g.x" :y="g.y" :width="g.w" :height="g.h" rx="12" class="area" />
            <text :x="g.x+g.w/2" :y="g.y+22" class="heading">{{ g.text }}</text>
          </g>
          <path v-for="(e,i) in edges" :key="i" :d="e.d" :stroke="colors[e.tone]" stroke-width="1.5" fill="none"
                :stroke-dasharray="['loop','binding'].includes(e.tone) ? '5 3' : undefined" :marker-end="'url(#'+kind+'-'+e.tone+')'" />
          <text v-for="l in labels" :key="l.text+l.x" :x="l.x" :y="l.y" :fill="colors[l.tone]">{{ l.text }}</text>
          <g v-for="(n,i) in nodes" :key="i" :class="n.tone">
            <rect :x="n.x" :y="n.y" :width="n.w" :height="n.h" rx="7" />
            <text v-for="(line,j) in n.lines" :key="j" :x="n.x+n.w/2" :y="n.y+n.h/2+5+(j-(n.lines.length-1)/2)*17">{{ line }}</text>
          </g>
        </g>
      </svg>
      <span>放大查看 ↗</span>
    </button>
    <figcaption>{{ caption }}</figcaption>
    <dialog ref="dialog" aria-label="放大架构图" @click.self="dialog.close()">
      <button class="close" @click="dialog.close()">关闭 ×</button>
      <div class="scroll"><svg :style="{ minWidth: width + 'px' }" :viewBox="'0 0 '+width+' '+height"><use :href="'#chart-'+kind" /></svg></div>
    </dialog>
  </figure>
</template>

<style scoped>
.flow { margin: 20px 0 }
.open, svg { display: block; width: 100% }
.open { cursor: zoom-in; text-align: right }
span, figcaption, .close { font-size: 13px; line-height: 1.6; color: var(--vp-c-text-2) }
span { color: var(--vp-c-brand-1) }
text { text-anchor: middle; font: 15px var(--vp-font-family-base) }
text:not([fill]) { fill: var(--vp-c-text-1) }
.heading { font-weight: 650; paint-order: stroke; stroke: var(--vp-c-bg-soft); stroke-width: 8px }
rect { stroke: var(--vp-c-divider); fill: var(--vp-c-bg) }
.area { fill: var(--vp-c-bg-soft); stroke: var(--vp-c-text-3) }
g.spec rect { fill: #fef3c7; stroke: #d97706 }
g.kv-read rect { fill: #dbeafe; stroke: #60a5fa }
g.kv-write rect { fill: #dcfce7; stroke: #4ade80 }
g.kv-read text, g.kv-write text, g.spec text { fill: #111; font-weight: 650 }
g.main rect { fill: var(--vp-c-indigo-soft); stroke: var(--vp-c-indigo-1) }
g.cache rect { fill: var(--vp-c-green-soft); stroke: var(--vp-c-green-1) }
g.input rect { fill: var(--vp-c-bg-soft); stroke: var(--vp-c-text-3) }
dialog { margin: auto; border: 0; padding: 14px; background: var(--vp-c-bg); color: var(--vp-c-text-1); border-radius: 12px; width: min(96vw, 1040px) }
dialog::backdrop { background: #0009 }
.close { display: block; margin: 0 0 8px auto; padding: 4px 10px; color: var(--vp-c-brand-1) }
.scroll { overflow: auto; max-height: 78vh }

</style>
