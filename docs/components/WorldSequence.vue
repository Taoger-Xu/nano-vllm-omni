<template>
  <figure class="sequence">
    <div class="lane"><b>客户端</b><b>Stage</b><b>Pipeline</b></div>
    <div class="timeline">
      <div class="request">提交请求</div>
      <div class="call">准备 Chunk 0</div>
      <div class="call">预测与更新 × 4</div>
      <div class="response">写回 KV，解码</div>
      <div class="output">9 帧 · 继续</div>
      <div class="call">准备 Chunk 1</div>
      <div class="call">第 1 次预测</div>
      <div class="request action">右转事件</div>
      <div class="call">继续原条件 × 3</div>
      <div class="response">写回 KV，解码</div>
      <div class="output">12 帧 · 继续</div>
      <div class="call action">Chunk 2 应用右转</div>
      <div class="call">预测与更新 × 4</div>
      <div class="response">写回 KV，解码</div>
      <div class="output">12 帧 · 结束</div>
    </div>
    <figcaption>nano 目标请求时序（3 个 Chunk）。时间向下推进，突出显示的两行分别表示动作到达和条件生效。图中省略请求入口、Orchestrator、Engine 和 Runner，Stage 经 Engine 和 Runner 调用 Pipeline。</figcaption>
  </figure>
</template>

<style scoped>
.sequence { margin: 24px 0; background: var(--vp-c-bg-soft); border: 1px solid var(--vp-c-divider); border-radius: 12px; padding: 14px 6px; font-size: 13px; text-align: center }
.lane { display: grid; grid-template-columns: repeat(3,1fr) }
.timeline { padding: 4px 0 10px; background: linear-gradient(to right,transparent calc(50% - .5px),var(--vp-c-text-3) 50%,transparent calc(50% + .5px)) 0 0 / 33.333% 100% }
.timeline div { width: 33.333%; margin-left: 16.667%; position: relative; border-bottom: 1.5px solid currentColor; line-height: 1.8; margin-top: 5px }
.timeline .call, .timeline .response { margin-left: 50% }
.timeline div::after { content: ''; position: absolute; right: 0; bottom: -4px; border: 4px solid transparent; border-left: 7px solid currentColor; border-right: 0 }
.timeline .response::after, .timeline .output::after { left: 0; right: auto; transform: rotate(180deg) }
.output, .response { color: var(--vp-c-green-1) }
.action { color: var(--vp-c-brand-1); background: var(--vp-c-brand-soft); font-weight: bold }
figcaption { padding: 12px 8px 0; text-align: left; color: var(--vp-c-text-2); line-height: 1.6 }
@media(max-width: 460px) { .timeline { font-size: 12px } }
</style>
