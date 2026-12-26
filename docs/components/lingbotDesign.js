// 接入设计图使用默认的 660 单位画布，坐标指向节点中心。
export function drawDesign(kind, { node, wire, label, group, chain }) {
  const column = (x, y, w, items, gap = 62) => {
    items.forEach((text, i) => node(x, y + i * gap, w, text, i === 0 ? 'main' : 'plain'))
    chain(x, items.map((_, i) => y + i * gap))
  }
  const fork = (x, y, targets, end, tone = 'base') => {
    targets.forEach(t => wire('M'+x+' '+y+' V'+(y+end)/2+' H'+t+' V'+end, tone))
  }
  const trio = [112, 330, 548]
  const row = (y, items, tone='plain') => items.forEach((s,i) => node(trio[i],y,202,s,tone))
  switch (kind) {
    case 'roles': {
      const rows = [
        ['Stage · 决定下一步执行什么', ['Waiting Queue','Chunk Progress','Step Progress','Streaming Output']],
        ['Runner · 为当前请求准备资源', ['Session Table','KV Allocation','Runtime Binding','KV Release']],
        ['Pipeline · 执行模型计算', ['Condition Encoding','DMD Sampling','Clean Forward','Streaming Decode']],
        ['Cache · 管理历史的读写', ['Tensor Storage','History Read','Pending Write','Commit / Discard']],
      ]
      rows.forEach(([title, items], i) => {
        const y = 5 + i*126
        group(5,y,622,90,title)
        items.forEach((item,j) => node(91+j*152,y+57,146,item,i===3?'cache':i===0?'main':'plain',38))
        if (i) wire('M316 '+(y-36)+' v36', i===3?'cache':'main')
      })
      wire('M627 176 H650 V428 H627','cache')
      return [480,'Runner 为请求分配和释放 Cache。Pipeline 在计算过程中读取历史，并将完成的 Chunk 写入 Cache。']
    }
    case 'request-progress':
      for (let i=0; i<3; i++) {
        const x=114+i*216
        group(x-103,6,206,182,'Chunk '+i)
        for (let j=0; j<4; j++) node(x-69+j*46,58,40,String(4*i+j+1),'main',34)
        wire('M'+x+' 75 V94')
        node(x,112,174,'提交历史 · 解码','cache',36)
        wire('M'+x+' 130 V146')
        node(x,162,174,['输出帧 0–8','输出帧 9–20','输出帧 21–32'][i],'plain',32)
        wire('M'+x+' 188 V212')
        node(x,232,190,i===2?'结束并释放请求':'保留状态，继续生成',i===2?'plain':'cache')
      }
      return [260,'蓝色数字是调度次数。第 4、8、12 次调度都产生输出，只有第 12 次结束整个请求。']
    case 'step-binding':
      node(330,26,248,'Runner · 执行请求 A','main')
      wire('M330 46 V62 H162 V78','main')
      for (const [i,x] of [162,498].entries()) {
        group(x-146,78,292,139,'Session '+(i?'B':'A'))
        node(x,135,254,'Latent · 相机条件 · VAE 特征')
        node(x,187,254,i?'B 的历史 · 0 Tokens':'A 的历史 · 4,680 Tokens',i?'plain':'cache')
      }
      wire('M162 217 V274 H204','binding')
      label(100,248,'本次绑定','cache')
      node(330,274,252,'共享 Pipeline · 执行一步','main')
      wire('M330 294 V320')
      node(330,340,302,'解除绑定 · A 的历史仍保留','cache')
      return [370,'示意两个独立请求先后使用同一套权重。执行 A 时，Pipeline 只能访问 A 的历史。']
    case 'history-boundary': {
      const stages = ['四次 Probe','逐层写入中','全部提交后']
      const parts = ['Chunk 0','Chunk 1','Chunk 2']
      parts.forEach((text,i)=>label(237+i*164,25,text,'input'))
      stages.forEach((title,i)=>{
        const y=64+i*84
        label(75,y+5,title,'input')
        node(237,y,156,'已提交','cache')
        node(401,y,156,['临时 KV','待提交','已提交'][i],i===2?'cache':'main')
        node(565,y,156,'空闲','input')
        label(401,y+42,['预测时可读 4,680 Tokens','写入时可读 4,680 Tokens','提交后可读 9,360 Tokens'][i],'cache')
      })
      return [288,'绿色表示下一次 Attention 能读取的历史。Probe 的临时 KV 只参与当次计算，不占用历史写入位置。']
    }
    case 'entry':
      node(405,30,226,'LingBotWorldEngine','main')
      fork(405,50,[87,228,359,479,611,750],103)
      node(87,123,158,'加载 Model Config')
      node(228,123,108,'加载模型权重')
      node(359,123,134,'创建 Pipeline')
      node(479,123,86,'装配 Stage')
      node(611,123,158,'创建 Orchestrator')
      node(750,123,100,'User API','input')
      fork(750,143,[399,501,627,754],196)
      node(399,216,98,'generate')
      node(501,216,86,'stream')
      node(627,216,146,'update_camera')
      node(754,216,88,'abort')
      return [250,'LingBotWorldEngine 的装配职责与用户接口',810]
    case 'topology':
      node(330,28,224,'Orchestrator','main')
      fork(330,48,trio,88)
      row(108,['Qwen2.5-Omni','LingBot-Video','LingBot-World'],'input')
      column(112,177,204,['ARStage · Thinker','ARStage · Talker','GenStage · Token2Wav'])
      node(330,177,202,'DiffusionStage','main')
      node(548,177,202,'CausalDiffusionStage','main')
      trio.forEach(x=>wire('M'+x+' 128 V157'))
      return [332,'三种模型的 Stage 拓扑']
    case 'lifecycle':
      column(312,28,232,['Waiting · 等待调度','Preparing · 锁定条件','Denoising · 预测与更新'],68)
      node(312,246,232,'去噪是否完成？','input')
      node(312,328,232,'Committing · 提交 Clean KV')
      node(312,396,232,'Decoding · 流式解码')
      node(312,464,232,'Emitting · 输出 Chunk')
      node(312,546,232,'还有下一个 Chunk？','input')
      node(312,628,232,'Finished · 请求完成','cache')
      node(312,704,232,'Released · 释放 Session','cache')
      chain(312,[164,246,328,396,464,546,628,704])
      wire('M196 246 H60 V164 H196','loop')
      label(129,226,'否 · 下一步','loop')
      label(338,293,'是')
      wire('M196 546 H30 V96 H196','loop')
      label(113,534,'是 · 下一 Chunk','loop')
      label(338,593,'否')
      node(548,396,184,'任一活跃状态','input')
      node(548,546,184,'Aborted / Failed','input')
      wire('M548 416 V526','loop')
      label(494,468,'取消或异常','loop')
      wire('M548 566 V704 H428','loop')
      return [736,'去噪循环以 Step 为单位，生成循环以 Chunk 为单位。正常结束、取消和失败共用释放路径。']
    case 'states':
      node(330,30,230,'Request · req_id','main')
      fork(330,50,trio,88)
      row(108,['Stage','ModelRunner','Pipeline'],'main')
      row(174,['RequestState','KVState','LingBotWorldState'],'cache')
      trio.forEach(x=>wire('M'+x+' 128 V154'))
      row(242,['Chunk 序号|去噪进度','History KV|Scratch KV','Latent · RNG|Camera Pose'])
      row(297,['待处理事件|请求状态','Cross-Attention KV|已提交帧数','Image Condition|VAE Temporal Cache'])
      trio.forEach(x=>wire('M'+x+' 194 V222'))
      return [330,'同一个 req_id 关联三类状态。Stage 保存调度进度，设备张量留在 Runner 所在进程。']
    case 'backend':
      column(330,28,246,['CausalDiffusionStage','ARDiffusionEngine','Executor Protocol'])
      node(90,90,158,'ParallelConfig','input')
      wire('M169 90 H207')
      fork(330,172,[165],218)
      fork(330,172,[495],218,'loop')
      column(165,238,260,['LocalExecutor · 单进程','ARDiffusionModelRunner'])
      column(495,238,260,['DistributedExecutor · 多进程','Worker × N'])
      return [336,'单卡与分布式执行后端']
    case 'ranks':
      node(330,26,248,'DistributedExecutor','main')
      fork(330,46,[150,510],90)
      for (const [i,x] of [150,510].entries()) {
        column(x,110,228,['Worker · Rank '+i,'ModelRunner '+i,'Pipeline '+i,'Rank-local KV '+i])
      }
      wire('M264 223 H396','cache')
      wire('M396 245 H264','cache')
      label(330,211,'NCCL','cache')
      return [330,'双卡示意。Executor 分发命令和汇总结果，模型在对应算子中执行集合通信。']
    case 'runner':
      node(330,26,244,'单步执行','main')
      node(330,86,244,'按请求 ID 查找 Session')
      wire('M330 46 V66')
      fork(330,106,[166,494],136)
      node(166,156,222,'ARDiffusionKVState','cache')
      node(494,156,222,'LingBotWorldState','cache')
      for (const x of [166,494]) wire('M'+x+' 176 V195 H330 V214')
      column(330,234,300,['Bind · 绑定 KV 视图','按需准备条件','DiT 预测','DMD 更新','去噪完成？'])
      wire('M480 482 H545 V533')
      label(566,512,'是')
      node(545,553,184,'提交 KV 并解码','cache')
      wire('M545 573 V604 H465')
      wire('M330 502 V584')
      label(303,549,'否')
      node(330,604,270,'Unbind · 解除绑定','main')
      wire('M330 624 V647')
      node(330,667,270,'返回单步结果')
      return [697,'每次调用均解除绑定。未完成的请求继续持有 KV。异常时退出绑定作用域后再释放请求。']
    case 'video-kv':
      node(459,30,240,'VideoKVCache Protocol','spec')
      fork(459,50,[124,287,561,848],102)
      node(124,122,144,'Metadata','input')
      node(287,122,92,'Read','kv-read')
      node(561,122,112,'Write','kv-write')
      node(848,122,114,'Lifecycle','input')
      fork(124,142,[40,164],194)
      node(40,214,66,'spec')
      node(164,214,164,'committed_tokens')
      wire('M287 142 V194')
      node(287,214,66,'read')
      fork(561,142,[386,502,620,749],194)
      node(386,214,114,'begin_chunk')
      node(502,214,102,'write_layer')
      node(620,214,118,'commit_chunk')
      node(749,214,122,'discard_chunk')
      wire('M848 142 V194')
      node(848,214,70,'release')
      return [246,'Probe 仅读取已提交的 History KV。Clean Forward 逐层写入，所有 Layer 完成后统一 Commit。',918]
    case 'spec-fields':
      group(5,6,228,273,'Transformer Config')
      group(245,6,230,273,'Video Geometry')
      group(487,6,228,273,'AR-Diffusion Config')
      node(119,64,190,'num_layers = 40')
      node(130,146,174,'num_kv_heads = 40')
      node(140,228,154,'head_dim = 128')
      node(360,64,196,'480 × 832')
      node(360,126,196,'VAE Compression = 8')
      node(360,188,196,'Patch Size = 2 × 2')
      node(360,250,210,'tokens_per_frame = 1560')
      chain(360,[64,126,188,250])
      node(601,96,198,'frames_per_chunk = 3')
      node(601,216,162,'dtype = BF16')
      node(360,384,312,'ARDiffusionKVCacheSpec','spec')
      wire('M24 64 H15 V344 H238 V364')
      wire('M43 146 H34 V322 H278 V364')
      wire('M140 248 V300 H318 V364')
      wire('M360 270 V364')
      wire('M700 96 H707 V332 H484 V364')
      wire('M601 236 V304 H422 V364')
      return [418,'单卡 BF16 下，每个 Latent Frame 包含 30 × 52 = 1560 个 Token，每个 Chunk 包含 4680 个 Token。',720]
    case 'spec':
      row(32,['Model Config','Pipeline','KVCacheSpec'],'main')
      wire('M213 32 H229'); wire('M431 32 H447')
      node(548,102,202,'ModelRunner','cache')
      wire('M548 52 V82')
      node(330,102,202,'Dense Allocation')
      node(330,165,202,'Paged Allocation')
      wire('M447 102 H431'); wire('M548 122 V165 H431','loop')
      return [198,'Pipeline 声明本地几何参数，Runner 选定存储后端并分配容量。']
    case 'session-state': {
      node(348,30,224,'ARDiffusionSession','main')
      const branches = [
        [118, 'model_state', '模型计算状态', ['Latent', 'Timestep', 'Camera Condition', 'Generator']],
        [348, 'kv_state', '历史状态', ['History KV', 'Committed Frames', 'Committed Chunks']],
        [578, 'expected_position', '执行校验', ['Expected Chunk', 'Expected Step']],
      ]
      fork(348,50,branches.map(([x]) => x),96)
      for (const [x, field, title, items] of branches) {
        node(x,116,194,field,field === 'kv_state' ? 'spec' : 'input')
        group(x-110,172,220,264,title)
        items.forEach((item, i) => {
          const y = 230 + i*58 + (4-items.length)*29
          node(x+12,y,174,item)
          wire('M'+x+' 136 V154 H'+(x-96)+' V'+y+' H'+(x-75))
        })
      }
      return [444,'expected_position 校验下一条 StepCommand。kv_state 的进度只在整个 Chunk 完成 Commit 后推进。',696]
    }
    case 'sessions':
      node(330,30,268,'ARDiffusionModelRunner','main')
      node(330,90,268,'共享只读 KVCacheSpec')
      wire('M330 50 V70')
      fork(330,110,[165,495],150)
      for (const [i,x] of [165,495].entries()) {
        node(x,170,264,'KVState · Request '+(i?'B':'A'),'cache')
        wire('M'+x+' 190 V215')
        node(x,240,264,'History KV · Scratch KV|Cross-Attention KV','plain',50)
        node(x,299,264,'已提交帧数 = '+(i?3:6),'input')
      }
      return [332,'两个 Session 的隔离示意。共享规格与模型权重，每个请求独立维护已提交位置和缓存引用。']
    case 'dense-kv': {
      node(342,30,224,'DenseVideoKVCache','main')
      const sections = [
        [6, 232, 'Static Configuration', [['_spec'], ['_capacity_tokens'], ['_device']]],
        [250, 166, 'Tensor Storage', [['_keys', 'kv-read'], ['_values', 'kv-read']]],
        [428, 250, 'Runtime State', [['_committed_tokens', 'spec'], ['_written_layers', 'spec'], ['_released']]],
      ]
      for (const [x, width, title, fields] of sections) {
        group(x,92,width,224,title)
        fields.forEach(([name, tone], i) => {
          const y = 151 + i*66 + (3-fields.length)*33
          node(x+width/2+12,y,width-48,name,tone)
          wire('M342 50 V72 H'+(x+12)+' V'+y+' H'+(x+36))
        })
      }
      return [324,'M2.3 设计 · _capacity_tokens 决定预分配容量，_committed_tokens 决定 Attention 可读取的历史长度。',684]
    }
    case 'pages':
      row(32,['Chunk 0','Chunk 1','Chunk 2'],'main')
      row(106,['Block Table · [2, 5]','Block Table · [0, 3]','Block Table · [1, 4]'],'cache')
      trio.forEach(x=>wire('M'+x+' 52 V86'))
      group(6,242,648,92,'Physical KV Pool')
      const pages=[2,5,0,3,1,4]
      pages.forEach((pg,i)=>{
        const src=trio[Math.floor(i/2)]+(i%2?28:-28)
        const x=60+pg*108
        wire('M'+src+' 126 V'+(142+i*16)+' H'+x+' V280',i<2?'main':i<4?'cache':'base')
        node(x,300,94,'Page '+pg,i<2?'main':i<4?'cache':'plain')
      })
      return [346,'示例每个 Chunk 占两页。页号由分配器决定，逻辑顺序由 Block Table 保留。']
    case 'protocols':
      column(330,30,270,['ARDiffusionEngine','Executor Protocol','ARDiffusionModelRunner','Pipeline Protocol'])
      node(91,92,158,'Local','input')
      node(569,92,158,'Distributed','input')
      wire('M195 92 H170','loop');wire('M465 92 H490','loop')
      fork(330,236,trio,283,'loop')
      row(303,['LingBotWorldPipeline','ViduS3Pipeline','DreamZeroPipeline'],'cache')
      return [336,'上层契约隔离设备与进程，下层契约隔离模型算法。Vidu S3 和 DreamZero 是待验证的复用候选。']
    case 'pipeline':
      node(330,28,250,'LingBotWorldPipeline','main')
      fork(330,48,trio,86)
      row(106,['UMT5 Text Encoder','Camera Processor','Wan VAE Encoder'])
      row(168,['Text Condition','Camera Condition','Image Latent + Mask'],'input')
      trio.forEach(x=>wire('M'+x+' 126 V148'))
      trio.forEach(x=>wire('M'+x+' 188 V212 H330 V238'))
      column(330,258,282,['LingBotDMDBlockRunner','Clean Latent','WanStreamingDecoder','Video Chunk'])
      return [478,'条件汇入 DMD 采样。Clean Latent 用于写回历史，也作为有状态解码器的输入。']
    case 'dmd':
      column(259,30,320,['Chunk Noise','probe_step','Causal Video Transformer','Prediction','apply_transition','DMD Scheduler','Updated Latent','commit_block_kv','Clean Transformer Forward','Commit History KV'])
      wire('M419 402 H580 V92 H419','loop')
      label(504,238,'继续采样','loop')
      label(504,259,'共 4 次预测','loop')
      label(367,440,'最后一次更新','cache')
      return [620,'LingBotDMDBlockRunner 的三个操作。只有最后一条路径推进已提交的历史位置。']
    case 'vae':
      for (const [i,y] of [32,146,260].entries()) {
        row(y,['Chunk '+i+' Latent','WanStreamingDecoder',i?'12 帧':'9 帧'])
        wire('M213 '+y+' H229'); wire('M431 '+y+' H447')
        if (i<2) {
          node(330,y+57,188,'Temporal Cache '+i,'cache',30)
          wire('M330 '+(y+20)+' v22','cache')
          wire('M330 '+(y+72)+' v22','cache')
        }
      }
      return [294,'每次解码都传递时间卷积状态。新请求重新初始化，避免沿用上一请求的特征。']
  }
}
