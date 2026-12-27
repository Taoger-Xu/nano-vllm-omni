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
    case 'mini-world-path':
      column(238,28,302,['Stage · 提交 Step 命令','Runner · 绑定 Session KV','Mini DiT · 读取历史并预测','DMD · 更新 Latent','Clean Forward · 写入各层 KV','Commit · 提交完整 Chunk','Streaming VAE · 解码新增帧'])
      node(540,152,204,'DenseVideoKVCache','cache')
      wire('M438 152 H389','cache')
      wire('M389 338 H540 V172','cache')
      label(466,268,'更新历史','cache')
      wire('M87 214 H24 V28 H87','loop')
      label(54,116,'下步','loop')
      wire('M389 400 H651 V2 H238 V8','binding')
      label(531,388,'下一个 Chunk','cache')
      return [430,'前 3 次更新后，下一次调度继续去噪。第 4 次更新后才执行 Clean Forward、提交 KV 并解码。']
    case 'omni-features':
    case 'nano-plan': {
      const upstream = kind === 'omni-features'
      const branches = upstream ? [
        ['服务与交互', '离线轨迹 · 实时相机事件', '播放反馈 · fMP4 传输'],
        ['调度与执行', '单 Stage · 按 Step 调度', 'Runner · Session 绑定'],
        ['记忆与显存', '分页 KV · Sink 与滑动窗口', '按位姿检索 · WorldKV（实验）'],
        ['模型与解码', '文本、首帧、相机 → DiT', 'DMD 采样 · 流式 VAE'],
        ['并行与加速', 'Ulysses SP · VAE 空间分片', 'FP8 · SageAttention · 编译'],
      ] : [
        ['已验证', '单卡执行路径 · Session 隔离', 'CPU Attention · Dense KV'],
        ['下一步', 'Mini DiT · 相机调制 · DMD', '固定轨迹 · 逐层对齐'],
        ['长上下文', '先限制窗口，再按页分配', '验证历史位置与显存上限'],
        ['实时交互', '动作队列 · 流式 VAE', 'WebSocket · 播放反馈'],
        ['按需优化', '先测瓶颈，再选算子或多卡', '长期记忆与压缩单独验证'],
      ]
      node(82,270,150,upstream?'vLLM-Omni|LingBot-World':'nano|接入计划','main',66)
      branches.forEach(([title,a,b],i)=>{
        const y=54+i*108
        const tone=i===2 || (!upstream && i===0)?'cache':'main'
        wire('M157 270 H180 V'+y+' H205')
        node(278,y,146,title,tone)
        for(const [j,text] of [a,b].entries()){
          const dy=j?23:-23
          wire('M351 '+y+' h22 v'+dy+' h16',tone)
          node(522,y+dy,266,text)
        }
      })
      return [540,upstream?'五个分支表示能力分类。实际启用的功能由模型、部署配置和设备共同决定。':'第一行是当前工作区的验证范围，其余各行是后续接入和验证任务。']
    }
    case 'world-memory':
      node(330,28,304,'已提交的 Chunk · KV 与相机位姿','main')
      fork(330,48,[164,496],86)
      node(164,110,292,'GPU · 常驻历史|早期 Sink + 近期窗口','cache',48)
      node(496,110,292,'CPU · WorldKV Bank|按相机位姿索引历史','plain',48)
      wire('M496 134 V176')
      node(496,200,292,'仅检索已离开窗口的 Chunk|按平移与旋转距离排序','plain',48)
      node(164,200,292,'当前 Chunk 的相机位姿','main')
      wire('M310 200 H350','main')
      wire('M18 110 H7 V254 H208 V278','cache')
      wire('M496 224 V254 H452 V278')
      node(330,304,352,'组装本次 Attention 可见的 KV|常驻历史 + 检索结果 + 当前 KV','cache',52)
      return [340,'WorldKV 是可选路径。历史移出近期窗口之后，才有资格作为检索结果重新参与 Attention。']
    case 'offline-replay':
      node(155,106,230,'预设 Camera Actions','main')
      for (const [i,action] of ['Static','Forward','Turn Right'].entries()) {
        const y=38+i*68
        node(502,y,244,'Chunk '+i+' · '+action)
        wire('M270 106 H325 V'+y+' H380','main')
      }
      return [212,'请求提交时动作列表已固定，生成时按 Chunk 0、1、2 的顺序依次取用。']
    case 'frame-plan':
      node(330,26,288,'33 帧 → 9 个 Latent Frame','main')
      fork(330,46,trio,84)
      for (const [i,x] of trio.entries()) {
        group(x-103,84,206,160,'Chunk '+i+' · '+['静止','前进','右转'][i])
        node(x,144,180,'Latent Frame '+(3*i)+'–'+(3*i+2),'main')
        wire('M'+x+' 164 V190')
        node(x,210,180,['帧 0–8 · 9 帧','帧 9–20 · 12 帧','帧 21–32 · 12 帧'][i])
      }
      return [250,'Chunk 0 解码得到 1 + 2 × 4 = 9 帧。后续每个 Chunk 解码得到 3 × 4 = 12 帧。']
    case 'loop-runtime':
      label(155,22,'双层循环中的操作','input')
      label(500,22,'框架职责','input')
      for (const [i,[operation,owner,task]] of [
        ['推进 Chunk 和 Step','Stage','记录下一次执行位置'],
        ['保存 Latent 和解码状态','Session','按请求隔离计算状态'],
        ['恢复状态，执行一步','Runner','选择 Session 并调用模型'],
        ['预测、更新与解码','Pipeline','组织 DiT、DMD 和 VAE'],
        ['读取与提交历史','VideoKVCache','限定可读的 KV 范围'],
        ['yield 已解码帧','Streaming Output','逐个 Chunk 返回结果'],
      ].entries()) {
        const y=62+i*62
        node(155,y,282,operation)
        wire('M296 '+y+' H354')
        node(500,y,292,owner+'|'+task,i===1||i===4?'cache':'main',50)
      }
      return [405,'Stage 跟踪两个循环的进度，Runner 每次只执行其中一步。已提交的历史跨 Step 和 Chunk 保留。']
    case 'dispatch':
      node(330,28,240,'CausalDiffusionStage','main')
      fork(330,48,trio,82)
      row(102,['Waiting Queue','RequestState','StageOutput'])
      row(168,['按提交顺序等待','Chunk 编号 · Step 编号','当前帧 · 请求结束标记'],'input')
      trio.forEach(x=>wire('M'+x+' 122 V148'))
      node(172,246,296,'ARDiffusionStepCommand|req_id · chunk_idx · step_in_chunk','main',56)
      node(488,246,296,'ARDiffusionStepResult|chunk_finished · payload','cache',56)
      wire('M275 188 V202 H172 V218')
      wire('M488 218 V202 H548 V188','cache')
      node(330,330,420,'ARDiffusionEngine → Executor → Runner')
      wire('M172 274 V310','main')
      wire('M488 310 V274','cache')
      return [360,'命令只带请求 ID 和执行位置。Runner 每步返回完成信号，仅在 Chunk 完成时附带输出。']
    case 'executor-api':
      node(330,26,234,'ARDiffusionEngine','main')
      node(330,88,234,'ARDiffusionExecutor')
      wire('M330 46 V68')
      fork(330,108,[94,263,421,577],146)
      for (const [x,w,method,task] of [
        [94,170,'initialize_request','创建请求'],
        [263,150,'execute_step','执行一步'],
        [421,150,'release_request','清理单个请求'],
        [577,138,'shutdown','关闭后端'],
      ]) {
        node(x,172,w,method+'|'+task,'plain',52)
      }
      return [210,'Engine 持有执行后端。Executor 规定后端要提供的四个操作，单卡由 Runner 实现。']
    case 'resume-request':
      node(330,28,332,'Stage · StepCommand (A, 1, 1)','main')
      wire('M330 48 V80')
      node(330,100,332,'Runner · 按 req_id 查找 Session A')
      fork(330,120,trio,154)
      row(174,['Expected Position','Model State','KV State'],'cache')
      row(240,['Chunk 1 · Step 1','Latent · 时间步 · 相机','Chunk 0 · 4,680 Tokens'])
      trio.forEach(x=>wire('M'+x+' 194 V220'))
      row(306,['校验命令顺序','传入模型状态','绑定历史 KV'],'main')
      trio.forEach(x=>wire('M'+x+' 260 V286'))
      wire('M112 326 V354 H232 V380')
      wire('M330 326 V380','main')
      wire('M548 326 V354 H428 V380','binding')
      node(330,405,346,'共享 Pipeline · 第二次去噪|更新 A 的 Latent，历史长度不变','main',50)
      return [440,'实线表示校验和参数传递，绿色虚线表示只在本次 Step 内有效的 KV 绑定。']
    case 'runner-tree':
      node(330,28,252,'ARDiffusionModelRunner','main')
      fork(330,48,trio,82)
      node(112,102,202,'Shared Pipeline','main')
      node(330,102,202,'Session Table')
      node(548,102,202,'_closed')
      fork(330,122,[165,495],160)
      for (const [i,x] of [165,495].entries()) {
        const id = i ? 'B' : 'A'
        node(x,180,216,'Session '+id,'main')
        for (const [j,name] of ['Model State','KV State','Expected Position'].entries()) {
          const y = 242+j*54
          node(x+14,y,232,name+' '+id,j===1?'cache':'plain')
          wire('M'+(x-74)+' 200 V210 H'+(x-126)+' V'+y+' h24', j===1?'cache':'base')
        }
      }
      return [383,'权重由 Pipeline 共享。Session Table 按请求 ID 隔离状态。_closed 标记整个 Runner 是否已关闭。']
    case 'pipeline-steps':
      node(330,26,286,'ARDiffusionPipelineProtocol','main')
      fork(330,46,trio,80)
      row(100,['请求开始与结束','每个 Chunk 的准备','每次调度的计算'],'input')
      for (const [i,methods] of [
        ['initialize_state','close_session'],
        ['prepare_encode','prepare_next_chunk'],
        ['denoise_step','step_scheduler','post_decode'],
      ].entries()) {
        methods.forEach((method,j)=>{
          const y=166+56*j
          node(trio[i]+8,y,184,method,method==='post_decode'?'cache':'plain')
          wire('M'+(trio[i]-96)+' 120 V'+y+' h12')
        })
      }
      return [310,'首个 Chunk 调用 prepare_encode，后续调用 prepare_next_chunk。仅在最后一步调用 post_decode，提交历史并解码。']
    case 'chunk-capacity':
      node(330,26,296,'请求 · num_frames = 33','input')
      node(330,92,330,'模型适配层 · 9 个 Latent Frame ÷ 3','main')
      node(330,166,344,'StagePayload.metadata|num_chunks = 3','main',56)
      wire('M330 46 V72')
      wire('M330 112 V138')
      wire('M330 194 V214 H164 V234')
      wire('M306 254 H354','main')
      node(164,254,284,'Stage · 入队时保存参数和进度','main')
      node(496,254,284,'Engine · 首次执行时转交请求')
      node(164,328,284,'请求结束条件|chunk_idx + 1 == 3','plain',56)
      wire('M164 274 V300')
      node(496,328,284,'Runner · 初始化 Session|读取 num_chunks','main',56)
      wire('M496 274 V300')
      node(164,415,284,'Pipeline 提供 KV 规格|tokens_per_chunk = 4,680','cache',56)
      node(496,415,284,'Dense Cache 容量|3 × 4,680 = 14,040 Tokens','cache',56)
      wire('M496 356 V387','cache')
      wire('M306 415 H354','cache')
      return [456,'同一个目标长度有两个用途。Stage 据此决定何时停止，Runner 结合每个 Chunk 的 Token 数预留存储。']
    case 'cache-tree':
      column(330,26,246,['ARDiffusionSession','ARDiffusionKVState','VideoKVCache Protocol'])
      wire('M330 170 V218','cache')
      wire('M453 150 H548 V218','binding')
      node(330,238,226,'DenseVideoKVCache','cache')
      node(548,238,196,'PagedVideoKVCache','input')
      label(600,194,'后续扩展')
      node(106,238,192,'ARDiffusionKVCacheSpec','main')
      wire('M217 238 H202')
      fork(330,258,[84,248,412,576],306)
      for (const [i,name] of ['K Tensor','V Tensor','Committed Tokens','Written Layers'].entries()) {
        node(84+i*164,326,154,name,i<2?'plain':'cache')
      }
      return [360,'Spec 描述形状与精度。K、V 保存数据，Committed Tokens 限定可读范围，Written Layers 记录本次已写入的层。']
    case 'release-paths':
      row(26,['最后一个 Chunk','用户取消','执行异常'],'input')
      trio.forEach(x=>wire('M'+x+' 46 V66 H330 V88'))
      node(330,108,260,'Runner · release_request','main')
      wire('M330 128 V152')
      node(330,172,260,'从 Session Table 移除请求')
      fork(330,192,[164,496],226)
      node(164,252,274,'Pipeline · close_session|清理模型状态','plain',52)
      node(496,252,274,'Cache · release|释放 K / V Tensor','cache',52)
      return [290,'三个出口共用一条清理路径。即使模型清理失败，Runner 也需要释放该请求的 KV。']
    case 'action-path':
      row(30,['相机输入','待处理动作','下一 Chunk 的条件'],'main')
      wire('M213 30 H229'); wire('M431 30 H447')
      row(104,['速度或位姿增量','保留最新值或顺序合成','Camera Processor'])
      trio.forEach(x=>wire('M'+x+' 50 V84'))
      return [140,'输入可以随时到达。框架在 Chunk 边界取出动作，模型负责把动作编码为相机条件。']
    case 'history-policy':
      node(330,26,248,'History KV','cache')
      fork(330,46,[164,496],80)
      node(164,100,288,'可见范围 · Attention','main')
      node(496,100,288,'物理布局 · Cache','main')
      fork(164,120,[84,244],160)
      fork(496,120,[416,576],160)
      for (const [x,text] of [[84,'Attention Sink'],[244,'Sliding Window'],[416,'Page Table'],[576,'Physical Pages']]) node(x,180,150,text)
      return [210,'Attention 选择历史位置，页表将保留的位置映射到物理页。']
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
    case 'binding-scope':
      for (const [i,x] of trio.entries()) {
        group(x-103,6,206,123,['进入 Step 前','执行 Step 中','正常返回后'][i])
        node(x,78,184,i===1?'Pipeline|_kv_state → A':'Pipeline|_kv_state = None',i===1?'main':'plain',54)
      }
      wire('M330 105 V196','binding')
      label(408,166,'临时引用','cache')
      node(330,222,208,'KVState A|4,680 Tokens','cache',52)
      node(112,222,158,'Session A')
      wire('M191 222 H226','cache')
      node(548,222,158,'K / V Tensor','cache')
      wire('M434 222 H469','cache')
      return [262,'第 5 次调度前后，Session A 一直持有同一份历史。虚线只在本次 Step 内存在。']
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
    case 'video-kv': {
      node(330,26,240,'VideoKVCache Protocol','main')
      const branches = [
        [104,178,'Metadata',['spec','committed_tokens']],
        [266,108,'Read',['read']],
        [424,166,'Write',['begin_chunk','write_layer','commit_chunk','discard_chunk']],
        [586,124,'Lifecycle',['release']],
      ]
      fork(330,46,branches.map(b=>b[0]),82)
      for (const [x,w,title,items] of branches) {
        node(x,102,w,title,title==='Read'?'main':title==='Write'?'cache':'input')
        items.forEach((item,i)=>{
          const y=168+i*54
          node(x+6,y,w-6,item)
          wire('M'+(x-w/2+6)+' 122 V136 h-10 V'+y+' h13')
        })
      }
      return [364,'read 只返回已提交的历史。写入可以提交或丢弃，release 则结束整个 Cache 的生命周期。']
    }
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
      node(360,384,312,'ARDiffusionKVCacheSpec','main')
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
        row(y,['Chunk '+i+' Latent','WanStreamingDecoder',i?'12 RGB Frames':'9 RGB Frames'])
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
