'use strict';

const $ = selector => document.querySelector(selector);
const labels = {Happy:'开心', Angry:'愤怒', Sad:'悲伤', Fearful:'恐惧', Neutral:'中性'};
const kinds = {predict:'语音识别', long:'单录音质检', batch:'批量质检', noise:'抗噪对比'};
const names = {};
const number = (n, digits=2) => n == null ? '未测量' : n.toFixed(digits);
const pct = n => n == null ? '—' : number(100*n) + '%';
const seconds = n => number(n,3) + ' s';
const range = (a,b) => number(a,3) + ' – ' + seconds(b);
const title = name => names[name] || name;
const page = () => $('section:not([hidden])');
const output = () => page().querySelector('.result');
let revision = 0;
let mode = 'long';

function el(tag, text='', cls='') {
  const node = document.createElement(tag);
  node.className = cls;
  node.textContent = text;
  return node;
}
function box(cls,...children) {
  const node = el('div','',cls);
  for (const child of children) node.append(typeof child === 'string' ? el('span',child) : child);
  return node;
}
function panel(name,...children) {
  return box('panel',el('h2',name),...children);
}
function button(label, action) {
  const node = el('button',label);
  node.type = 'button';
  node.onclick = action;
  return node;
}
function link(label, href) {
  const node = el('a',label,'button');
  node.href = href;
  node.download = '';
  return node;
}
function table(head, rows) {
  const t = el('table');
  const row = t.createTHead().insertRow();
  head.forEach(label => row.append(el('th',label)));
  const body = t.createTBody();
  for (const cells of rows) {
    const tr = body.insertRow();
    for (const cell of cells) tr.insertCell().append(cell ?? '—');
  }
  return box('scroll',t);
}
function player(url) {
  const audio = el('audio');
  audio.controls = true;
  audio.preload = 'metadata';
  audio.src = url;
  return audio;
}
function status(message='',error=false) {
  $('#status').textContent = message;
  $('#status').classList.toggle('error',error);
}
async function request(path, options) {
  const response = await fetch('/api/'+path,options);
  const data = await response.json();
  if (!response.ok) throw Error(data.detail || '请求失败');
  return data;
}
function clear() {
  revision++;
  status();
  output().replaceChildren();
  if (page().id === 'predict') recognition();
}
async function load(path, render, options, message='正在读取…') {
  const token = ++revision;
  status(message);
  try {
    const data = await request(path,options);
    if (token === revision) {
      render(data);
      status();
    }
  } catch (error) {
    if (token === revision) status(error.message,true);
  }
}
function empty(message) {
  const wave = el('span','','wave');
  for (let i=0;i<5;i++) wave.append(el('i'));
  return box('empty',wave,message);
}
function canvas(preview, mel=false) {
  const c = el('canvas','',mel ? 'mel' : '');
  const ctx = c.getContext('2d');
  if (mel) {
    const matrix = preview.log_mel;
    c.width = matrix[0].length;
    c.height = matrix.length;
    const pixels = ctx.createImageData(c.width,c.height);
    matrix.forEach((row,y) => row.forEach((value,x) => {
      const v = Math.min(1,Math.max(0,(value+2)/4));
      pixels.data.set([18+215*v*v, 42+170*v, 86+120*Math.sin(v*Math.PI/2),255],
                      ((c.height-1-y)*c.width+x)*4);
    }));
    ctx.putImageData(pixels,0,0);
  } else {
    c.width = preview.envelope.length;
    c.height = 220;
    const scale = 105 / (Math.max(...preview.envelope.flat().map(Math.abs)) || 1);
    ctx.fillStyle = '#2466b6';
    preview.envelope.forEach(([low,high],x) => ctx.fillRect(x,110-high*scale,1,Math.max(1,(high-low)*scale)));
  }
  return c;
}
function acoustic(name,url,preview) {
  const node = panel(name,player(url));
  if (preview) node.append(el('h3','波形包络'),canvas(preview),
    el('h3','标准化 Log-Mel · 低频至高频'),canvas(preview,true));
  return node;
}
function scores(data) {
  return box('scores', ...Object.entries(data.probabilities).map(([key,value]) => {
    const bar = el('i');
    bar.style.width = 100*value+'%';
    return box('bar',labels[key],box('track',bar),el('span',pct(value)));
  }));
}
function recognition(data) {
  if (!data) {
    output().replaceChildren(box('columns',panel('声学预览',empty('选择录音后开始识别')),
      panel('情感分布',empty('等待识别结果'))));
    return;
  }
  const preview = acoustic(data.filename,data.audio_url,data.audio_preview);
  preview.prepend(el('p','分析区间 '+range(data.analyzed_start_s,data.analyzed_end_s)+' / 全长 '+seconds(data.duration_s),'hint'));
  if (data.duration_s>3 && page().id==='predict') {
    const transfer = button('转到辅助质检',()=>{
      const files = $('#predict input').files;
      const model = $('#predict select').value;
      show('qc');
      setMode('long');
      $('#qc input[type=file]').files = files;
      $('#qc select').value = model;
    });
    preview.append(box('stats','仅识别中心 3 秒',transfer));
  }
  const result = panel(title(data.model_id),box('headline',el('span',labels[data.emotion],'value'),
    el('strong',pct(data.confidence))),scores(data),
    box('stats','前向 '+number(data.inference_ms)+' ms','处理 '+number(data.processing_ms)+' ms'),
    el('p','分数为未校准的模型输出。','hint'));
  output().replaceChildren(box('columns',preview,result));
}
function qcDetail(data) {
  const audio = player(data.audio_url);
  const result = panel(data.filename,audio);
  const seek = time => {
    audio.currentTime = time;
    audio.play().catch(()=>status('请使用播放器继续播放',true));
  };
  result.append(box('stats','录音 '+seconds(data.duration_s),'窗口 '+data.window_count,
    '疑似时长 '+seconds(data.flagged_duration_s),'疑似占比 '+pct(data.flagged_ratio)));
  if (!data.valid_window_count) result.append(el('p','无有效语音窗口','hint'));
  const axis = box('timeline');
  const lanes = [];
  function interval(segment, lane, text, cls) {
    const item = button('',()=>seek(segment.start_s));
    item.title = range(segment.start_s,segment.end_s)+' '+text;
    item.setAttribute('aria-label',item.title);
    item.style.left = 100*segment.start_s/data.duration_s+'%';
    item.style.width = 100*(segment.end_s-segment.start_s)/data.duration_s+'%';
    item.className = cls;
    lane.append(item);
  }
  const union = box('lane');
  axis.append(union);
  data.flagged_intervals.forEach(s=>interval(s,union,'疑似区间','flag'));
  const rows = data.segments.map(s=>{
    let lane = lanes.find(l=>l.end<=s.start_s);
    if (!lane) {
      lane = box('lane');
      lanes.push(lane);
      axis.append(lane);
    }
    lane.end = s.end_s;
    const emotion = labels[s.emotion] || '静音';
    interval(s,lane,emotion,s.flagged?'flag':s.status);
    return [button(range(s.start_s,s.end_s),()=>seek(s.start_s)),emotion,pct(s.confidence),
            s.flagged ? el('span','疑似','flag') : '—'];
  });
  result.append(el('h3','疑似区间并集 · 下方为重叠窗口，点击定位播放'),axis,
    box('headline','0 s',seconds(data.duration_s)),table(['时间','情感','分数','标记'],rows));
  return result;
}
function quality(data) {
  const info = el('p',title(data.model_id)+' · 阈值 '+data.threshold+' · '+data.negative_labels.map(x=>labels[x]).join(' / '),'hint');
  if (!data.items) {
    output().replaceChildren(info,qcDetail(data));
    return;
  }
  const detail = box('stack');
  const rows = data.items.map(item=>[
    item.status==='ok' ? button(item.filename,()=>{
      detail.replaceChildren(qcDetail(item));
      detail.scrollIntoView({block:'start'});
    }) : item.filename,
    item.status==='ok' ? '成功' : el('span',item.error,'error'),
    item.duration_s==null ? '—' : seconds(item.duration_s),
    item.status==='ok' ? seconds(item.flagged_duration_s) : '—',pct(item.flagged_ratio)
  ]);
  output().replaceChildren(info,panel('成功 '+data.success_count+' / 失败 '+data.failed_count,
    table(['录音','状态','时长','疑似时长','疑似占比'],rows)),detail);
}
function noise(data) {
  const info = panel(data.filename, box('headline','分析区间 '+range(data.analyzed_start_s,data.analyzed_end_s),
    '目标 '+data.requested_snr_db+' dB','实测 '+number(data.actual_snr_db,4)+' dB',
    '噪声 '+(data.noise_type==='gaussian'?'高斯白噪声':data.noise_source),'种子 '+data.seed));
  const audio = box('columns equal',acoustic('干净语音',data.audio_url,data.previews?.clean),
    acoustic('带噪语音',data.noisy_audio_url,data.previews?.noisy));
  const rows = Object.entries(data.models).map(([name,{clean,noisy}])=>{
    const detail = el('details');
    detail.append(el('summary','五类分数'),box('columns equal',panel('干净',scores(clean)),panel('带噪',scores(noisy))));
    const score = r => labels[r.emotion]+' '+pct(r.confidence);
    return [title(name),score(clean),score(noisy),clean.emotion===noisy.emotion?'保持':'变化',
      number(clean.inference_ms)+' / '+number(noisy.inference_ms),detail];
  });
  output().replaceChildren(info,audio,panel('模型预测',table(['模型','干净','带噪','类别','前向耗时 (ms)','详情'],rows)));
}
const structures = {
  base_cnn:'四级卷积 · 全局平均池化',
  tf_msnet:'多尺度时频卷积 · 全局平均池化',
  tf_anet:'卷积 · 时频注意力 · 全局平均池化',
  tf_msanet:'多尺度时频注意力残差块 · 注意力统计池化',
  lite_msanet:'深度可分离卷积 · 时频注意力残差块 · 注意力统计池化',
  wav2vec2:'预训练参考模型 · 原始波形输入'
};
const figures = {
  noise_robustness_gaussian:'高斯白噪声',noise_robustness_esc50:'ESC-50 环境噪声',
  training_curves:'训练曲线',confusion_matrix_tf_msanet:'TF-MSANet 混淆矩阵',
  efficiency_tradeoff:'效率对比'
};
function experiments(data) {
  const out = output();
  out.replaceChildren();
  if (data.missing.length) out.append(el('p','不可用：'+data.missing.join('、'),'error'));
  const models = data.summary?.models || {};
  const rows = Object.entries(structures).map(([id,structure])=>{
    const clean = models[id]?.test.clean;
    return [title(id),structure,pct(clean?.accuracy),pct(clean?.macro_f1)];
  });
  out.append(panel('干净语音 · 模型结构与分类表现',table(['模型','结构','Accuracy','Macro-F1'],rows)));
  const gallery = box('columns equal');
  for (const [name,url] of Object.entries(data.figures)) {
    const caption = figures[name.split('.')[0]];
    const image = el('img');
    image.src = url;
    image.alt = caption;
    image.tabIndex = 0;
    image.onclick = ()=>{
      $('dialog img').src = url;
      $('dialog img').alt = caption;
      $('dialog').showModal();
    };
    image.onkeydown = e=>{if(e.key==='Enter') image.click()};
    gallery.append(panel(caption,image));
  }
  out.append(gallery);
  const profile = data.model_profile;
  if (profile) {
    const rows = profile.models.map(m=>[title(m.model),m.params.toLocaleString(),number(m.flops/1e6,3),
      number(m.weight_mb,3),number(m.cpu_ms,3),number(m.gpu_ms,3)]);
    out.append(panel('复杂度与推理效率',el('p','FP32 · 单条前向 · '+profile.latency_repeats+' 次 · '+profile.gpu_device,'hint'),
      table(['模型','参数量','MFLOPs','权重 (MB)','CPU (ms)','GPU (ms)'],rows)));
  }
  const energy = Object.entries(data.energy).map(([id,e])=>[title(id),number(e?.duration_seconds),
    number(e?.average_power_w),number(e?.estimated_energy_kwh,7),number(e?.estimated_electricity_cost_cny,7),
    number(e?.estimated_carbon_kg_co2,7),e?.power_scope==='GPU board'?'GPU 板卡':e?.power_scope || '未测量']);
  out.append(panel('训练能耗',el('p','采样范围涵盖训练、验证和权重保存。电量、电费和排放按实测功耗换算。','hint'),
    table(['模型','耗时 (s)','平均功率 (W)','电量 (kWh)','电费 (元)','排放 (kg CO₂)','范围'],energy)));
}
function history(offset=0) {
  const params = new URLSearchParams(new FormData($('#history form')));
  for (const key of ['q','kind','model_id']) if (!params.get(key)) params.delete(key);
  $('#export').href = '/api/history/export?'+params;
  params.set('offset',offset);
  load('history?'+params,data=>{
    const rows = data.items.map(item=>{
      const query = 'id='+item.id+'&kind='+item.kind;
      const detail = button(item.filename,()=>load('history?'+query,result=>{
        render[item.kind](result);
        output().prepend(box('headline',button('返回列表',()=>history(offset)),
          link('导出此记录','/api/history/export?'+query)));
      }));
      const remove = button('删除',async()=>{
        if (!confirm('删除此记录及关联音频？')) return;
        remove.disabled = true;
        const token = revision;
        try {
          await request('history?'+query,{method:'DELETE'});
          if (token===revision) history(data.items.length===1 ? Math.max(0,offset-20) : offset);
        } catch (error) {
          if (token===revision) status(error.message,true);
          remove.disabled = false;
        }
      });
      const summary = {
        predict:labels[item.emotion]+' '+pct(item.confidence),
        noise:'SNR '+number(item.actual_snr_db,3)+' dB',
        batch:'成功 '+item.success_count+' / '+item.total,
        long:item.valid_window_count?'疑似 '+pct(item.flagged_ratio):'无有效语音窗口'
      };
      return [detail,new Date(item.created_at).toLocaleString('zh-CN'),kinds[item.kind],
        item.model_ids.map(title).join(' / '),summary[item.kind],remove];
    });
    const pager = box('headline',button('上一页',()=>history(offset-20)),
      '共 '+data.total+' 条 · 第 '+(offset/20+1)+' 页',button('下一页',()=>history(offset+20)));
    pager.firstChild.disabled = offset===0;
    pager.lastChild.disabled = offset+20>=data.total;
    output().replaceChildren(panel('历史记录',rows.length ? table(['文件名','时间','类型','模型','摘要','操作'],rows)
      : empty('暂无记录'),pager));
  });
}
const render = {predict:recognition,long:quality,batch:quality,noise};
function show(id) {
  output()?.replaceChildren();
  document.querySelectorAll('section').forEach(s=>s.hidden=s.id!==id);
  document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('active',b.dataset.page===id));
  $('h1').textContent = $('nav .active').textContent;
  clear();
  if (id==='experiments') load('experiments',experiments);
  if (id==='history') history();
  window.scrollTo(0,0);
}
function setMode(value) {
  mode = value;
  const file = $('#qc input[type=file]');
  file.value = '';
  file.multiple = mode==='batch';
  file.name = file.multiple?'files':'file';
  document.querySelectorAll('[data-mode]').forEach(b=>b.classList.toggle('active',b.dataset.mode===mode));
  clear();
}
function checkbox(group,name,value,label,checked,disabled=false) {
  const input = el('input');
  Object.assign(input,{type:'checkbox',name,value,checked,disabled});
  const row = el('label');
  row.append(input,label);
  $(group).append(row);
}
async function init() {
  for (const [key,value] of Object.entries(kinds)) $('#history select').add(new Option(value,key));
  for (const [key,value] of Object.entries(labels)) {
    checkbox('#labels','negative_labels',key,value,['Angry','Sad','Fearful'].includes(key));
  }
  document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>show(b.dataset.page));
  document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>setMode(b.dataset.mode));
  $('dialog button').onclick=()=>$('dialog').close();
  $('#history form').onsubmit=e=>{e.preventDefault();history()};
  for (const form of document.querySelectorAll('form:not(#history form)')) {
    form.oninput = clear;
    form.onsubmit = async e=>{
      e.preventDefault();
      const submit = form.querySelector('.primary');
      if (submit.disabled) return;
      const id = page().id==='qc'?mode:page().id;
      const path = {predict:'predict',long:'qc/long',batch:'qc/batch',noise:'noise/simulate'}[id];
      const body = new FormData(form);
      if (id==='noise'&&!body.has('model_ids')) return status('请勾选对比模型',true);
      if (page().id==='qc'&&!body.has('negative_labels')) return status('请选择筛查类别',true);
      clear();
      submit.disabled=true;
      await load(path,render[id],{method:'POST',body},'正在处理录音…');
      submit.disabled=false;
    };
  }
  show('predict');
  try {
    const models = await request('models');
    for (const m of models) {
      const id = m.model_id;
      names[id] = m.display_name;
      for (const select of document.querySelectorAll('select[name=model_id]')) {
        const option = new Option(m.display_name,id);
        if (!m.weight_exists && !select.closest('#history')) {
          option.disabled=true;
          option.textContent+='（缺少权重）';
        }
        select.add(option);
        if (id==='tf_msnet' && !option.disabled && !select.closest('#history')) select.value=id;
      }
      checkbox('#models','model_ids',id,m.display_name,m.weight_exists && ['base_cnn','tf_msnet','wav2vec2'].includes(id),!m.weight_exists);
    }
  } catch (error) {
    status(error.message,true);
  }
}
init();
