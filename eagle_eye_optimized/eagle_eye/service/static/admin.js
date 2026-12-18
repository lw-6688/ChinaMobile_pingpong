'use strict';
const $ = id => document.getElementById(id);
let snapshot, minutes = 30, busy = false, timer, link = '', online = false;
const states = {idle:'空闲', starting:'设备准备中', running:'进行中', stopping:'结束中'};
const slots = [...document.querySelectorAll('[data-min]')];

function notice(text) {
  $('notice').hidden = !text;
  $('notice').textContent = text;
}
function signedIn(yes) {
  $('login').hidden = yes;
  $('desk').hidden = $('logout').hidden = !yes;
  if (!yes) {
    clearTimeout(timer);
    snapshot = null;
    $('password').value = '';
    displayCode('');
  }
}
async function request(path, data) {
  const response = await fetch('/api/' + path, data ? {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)
  } : {});
  if (response.status === 401 && path !== 'login') { signedIn(false); return; }
  const result = await response.json();
  if (!response.ok) throw Error(result.message);
  return result;
}
function displayCode(url) {
  if (url === link) return;
  link = url;
  $('scan').hidden = !url;
  $('waiting').hidden = !!url;
  $('watch').href = url;
  const canvas = $('qr');
  canvas.width = 0;
  if (!url) return;
  const qr = qrcode(0, 'M');
  qr.addData(url); qr.make();
  const size = qr.getModuleCount();
  canvas.width = canvas.height = (size + 8) * 8;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#fff'; ctx.fillRect(0,0,canvas.width,canvas.height);
  ctx.fillStyle = '#101514';
  for(let i = 0; i < size; i++) for(let j = 0; j < size; j++)
    if(qr.isDark(i,j)) ctx.fillRect((j+4)*8,(i+4)*8,8,8);
}
function formatBytes(bytes) {
  const value = Number(bytes) || 0;
  if (value >= 1024 * 1024 * 1024) return (value / 1024 / 1024 / 1024).toFixed(2) + ' GB';
  if (value >= 1024 * 1024) return (value / 1024 / 1024).toFixed(1) + ' MB';
  if (value >= 1024) return (value / 1024).toFixed(1) + ' KB';
  return value + ' B';
}
function buttons() {
  if (!snapshot) return;
  const s = snapshot, running = s.state === 'running';
  const rec = s.recording || {files: [], bytes: 0};
  const up = s.upload || {};
  const files = rec.files || [];
  const uploading = up.status === 'uploading';
  const cloudConfigured = !!(s.cloud && s.cloud.configured);
  const recordingActive = !!rec.active;
  $('record').hidden = !['starting', 'running'].includes(s.state);
  $('record').textContent = recordingActive ? '停止录像' : '开始录像';
  $('record').disabled = busy || !online || s.state !== 'running';
  $('record').classList.toggle('active', recordingActive);
  $('upload').hidden = !s.session_id;
  $('upload').textContent = uploading ? '上传中 ' + (up.percent || 0) + '%' : '上传云端';
  $('upload').disabled = busy || !online || uploading || recordingActive ||
    !files.length || !cloudConfigured;
  const pick=$('clip');
  pick.hidden=files.length<2;
  const names=JSON.stringify(files.map(f=>f.name));
  if(pick.dataset.names!==names){
    const old=pick.value;
    pick.replaceChildren(...files.map((f,i)=>new Option((i+1)+' / '+files.length+'　'+f.name,f.name)));
    if(files.some(f=>f.name===old)) pick.value=old;
    pick.dataset.names=names;
  }
  const notes = [];
  if(files.length>1)notes.push('每次只上传选中片段，不附整场分析');
  if(recordingActive && rec.phase==='stalled')notes.push('警告：超过 12 秒未发现录像增长，请检查存储');
  else if(recordingActive && rec.phase==='pending')notes.push('等待录像文件写入');
  else
  if (recordingActive) notes.push('录像中：' + files.length + ' 个文件 · ' + formatBytes(rec.bytes));
  else if (files.length) notes.push('本地录像：' + files.length + ' 个文件 · ' + formatBytes(rec.bytes));
  if (!cloudConfigured) notes.push('云端上传未配置');
  if (uploading) notes.push(up.message || ('正在上传 ' + (up.percent || 0) + '%'));
  else if (up.status === 'done') notes.push(up.message || '已上传');
  else if (up.status === 'error') notes.push('上传失败：' + (up.error || '未知错误'));
  if (rec.error) notes.push('录像错误：' + rec.error);
  $('tool-note').hidden = !notes.length;
  $('tool-note').textContent = notes.join(' · ');
  const limit = s.max_minutes - (running ? s.minutes : 0);
  $('stop').hidden = !['running','starting'].includes(s.state);
  $('stop').disabled = busy || !online;
  $('stop').textContent = running ? '结束本场' : '取消开场';
  $('duration').hidden = $('go').hidden = !['running','idle'].includes(s.state);
  $('pick').textContent = running ? '选择续时时长 · 本场累计 ' + s.minutes + ' 分钟' : '选择使用时长';
  if (minutes > limit) minutes = 15;
  slots.forEach(b => {
    b.disabled = busy || Number(b.dataset.min) > limit;
    b.classList.toggle('selected', +b.dataset.min === minutes);
  });
  $('go').textContent = limit < minutes ? '已达时长上限' : (running ? '续时 ' : '开场 ') + minutes + ' 分钟';
  $('go').disabled = busy || !online || limit < minutes;
  if (s.state === 'idle' && !s.power_available) {
    $('go').textContent = '等待高性能服务';
    $('go').disabled = true;
  }
  $('hotspot').disabled = busy || !online || ['starting', 'running'].includes(s.state);
}
function render(s) {
  snapshot = s;
  signedIn(true);
  $('state').textContent = states[s.state];
  const total = s.remaining_s;
  $('clock').textContent = [Math.floor(total / 60), total % 60].map(n => String(n).padStart(2,'0')).join(':');
  $('sid').textContent = s.state === 'idle' ? '' : s.session_id;
  $('events').textContent = s.state === 'idle' ? 0 : s.events;
  $('viewers').textContent = s.viewers;
  const url = new URL(s.watch_path || '/', location.origin);
  if (s.wifi_ip) url.hostname = s.wifi_ip;
  displayCode(s.watch_path ? url.href : '');
  const h = s.health, stream = h.stream || {}, sensors = s.sensors;
  const metric = (v, unit = '') => v == null ? '—' : v + unit;
  const status = (ok, label) => s.state === 'idle' ? '待机' : ok ? label : '未就绪';
  const profile = s.cpu_khz ? 'MAXN · CPU ' + (s.cpu_khz / 1000000).toFixed(2) + ' GHz' : 'MAXN · 全速';
  $('mode').textContent = s.maxn ? profile : s.power_available ? '开场启用 ' + profile : 'MAXN 服务未就绪';
  const steady = h.window_s >= 5;
  const details = [
    ['相机采集 · 1 秒', metric(h.capture_fps, ' FPS')], ['相机采集 · 5 秒', metric(steady ? h.capture_fps_5s : null, ' FPS')],
    ['推理 · 1 秒', metric(h.fps, ' FPS')], ['推理 · 5 秒', metric(steady ? h.fps_5s : null, ' FPS')],
    ['当前积压 / 帧',metric(h.backlog)], ['峰值积压 / 帧',metric(h.peak_backlog)],
    ['本场采集缺口',metric(h.gaps, ' 次')], ['最大采集间隔',metric(h.max_interval_ms, ' ms')],
    ['CPU 温度',metric(sensors.cpu,' °C')], ['GPU 温度',metric(sensors.gpu,' °C')],
    ['风扇转速',metric(sensors.fan_rpm,' RPM')], ['本场瞬时过流 · OC3',metric(h.oc3, ' 次')],
    ['相机采集', status(h.camera,'采集中')], ['已采集帧',metric(h.captured)],
    ['视频推流',status(h.media,'在线')], ['编码丢帧',metric(stream.dropped)],
    ['已编码帧',metric(stream.written)], ['延迟标记',metric(stream.late)],
    ['整机功耗',metric(sensors.watts,' W')], ['最长标记偏差',metric(stream.max_late_frames, ' 帧')]
  ];
  $('metrics').replaceChildren(...details.map(([label,value]) => {
    const el = document.createElement('div'), b = document.createElement('b');
    el.textContent = label; b.textContent = value; el.append(b); return el;
  }));
  $('note').textContent = s.state === 'idle' && !s.power_available
    ? '请在板端安装或启动 eagle-power，确认高性能模式后才能开场。'
    : s.error || (s.state === 'starting' ? '正在准备相机、模型和直播，画面就绪后开始计时。'
    : s.state === 'idle' ? s.reason : !h.media ? '直播未就绪，正在检查设备。'
    : s.event_errors ? '发现异常落点记录，请检查本场日志。'
    : h.new_gaps > 0 ? '最近一秒出现采集缺口，请检查相机连接、积压帧数和功耗。'
    : steady && h.fps_5s < 28 ? '近 5 秒推理低于 28 FPS，请检查设备负载。'
    : '结束本场后，观看码自动失效。');
  buttons();
}
let generation = 0;
async function poll() {
  clearTimeout(timer);
  const id = ++generation;
  try {
    const s = await request('status');
    if (!s || id !== generation) return;
    if (!online) notice('');
    online = true;
    render(s);
  } catch {
    if (id !== generation) return;
    online = false; buttons(); displayCode('');
    notice('暂时无法连接球桌，正在重试…');
  }
  timer = setTimeout(poll, 1000);
}
async function action(path, data = {}) {
  if (busy) return;
  busy = true; generation++; clearTimeout(timer);
  notice(''); buttons();
  try {
    await request(path, data);
    if (path === 'login') $('password').value = '';
    if (path === 'logout') signedIn(false);
  } catch (e) { notice(e.message || '操作失败，请重试'); }
  finally {
    busy = false;
    if (path !== 'logout' || snapshot) poll();
  }
}
slots.forEach(b => b.onclick = () => { minutes = +b.dataset.min; buttons(); });
$('login').onsubmit = e => { e.preventDefault(); action('login',{password:$('password').value}); };
$('logout').onclick = () => action('logout');
$('go').onclick = () => action('session/' + (snapshot.state === 'running' ? 'extend' : 'start'),
                               {minutes, session_id:snapshot.session_id});
$('stop').onclick = () => {
  const session_id = snapshot.session_id;
  if (confirm('确认结束本场并停用观看码？')) action('session/stop',{session_id});
};
$('record').onclick = () => {
  if (!snapshot) return;
  const active = !!(snapshot.recording && snapshot.recording.active);
  action(active ? 'recording/stop' : 'recording/start', {session_id: snapshot.session_id});
};
$('upload').onclick = () => {
  if (!snapshot) return;
  if(confirm('确认上传 '+$('clip').value+' 到已配置的云端？')) action('upload', {session_id: snapshot.session_id, filename:$('clip').value});
};
$('hotspot').onclick = () => {
  if (confirm('确认切换到配网热点？当前直播与观看会中断，之后请连接 OrinNX 热点并打开 http://10.42.0.1/ 。')) action('network/hotspot');
};
poll();
