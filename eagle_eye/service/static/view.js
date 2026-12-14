'use strict';
const $ = id => document.getElementById(id);
const video = document.querySelector('video');
const viewer = Array.from(crypto.getRandomValues(new Uint8Array(8)), b => b.toString(16).padStart(2,'0')).join('');
let ended = false, pc, hls, attempt = 0, failures = 0, compat = false, feed;
let retry, watchdog, pollTimer, script, lastTime = -1, lastProgress = 0, playing = false;
let decodeSample, slowWindows = 0, autoCompat = false, preferRtc = false;
let analysisTimer, analysisState = null, courtBitmap = null, courtTs = 0, courtLoading = false;
let lastStatsHtml = '', lastPlayersHtml = '';

function message(text) {
  $('message').hidden = !text;
  $('message').textContent = text;
}
function reset() {
  ++attempt;
  clearTimeout(retry); clearTimeout(watchdog);
  if (pc) { pc.onconnectionstatechange = null; pc.ontrack = null; pc.close(); pc = null; }
  if (hls) { hls.destroy(); hls = null; }
  video.pause(); video.srcObject = null; video.removeAttribute('src'); video.load();
  $('play').hidden = true;
  playing = false;
  decodeSample = null; slowWindows = 0;
}
function finish(text) {
  ended = true; reset(); clearTimeout(pollTimer); clearTimeout(analysisTimer); clearInterval(decodeTimer);
  if (feed) feed.close();
  $('live').textContent = '未直播';
  $('time').textContent = '00:00';
  $('switch').hidden = true;
  $('hint').textContent = '';
  $('analysis-state').textContent = '本场已结束';
  message(text);
}
function again(id) {
  if (ended || id !== attempt) return;
  reset();
  if (++failures >= 3) compat = true;
  $('live').textContent = '重连中';
  message('正在重新连接直播…');
  retry = setTimeout(connect, Math.min(5000,1000*failures));
}
async function play(id) {
  try { await video.play(); }
  catch(e) {
    if (id !== attempt) return;
    if (e.name === 'NotAllowedError') {
      clearTimeout(watchdog); message(''); $('play').hidden = false;
    } else if (e.name !== 'AbortError') again(id);
  }
}
$('play').onclick = () => play(attempt);
video.onplaying = () => {
  if (ended) return;
  clearTimeout(watchdog); $('play').hidden = true;
  message(''); playing = true; failures = 0;
  lastProgress = Date.now();
  $('live').textContent = compat ? '兼容直播' : '实时直播';
};
video.onerror = () => { if (video.getAttribute('src') || video.srcObject) again(attempt); };
function loadHls() {
  if (window.Hls) return Promise.resolve();
  if (!script) script = new Promise((resolve,reject) => {
    const el = document.createElement('script');
    el.src = '/hls.js'; el.onload = resolve;
    el.onerror = () => { script = null; reject(Error()); };
    document.head.append(el);
  });
  return script;
}
async function connect() {
  if (ended) return;
  reset();
  const id = attempt;
  $('switch').hidden = false;
  $('switch').textContent = compat ? '低延迟模式' : '兼容模式';
  $('hint').textContent = compat ? (autoCompat ? '低延迟直播持续卡顿，已切换至兼容模式，播放会稍有延迟。' :
    '兼容模式会增加播放延迟。') : '画面中亮黄色圆环标记本场落点。';
  message(compat ? '正在载入兼容直播…' : '正在连接本场直播…');
  watchdog = setTimeout(() => again(id), compat ? 18000 : 9500);
  try {
    if (compat) {
      if (video.canPlayType('application/vnd.apple.mpegurl')) {
        video.src = 'index.m3u8'; play(id);
      } else {
        await loadHls();
        if (id !== attempt) return;
        if (!Hls.isSupported()) {
          if (autoCompat) { $('switch').click(); return; }
          clearTimeout(watchdog); message('此浏览器不支持兼容模式，请切换低延迟模式。'); return;
        }
        hls = new Hls({liveSyncDurationCount:2,maxBufferLength:8});
        hls.on(Hls.Events.ERROR, (_,data) => { if(data.fatal) again(id); });
        hls.on(Hls.Events.MANIFEST_PARSED, () => { if(id === attempt) play(id); });
        hls.loadSource(new URL('index.m3u8',location.href).href);
        hls.attachMedia(video);
      }
      return;
    }
    const peer = pc = new RTCPeerConnection();
    peer.addTransceiver('video', {direction:'recvonly'});
    peer.ontrack = e => {
      if (id !== attempt) return;
      video.srcObject = e.streams[0] || new MediaStream([e.track]);
      play(id);
    };
    peer.onconnectionstatechange = () => {
      if (['failed','disconnected'].includes(peer.connectionState)) again(id);
    };
    await peer.setLocalDescription(await peer.createOffer());
    if (peer.iceGatheringState !== 'complete') await new Promise(resolve => {
      const timer = setTimeout(resolve,1400);
      peer.onicegatheringstatechange = () => {
        if (peer.iceGatheringState === 'complete') { clearTimeout(timer); resolve(); }
      };
    });
    if (id !== attempt) return;
    const res = await fetch('whep',{method:'POST',headers:{'Content-Type':'application/sdp'},body:peer.localDescription.sdp});
    if (!res.ok) throw Error();
    if (id === attempt) await peer.setRemoteDescription({type:'answer',sdp:await res.text()});
  } catch { again(id); }
}
$('switch').onclick = () => {
  failures = 0; preferRtc = compat; compat = !compat; autoCompat = false; connect();
};
// WebRTC time may keep advancing while the peer decodes almost no frames.
// Require two consecutive slow intervals, and respect a manual switch back.
async function checkDecode() {
  const peer = pc;
  if (ended || !peer || !playing || compat || preferRtc || document.hidden || video.paused) {
    decodeSample = null; slowWindows = 0; return;
  }
  try {
    const report = await peer.getStats();
    if (peer !== pc || ended || document.hidden) return;
    for (const stat of report.values()) {
      if (stat.type !== 'inbound-rtp' || !Number.isFinite(stat.framesDecoded)) continue;
      const last = decodeSample;
      decodeSample = stat;
      if (!last || last.id !== stat.id || stat.framesDecoded < last.framesDecoded ||
          stat.timestamp <= last.timestamp || stat.timestamp - last.timestamp > 8000) {
        slowWindows = 0; return;
      }
      const fps = (stat.framesDecoded - last.framesDecoded) * 1000 / (stat.timestamp - last.timestamp);
      slowWindows = fps < 12 ? slowWindows + 1 : 0;
      if (slowWindows >= 2) {
        autoCompat = compat = true;
        failures = 0;
        connect();
      }
      return;
    }
  } catch { /* Some embedded browsers do not implement WebRTC statistics. */ }
}
const decodeTimer = setInterval(checkDecode, 5000);
async function poll() {
  if (ended) return;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(),4000);
  try {
    const res = await fetch('status?viewer=' + viewer,{signal:controller.signal});
    if (res.status === 410) { finish('本场已结束，请扫描新场次的观看码。'); return; }
    if (!res.ok) throw Error();
    const state = await res.json();
    const sec = state.remaining_s;
    $('time').textContent = [Math.floor(sec/60),sec%60].map(n=>String(n).padStart(2,'0')).join(':');
    $('count').textContent = state.events;
    if (!feed) {
      connect();
      feed = new EventSource('events');
      feed.onmessage = e => {
        const item = JSON.parse(e.data);
        $('count').textContent = Math.max(+$('count').textContent, item.total);
      };
    }
    if (playing) {
      $('live').textContent = compat ? '兼容直播' : '实时直播';
      if (video.currentTime !== lastTime) { lastTime = video.currentTime; lastProgress = Date.now(); }
      else if (!document.hidden && Date.now() - lastProgress > 5500) again(attempt);
    }
  } catch { $('live').textContent = '网络中断'; }
  finally {
    clearTimeout(timeout);
    if (!ended) pollTimer = setTimeout(poll,1500);
  }
}
const COURT_W = 960, COURT_H = 578, COURT_PAD = 50;
const TABLE_W = COURT_W - COURT_PAD * 2, TABLE_H = TABLE_W * 1.525 / 2.74;
const TABLE_Y = (COURT_H - TABLE_H) / 2;
const SIDE_COLORS = {left:'#7dd3fc', right:'#fca5a5'};

function courtPoint(u, v) {
  return [COURT_PAD + u * TABLE_W, TABLE_Y + v * TABLE_H];
}
function loadBlobImage(blob) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob), img = new Image();
    img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
    img.onerror = () => { URL.revokeObjectURL(url); reject(Error()); };
    img.src = url;
  });
}
async function refreshTopdown(state) {
  const top = state.topdown;
  if (!top || !top.available || top.ts === courtTs || courtLoading) return;
  const ts = top.ts;
  courtLoading = true;
  try {
    const res = await fetch('topdown.jpg?ts=' + ts, {cache:'no-store'});
    if (!res.ok) return;
    const blob = await res.blob();
    const image = window.createImageBitmap ? await createImageBitmap(blob) : await loadBlobImage(blob);
    courtBitmap = image; courtTs = ts;
    if (analysisState) drawCourt(analysisState);
  } catch { /* keep the schematic table while the image is unavailable */ }
  finally { courtLoading = false; }
}
function drawCourt(state) {
  const canvas = $('court');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, COURT_W, COURT_H);
  ctx.fillStyle = '#0a100f';
  ctx.fillRect(0, 0, COURT_W, COURT_H);
  ctx.save();
  ctx.beginPath();
  ctx.rect(COURT_PAD, TABLE_Y, TABLE_W, TABLE_H);
  ctx.clip();
  if (courtBitmap) ctx.drawImage(courtBitmap, COURT_PAD, TABLE_Y, TABLE_W, TABLE_H);
  else {
    const fill = ctx.createLinearGradient(0, TABLE_Y, 0, TABLE_Y + TABLE_H);
    fill.addColorStop(0, '#1d4a3f'); fill.addColorStop(1, '#16382f');
    ctx.fillStyle = fill; ctx.fillRect(COURT_PAD, TABLE_Y, TABLE_W, TABLE_H);
  }
  const zones = state.stats && state.stats.zones || [];
  const maxZone = Math.max(1, ...zones.map(zone => zone.count));
  for (const zone of zones) {
    if (!zone.count || !zone.side) continue;
    const depths = {short:[0, 1 / 3], mid:[1 / 3, 2 / 3], deep:[2 / 3, 1]};
    const laterals = {left:[0, 1 / 3], center:[1 / 3, 2 / 3], right:[2 / 3, 1]};
    const [d0, d1] = depths[zone.depth], [l0, l1] = laterals[zone.lateral];
    const u0 = zone.side === 'left' ? 0.5 - d1 / 2 : 0.5 + d0 / 2;
    const u1 = zone.side === 'left' ? 0.5 - d0 / 2 : 0.5 + d1 / 2;
    const [x0, y0] = courtPoint(u0, l0), [x1, y1] = courtPoint(u1, l1);
    ctx.fillStyle = 'rgba(204,246,91,' + (0.06 + 0.22 * zone.count / maxZone).toFixed(3) + ')';
    ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
  }
  ctx.strokeStyle = 'rgba(255,255,255,.22)'; ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(...courtPoint(0, 0.5)); ctx.lineTo(...courtPoint(1, 0.5)); ctx.stroke();
  ctx.restore();
  ctx.strokeStyle = '#d9e7d6'; ctx.lineWidth = 3;
  ctx.strokeRect(COURT_PAD, TABLE_Y, TABLE_W, TABLE_H);
  ctx.fillStyle = 'rgba(242,246,239,.86)';
  ctx.fillRect(courtPoint(0.5, 0)[0] - 3, TABLE_Y - 6, 6, TABLE_H + 12);
  ctx.strokeStyle = 'rgba(16,21,20,.55)'; ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(...courtPoint(0.5, 0)); ctx.lineTo(...courtPoint(0.5, 1)); ctx.stroke();

  const trail = (state.track || []).filter(point => point[4] != null && point[5] != null);
  for (let i = 1; i < trail.length; i++) {
    const a = trail[i - 1], b = trail[i];
    if (b[0] - a[0] > 8) continue;
    const fade = i / trail.length;
    ctx.strokeStyle = 'rgba(' + Math.round(120 + 80 * fade) + ',246,' + Math.round(150 + 60 * fade) + ',' + (0.25 + 0.7 * fade).toFixed(2) + ')';
    ctx.lineWidth = 1.5 + 2 * fade;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(...courtPoint(a[4], a[5]));
    ctx.lineTo(...courtPoint(b[4], b[5]));
    ctx.stroke();
  }
  if (trail.length) {
    const last = trail[trail.length - 1];
    const [bx, by] = courtPoint(last[4], last[5]);
    ctx.fillStyle = '#0c1a14'; ctx.beginPath(); ctx.arc(bx, by, 9, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#9df5c7'; ctx.beginPath(); ctx.arc(bx, by, 5.5, 0, Math.PI * 2); ctx.fill();
  }
  const landings = (state.landings || []).filter(item => item.u != null && item.v != null);
  landings.forEach((item, index) => {
    const [x, y] = courtPoint(item.u, item.v);
    const recent = index >= landings.length - 10;
    ctx.globalAlpha = recent ? 1 : 0.62;
    ctx.fillStyle = SIDE_COLORS[item.side] || '#f5d565';
    ctx.beginPath(); ctx.arc(x, y, recent ? 6 : 3.5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = 'rgba(10,16,15,.9)'; ctx.lineWidth = 1.5; ctx.stroke();
  });
  ctx.globalAlpha = 1;
  for (const hit of (state.hits || []).slice(-24)) {
    if (hit.u == null || hit.v == null) continue;
    const [x, y] = courtPoint(hit.u, hit.v);
    ctx.strokeStyle = SIDE_COLORS[hit.side] || '#fff'; ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(x - 5, y - 5); ctx.lineTo(x + 5, y + 5);
    ctx.moveTo(x + 5, y - 5); ctx.lineTo(x - 5, y + 5);
    ctx.stroke();
  }
  const names = {left:'左', right:'右'};
  for (const side of ['left', 'right']) {
    const player = state.players && state.players[side];
    if (!player || !player.pos) continue;
    const x = Math.min(COURT_W - 22, Math.max(22, COURT_PAD + player.pos[0] * TABLE_W));
    const y = Math.min(COURT_H - 22, Math.max(22, TABLE_Y + player.pos[1] * TABLE_H));
    ctx.globalAlpha = player.present ? 1 : 0.45;
    ctx.fillStyle = SIDE_COLORS[side];
    ctx.beginPath(); ctx.arc(x, y, 21, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#101514'; ctx.lineWidth = 4; ctx.stroke();
    ctx.fillStyle = '#101514'; ctx.font = 'bold 20px sans-serif';
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(names[side], x, y + 1);
  }
  ctx.globalAlpha = 1;
  ctx.fillStyle = 'rgba(242,246,239,.55)'; ctx.font = '16px sans-serif';
  ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
  ctx.fillText('左半台', COURT_PAD + 10, TABLE_Y + TABLE_H - 10);
  ctx.textAlign = 'right';
  ctx.fillText('右半台', COURT_PAD + TABLE_W - 10, TABLE_Y + TABLE_H - 10);
}
function statCard(label, value) {
  return `<div><small>${label}</small><b>${value}</b></div>`;
}
function renderAnalysis(state) {
  $('analysis').hidden = false;
  const stats = state.stats || {};
  const players = state.players || {};
  const table = state.table || {};
  $('analysis-state').textContent = !table.ready ? '等待识别球台' :
    (stats.pose_samples ? '实时俯视 · 轨迹 / 落点 / 姿态' : '实时俯视 · 轨迹 / 落点');
  const number = (value, unit = '', digits = 1) =>
    value == null ? '—' : (Number.isInteger(value) ? value : (+value).toFixed(digits)) + unit;
  const statsHtml = [
    statCard('回合', stats.rallies ?? 0),
    statCard('平均落点/回合', number(stats.avg_landings, '', 2)),
    statCard('最长回合', stats.max_landings ?? 0),
    statCard('最高球速 · 估算', number(stats.max_speed_mps, ' m/s')),
    statCard('左半台落点', stats.landings_left ?? 0),
    statCard('右半台落点', stats.landings_right ?? 0),
    statCard('击球 · 左 / 右', `${stats.hits_left ?? 0} / ${stats.hits_right ?? 0}`),
    statCard('当前球速 · 估算', number(stats.speed_mps, ' m/s')),
  ].join('');
  if (statsHtml !== lastStatsHtml) {
    $('analysis-stats').innerHTML = statsHtml;
    lastStatsHtml = statsHtml;
  }
  const names = {left:'左方', right:'右方'};
  const playersHtml = ['left', 'right'].map(side => {
    const player = players[side] || {};
    const average = player.average || {}, movement = player.movement || {};
    return `<div class="player ${side}">
      <div class="player-head"><b>${names[side]}</b><span>${player.present ? '跟踪中' : '未检测'}</span></div>
      <div class="player-grid">
        <div><small>移动距离</small><strong>${number(movement.distance_m, ' m')}</strong></div>
        <div><small>平均移速</small><strong>${number(movement.speed_mps, ' m/s')}</strong></div>
        <div><small>击球</small><strong>${player.hits ?? 0} 次</strong></div>
        <div><small>反应</small><strong>${number(player.reaction_ms, ' ms', 0)}</strong></div>
        <div><small>站距</small><strong>${number(average.stance, ' ×肩', 2)}</strong></div>
        <div><small>屈膝</small><strong>${number(average.crouch, ' ×肩', 2)}</strong></div>
        <div><small>侧倾</small><strong>${number(average.lean, ' ×肩', 2)}</strong></div>
        <div><small>覆盖</small><strong>${number(movement.span_u_m, ' m')}</strong></div>
      </div></div>`;
  }).join('');
  if (playersHtml !== lastPlayersHtml) {
    $('players').innerHTML = playersHtml;
    lastPlayersHtml = playersHtml;
  }
  drawCourt(state);
}
async function pollAnalysis() {
  if (ended) return;
  if (document.hidden) {
    analysisTimer = setTimeout(pollAnalysis, 1500);
    return;
  }
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 4000);
  try {
    const res = await fetch('analysis', {signal:controller.signal});
    if (res.status === 410) { finish('本场已结束，请扫描新场次的观看码。'); return; }
    if (!res.ok) throw Error();
    const state = await res.json();
    analysisState = state;
    renderAnalysis(state);
    refreshTopdown(state);
  } catch { /* keep the last frame; the status poll handles connectivity */ }
  finally {
    clearTimeout(timeout);
    if (!ended) analysisTimer = setTimeout(pollAnalysis, 350);
  }
}
window.addEventListener('online', () => { if (!ended && feed) connect(); });
window.addEventListener('pageshow', e => { if (e.persisted) location.reload(); });
if (location.pathname.startsWith('/v/')) {
  poll();
  pollAnalysis();
} else finish('请扫描管理台的本场观看码。');
