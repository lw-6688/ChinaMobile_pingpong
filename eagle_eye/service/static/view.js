'use strict';
const $ = id => document.getElementById(id);
const video = document.querySelector('video');
const viewer = Array.from(crypto.getRandomValues(new Uint8Array(8)), b => b.toString(16).padStart(2,'0')).join('');
let ended = false, pc, hls, attempt = 0, failures = 0, compat = false, feed;
let retry, watchdog, pollTimer, script, lastTime = -1, lastProgress = 0, playing = false;
let decodeSample, slowWindows = 0, autoCompat = false, preferRtc = false;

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
  ended = true; reset(); clearTimeout(pollTimer); clearInterval(decodeTimer);
  if (feed) feed.close();
  $('live').textContent = '未直播';
  $('time').textContent = '00:00';
  $('switch').hidden = true;
  $('hint').textContent = '';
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
window.addEventListener('online', () => { if (!ended && feed) connect(); });
window.addEventListener('pageshow', e => { if (e.persisted) location.reload(); });
if (location.pathname.startsWith('/v/')) poll();
else finish('请扫描管理台的本场观看码。');
