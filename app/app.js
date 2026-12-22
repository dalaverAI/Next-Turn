import { analyse, MAX_SCORE } from './analysis.js';

// The body tracker (MediaPipe Pose) runs on the phone. Its code and model load
// once from these addresses and are then cached for offline use by sw.js.
const MP_VERSION = '1.5.0';
const MP_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task';

const $ = (id) => document.getElementById(id);
const show = (id) => {
  document.querySelectorAll('.screen').forEach((s) => s.classList.toggle('active', s.id === id));
  window.scrollTo(0, 0);
};

// Lines drawn between body points (MediaPipe Pose numbering).
const BONES = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], // shoulders, arms
  [11, 23], [12, 24], [23, 24], // torso
  [23, 25], [25, 27], [27, 31], [24, 26], [26, 28], [28, 32], // legs, feet
];
const JOINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32];

let landmarker = null;
async function getLandmarker() {
  if (landmarker) return landmarker;
  const { FilesetResolver, PoseLandmarker } = await import(`${MP_BASE}/vision_bundle.mjs`);
  const fileset = await FilesetResolver.forVisionTasks(`${MP_BASE}/wasm`);
  const opts = (delegate) => ({
    baseOptions: { modelAssetPath: MODEL_URL, delegate },
    runningMode: 'VIDEO',
    numPoses: 1,
    minPoseDetectionConfidence: 0.4,
    minPosePresenceConfidence: 0.4,
    minTrackingConfidence: 0.4,
  });
  try {
    landmarker = await PoseLandmarker.createFromOptions(fileset, opts('GPU'));
  } catch (e) {
    console.warn('GPU not available, using CPU', e);
    landmarker = await PoseLandmarker.createFromOptions(fileset, opts('CPU'));
  }
  return landmarker;
}

// ---------- drawing ----------
function drawPose(canvas, video, lm) {
  const w = video.videoWidth, h = video.videoHeight;
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  if (!lm) return;
  // The canvas fills the stage; match the video's letterboxing (object-fit: contain).
  const box = video.getBoundingClientRect();
  const scale = Math.min(box.width / w, box.height / h);
  const offX = (box.width - w * scale) / 2, offY = (box.height - h * scale) / 2;
  canvas.style.left = `${offX}px`; canvas.style.top = `${offY}px`;
  canvas.style.width = `${w * scale}px`; canvas.style.height = `${h * scale}px`;

  const size = Math.max(2, Math.round(Math.min(w, h) / 180));
  const vis = (i) => (lm[i].visibility ?? 1) > 0.4;
  ctx.lineWidth = size * 1.6;
  ctx.lineCap = 'round';
  ctx.strokeStyle = '#38e07b';
  for (const [a, b] of BONES) {
    if (!vis(a) || !vis(b)) continue;
    ctx.beginPath();
    ctx.moveTo(lm[a].x * w, lm[a].y * h);
    ctx.lineTo(lm[b].x * w, lm[b].y * h);
    ctx.stroke();
  }
  ctx.fillStyle = '#fff';
  for (const i of JOINTS) {
    if (!vis(i)) continue;
    ctx.beginPath();
    ctx.arc(lm[i].x * w, lm[i].y * h, size * 1.8, 0, Math.PI * 2);
    ctx.fill();
  }
}

// Light smoothing so the skeleton does not shake between frames.
function smoothFrames(frames) {
  const out = [];
  let prev = null;
  for (const f of frames) {
    if (!f.lm) { out.push(f); prev = null; continue; }
    const lm = prev
      ? f.lm.map((p, i) => ({ ...p, x: prev[i].x * 0.5 + p.x * 0.5, y: prev[i].y * 0.5 + p.y * 0.5 }))
      : f.lm;
    out.push({ t: f.t, lm });
    prev = lm;
  }
  return out;
}

// ---------- video helpers ----------
function loadVideo(video, src) {
  return new Promise((resolve, reject) => {
    video.onerror = () => reject(new Error('This video format could not be opened on this phone.'));
    video.onloadedmetadata = async () => {
      // Videos recorded in the browser often report an unknown length until we seek to the end.
      if (!Number.isFinite(video.duration)) {
        await new Promise((r) => { video.ondurationchange = r; video.currentTime = 1e9; });
        video.currentTime = 0;
      }
      resolve();
    };
    video.src = src;
    video.load();
  });
}

const onFrame = (video, cb) => {
  if ('requestVideoFrameCallback' in video) {
    const loop = (_, meta) => { cb(meta.mediaTime); if (!video.paused && !video.ended) video.requestVideoFrameCallback(loop); };
    video.requestVideoFrameCallback(loop);
  } else {
    const loop = () => { cb(video.currentTime); if (!video.paused && !video.ended) requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  }
};

// ---------- analysis ----------
async function analyseVideo(src) {
  show('analysing');
  const video = $('an-video'), canvas = $('an-canvas'), status = $('an-status'), bar = $('progress-bar');
  bar.style.width = '0%';
  status.textContent = 'Loading the body tracker… (first time can take a moment)';
  try {
    const [lmk] = await Promise.all([getLandmarker(), loadVideo(video, src)]);
    status.textContent = 'Tracking the skier…';
    const frames = [];
    let lastTs = -1;
    // Play at half speed so slower phones still see enough frames.
    video.playbackRate = 0.5;
    await new Promise((resolve, reject) => {
      video.onended = resolve;
      onFrame(video, (t) => {
        const ts = Math.round(t * 1000);
        if (ts <= lastTs) return;
        lastTs = ts;
        const res = lmk.detectForVideo(video, performance.now());
        const lm = res.landmarks?.[0] || null;
        frames.push({ t, lm });
        drawPose(canvas, video, lm);
        bar.style.width = `${Math.min(100, (t / video.duration) * 100)}%`;
      });
      video.play().catch(reject);
    });
    bar.style.width = '100%';
    const result = analyse(frames, video.videoWidth, video.videoHeight);
    showResults(src, smoothFrames(frames), result);
  } catch (e) {
    console.error(e);
    status.textContent = `Something went wrong: ${e.message || e}`;
    setTimeout(() => show('home'), 4000);
  }
}

function showResults(src, frames, r) {
  show('results');
  const video = $('res-video'), canvas = $('res-canvas'), body = $('res-body');
  body.replaceChildren();

  if (!r.ok) {
    const card = el('div', 'tip');
    card.append(el('h3', '', 'Could not read the skier'), el('p', '', r.message));
    body.append(card);
  } else {
    const pct = r.score;
    const color = pct >= 70 ? 'var(--good)' : pct >= 45 ? 'var(--mid)' : 'var(--bad)';
    const card = el('div', 'score-card');
    const ring = el('div', 'score-ring');
    ring.style.setProperty('--p', String((pct / MAX_SCORE) * 100));
    ring.style.setProperty('--c', color);
    ring.append(el('span', '', `${pct}%`));
    const txt = el('div', 'score-text');
    const verdict = pct >= 70 ? 'Solid skiing' : pct >= 45 ? 'Good base, room to grow' : 'Lots to work on';
    txt.append(el('h2', '', verdict), el('p', '', `Approximate technique score, 0 to ${MAX_SCORE}%. Based on body position only.`));
    card.append(ring, txt);
    body.append(card, el('h3', '', '3 things to improve'));
    r.tips.forEach((t, i) => {
      const tip = el('div', 'tip');
      const ex = el('p', 'ex');
      ex.append(el('b', '', 'Exercise: '), document.createTextNode(t.exercise));
      tip.append(el('h3', '', `${i + 1}. ${t.name}`), el('p', '', t.tip), ex);
      body.append(tip);
    });
    body.append(el('p', 'note', `Skier visible in ${Math.round(r.seenPct * 100)}% of frames. This is an early version and the score has not been checked by an instructor yet.`));
  }

  loadVideo(video, src).then(() => {
    video.playbackRate = 1;
    const draw = () => {
      const t = video.currentTime;
      let best = null, bestD = Infinity;
      for (const f of frames) { const d = Math.abs(f.t - t); if (d < bestD) { bestD = d; best = f; } }
      drawPose(canvas, video, best && bestD < 0.25 ? best.lm : null);
    };
    video.onplay = () => onFrame(video, draw);
    video.onseeked = draw;
    video.play().catch(() => draw());
  });
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

// ---------- camera ----------
let stream = null, recorder = null, chunks = [], recTimer = null;

async function openCamera() {
  show('camera');
  $('cam-error').hidden = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    $('cam-video').srcObject = stream;
  } catch (e) {
    const err = $('cam-error');
    err.hidden = false;
    err.textContent = e.name === 'NotAllowedError'
      ? 'Camera access was blocked. Allow the camera for this site in your browser settings, or go back and upload a video instead.'
      : `The camera could not be opened (${e.message || e.name}). You can go back and upload a video instead.`;
  }
}

function closeCamera() {
  if (recorder && recorder.state !== 'inactive') recorder.stop();
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  clearInterval(recTimer);
  $('rec-badge').hidden = true;
  $('btn-record').classList.remove('recording');
}

function toggleRecord() {
  if (!stream) return;
  const btn = $('btn-record');
  if (recorder && recorder.state === 'recording') { recorder.stop(); return; }
  const type = ['video/mp4', 'video/webm;codecs=vp9', 'video/webm'].find((t) => MediaRecorder.isTypeSupported(t)) || '';
  recorder = new MediaRecorder(stream, type ? { mimeType: type } : undefined);
  chunks = [];
  recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  recorder.onstop = () => {
    const blob = new Blob(chunks, { type: recorder.mimeType || 'video/webm' });
    closeCamera();
    analyseVideo(URL.createObjectURL(blob));
  };
  recorder.start(250);
  btn.classList.add('recording');
  const start = Date.now();
  $('rec-badge').hidden = false;
  recTimer = setInterval(() => {
    const s = Math.floor((Date.now() - start) / 1000);
    $('rec-time').textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
    if (s >= 30) recorder.stop(); // keep clips short so analysis stays quick
  }, 250);
}

// ---------- wiring ----------
$('btn-camera').onclick = openCamera;
$('btn-cam-back').onclick = () => { closeCamera(); show('home'); };
$('btn-record').onclick = toggleRecord;
$('file-input').onchange = (e) => {
  const file = e.target.files?.[0];
  e.target.value = '';
  if (file) analyseVideo(URL.createObjectURL(file));
};
$('btn-again').onclick = () => { $('res-video').pause(); show('home'); };

// Warm up the tracker in the background so analysis starts faster.
setTimeout(() => getLandmarker().catch(() => {}), 1500);

if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {});

// For automated tests only.
window.__nextTurn = { analyseVideo };
