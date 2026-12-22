// Turns per-frame body points into an approximate score and 3 tips.
// Pure functions only, so this file runs in the browser and in Node tests.
//
// Body points follow the MediaPipe Pose numbering:
// 0 nose, 11/12 shoulders, 15/16 wrists, 23/24 hips, 25/26 knees, 27/28 ankles.
// Coordinates are normalised (0..1) and converted to pixels with the video size.
//
// The score uses body points only. The ski lines are not reliable yet, and no
// instructor has checked these thresholds, so the app labels the score approximate.

export const MAX_SCORE = 90;
const MIN_VIS = 0.5;

const P = { nose: 0, lSh: 11, rSh: 12, lWr: 15, rWr: 16, lHip: 23, rHip: 24, lKnee: 25, rKnee: 26, lAnk: 27, rAnk: 28 };

const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const median = (xs) => {
  if (!xs.length) return NaN;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const std = (xs) => {
  if (xs.length < 2) return NaN;
  const m = xs.reduce((a, b) => a + b, 0) / xs.length;
  return Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / (xs.length - 1));
};
// Linear ramp: returns 1 at `good`, `low` at `bad`, clamped in between.
const ramp = (v, good, bad, low = 0.2) => {
  const t = (v - good) / (bad - good);
  return 1 - Math.min(1, Math.max(0, t)) * (1 - low);
};

function angleDeg(a, b, c) {
  const v1 = { x: a.x - b.x, y: a.y - b.y };
  const v2 = { x: c.x - b.x, y: c.y - b.y };
  const cos = (v1.x * v2.x + v1.y * v2.y) / (Math.hypot(v1.x, v1.y) * Math.hypot(v2.x, v2.y) || 1);
  return (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI;
}

// One frame of landmarks -> measurements, or null if the core body is not visible.
export function frameFeatures(lm, width, height) {
  if (!lm || lm.length < 29) return null;
  const core = [P.lSh, P.rSh, P.lHip, P.rHip, P.lKnee, P.rKnee, P.lAnk, P.rAnk];
  if (core.some((i) => (lm[i].visibility ?? 1) < MIN_VIS)) return null;
  const px = (i) => ({ x: lm[i].x * width, y: lm[i].y * height, v: lm[i].visibility ?? 1 });
  const k = Object.fromEntries(Object.entries(P).map(([n, i]) => [n, px(i)]));

  const sh = mid(k.lSh, k.rSh);
  const hip = mid(k.lHip, k.rHip);
  const ank = mid(k.lAnk, k.rAnk);
  const bodyH = dist(sh, ank);
  if (bodyH < 20) return null;

  const shoulderW = dist(k.lSh, k.rSh);
  const frontView = shoulderW / bodyH > 0.15; // filmed from the front or back, not the side

  const f = {
    bodyH,
    frontView,
    kneeAngle: (angleDeg(k.lHip, k.lKnee, k.lAnk) + angleDeg(k.rHip, k.rKnee, k.rAnk)) / 2,
    hipOffset: Math.abs(hip.x - ank.x) / bodyH,
    torsoAngle: (Math.atan2(sh.x - hip.x, hip.y - sh.y) * 180) / Math.PI,
    stanceRatio: frontView ? Math.abs(k.lAnk.x - k.rAnk.x) / shoulderW : null,
    headUp: k.nose.v >= MIN_VIS ? (sh.y - k.nose.y) / bodyH : null,
    handsGood: null,
  };

  if (k.lWr.v >= MIN_VIS && k.rWr.v >= MIN_VIS) {
    const top = sh.y - 0.05 * bodyH;
    const bottom = hip.y + 0.15 * bodyH;
    const inZone = (w) => w.y >= top && w.y <= bottom;
    const wideEnough = !frontView || Math.abs(k.lWr.x - k.rWr.x) >= shoulderW * 1.1;
    f.handsGood = inZone(k.lWr) && inZone(k.rWr) && wideEnough;
  }
  return f;
}

export const CHECKS = {
  knees: {
    name: 'Knee and ankle bend',
    tip: 'Bend your ankles and knees more. Stay low and springy instead of standing tall on straight legs.',
    exercise: 'Boot-press bounces: on an easy slope, press your shins into the boot tongues and bounce gently 3 times in every turn. Off snow: wall sits, 3 × 30 seconds.',
  },
  balance: {
    name: 'Centred over the feet',
    tip: 'Keep your hips over your feet. When the hips drift behind the boots you end up in the backseat.',
    exercise: 'Hands-on-knees run: ski a gentle slope with your hands touching your knees. It pulls your weight forward. 2 runs.',
  },
  stance: {
    name: 'Stance width',
    tip: 'Keep your feet about hip-width apart. A stable, natural stance makes turning easier.',
    exercise: 'Boot-check traverse: on a gentle traverse, glance down and keep your boots hip-width apart. 4 traverses each way.',
  },
  hands: {
    name: 'Hands forward',
    tip: 'Keep your hands in front of you and in sight, like carrying a tray, not dropped by your sides or thrown up.',
    exercise: 'Tray drill: ski holding both poles flat in front of you at waist height, like a tray. Keep it level. 3 runs.',
  },
  steady: {
    name: 'Quiet upper body',
    tip: 'Keep your upper body calm and facing down the hill while your legs do the turning.',
    exercise: 'Pole-across-chest run: hold your poles across your chest and keep them pointing down the hill while your legs turn underneath. 2 runs.',
  },
  head: {
    name: 'Looking ahead',
    tip: 'Look ahead where you want to go, not down at your skis.',
    exercise: 'Follow the leader: follow a friend about 5 m behind and keep your eyes on their shoulders. 2 runs.',
  },
};

// frames: array of { lm } (lm = 33 landmarks). Returns the result shown to the user.
export function analyse(frames, width, height) {
  const feats = frames.map((f) => frameFeatures(f.lm, width, height)).filter(Boolean);
  const total = frames.length;
  const seenPct = total ? feats.length / total : 0;

  if (feats.length < 10 || seenPct < 0.3) {
    return {
      ok: false,
      seenPct,
      message:
        'I could not see the whole skier clearly enough. Film closer (within about 20 m), keep the whole body in the frame from head to boots, and hold the phone steady.',
    };
  }

  const scores = {};
  const kneeMed = median(feats.map((f) => f.kneeAngle));
  // 120-150 degrees is a good athletic bend; very straight (>170) or sitting very deep (<95) scores low.
  scores.knees = kneeMed < 110 ? ramp(kneeMed, 110, 85, 0.4) : ramp(kneeMed, 150, 172);

  scores.balance = ramp(median(feats.map((f) => f.hipOffset)), 0.08, 0.25);

  const stance = feats.map((f) => f.stanceRatio).filter((v) => v != null);
  if (stance.length >= 5) {
    const s = median(stance);
    scores.stance = s < 0.6 ? ramp(s, 0.6, 0.2, 0.3) : ramp(s, 2.0, 3.5, 0.4);
  }

  const hands = feats.map((f) => f.handsGood).filter((v) => v != null);
  if (hands.length >= 5) {
    const good = hands.filter(Boolean).length / hands.length;
    scores.hands = ramp(good, 0.85, 0.3);
  }

  // Smooth the torso angle a little first, so point jitter does not count as movement.
  const torso = feats.map((f) => f.torsoAngle);
  const smooth = torso.map((_, i) => median(torso.slice(Math.max(0, i - 2), i + 3)));
  scores.steady = ramp(std(smooth), 5, 15, 0.3);

  const head = feats.map((f) => f.headUp).filter((v) => v != null);
  if (head.length >= 5) scores.head = ramp(-median(head), -0.1, -0.03, 0.3);

  const keys = Object.keys(scores);
  const mean = keys.reduce((a, k) => a + scores[k], 0) / keys.length;
  const score = Math.max(5, Math.round(MAX_SCORE * mean));

  const ranked = keys.sort((a, b) => scores[a] - scores[b]);
  const tips = ranked.slice(0, 3).map((k) => ({ key: k, score: scores[k], ...CHECKS[k] }));

  return {
    ok: true,
    score,
    seenPct,
    checks: Object.fromEntries(Object.entries(scores).map(([k, v]) => [k, Math.round(v * 100) / 100])),
    tips,
    debug: { kneeMedian: Math.round(kneeMed) },
  };
}
