"""Step 3b: ski poles and pole plants.

No ready-made model knows ski poles (they are not a class in the common
datasets). A pole is a thin, straight line that starts in the hand, so each
pole is searched for from its hand outwards along rays (see find_poles).
A pole is "planted" when its tip is down at snow level (the height of the
boots in the picture) and stays put in the snow: it moves in the picture just
like the snow around it (camera pan), not with the skier.
"""
from __future__ import annotations

import cv2
import numpy as np

from pose import IDX

POLE_VERSION = "rays-1"  # bump when find_poles changes, so cached results are redone
WORK_SHIN = 120.0     # working scale: shin resized to 120 px, so a pole is ~5 px wide
MIN_POLE = 1.3        # shortest pole run accepted, in shin lengths
MAX_POLE = 3.4        # a pole is about 2.5-3 shin lengths; search a bit further
RAY_START = 0.3      # rays start this far (shins) from the hand, past the glove


def hand_point(img_pts: np.ndarray, side: str) -> np.ndarray:
    return np.mean(img_pts[[IDX[f"{side}_{k}"] for k in ("wrist", "index", "pinky", "thumb")]], axis=0)


def _shin(img_pts):
    return float(np.mean([np.linalg.norm(img_pts[IDX[f"{s}_knee"]] - img_pts[IDX[f"{s}_ankle"]]) for s in "lr"]))


def find_poles(frame: np.ndarray, img_pts: np.ndarray, hide_graphics: bool = False):
    """Each pole is the longest straight thin line that leaves the hand.

    Rays are cast from points around the hand (the grip is not exactly at the
    pose model's hand point) in all directions from straight down to slightly
    upwards. Along each ray the picture is checked for a thin line: the pixel
    on the ray differs from the pixels a little to each side, and both sides
    agree (an edge, like a leg outline, has different sides). Where the pole
    crosses the dark legs it cannot be seen, so dark stretches are skipped
    rather than counted against it. The ray with the longest mostly-unbroken
    line is the pole, and its end is the tip.

    hide_graphics paints over bright coloured overlays first (it would also hide
    brightly coloured poles, so it is off unless the clip has drawn-on graphics).
    Returns {"l": (grip_xy, tip_xy, length_in_shins, score) | None, "r": ...} in frame pixels."""
    none = {"l": None, "r": None}
    if np.any(np.isnan(img_pts)):
        return none
    shin = _shin(img_pts)
    if shin < 12:
        return none
    H, W = frame.shape[:2]
    hands = {s: hand_point(img_pts, s) for s in "lr"}
    reach = (MAX_POLE + 0.4) * shin
    allh = np.array(list(hands.values()))
    x0 = int(max(0, allh[:, 0].min() - reach)); x1 = int(min(W, allh[:, 0].max() + reach))
    y0 = int(max(0, allh[:, 1].min() - reach)); y1 = int(min(H, allh[:, 1].max() + reach))
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return none
    k = WORK_SHIN / shin
    roi = cv2.resize(roi, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    if hide_graphics:
        # e.g. the dashed blue guide line drawn into the snowplough test clip
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        graphic = cv2.dilate(((hsv[..., 1] > 150) & (hsv[..., 2] > 170)).astype(np.uint8), np.ones((9, 9), np.uint8))
        if graphic.any():
            gray = cv2.inpaint(gray, graphic, 5, cv2.INPAINT_TELEA)
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.2)
    snow = float(np.percentile(g, 75))
    dist = np.arange(RAY_START, MAX_POLE, 2.0 / WORK_SHIN) * WORK_SHIN
    ang = np.radians(np.arange(-105.0, 105.1, 1.5))  # 0 = straight down in the picture
    ux, uy = np.sin(ang), np.cos(ang)
    off = np.arange(-0.3, 0.31, 0.1) * WORK_SHIN
    ox, oy = (m.ravel() for m in np.meshgrid(off, off))
    side = 0.09 * WORK_SHIN

    def sample(X, Y):
        shape = X.shape
        X = X.reshape(-1, shape[-1]).astype(np.float32)
        Y = Y.reshape(-1, shape[-1]).astype(np.float32)
        return cv2.remap(g, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1).reshape(shape)

    out = {}
    for s in "lr":
        h = (hands[s] - (x0, y0)) * k
        cx = h[0] + ox[:, None, None] + ux[None, :, None] * dist
        cy = h[1] + oy[:, None, None] + uy[None, :, None] * dist
        c = sample(cx, cy)
        a = sample(cx - uy[None, :, None] * side, cy + ux[None, :, None] * side)
        b = sample(cx + uy[None, :, None] * side, cy - ux[None, :, None] * side)
        v = c - (a + b) / 2
        inside = (a >= 0) & (b >= 0) & (c >= 0)
        hit = inside & (np.abs(v) > 6) & (np.abs(a - b) < np.abs(v)) & (np.sign(c - a) == np.sign(c - b))
        dark = inside & (np.maximum(np.maximum(a, b), c) < 0.6 * snow)  # crossing the skier's dark clothes
        counted = np.cumsum(~dark, axis=2)
        frac = np.cumsum(hit, axis=2) / np.maximum(counted, 1)
        dark_frac = np.cumsum(dark, axis=2) / np.arange(1, len(dist) + 1)
        # never along the forearm (a sleeve on snow also looks like a thin line)
        elbow = (img_pts[IDX[f"{s}_elbow"]] - hands[s]) * k
        fore = np.degrees(np.arccos(np.clip((ux * elbow[0] + uy * elbow[1]) / (np.linalg.norm(elbow) + 1e-9), -1, 1)))
        good = (frac >= 0.6) & hit & (dark_frac <= 0.4) & (fore >= 35)[None, :, None]
        any_good = good.any(axis=2)
        last = len(dist) - 1 - np.argmax(good[:, :, ::-1], axis=2)
        length = np.where(any_good, dist[last], 0.0)
        score = length * np.take_along_axis(frac, last[..., None], 2)[..., 0] * any_good
        o, j = np.unravel_index(np.argmax(score), score.shape)
        if length[o, j] / WORK_SHIN < MIN_POLE:
            out[s] = None
            continue
        tip = h + (ox[o], oy[o]) + np.array([ux[j], uy[j]]) * length[o, j]
        out[s] = (hands[s], tip / k + (x0, y0), float(length[o, j] / WORK_SHIN), float(score[o, j] / WORK_SHIN))
    # both hands may lock onto the same pole when the hands are close
    if out["l"] and out["r"] and np.linalg.norm(out["l"][1] - out["r"][1]) < 0.2 * shin:
        weaker = "l" if out["l"][3] < out["r"][3] else "r"
        out[weaker] = None
    return out


def tip_at_snow(img_pts: np.ndarray, tip: np.ndarray) -> bool:
    """Is the pole tip down at the height of the boots in the picture?"""
    shin = _shin(img_pts)
    boots_y = max(img_pts[IDX["l_heel"], 1], img_pts[IDX["r_heel"], 1],
                  img_pts[IDX["l_foot"], 1], img_pts[IDX["r_foot"], 1])
    return bool(tip[1] >= boots_y - 0.35 * shin)


def fill_short_gaps(pole: np.ndarray, img: np.ndarray, max_gap: int = 3) -> np.ndarray:
    """pole (n, 2, 4) = grip x, y, tip x, y per side. Bridges gaps of up to max_gap
    frames by interpolating the hand-to-tip vector and re-anchoring it on the hand."""
    out = pole.copy()
    n = len(pole)
    for j, s in enumerate("lr"):
        found = np.nonzero(~np.isnan(pole[:, j, 0]))[0]
        for a, b in zip(found[:-1], found[1:]):
            if 1 < b - a <= max_gap + 1:
                va = pole[a, j, 2:] - pole[a, j, :2]
                vb = pole[b, j, 2:] - pole[b, j, :2]
                for i in range(a + 1, b):
                    if np.any(np.isnan(img[i])):
                        continue
                    w = (i - a) / (b - a)
                    grip = hand_point(img[i], s)
                    out[i, j] = np.r_[grip, grip + (1 - w) * va + w * vb]
    return out


def camera_motion(f0: np.ndarray, f1: np.ndarray, skier_box=None, min_points: int = 12):
    """How the background moves in the picture from f0 to f1 (camera pan), in pixels,
    from corner points tracked outside the skier. None when the background has too
    little texture to tell (fog, flat light on smooth snow)."""
    g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
    mask = np.full(g0.shape, 255, np.uint8)
    if skier_box is not None:
        bx0, by0, bx1, by1 = skier_box
        w, h = bx1 - bx0, by1 - by0
        cv2.rectangle(mask, (int(bx0 - 0.6 * w), int(by0 - 0.3 * h)), (int(bx1 + 0.6 * w), int(by1 + 0.3 * h)), 0, -1)
    pts = cv2.goodFeaturesToTrack(g0, 200, 0.01, 8, mask=mask)
    if pts is None or len(pts) < min_points:
        return None
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts, None, winSize=(21, 21), maxLevel=3)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, nxt, None, winSize=(21, 21), maxLevel=3)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((back - pts).reshape(-1, 2), axis=1) < 1.0)
    if ok.sum() < min_points:
        return None
    return np.median((nxt - pts).reshape(-1, 2)[ok], axis=0)


def _running_median(x: np.ndarray, radius: int) -> np.ndarray:
    out = np.full_like(x, np.nan)
    for i in range(len(x)):
        w = x[max(0, i - radius):i + radius + 1]
        w = w[~np.isnan(w).any(axis=1)]
        if len(w) >= radius + 1:
            out[i] = np.median(w, axis=0)
    return out


def tip_motion_states(tips: np.ndarray, boots: np.ndarray, camera: np.ndarray, shin: np.ndarray,
                      fps: float) -> np.ndarray:
    """Per frame, how the pole tip moves on the snow compared with the skier:
    "S" still (fixed in the snow while the skier moves on), "m" moving with the
    skier, "0" skier not moving (can't tell), "?" unknown (no camera motion or no tip).
    Motion on the snow = motion in the picture minus the camera's pan, measured
    over about a fifth of a second (the found tip jitters from frame to frame).
    A planted tip moves much less than the boots; a dragged or swinging tip moves
    like them."""
    n = len(tips)
    tips = _running_median(tips, 2)
    boots = _running_median(boots, 2)
    w = max(1, round(0.1 * fps))
    out = np.full(n, "?")
    for i in range(w, n - w):
        a, b = i - w, i + w
        cam = camera[a:b]
        if np.isnan(cam).any() or np.isnan(shin[i]) or np.isnan(tips[[a, b]]).any() or np.isnan(boots[[a, b]]).any():
            continue
        pan = cam.sum(axis=0)
        tip_move = np.linalg.norm(tips[b] - tips[a] - pan) / shin[i]
        boot_move = np.linalg.norm(boots[b] - boots[a] - pan) / shin[i]
        if boot_move < 0.04 * 2 * w * 30.0 / fps:
            out[i] = "0"
        elif tip_move < 0.4 * boot_move:
            out[i] = "S"
        else:
            out[i] = "m"
    return out


def runs(mask: np.ndarray, min_len: int = 1, bridge: int = 1):
    """(start, end) of runs of True, gaps of up to `bridge` frames closed."""
    m = np.asarray(mask, bool).copy()
    idx = np.nonzero(m)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= bridge + 1:
            m[a:b] = True
    out, start = [], None
    for i, v in enumerate(list(m) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                out.append((start, i - 1))
            start = None
    return out


def keep_pole_identity(pole: np.ndarray, max_gap: int = 5) -> np.ndarray:
    """The pose model sometimes swaps the skier's left and right hand for a frame
    or two (mostly when the skier faces the camera), which swaps the poles too.
    pole (n, 2, 4) = grip x, y, tip x, y per side. Each frame keeps the labelling
    that moves the grips and tips least since the last frame that had poles."""
    out = pole.copy()
    last = None  # (frame, poles) of the last frame with any pole
    for i in range(len(out)):
        cur = out[i]
        if np.all(np.isnan(cur[:, 0])):
            continue
        if last is not None and i - last[0] <= max_gap:
            prev = last[1]

            def cost(a, b):
                d = [np.linalg.norm(a[k] - b[k]) for k in range(2)
                     if not np.isnan(a[k, 0]) and not np.isnan(b[k, 0])]
                return sum(d) / len(d) if d else np.nan
            same, swapped = cost(cur, prev), cost(cur[::-1], prev)
            if not np.isnan(swapped) and (np.isnan(same) or swapped < 0.6 * same):
                out[i] = cur[::-1].copy()
        last = (i, out[i].copy())
    return out
