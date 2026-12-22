"""Step 3b: ski poles and pole plants.

No ready-made model knows ski poles (they are not a class in the common
datasets). A pole is a thin, dark, straight line that starts in the hand, so
each pole is searched for from its hand outwards:

1. Straight line pieces are found around the skier (OpenCV's line segment
   detector). Pieces lying along a leg are dropped.
2. A piece belongs to a pole when its line passes through the hand and it
   points away from the hand, downwards, forwards or backwards.
3. Pieces are grouped by direction from the hand; the direction with the
   most line length is the pole, and its farthest point is the pole tip.

A pole is "planted" when its tip is down at snow level (the height of the
boots in the picture) for at least a few frames in a row.
"""
from __future__ import annotations

import cv2
import numpy as np

from pose import IDX

WORK_SHIN = 120.0     # working scale: shin resized to 120 px, so a pole is ~5 px wide
MIN_POLE = 1.3        # shortest pole run accepted, in shin lengths
MAX_POLE = 3.4        # a pole is about 2.5-3 shin lengths; search a bit further
_LSD = cv2.createLineSegmentDetector()


def hand_point(img_pts: np.ndarray, side: str) -> np.ndarray:
    return np.mean(img_pts[[IDX[f"{side}_{k}"] for k in ("wrist", "index", "pinky", "thumb")]], axis=0)


def _shin(img_pts):
    return float(np.mean([np.linalg.norm(img_pts[IDX[f"{s}_knee"]] - img_pts[IDX[f"{s}_ankle"]]) for s in "lr"]))


def find_poles(frame: np.ndarray, img_pts: np.ndarray, hide_graphics: bool = False):
    """hide_graphics paints over bright coloured overlays first (it would also hide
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
    reach = MAX_POLE * shin
    allh = np.array(list(hands.values()))
    x0 = int(max(0, allh[:, 0].min() - reach)); x1 = int(min(W, allh[:, 0].max() + reach))
    y0 = int(max(0, allh[:, 1].min() - 0.5 * shin)); y1 = int(min(H, allh[:, 1].max() + reach))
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
    segs = _LSD.detect(gray)[0]
    if segs is None:
        return none
    segs = segs.reshape(-1, 4).astype(float)
    seg_len = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    segs = segs[seg_len > 0.12 * WORK_SHIN]
    # drop edges that run along a leg (thigh or shin)
    bones = [((img_pts[IDX[f"{s}_{a}"]] - (x0, y0)) * k, (img_pts[IDX[f"{s}_{b}"]] - (x0, y0)) * k)
             for s in "lr" for a, b in (("hip", "knee"), ("knee", "ankle"))]
    keep = []
    for x_a, y_a, x_b, y_b in segs:
        p, q = np.array([x_a, y_a]), np.array([x_b, y_b])
        u = (q - p) / np.linalg.norm(q - p)
        on_leg = False
        for b0, b1 in bones:
            bu = (b1 - b0) / (np.linalg.norm(b1 - b0) + 1e-9)
            mid = (p + q) / 2
            perp = abs((mid - b0)[0] * bu[1] - (mid - b0)[1] * bu[0])
            along = (mid - b0) @ bu
            if abs(u @ bu) > 0.94 and perp < 0.35 * WORK_SHIN and -0.2 * WORK_SHIN < along < np.linalg.norm(b1 - b0) + 0.2 * WORK_SHIN:
                on_leg = True
                break
        if not on_leg:
            keep.append((p, q))
    out = {}
    for s in "lr":
        hand = (hands[s] - (x0, y0)) * k
        groups: dict[int, list] = {}
        for p, q in keep:
            dp, dq = np.linalg.norm(p - hand), np.linalg.norm(q - hand)
            near, far = (p, q) if dp < dq else (q, p)
            dn, df = min(dp, dq), max(dp, dq)
            if dn > MAX_POLE * WORK_SHIN or df < 0.4 * WORK_SHIN:
                continue
            u = (far - near) / np.linalg.norm(far - near)
            r = (far - hand) / df
            if u @ r < np.cos(np.radians(15)):
                continue  # the segment must point away from the hand, along the pole
            perp = abs((near - hand)[0] * u[1] - (near - hand)[1] * u[0])
            if perp > 0.22 * WORK_SHIN:
                continue  # its line must pass through the hand
            if u[1] < np.cos(np.radians(68)):
                continue  # poles hang down, forward or back: never flat or upwards
            ang = int(round(np.degrees(np.arctan2(u[0], u[1])) / 3))
            groups.setdefault(ang, []).append((np.linalg.norm(far - near), df, far))
        best = None
        for ang, items in groups.items():
            # neighbouring direction bins belong to the same pole
            allit = items + groups.get(ang - 1, []) + groups.get(ang + 1, [])
            total = sum(i[0] for i in allit)
            if best is None or total > best[0]:
                far_item = max(allit, key=lambda i: i[1])
                best = (total, far_item[1] / WORK_SHIN, far_item[2])
        if best is None or best[0] < 0.45 * WORK_SHIN or best[1] < MIN_POLE:
            out[s] = None
            continue
        total, length, tip = best
        out[s] = (hands[s], tip / k + (x0, y0), float(length), float(total / WORK_SHIN))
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


def plant_events(at_snow: np.ndarray, fps: float, min_frames: int = 3, merge_s: float = 0.35):
    """Runs of True at least min_frames long -> list of (start_frame, end_frame).
    Runs closer than merge_s seconds are one plant (the pole flickers in and out)."""
    at_snow = np.asarray(at_snow, bool).copy()
    idx = np.nonzero(at_snow)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= merge_s * fps:
            at_snow[a:b] = True
    ev, start = [], None
    for i, v in enumerate(list(at_snow) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_frames:
                ev.append((start, i - 1))
            start = None
    return ev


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
