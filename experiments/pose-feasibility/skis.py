"""Step 3: where each ski points, and whether the two skis are parallel.

Body-pose models have no ski points, so the skis are found separately:

1. A segmentation model trained on the COCO dataset, which has a "skis"
   class (YOLO11-L-seg), outlines the skis in a square crop around the
   boots. It usually returns both skis as one outline.
2. That outline is split into two skis, one per boot (see ski_lines).

The boot's heel-to-toe line from the pose model is kept as a second, rough
estimate in the CSV only; it was too noisy to draw.

Angles are in the image (2D), in degrees, 0 = pointing right, as a line
orientation in [0, 180). The difference between the two skis is folded into
[0, 90]. From in front or behind, a wedge shows clearly; from a pure side
view the skis overlap and a wedge is hard to see.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from pose import IDX

SEG_MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11l-seg.pt"
COCO_SKIS = 30
WORK_SHIN = 60.0  # working scale: the shin is resized to 60 px
CROP_SHINS = 5.5  # crop side around the boots, in shin lengths


def line_angle(p, q) -> float:
    return float(np.degrees(np.arctan2(-(q[1] - p[1]), q[0] - p[0])) % 180.0)


def angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def near_frame_ok(img_pts: np.ndarray, W: int, H: int) -> bool:
    """False when a boot is so close to the picture's edge that its ski is cut off."""
    shin = np.mean([np.linalg.norm(img_pts[IDX[f"{s}_knee"]] - img_pts[IDX[f"{s}_ankle"]]) for s in "lr"])
    for s in "lr":
        x, y = img_pts[IDX[f"{s}_ankle"]]
        if min(x, W - x, H - y) < 1.2 * shin:
            return False
    return True


def foot_angles(img_pts: np.ndarray):
    """(left, right) heel->toe orientation for one frame."""
    out = []
    for side in "lr":
        h, t = img_pts[IDX[f"{side}_heel"]], img_pts[IDX[f"{side}_foot"]]
        out.append(np.nan if np.any(np.isnan(h)) or np.any(np.isnan(t)) else line_angle(h, t))
    return tuple(out)


class SkiSegmenter:
    def __init__(self, model_path: Path):
        if not model_path.exists():
            subprocess.run(["curl", "-sSfL", "-o", str(model_path), SEG_MODEL_URL], check=True)
        from ultralytics import YOLO  # imported here: heavy

        self.model = YOLO(str(model_path))

    def mask(self, frame: np.ndarray, img_pts: np.ndarray):
        """Ski outline around the boots, at working scale.

        Returns (mask uint8 HxW, crop_x0, crop_y0, scale) or None.
        """
        shin = _shin(img_pts)
        feet = img_pts[[IDX[k] for k in ("l_ankle", "r_ankle", "l_heel", "r_heel", "l_foot", "r_foot")]]
        c = np.nanmean(feet, axis=0)
        side = CROP_SHINS * shin
        x0, y0 = c[0] - side / 2, c[1] - side / 2
        out = int(round(CROP_SHINS * WORK_SHIN))
        size = max(out, 640)
        s = size / side
        M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
        crop = cv2.warpAffine(frame, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=(127, 127, 127))
        r = self.model.predict(crop, imgsz=640, conf=0.1, classes=[COCO_SKIS], verbose=False, retina_masks=True)[0]
        if r.masks is None:
            return None
        m = (r.masks.data.cpu().numpy() > 0.5).any(axis=0).astype(np.uint8)
        m = cv2.resize(m, (out, out), interpolation=cv2.INTER_NEAREST)
        return m, x0, y0, WORK_SHIN / shin


def _shin(img_pts):
    return float(np.mean([np.linalg.norm(img_pts[IDX[f"{s}_knee"]] - img_pts[IDX[f"{s}_ankle"]]) for s in "lr"]))


HALF_SKI = 1.9 * WORK_SHIN  # a ski reaches at most ~1.9 shin lengths either side of the boot


def _best_line(v, w=7.0, reach=HALF_SKI):
    """Direction (deg) and sideways offset of the line near the origin that covers most points v (N,2)."""
    best = (0, 0.0, 0.0)
    if len(v) == 0:
        return best
    for deg in range(0, 180, 2):
        t = np.radians(deg)
        u = np.array([np.cos(t), -np.sin(t)])
        nrm = np.array([np.sin(t), np.cos(t)])
        along, d = v @ u, v @ nrm
        ok = np.abs(along) < reach
        d = d[ok]
        for off in range(-9, 10, 3):
            cnt = int((np.abs(d - off) < w).sum())
            if cnt > best[0]:
                best = (cnt, float(deg), float(off))
    return best


def _fit_band(v, cnt_deg_off):
    """Pixels on a fitted line through the boot, its refined angle, and their extent."""
    cnt, deg, off = cnt_deg_off
    t = np.radians(deg)
    u = np.array([np.cos(t), -np.sin(t)])
    nrm = np.array([np.sin(t), np.cos(t)])
    on = (np.abs(v @ nrm - off) < 7) & (np.abs(v @ u) < HALF_SKI)
    return on


def _line_from_pixels(vb):
    """Angle (deg) and end points (relative to the boot) of the long axis of pixels vb."""
    ev_val, ev = np.linalg.eigh(np.cov(vb.T))
    ang = line_angle((0, 0), ev[:, -1])
    ue = np.array([np.cos(np.radians(ang)), -np.sin(np.radians(ang))])
    a2 = vb @ ue
    cen = vb.mean(axis=0)
    cen = cen - ue * (cen @ ue)
    elong = float(np.sqrt(ev_val[-1] / max(ev_val[0], 1e-6)))
    return ang, cen + ue * np.percentile(a2, 2), cen + ue * np.percentile(a2, 98), elong


def ski_lines(seg, img_pts: np.ndarray):
    """Split the ski outline into one line per boot.

    The ski that shows longest is fitted first (a line through its boot) and
    its pixels are removed. The other ski is fitted to what is left near its
    own boot. A ski pointing at the camera shows only as a short blob, so a
    short but clearly elongated blob still counts. When nothing is left and
    the other boot sits on the first ski's line, the skis overlap in the
    picture (side view), which means parallel.

    Returns {"l": (angle, pixels, (x0, y0, x1, y1)) | None, "r": ...}; the
    segment is in full-frame pixels and spans the ski as outlined.
    """
    none = {"l": None, "r": None}
    if seg is None:
        return none
    mask, cx0, cy0, k = seg
    ys, xs = np.nonzero(mask)
    if len(xs) < 150:
        return none
    pts = np.stack([xs, ys], 1).astype(float)
    boots = {s: (np.mean(img_pts[[IDX[f"{s}_heel"], IDX[f"{s}_foot"]]], axis=0) - (cx0, cy0)) * k for s in "lr"}
    near = np.minimum(np.linalg.norm(pts - boots["l"], axis=1), np.linalg.norm(pts - boots["r"], axis=1))
    pts = pts[near < HALF_SKI * 1.05]
    if len(pts) < 150:
        return none

    def to_frame(p_rel, s):
        p = boots[s] + p_rel
        return p / k + (cx0, cy0)

    fits = {s: _best_line(pts - boots[s]) for s in "lr"}
    first = max("lr", key=lambda s: fits[s][0])
    second = "r" if first == "l" else "l"
    out = {"l": None, "r": None}

    v1 = pts - boots[first]
    on1 = _fit_band(v1, fits[first])
    if on1.sum() < 150 or np.ptp(v1[on1] @ np.array([1.0, 0])) + np.ptp(v1[on1] @ np.array([0, 1.0])) < 0.8 * WORK_SHIN:
        return none
    ang1, a1, b1, _ = _line_from_pixels(v1[on1])
    out[first] = (ang1, int(on1.sum()), tuple(np.r_[to_frame(a1, first), to_frame(b1, first)]))

    # what is left for the other ski: away from the first ski's band, near its own boot
    t = np.radians(ang1)
    nrm1 = np.array([np.sin(t), np.cos(t)])
    off1 = float(np.median(v1[on1] @ nrm1))
    rest = pts[np.abs(v1 @ nrm1 - off1) > 10]
    v2 = rest - boots[second]
    v2 = v2[np.linalg.norm(v2, axis=1) < HALF_SKI]
    fit2 = _best_line(v2) if len(v2) else (0, 0.0, 0.0)
    if fit2[0] >= 150:
        on2 = _fit_band(v2, fit2)
        ang2, a2, b2, _ = _line_from_pixels(v2[on2])
        if np.linalg.norm(b2 - a2) >= 0.8 * WORK_SHIN:
            out[second] = (ang2, int(on2.sum()), tuple(np.r_[to_frame(a2, second), to_frame(b2, second)]))
            return out
    blob = v2[np.linalg.norm(v2, axis=1) < 1.2 * WORK_SHIN]
    if len(blob) >= 60:
        ang2, a2, b2, elong = _line_from_pixels(blob)
        if elong >= 1.8:  # clearly longer than wide: a ski seen end-on
            out[second] = (ang2, int(len(blob)), tuple(np.r_[to_frame(a2, second), to_frame(b2, second)]))
            return out
    # nothing left: if the other boot sits on the first ski's line, they overlap
    if len(v2) < 60 and abs((boots[second] - boots[first]) @ nrm1 - off1) < 0.25 * WORK_SHIN:
        out[second] = (ang1, 0, out[first][2])
    return out


def classify(diff_deg: float) -> str:
    if np.isnan(diff_deg):
        return "unknown"
    if diff_deg < 8:
        return "parallel"
    if diff_deg < 16:
        return "slightly off"
    return "not parallel"
