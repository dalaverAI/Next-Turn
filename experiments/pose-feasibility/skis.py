"""Step 3: where each ski points, and whether the two skis are parallel.

Body-pose models have no ski points. Two independent estimates are made:

1. "foot": the heel-to-toe line of each boot from the pose model. A boot is
   clamped to its ski, so this follows the ski, but it is short and noisy.
2. "edge": the ski itself, found as long straight edges in the snow around
   each boot (Canny edges + probabilistic Hough lines). A segment counts for a
   boot when its line passes close to that boot and the boot sits along it.
   The legs are masked out first so shins are not mistaken for skis.

Angles are in the image (2D) and in degrees, 0 = pointing right, measured
as a line orientation in [0, 180). The difference between the two skis is
folded into [0, 90]. From a front or back view a wedge shows up as a clear
difference; from a pure side view both skis overlap and the measure is weak.
"""
from __future__ import annotations

import cv2
import numpy as np

from pose import IDX


def line_angle(p, q) -> float:
    return float(np.degrees(np.arctan2(-(q[1] - p[1]), q[0] - p[0])) % 180.0)


def angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _mean_orientation(angles, weights) -> float:
    th = np.radians(np.asarray(angles)) * 2
    w = np.asarray(weights)
    return float((np.degrees(np.arctan2((w * np.sin(th)).sum(), (w * np.cos(th)).sum())) / 2) % 180.0)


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


def ski_edges(frame: np.ndarray, img_pts: np.ndarray):
    """Find the line of each ski through its boot.

    Around each boot, every direction through the boot is tried; the ski is
    the direction where edge pixels (Canny) form a strip: two parallel edges
    close together with opposite brightness steps. A cone around the leg is ignored so shins never count, and
    pixels nearer the other boot belong to the other ski.

    Returns {"l": (angle, strength, (x0, y0, x1, y1)) | None, "r": ...}.
    `strength` is how filled the band is with edge pixels (0..1).
    """
    none = {"l": None, "r": None}
    need = [IDX[k] for k in ("l_knee", "r_knee", "l_ankle", "r_ankle", "l_heel", "r_heel", "l_foot", "r_foot")]
    if np.any(np.isnan(img_pts[need])):
        return none
    shin = np.mean([np.linalg.norm(img_pts[IDX[f"{s}_knee"]] - img_pts[IDX[f"{s}_ankle"]]) for s in "lr"])
    if shin < 15:  # skier too small to see skis
        return none
    boots = {s: np.mean(img_pts[[IDX[f"{s}_heel"], IDX[f"{s}_foot"]]], axis=0) for s in "lr"}
    H, W = frame.shape[:2]
    if not near_frame_ok(img_pts, W, H):
        return none
    allb = np.array(list(boots.values()))
    reach = 2.4 * shin
    x0 = int(max(0, allb[:, 0].min() - reach)); x1 = int(min(W, allb[:, 0].max() + reach))
    y0 = int(max(0, allb[:, 1].min() - reach)); y1 = int(min(H, allb[:, 1].max() + reach))
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return none
    scale = 60.0 / shin  # fixed working scale: shin = 60 px
    roi = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    mask = cv2.Canny(gray, 30, 90)
    # Ignore bright, strongly coloured on-screen graphics (the snowplough clip
    # has a dashed blue guide line drawn into the video).
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    graphic = ((hsv[..., 1] > 150) & (hsv[..., 2] > 170)).astype(np.uint8)
    mask[cv2.dilate(graphic, np.ones((7, 7), np.uint8)) > 0] = 0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(float)
    grad = np.stack([gx[ys, xs], gy[ys, xs]], 1)
    grad /= np.linalg.norm(grad, axis=1, keepdims=True) + 1e-6
    bl = {s: (boots[s] - (x0, y0)) * scale for s in "lr"}
    out = {}
    for s in "lr":
        o = "r" if s == "l" else "l"
        b = bl[s]
        v = pts - b
        r = np.hypot(v[:, 0], v[:, 1])
        mine = (r < np.linalg.norm(pts - bl[o], axis=1) + 8) & (r > 22) & (r < 2.4 * 60)
        # drop everything in a cone around the leg (boot -> knee), so the
        # shin and thigh never count as ski
        leg = (img_pts[IDX[f"{s}_knee"]] - (x0, y0)) * scale - b
        leg /= np.linalg.norm(leg) + 1e-9
        cos_leg = (v @ leg) / (r + 1e-9)
        mine &= cos_leg < np.cos(np.radians(28))
        mine &= v[:, 1] > -0.6 * 60  # a ski tail never rises far above the boot in the image
        v, r, g = v[mine], r[mine], grad[mine]
        if len(v) < 20:
            out[s] = None
            continue
        # A ski is a strip: two parallel edges with opposite brightness steps.
        # A shadow border or a snow ridge is a single step, so it scores low.
        best = (0, 0.0, 0.0, 1)
        for deg in range(0, 180, 2):
            t = np.radians(deg)
            u = np.array([np.cos(t), -np.sin(t)])
            nrm = np.array([np.sin(t), np.cos(t)])
            d = v @ nrm
            gn = g @ nrm
            near = np.abs(d) < 16
            if near.sum() < 20:
                continue
            dn, gnn = d[near], gn[near]
            for off in range(-8, 9, 2):
                dd = dn - off
                up = (dd > 0) & (dd <= 8)
                lo_ = (dd < 0) & (dd >= -8)
                for pol in (1, -1):  # 1: ski darker than snow, -1: lighter
                    a = int((up & (pol * gnn > 0.5)).sum())
                    b2 = int((lo_ & (pol * gnn < -0.5)).sum())
                    sc = 2 * min(a, b2)
                    if sc > best[0]:
                        best = (sc, float(deg), float(off), pol)
        cnt, deg, off, pol = best
        t = np.radians(deg)
        u = np.array([np.cos(t), -np.sin(t)])
        nrm = np.array([np.sin(t), np.cos(t)])
        dd = v @ nrm - off
        gn = g @ nrm
        on = (((dd > 0) & (dd <= 8) & (pol * gn > 0.5)) | ((dd < 0) & (dd >= -8) & (pol * gn < -0.5)))
        along = v[on] @ u
        if cnt < 40 or along.size == 0:
            out[s] = None
            continue
        # refine the angle with a least-squares fit of the band's pixels
        vb = v[on]
        cov = np.cov(vb.T)
        ev = np.linalg.eigh(cov)[1][:, -1]
        deg = line_angle((0, 0), ev)
        lo, hi = np.percentile(along, 3), np.percentile(along, 97)
        strength = cnt / (2 * max(hi - lo, 1))
        p0 = b + u * lo + nrm * off
        p1 = b + u * hi + nrm * off
        seg = tuple(np.r_[p0 / scale + (x0, y0), p1 / scale + (x0, y0)])
        out[s] = (deg, float(min(strength, 1.0)), seg)
    return out


def classify(diff_deg: float) -> str:
    if np.isnan(diff_deg):
        return "unknown"
    if diff_deg < 8:
        return "parallel"
    if diff_deg < 16:
        return "slightly off"
    return "not parallel"
