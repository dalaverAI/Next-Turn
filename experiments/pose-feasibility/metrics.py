"""Step 4: turn body points into numbers an instructor can read.

All 3D numbers use the pose model's rough "world" points (metres, centred on
the hips, x right, y down, z away from the camera). They are estimates from a
single camera, good for trends within a clip, not for exact angles.
"""
from __future__ import annotations

import numpy as np

from pose import IDX
from skis import angle_diff, classify, line_angle


def _p(a, name):
    return a[IDX[name]]


def _mid(a, n1, n2):
    return (a[IDX[n1]] + a[IDX[n2]]) / 2


def _angle3(a, b, c) -> float:
    """Angle at b, in degrees."""
    u, v = a - b, c - b
    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def _tilt_2d(p_left, p_right) -> float:
    """How far a left-right line leans from level in the image, degrees.
    Positive = the skier's left side is higher in the picture."""
    dx, dy = p_left[0] - p_right[0], p_left[1] - p_right[1]
    if dx < 0:
        dx, dy = -dx, -dy
    return float(-np.degrees(np.arctan2(dy, dx)))


def _yaw(v) -> float:
    """Heading of a horizontal direction: 0 = straight at the camera, +90 = to the
    picture's right, -90 = to the left, +-180 = away from the camera."""
    return float(np.degrees(np.arctan2(v[0], -v[2])))


def frame_metrics(img: np.ndarray, world: np.ndarray, vis: np.ndarray) -> dict:
    """Numbers for one frame; img (33,2) px, world (33,3) m, vis (33,)."""
    m: dict = {}
    if np.any(np.isnan(world[:33])):
        return m
    W = world
    ls, rs = _p(W, "l_shoulder"), _p(W, "r_shoulder")
    lh, rh = _p(W, "l_hip"), _p(W, "r_hip")
    mid_sh, mid_hip = (ls + rs) / 2, (lh + rh) / 2
    up = mid_sh - mid_hip
    # chest direction: perpendicular to shoulders and spine, on the nose's side
    chest = np.cross(rs - ls, up)
    if np.dot(chest, _p(W, "nose") - mid_sh) < 0:
        chest = -chest
    chest /= np.linalg.norm(chest) + 1e-9
    chest_h = chest * np.array([1, 0, 1])
    chest_h /= np.linalg.norm(chest_h) + 1e-9

    # --- head and looking direction (head direction, eyes are hidden) ---
    ears = _mid(W, "l_ear", "r_ear")
    head = _p(W, "nose") - ears
    head_h = head * np.array([1, 0, 1])
    m["head_yaw_vs_camera"] = _yaw(head_h)
    m["chest_yaw_vs_camera"] = _yaw(chest_h)
    # signed angle from chest to head direction; + = towards the skier's left
    hh = head_h / (np.linalg.norm(head_h) + 1e-9)
    left = (ls - rs) * np.array([1, 0, 1])
    ang = float(np.degrees(np.arccos(np.clip(np.dot(hh, chest_h), -1, 1))))
    m["head_turn_vs_chest"] = ang if np.dot(hh - chest_h, left) >= 0 else -ang
    # pitch: + = looking down. The nose sits a little below the ears when the
    # head is level, so ~10 deg is subtracted as a neutral offset.
    m["head_pitch_down"] = float(np.degrees(np.arctan2(head[1], np.linalg.norm(head_h)))) - 10.0
    m["head_tilt"] = _tilt_2d(_p(img, "l_ear"), _p(img, "r_ear"))
    feet_c = (_p(img, "l_ankle") + _p(img, "r_ankle")) / 2
    body_h = np.linalg.norm(_mid(img, "l_shoulder", "r_shoulder") - feet_c) + 1e-9
    m["head_over_feet"] = float((_p(img, "nose")[0] - feet_c[0]) / body_h)  # sideways, in body heights

    # --- shoulders and hips ---
    m["shoulder_tilt"] = _tilt_2d(_p(img, "l_shoulder"), _p(img, "r_shoulder"))
    m["hip_tilt"] = _tilt_2d(_p(img, "l_hip"), _p(img, "r_hip"))
    sh_yaw = _yaw(np.cross(np.array([0, -1.0, 0]), (rs - ls) * np.array([1, 0, 1])))
    hip_yaw = _yaw(np.cross(np.array([0, -1.0, 0]), (rh - lh) * np.array([1, 0, 1])))
    m["shoulder_hip_twist"] = float((sh_yaw - hip_yaw + 180) % 360 - 180)
    m["spine_lean_fwd"] = float(np.degrees(np.arctan2(np.dot(up, chest_h), -up[1])))

    # --- hands ---
    sh_w = np.linalg.norm(rs - ls) + 1e-9
    for s in "lr":
        hand = np.mean([_p(W, f"{s}_{k}") for k in ("wrist", "index", "pinky", "thumb")], axis=0)
        m[f"{s}_hand_forward"] = float(np.dot(hand - mid_sh, chest_h) / sh_w)  # in shoulder widths
        m[f"{s}_hand_height"] = float((mid_hip[1] - hand[1]) / sh_w)  # + = above the hips
        m[f"{s}_hand_vis"] = float(vis[IDX[f"{s}_wrist"]])
    m["hands_width"] = float(abs(
        np.mean([_p(W, f"l_{k}") for k in ("wrist", "index")], axis=0)[0]
        - np.mean([_p(W, f"r_{k}") for k in ("wrist", "index")], axis=0)[0]) / sh_w)

    # --- hips, knees, ankles (bend angles: 0 = straight) ---
    for s in "lr":
        hip, knee, ank = _p(W, f"{s}_hip"), _p(W, f"{s}_knee"), _p(W, f"{s}_ankle")
        heel, toe = _p(W, f"{s}_heel"), _p(W, f"{s}_foot")
        sh = _p(W, f"{s}_shoulder")
        m[f"{s}_hip_bend"] = 180 - _angle3(sh, hip, knee)
        m[f"{s}_knee_bend"] = 180 - _angle3(hip, knee, ank)
        # ankle: how far the shin leans forward over the boot (0 = shin square to the foot)
        m[f"{s}_ankle_bend"] = 90 - _angle3(knee, ank, toe - heel + ank)
        m[f"{s}_leg_vis"] = float(np.mean(vis[[IDX[f"{s}_hip"], IDX[f"{s}_knee"], IDX[f"{s}_ankle"]]]))
    m["stance_width"] = float(np.linalg.norm((_p(W, "l_ankle") - _p(W, "r_ankle"))[[0, 2]]) /
                              (np.linalg.norm((lh - rh)[[0, 2]]) + 1e-9))
    return m


def ski_state(left: float, right: float) -> tuple[float, str]:
    if np.isnan(left) or np.isnan(right):
        return np.nan, "unknown"
    d = angle_diff(left, right)
    return d, classify(d)


def smooth_orientation(series: np.ndarray, radius: int = 4, min_count: int = 3) -> np.ndarray:
    """Average line orientations (deg, mod 180) over a centred window, ignoring NaN."""
    out = np.full(len(series), np.nan)
    for i in range(len(series)):
        w = series[max(0, i - radius): i + radius + 1]
        w = w[~np.isnan(w)]
        if len(w) < min_count:
            continue
        th = np.radians(w) * 2
        out[i] = (np.degrees(np.arctan2(np.sin(th).mean(), np.cos(th).mean())) / 2) % 180
    return out


__all__ = ["frame_metrics", "ski_state", "smooth_orientation", "line_angle"]


def turn_lean(img_all: np.ndarray, fps: float) -> np.ndarray:
    """Sideways lean of the hips over the feet in the picture, degrees, smoothed.
    + = hips to the picture's right of the feet. Its sign flips at each edge change."""
    hip = (img_all[:, IDX["l_hip"]] + img_all[:, IDX["r_hip"]]) / 2
    ank = (img_all[:, IDX["l_ankle"]] + img_all[:, IDX["r_ankle"]]) / 2
    v = hip - ank
    lean = np.degrees(np.arctan2(v[:, 0], -v[:, 1]))
    r = max(1, int(round(0.15 * fps)))
    out = np.full(len(lean), np.nan)
    for i in range(len(lean)):
        w = lean[max(0, i - r): i + r + 1]
        w = w[~np.isnan(w)]
        if len(w):
            out[i] = w.mean()
    return out


def turn_transitions(lean: np.ndarray, fps: float, merge_s: float = 0.6) -> list[int]:
    """Frames where the lean changes side (edge changes); close flips are merged."""
    s = np.sign(np.nan_to_num(lean))
    flips = [i for i in range(1, len(s)) if s[i] != 0 and s[i - 1] != 0 and s[i] != s[i - 1]]
    merged: list[list[int]] = []
    for f in flips:
        if merged and f - merged[-1][-1] <= merge_s * fps:
            merged[-1].append(f)
        else:
            merged.append([f])
    return [int(round(np.mean(g))) for g in merged]


def turn_position(i: int, transitions: list[int]) -> float:
    """How far through the current turn frame i is: 0 = edge change at its start,
    1 = edge change at its end. NaN before the first or after the last edge change."""
    for a, b in zip(transitions[:-1], transitions[1:]):
        if a <= i <= b:
            return (i - a) / max(1, b - a)
    return np.nan


def turn_position_label(frac: float) -> str:
    if np.isnan(frac):
        return "unknown"
    if frac < 0.2 or frac > 0.8:
        return "at the edge change"
    return "middle of the turn"
