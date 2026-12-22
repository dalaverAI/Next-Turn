"""Run the whole feasibility test on one clip.

    python run.py CLIP.mp4 OUT_DIR [--start-frame N] [--target X,Y]

Writes to OUT_DIR:
  <name>_tracked.mp4   the clip with the skeleton, head direction, hands and
                       ski lines drawn on, plus a zoomed panel with the numbers
  <name>_frames.csv    every number, every frame
  <name>_summary.json  how well each part was tracked

--target X,Y picks the skier on the start frame, as fractions of the picture
(0,0 = top left). Without it the largest person is used.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import os
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from metrics import (frame_metrics, ski_state, smooth_orientation, turn_lean, turn_position,  # noqa: E402
                     turn_position_label, turn_transitions)
from poles import POLE_VERSION, camera_motion, fill_short_gaps, find_poles, keep_pole_identity, runs, tip_at_snow, tip_motion_states  # noqa: E402
from pose import IDX, PoseRunner, smooth_series  # noqa: E402
from skis import CROP_SHINS, WORK_SHIN, SkiSegmenter, foot_angles, near_frame_ok, ski_lines  # noqa: E402
from tracking import Box, PersonDetector, smooth_boxes, track  # noqa: E402

MODELS = HERE / "models"
DET_MODEL = "efficientdet_lite2.tflite"
POSE_MODEL = "pose_landmarker_heavy.task"
MODEL_URLS = {
    DET_MODEL: "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float32/latest/efficientdet_lite2.tflite",
    POSE_MODEL: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}

# colours (BGR)
C_UPPER = (0, 150, 255)   # shoulders and arms: orange
C_LOWER = (90, 220, 60)   # hips and legs: green
C_TORSO = (200, 200, 200)
C_HEAD = (255, 255, 255)
C_GAZE = (0, 235, 255)    # head direction: yellow
C_HAND = (255, 220, 0)    # hands: light blue
C_JOINT = (60, 60, 255)   # joints: red
SKI_COL = {"parallel": (90, 220, 60), "slightly off": (0, 200, 255), "not parallel": (60, 60, 255),
           "unknown": (180, 180, 180)}

UPPER = [("l_shoulder", "r_shoulder"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
         ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist")]
TORSO = [("l_shoulder", "l_hip"), ("r_shoulder", "r_hip")]
LOWER = [("l_hip", "r_hip"), ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("r_hip", "r_knee"),
         ("r_knee", "r_ankle"), ("l_ankle", "l_heel"), ("l_heel", "l_foot"), ("l_ankle", "l_foot"),
         ("r_ankle", "r_heel"), ("r_heel", "r_foot"), ("r_ankle", "r_foot")]


def ensure_models():
    MODELS.mkdir(exist_ok=True)
    for name, url in MODEL_URLS.items():
        p = MODELS / name
        if not p.exists():
            print(f"downloading {name}")
            subprocess.run(["curl", "-sSfL", "-o", str(p), url], check=True)


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps > 120 or fps < 5:  # screen recordings sometimes report nonsense
        fps = 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    return frames, fps


# ---------------------------------------------------------------- drawing

def _pt(p):
    return int(round(p[0])), int(round(p[1]))


def draw_overlay(f, P, m, skis, th, to_view=lambda p: p):
    """Draw on frame f (in place). P = (33,2) smoothed points; th = line width;
    to_view maps full-frame pixels to f (for the zoomed view)."""
    if np.isnan(P[0, 0]):
        return
    for group, col in ((TORSO, C_TORSO), (UPPER, C_UPPER), (LOWER, C_LOWER)):
        for a, b in group:
            cv2.line(f, _pt(P[IDX[a]]), _pt(P[IDX[b]]), col, th, cv2.LINE_AA)
    for k in ("l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "l_shoulder", "r_shoulder"):
        cv2.circle(f, _pt(P[IDX[k]]), th + 1, C_JOINT, -1, cv2.LINE_AA)
    # hands
    for s in "lr":
        hand = np.mean(P[[IDX[f"{s}_{k}"] for k in ("wrist", "index", "pinky", "thumb")]], axis=0)
        cv2.circle(f, _pt(hand), 2 * th + 2, C_HAND, th, cv2.LINE_AA)
    # head: ring + direction arrow
    ears = (P[IDX["l_ear"]] + P[IDX["r_ear"]]) / 2
    head_r = max(4.0, 0.9 * np.linalg.norm(P[IDX["l_ear"]] - P[IDX["r_ear"]]))
    cv2.circle(f, _pt(ears), int(head_r * 1.15), C_HEAD, max(1, th - 1), cv2.LINE_AA)
    if "head_yaw_vs_camera" in m:
        yaw, pitch = np.radians(m["head_yaw_vs_camera"]), np.radians(m["head_pitch_down"])
        d = np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch)])  # image-plane part of the direction
        L = 3.5 * head_r
        tip = P[IDX["nose"]] + d * L
        cv2.arrowedLine(f, _pt(P[IDX["nose"]]), _pt(tip), C_GAZE, th, cv2.LINE_AA, tipLength=0.3)
    # skis: the line as outlined this frame, coloured by the smoothed check
    status = skis.get("status", "unknown")
    col = SKI_COL[status]
    for s in "lr":
        seg = skis.get(f"{s}_line")
        if seg is None or np.isnan(seg[0]):
            continue
        p0, p1 = np.array(seg[:2]), np.array(seg[2:])
        p0, p1 = to_view(p0), to_view(p1)
        cv2.line(f, _pt(p0), _pt(p1), (0, 0, 0), th + 3, cv2.LINE_AA)
        cv2.line(f, _pt(p0), _pt(p1), col, th + 1, cv2.LINE_AA)
    draw_poles(f, skis, th, to_view)


C_POLE = (255, 120, 230)  # poles: pink-violet


def draw_poles(f, skis, th, to_view=lambda p: p):
    for s in "lr":
        p = skis.get(f"pole_{s}")
        if p is None:
            continue
        g, t = to_view(np.array(p[:2])), to_view(np.array(p[2:]))
        cv2.line(f, _pt(g), _pt(t), (0, 0, 0), th + 2, cv2.LINE_AA)
        cv2.line(f, _pt(g), _pt(t), C_POLE, max(1, th), cv2.LINE_AA)
        if skis.get(f"pole_{s}_planted"):
            cv2.circle(f, _pt(t), 3 * th + 4, (60, 60, 255), -1, cv2.LINE_AA)
            cv2.circle(f, _pt(t), 3 * th + 4, (255, 255, 255), max(1, th // 2), cv2.LINE_AA)
        else:
            cv2.circle(f, _pt(t), th + 2, C_POLE, -1, cv2.LINE_AA)


def _text(img, s, org, scale, col=(255, 255, 255), bold=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), bold + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, bold, cv2.LINE_AA)


def _side(v, pos="left", neg="right"):
    return pos if v >= 0 else neg


MIN_RELIABLE_HEIGHT = 90  # px; below this the pose was often wrong in the test clips


def panel_lines(m, skis, t, status, box=None):
    L = [(f"{t:5.1f} s", (200, 200, 200))]
    if box is not None and box.h < MIN_RELIABLE_HEIGHT and status != "lost":
        L[0] = (f"{t:5.1f} s   SKIER TOO SMALL: numbers unreliable", (60, 60, 255))
    if status == "lost":
        return L + [("Skier not found", (60, 60, 255))]
    if not m:
        return L + [("No body pose this frame", (60, 60, 255))]
    look = "DOWN at skis" if m["head_pitch_down"] > 25 else ("ahead" if m["head_pitch_down"] > -15 else "up")
    L += [
        (f"Head: turned {abs(m['head_turn_vs_chest']):.0f} deg to {_side(m['head_turn_vs_chest'])}", C_GAZE),
        (f"  looking {look} ({m['head_pitch_down']:+.0f} deg)", C_GAZE),
        (f"Shoulders: tilt {abs(m['shoulder_tilt']):.0f} deg, {_side(m['shoulder_tilt'])} up", C_UPPER),
        (f"Hips: tilt {abs(m['hip_tilt']):.0f} deg, {_side(m['hip_tilt'])} up", C_LOWER),
        (f"Hands ahead of chest: L {m['l_hand_forward']:+.1f}  R {m['r_hand_forward']:+.1f}", C_HAND),
        (f"Hands above hips:     L {m['l_hand_height']:+.1f}  R {m['r_hand_height']:+.1f}", C_HAND),
        (f"Hip bend:   L {m['l_hip_bend']:3.0f}  R {m['r_hip_bend']:3.0f}", C_LOWER),
        (f"Knee bend:  L {m['l_knee_bend']:3.0f}  R {m['r_knee_bend']:3.0f}", C_LOWER),
        (f"Ankle bend: L {m['l_ankle_bend']:3.0f}  R {m['r_ankle_bend']:3.0f}", C_LOWER),
    ]
    pl = []
    for s, nm in (("l", "L"), ("r", "R")):
        if skis.get(f"pole_{s}") is None:
            pl.append(f"{nm} not seen")
        else:
            if skis.get(f"pole_{s}_planted"):
                pl.append(f"{nm} PLANTED")
            elif skis.get(f"pole_{s}_dragging"):
                pl.append(f"{nm} low, moving with skier")
            else:
                pl.append(f"{nm} in the air")
    tp = skis.get("turn_pos", np.nan)
    tp_s = "" if np.isnan(tp) else f"  ({turn_position_label(tp)})"
    planted_now = any(skis.get(f"pole_{s}_planted") for s in "lr")
    L.append((f"Poles: {', '.join(pl)}" + (tp_s if planted_now else ""), C_POLE))
    st = skis.get("status", "unknown")
    if st == "unknown":
        L.append(("Skis: not seen clearly", SKI_COL[st]))
    else:
        L.append((f"Skis: {skis['diff']:.0f} deg apart = {st.upper()}", SKI_COL[st]))
    return L


def draw_compass(img, cx, cy, r, m):
    """Top-down view: camera at the bottom. Orange = chest, yellow = head."""
    cv2.circle(img, (cx, cy), r, (90, 90, 90), 1, cv2.LINE_AA)
    _text(img, "camera", (cx - 30, cy + r + 20), 0.5, (160, 160, 160), 1)
    if "chest_yaw_vs_camera" not in m:
        return
    for key, col, k in (("chest_yaw_vs_camera", C_UPPER, 1.0), ("head_yaw_vs_camera", C_GAZE, 0.7)):
        a = np.radians(m[key])
        # yaw 0 = facing the camera = pointing down on the compass
        tip = (int(cx + np.sin(a) * r * k), int(cy + np.cos(a) * r * k))
        cv2.arrowedLine(img, (cx, cy), tip, col, max(3, r // 18), cv2.LINE_AA, tipLength=0.25)


def _zoom(frame, P, m, skis, box, zs):
    """Square close-up of the skier, drawn at its own resolution so lines stay crisp."""
    zoom = np.full((zs, zs, 3), 30, np.uint8)
    if box is None:
        return zoom
    side = 1.25 * max(box.w, box.h)
    s = zs / side
    M = np.array([[s, 0, -(box.cx - side / 2) * s], [0, s, -(box.cy - side / 2) * s]], np.float32)
    zoom = cv2.warpAffine(frame, M, (zs, zs), flags=cv2.INTER_CUBIC, borderValue=(30, 30, 30))
    if not np.isnan(P[0, 0]):
        Pz = P * s + M[:, 2]
        shin = np.linalg.norm(Pz[IDX["l_knee"]] - Pz[IDX["l_ankle"]])
        draw_overlay(zoom, Pz, m, skis, int(np.clip(shin / 20, 2, 5)), to_view=lambda p: p * s + M[:, 2])
    return zoom


def compose(frame, P, m, skis, box, t, status, portrait):
    """Landscape clips -> 1920x1080; portrait clips -> 1080x1170."""
    H, W = frame.shape[:2]
    shin = np.nan if np.isnan(P[0, 0]) else np.linalg.norm(P[IDX["l_knee"]] - P[IDX["l_ankle"]])
    th = int(np.clip((shin if not np.isnan(shin) else 40) / 18, 1, 6))
    f = frame.copy()
    draw_overlay(f, P, m, skis, th)
    if box is not None:
        x0, y0, x1, y1 = box.xyxy()
        cv2.rectangle(f, (int(x0), int(y0)), (int(x1), int(y1)),
                      (255, 255, 255) if status == "detected" else (0, 200, 255), max(2, th // 2))
    lines = panel_lines(m, skis, t, status, box)
    if portrait:
        main = cv2.resize(f, (540, int(H * 540 / W)))
        ch = main.shape[0]
        right = np.full((ch, 540, 3), 25, np.uint8)
        right[:540] = _zoom(frame, P, m, skis, box, 540)
        y = 540 + 36
        for s, col in lines:
            _text(right, s, (12, y), 0.68, col)
            y += 34
        draw_compass(right, 540 - 80, ch - 85, 55, m)
        return np.hstack([main, right])
    canvas = np.full((1080, 1920, 3), 25, np.uint8)
    canvas[:720, :1280] = cv2.resize(f, (1280, 720))
    canvas[:640, 1280:] = _zoom(frame, P, m, skis, box, 640)
    # numbers in two columns under the picture
    half = (len(lines) + 1) // 2
    for col_i, chunk in enumerate((lines[:half], lines[half:])):
        y = 720 + 48
        for s, col in chunk:
            _text(canvas, s, (20 + col_i * 640, y), 0.85, col)
            y += 46
    draw_compass(canvas, 1280 + 320, 640 + 205, 140, m)
    _text(canvas, "seen from above", (1280 + 220, 640 + 40), 0.7, (170, 170, 170), 1)
    _text(canvas, "orange = chest  yellow = head", (1280 + 150, 1080 - 15), 0.6, (170, 170, 170), 1)
    return canvas


# ---------------------------------------------------------------- main

def jitter(points, body_h):
    """Median second difference of points over time, in % of body height."""
    d = points[2:] - 2 * points[1:-1] + points[:-2]
    n = np.linalg.norm(d, axis=-1).mean(axis=-1) / body_h[1:-1]
    return float(np.nanmedian(n) * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--target", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--hide-graphics", action="store_true",
                    help="paint over bright coloured overlays drawn into the video before finding poles")
    ap.add_argument("--reuse", action="store_true", help="reuse saved tracking and pose from a previous run")
    args = ap.parse_args()
    ensure_models()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = args.name or Path(args.video).stem
    t0 = time.time()

    frames, fps = read_frames(args.video)
    n = len(frames)
    H, W = frames[0].shape[:2]
    portrait = H > W
    target = tuple(map(float, args.target.split(","))) if args.target else None

    print(f"{name}: {n} frames at {fps:.1f} fps, {W}x{H}")
    cache = out / f"{name}_raw.npz"
    if args.reuse and cache.exists():
        c = np.load(cache)
        sboxes = [None if np.isnan(b[0]) else Box(*b) for b in c["boxes"]]
        status, img_raw, vis, world = list(c["status"]), c["img"], c["vis"], c["world"]
    else:
        det = PersonDetector(str(MODELS / DET_MODEL))
        boxes, status = track(frames, det, args.start_frame, target)
        sboxes = smooth_boxes(boxes)
        print(f"  tracking done {time.time() - t0:.0f}s")
        img_raw, vis, world = PoseRunner(str(MODELS / POSE_MODEL)).run(frames, sboxes, fps)
        print(f"  pose done {time.time() - t0:.0f}s")
        np.savez_compressed(cache, img=img_raw, vis=vis, world=world, status=np.array(status),
                            boxes=np.array([[b.cx, b.cy, b.w, b.h] if b else [np.nan] * 4 for b in sboxes]))
    img = smooth_series(img_raw, fps, min_cutoff=1.2, beta=0.01)
    world_s = smooth_series(world, fps, min_cutoff=1.2, beta=0.5)

    # skis, per frame, then smoothed over time
    # the slow part (the ski outlines) is cached, so the line fitting can be re-run
    ski_cache = out / f"{name}_skimasks.npz"
    side = int(round(CROP_SHINS * WORK_SHIN))
    if args.reuse and ski_cache.exists():
        c = np.load(ski_cache)
        have, place = c["have"], c["place"]
        masks = np.unpackbits(c["masks"], axis=-1)[..., :side]
    else:
        have = np.zeros(n, bool)
        place = np.full((n, 3), np.nan)
        masks = np.zeros((n, side, side), np.uint8)
        segmenter = SkiSegmenter(MODELS / "yolo11l-seg.pt")
        for i in range(n):
            if np.isnan(img[i, 0, 0]):
                continue
            if not near_frame_ok(img[i], W, H) or sboxes[i] is None or sboxes[i].h < MIN_RELIABLE_HEIGHT:
                continue
            seg = segmenter.mask(frames[i], img[i])
            if seg is not None:
                have[i], masks[i], place[i] = True, seg[0], seg[1:]
        np.savez_compressed(ski_cache, have=have, place=place, masks=np.packbits(masks, axis=-1))
    seg_ang = np.full((n, 2), np.nan)
    seg_line = np.full((n, 2, 4), np.nan)
    foot = np.full((n, 2), np.nan)
    for i in range(n):
        if not np.isnan(img[i, 0, 0]):
            foot[i] = foot_angles(img[i])
        if have[i]:
            res = ski_lines((masks[i], *place[i]), img[i])
            for j, s in enumerate("lr"):
                if res[s] is not None:
                    seg_ang[i, j], _, seg_line[i, j] = res[s]
    seg_s = np.stack([smooth_orientation(seg_ang[:, j], radius=3, min_count=3) for j in range(2)], 1)
    print(f"  skis done {time.time() - t0:.0f}s")

    # poles: found from each hand, short gaps bridged, plants = tip at snow level
    pole_cache = out / f"{name}_poles.npz"
    if args.reuse and pole_cache.exists() and str(np.load(pole_cache)["version"]) == POLE_VERSION:
        pole = np.load(pole_cache)["pole"]
    else:
        pole = np.full((n, 2, 4), np.nan)
        for i in range(n):
            if np.isnan(img_raw[i, 0, 0]) or sboxes[i] is None or sboxes[i].h < MIN_RELIABLE_HEIGHT:
                continue
            # unsmoothed points: the smoothing lags behind fast hands, and the pole
            # search starts at the hand
            res = find_poles(frames[i], img_raw[i], hide_graphics=args.hide_graphics)
            for j, s in enumerate("lr"):
                if res[s] is not None:
                    pole[i, j] = np.r_[res[s][0], res[s][1]]
        np.savez_compressed(pole_cache, pole=pole, version=POLE_VERSION)
    pole_found = ~np.isnan(pole[:, :, 0])
    pole = keep_pole_identity(pole)
    pole_found = ~np.isnan(pole[:, :, 0])
    pole = fill_short_gaps(pole, img_raw)
    # a plant: the tip is down at boot height AND stays put in the snow, i.e. it
    # moves in the picture only with the camera, not with the skier. When the
    # background is too plain to measure the camera (fog), the touch-down is
    # left unjudged rather than guessed.
    at_snow = np.zeros((n, 2), bool)
    for i in range(n):
        for j in range(2):
            if not np.isnan(pole[i, j, 0]):
                at_snow[i, j] = tip_at_snow(img_raw[i], pole[i, j, 2:])
    shin_px = np.array([np.nan if np.isnan(img_raw[i, 0, 0]) else
                        np.mean([np.linalg.norm(img_raw[i, IDX[f"{s}_knee"]] - img_raw[i, IDX[f"{s}_ankle"]]) for s in "lr"])
                        for i in range(n)])
    camera = np.full((n, 2), np.nan)
    near = np.nonzero(at_snow.any(axis=1))[0]
    w_cam = max(1, round(0.1 * fps)) + 3
    for t in sorted({t for i in near for t in range(max(0, i - w_cam), min(n - 1, i + w_cam))}):
        m = camera_motion(frames[t], frames[t + 1], sboxes[t].xyxy() if sboxes[t] is not None else None)
        if m is not None:
            camera[t] = m
    # per frame: is the tip fixed in the snow while the skier moves on?
    boots = np.array([np.mean(img_raw[i, [IDX["l_ankle"], IDX["r_ankle"]]], axis=0) for i in range(n)])
    min_run = max(2, round(0.07 * fps))
    states = np.full((n, 2), "?")
    planted = np.zeros((n, 2), bool)
    unconfirmed = np.zeros((n, 2), bool)
    drags = []
    dragging = np.zeros((n, 2), bool)
    touchdowns = [runs(at_snow[:, j], min_len=min_run, bridge=round(0.15 * fps)) for j in range(2)]
    for j in range(2):
        states[:, j] = tip_motion_states(pole[:, j, 2:], boots, camera, shin_px, fps)
        for a, b in touchdowns[j]:
            st = states[a:b + 1, j]
            if np.all(st == "?"):
                # background too plain to measure the camera pan: can't tell
                unconfirmed[a:b + 1, j] = True
                continue
            for c, d in runs(st == "S", min_len=min_run):
                planted[a + c:a + d + 1, j] = True
            if np.mean(st == "m") >= 0.5 and b - a + 1 >= 0.3 * fps:
                dragging[a:b + 1, j] = True
                drags.append({"pole": "left" if j == 0 else "right",
                              "start_s": round(a / fps, 2), "end_s": round(b / fps, 2)})
    if os.environ.get("POLE_DEBUG"):
        for j in range(2):
            for a, b in touchdowns[j]:
                print("  touchdown", "lr"[j], round(a / fps, 2), round(b / fps, 2), "".join(states[a:b + 1, j]))
    lean = turn_lean(img, fps)
    transitions = turn_transitions(lean, fps)
    plants = []
    for j, s in enumerate("lr"):
        for a, b in runs(planted[:, j], min_len=min_run, bridge=0):
            frac = turn_position(a, transitions)
            plants.append({"pole": "left" if s == "l" else "right", "start_s": round(a / fps, 2),
                                                      "end_s": round(b / fps, 2), "turn_position": None if np.isnan(frac) else round(frac, 2),
                           "when": turn_position_label(frac)})
    plants.sort(key=lambda p: p["start_s"])
    print(f"  poles done {time.time() - t0:.0f}s, {len(plants)} plants")

    rows, metrics_all, ski_all = [], [], []
    for i in range(n):
        m = frame_metrics(img[i], world_s[i], vis[i]) if not np.isnan(img[i, 0, 0]) else {}
        sk = {}
        for j, s in enumerate("lr"):
            sk[f"{s}_angle"] = seg_s[i, j]
            sk[f"{s}_line"] = seg_line[i, j]  # this frame's outline, for drawing
            sk[f"{s}_boot_angle"] = foot[i, j]
        sk["diff"], sk["status"] = ski_state(sk["l_angle"], sk["r_angle"])
        for j, s in enumerate("lr"):
            sk[f"pole_{s}"] = None if np.isnan(pole[i, j, 0]) else pole[i, j]
            sk[f"pole_{s}_planted"] = bool(planted[i, j])
            sk[f"pole_{s}_dragging"] = bool(dragging[i, j])
        sk["turn_pos"] = turn_position(i, transitions)
        metrics_all.append(m)
        ski_all.append(sk)
        row = {"frame": i, "time_s": round(i / fps, 3), "track": status[i]}
        row.update({k: round(v, 2) for k, v in m.items()})
        row.update({"ski_l_angle": round(sk["l_angle"], 1), "ski_r_angle": round(sk["r_angle"], 1),
                    "boot_l_angle": round(sk["l_boot_angle"], 1), "boot_r_angle": round(sk["r_boot_angle"], 1),
                    "skis_apart_deg": round(sk["diff"], 1), "skis": sk["status"],
                    "lean_deg": round(float(lean[i]), 1), "turn_position": round(float(sk["turn_pos"]), 2)})
        for j, s in enumerate("lr"):
            row[f"pole_{s}_tip_x"], row[f"pole_{s}_tip_y"] = (round(float(v), 1) for v in pole[i, j, 2:])
            row[f"pole_{s}_at_snow"] = int(at_snow[i, j])
            row[f"pole_{s}_planted"] = int(planted[i, j])
            row[f"pole_{s}_low_moving"] = int(dragging[i, j])
        for k, nm in enumerate(("nose", "l_shoulder", "r_shoulder", "l_wrist", "r_wrist", "l_hip", "r_hip",
                                "l_knee", "r_knee", "l_ankle", "r_ankle")):
            row[f"{nm}_x"], row[f"{nm}_y"] = (round(float(v), 1) for v in img[i, IDX[nm]])
            row[f"{nm}_vis"] = round(float(vis[i, IDX[nm]]), 2)
        rows.append(row)

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / f"{name}_frames.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # ---- summary
    has_pose = ~np.isnan(img_raw[:, 0, 0])
    groups = {
        "head": ["nose", "l_ear", "r_ear"], "shoulders": ["l_shoulder", "r_shoulder"],
        "hands": ["l_wrist", "r_wrist", "l_index", "r_index"], "hips": ["l_hip", "r_hip"],
        "knees": ["l_knee", "r_knee"], "ankles": ["l_ankle", "r_ankle", "l_heel", "r_heel", "l_foot", "r_foot"],
    }
    body_h = np.linalg.norm(img_raw[:, IDX["nose"]] - (img_raw[:, IDX["l_ankle"]] + img_raw[:, IDX["r_ankle"]]) / 2, axis=1)
    lower = [IDX[k] for k in ("l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")]
    st = [s["status"] for s in ski_all]
    summary = {
        "clip": name, "frames": n, "fps": round(fps, 2),
        "skier_tracked_pct": round(100 * sum(s != "lost" for s in status) / n, 1),
        "skier_detected_pct": round(100 * status.count("detected") / n, 1),
        "pose_found_pct": round(100 * has_pose.mean(), 1),
        "median_skier_height_px": round(float(np.nanmedian([b.h for b in sboxes if b is not None])), 0),
        "skier_big_enough_pct": round(100 * float(np.mean([b is not None and b.h >= MIN_RELIABLE_HEIGHT for b in sboxes])), 1),
        "mean_visibility": {g: round(float(vis[has_pose][:, [IDX[k] for k in ks]].mean()), 2) if has_pose.any() else 0
                            for g, ks in groups.items()},
        "jitter_pct_body_height": {
            "raw": round(jitter(img_raw[:, lower], body_h), 2),
            "smoothed": round(jitter(img[:, lower], body_h), 2),
        },
        "skis": {
            "both_found_pct": round(100 * float(np.mean(~np.isnan(seg_s).any(1))), 1),
            "each_ski_found_pct": [round(100 * float(np.mean(~np.isnan(seg_s[:, j]))), 1) for j in range(2)],
            "status_pct": {k: round(100 * st.count(k) / n, 1) for k in SKI_COL},
        },
        "poles": {
            "found_pct": {"left": round(100 * float(pole_found[:, 0].mean()), 1),
                          "right": round(100 * float(pole_found[:, 1].mean()), 1)},
            "edge_changes_s": [round(t / fps, 2) for t in transitions],
            "tip_down_events": int(sum(len(t) for t in touchdowns)),
            "plants": plants,
            "drags": sorted(drags, key=lambda d: d["start_s"]),
            "touchdowns_not_judged": int(sum(bool(unconfirmed[a, j]) for j in range(2) for a, _ in touchdowns[j])),
        },
        "seconds_to_process": round(time.time() - t0, 1),
    }
    with open(out / f"{name}_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))

    # ---- video
    first = compose(frames[0], img[0], metrics_all[0], ski_all[0], sboxes[0], 0, status[0], portrait)
    h, w = first.shape[:2]
    h, w = h - h % 2, w - w % 2
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                           "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "22",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / f"{name}_tracked.mp4")],
                          stdin=subprocess.PIPE)
    for i in range(n):
        c = compose(frames[i], img[i], metrics_all[i], ski_all[i], sboxes[i], i / fps, status[i], portrait)
        ff.stdin.write(np.ascontiguousarray(c[:h, :w]).tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"  video done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
