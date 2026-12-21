"""Step 1: find and follow one skier through a clip (a box per frame).

A general object detector (EfficientDet-Lite2, "person" class) is run on a
search window around where the skier was last seen. The window is cropped and
enlarged, so small, far-away skiers are still found. When the detector misses,
the box coasts on its last speed for a few frames before the track is marked
lost. Tracking runs forward and backward from a start frame, so the skier can
be picked where they are easiest to see (in the app: the instructor taps them).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision


@dataclass
class Box:
    cx: float
    cy: float
    w: float
    h: float

    def xyxy(self):
        return (self.cx - self.w / 2, self.cy - self.h / 2, self.cx + self.w / 2, self.cy + self.h / 2)


def iou(a: Box, b: Box) -> float:
    ax0, ay0, ax1, ay1 = a.xyxy()
    bx0, by0, bx1, by1 = b.xyxy()
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / (a.w * a.h + b.w * b.h - inter + 1e-9)


class PersonDetector:
    def __init__(self, model_path: str, score_threshold: float = 0.15):
        self.det = vision.ObjectDetector.create_from_options(
            vision.ObjectDetectorOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                score_threshold=score_threshold,
                category_allowlist=["person"],
                max_results=15,
            )
        )

    def detect(self, frame_bgr: np.ndarray, window=None, out_size: int = 640):
        """Return [(Box, score)] in full-frame pixels. `window` = (x0, y0, x1, y1)."""
        H, W = frame_bgr.shape[:2]
        if window is None:
            x0, y0, x1, y1 = 0, 0, W, H
        else:
            x0, y0, x1, y1 = [int(round(v)) for v in window]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(W, x1), min(H, y1)
        crop = frame_bgr[y0:y1, x0:x1]
        if crop.size == 0:
            return []
        scale = out_size / max(crop.shape[:2])
        if scale > 1.0:  # enlarge small windows so tiny skiers become detectable
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        else:
            scale = 1.0
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        res = self.det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        out = []
        for d in res.detections:
            bb = d.bounding_box
            w, h = bb.width / scale, bb.height / scale
            cx = x0 + (bb.origin_x + bb.width / 2) / scale
            cy = y0 + (bb.origin_y + bb.height / 2) / scale
            out.append((Box(cx, cy, w, h), d.categories[0].score))
        return out


def _search_window(box: Box, W: int, H: int, factor: float = 2.6, min_side: float = 300):
    side = max(min_side, factor * max(box.w, box.h))
    return (box.cx - side / 2, box.cy - side / 2, box.cx + side / 2, box.cy + side / 2)


def _pick(cands, pred: Box, prev: Box):
    """Choose the detection that best continues the track, or None."""
    best, best_cost = None, 1e9
    size = max(prev.w, prev.h)
    for b, s in cands:
        dist = np.hypot(b.cx - pred.cx, b.cy - pred.cy) / size
        size_ratio = max(b.h, 1) / max(prev.h, 1)
        if dist > 0.9 or not (0.55 < size_ratio < 1.8):
            continue
        cost = dist - 0.6 * iou(b, pred) - 0.3 * s + 0.4 * abs(np.log(size_ratio))
        if cost < best_cost:
            best, best_cost = b, cost
    return best


def track(frames: list[np.ndarray], detector: PersonDetector, start_frame: int, start_point=None,
          max_coast: int = 8) -> tuple[list[Box | None], list[str]]:
    """Track one skier. start_point = (x, y) as fractions of the frame; None picks the largest person."""
    H, W = frames[0].shape[:2]
    n = len(frames)
    cands = detector.detect(frames[start_frame])
    if start_point is not None:
        px, py = start_point[0] * W, start_point[1] * H
        # tiled, enlarged search around the tap so a tiny skier is found
        local = detector.detect(frames[start_frame], (px - 200, py - 200, px + 200, py + 200))
        cands = cands + local
        cands.sort(key=lambda bs: np.hypot(bs[0].cx - px, bs[0].cy - py))
    else:
        cands.sort(key=lambda bs: -bs[0].w * bs[0].h)
    if not cands:
        raise RuntimeError("No skier found on the start frame")
    boxes: list[Box | None] = [None] * n
    status = ["lost"] * n
    boxes[start_frame] = cands[0][0]
    status[start_frame] = "detected"

    for direction in (1, -1):
        prev = boxes[start_frame]
        vel = np.zeros(2)
        coast = 0
        i = start_frame + direction
        while 0 <= i < n:
            pred = Box(prev.cx + vel[0], prev.cy + vel[1], prev.w, prev.h)
            found = _pick(detector.detect(frames[i], _search_window(pred, W, H)), pred, prev)
            if found is not None:
                newv = np.array([found.cx - prev.cx, found.cy - prev.cy])
                vel = 0.6 * vel + 0.4 * newv
                # damp size changes; detector boxes flicker
                found = Box(found.cx, found.cy, 0.5 * prev.w + 0.5 * found.w, 0.5 * prev.h + 0.5 * found.h)
                boxes[i], status[i], prev, coast = found, "detected", found, 0
            else:
                coast += 1
                if coast > max_coast:
                    break
                boxes[i], status[i], prev = pred, "predicted", pred
            i += direction
    return boxes, status


def smooth_boxes(boxes: list[Box | None], radius: int = 3) -> list[Box | None]:
    """Centred moving average over tracked frames, to keep the pose crop steady."""
    out: list[Box | None] = []
    for i, b in enumerate(boxes):
        if b is None:
            out.append(None)
            continue
        nb = [boxes[j] for j in range(max(0, i - radius), min(len(boxes), i + radius + 1)) if boxes[j] is not None]
        out.append(Box(*(float(np.mean([getattr(x, k) for x in nb])) for k in ("cx", "cy", "w", "h"))))
    return out
