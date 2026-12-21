"""Step 2: body points for the tracked skier.

MediaPipe Pose Landmarker (heavy) gives 33 points per frame, including nose,
eyes, ears, shoulders, elbows, wrists, fingers, hips, knees, ankles, heels and
toes, plus a rough 3D version of the same points in metres ("world" points,
centred on the hips). It is run on a square crop around the tracked box, so
the skier always fills the model's input, however far away they are.
"""
from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from tracking import Box

NAMES = [
    "nose", "l_eye_inner", "l_eye", "l_eye_outer", "r_eye_inner", "r_eye", "r_eye_outer",
    "l_ear", "r_ear", "mouth_l", "mouth_r", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
    "l_wrist", "r_wrist", "l_pinky", "r_pinky", "l_index", "r_index", "l_thumb", "r_thumb",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "l_heel", "r_heel",
    "l_foot", "r_foot",
]
IDX = {n: i for i, n in enumerate(NAMES)}
CROP_SIZE = 512


def crop_window(box: Box, W: int, H: int, pad: float = 1.35):
    side = pad * max(box.w, box.h)
    return box.cx - side / 2, box.cy - side / 2, side


def make_crop(frame: np.ndarray, box: Box):
    H, W = frame.shape[:2]
    x0, y0, side = crop_window(box, W, H)
    s = CROP_SIZE / side
    M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], dtype=np.float32)
    crop = cv2.warpAffine(frame, M, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128, 128))
    return crop, (x0, y0, side)


class PoseRunner:
    def __init__(self, model_path: str):
        self.lm = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.3,
                min_pose_presence_confidence=0.3,
                min_tracking_confidence=0.3,
            )
        )

    def run(self, frames, boxes, fps: float):
        """Returns img (n,33,2) px, vis (n,33), world (n,33,3) m; NaN where missing."""
        n = len(frames)
        img = np.full((n, 33, 2), np.nan)
        vis = np.zeros((n, 33))
        world = np.full((n, 33, 3), np.nan)
        for i, (f, b) in enumerate(zip(frames, boxes)):
            if b is None:
                continue
            crop, (x0, y0, side) = make_crop(f, b)
            rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            res = self.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                           int(round(i * 1000 / fps)))
            if not res.pose_landmarks:
                continue
            for k, p in enumerate(res.pose_landmarks[0]):
                img[i, k] = (x0 + p.x * side, y0 + p.y * side)
                vis[i, k] = p.visibility if p.visibility is not None else 0.0
            for k, p in enumerate(res.pose_world_landmarks[0]):
                world[i, k] = (p.x, p.y, p.z)
        return img, vis, world


class OneEuro:
    """One Euro filter (Casiez et al. 2012): smooth when slow, responsive when fast."""

    def __init__(self, fps, min_cutoff=1.5, beta=0.02, d_cutoff=1.0):
        self.fps, self.min_cutoff, self.beta, self.d_cutoff = fps, min_cutoff, beta, d_cutoff
        self.x = self.dx = None

    @staticmethod
    def _alpha(cutoff, fps):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau * fps)

    def __call__(self, x):
        if self.x is None or np.any(np.isnan(self.x)):
            self.x, self.dx = x.copy(), np.zeros_like(x)
            return x
        dx = (x - self.x) * self.fps
        a_d = self._alpha(self.d_cutoff, self.fps)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = self._alpha(cutoff, self.fps)
        self.x = a * x + (1 - a) * self.x
        return self.x


def smooth_series(arr: np.ndarray, fps: float, **kw) -> np.ndarray:
    """Filter (n, k, d) points over time; restarts after any gap."""
    out = np.full_like(arr, np.nan)
    f = OneEuro(fps, **kw)
    for i in range(len(arr)):
        if np.any(np.isnan(arr[i])):
            f = OneEuro(fps, **kw)  # restart after a gap
            continue
        out[i] = f(arr[i])
    return out
