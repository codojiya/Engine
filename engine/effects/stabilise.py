"""Stage 4 stabilisation, reframing crop math, and localized face exposure."""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np


def estimate_motion(prev_gray: np.ndarray, curr_gray: np.ndarray) -> Tuple[float, float, float]:
    """Estimate (dx, dy, d_angle_rad) between two grayscale frames using optical flow."""
    prev_pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=30, blockSize=3)
    if prev_pts is None or len(prev_pts) < 4:
        return (0.0, 0.0, 0.0)
    curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None)
    if curr_pts is None or status is None:
        return (0.0, 0.0, 0.0)
    idx = np.where(status.flatten() == 1)[0]
    if len(idx) < 4:
        return (0.0, 0.0, 0.0)
    m, _ = cv2.estimateAffinePartial2D(prev_pts[idx], curr_pts[idx])
    if m is None:
        return (0.0, 0.0, 0.0)
    dx = float(m[0, 2])
    dy = float(m[1, 2])
    da = float(np.arctan2(m[1, 0], m[0, 0]))
    return (dx, dy, da)


def smooth_transforms(transforms: List[Tuple[float, float, float]], radius: int = 10) -> List[Tuple[float, float, float]]:
    """Compute compensating (dx, dy, da) transforms to smooth camera trajectory."""
    if not transforms:
        return []
    arr = np.array(transforms, dtype=np.float64)
    trajectory = np.cumsum(arr, axis=0)
    smoothed = np.copy(trajectory)
    for col in range(3):
        vals = trajectory[:, col]
        k = max(1, min(radius, len(vals) // 2))
        if k <= 0:
            continue
        for i in range(len(vals)):
            lo = max(0, i - k)
            hi = min(len(vals), i + k + 1)
            smoothed[i, col] = float(np.mean(vals[lo:hi]))
    diff = smoothed - trajectory
    corrected = arr + diff
    return [(float(r[0]), float(r[1]), float(r[2])) for r in corrected]


def warp_stabilize_frame(
    frame_bgr: np.ndarray,
    dx: float,
    dy: float,
    da: float,
    border_zoom: float = 1.04,
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    m = np.array([
        [np.cos(da), -np.sin(da), dx],
        [np.sin(da), np.cos(da), dy],
    ], dtype=np.float32)
    warped = cv2.warpAffine(frame_bgr, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if border_zoom > 1.0:
        t = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, border_zoom)
        warped = cv2.warpAffine(warped, t, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return warped


def compute_reframe_crop(
    src_w: int,
    src_h: int,
    target_aspect: float,
    center_xy: Optional[Tuple[float, float]] = None,
) -> Tuple[int, int, int, int]:
    """Compute subject-centered crop (x, y, crop_w, crop_h) strictly inside source bounds."""
    if src_w <= 0 or src_h <= 0 or target_aspect <= 0:
        raise ValueError("Source dimensions and target_aspect must be positive.")
    src_aspect = src_w / src_h
    if src_aspect > target_aspect:
        crop_h = src_h
        crop_w = int(round(src_h * target_aspect))
    else:
        crop_w = src_w
        crop_h = int(round(src_w / target_aspect))
    crop_w = max(2, min(src_w, crop_w - (crop_w % 2)))
    crop_h = max(2, min(src_h, crop_h - (crop_h % 2)))

    cx = src_w * 0.5 if center_xy is None else float(center_xy[0])
    cy = src_h * 0.5 if center_xy is None else float(center_xy[1])
    x = int(round(cx - crop_w * 0.5))
    y = int(round(cy - crop_h * 0.5))
    x = max(0, min(src_w - crop_w, x))
    y = max(0, min(src_h - crop_h, y))
    return (x, y, crop_w, crop_h)


def apply_face_exposure(
    frame_bgr: np.ndarray,
    face_bbox: Tuple[int, int, int, int],
    target_luma: float = 135.0,
    strength: float = 0.0,
) -> np.ndarray:
    """Feathered localized exposure lift/balance around tracked face bbox."""
    s = max(0.0, min(1.0, float(strength)))
    if s < 1e-4:
        return frame_bgr.copy()
    h, w = frame_bgr.shape[:2]
    fx, fy, fw, fh = face_bbox
    x1, y1 = max(0, fx), max(0, fy)
    x2, y2 = min(w, fx + fw), min(h, fy + fh)
    if x2 <= x1 or y2 <= y1:
        return frame_bgr.copy()

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    face_luma = max(1.0, float(np.mean(gray[y1:y2, x1:x2])))
    gain = max(0.7, min(1.6, target_luma / face_luma))
    eff_gain = 1.0 + (gain - 1.0) * s

    mask = np.zeros((h, w), dtype=np.float32)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    rx, ry = max(1, (x2 - x1) // 2 + 12), max(1, (y2 - y1) // 2 + 12)
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)
    mask = np.clip(cv2.GaussianBlur(mask, (31, 31), 0), 0.0, 1.0)[:, :, None]

    f = frame_bgr.astype(np.float32)
    lifted = f * eff_gain
    out = f * (1.0 - mask) + lifted * mask
    return np.clip(out, 0, 255).astype(np.uint8)
