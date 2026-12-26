"""Stage 7 compression artifact removal (deblocking), lens distortion, and chromatic fringing correction.

All effects are deterministic and OFF by default.
"""

from __future__ import annotations

import cv2
import numpy as np


def apply_deblock(frame_bgr: np.ndarray, strength: float = 0.0) -> np.ndarray:
    """Edge-preserving bilateral smoothing targeting compression blocking/mosquito noise."""
    s = max(0.0, min(1.0, float(strength)))
    if s < 1e-4:
        return frame_bgr.copy()
    d = 5 if s < 0.6 else 7
    sigma_c = 15.0 + s * 45.0
    sigma_s = 15.0 + s * 35.0
    smoothed = cv2.bilateralFilter(frame_bgr, d=d, sigmaColor=sigma_c, sigmaSpace=sigma_s)
    out = cv2.addWeighted(frame_bgr, 1.0 - s * 0.75, smoothed, s * 0.75, 0)
    return np.clip(out, 0, 255).astype(np.uint8)


def build_deblock_vf(strength: float = 0.0) -> str | None:
    s = max(0.0, min(1.0, float(strength)))
    if s < 1e-4:
        return None
    alpha = round(0.05 + s * 0.15, 3)
    beta = round(0.03 + s * 0.10, 3)
    return f"deblock=filter=strong:block=8:alpha={alpha}:beta={beta}"


def apply_lens_correction(frame_bgr: np.ndarray, k1: float = 0.0, k2: float = 0.0) -> np.ndarray:
    """Radial Brown-Conrady lens distortion correction via cv2.undistort."""
    if abs(k1) < 1e-5 and abs(k2) < 1e-5:
        return frame_bgr.copy()
    h, w = frame_bgr.shape[:2]
    f = float(max(w, h))
    cam = np.array([[f, 0.0, w * 0.5], [0.0, f, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([k1, k2, 0.0, 0.0, 0.0], dtype=np.float64)
    return cv2.undistort(frame_bgr, cam, dist)


def apply_chromatic_aberration_fix(
    frame_bgr: np.ndarray,
    red_scale: float = 1.0,
    blue_scale: float = 1.0,
    strength: float = 0.0,
) -> np.ndarray:
    """Radial R/B channel alignment relative to green channel to reduce edge colour fringing."""
    s = max(0.0, min(1.0, float(strength)))
    if s < 1e-4 or (abs(red_scale - 1.0) < 1e-5 and abs(blue_scale - 1.0) < 1e-5):
        return frame_bgr.copy()
    h, w = frame_bgr.shape[:2]
    cx, cy = w * 0.5, h * 0.5

    def _scale_channel(ch: np.ndarray, scale: float) -> np.ndarray:
        eff = 1.0 + (scale - 1.0) * s
        m = np.array([[eff, 0.0, cx * (1.0 - eff)], [0.0, eff, cy * (1.0 - eff)]], dtype=np.float32)
        return cv2.warpAffine(ch, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    b, g, r = cv2.split(frame_bgr)
    b_fix = _scale_channel(b, blue_scale)
    r_fix = _scale_channel(r, red_scale)
    return cv2.merge([b_fix, g, r_fix])
