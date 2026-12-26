"""Stage 8 subject-mask compositing, aperture bokeh blur, FG/BG colour split, and relighting presets.

Note: Neural matting / monocular depth estimation requires licence-reviewed ONNX weights in
`E:\\CreatorEngine\\models\\`. All effects below operate on a real float32 [0, 1] subject mask
and are OFF by default (awaiting visual approval).
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

LIGHTING_PRESETS: Tuple[str, ...] = (
    "none",
    "sunlight",
    "window",
    "studio",
    "golden_hour",
    "fill",
    "rim",
)


def make_radial_subject_mask(h: int, w: int, center_xy: Tuple[float, float] | None = None, rx_frac: float = 0.25, ry_frac: float = 0.4) -> np.ndarray:
    """Create a smooth elliptical fallback mask [0, 1] when no neural segmentation model is loaded."""
    cx = w * 0.5 if center_xy is None else float(center_xy[0])
    cy = h * 0.52 if center_xy is None else float(center_xy[1])
    yy, xx = np.ogrid[:h, :w]
    rx = max(1.0, w * rx_frac)
    ry = max(1.0, h * ry_frac)
    dist = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    mask = np.clip(1.4 - dist, 0.0, 1.0).astype(np.float32)
    return np.clip(cv2.GaussianBlur(mask, (31, 31), 0), 0.0, 1.0)


def apply_aperture_bokeh(
    frame_bgr: np.ndarray,
    subject_mask: np.ndarray,
    f_stop: float = 2.8,
    strength: float = 0.0,
) -> np.ndarray:
    """Apply background blur controlled by simulated aperture f-stop (lower f-stop = stronger blur)."""
    s = max(0.0, min(1.0, float(strength)))
    if s < 1e-4:
        return frame_bgr.copy()
    f = max(1.2, min(16.0, float(f_stop)))
    # Stronger blur at f/1.4, minimal at f/16
    blur_radius = int(round((16.0 / f) * 3.0 * s))
    if blur_radius < 1:
        return frame_bgr.copy()
    k = blur_radius * 2 + 1
    k = min(k, 61)
    bg_blur = cv2.GaussianBlur(frame_bgr, (k, k), 0)
    m = np.clip(subject_mask, 0.0, 1.0).astype(np.float32)[:, :, None]
    out = frame_bgr.astype(np.float32) * m + bg_blur.astype(np.float32) * (1.0 - m)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_fg_bg_color(
    frame_bgr: np.ndarray,
    subject_mask: np.ndarray,
    fg_tint_bgr: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    bg_tint_bgr: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    bg_saturation: float = 1.0,
    strength: float = 0.0,
) -> np.ndarray:
    """Independent foreground/background colour grading and background saturation."""
    s = max(0.0, min(1.0, float(strength)))
    if s < 1e-4:
        return frame_bgr.copy()
    f = frame_bgr.astype(np.float32)
    fg = f * np.array(fg_tint_bgr, dtype=np.float32)

    bg = f * np.array(bg_tint_bgr, dtype=np.float32)
    if abs(bg_saturation - 1.0) > 1e-3:
        bg_u8 = np.clip(bg, 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(bg_u8, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * max(0.0, bg_saturation), 0, 255)
        bg = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    m = np.clip(subject_mask, 0.0, 1.0).astype(np.float32)[:, :, None]
    comp = fg * m + bg * (1.0 - m)
    out = f * (1.0 - s) + comp * s
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_lighting_preset(
    frame_bgr: np.ndarray,
    subject_mask: np.ndarray,
    preset: str = "none",
    strength: float = 0.0,
) -> np.ndarray:
    """Apply directional/stylized lighting presets (sunlight, window, studio, golden_hour, fill, rim)."""
    key = preset.strip().lower()
    if key not in LIGHTING_PRESETS:
        raise ValueError(f"Unknown lighting preset: {preset!r}. Valid: {LIGHTING_PRESETS}")
    s = max(0.0, min(1.0, float(strength)))
    if key == "none" or s < 1e-4:
        return frame_bgr.copy()

    h, w = frame_bgr.shape[:2]
    m = np.clip(subject_mask, 0.0, 1.0).astype(np.float32)
    f = frame_bgr.astype(np.float32) / 255.0

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / max(1.0, w - 1.0)
    yn = yy / max(1.0, h - 1.0)

    if key == "sunlight":
        grad = np.clip(1.2 - 0.8 * xn - 0.5 * yn, 0.0, 1.0)[:, :, None]
        color = np.array([0.85, 0.98, 1.15], dtype=np.float32)
        out = f + (grad * color * 0.28 * s)
    elif key == "window":
        grad = np.clip(1.0 - xn * 1.4, 0.0, 1.0)[:, :, None]
        color = np.array([1.08, 1.04, 0.96], dtype=np.float32)
        out = f + (grad * color * 0.24 * s) * (0.4 + 0.6 * m[:, :, None])
    elif key == "studio":
        key_light = (0.35 + 0.65 * m[:, :, None]) * np.array([1.02, 1.02, 1.02], dtype=np.float32)
        bg_dim = (1.0 - m[:, :, None]) * (0.18 * s)
        out = f * (1.0 + 0.18 * s * key_light) - bg_dim * 0.5
    elif key == "golden_hour":
        grad = np.clip(1.1 - 0.9 * (1.0 - xn) - 0.3 * yn, 0.0, 1.0)[:, :, None]
        color = np.array([0.70, 0.92, 1.25], dtype=np.float32)
        out = f + grad * color * 0.26 * s
    elif key == "fill":
        luma = (0.114 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.299 * f[:, :, 2])[:, :, None]
        shadow_w = np.clip(1.0 - luma * 1.8, 0.0, 1.0)
        out = f + shadow_w * (0.22 * s) * (0.3 + 0.7 * m[:, :, None])
    elif key == "rim":
        grad_x = cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=5)
        grad_y = cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=5)
        edge = np.clip(np.hypot(grad_x, grad_y), 0.0, 1.0)[:, :, None]
        out = f + edge * np.array([1.05, 1.05, 1.1], dtype=np.float32) * (0.45 * s)
    else:
        out = f

    return np.clip(out * 255.0, 0, 255).astype(np.uint8)
