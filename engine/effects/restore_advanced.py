"""Stage 9 motion deblur (Wiener FFT deconvolution), tiled upscaling, and face detail restoration.

All Stage 9 effects are strictly OFF by default (awaiting visual approval).
Neural weights are not bundled; CPU/DSP fallbacks are explicitly labelled.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def _motion_psf(size: int, angle_deg: float) -> np.ndarray:
    k = max(3, int(size))
    if k % 2 == 0:
        k += 1
    psf = np.zeros((k, k), dtype=np.float32)
    center = k // 2
    rad = np.deg2rad(angle_deg)
    dx = np.cos(rad) * (center - 0.5)
    dy = np.sin(rad) * (center - 0.5)
    x1, y1 = int(round(center - dx)), int(round(center - dy))
    x2, y2 = int(round(center + dx)), int(round(center + dy))
    cv2.line(psf, (x1, y1), (x2, y2), 1.0, 1)
    s = float(np.sum(psf))
    return psf / s if s > 0 else psf


def apply_motion_deblur(
    frame_bgr: np.ndarray,
    strength: float = 0.0,
    angle_deg: float = 0.0,
    kernel_len: int = 9,
    nsr: float = 0.025,
) -> np.ndarray:
    """Regularized Wiener FFT motion deconvolution (classical DSP, offline)."""
    s = max(0.0, min(1.0, float(strength)))
    if s < 1e-4:
        return frame_bgr.copy()
    h, w = frame_bgr.shape[:2]
    psf = _motion_psf(kernel_len, angle_deg)
    psf_pad = np.zeros((h, w), dtype=np.float32)
    kh, kw = psf.shape
    psf_pad[:kh, :kw] = psf
    psf_pad = np.roll(psf_pad, -(kh // 2), axis=0)
    psf_pad = np.roll(psf_pad, -(kw // 2), axis=1)
    H = np.fft.fft2(psf_pad)
    denom = (np.abs(H) ** 2) + max(1e-4, float(nsr))
    wiener = np.conj(H) / denom

    out = np.empty_like(frame_bgr, dtype=np.float32)
    for c in range(3):
        G = np.fft.fft2(frame_bgr[:, :, c].astype(np.float32))
        rec = np.real(np.fft.ifft2(G * wiener))
        out[:, :, c] = rec
    out = np.clip(out, 0, 255)
    blended = frame_bgr.astype(np.float32) * (1.0 - s) + out * s
    return np.clip(blended, 0, 255).astype(np.uint8)


def apply_upscale_tiled(
    frame_bgr: np.ndarray,
    scale: int = 2,
    tile_size: int = 256,
    sharpen: float = 0.15,
) -> Tuple[np.ndarray, str]:
    """Memory-safe tiled Lanczos4 upscale fallback (`lanczos_sharpen_fallback`)."""
    sc = max(1, min(4, int(scale)))
    if sc == 1:
        return frame_bgr.copy(), "identity"
    h, w = frame_bgr.shape[:2]
    out_h, out_w = h * sc, w * sc
    out = np.empty((out_h, out_w, 3), dtype=np.uint8)
    ts = max(64, int(tile_size))
    pad = 8
    for y0 in range(0, h, ts):
        for x0 in range(0, w, ts):
            y1 = min(h, y0 + ts)
            x1 = min(w, x0 + ts)
            py0, px0 = max(0, y0 - pad), max(0, x0 - pad)
            py1, px1 = min(h, y1 + pad), min(w, x1 + pad)
            tile = frame_bgr[py0:py1, px0:px1]
            up = cv2.resize(tile, ((px1 - px0) * sc, (py1 - py0) * sc), interpolation=cv2.INTER_LANCZOS4)
            sy0 = (y0 - py0) * sc
            sx0 = (x0 - px0) * sc
            sy1 = sy0 + (y1 - y0) * sc
            sx1 = sx0 + (x1 - x0) * sc
            out[y0 * sc:y1 * sc, x0 * sc:x1 * sc] = up[sy0:sy1, sx0:sx1]
    if sharpen > 1e-4:
        amt = max(0.0, min(0.8, float(sharpen)))
        blur = cv2.GaussianBlur(out, (0, 0), sigmaX=1.0)
        out = np.clip(cv2.addWeighted(out, 1.0 + amt, blur, -amt, 0), 0, 255).astype(np.uint8)
    return out, "lanczos_sharpen_fallback"


def apply_face_detail_restore(
    frame_bgr: np.ndarray,
    face_bbox: Tuple[int, int, int, int],
    *,
    enabled: bool = False,  # Strictly OFF by default per spec
    strength: float = 0.0,
) -> np.ndarray:
    """Skin-safe micro-contrast face detail boost (OFF by default)."""
    s = max(0.0, min(1.0, float(strength)))
    if not enabled or s < 1e-4:
        return frame_bgr.copy()
    h, w = frame_bgr.shape[:2]
    fx, fy, fw, fh = face_bbox
    x1, y1 = max(0, fx), max(0, fy)
    x2, y2 = min(w, fx + fw), min(h, fy + fh)
    if x2 <= x1 or y2 <= y1:
        return frame_bgr.copy()

    roi = frame_bgr[y1:y2, x1:x2]
    blurred = cv2.GaussianBlur(roi, (0, 0), sigmaX=1.6)
    detail = roi.astype(np.float32) - blurred.astype(np.float32)
    enhanced_roi = np.clip(roi.astype(np.float32) + detail * (s * 0.9), 0, 255).astype(np.uint8)

    mask = np.zeros((h, w), dtype=np.float32)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    cv2.ellipse(mask, (cx, cy), (max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2)), 0, 0, 360, 1.0, -1)
    mask = np.clip(cv2.GaussianBlur(mask, (21, 21), 0), 0.0, 1.0)[:, :, None]

    out = frame_bgr.astype(np.float32).copy()
    roi_full = out.copy()
    roi_full[y1:y2, x1:x2] = enhanced_roi.astype(np.float32)
    comp = out * (1.0 - mask) + roi_full * mask
    return np.clip(comp, 0, 255).astype(np.uint8)
