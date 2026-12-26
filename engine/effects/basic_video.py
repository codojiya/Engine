"""Stage 2 core video effects: exposure, white balance, highlight recovery, denoise, sharpen.

All effects are deterministic, seek-safe, and OFF by default in plans.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import cv2
import numpy as np


def apply_exposure(frame_bgr: np.ndarray, ev: float = 0.0, strength: float = 1.0) -> np.ndarray:
    """Apply smooth exposure adjustment in stops (EV)."""
    eff_ev = float(ev) * max(0.0, min(1.0, float(strength)))
    if abs(eff_ev) < 1e-4:
        return frame_bgr.copy()
    gain = 2.0 ** eff_ev
    f = frame_bgr.astype(np.float32) / 255.0
    # Soft highlight roll-off to avoid hard clipping
    out = f * gain
    out = out / (1.0 + np.maximum(0.0, out - 1.0) * 0.5)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def apply_white_balance(frame_bgr: np.ndarray, gains_bgr: Optional[List[float]] = None, strength: float = 1.0) -> np.ndarray:
    """Apply white balance gains (grey-world auto if gains_bgr omitted)."""
    s = max(0.0, min(1.0, float(strength)))
    if s < 1e-4:
        return frame_bgr.copy()
    f = frame_bgr.astype(np.float32)
    if gains_bgr is None:
        means = [float(np.mean(f[:, :, c])) for c in range(3)]
        avg = sum(means) / 3.0
        gains = [max(0.7, min(1.4, avg / max(m, 1.0))) for m in means]
    else:
        gains = [float(g) for g in gains_bgr]
    blended = [1.0 + (g - 1.0) * s for g in gains]
    out = np.empty_like(f)
    for c in range(3):
        out[:, :, c] = f[:, :, c] * blended[c]
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_highlight_recovery(frame_bgr: np.ndarray, strength: float = 0.0, threshold: float = 0.72) -> np.ndarray:
    """Soft-knee highlight compression keeping shadows/midtones natural."""
    s = max(0.0, min(1.0, float(strength)))
    if s < 1e-4:
        return frame_bgr.copy()
    f = frame_bgr.astype(np.float32) / 255.0
    over = np.maximum(0.0, f - threshold)
    compressed = threshold + over / (1.0 + over * (2.5 * s))
    out = np.where(f > threshold, compressed, f)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def apply_denoise_frame(frame_bgr: np.ndarray, strength: float = 0.0) -> np.ndarray:
    """Spatial edge-preserving denoise (fastNlMeansDenoisingColored)."""
    s = max(0.0, min(1.0, float(strength)))
    if s < 1e-4:
        return frame_bgr.copy()
    h = 2.0 + s * 8.0
    return cv2.fastNlMeansDenoisingColored(frame_bgr, None, h, h, 7, 21)


def apply_sharpen_frame(frame_bgr: np.ndarray, strength: float = 0.0, sigma: float = 1.2) -> np.ndarray:
    """Unsharp mask sharpening."""
    s = max(0.0, min(1.0, float(strength)))
    if s < 1e-4:
        return frame_bgr.copy()
    blurred = cv2.GaussianBlur(frame_bgr, (0, 0), sigmaX=sigma)
    amount = s * 1.2
    out = cv2.addWeighted(frame_bgr, 1.0 + amount, blurred, -amount, 0)
    return np.clip(out, 0, 255).astype(np.uint8)


def build_stage2_vf_chain(params: Dict[str, dict]) -> List[str]:
    """Translate enabled Stage 2 effect specs into FFmpeg video filter expressions.

    Supported keys: denoise, exposure, white_balance, highlight_recovery, sharpen.
    Only effects with enabled=True and strength>0 emit filters.
    """
    filters: List[str] = []

    dn = params.get("denoise") or {}
    if dn.get("enabled") and float(dn.get("strength", 0.0)) > 0:
        s = max(0.0, min(1.0, float(dn["strength"])))
        ls = round(1.5 + s * 6.0, 2)
        cs = round(1.0 + s * 4.5, 2)
        lt = round(2.0 + s * 7.0, 2)
        ct = round(1.5 + s * 5.0, 2)
        filters.append(f"hqdn3d={ls}:{cs}:{lt}:{ct}")

    ex = params.get("exposure") or {}
    if ex.get("enabled") and float(ex.get("strength", 0.0)) > 0:
        s = max(0.0, min(1.0, float(ex["strength"])))
        ev = float(ex.get("ev", 0.4)) * s
        gamma = round(max(0.5, min(2.2, 2.0 ** (ev * 0.45))), 3)
        bright = round(max(-0.3, min(0.3, ev * 0.06)), 3)
        filters.append(f"eq=gamma={gamma}:brightness={bright}")

    wb = params.get("white_balance") or {}
    if wb.get("enabled") and float(wb.get("strength", 0.0)) > 0:
        s = max(0.0, min(1.0, float(wb["strength"])))
        gains = wb.get("gains_bgr", [1.0, 1.0, 1.0])
        bg = round(1.0 + (float(gains[0]) - 1.0) * s, 3)
        gg = round(1.0 + (float(gains[1]) - 1.0) * s, 3)
        rg = round(1.0 + (float(gains[2]) - 1.0) * s, 3)
        filters.append(f"colorchannelmixer=rr={rg}:gg={gg}:bb={bg}")

    hr = params.get("highlight_recovery") or {}
    if hr.get("enabled") and float(hr.get("strength", 0.0)) > 0:
        s = max(0.0, min(1.0, float(hr["strength"])))
        top = round(1.0 - 0.14 * s, 3)
        filters.append(f"curves=all='0/0 0.5/0.5 0.78/0.76 1/{top}'")

    sh = params.get("sharpen") or {}
    if sh.get("enabled") and float(sh.get("strength", 0.0)) > 0:
        s = max(0.0, min(1.0, float(sh["strength"])))
        amt = round(0.2 + s * 1.1, 3)
        filters.append(f"unsharp=5:5:{amt}:5:5:0.0")

    return filters
