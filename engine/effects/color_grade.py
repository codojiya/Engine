"""Stage 3 colour grading: reference analysis, Lab colour match, adaptive 3D .cube LUT,
skin-tone protection, contrast, shadow/highlight balance, selective colour, saturation,
tone mapping roll-off, film style and deterministic grain.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class ReferenceStats:
    lab_mean: List[float]
    lab_std: List[float]
    luma_p5: float
    luma_p50: float
    luma_p95: float
    mean_saturation: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def analyze_reference(frame_bgr: np.ndarray) -> ReferenceStats:
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    l_mean = [round(float(np.mean(lab[:, :, c])), 3) for c in range(3)]
    l_std = [round(max(1.0, float(np.std(lab[:, :, c]))), 3) for c in range(3)]
    return ReferenceStats(
        lab_mean=l_mean,
        lab_std=l_std,
        luma_p5=round(float(np.percentile(gray, 5)), 2),
        luma_p50=round(float(np.percentile(gray, 50)), 2),
        luma_p95=round(float(np.percentile(gray, 95)), 2),
        mean_saturation=round(float(np.mean(hsv[:, :, 1])), 2),
    )


def skin_tone_mask(frame_bgr: np.ndarray, blur_ksize: int = 15) -> np.ndarray:
    """Soft [0, 1] skin-tone protection mask in YCrCb space."""
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    lower = np.array([20, 133, 77], dtype=np.uint8)
    upper = np.array([250, 173, 127], dtype=np.uint8)
    raw = cv2.inRange(ycrcb, lower, upper).astype(np.float32) / 255.0
    k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    return np.clip(cv2.GaussianBlur(raw, (k, k), 0), 0.0, 1.0)


def apply_color_match(
    src_bgr: np.ndarray,
    ref_stats: ReferenceStats,
    strength: float = 0.0,
    skin_protect: float = 0.7,
) -> np.ndarray:
    """Reinhard Lab colour transfer with optional skin-tone protection."""
    s = max(0.0, min(1.0, float(strength)))
    if s < 1e-4:
        return src_bgr.copy()
    sp = max(0.0, min(1.0, float(skin_protect)))

    lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    matched = np.empty_like(lab)
    for c in range(3):
        mu_s = float(np.mean(lab[:, :, c]))
        sd_s = max(1.0, float(np.std(lab[:, :, c])))
        mu_r = float(ref_stats.lab_mean[c])
        sd_r = max(1.0, float(ref_stats.lab_std[c]))
        # Limit std ratio to avoid extreme contrast blow-up
        ratio = max(0.5, min(1.8, sd_r / sd_s))
        matched[:, :, c] = (lab[:, :, c] - mu_s) * ratio + mu_r

    matched = np.clip(matched, 0, 255).astype(np.uint8)
    matched_bgr = cv2.cvtColor(matched, cv2.COLOR_LAB2BGR).astype(np.float32)
    src_f = src_bgr.astype(np.float32)

    if sp > 0:
        skin = skin_tone_mask(src_bgr)[:, :, None]
        weight = s * (1.0 - sp * skin)
    else:
        weight = s

    out = src_f * (1.0 - weight) + matched_bgr * weight
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_grade(
    frame_bgr: np.ndarray,
    *,
    contrast: float = 0.0,
    shadows: float = 0.0,
    highlights: float = 0.0,
    saturation: float = 0.0,
    selective_hue_range: Optional[Tuple[int, int]] = None,
    selective_sat_delta: float = 0.0,
    rolloff: float = 0.0,
    film_style: str = "none",
    grain: float = 0.0,
    grain_seed: int = 42,
    skin_protect: float = 0.5,
) -> np.ndarray:
    """Apply full creator grade pipeline to a single BGR frame."""
    f = frame_bgr.astype(np.float32) / 255.0

    # 1. Shadow / highlight balance
    if abs(shadows) > 1e-4 or abs(highlights) > 1e-4:
        luma = 0.114 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.299 * f[:, :, 2]
        sh_mask = np.clip(1.0 - luma * 2.0, 0.0, 1.0)[:, :, None]
        hi_mask = np.clip((luma - 0.5) * 2.0, 0.0, 1.0)[:, :, None]
        f = f + sh_mask * (shadows * 0.25) + hi_mask * (highlights * 0.25)
        f = np.clip(f, 0.0, 1.0)

    # 2. Contrast (pivot around 0.5)
    if abs(contrast) > 1e-4:
        c_factor = 1.0 + contrast * 0.6
        f = np.clip((f - 0.5) * c_factor + 0.5, 0.0, 1.0)

    # 3. Film style subtle tonal offset (BGR)
    styles = {
        "none": (0.0, 0.0, 0.0),
        "warm_film": (-0.025, 0.005, 0.03),
        "cool_cinema": (0.03, 0.005, -0.025),
        "crisp_neutral": (0.0, 0.0, 0.0),
    }
    if film_style in styles and film_style != "none":
        b_off, g_off, r_off = styles[film_style]
        offset = np.array([b_off, g_off, r_off], dtype=np.float32)
        f = np.clip(f + offset, 0.0, 1.0)

    # 4. Filmic highlight roll-off / tone mapping
    if rolloff > 1e-4:
        k = max(0.0, min(1.0, rolloff))
        filmic = (f * (2.51 * f + 0.03)) / (f * (2.43 * f + 0.59) + 0.14)
        filmic = np.clip(filmic, 0.0, 1.0)
        f = f * (1.0 - k * 0.6) + filmic * (k * 0.6)

    out_u8 = np.clip(f * 255.0, 0, 255).astype(np.uint8)

    # 5. Global & selective saturation with skin-tone protection
    if abs(saturation) > 1e-4 or (selective_hue_range is not None and abs(selective_sat_delta) > 1e-4):
        hsv = cv2.cvtColor(out_u8, cv2.COLOR_BGR2HSV).astype(np.float32)
        sat_orig = hsv[:, :, 1].copy()
        sat_new = sat_orig.copy()
        if abs(saturation) > 1e-4:
            sat_new = sat_new * max(0.0, 1.0 + saturation)
        if selective_hue_range is not None and abs(selective_sat_delta) > 1e-4:
            h_lo, h_hi = selective_hue_range
            hue = hsv[:, :, 0]
            sel = (hue >= h_lo) & (hue <= h_hi)
            sat_new = np.where(sel, sat_new * max(0.0, 1.0 + selective_sat_delta), sat_new)
        if skin_protect > 0:
            skin = skin_tone_mask(out_u8)
            sat_new = sat_orig * (skin * skin_protect) + sat_new * (1.0 - skin * skin_protect)
        hsv[:, :, 1] = np.clip(sat_new, 0, 255)
        out_u8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # 6. Deterministic film grain
    if grain > 1e-4:
        rng = np.random.default_rng(grain_seed)
        sigma = max(0.0, min(1.0, grain)) * 12.0
        noise = rng.normal(0.0, sigma, size=out_u8.shape[:2]).astype(np.float32)[:, :, None]
        out_u8 = np.clip(out_u8.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return out_u8


def generate_cube_lut(
    out_path: str | Path,
    grade_fn: Callable[[np.ndarray], np.ndarray],
    size: int = 17,
    title: str = "CreatorEngineAdaptiveLUT",
) -> Path:
    """Export a real 3D .cube LUT file compatible with FFmpeg `lut3d`."""
    if size < 2 or size > 65:
        raise ValueError("LUT size must be between 2 and 65.")
    grid = np.linspace(0.0, 255.0, size, dtype=np.float32)
    # Build image containing all (R, G, B) lattice entries; .cube iterates R fastest, then G, then B
    entries = []
    for b in grid:
        for g in grid:
            for r in grid:
                entries.append((b, g, r))
    arr = np.array(entries, dtype=np.uint8).reshape(1, len(entries), 3)
    graded = grade_fn(arr).reshape(-1, 3).astype(np.float32) / 255.0

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f'TITLE "{title}"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    for b_val, g_val, r_val in graded:
        lines.append(f"{r_val:.6f} {g_val:.6f} {b_val:.6f}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
