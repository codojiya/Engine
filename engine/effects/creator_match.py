"""Creator Match Engine (Phase 3): scene-normalized reference color grading + reusable LUTs.

Extracts exposure-normalized tone curve, WB/color temperature shift, Lab chroma stats,
contrast & saturation from a reference image/frame, and applies them with skin-tone
protection and adjustable intensity (0.0 - 1.0).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from engine.effects.color_grade import generate_cube_lut, skin_tone_mask
from engine.pipeline.nodes import BoundedBufferPool, FrameContext, PipelineNode


@dataclass
class CreatorMatchProfile:
    name: str
    ref_path: str
    ref_luma_p5: float
    ref_luma_p50: float
    ref_luma_p95: float
    ref_contrast_std: float
    ref_mean_saturation: float
    ref_wb_gains_bgr: List[float]
    ref_lab_mean_ab: List[float]  # [a_mean, b_mean]
    ref_lab_std_ab: List[float]   # [a_std, b_std]
    intensity: float = 0.70
    skin_protect: float = 0.75

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "CreatorMatchProfile":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def analyze_reference_image(ref_path: str | Path, name: str = "custom_match") -> CreatorMatchProfile:
    fp = Path(ref_path)
    if not fp.exists():
        raise FileNotFoundError(f"Reference image not found: {fp}")
    img = cv2.imread(str(fp))
    if img is None:
        raise RuntimeError(f"Failed to decode reference image: {fp}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    p5, p50, p95 = np.percentile(gray, [5, 50, 95])
    c_std = float(np.std(gray))

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat_mean = float(np.mean(hsv[:, :, 1]))

    # Robust WB excluding pure blacks & clipped highlights
    valid = (gray > 20) & (gray < 235)
    if np.count_nonzero(valid) >= 100:
        mb = float(np.mean(img[:, :, 0][valid]))
        mg = float(np.mean(img[:, :, 1][valid]))
        mr = float(np.mean(img[:, :, 2][valid]))
        avg = (mb + mg + mr) / 3.0 if (mb + mg + mr) > 0 else 1.0
        wb_gains = [round(max(0.82, min(1.22, avg / max(c, 1.0))), 4) for c in (mb, mg, mr)]
    else:
        wb_gains = [1.0, 1.0, 1.0]

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    a_mu, b_mu = float(np.mean(lab[:, :, 1])), float(np.mean(lab[:, :, 2]))
    a_sd, b_sd = max(2.0, float(np.std(lab[:, :, 1]))), max(2.0, float(np.std(lab[:, :, 2])))

    return CreatorMatchProfile(
        name=name,
        ref_path=str(fp.resolve()),
        ref_luma_p5=round(float(p5), 2),
        ref_luma_p50=round(float(p50), 2),
        ref_luma_p95=round(float(p95), 2),
        ref_contrast_std=round(c_std, 2),
        ref_mean_saturation=round(sat_mean, 2),
        ref_wb_gains_bgr=wb_gains,
        ref_lab_mean_ab=[round(a_mu, 3), round(b_mu, 3)],
        ref_lab_std_ab=[round(a_sd, 3), round(b_sd, 3)],
    )


def build_creator_match_lut_u8(
    profile: CreatorMatchProfile,
    src_p50: float,
    src_contrast_std: float,
    intensity: float = 0.70,
) -> np.ndarray:
    """Precompute fast uint8 1D exposure-normalized tone LUT matching reference contrast."""
    s = max(0.0, min(1.0, float(intensity)))
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    # Exposure-normalized shift clamped conservatively (±0.15)
    luma_shift = max(-0.15, min(0.15, (profile.ref_luma_p50 - src_p50) / 255.0 * 0.55)) * s
    y = np.clip(x + luma_shift * np.clip(4.0 * x * (1.0 - x), 0.1, 1.0), 0.0, 1.0)
    # Adaptive contrast ratio clamped [0.88, 1.18]
    c_ratio = max(0.88, min(1.18, profile.ref_contrast_std / max(src_contrast_std, 10.0)))
    eff_c = 1.0 + (c_ratio - 1.0) * s * 0.6
    y = np.clip((y - 0.5) * eff_c + 0.5, 0.0, 1.0)
    return np.clip(y * 255.0, 0, 255).astype(np.uint8)


def apply_creator_match_frame(
    frame_bgr: np.ndarray,
    profile: CreatorMatchProfile,
    tone_lut_u8: np.ndarray,
    intensity: float = 0.70,
) -> np.ndarray:
    """Fast uint8/LUT Creator Match with skin-tone protection."""
    s = max(0.0, min(1.0, float(intensity)))
    if s < 1e-4:
        return frame_bgr
    # 1. Exposure-normalized 1D tone LUT
    out = cv2.LUT(frame_bgr, tone_lut_u8)

    # 2. Gentle WB/color-temp shift via per-channel LUT (zero float32 full-frame allocations!)
    blended_gains = [1.0 + (g - 1.0) * s * 0.6 for g in profile.ref_wb_gains_bgr]
    ch_lut = np.empty((1, 256, 3), dtype=np.uint8)
    base = np.arange(256, dtype=np.float32)
    for c in range(3):
        ch_lut[0, :, c] = np.clip(base * blended_gains[c], 0, 255).astype(np.uint8)
    out = cv2.LUT(out, ch_lut)

    # 3. Skin-tone-aware subtle a/b Lab chroma shift
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    a_cur = float(np.mean(lab[:, :, 1]))
    b_cur = float(np.mean(lab[:, :, 2]))
    da = max(-10.0, min(10.0, (profile.ref_lab_mean_ab[0] - a_cur) * s * 0.45))
    db = max(-10.0, min(10.0, (profile.ref_lab_mean_ab[1] - b_cur) * s * 0.45))
    if abs(da) > 0.25 or abs(db) > 0.25:
        skin = skin_tone_mask(out, blur_ksize=9)
        prot = 1.0 - skin * profile.skin_protect
        lab_a = np.clip(lab[:, :, 1].astype(np.float32) + da * prot, 0, 255).astype(np.uint8)
        lab_b = np.clip(lab[:, :, 2].astype(np.float32) + db * prot, 0, 255).astype(np.uint8)
        lab[:, :, 1] = lab_a
        lab[:, :, 2] = lab_b
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return out


def export_match_cube_lut(
    profile: CreatorMatchProfile,
    out_path: str | Path,
    *,
    src_p50: float = 128.0,
    src_contrast_std: float = 50.0,
    intensity: float = 0.70,
    size: int = 17,
) -> Path:
    """Export a reusable 3D .cube LUT encoding this Creator Match profile."""
    tone_lut = build_creator_match_lut_u8(profile, src_p50, src_contrast_std, intensity)
    return generate_cube_lut(
        out_path,
        lambda arr: apply_creator_match_frame(arr, profile, tone_lut, intensity),
        size=size,
        title=f"CreatorMatch_{profile.name}",
    )


class CreatorMatchNode(PipelineNode):
    """Pipeline node applying a CreatorMatchProfile with cached tone LUT."""

    name = "creator_match"

    def __init__(self, profile: CreatorMatchProfile, intensity: Optional[float] = None) -> None:
        self.profile = profile
        self.intensity = float(profile.intensity if intensity is None else intensity)
        self._tone_lut: Optional[np.ndarray] = None

    def process(self, ctx: FrameContext, pool: BoundedBufferPool) -> FrameContext:
        if self.intensity < 1e-4:
            return ctx
        if self._tone_lut is None:
            self._tone_lut = build_creator_match_lut_u8(
                self.profile,
                ctx.artifacts.luma_p50_avg,
                ctx.artifacts.contrast_std,
                self.intensity,
            )
        ctx.frame_bgr = apply_creator_match_frame(ctx.frame_bgr, self.profile, self._tone_lut, self.intensity)
        return ctx
