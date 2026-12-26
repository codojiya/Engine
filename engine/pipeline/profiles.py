"""Performance & Quality Profiles for Phase 3 (fast, creator, studio)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict


@dataclass(frozen=True)
class RuntimeProfile:
    name: str
    description: str
    enable_temporal_denoise: bool
    enable_spatial_denoise: bool
    enable_local_contrast: bool
    enable_sharpen: bool
    enable_face_lift: bool
    enable_skin_protect: bool
    sample_stride: int
    max_metric_samples: int
    target_1080p_fps: float
    allow_deblur_default: bool = False
    allow_neural_sr_default: bool = False

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


RUNTIME_PROFILES: Dict[str, RuntimeProfile] = {
    "fast": RuntimeProfile(
        name="fast",
        description="Automated tone/exposure/WB, skin protection, lightweight motion-gated temporal denoise.",
        enable_temporal_denoise=True,
        enable_spatial_denoise=False,
        enable_local_contrast=False,
        enable_sharpen=False,
        enable_face_lift=False,
        enable_skin_protect=True,
        sample_stride=8,
        max_metric_samples=10,
        target_1080p_fps=20.0,
    ),
    "creator": RuntimeProfile(
        name="creator",
        description="Fast + noise-adaptive local contrast, cored detail enhancement, stable face lift, optional Subject Lock.",
        enable_temporal_denoise=True,
        enable_spatial_denoise=False,
        enable_local_contrast=True,
        enable_sharpen=True,
        enable_face_lift=True,
        enable_skin_protect=True,
        sample_stride=6,
        max_metric_samples=12,
        target_1080p_fps=15.0,
    ),
    "studio": RuntimeProfile(
        name="studio",
        description="Creator + gentle edge-preserving spatial denoise + optional confidence-gated deblur/neural SR (slower).",
        enable_temporal_denoise=True,
        enable_spatial_denoise=True,
        enable_local_contrast=True,
        enable_sharpen=True,
        enable_face_lift=True,
        enable_skin_protect=True,
        sample_stride=4,
        max_metric_samples=16,
        target_1080p_fps=5.0,
        allow_deblur_default=True,
        allow_neural_sr_default=False,
    ),
}


def get_runtime_profile(name: str = "creator") -> RuntimeProfile:
    key = name.strip().lower()
    if key not in RUNTIME_PROFILES:
        raise ValueError(f"Unknown runtime profile: {name!r}. Valid: {sorted(RUNTIME_PROFILES.keys())}")
    return RUNTIME_PROFILES[key]
