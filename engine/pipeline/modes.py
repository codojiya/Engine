"""Phase 8 Production Processing Modes.

Four coherent modes unifying Phases 1-7 on top of the canonical Phase 5 Native baseline:
- `auto_enhance`: Fast default baseline (Phase 5 Native, zero segmentation/depth/neural).
- `creator`: Native Creator + selective Phase 7 `natural_creator` (PP-HumanSeg, zero depth).
- `cinematic`: Native Creator + Phase 7 `soft_cinema` (MODNet + MiDaS-Small depth blur).
- `custom`: Explicit caller control over every canonical pipeline setting.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class ProcessingModeSpec:
    name: str
    label: str
    description: str
    runtime_profile: str
    cinema_preset: str
    seg_backend: str
    seg_stride: int
    enable_depth_blur: bool
    neural_mode: str
    enable_audio_cleanup: bool
    uses_segmentation: bool
    uses_depth: bool
    uses_neural_denoise: bool

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


PRODUCTION_MODES: Dict[str, ProcessingModeSpec] = {
    "auto_enhance": ProcessingModeSpec(
        name="auto_enhance",
        label="Auto Enhance",
        description="Fast production default (Phase 5 Native): adaptive tone, WB, skin protection, motion-gated temporal denoise, 48 kHz audio cleanup. Zero AI segmentation/depth/denoise overhead.",
        runtime_profile="fast",
        cinema_preset="none",
        seg_backend="pphumanseg",
        seg_stride=4,
        enable_depth_blur=False,
        neural_mode="off",
        enable_audio_cleanup=True,
        uses_segmentation=False,
        uses_depth=False,
        uses_neural_denoise=False,
    ),
    "creator": ProcessingModeSpec(
        name="creator",
        label="Creator",
        description="Balanced creator look: Phase 5 Native + selective Phase 7 Natural Creator (lightweight PP-HumanSeg, crisp whites, deep blacks, zero depth blur, neural denoise off).",
        runtime_profile="creator",
        cinema_preset="natural_creator",
        seg_backend="pphumanseg",
        seg_stride=3,
        enable_depth_blur=False,
        neural_mode="off",
        enable_audio_cleanup=True,
        uses_segmentation=True,
        uses_depth=False,
        uses_neural_denoise=False,
    ),
    "cinematic": ProcessingModeSpec(
        name="cinematic",
        label="Cinematic",
        description="Full virtual cinematography: MODNet portrait matting, MiDaS-Small gradual depth blur, soft warm key vs subdued cool background, natural highlight roll-off.",
        runtime_profile="creator",
        cinema_preset="soft_cinema",
        seg_backend="modnet",
        seg_stride=3,
        enable_depth_blur=True,
        neural_mode="off",
        enable_audio_cleanup=True,
        uses_segmentation=True,
        uses_depth=True,
        uses_neural_denoise=False,
    ),
    "custom": ProcessingModeSpec(
        name="custom",
        label="Custom",
        description="Exposes every canonical pipeline control directly (preset, segmentation, depth, lighting, Subject Lock, framing, Creator Match, optional DnCNN, export preset).",
        runtime_profile="creator",
        cinema_preset="none",
        seg_backend="pphumanseg",
        seg_stride=3,
        enable_depth_blur=False,
        neural_mode="off",
        enable_audio_cleanup=True,
        uses_segmentation=False,
        uses_depth=False,
        uses_neural_denoise=False,
    ),
}

MODE_NAMES: Tuple[str, ...] = tuple(PRODUCTION_MODES.keys())


def get_processing_mode(name: str = "auto_enhance") -> ProcessingModeSpec:
    key = name.strip().lower()
    if key not in PRODUCTION_MODES:
        raise ValueError(f"Unknown processing mode: {name!r}. Valid: {MODE_NAMES}")
    return PRODUCTION_MODES[key]


def resolve_mode_defaults(
    mode: str,
    *,
    runtime_profile: Optional[str] = None,
    cinema_preset: Optional[str] = None,
    seg_backend: Optional[str] = None,
    seg_stride: Optional[int] = None,
    enable_depth_blur: Optional[bool] = None,
    neural_mode: Optional[str] = None,
    enable_audio_cleanup: Optional[bool] = None,
) -> Dict[str, object]:
    """Resolve effective canonical options from a mode + any explicit overrides."""
    spec = get_processing_mode(mode)
    return {
        "mode": spec.name,
        "runtime_profile": runtime_profile if runtime_profile is not None else spec.runtime_profile,
        "cinema_preset": cinema_preset if cinema_preset is not None else spec.cinema_preset,
        "seg_backend": seg_backend if seg_backend is not None else spec.seg_backend,
        "seg_stride": int(seg_stride) if seg_stride is not None else spec.seg_stride,
        "enable_depth_blur": bool(enable_depth_blur) if enable_depth_blur is not None else spec.enable_depth_blur,
        "neural_mode": neural_mode if neural_mode is not None else spec.neural_mode,
        "enable_audio_cleanup": bool(enable_audio_cleanup) if enable_audio_cleanup is not None else spec.enable_audio_cleanup,
    }
