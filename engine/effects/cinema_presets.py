"""Phase 6 Adaptive Virtual Cinematographer Presets.

Each preset coordinates exposure, white balance, subject-aware 2D lighting,
skin-tone protection, background treatment, and color grading — NOT arbitrary
saturation/contrast multipliers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from engine.effects.cinematography import SubjectLightingParams
from engine.effects.clean_grade import CleanGradeConfig
from engine.pipeline.nodes import AnalysisArtifacts


@dataclass
class CinemaPreset:
    name: str
    description: str
    s_curve_strength: float
    saturation: float
    skin_protect: float
    warmth_midtones: float
    wb_strength: float
    lighting: SubjectLightingParams
    enable_depth_blur: bool = False
    use_creator_match: bool = False


CINEMA_PRESETS: Dict[str, CinemaPreset] = {
    "natural_creator": CinemaPreset(
        name="natural_creator",
        description="Phase 7 default: Phase 5 Native balance + subtle luminance-protected subject/bg separation (keeps whites crisp & blacks deep).",
        s_curve_strength=0.10,
        saturation=1.10,
        skin_protect=0.76,
        warmth_midtones=0.008,
        wb_strength=0.45,
        lighting=SubjectLightingParams(
            subject_exposure_ev=0.02,
            face_balance_ev=0.08,
            key_side="left",
            key_strength=0.10,
            fill_strength=0.0,
            shadow_lift=0.0,
            highlight_rolloff=0.14,
            subject_temp_shift=0.015,
            bg_exposure_ev=-0.05,
            bg_saturation=0.94,
            bg_contrast=1.02,
            bg_blur_strength=0.0,
            protect_bg_whites=True,
            edge_dehalo=0.65,
        ),
    ),
    "natural_daylight": CinemaPreset(
        name="natural_daylight",
        description="Soft virtual window daylight, faithful airy skin tones, gentle bright-background control.",
        s_curve_strength=0.08,
        saturation=1.08,
        skin_protect=0.78,
        warmth_midtones=0.008,
        wb_strength=0.45,
        lighting=SubjectLightingParams(
            subject_exposure_ev=0.06,
            face_balance_ev=0.14,
            key_side="left",
            key_strength=0.22,
            fill_strength=0.10,
            shadow_lift=0.12,
            highlight_rolloff=0.24,
            subject_temp_shift=0.03,
            bg_exposure_ev=-0.06,
            bg_saturation=0.94,
            bg_contrast=0.98,
            bg_blur_strength=0.0,
        ),
    ),
    "clean_tech": CinemaPreset(
        name="clean_tech",
        description="Crisp neutral studio key/fill, balanced cool-clean whites, subdued uncluttered background.",
        s_curve_strength=0.11,
        saturation=1.09,
        skin_protect=0.75,
        warmth_midtones=0.002,
        wb_strength=0.55,
        lighting=SubjectLightingParams(
            subject_exposure_ev=0.08,
            face_balance_ev=0.18,
            key_side="center",
            key_strength=0.24,
            fill_strength=0.12,
            shadow_lift=0.10,
            highlight_rolloff=0.22,
            subject_temp_shift=-0.01,
            bg_exposure_ev=-0.16,
            bg_saturation=0.84,
            bg_contrast=1.03,
            bg_temp_shift=-0.04,
            bg_blur_strength=0.28,
        ),
        enable_depth_blur=True,
    ),
    "soft_cinema": CinemaPreset(
        name="soft_cinema",
        description="Warm directional key vs cool subdued background, creamy highlight roll-off, gentle depth blur.",
        s_curve_strength=0.13,
        saturation=1.06,
        skin_protect=0.80,
        warmth_midtones=0.014,
        wb_strength=0.40,
        lighting=SubjectLightingParams(
            subject_exposure_ev=0.03,
            face_balance_ev=0.16,
            key_side="left",
            key_strength=0.28,
            fill_strength=0.08,
            shadow_lift=0.08,
            highlight_rolloff=0.30,
            subject_temp_shift=0.06,
            bg_exposure_ev=-0.22,
            bg_saturation=0.80,
            bg_contrast=1.04,
            bg_temp_shift=-0.07,
            bg_blur_strength=0.35,
        ),
        enable_depth_blur=True,
    ),
    "premium_podcast": CinemaPreset(
        name="premium_podcast",
        description="Focused studio speaker separation, deeper controlled background, crisp natural warmth.",
        s_curve_strength=0.12,
        saturation=1.08,
        skin_protect=0.78,
        warmth_midtones=0.010,
        wb_strength=0.50,
        lighting=SubjectLightingParams(
            subject_exposure_ev=0.07,
            face_balance_ev=0.20,
            key_side="right",
            key_strength=0.25,
            fill_strength=0.11,
            shadow_lift=0.09,
            highlight_rolloff=0.25,
            subject_temp_shift=0.04,
            bg_exposure_ev=-0.28,
            bg_saturation=0.78,
            bg_contrast=1.05,
            bg_blur_strength=0.30,
        ),
        enable_depth_blur=True,
    ),
    "neutral_documentary": CinemaPreset(
        name="neutral_documentary",
        description="True-to-life faithful rendering, minimal background intervention, gentle dynamic-range control.",
        s_curve_strength=0.06,
        saturation=1.03,
        skin_protect=0.85,
        warmth_midtones=0.0,
        wb_strength=0.45,
        lighting=SubjectLightingParams(
            subject_exposure_ev=0.02,
            face_balance_ev=0.08,
            key_side="none",
            key_strength=0.0,
            fill_strength=0.06,
            shadow_lift=0.08,
            highlight_rolloff=0.20,
            bg_exposure_ev=-0.02,
            bg_saturation=0.98,
            bg_contrast=1.0,
            bg_blur_strength=0.0,
        ),
    ),
    "auto_creator_match": CinemaPreset(
        name="auto_creator_match",
        description="Reference-image-driven adaptive look combined with soft subject/background balance.",
        s_curve_strength=0.09,
        saturation=1.06,
        skin_protect=0.80,
        warmth_midtones=0.004,
        wb_strength=0.35,
        lighting=SubjectLightingParams(
            subject_exposure_ev=0.04,
            face_balance_ev=0.14,
            key_side="left",
            key_strength=0.18,
            fill_strength=0.10,
            shadow_lift=0.09,
            highlight_rolloff=0.22,
            bg_exposure_ev=-0.10,
            bg_saturation=0.90,
            bg_contrast=1.02,
            bg_blur_strength=0.20,
        ),
        enable_depth_blur=True,
        use_creator_match=True,
    ),
}

CINEMA_PRESET_NAMES: Tuple[str, ...] = tuple(CINEMA_PRESETS.keys())


def get_cinema_preset(name: str, artifacts: Optional[AnalysisArtifacts] = None) -> CinemaPreset:
    """Retrieve a CinemaPreset adapted softly to measured clip lighting (no over-lifting)."""
    key = name.strip().lower()
    if key == "clean_studio":
        key = "clean_tech"
    if key not in CINEMA_PRESETS:
        raise ValueError(f"Unknown cinema preset: {name!r}. Valid: {CINEMA_PRESET_NAMES}")
    base = CINEMA_PRESETS[key]
    if artifacts is None:
        return base

    # Adapt exposure & background balance gently WITHOUT turning bright white walls grey!
    lp = base.lighting
    bg_ev = lp.bg_exposure_ev
    if artifacts.highlight_clip_pct > 5.0 and base.name != "natural_creator":
        # Luminance-protected midtone calm only; crisp whites are protected inside the BG LUT
        bg_ev = max(-0.18, lp.bg_exposure_ev - 0.06)
    sub_ev = lp.subject_exposure_ev
    if artifacts.luma_p50_avg < 95.0:
        sub_ev = min(0.24, lp.subject_exposure_ev + 0.08)
    elif artifacts.luma_p50_avg > 180.0:
        sub_ev = max(-0.12, lp.subject_exposure_ev - 0.06)

    adapted_lighting = SubjectLightingParams(
        subject_exposure_ev=round(sub_ev, 3),
        face_balance_ev=lp.face_balance_ev,
        key_side=lp.key_side,
        key_strength=lp.key_strength,
        fill_strength=lp.fill_strength,
        shadow_lift=lp.shadow_lift,
        highlight_rolloff=lp.highlight_rolloff,
        subject_temp_shift=lp.subject_temp_shift,
        bg_exposure_ev=round(bg_ev, 3),
        bg_saturation=lp.bg_saturation,
        bg_contrast=lp.bg_contrast,
        bg_temp_shift=lp.bg_temp_shift,
        bg_blur_strength=lp.bg_blur_strength,
        protect_bg_whites=lp.protect_bg_whites,
        edge_dehalo=lp.edge_dehalo,
    )
    return CinemaPreset(
        name=base.name,
        description=base.description,
        s_curve_strength=base.s_curve_strength,
        saturation=base.saturation,
        skin_protect=base.skin_protect,
        warmth_midtones=base.warmth_midtones,
        wb_strength=base.wb_strength,
        lighting=adapted_lighting,
        enable_depth_blur=base.enable_depth_blur,
        use_creator_match=base.use_creator_match,
    )


def apply_cinema_preset_to_grade_cfg(cfg: CleanGradeConfig, preset: CinemaPreset) -> CleanGradeConfig:
    """Coordinate CleanGradeConfig with the chosen CinemaPreset (no stacked double-lift!)."""
    cfg.s_curve_strength = preset.s_curve_strength
    cfg.saturation = preset.saturation
    cfg.skin_protect = preset.skin_protect
    cfg.warmth_midtones = preset.warmth_midtones
    cfg.wb_strength = preset.wb_strength
    # Disable duplicate ellipse face lift inside CleanGradeNode since VirtualCinematographer handles it!
    cfg.enable_face_lift = False
    return cfg
