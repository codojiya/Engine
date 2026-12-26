"""Stage 5 automatic analysis -> recommended algorithm/profile & JSON plan builder."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

from engine.analysis.metrics import analyze_video_frames
from engine.audio.enhance import analyze_audio
from engine.media.hashes import sha256_file
from engine.media.probe import probe_media
from engine.planner.plan import EffectSpec, EnhancementPlan
from engine.quality.qa_check import auto_quality_assess


def build_auto_plan(
    src_path: str | Path,
    *,
    auto_enable_visual_effects: bool = False,
) -> Dict[str, Any]:
    """Inspect video + audio and recommend profile/effects with reasons.

    Per project policy, visual effects remain `enabled=False` unless `auto_enable_visual_effects=True`.
    """
    fp = Path(src_path)
    media = probe_media(fp)
    src_hash = sha256_file(fp)
    vm = analyze_video_frames(fp)
    qa = auto_quality_assess(vm)
    am = analyze_audio(fp) if media.has_audio else None

    effects: list[EffectSpec] = []
    if vm.mean_luma < 85.0:
        strength = round(min(0.85, (85.0 - vm.mean_luma) / 70.0), 2)
        effects.append(EffectSpec(
            name="exposure",
            stage="exposure_wb_highlights",
            enabled=auto_enable_visual_effects,
            strength=strength,
            reason=f"Mean luma {vm.mean_luma:.1f} below target 85.0 (awaiting visual approval).",
            params={"ev": round(0.4 + strength * 0.6, 2)},
        ))
    if vm.color_cast_strength > 0.08:
        strength = round(min(0.8, vm.color_cast_strength * 2.5), 2)
        effects.append(EffectSpec(
            name="white_balance",
            stage="exposure_wb_highlights",
            enabled=auto_enable_visual_effects,
            strength=strength,
            reason=f"Colour cast {vm.color_cast_strength:.3f} detected (awaiting visual approval).",
            params={"gains_bgr": vm.wb_gains_bgr},
        ))
    if vm.highlight_clip_pct > 2.0:
        strength = round(min(0.8, vm.highlight_clip_pct / 12.0), 2)
        effects.append(EffectSpec(
            name="highlight_recovery",
            stage="exposure_wb_highlights",
            enabled=auto_enable_visual_effects,
            strength=strength,
            reason=f"Highlight clipping {vm.highlight_clip_pct:.2f}% (awaiting visual approval).",
        ))
    if vm.noise_sigma > 4.0:
        strength = round(min(0.75, (vm.noise_sigma - 4.0) / 14.0), 2)
        effects.append(EffectSpec(
            name="denoise",
            stage="compression_noise",
            enabled=auto_enable_visual_effects,
            strength=strength,
            reason=f"Noise sigma {vm.noise_sigma:.2f} above threshold 4.0 (awaiting visual approval).",
        ))
    if vm.sharpness_laplacian < 80.0:
        strength = round(min(0.6, (80.0 - vm.sharpness_laplacian) / 100.0), 2)
        effects.append(EffectSpec(
            name="sharpen",
            stage="sharpen",
            enabled=auto_enable_visual_effects,
            strength=strength,
            reason=f"Sharpness {vm.sharpness_laplacian:.1f} below threshold 80.0 (awaiting visual approval).",
        ))

    recommended_profile = "natural"
    if vm.mean_luma < 80.0 and vm.noise_sigma > 5.0:
        recommended_profile = "warm_studio"
    elif vm.sharpness_laplacian >= 120.0:
        recommended_profile = "crisp_podcast"

    audio_effects: list[EffectSpec] = []
    if am is not None:
        if am.clipping_detected:
            audio_effects.append(EffectSpec(
                name="loudness",
                stage="encode",
                enabled=False,
                strength=0.6,
                reason="Audio clipping detected near 0 dBFS.",
            ))
        elif am.integrated_lufs is not None and abs(am.integrated_lufs - (-16.0)) > 2.0:
            audio_effects.append(EffectSpec(
                name="loudness",
                stage="encode",
                enabled=False,
                strength=0.8,
                reason=f"Integrated loudness {am.integrated_lufs:.1f} LUFS differs from -16.0 LUFS target.",
            ))

    plan = EnhancementPlan(
        source_path=str(fp.resolve()),
        source_sha256=src_hash,
        profile=recommended_profile,
        effects=effects,
        audio_effects=audio_effects,
        notes=["Auto-diagnosed plan. Visual effects are OFF by default until approved."],
    )
    return {
        "media": media.to_dict(),
        "video_metrics": vm.to_dict(),
        "audio_metrics": am.to_dict() if am else None,
        "quality_assessment": qa,
        "recommended_profile": recommended_profile,
        "plan": plan.to_dict(),
    }
