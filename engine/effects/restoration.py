"""Intelligent Restoration Engine (Phase 2).

Selects FFmpeg temporal denoise & deblocking parameters from measured AnalysisArtifacts
(noise_sigma, blocking_ratio, motion_blur_score, effective sharpness), and gates motion
deblurring strictly behind a confidence threshold. Optional neural SR remains opt-in only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List, Optional

import cv2
import numpy as np

from engine.effects.restore_advanced import apply_motion_deblur
from engine.pipeline.nodes import AnalysisArtifacts, BoundedBufferPool, FrameContext, PipelineNode


@dataclass
class RestorationDecision:
    deblock_enabled: bool
    deblock_alpha: float
    deblock_beta: float
    denoise_enabled: bool
    hqdn3d_ls: float
    hqdn3d_cs: float
    hqdn3d_lt: float
    hqdn3d_ct: float
    deblur_enabled: bool
    deblur_confidence: float
    neural_sr_recommended: bool
    neural_sr_reason: str
    ffmpeg_filters: List[str]
    reasons: List[str]

    def to_dict(self) -> dict:
        return asdict(self)


def plan_restoration(
    artifacts: AnalysisArtifacts,
    *,
    allow_deblur: bool = False,
    allow_neural_sr: bool = False,
) -> RestorationDecision:
    reasons: List[str] = []
    filters: List[str] = []

    # 1. Compression artifact reduction (deblock) driven by measured 8x8 blocking ratio
    deblock_enabled = artifacts.blocking_ratio > 1.06
    alpha = round(min(0.18, max(0.06, (artifacts.blocking_ratio - 1.0) * 0.45)), 3) if deblock_enabled else 0.0
    beta = round(alpha * 0.6, 3) if deblock_enabled else 0.0
    if deblock_enabled:
        filters.append(f"deblock=filter=strong:block=8:alpha={alpha}:beta={beta}")
        reasons.append(f"Deblock enabled (8x8 blocking_ratio={artifacts.blocking_ratio:.3f} > 1.06).")
    else:
        reasons.append(f"Deblock skipped (blocking_ratio={artifacts.blocking_ratio:.3f} <= 1.06).")

    # 2. Adaptive temporal + light spatial denoise (preserve hair/beard/skin texture)
    denoise_enabled = artifacts.noise_sigma > 0.25 or deblock_enabled
    if denoise_enabled:
        ls = round(min(3.5, max(1.0, 0.8 + artifacts.noise_sigma * 0.45)), 2)
        cs = round(min(2.5, max(0.8, 0.6 + artifacts.noise_sigma * 0.35)), 2)
        lt = round(min(8.0, max(3.2, 2.8 + artifacts.noise_sigma * 0.85)), 2)
        ct = round(min(6.0, max(2.4, 2.0 + artifacts.noise_sigma * 0.65)), 2)
        filters.append(f"hqdn3d={ls}:{cs}:{lt}:{ct}")
        reasons.append(f"Adaptive temporal denoise enabled (hqdn3d={ls}:{cs}:{lt}:{ct}, noise_sigma={artifacts.noise_sigma:.3f}).")
    else:
        ls = cs = lt = ct = 0.0
        reasons.append(f"Denoise skipped (very clean noise_sigma={artifacts.noise_sigma:.3f}).")

    # 3. Confidence-gated motion deblur (only if requested, clearly blurred, AND low noise)
    blur_conf = round(max(0.0, min(1.0, artifacts.motion_blur_score * (1.0 - min(1.0, artifacts.noise_sigma / 8.0)))), 3)
    deblur_enabled = bool(allow_deblur and blur_conf >= 0.60)
    if allow_deblur:
        if deblur_enabled:
            reasons.append(f"Motion deblur enabled (confidence={blur_conf:.2f} >= 0.60).")
        else:
            reasons.append(f"Motion deblur skipped by guardrail (confidence={blur_conf:.2f} < 0.60; avoids ringing).")

    # 4. Neural SR policy: NEVER blindly enabled (Real-ESRGAN x4plus measured at 0.19 fps / 3926 MB VRAM)
    neural_sr_reason = (
        "Real-ESRGAN x4plus disabled by default (measured 5.2 s/frame, 3926 MB VRAM on 848x480; "
        "unsuitable for bulk processing). Use --enable-neural-sr only for opt-in experiments."
    )
    if allow_neural_sr:
        reasons.append("Optional neural SR flag requested (separate subprocess; opt-in only).")

    return RestorationDecision(
        deblock_enabled=deblock_enabled,
        deblock_alpha=alpha,
        deblock_beta=beta,
        denoise_enabled=denoise_enabled,
        hqdn3d_ls=ls,
        hqdn3d_cs=cs,
        hqdn3d_lt=lt,
        hqdn3d_ct=ct,
        deblur_enabled=deblur_enabled,
        deblur_confidence=blur_conf,
        neural_sr_recommended=False,
        neural_sr_reason=neural_sr_reason,
        ffmpeg_filters=filters,
        reasons=reasons,
    )


class RestorationNode(PipelineNode):
    """Per-frame restoration node (applies confidence-gated motion deblur when enabled)."""

    name = "restoration"

    def __init__(self, decision: RestorationDecision) -> None:
        self.decision = decision

    def process(self, ctx: FrameContext, pool: BoundedBufferPool) -> FrameContext:
        if self.decision.deblur_enabled:
            strength = min(0.45, self.decision.deblur_confidence * 0.5)
            ctx.frame_bgr = apply_motion_deblur(ctx.frame_bgr, strength=strength, angle_deg=0.0, kernel_len=5)
        return ctx
