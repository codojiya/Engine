"""Stage 5 automatic quality assessment, output verification, and fallback policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from engine.analysis.metrics import VideoMetrics
from engine.media.hashes import sha256_file
from engine.media.probe import probe_media
from engine.planner.plan import EnhancementPlan


@dataclass
class QualityReport:
    passed: bool
    issues: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def verify_output(
    src_path: str | Path,
    out_path: str | Path,
    expected_src_sha256: str,
    *,
    max_duration_delta_s: float = 0.15,
    expect_same_resolution: bool = True,
) -> QualityReport:
    src = Path(src_path)
    out = Path(out_path)
    issues: List[str] = []

    if not src.exists():
        return QualityReport(passed=False, issues=["Source file missing."])
    actual_hash = sha256_file(src)
    if actual_hash != expected_src_sha256:
        issues.append("CRITICAL: Source file SHA-256 hash changed.")

    if not out.exists() or out.stat().st_size == 0:
        return QualityReport(passed=False, issues=issues + ["Output file missing or empty."])

    src_info = probe_media(src)
    out_info = probe_media(out)

    if not out_info.has_video:
        issues.append("Output has no video stream.")
    if src_info.has_audio and not out_info.has_audio:
        issues.append("Output lost audio stream.")
    dur_delta = abs(out_info.duration_s - src_info.duration_s)
    if dur_delta > max_duration_delta_s:
        issues.append(f"Duration mismatch: src={src_info.duration_s:.3f}s out={out_info.duration_s:.3f}s (delta={dur_delta:.3f}s)")
    if expect_same_resolution:
        if out_info.display_width != src_info.display_width or out_info.display_height != src_info.display_height:
            issues.append(
                f"Resolution mismatch: src={src_info.display_width}x{src_info.display_height} "
                f"out={out_info.display_width}x{out_info.display_height}"
            )

    return QualityReport(
        passed=len(issues) == 0,
        issues=issues,
        metrics={
            "source_sha256_ok": actual_hash == expected_src_sha256,
            "duration_delta_s": round(dur_delta, 4),
            "out_width": out_info.display_width,
            "out_height": out_info.display_height,
            "out_has_audio": out_info.has_audio,
            "out_size_bytes": out_info.size_bytes,
        },
    )


def auto_quality_assess(vm: VideoMetrics) -> Dict[str, Any]:
    """Identify objective visual issues from real frame metrics."""
    findings: List[Dict[str, Any]] = []
    if vm.mean_luma < 85.0:
        findings.append({"issue": "underexposed", "severity": round(min(1.0, (85.0 - vm.mean_luma) / 60.0), 2), "reason": f"Mean luma is low ({vm.mean_luma:.1f})."})
    if vm.highlight_clip_pct > 2.0:
        findings.append({"issue": "clipped_highlights", "severity": round(min(1.0, vm.highlight_clip_pct / 15.0), 2), "reason": f"Highlights clipped ({vm.highlight_clip_pct:.2f}%)."})
    if vm.color_cast_strength > 0.08:
        findings.append({"issue": "color_cast", "severity": round(min(1.0, vm.color_cast_strength / 0.35), 2), "reason": f"Colour cast detected ({vm.color_cast_strength:.3f})."})
    if vm.noise_sigma > 4.0:
        findings.append({"issue": "high_noise", "severity": round(min(1.0, (vm.noise_sigma - 4.0) / 14.0), 2), "reason": f"Noise sigma elevated ({vm.noise_sigma:.2f})."})
    if vm.sharpness_laplacian < 80.0:
        findings.append({"issue": "soft_focus", "severity": round(min(1.0, (80.0 - vm.sharpness_laplacian) / 80.0), 2), "reason": f"Sharpness low ({vm.sharpness_laplacian:.1f})."})

    score = max(0.0, round(100.0 - sum(f["severity"] * 18.0 for f in findings), 1))
    return {"score": score, "findings": findings}


def apply_fallback_policy(plan: EnhancementPlan, attempt: int) -> tuple[EnhancementPlan, bool]:
    """Failed-check fallback policy:
    - attempt == 1: halve strengths of enabled effects.
    - attempt >= 2: disable all effects and return flagged=True.
    """
    updated = EnhancementPlan.from_dict(plan.to_dict())
    if attempt <= 1:
        for e in updated.effects:
            if e.enabled:
                e.strength = round(e.strength * 0.5, 3)
        updated.notes.append("Fallback attempt 1: reduced effect strengths by 50%.")
        return updated, False
    for e in updated.effects:
        e.enabled = False
        e.strength = 0.0
    updated.notes.append("Fallback attempt 2: disabled all effects and flagged job.")
    return updated, True
