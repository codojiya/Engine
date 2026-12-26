"""Phase 7 regression tests: native C++ cinema compositor, Natural Creator preset,
luminance-protected background LUT (no grey walls, no milky blacks), halo suppression,
improved chest_up / full_body 9:16 vertical framing with crop_quality_warnings, and
end-to-end pipeline correctness.
"""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pytest

from engine.effects.cinema_presets import get_cinema_preset
from engine.effects.cinematography import (
    PPHUMANSEG_ONNX_PATH,
    SubjectLightingParams,
    apply_subject_and_background_grade,
    build_luminance_protected_bg_lut_u8,
    build_subject_lut_u8,
)
from engine.media.hashes import sha256_file
from engine.pipeline.backends import NATIVE_DLL_PATH, NativeCppBackend
from engine.pipeline.nodes import AnalysisArtifacts, BoundedBufferPool, FrameContext, FrameTrackState
from engine.pipeline.runner import PipelineOptions, run_canonical_pipeline
from engine.tracking.subject_lock import FRAMING_PRESETS, SubjectLockConfig, SubjectLockNode


def _art(**kw) -> AnalysisArtifacts:
    d = dict(
        source_path="x.mp4", source_sha256="abc", width=848, height=480, nb_frames=10,
        duration_s=1.0, is_vfr=False, is_hdr=False, has_audio=False, audio_sample_rate=48000,
        active_rect=(0, 0, 848, 480), border_detected=False, frames_analyzed=4, sample_stride=4,
        luma_p1_avg=20.0, luma_p50_avg=130.0, luma_p99_avg=250.0, shadow_clip_pct=0.5,
        highlight_clip_pct=8.0, contrast_std=52.0, haze_score=0.1, noise_sigma=0.45,
        blocking_ratio=1.05, sharpness_laplacian=80.0, motion_blur_score=0.2,
        wb_gains_bgr=[1.0, 1.0, 1.0], color_cast_strength=0.02,
    )
    d.update(kw)
    return AnalysisArtifacts(**d)


def test_natural_creator_preset_and_luminance_protected_luts():
    nc = get_cinema_preset("natural_creator", _art())
    assert nc.name == "natural_creator"
    assert nc.lighting.protect_bg_whites is True
    assert nc.lighting.shadow_lift == 0.0
    assert nc.lighting.bg_exposure_ev >= -0.06  # gentle, never crushes background!

    bg_lut = build_luminance_protected_bg_lut_u8(SubjectLightingParams(bg_exposure_ev=-0.20, protect_bg_whites=True))
    # Bright white (248) stays crisp bright white, while midtone (128) is gently calmed
    assert int(bg_lut[248, 1]) >= 244
    assert int(bg_lut[128, 1]) < 126
    # Deep black (8) stays deep black
    assert int(bg_lut[8, 1]) <= 9

    subj_lut = build_subject_lut_u8(SubjectLightingParams(subject_exposure_ev=0.04, shadow_lift=0.0))
    assert int(subj_lut[8, 1]) <= 9


def test_native_cinema_composite_and_dehalo():
    if not NATIVE_DLL_PATH.exists():
        pytest.skip("creator_kernels.dll not built")
    be = NativeCppBackend()
    # Dark shirt left / bright white wall right with soft alpha transition
    img = np.full((120, 160, 3), 240, dtype=np.uint8)
    img[:, :80, :] = 20
    matte = np.zeros((120, 160), dtype=np.uint8)
    matte[:, :78] = 255
    matte[:, 78:83] = 140  # transition band sitting over bright wall

    params = SubjectLightingParams(
        subject_exposure_ev=0.02,
        face_balance_ev=0.10,
        key_side="left",
        key_strength=0.15,
        bg_exposure_ev=-0.12,
        bg_saturation=0.92,
        protect_bg_whites=True,
        edge_dehalo=0.70,
    )
    out = apply_subject_and_background_grade(img, matte, params, face_bbox=(20, 20, 40, 50), native_backend=be)
    out_py = apply_subject_and_background_grade(img, matte, params, face_bbox=(20, 20, 40, 50), native_backend=None)
    assert out.shape == img.shape and out.dtype == np.uint8
    # White wall stays bright white (no dull grey!)
    assert int(out[60, 150, 1]) >= 236
    # Black shirt stays deep black (no milky lift!)
    assert int(out[100, 10, 1]) <= 24
    # Native C++ lighting delta must match Python fallback (prevents Q8/Q16 scaling blowout!)
    assert float(np.mean(np.abs(out[:, :60].astype(np.float32) - out_py[:, :60].astype(np.float32)))) < 3.0


def test_vertical_reframe_chest_up_preserves_shoulders_and_warns():
    assert set(FRAMING_PRESETS) == {"medium_close_up", "chest_up", "full_body"}
    art = _art(width=848, height=480)
    frame = np.full((480, 848, 3), 110, dtype=np.uint8)
    node = SubjectLockNode(SubjectLockConfig(
        enabled=True, lock_mode="body_lock", framing_preset="chest_up",
        target_aspect=9.0 / 16.0, stabilize=False, pad_on_tight_reframe=True,
    ))
    ctx = FrameContext(0, 0.0, "1/30", frame, art, FrameTrackState(0, 0.0, face_bbox=(320, 60, 180, 220)))
    out = node.process(ctx, BoundedBufferPool()).frame_bgr
    assert out.shape == (480, 270, 3)
    assert len(node.crop_quality_warnings) >= 1
    assert "not native 1080p" in node.crop_quality_warnings[0].lower()


def test_phase7_natural_creator_pipeline_exact_frames_and_pts(tmp_path):
    if not PPHUMANSEG_ONNX_PATH.exists():
        pytest.skip("PP-HumanSeg ONNX not downloaded")
    src = Path(r"E:\CreatorEngine\work\synthetic_clips\synth_lowlight_noisy_360p.mp4")
    out = tmp_path / "p7_nc.mp4"
    h0 = sha256_file(src)
    with av.open(str(src)) as c:
        vs = c.streams.video[0]
        tb = float(vs.time_base)
        ps = [float(f.pts * tb) for f in c.decode(video=0) if f.pts is not None]

    rep = run_canonical_pipeline(
        src, out,
        PipelineOptions(cinema_preset="natural_creator", seg_backend="pphumanseg", seg_stride=4, work_dir=tmp_path / "w"),
    )
    assert rep["status"] == "completed"
    assert rep["frame_count_exact"] is True
    assert rep["virtual_cinematographer"]["preset"] == "natural_creator"
    assert sha256_file(src) == h0
    with av.open(str(out)) as c:
        vs = c.streams.video[0]
        tb = float(vs.time_base)
        po = [float(f.pts * tb) for f in c.decode(video=0) if f.pts is not None]
    assert max(abs(a - b) for a, b in zip(ps, po)) == 0.0
