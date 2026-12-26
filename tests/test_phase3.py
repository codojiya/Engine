"""Phase 3 regression tests: runtime profiles, combined uint8 LUT, noise-adaptive grade,
quarter-res face lighting, Creator Match Engine + .cube LUT, and fast streaming run.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from engine.effects.clean_grade import CleanGradeConfig, CleanGradeNode, build_combined_bgr_lut_u8
from engine.effects.creator_match import (
    analyze_reference_image,
    apply_creator_match_frame,
    build_creator_match_lut_u8,
    export_match_cube_lut,
)
from engine.effects.face_lighting import FACE_LIGHTING_PRESETS, FaceAwareLightingNode
from engine.media.hashes import sha256_file
from engine.pipeline.nodes import AnalysisArtifacts, BoundedBufferPool, FrameContext, FrameTrackState
from engine.pipeline.profiles import RUNTIME_PROFILES, get_runtime_profile
from engine.pipeline.runner import PipelineOptions, run_canonical_pipeline


def _art(w: int = 320, h: int = 240, **kw) -> AnalysisArtifacts:
    d = dict(
        source_path="x.mp4", source_sha256="abc", width=w, height=h, nb_frames=10,
        duration_s=1.0, is_vfr=False, is_hdr=False, has_audio=False, audio_sample_rate=48000,
        active_rect=(0, 0, w, h), border_detected=False, frames_analyzed=4, sample_stride=4,
        luma_p1_avg=20.0, luma_p50_avg=130.0, luma_p99_avg=240.0, shadow_clip_pct=0.5,
        highlight_clip_pct=0.5, contrast_std=42.0, haze_score=0.25, noise_sigma=0.6,
        blocking_ratio=1.1, sharpness_laplacian=80.0, motion_blur_score=0.2,
        wb_gains_bgr=[1.0, 1.0, 1.0], color_cast_strength=0.02,
    )
    d.update(kw)
    return AnalysisArtifacts(**d)


def test_runtime_profiles_contract():
    assert set(RUNTIME_PROFILES.keys()) == {"fast", "creator", "studio"}
    assert get_runtime_profile("fast").enable_sharpen is False
    assert get_runtime_profile("creator").enable_sharpen is True
    assert get_runtime_profile("studio").enable_spatial_denoise is True
    with pytest.raises(ValueError):
        get_runtime_profile("unknown")


def test_combined_bgr_lut_u8_shape_and_cap():
    lut = build_combined_bgr_lut_u8(
        black_lift=0.0, ev_shift=0.05, s_curve_strength=0.10,
        highlight_p99_max=250.0, wb_gains_bgr=[1.02, 1.0, 0.98],
        wb_strength=0.5, warmth_midtones=0.01,
    )
    assert lut.shape == (1, 256, 3)
    assert lut.dtype == np.uint8
    assert int(lut.max()) <= 253


def test_cored_sharpen_suppresses_flat_region_noise():
    rng = np.random.default_rng(42)
    flat = np.full((180, 240, 3), 128, dtype=np.uint8)
    noisy_flat = np.clip(flat.astype(np.int16) + rng.integers(-2, 3, size=flat.shape), 0, 255).astype(np.uint8)
    cfg = CleanGradeConfig(s_curve_strength=0.0, saturation=1.0, warmth_midtones=0.0, enable_local_contrast=False, enable_face_lift=False, enable_sharpen=True)
    node = CleanGradeNode(cfg)
    art = _art(240, 180, noise_sigma=0.8, blocking_ratio=1.05, color_cast_strength=0.0)
    tr = FrameTrackState(0, 0.0)
    out = node.process(FrameContext(0, 0.0, "1/30", noisy_flat.copy(), art, tr), BoundedBufferPool()).frame_bgr
    # Flat-region Laplacian std must NOT spike dramatically
    in_std = float(np.std(cv2.Laplacian(cv2.cvtColor(noisy_flat, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.CV_32F)))
    out_std = float(np.std(cv2.Laplacian(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.CV_32F)))
    assert out_std <= in_std * 1.12


def test_face_lighting_fast_path_all_presets():
    frame = np.full((160, 200, 3), 115, dtype=np.uint8)
    art = _art(200, 160)
    tr = FrameTrackState(0, 0.0, face_bbox=(60, 30, 80, 90), face_score=0.95, track_id=1)
    for p in FACE_LIGHTING_PRESETS:
        node = FaceAwareLightingNode(p, strength=0.4)
        out = node.process(FrameContext(0, 0.0, "1/30", frame.copy(), art, tr), BoundedBufferPool()).frame_bgr
        assert out.shape == frame.shape and out.dtype == np.uint8
        if p == "none":
            assert np.array_equal(out, frame)
        else:
            assert not np.array_equal(out, frame)


def test_creator_match_engine_and_cube_lut(tmp_path):
    ref_img = np.full((100, 100, 3), (90, 130, 190), dtype=np.uint8)
    ref_path = tmp_path / "ref.png"
    cv2.imwrite(str(ref_path), ref_img)

    prof = analyze_reference_image(ref_path, name="warm_ref")
    saved = prof.save(tmp_path / "warm_ref.json")
    loaded = prof.load(saved)
    assert loaded.name == "warm_ref"

    src = np.full((100, 100, 3), (140, 140, 140), dtype=np.uint8)
    tone_lut = build_creator_match_lut_u8(loaded, 140.0, 20.0, intensity=0.8)
    assert np.array_equal(apply_creator_match_frame(src, loaded, tone_lut, intensity=0.0), src)
    matched = apply_creator_match_frame(src, loaded, tone_lut, intensity=0.8)
    assert not np.array_equal(matched, src)

    lut_path = export_match_cube_lut(loaded, tmp_path / "match.cube", size=9)
    assert lut_path.exists()
    text = lut_path.read_text(encoding="utf-8")
    assert "LUT_3D_SIZE 9" in text


def test_fast_profile_canonical_pipeline_exact_frames(tmp_path):
    src = Path(r"E:\CreatorEngine\work\synthetic_clips\synth_lowlight_noisy_360p.mp4")
    out = tmp_path / "fast_out.mp4"
    h0 = sha256_file(src)
    rep = run_canonical_pipeline(src, out, PipelineOptions(runtime_profile="fast", work_dir=tmp_path / "w"))
    assert rep["status"] == "completed"
    assert rep["frame_count_exact"] is True
    assert rep["frames_output"] == rep["frames_source"]
    assert sha256_file(src) == h0
