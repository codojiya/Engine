"""Phase 2 comprehensive regression tests (canonical pipeline, VFR exactness,
black-border exclusion, Clean Grade, restoration engine, face lighting, Subject Lock).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from engine.effects.clean_grade import (
    CleanGradeConfig,
    CleanGradeNode,
    build_tone_lut,
    subject_aware_skin_mask,
)
from engine.effects.face_lighting import FACE_LIGHTING_PRESETS, FaceAwareLightingNode
from engine.effects.restoration import plan_restoration
from engine.media.hashes import sha256_file
from engine.pipeline.analysis_pass import (
    detect_active_rect,
    estimate_blocking_ratio,
    estimate_haze_score,
    estimate_motion_blur_score,
    interpolate_track_states,
)
from engine.pipeline.nodes import AnalysisArtifacts, BoundedBufferPool, FrameContext, FrameTrackState
from engine.pipeline.runner import PipelineOptions, run_canonical_pipeline
from engine.tracking.subject_lock import SubjectLockConfig, SubjectLockNode


def _dummy_artifacts(w: int = 320, h: int = 240, **overrides) -> AnalysisArtifacts:
    base = dict(
        source_path="dummy.mp4",
        source_sha256="abc",
        width=w,
        height=h,
        nb_frames=10,
        duration_s=1.0,
        is_vfr=False,
        is_hdr=False,
        has_audio=False,
        audio_sample_rate=48000,
        active_rect=(0, 0, w, h),
        border_detected=False,
        frames_analyzed=5,
        sample_stride=2,
        luma_p1_avg=20.0,
        luma_p50_avg=130.0,
        luma_p99_avg=240.0,
        shadow_clip_pct=1.0,
        highlight_clip_pct=0.5,
        contrast_std=45.0,
        haze_score=0.25,
        noise_sigma=2.0,
        blocking_ratio=1.15,
        sharpness_laplacian=90.0,
        motion_blur_score=0.3,
        wb_gains_bgr=[1.0, 1.0, 1.0],
        color_cast_strength=0.02,
    )
    base.update(overrides)
    return AnalysisArtifacts(**base)


def test_bounded_buffer_pool_reuse_and_cap():
    pool = BoundedBufferPool(max_buffers=2)
    b1 = pool.acquire((16, 16, 3), np.uint8)
    b2 = pool.acquire((16, 16, 3), np.uint8)
    b3 = pool.acquire((16, 16, 3), np.uint8)
    assert pool.allocations == 3
    pool.release(b1)
    pool.release(b2)
    pool.release(b3)  # capped at 2
    assert len(pool._pool) == 2
    _ = pool.acquire((16, 16, 3), np.uint8)
    assert pool.reuses == 1


def test_detect_active_rect_excludes_letterbox_bars():
    f = np.full((240, 320, 3), 120, dtype=np.uint8)
    f[:40, :, :] = 0
    f[200:, :, :] = 0
    rect, detected = detect_active_rect([f])
    assert detected is True
    assert rect == (0, 40, 320, 160)


def test_detect_active_rect_no_border_on_full_frame():
    f = np.full((240, 320, 3), 120, dtype=np.uint8)
    rect, detected = detect_active_rect([f])
    assert detected is False
    assert rect == (0, 0, 320, 240)


def test_blocking_haze_blur_estimators():
    rng = np.random.default_rng(7)
    clean = np.tile(np.linspace(20, 220, 128, dtype=np.uint8), (128, 1))
    assert estimate_blocking_ratio(clean) <= 1.05
    blocky = clean.copy()
    for y in range(0, 128, 8):
        for x in range(0, 128, 8):
            blocky[y:y + 8, x:x + 8] = np.clip(int(blocky[y, x]) + (25 if ((x // 8 + y // 8) % 2) else -25), 0, 255)
    assert estimate_blocking_ratio(blocky) > 1.2

    hazy = np.full((64, 64, 3), 90, dtype=np.uint8)
    rich = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    assert estimate_haze_score(hazy) > estimate_haze_score(rich)
    assert 0.0 <= estimate_motion_blur_score(hazy[:, :, 0]) <= 1.0


def test_interpolate_track_states_fills_gaps():
    kfs = [
        FrameTrackState(0, 0.0, face_bbox=(10, 20, 40, 40), face_score=0.9, track_id=1),
        FrameTrackState(4, 0.4, face_bbox=(50, 20, 40, 40), face_score=0.9, track_id=1),
    ]
    out = interpolate_track_states(kfs, 5)
    assert len(out) == 5
    assert out[2].face_bbox == (30, 20, 40, 40)
    assert out[2].interpolated is True


def test_tone_lut_bounds_and_highlight_cap():
    lut = build_tone_lut(black_lift=0.0, ev_shift=0.1, s_curve_strength=0.10, highlight_p99_max=250.0)
    assert lut.shape == (256,)
    assert lut.dtype == np.float32
    assert float(lut.min()) >= 0.0
    assert float(lut.max()) <= 250.0 / 255.0 + 1e-4


def test_subject_aware_skin_mask_bounds():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:, :] = (110, 145, 200)  # skin-like BGR
    mask = subject_aware_skin_mask(img, face_bbox=(20, 20, 60, 60))
    assert mask.dtype == np.float32
    assert float(mask.min()) >= 0.0 and float(mask.max()) <= 1.0
    assert float(mask.mean()) > 0.5


def test_plan_restoration_gates_deblock_and_deblur():
    clean_art = _dummy_artifacts(blocking_ratio=1.01, noise_sigma=0.1, motion_blur_score=0.1)
    dec_clean = plan_restoration(clean_art, allow_deblur=True)
    assert dec_clean.deblock_enabled is False
    assert dec_clean.deblur_enabled is False
    assert dec_clean.neural_sr_recommended is False

    bad_art = _dummy_artifacts(blocking_ratio=1.4, noise_sigma=0.5, motion_blur_score=0.85)
    dec_bad = plan_restoration(bad_art, allow_deblur=True)
    assert dec_bad.deblock_enabled is True
    assert dec_bad.deblur_enabled is True


def test_face_aware_lighting_presets_and_validation():
    with pytest.raises(ValueError):
        FaceAwareLightingNode("invalid_preset")

    frame = np.full((120, 160, 3), 110, dtype=np.uint8)
    art = _dummy_artifacts(160, 120)
    tr = FrameTrackState(0, 0.0, face_bbox=(50, 25, 60, 70), face_score=0.95, track_id=1)
    pool = BoundedBufferPool()

    none_node = FaceAwareLightingNode("none", strength=0.8)
    ctx = FrameContext(0, 0.0, "1/30", frame.copy(), art, tr)
    out_none = none_node.process(ctx, pool).frame_bgr
    assert np.array_equal(out_none, frame)

    for preset in FACE_LIGHTING_PRESETS:
        if preset == "none":
            continue
        node = FaceAwareLightingNode(preset, strength=0.5)
        ctx = FrameContext(0, 0.0, "1/30", frame.copy(), art, tr)
        out = node.process(ctx, pool).frame_bgr
        assert out.shape == frame.shape and out.dtype == np.uint8
        assert not np.array_equal(out, frame)


def test_subject_lock_preserves_size_and_reframes():
    frame = np.full((240, 320, 3), 80, dtype=np.uint8)
    art = _dummy_artifacts(320, 240)
    tr = FrameTrackState(0, 0.0, face_bbox=(120, 50, 80, 90), face_score=0.95, track_id=1)
    pool = BoundedBufferPool()

    node_same = SubjectLockNode(SubjectLockConfig(enabled=True, target_aspect=None, stabilize=False))
    ctx = FrameContext(0, 0.0, "1/30", frame.copy(), art, tr)
    out_same = node_same.process(ctx, pool).frame_bgr
    assert out_same.shape == (240, 320, 3)

    node_vert = SubjectLockNode(SubjectLockConfig(enabled=True, target_aspect=9.0 / 16.0, stabilize=False))
    ctx2 = FrameContext(0, 0.0, "1/30", frame.copy(), art, tr)
    out_vert = node_vert.process(ctx2, pool).frame_bgr
    assert out_vert.shape[1] < out_vert.shape[0]


def test_canonical_pipeline_exact_frame_count_cleanup_and_source_integrity(tmp_path):
    src = Path(r"E:\CreatorEngine\work\synthetic_clips\synth_lowlight_noisy_360p.mp4")
    out = tmp_path / "p2_out.mp4"
    tmp_work = tmp_path / "p2_tmp"
    h_before = sha256_file(src)
    rep = run_canonical_pipeline(
        src,
        out,
        PipelineOptions(work_dir=tmp_work, sample_stride=5, keep_temp=False),
    )
    assert rep["status"] == "completed"
    assert rep["frame_count_exact"] is True
    assert rep["frames_output"] == rep["frames_source"]
    assert rep["verification"]["passed"] is True
    assert sha256_file(src) == h_before
    # Automatic cleanup: no run_* folders left behind
    if tmp_work.exists():
        assert list(tmp_work.glob("run_*")) == []
