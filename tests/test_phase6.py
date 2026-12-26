"""Phase 6 regression tests: Virtual Cinematographer (portrait matting, monocular depth,
subject-aware 2D lighting, independent background control, 6 adaptive presets, and
motion-aware face/body Subject Lock with reacquisition & vertical reframing).
"""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pytest

from engine.effects.cinema_presets import (
    CINEMA_PRESETS,
    CINEMA_PRESET_NAMES,
    apply_cinema_preset_to_grade_cfg,
    get_cinema_preset,
)
from engine.effects.cinematography import (
    MIDAS_SMALL_ONNX_PATH,
    MODNET_ONNX_PATH,
    PPHUMANSEG_ONNX_PATH,
    SubjectLightingParams,
    apply_subject_and_background_grade,
    compute_body_bbox_from_matte,
    get_cinematography_model_status,
)
from engine.effects.clean_grade import CleanGradeConfig
from engine.media.hashes import sha256_file
from engine.pipeline.nodes import AnalysisArtifacts, BoundedBufferPool, FrameContext, FrameTrackState
from engine.pipeline.runner import PipelineOptions, run_canonical_pipeline
from engine.tracking.subject_lock import LOCK_MODES, SubjectLockConfig, SubjectLockNode


def _art(**kw) -> AnalysisArtifacts:
    d = dict(
        source_path="x.mp4", source_sha256="abc", width=320, height=240, nb_frames=10,
        duration_s=1.0, is_vfr=False, is_hdr=False, has_audio=False, audio_sample_rate=48000,
        active_rect=(0, 0, 320, 240), border_detected=False, frames_analyzed=4, sample_stride=4,
        luma_p1_avg=25.0, luma_p50_avg=130.0, luma_p99_avg=240.0, shadow_clip_pct=0.5,
        highlight_clip_pct=0.5, contrast_std=48.0, haze_score=0.1, noise_sigma=0.4,
        blocking_ratio=1.05, sharpness_laplacian=80.0, motion_blur_score=0.2,
        wb_gains_bgr=[1.0, 1.0, 1.0], color_cast_strength=0.02,
    )
    d.update(kw)
    return AnalysisArtifacts(**d)


def test_cinematography_model_status_and_presets():
    st = get_cinematography_model_status()
    assert "modnet_available" in st and "pphumanseg_available" in st and "midas_small_available" in st
    assert "natural_creator" in CINEMA_PRESET_NAMES and len(CINEMA_PRESET_NAMES) == 7
    for name in ("natural_creator", "natural_daylight", "clean_tech", "clean_studio", "soft_cinema", "premium_podcast", "neutral_documentary", "auto_creator_match"):
        p = get_cinema_preset(name)
        assert p.name in CINEMA_PRESETS
    # Scene adaptation pulls background down on backlit/clipped footage
    backlit = _art(highlight_clip_pct=12.0, luma_p50_avg=80.0)
    base = get_cinema_preset("natural_daylight")
    adp = get_cinema_preset("natural_daylight", backlit)
    assert adp.lighting.bg_exposure_ev < base.lighting.bg_exposure_ev
    assert adp.lighting.subject_exposure_ev > base.lighting.subject_exposure_ev

    # Coordinated grade config disables duplicate ellipse face lift
    cfg = CleanGradeConfig.from_json()
    apply_cinema_preset_to_grade_cfg(cfg, adp)
    assert cfg.enable_face_lift is False


def test_subject_and_background_processed_independently():
    frame = np.full((120, 160, 3), 120, dtype=np.uint8)
    matte = np.zeros((120, 160), dtype=np.uint8)
    matte[20:100, 50:110] = 255
    depth = np.zeros((120, 160), dtype=np.uint8)
    depth[20:100, 50:110] = 230

    bbox = compute_body_bbox_from_matte(matte)
    assert bbox == (50, 20, 60, 80)

    params = SubjectLightingParams(
        subject_exposure_ev=0.25,
        bg_exposure_ev=-0.45,
        bg_saturation=0.75,
        bg_blur_strength=0.40,
    )
    out = apply_subject_and_background_grade(frame, matte, params, face_bbox=(65, 25, 30, 35), depth_u8=depth)
    assert out.shape == frame.shape and out.dtype == np.uint8
    # Subject brighter than background!
    assert float(np.mean(out[60, 80])) > float(np.mean(out[5, 5])) + 30.0


def test_subject_lock_modes_reacquisition_and_vertical_reframe():
    art = _art(width=320, height=180)
    pool = BoundedBufferPool()
    img = np.full((180, 320, 3), 100, dtype=np.uint8)
    for mode in LOCK_MODES:
        node = SubjectLockNode(SubjectLockConfig(enabled=True, lock_mode=mode, stabilize=False, reacquire_hold_frames=5))
        # Frame 0: visible face + matte body
        matte = np.zeros((180, 320), dtype=np.uint8)
        matte[30:170, 110:210] = 255
        c0 = FrameContext(0, 0.0, "1/30", img.copy(), art, FrameTrackState(0, 0.0, face_bbox=(140, 40, 40, 50)))
        c0.state["subject_matte_u8"] = matte
        o0 = node.process(c0, pool)
        assert o0.frame_bgr.shape == img.shape
        # Frame 1: brief occlusion (no detections)
        c1 = FrameContext(1, 0.03, "1/30", img.copy(), art, FrameTrackState(1, 0.03))
        node.process(c1, pool)
        # Frame 2: subject returns -> reacquisition counted
        c2 = FrameContext(2, 0.06, "1/30", img.copy(), art, FrameTrackState(2, 0.06, face_bbox=(145, 42, 40, 50)))
        node.process(c2, pool)
        assert node.reacquisitions >= 1

    # 9:16 vertical reframe
    vnode = SubjectLockNode(SubjectLockConfig(enabled=True, target_aspect=9.0 / 16.0, stabilize=False))
    cv_ctx = FrameContext(0, 0.0, "1/30", img.copy(), art, FrameTrackState(0, 0.0, face_bbox=(140, 40, 40, 50)))
    vo = vnode.process(cv_ctx, pool)
    assert vo.frame_bgr.shape[1] < vo.frame_bgr.shape[0]


def test_phase6_pipeline_pphumanseg_daylight_exact_frames(tmp_path):
    if not PPHUMANSEG_ONNX_PATH.exists():
        pytest.skip("PP-HumanSeg ONNX not downloaded")
    src = Path(r"E:\CreatorEngine\work\synthetic_clips\synth_lowlight_noisy_360p.mp4")
    out = tmp_path / "p6_day.mp4"
    h0 = sha256_file(src)
    with av.open(str(src)) as c:
        vs = c.streams.video[0]
        tb = float(vs.time_base)
        ps = [float(f.pts * tb) for f in c.decode(video=0) if f.pts is not None]

    rep = run_canonical_pipeline(
        src, out,
        PipelineOptions(
            cinema_preset="natural_daylight",
            seg_backend="pphumanseg",
            seg_stride=4,
            work_dir=tmp_path / "w",
        ),
    )
    assert rep["status"] == "completed"
    assert rep["frame_count_exact"] is True
    assert rep["virtual_cinematographer"]["preset"] == "natural_daylight"
    assert sha256_file(src) == h0
    with av.open(str(out)) as c:
        vs = c.streams.video[0]
        tb = float(vs.time_base)
        po = [float(f.pts * tb) for f in c.decode(video=0) if f.pts is not None]
    assert max(abs(a - b) for a, b in zip(ps, po)) == 0.0
