"""Phase 5 regression tests: stabilized native backend (quarter-res motion gate,
portable AVX2 dispatch, standalone DLL deps, separable Gaussian sharpening,
shared CLAHE activation parity), selective neural planner, and graceful fallback.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from engine.effects.clean_grade import (
    CleanGradeConfig,
    compute_adaptive_sharpen_params,
    compute_clahe_blend,
)
from engine.effects.neural_restoration import (
    DNCNN_ONNX_PATH,
    NeuralRestorationNode,
    SCUNET_ONNX_PATH,
    get_model_availability,
    is_onnxruntime_available,
    plan_selective_neural,
)
from engine.media.hashes import sha256_file
from engine.pipeline.backends import (
    NATIVE_DLL_PATH,
    NativeCppBackend,
    SHARPEN_MODE_BOX_3X3,
    SHARPEN_MODE_GAUSS_3X3,
    SHARPEN_MODE_GAUSS_5X5,
    get_backend_capabilities,
)
from engine.pipeline.nodes import AnalysisArtifacts, BoundedBufferPool, FrameContext, FrameTrackState
from engine.pipeline.runner import PipelineOptions, run_canonical_pipeline


def _art(**kw) -> AnalysisArtifacts:
    d = dict(
        source_path="x.mp4", source_sha256="abc", width=320, height=240, nb_frames=10,
        duration_s=1.0, is_vfr=False, is_hdr=False, has_audio=False, audio_sample_rate=48000,
        active_rect=(0, 0, 320, 240), border_detected=False, frames_analyzed=4, sample_stride=4,
        luma_p1_avg=20.0, luma_p50_avg=130.0, luma_p99_avg=240.0, shadow_clip_pct=0.5,
        highlight_clip_pct=0.5, contrast_std=42.0, haze_score=0.25, noise_sigma=0.45,
        blocking_ratio=1.05, sharpness_laplacian=80.0, motion_blur_score=0.2,
        wb_gains_bgr=[1.0, 1.0, 1.0], color_cast_strength=0.02,
    )
    d.update(kw)
    return AnalysisArtifacts(**d)


def _id_lut() -> np.ndarray:
    r = np.arange(256, dtype=np.uint8)
    return np.stack([r, r, r], axis=1).reshape(1, 256, 3)


def test_native_cpu_features_and_portable_dll_caps():
    caps = get_backend_capabilities()
    assert caps["native_dll_external_deps"] == ["KERNEL32.dll", "msvcrt.dll"]
    if NATIVE_DLL_PATH.exists():
        assert caps["native_cpp_available"] is True
        assert caps["native_simd_dispatch"] in ("avx2_dispatch", "sse42_portable", "scalar_portable")


def test_native_quarter_res_motion_gate_suppresses_static_noise():
    if not NATIVE_DLL_PATH.exists():
        pytest.skip("creator_kernels.dll not built")
    rng = np.random.default_rng(7)
    base = np.full((128, 160, 3), 120, dtype=np.uint8)
    f1 = np.clip(base.astype(np.int16) + rng.integers(-6, 7, size=base.shape), 0, 255).astype(np.uint8)
    f2 = np.clip(base.astype(np.int16) + rng.integers(-6, 7, size=base.shape), 0, 255).astype(np.uint8)
    be = NativeCppBackend()
    lut = _id_lut()
    be.process_frame(
        f1, bgr_lut_u8=lut, face_lut_u8=None, face_mask_small_u8=None,
        temporal_strength=0.40, motion_thresh=16.0, saturation=1.0,
        skin_protect=0.0, enable_skin_protect=False, skin_chroma=None,
        enable_sharpen=False, sharpen_amount=0.0, sharpen_edge_gate=30,
        sharpen_coring=3, sharpen_max_delta=14,
    )
    out2, is_cut = be.process_frame(
        f2, bgr_lut_u8=lut, face_lut_u8=None, face_mask_small_u8=None,
        temporal_strength=0.40, motion_thresh=16.0, saturation=1.0,
        skin_protect=0.0, enable_skin_protect=False, skin_chroma=None,
        enable_sharpen=False, sharpen_amount=0.0, sharpen_edge_gate=30,
        sharpen_coring=3, sharpen_max_delta=14,
    )
    assert is_cut is False
    # Temporal smoothing reduces variance relative to raw noisy frame f2
    assert float(np.std(out2.astype(np.float32))) < float(np.std(f2.astype(np.float32)))


def test_native_separable_gaussian_sharpen_modes_and_pre_clahe_path():
    if not NATIVE_DLL_PATH.exists():
        pytest.skip("creator_kernels.dll not built")
    img = np.full((120, 160, 3), 90, dtype=np.uint8)
    img[:, 80:, :] = 180
    lut = _id_lut()
    for mode in (SHARPEN_MODE_BOX_3X3, SHARPEN_MODE_GAUSS_3X3, SHARPEN_MODE_GAUSS_5X5):
        be = NativeCppBackend()
        pre, _ = be.run_temporal_and_lut(img, bgr_lut_u8=lut, temporal_strength=0.2, motion_thresh=16.0)
        assert pre.shape == img.shape and pre.dtype == np.uint8
        out, _ = be.process_frame(
            pre, bgr_lut_u8=lut, face_lut_u8=None, face_mask_small_u8=None,
            temporal_strength=0.0, motion_thresh=16.0, saturation=1.0,
            skin_protect=0.0, enable_skin_protect=False, skin_chroma=None,
            enable_sharpen=True, sharpen_amount=0.35, sharpen_edge_gate=20,
            sharpen_coring=2, sharpen_max_delta=14, sharpen_mode=mode, skip_td_lut=True,
        )
        assert out.shape == img.shape and out.dtype == np.uint8
        # Edge gets enhanced without blowout
        assert int(out[60, 80, 0]) >= 180


def test_shared_clahe_and_sharpen_param_helpers():
    cfg = CleanGradeConfig.from_json()
    clean_art = _art(noise_sigma=0.2, haze_score=0.0, contrast_std=65.0)
    hazy_art = _art(noise_sigma=0.35, haze_score=0.35, contrast_std=42.0)
    very_noisy_art = _art(noise_sigma=1.5, haze_score=0.35, contrast_std=40.0)
    assert compute_clahe_blend(cfg, clean_art) == 0.0
    assert compute_clahe_blend(cfg, hazy_art) > 0.03
    assert compute_clahe_blend(cfg, very_noisy_art) == 0.0  # damped to zero on very noisy clips!
    g1, c1 = compute_adaptive_sharpen_params(cfg, clean_art)
    g2, c2 = compute_adaptive_sharpen_params(cfg, very_noisy_art)
    assert g2 > g1 and c2 > c1


def test_selective_neural_planner_logic_and_vram_budget():
    clean = _art(noise_sigma=0.30, blocking_ratio=1.02, luma_p50_avg=135.0)
    noisy = _art(noise_sigma=1.40, blocking_ratio=1.05, luma_p50_avg=70.0)
    severe_noisy = _art(noise_sigma=1.80, blocking_ratio=1.05, luma_p50_avg=60.0)
    blocky = _art(noise_sigma=0.90, blocking_ratio=1.45, luma_p50_avg=110.0)

    # Off by default
    p_off = plan_selective_neural(noisy, requested_mode="off")
    assert p_off.activated is False and p_off.selected_model == "none"

    if not is_onnxruntime_available():
        pytest.skip("onnxruntime not installed")

    # Auto skips clean clips (native is sufficient)
    p_clean = plan_selective_neural(clean, requested_mode="auto")
    assert p_clean.activated is False and p_clean.selected_model == "none"

    # Auto keeps DnCNN OFF at 1.40 (< 1.50 severe-noise threshold) and activates at 1.80
    if DNCNN_ONNX_PATH.exists():
        p_mod = plan_selective_neural(noisy, requested_mode="auto")
        assert p_mod.activated is False and p_mod.selected_model == "none"
        p_noisy = plan_selective_neural(severe_noisy, requested_mode="auto")
        assert p_noisy.activated is True and p_noisy.selected_model == "dncnn"
        assert 0.0 < p_noisy.blend_strength <= 0.75

    # Phase 8 strict policy: auto keeps DnCNN OFF below noise_sigma=1.50 (prevents over-smoothing real portraits!)
    if DNCNN_ONNX_PATH.exists():
        p_blocky = plan_selective_neural(blocky, requested_mode="auto")
        assert p_blocky.activated is False and p_blocky.selected_model == "none"
        severe = _art(noise_sigma=2.20, blocking_ratio=1.20, luma_p50_avg=60.0)
        p_severe = plan_selective_neural(severe, requested_mode="auto")
        assert p_severe.activated is True and p_severe.selected_model == "dncnn"
    # Explicit SCUNet still respects VRAM budget guard
    if SCUNET_ONNX_PATH.exists() and SCUNET_ONNX_PATH.with_suffix(".onnx.data").exists():
        p_sc = plan_selective_neural(blocky, requested_mode="scunet")
        assert p_sc.activated is True and p_sc.selected_model == "scunet"
        p_oom = plan_selective_neural(blocky, requested_mode="scunet", free_vram_mb=800.0)
        assert p_oom.activated is False and "VRAM" in p_oom.reason


def test_neural_node_graceful_fallback_when_inactive():
    art = _art()
    plan = plan_selective_neural(art, requested_mode="off")
    node = NeuralRestorationNode(plan)
    fr = np.full((64, 64, 3), 100, dtype=np.uint8)
    ctx = FrameContext(0, 0.0, "1/30", fr.copy(), art, FrameTrackState(0, 0.0))
    out = node.process(ctx, BoundedBufferPool()).frame_bgr
    assert np.array_equal(out, fr)


def test_phase5_pipeline_default_neural_off_exact_frames(tmp_path):
    src = Path(r"E:\CreatorEngine\work\synthetic_clips\synth_lowlight_noisy_360p.mp4")
    out = tmp_path / "p5_native.mp4"
    h0 = sha256_file(src)
    rep = run_canonical_pipeline(src, out, PipelineOptions(runtime_profile="creator", backend="native_cpp", neural_mode="off", work_dir=tmp_path / "w"))
    assert rep["status"] == "completed"
    assert rep["frame_count_exact"] is True
    assert rep["neural_restoration"]["activated"] is False
    assert sha256_file(src) == h0
