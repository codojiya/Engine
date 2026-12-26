"""Phase 4 regression tests: hardware-independent backend interface, fused OpenMP C++
kernel (`native_cpp`), shot-transition temporal reset, identity/mask/coring invariants,
and end-to-end streaming pipeline parity against `cpu_python`.
"""

from __future__ import annotations

from pathlib import Path

import av
import cv2
import numpy as np
import pytest

from engine.media.hashes import sha256_file
from engine.pipeline.backends import (
    NATIVE_DLL_PATH,
    NativeCppBackend,
    get_backend_capabilities,
    select_backend,
)
from engine.pipeline.runner import PipelineOptions, run_canonical_pipeline


def _identity_lut_u8() -> np.ndarray:
    ramp = np.arange(256, dtype=np.uint8)
    return np.stack([ramp, ramp, ramp], axis=1).reshape(1, 256, 3)


def _extract_pts(path: Path) -> list[float]:
    with av.open(str(path)) as c:
        vs = c.streams.video[0]
        tb = float(vs.time_base)
        return [float(f.pts * tb) for f in c.decode(video=0) if f.pts is not None]


def test_backend_capabilities_and_selection():
    caps = get_backend_capabilities()
    assert caps["cpu_python_available"] is True
    assert caps["recommended_backend"] in ("native_cpp", "cpu_python")
    assert select_backend("cpu_python") == "cpu_python"
    assert select_backend("auto") in ("native_cpp", "cpu_python")
    if NATIVE_DLL_PATH.exists():
        assert caps["native_cpp_available"] is True
        assert select_backend("native_cpp") == "native_cpp"
        assert select_backend("auto") == "native_cpp"


def test_native_cpp_identity_passthrough():
    if not NATIVE_DLL_PATH.exists():
        pytest.skip("creator_kernels.dll not built")
    rng = np.random.default_rng(7)
    src = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
    be = NativeCppBackend()
    out, is_cut = be.process_frame(
        src,
        bgr_lut_u8=_identity_lut_u8(),
        face_lut_u8=None,
        face_mask_small_u8=None,
        temporal_strength=0.0,
        motion_thresh=16.0,
        saturation=1.0,
        skin_protect=0.0,
        enable_skin_protect=False,
        skin_chroma=None,
        enable_sharpen=False,
        sharpen_amount=0.0,
        sharpen_edge_gate=30,
        sharpen_coring=3,
        sharpen_max_delta=14,
    )
    assert is_cut is True  # first frame resets temporal state
    assert out.shape == src.shape and out.dtype == np.uint8
    assert np.array_equal(out, src)


def test_native_cpp_shot_cut_resets_temporal_state():
    if not NATIVE_DLL_PATH.exists():
        pytest.skip("creator_kernels.dll not built")
    be = NativeCppBackend()
    dark = np.full((120, 160, 3), 25, dtype=np.uint8)
    bright = np.full((120, 160, 3), 210, dtype=np.uint8)
    lut = _identity_lut_u8()

    _, cut1 = be.process_frame(
        dark, bgr_lut_u8=lut, face_lut_u8=None, face_mask_small_u8=None,
        temporal_strength=0.4, motion_thresh=40.0, saturation=1.0,
        skin_protect=0.0, enable_skin_protect=False, skin_chroma=None,
        enable_sharpen=False, sharpen_amount=0.0, sharpen_edge_gate=30,
        sharpen_coring=3, sharpen_max_delta=14,
    )
    _, cut2 = be.process_frame(
        dark, bgr_lut_u8=lut, face_lut_u8=None, face_mask_small_u8=None,
        temporal_strength=0.4, motion_thresh=40.0, saturation=1.0,
        skin_protect=0.0, enable_skin_protect=False, skin_chroma=None,
        enable_sharpen=False, sharpen_amount=0.0, sharpen_edge_gate=30,
        sharpen_coring=3, sharpen_max_delta=14,
    )
    out_jump, cut3 = be.process_frame(
        bright, bgr_lut_u8=lut, face_lut_u8=None, face_mask_small_u8=None,
        temporal_strength=0.4, motion_thresh=40.0, saturation=1.0,
        skin_protect=0.0, enable_skin_protect=False, skin_chroma=None,
        enable_sharpen=False, sharpen_amount=0.0, sharpen_edge_gate=30,
        sharpen_coring=3, sharpen_max_delta=14,
    )
    assert cut1 is True
    assert cut2 is False
    assert cut3 is True
    # No ghosting from dark frame after shot cut
    assert np.array_equal(out_jump, bright)


def test_native_cpp_quarter_res_face_lift_mask_localized():
    if not NATIVE_DLL_PATH.exists():
        pytest.skip("creator_kernels.dll not built")
    be = NativeCppBackend()
    src = np.full((120, 160, 3), 100, dtype=np.uint8)
    face_lut = np.clip(np.arange(256, dtype=np.int32) + 24, 0, 255).astype(np.uint8)
    mask_s = np.zeros((30, 40), dtype=np.uint8)
    mask_s[10:20, 15:25] = 255
    out, _ = be.process_frame(
        src, bgr_lut_u8=_identity_lut_u8(), face_lut_u8=face_lut, face_mask_small_u8=mask_s,
        temporal_strength=0.0, motion_thresh=16.0, saturation=1.0,
        skin_protect=0.0, enable_skin_protect=False, skin_chroma=None,
        enable_sharpen=False, sharpen_amount=0.0, sharpen_edge_gate=30,
        sharpen_coring=3, sharpen_max_delta=14,
    )
    # Corner outside mask remains exact; center inside mask is lifted
    assert int(out[0, 0, 0]) == 100
    assert int(out[60, 80, 0]) > 118


def test_native_cpp_cored_sharpen_suppresses_flat_noise():
    if not NATIVE_DLL_PATH.exists():
        pytest.skip("creator_kernels.dll not built")
    rng = np.random.default_rng(123)
    base = np.full((180, 240, 3), 128, dtype=np.uint8)
    noisy = np.clip(base.astype(np.int16) + rng.integers(-2, 3, size=base.shape), 0, 255).astype(np.uint8)
    be = NativeCppBackend()
    out, _ = be.process_frame(
        noisy, bgr_lut_u8=_identity_lut_u8(), face_lut_u8=None, face_mask_small_u8=None,
        temporal_strength=0.0, motion_thresh=16.0, saturation=1.0,
        skin_protect=0.0, enable_skin_protect=False, skin_chroma=None,
        enable_sharpen=True, sharpen_amount=0.35, sharpen_edge_gate=42,
        sharpen_coring=4, sharpen_max_delta=14,
    )
    in_std = float(np.std(cv2.Laplacian(cv2.cvtColor(noisy, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.CV_32F)))
    out_std = float(np.std(cv2.Laplacian(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.CV_32F)))
    assert out_std <= in_std * 1.05


def test_native_cpp_skin_protection_reduces_chroma_boost():
    if not NATIVE_DLL_PATH.exists():
        pytest.skip("creator_kernels.dll not built")
    # Warm skin-like BGR pixel (Cr in 133..173, Cb in 77..127)
    skin_px = np.full((64, 64, 3), (120, 155, 200), dtype=np.uint8)
    be1 = NativeCppBackend()
    be2 = NativeCppBackend()
    out_unprot, _ = be1.process_frame(
        skin_px, bgr_lut_u8=_identity_lut_u8(), face_lut_u8=None, face_mask_small_u8=None,
        temporal_strength=0.0, motion_thresh=16.0, saturation=1.35,
        skin_protect=0.80, enable_skin_protect=False, skin_chroma=None,
        enable_sharpen=False, sharpen_amount=0.0, sharpen_edge_gate=30,
        sharpen_coring=3, sharpen_max_delta=14,
    )
    out_prot, _ = be2.process_frame(
        skin_px, bgr_lut_u8=_identity_lut_u8(), face_lut_u8=None, face_mask_small_u8=None,
        temporal_strength=0.0, motion_thresh=16.0, saturation=1.35,
        skin_protect=0.80, enable_skin_protect=True, skin_chroma=None,
        enable_sharpen=False, sharpen_amount=0.0, sharpen_edge_gate=30,
        sharpen_coring=3, sharpen_max_delta=14,
    )
    delta_unprot = float(np.mean(np.abs(out_unprot.astype(np.float32) - skin_px.astype(np.float32))))
    delta_prot = float(np.mean(np.abs(out_prot.astype(np.float32) - skin_px.astype(np.float32))))
    assert delta_prot < delta_unprot


def test_canonical_pipeline_native_vs_cpu_python_parity(tmp_path):
    if not NATIVE_DLL_PATH.exists():
        pytest.skip("creator_kernels.dll not built")
    src = Path(r"E:\CreatorEngine\work\synthetic_clips\synth_lowlight_noisy_360p.mp4")
    h0 = sha256_file(src)
    pts_src = _extract_pts(src)

    out_nat = tmp_path / "nat.mp4"
    out_cpu = tmp_path / "cpu.mp4"
    w_nat = tmp_path / "w_nat"
    w_cpu = tmp_path / "w_cpu"

    rep_nat = run_canonical_pipeline(src, out_nat, PipelineOptions(runtime_profile="creator", backend="native_cpp", work_dir=w_nat))
    rep_cpu = run_canonical_pipeline(src, out_cpu, PipelineOptions(runtime_profile="creator", backend="cpu_python", work_dir=w_cpu))

    assert rep_nat["status"] == "completed" and rep_nat["backend_used"] == "native_cpp"
    assert rep_cpu["status"] == "completed" and rep_cpu["backend_used"] == "cpu_python"
    assert rep_nat["frame_count_exact"] is True and rep_cpu["frame_count_exact"] is True
    assert rep_nat["frames_output"] == rep_cpu["frames_output"] == rep_nat["frames_source"]
    assert sha256_file(src) == h0

    pts_nat = _extract_pts(out_nat)
    pts_cpu = _extract_pts(out_cpu)
    assert max(abs(a - b) for a, b in zip(pts_src, pts_nat)) == 0.0
    assert max(abs(a - b) for a, b in zip(pts_src, pts_cpu)) == 0.0

    # Temp run directories are auto-cleaned
    assert not list(w_nat.glob("run_*"))
    assert not list(w_cpu.glob("run_*"))
