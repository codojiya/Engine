"""Independent QA tests for Creator Engine Stage 9.

Tests:
- MODEL_REGISTRY / list_model_status:
  - all models have VRAM budget < 4096 MB (RTX 2050 4 GB compatible)
  - face_restore has enabled_by_default=False and commercial_ok=False
  - missing models report installed=False
  - present model file in custom models_dir reports installed=True only for that model
- apply_motion_deblur:
  - exact identity & non-aliasing copy at strength=0 (and negative / sub-threshold)
  - runs cleanly on synthetic motion-blurred frame and increases Laplacian variance when strength > 0
  - preserves shape, uint8 dtype, and does not mutate input
  - handles even kernel_len, non-zero angle_deg, and clamps strength > 1.0
- apply_upscale_tiled:
  - exact identity & non-aliasing copy at scale=1 with backend label "identity"
  - produces exact 2x dimensions at scale=2 with backend label "lanczos_sharpen_fallback"
  - produces no tile seam artifacts (consistent with untiled upscale)
  - handles odd dimensions, sharpen=0.0 matching cv2.INTER_LANCZOS4, and clamps scale to [1, 4]
- apply_face_detail_restore:
  - strictly identity when enabled=False (default) EVEN IF strength=1.0
  - strictly identity when enabled=True and strength=0.0
  - increases ROI sharpness when enabled=True, strength > 0 while leaving distant corners unchanged
  - handles empty/out-of-bounds face_bbox gracefully without crashing or mutating input
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from engine.effects.restore_advanced import (
    _motion_psf,
    apply_face_detail_restore,
    apply_motion_deblur,
    apply_upscale_tiled,
)
from engine.models.registry import MODEL_REGISTRY, list_model_status


def _make_textured_frame(h: int = 240, w: int = 320, seed: int = 7) -> np.ndarray:
    """Create a rich, textured synthetic BGR uint8 frame with crisp edges."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    checker = ((xx // 8 + yy // 8) % 2).astype(np.float32)

    b = 40.0 + 160.0 * checker + 20.0 * np.sin(xx / 14.0)
    g = 80.0 + 120.0 * (1.0 - checker) + 25.0 * np.cos(yy / 17.0)
    r = 185.0 - 130.0 * checker + 20.0 * np.sin((xx + yy) / 21.0)
    frame = np.stack([b, g, r], axis=-1)

    # Add deterministic crisp geometric edges / fine lines
    frame = np.clip(frame + rng.normal(0.0, 2.0, size=frame.shape), 0, 255).astype(np.uint8)
    cv2.rectangle(frame, (30, 30), (140, 140), (240, 220, 180), 2)
    cv2.circle(frame, (w // 2, h // 2), 45, (20, 230, 250), 2)
    return frame


def _laplacian_var(frame_bgr: np.ndarray, mask: np.ndarray | None = None) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    if mask is not None:
        return float(np.var(lap[mask]))
    return float(np.var(lap))


def _apply_synthetic_motion_blur(
    frame_bgr: np.ndarray,
    kernel_len: int = 9,
    angle_deg: float = 0.0,
) -> np.ndarray:
    psf = _motion_psf(kernel_len, angle_deg)
    blurred = cv2.filter2D(frame_bgr, -1, psf, borderType=cv2.BORDER_REFLECT_101)
    return blurred


# ---------------------------------------------------------------------------
# MODEL_REGISTRY / list_model_status
# ---------------------------------------------------------------------------


def test_model_registry_vram_budgets_and_metadata() -> None:
    assert len(MODEL_REGISTRY) > 0
    for model_id, spec in MODEL_REGISTRY.items():
        assert spec.model_id == model_id
        assert spec.filename
        assert spec.purpose
        assert spec.licence
        assert 0 < spec.est_vram_mb < 4096, (
            f"Model {model_id!r} exceeds RTX 2050 4 GB VRAM budget: {spec.est_vram_mb} MB"
        )


def test_model_registry_face_restore_disabled_and_non_commercial() -> None:
    assert "face_restore" in MODEL_REGISTRY
    spec = MODEL_REGISTRY["face_restore"]
    assert spec.enabled_by_default is False
    assert spec.commercial_ok is False


def test_list_model_status_reports_missing_models_as_not_installed(tmp_path: Path) -> None:
    statuses = list_model_status(tmp_path)
    assert len(statuses) == len(MODEL_REGISTRY)
    for status in statuses:
        assert status["installed"] is False
        assert Path(str(status["path"])).parent == tmp_path


def test_list_model_status_detects_installed_model(tmp_path: Path) -> None:
    target = MODEL_REGISTRY["yunet_face"]
    (tmp_path / target.filename).write_bytes(b"dummy-onnx-bytes")

    statuses = {str(s["model_id"]): s for s in list_model_status(tmp_path)}
    assert statuses["yunet_face"]["installed"] is True
    for model_id, s in statuses.items():
        if model_id != "yunet_face":
            assert s["installed"] is False


# ---------------------------------------------------------------------------
# apply_motion_deblur
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strength", [0.0, -0.5, 1e-5])
def test_motion_deblur_identity_at_zero_strength(strength: float) -> None:
    frame = _make_textured_frame(120, 160)
    original = frame.copy()
    out = apply_motion_deblur(frame, strength=strength)

    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    assert np.array_equal(out, original)
    assert out is not frame
    assert not np.shares_memory(out, frame)


def test_motion_deblur_increases_sharpness_on_synthetic_blur() -> None:
    sharp = _make_textured_frame(180, 240)
    blurred = _apply_synthetic_motion_blur(sharp, kernel_len=9, angle_deg=0.0)
    blurred_copy = blurred.copy()

    blur_var = _laplacian_var(blurred)
    restored = apply_motion_deblur(blurred, strength=0.8, angle_deg=0.0, kernel_len=9)
    restored_var = _laplacian_var(restored)

    assert np.array_equal(blurred, blurred_copy), "Input frame must not be mutated"
    assert restored.shape == blurred.shape
    assert restored.dtype == np.uint8
    assert restored_var > blur_var * 1.5, (
        f"Expected motion deblur to raise Laplacian variance well above {blur_var:.2f}, "
        f"got {restored_var:.2f}"
    )


def test_motion_deblur_handles_even_kernel_angle_and_clamping() -> None:
    sharp = _make_textured_frame(128, 160)
    blurred = _apply_synthetic_motion_blur(sharp, kernel_len=7, angle_deg=45.0)

    out_clamped = apply_motion_deblur(blurred, strength=2.5, angle_deg=45.0, kernel_len=6)
    out_one = apply_motion_deblur(blurred, strength=1.0, angle_deg=45.0, kernel_len=6)

    assert out_clamped.shape == blurred.shape
    assert out_clamped.dtype == np.uint8
    assert np.array_equal(out_clamped, out_one)


# ---------------------------------------------------------------------------
# apply_upscale_tiled
# ---------------------------------------------------------------------------


def test_upscale_tiled_identity_at_scale_one() -> None:
    frame = _make_textured_frame(100, 140)
    original = frame.copy()
    out, backend = apply_upscale_tiled(frame, scale=1)

    assert backend == "identity"
    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    assert np.array_equal(out, original)
    assert out is not frame
    assert not np.shares_memory(out, frame)


def test_upscale_tiled_x2_dimensions_and_backend_label() -> None:
    frame = _make_textured_frame(137, 193)  # odd dimensions
    original = frame.copy()
    out, backend = apply_upscale_tiled(frame, scale=2, tile_size=64, sharpen=0.15)

    assert backend == "lanczos_sharpen_fallback"
    assert out.shape == (frame.shape[0] * 2, frame.shape[1] * 2, 3)
    assert out.dtype == np.uint8
    assert np.array_equal(frame, original), "Input frame must not be mutated"


def test_upscale_tiled_no_tile_seam_artifacts() -> None:
    frame = _make_textured_frame(200, 260)
    tiled, backend_tiled = apply_upscale_tiled(frame, scale=2, tile_size=64, sharpen=0.15)
    untiled, backend_untiled = apply_upscale_tiled(frame, scale=2, tile_size=1024, sharpen=0.15)

    assert backend_tiled == "lanczos_sharpen_fallback"
    assert backend_untiled == "lanczos_sharpen_fallback"
    assert tiled.shape == untiled.shape

    diff = np.abs(tiled.astype(np.int16) - untiled.astype(np.int16))
    max_diff = int(diff.max())
    mean_diff = float(diff.mean())
    assert max_diff <= 1, f"Tile seam mismatch vs untiled: max_diff={max_diff}, mean_diff={mean_diff:.6f}"


def test_upscale_tiled_matches_lanczos_without_sharpen() -> None:
    frame = _make_textured_frame(150, 200)
    tiled, backend = apply_upscale_tiled(frame, scale=2, tile_size=64, sharpen=0.0)
    direct = cv2.resize(frame, (frame.shape[1] * 2, frame.shape[0] * 2), interpolation=cv2.INTER_LANCZOS4)

    assert backend == "lanczos_sharpen_fallback"
    diff = np.abs(tiled.astype(np.int16) - direct.astype(np.int16))
    assert int(diff.max()) <= 1, f"Tiled Lanczos diverged from direct resize: max_diff={int(diff.max())}"


def test_upscale_tiled_clamps_scale() -> None:
    frame = _make_textured_frame(32, 40)
    out_low, backend_low = apply_upscale_tiled(frame, scale=0)
    assert backend_low == "identity"
    assert out_low.shape == frame.shape

    out_high, backend_high = apply_upscale_tiled(frame, scale=10, tile_size=64)
    assert backend_high == "lanczos_sharpen_fallback"
    assert out_high.shape == (frame.shape[0] * 4, frame.shape[1] * 4, 3)


# ---------------------------------------------------------------------------
# apply_face_detail_restore
# ---------------------------------------------------------------------------


def test_face_detail_restore_strictly_identity_when_disabled_even_at_max_strength() -> None:
    frame = _make_textured_frame(240, 320)
    original = frame.copy()
    bbox = (90, 60, 120, 120)

    # Default enabled=False
    out_default = apply_face_detail_restore(frame, bbox, strength=1.0)
    assert np.array_equal(out_default, original)
    assert out_default is not frame
    assert not np.shares_memory(out_default, frame)

    # Explicit enabled=False
    out_explicit = apply_face_detail_restore(frame, bbox, enabled=False, strength=1.0)
    assert np.array_equal(out_explicit, original)
    assert not np.shares_memory(out_explicit, frame)


@pytest.mark.parametrize("strength", [0.0, -0.5, 1e-5])
def test_face_detail_restore_identity_when_enabled_with_zero_strength(strength: float) -> None:
    frame = _make_textured_frame(240, 320)
    original = frame.copy()
    bbox = (90, 60, 120, 120)

    out = apply_face_detail_restore(frame, bbox, enabled=True, strength=strength)
    assert np.array_equal(out, original)
    assert not np.shares_memory(out, frame)


def test_face_detail_restore_sharpens_roi_leaves_corners_unchanged() -> None:
    frame = _make_textured_frame(240, 320)
    original = frame.copy()
    bbox = (100, 60, 120, 120)  # x, y, w, h centered away from corners

    out = apply_face_detail_restore(frame, bbox, enabled=True, strength=0.8)

    assert np.array_equal(frame, original), "Input frame must not be mutated"
    assert out.shape == frame.shape
    assert out.dtype == np.uint8

    # Inner ROI mask strictly inside the ellipse
    roi_mask = np.zeros((240, 320), dtype=bool)
    roi_mask[90:150, 130:190] = True
    orig_var = _laplacian_var(frame, roi_mask)
    enh_var = _laplacian_var(out, roi_mask)
    assert enh_var > orig_var, (
        f"Expected ROI Laplacian variance to increase: orig={orig_var:.2f}, enh={enh_var:.2f}"
    )

    # Distant 30x30 corners must be completely untouched
    corners = [
        (slice(0, 30), slice(0, 30)),
        (slice(0, 30), slice(290, 320)),
        (slice(210, 240), slice(0, 30)),
        (slice(210, 240), slice(290, 320)),
    ]
    for ys, xs in corners:
        assert np.array_equal(out[ys, xs], original[ys, xs]), (
            f"Distant corner ({ys}, {xs}) was modified by face detail restore"
        )


@pytest.mark.parametrize(
    "bad_bbox",
    [
        (0, 0, 0, 50),
        (50, 50, 40, 0),
        (-100, -100, 20, 20),
        (500, 500, 50, 50),
        (100, 100, -20, 40),
    ],
)
def test_face_detail_restore_handles_invalid_bbox(bad_bbox: tuple[int, int, int, int]) -> None:
    frame = _make_textured_frame(120, 160)
    original = frame.copy()
    out = apply_face_detail_restore(frame, bad_bbox, enabled=True, strength=1.0)
    assert np.array_equal(out, original)
    assert out is not frame
    assert not np.shares_memory(out, frame)
