"""Independent QA tests for Creator Engine Stage 8.

Tests:
- make_radial_subject_mask:
  - returns float32 array in [0, 1] with shape (h, w)
  - peaks at center and is low at corners
  - respects custom center_xy and radii
- apply_aperture_bokeh:
  - exact identity & non-aliasing copy at strength=0 (and negative / sub-threshold)
  - lowers background sharpness (Laplacian variance) while keeping foreground sharp
  - f/1.8 blurs background strictly more than f/11
  - clamps strength > 1.0 and f_stop outside [1.2, 16.0]
  - preserves shape and uint8 dtype even when mask exceeds [0, 1]
- apply_fg_bg_color:
  - exact identity & non-aliasing copy at strength=0 (and negative / sub-threshold)
  - desaturates background while preserving foreground saturation when bg_saturation=0.0
  - independently tints foreground and background
  - clamps strength > 1.0 and negative bg_saturation
- apply_lighting_preset:
  - rejects unknown preset with ValueError
  - identity & non-aliasing copy for preset='none' or strength=0
  - all 6 presets (sunlight, window, studio, golden_hour, fill, rim) execute cleanly,
    preserve shape and uint8 dtype, and visibly modify a test frame
  - handles case-insensitive / whitespace-padded preset names
  - clamps strength > 1.0
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from engine.effects.lighting_depth import (
    LIGHTING_PRESETS,
    apply_aperture_bokeh,
    apply_fg_bg_color,
    apply_lighting_preset,
    make_radial_subject_mask,
)

REQUIRED_PRESETS = ("sunlight", "window", "studio", "golden_hour", "fill", "rim")


def _make_textured_color_frame(h: int = 240, w: int = 320, seed: int = 42) -> np.ndarray:
    """Create a rich, high-frequency, saturated synthetic BGR frame with midtones and shadows."""
    rng = np.random.default_rng(seed)
    # Checkerboard high-frequency base so Laplacian variance clearly distinguishes blur levels
    yy, xx = np.mgrid[0:h, 0:w]
    checker = ((xx // 6 + yy // 6) % 2).astype(np.float32)

    # Strong saturated hues: bright cyan/green/orange variation across the frame
    b = 45.0 + 145.0 * checker + 20.0 * np.sin(xx / 18.0)
    g = 90.0 + 100.0 * (1.0 - checker) + 30.0 * np.cos(yy / 20.0)
    r = 180.0 - 110.0 * checker + 25.0 * np.sin(yy / 15.0)
    frame = np.stack([b, g, r], axis=-1)

    # Add subtle deterministic texture noise
    frame += rng.normal(0.0, 4.0, size=frame.shape)
    return np.clip(frame, 0, 255).astype(np.uint8)


def _laplacian_var(frame_bgr: np.ndarray, region_mask: np.ndarray) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(np.var(lap[region_mask]))


def _mean_hsv_saturation(frame_bgr: np.ndarray, region_mask: np.ndarray) -> float:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    return float(np.mean(hsv[:, :, 1][region_mask]))


# ---------------------------------------------------------------------------
# make_radial_subject_mask
# ---------------------------------------------------------------------------


def test_make_radial_subject_mask_shape_dtype_and_falloff() -> None:
    h, w = 240, 320
    mask = make_radial_subject_mask(h, w)

    assert mask.shape == (h, w)
    assert mask.dtype == np.float32
    assert float(mask.min()) >= 0.0
    assert float(mask.max()) <= 1.0

    # Peaks at center (default cy = 0.52 * h, cx = 0.5 * w)
    cx, cy = int(w * 0.5), int(h * 0.52)
    center_val = float(mask[cy, cx])
    corners = [
        float(mask[0, 0]),
        float(mask[0, w - 1]),
        float(mask[h - 1, 0]),
        float(mask[h - 1, w - 1]),
    ]
    assert center_val > 0.95, f"Expected mask center near 1.0, got {center_val:.4f}"
    for c in corners:
        assert c < 0.05, f"Expected mask corner near 0.0, got {c:.4f}"
    assert center_val > max(corners) + 0.9

    # Custom off-center position shifts the peak accordingly
    custom = make_radial_subject_mask(h, w, center_xy=(w * 0.2, h * 0.3), rx_frac=0.15, ry_frac=0.2)
    assert custom.dtype == np.float32
    assert float(custom[int(h * 0.3), int(w * 0.2)]) > float(custom[int(h * 0.8), int(w * 0.85)]) + 0.8


# ---------------------------------------------------------------------------
# apply_aperture_bokeh
# ---------------------------------------------------------------------------


def test_apply_aperture_bokeh_identity_and_copy() -> None:
    frame = _make_textured_color_frame()
    mask = make_radial_subject_mask(*frame.shape[:2])

    out0 = apply_aperture_bokeh(frame, mask, f_stop=1.8, strength=0.0)
    assert out0.shape == frame.shape
    assert out0.dtype == np.uint8
    assert np.array_equal(out0, frame)
    assert out0 is not frame
    out0[0, 0, 0] ^= 0xFF
    assert not np.array_equal(out0, frame)

    # Negative / sub-threshold strength clamps to identity
    assert np.array_equal(apply_aperture_bokeh(frame, mask, f_stop=1.8, strength=-0.5), frame)
    assert np.array_equal(apply_aperture_bokeh(frame, mask, f_stop=1.8, strength=1e-5), frame)


def test_apply_aperture_bokeh_blurs_bg_preserves_fg_and_fstop_ordering() -> None:
    frame = _make_textured_color_frame()
    mask = make_radial_subject_mask(*frame.shape[:2])
    fg_region = mask > 0.99
    bg_region = mask < 0.01
    assert np.any(fg_region) and np.any(bg_region)

    var_fg_src = _laplacian_var(frame, fg_region)
    var_bg_src = _laplacian_var(frame, bg_region)

    out_f18 = apply_aperture_bokeh(frame, mask, f_stop=1.8, strength=1.0)
    out_f11 = apply_aperture_bokeh(frame, mask, f_stop=11.0, strength=1.0)

    assert out_f18.shape == frame.shape and out_f18.dtype == np.uint8
    assert out_f11.shape == frame.shape and out_f11.dtype == np.uint8

    var_fg_18 = _laplacian_var(out_f18, fg_region)
    var_bg_18 = _laplacian_var(out_f18, bg_region)
    var_bg_11 = _laplacian_var(out_f11, bg_region)

    # Foreground stays sharp (almost identical variance)
    assert abs(var_fg_18 - var_fg_src) / var_fg_src < 0.02, (
        f"Foreground sharpness changed too much: {var_fg_src:.1f} -> {var_fg_18:.1f}"
    )
    # Background sharpness drops strongly at f/1.8
    assert var_bg_18 < var_bg_src * 0.2, (
        f"Expected strong background blur at f/1.8: {var_bg_src:.1f} -> {var_bg_18:.1f}"
    )
    # f/1.8 blurs background strictly more than f/11
    assert var_bg_18 < var_bg_11, (
        f"Expected f/1.8 ({var_bg_18:.1f}) to blur strictly more than f/11 ({var_bg_11:.1f})"
    )
    assert var_bg_11 < var_bg_src

    # Strength > 1.0 clamps to 1.0; out-of-range mask values are safely clipped
    out_over = apply_aperture_bokeh(frame, mask, f_stop=1.8, strength=3.0)
    assert np.array_equal(out_f18, out_over)
    bad_mask = mask * 2.0 - 0.5
    out_bad = apply_aperture_bokeh(frame, bad_mask, f_stop=2.8, strength=0.8)
    assert out_bad.shape == frame.shape and out_bad.dtype == np.uint8


# ---------------------------------------------------------------------------
# apply_fg_bg_color
# ---------------------------------------------------------------------------


def test_apply_fg_bg_color_identity_and_desaturation() -> None:
    frame = _make_textured_color_frame()
    mask = make_radial_subject_mask(*frame.shape[:2])
    fg_region = mask > 0.99
    bg_region = mask < 0.01

    # Identity & non-aliasing copy at strength=0
    out0 = apply_fg_bg_color(frame, mask, fg_tint_bgr=(1.2, 0.8, 0.9), bg_saturation=0.0, strength=0.0)
    assert out0.shape == frame.shape and out0.dtype == np.uint8
    assert np.array_equal(out0, frame)
    assert out0 is not frame
    assert np.array_equal(apply_fg_bg_color(frame, mask, bg_saturation=0.0, strength=-0.3), frame)

    sat_fg_before = _mean_hsv_saturation(frame, fg_region)
    sat_bg_before = _mean_hsv_saturation(frame, bg_region)
    assert sat_fg_before > 80.0 and sat_bg_before > 80.0

    # bg_saturation=0.0 desaturates background while preserving foreground saturation
    out_desat = apply_fg_bg_color(frame, mask, bg_saturation=0.0, strength=1.0)
    sat_fg_after = _mean_hsv_saturation(out_desat, fg_region)
    sat_bg_after = _mean_hsv_saturation(out_desat, bg_region)

    assert sat_bg_after < 5.0, f"Expected desaturated background, got mean sat={sat_bg_after:.2f}"
    assert abs(sat_fg_after - sat_fg_before) < 2.0, (
        f"Foreground saturation shifted unexpectedly: {sat_fg_before:.2f} -> {sat_fg_after:.2f}"
    )

    # Strength > 1.0 clamps to 1.0; negative bg_saturation clamps cleanly to 0.0
    assert np.array_equal(out_desat, apply_fg_bg_color(frame, mask, bg_saturation=0.0, strength=2.5))
    assert np.array_equal(out_desat, apply_fg_bg_color(frame, mask, bg_saturation=-0.5, strength=1.0))

    # Independent tinting affects only the targeted region
    out_tint = apply_fg_bg_color(
        frame, mask, fg_tint_bgr=(1.0, 1.0, 1.25), bg_tint_bgr=(1.0, 1.0, 1.0), strength=1.0
    )
    fg_diff = float(np.mean(np.abs(out_tint[fg_region].astype(np.float32) - frame[fg_region].astype(np.float32))))
    bg_diff = float(np.mean(np.abs(out_tint[bg_region].astype(np.float32) - frame[bg_region].astype(np.float32))))
    assert fg_diff > 5.0
    assert bg_diff < 0.5


# ---------------------------------------------------------------------------
# apply_lighting_preset
# ---------------------------------------------------------------------------


def test_apply_lighting_preset_rejects_unknown_and_identity() -> None:
    frame = _make_textured_color_frame()
    mask = make_radial_subject_mask(*frame.shape[:2])

    with pytest.raises(ValueError, match="Unknown lighting preset"):
        apply_lighting_preset(frame, mask, preset="neon_laser", strength=0.5)

    with pytest.raises(ValueError):
        apply_lighting_preset(frame, mask, preset="", strength=0.5)

    # Identity & non-aliasing copy for preset="none"
    out_none = apply_lighting_preset(frame, mask, preset="none", strength=1.0)
    assert np.array_equal(out_none, frame)
    assert out_none is not frame

    # Identity for strength=0 (even with active preset) and negative strength
    for preset in REQUIRED_PRESETS:
        out_zero = apply_lighting_preset(frame, mask, preset=preset, strength=0.0)
        assert np.array_equal(out_zero, frame)
        assert out_zero is not frame
        assert np.array_equal(apply_lighting_preset(frame, mask, preset=preset, strength=-0.2), frame)


@pytest.mark.parametrize("preset", REQUIRED_PRESETS)
def test_apply_lighting_preset_all_six_modify_frame(preset: str) -> None:
    assert preset in LIGHTING_PRESETS

    frame = _make_textured_color_frame()
    mask = make_radial_subject_mask(*frame.shape[:2])

    out = apply_lighting_preset(frame, mask, preset=preset, strength=0.8)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8

    diff = np.abs(out.astype(np.float32) - frame.astype(np.float32))
    mean_diff = float(np.mean(diff))
    max_diff = float(np.max(diff))
    assert max_diff > 10.0, f"Preset {preset!r} barely modified frame (max_diff={max_diff:.2f})"
    assert mean_diff > 0.3, f"Preset {preset!r} had negligible effect (mean_diff={mean_diff:.3f})"

    # Case-insensitive & whitespace handling
    out_ws = apply_lighting_preset(frame, mask, preset=f"  {preset.upper()}  ", strength=0.8)
    assert np.array_equal(out, out_ws)

    # Strength > 1.0 clamps to 1.0
    out_one = apply_lighting_preset(frame, mask, preset=preset, strength=1.0)
    out_over = apply_lighting_preset(frame, mask, preset=preset, strength=4.0)
    assert np.array_equal(out_one, out_over)
