"""Independent QA tests for Creator Engine Stage 7.

Tests:
- compute_mouth_motion_energy & ActiveSpeakerTracker:
  - dual synthetic face tracking simultaneously
  - mouth-region motion energy computation (ignores non-mouth forehead changes, safe on degenerate bbox)
  - picks active speaker when audio_rms >= audio_threshold
  - does NOT falsely switch when silent (audio_rms < audio_threshold)
  - switches speaker when audio is active and the other face speaks
  - prunes stale scores when tracks disappear and handles None frames
- apply_deblock:
  - exact identity & non-aliasing copy at strength=0 (and clamped negative)
  - measurably reduces 8x8 block-boundary artifacts on synthetic blocky image
  - clamps strength > 1, preserves shape and uint8 dtype
- build_deblock_vf:
  - returns None at strength <= 0 and < 1e-4
  - returns valid FFmpeg deblock filter string at > 0 and clamps at > 1
  - executes cleanly in FFmpeg on synth_lowlight_noisy_360p.mp4 with Rec.709 & duration preserved
- apply_lens_correction:
  - exact identity & non-aliasing copy at k1=0, k2=0 (and sub-threshold)
  - measurably warps edge geometry when k1 != 0 (barrel vs pincushion warp in opposite directions)
  - preserves shape and uint8 dtype, handles k2 != 0
- apply_chromatic_aberration_fix:
  - exact identity & non-aliasing copy at strength=0 or unit scales
  - measurably realigns synthetically shifted R/B channels toward G on off-center edges
  - clamps strength, preserves shape and uint8 dtype
- build_echo_reduction_af:
  - returns [] at strength <= 0 and < 1e-4
  - returns valid filter chain at > 0 and clamps at > 1
  - executes cleanly through transcode_passthrough(..., af_chain=..., audio_passthrough=False)
    on synth_h264_1080p_30fps.mp4 with audio/sync/colour preserved
- Source clips manifest SHA-256 immutability
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from engine.audio.echo import build_echo_reduction_af
from engine.effects.restore_basic import (
    apply_chromatic_aberration_fix,
    apply_deblock,
    apply_lens_correction,
    build_deblock_vf,
)
from engine.media.ffmpeg_io import transcode_passthrough
from engine.media.probe import probe_media
from engine.tracking.speaker import ActiveSpeakerTracker, compute_mouth_motion_energy
from engine.tracking.subject import Detection

CLIPS_DIR = Path(r"E:\CreatorEngine\work\synthetic_clips")
CLIP_1080P = CLIPS_DIR / "synth_h264_1080p_30fps.mp4"
CLIP_LOWLIGHT = CLIPS_DIR / "synth_lowlight_noisy_360p.mp4"
MANIFEST_PATH = CLIPS_DIR / "manifest.sha256.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_blocky_8x8_image(h: int = 128, w: int = 128, seed: int = 7) -> np.ndarray:
    """Create a synthetic BGR image with 8x8 flat-block compression artifacts (step ~20-40)."""
    rng = np.random.default_rng(seed)
    blocks_y = h // 8
    blocks_x = w // 8
    # Base smooth gradient + quantized 8x8 block offsets mimicking H.264/JPEG blocking
    y_grad = np.linspace(80, 150, h, dtype=np.float32)[:, None]
    x_grad = np.linspace(90, 140, w, dtype=np.float32)[None, :]
    base = 0.5 * (y_grad + x_grad)
    base_3 = np.repeat(base[:, :, None], 3, axis=2)
    block_offsets = rng.integers(-22, 23, size=(blocks_y, blocks_x, 3), dtype=np.int16)
    offsets_full = np.repeat(np.repeat(block_offsets, 8, axis=0), 8, axis=1)
    return np.clip(base_3 + offsets_full, 0, 255).astype(np.uint8)


def _block_boundary_energy(img: np.ndarray) -> float:
    """Mean absolute gradient across 8x8 block boundaries (vertical and horizontal)."""
    arr = img.astype(np.float32)
    v_diff = np.abs(arr[:, 8::8, :] - arr[:, 7:-1:8, :])
    h_diff = np.abs(arr[8::8, :, :] - arr[7:-1:8, :, :])
    return float(0.5 * (np.mean(v_diff) + np.mean(h_diff)))


def _make_off_center_edge_frame(h: int = 240, w: int = 320) -> np.ndarray:
    """Create a sharp white concentric frame/box pattern with strong edges near image borders."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (w - 20, h - 20), (255, 255, 255), thickness=4)
    cv2.rectangle(img, (50, 50), (w - 50, h - 50), (220, 220, 220), thickness=3)
    cv2.line(img, (15, 0), (15, h), (255, 255, 255), thickness=2)
    cv2.line(img, (w - 16, 0), (w - 16, h), (255, 255, 255), thickness=2)
    return img


def _radial_scale_channel(ch: np.ndarray, scale: float) -> np.ndarray:
    h, w = ch.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    m = np.array([[scale, 0.0, cx * (1.0 - scale)], [0.0, scale, cy * (1.0 - scale)]], dtype=np.float32)
    return cv2.warpAffine(ch, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------------------
# ActiveSpeakerTracker & compute_mouth_motion_energy
# ---------------------------------------------------------------------------


def test_compute_mouth_motion_energy_region_and_edge_cases() -> None:
    prev = np.full((200, 300), 40, dtype=np.uint8)
    curr = prev.copy()
    bbox = (50, 40, 100, 100)  # mouth region: x=[70,130], y=[100,135]

    assert compute_mouth_motion_energy(prev, curr, bbox) == 0.0

    # Change forehead region only (above 60% height -> y < 100)
    curr[45:80, 70:130] = 220
    assert compute_mouth_motion_energy(prev, curr, bbox) == 0.0

    # Change mouth region
    curr_mouth = prev.copy()
    curr_mouth[105:130, 80:120] = 200
    energy = compute_mouth_motion_energy(prev, curr_mouth, bbox)
    assert energy > 50.0

    # Out-of-bounds / degenerate bboxes return 0.0 without crashing
    assert compute_mouth_motion_energy(prev, curr_mouth, (0, 0, 0, 0)) == 0.0
    assert compute_mouth_motion_energy(prev, curr_mouth, (500, 500, 40, 40)) == 0.0
    assert compute_mouth_motion_energy(prev, curr_mouth, (-200, -200, 10, 10)) == 0.0


def test_active_speaker_tracker_dual_faces_and_audio_gate() -> None:
    tracker = ActiveSpeakerTracker(smoothing=0.5, audio_threshold=0.05)
    face_left = Detection(x=40, y=50, w=80, h=100, label="face", score=0.95)
    face_right = Detection(x=200, y=50, w=80, h=100, label="face", score=0.95)

    base = np.full((240, 360), 30, dtype=np.uint8)
    right_talking = base.copy()
    # Mouth region of face_right: x=[216,264], y=[110,145]
    right_talking[115:140, 220:260] = 230

    left_talking = base.copy()
    # Mouth region of face_left: x=[56,104], y=[110,145]
    left_talking[115:140, 60:100] = 230

    # Initial frame tracks both faces simultaneously
    tracker.update_with_motion([face_left, face_right], None, base, audio_rms=0.0)
    assert len(tracker.tracks) == 2
    t_left, t_right = sorted(tracker.tracks.values(), key=lambda t: t.bbox[0])
    assert t_left.track_id != t_right.track_id

    # Right face moves mouth WITH audio >= threshold -> right becomes active speaker
    for _ in range(3):
        speaker = tracker.update_with_motion(
            [face_left, face_right], base, right_talking, audio_rms=0.12
        )
    assert speaker == t_right.track_id
    assert tracker.active_speaker_id == t_right.track_id
    assert tracker.activity_scores[t_right.track_id] > tracker.activity_scores[t_left.track_id]

    # Left face moves mouth vigorously WHILE SILENT (audio_rms < threshold) -> must NOT switch
    for _ in range(5):
        speaker_silent = tracker.update_with_motion(
            [face_left, face_right], base, left_talking, audio_rms=0.01
        )
    assert speaker_silent == t_right.track_id
    assert tracker.activity_scores[t_left.track_id] == 0.0

    # Left face moves mouth WITH audio >= threshold -> switches to left face
    for _ in range(4):
        speaker_switched = tracker.update_with_motion(
            [face_left, face_right], base, left_talking, audio_rms=0.15
        )
    assert speaker_switched == t_left.track_id
    assert tracker.active_speaker_id == t_left.track_id


def test_active_speaker_tracker_silence_from_start_and_stale_pruning() -> None:
    tracker = ActiveSpeakerTracker(smoothing=0.6, audio_threshold=0.05, max_missing_frames=2)
    face_a = Detection(x=20, y=40, w=80, h=100, label="face")
    face_b = Detection(x=180, y=40, w=80, h=100, label="face")

    prev = np.full((240, 320), 20, dtype=np.uint8)
    curr = prev.copy()
    curr[105:130, 195:245] = 240  # face_b mouth moves strongly

    # Silent: both activity scores stay 0.0 even though face_b is moving
    tracker.update_with_motion([face_a, face_b], prev, curr, audio_rms=0.0)
    assert all(s == 0.0 for s in tracker.activity_scores.values())

    # Smoothing clamping check
    t_low = ActiveSpeakerTracker(smoothing=-1.0)
    t_high = ActiveSpeakerTracker(smoothing=2.0)
    assert t_low.smoothing == 0.0
    assert t_high.smoothing == 0.95

    # Missing tracks pruned after max_missing_frames
    for _ in range(4):
        res = tracker.update_with_motion([], prev, curr, audio_rms=0.0)
    assert res is None
    assert tracker.active_speaker_id is None
    assert tracker.activity_scores == {}


# ---------------------------------------------------------------------------
# apply_deblock & build_deblock_vf
# ---------------------------------------------------------------------------


def test_apply_deblock_identity_and_reduces_8x8_blocking() -> None:
    blocky = _make_blocky_8x8_image()

    # Identity at 0 and negative clamped to 0 (and returns copy)
    out0 = apply_deblock(blocky, strength=0.0)
    assert out0.dtype == np.uint8
    assert out0.shape == blocky.shape
    assert np.array_equal(out0, blocky)
    assert out0 is not blocky
    out0[0, 0, 0] ^= 0xFF
    assert not np.array_equal(out0, blocky)

    out_neg = apply_deblock(blocky, strength=-0.5)
    assert np.array_equal(out_neg, blocky)

    # Strong deblock measurably reduces 8x8 block boundary energy
    before_energy = _block_boundary_energy(blocky)
    out_strong = apply_deblock(blocky, strength=0.8)
    after_energy = _block_boundary_energy(out_strong)
    assert out_strong.dtype == np.uint8
    assert out_strong.shape == blocky.shape
    assert after_energy < before_energy * 0.85, (
        f"Expected meaningful deblock reduction: before={before_energy:.2f}, after={after_energy:.2f}"
    )

    # Strength > 1 clamps cleanly to 1.0
    out_one = apply_deblock(blocky, strength=1.0)
    out_over = apply_deblock(blocky, strength=5.0)
    assert np.array_equal(out_one, out_over)


def test_build_deblock_vf_and_ffmpeg_execution(tmp_path: Path) -> None:
    assert build_deblock_vf(0.0) is None
    assert build_deblock_vf(-0.2) is None
    assert build_deblock_vf(1e-5) is None

    vf_mid = build_deblock_vf(0.5)
    assert vf_mid is not None
    assert vf_mid.startswith("deblock=")
    assert "block=8" in vf_mid

    # Clamping above 1.0
    assert build_deblock_vf(1.0) == build_deblock_vf(3.0)

    # Real FFmpeg execution on synth_lowlight_noisy_360p.mp4
    src_hash_before = _sha256(CLIP_LOWLIGHT)
    src_info = probe_media(CLIP_LOWLIGHT)
    out_mp4 = tmp_path / "deblocked_360p.mp4"

    result = transcode_passthrough(
        CLIP_LOWLIGHT,
        out_mp4,
        vf_chain=[vf_mid],
        audio_passthrough=True,
    )
    assert result["ok"] is True
    assert out_mp4.exists() and out_mp4.stat().st_size > 0

    out_info = probe_media(out_mp4)
    assert out_info.has_video
    assert out_info.width == src_info.width
    assert out_info.height == src_info.height
    assert abs(out_info.duration_s - src_info.duration_s) < 0.25
    assert out_info.color_space == "bt709"
    assert _sha256(CLIP_LOWLIGHT) == src_hash_before


# ---------------------------------------------------------------------------
# apply_lens_correction
# ---------------------------------------------------------------------------


def test_apply_lens_correction_identity_and_edge_warp() -> None:
    frame = _make_off_center_edge_frame()

    out0 = apply_lens_correction(frame, k1=0.0, k2=0.0)
    assert out0.shape == frame.shape
    assert out0.dtype == np.uint8
    assert np.array_equal(out0, frame)
    assert out0 is not frame

    out_tiny = apply_lens_correction(frame, k1=1e-6, k2=-1e-6)
    assert np.array_equal(out_tiny, frame)

    # Non-zero barrel (negative k1) and pincushion (positive k1) measurably warp edges
    out_barrel = apply_lens_correction(frame, k1=-0.35, k2=0.0)
    out_pincushion = apply_lens_correction(frame, k1=0.35, k2=0.0)

    assert out_barrel.shape == frame.shape and out_barrel.dtype == np.uint8
    assert out_pincushion.shape == frame.shape and out_pincushion.dtype == np.uint8

    # Focus on outer edge band (where radial distortion is strongest)
    edge_mask = np.zeros(frame.shape[:2], dtype=bool)
    edge_mask[:45, :] = True
    edge_mask[-45:, :] = True
    edge_mask[:, :45] = True
    edge_mask[:, -45:] = True

    diff_barrel = float(np.mean(np.abs(out_barrel[edge_mask].astype(np.float32) - frame[edge_mask].astype(np.float32))))
    diff_pin = float(np.mean(np.abs(out_pincushion[edge_mask].astype(np.float32) - frame[edge_mask].astype(np.float32))))
    diff_opposite = float(np.mean(np.abs(out_barrel[edge_mask].astype(np.float32) - out_pincushion[edge_mask].astype(np.float32))))

    assert diff_barrel > 5.0
    assert diff_pin > 5.0
    assert diff_opposite > 10.0

    # k2 alone also warps
    out_k2 = apply_lens_correction(frame, k1=0.0, k2=0.5)
    assert float(np.mean(np.abs(out_k2[edge_mask].astype(np.float32) - frame[edge_mask].astype(np.float32)))) > 1.0


# ---------------------------------------------------------------------------
# apply_chromatic_aberration_fix
# ---------------------------------------------------------------------------


def test_apply_chromatic_aberration_fix_identity_and_realignment() -> None:
    clean = _make_off_center_edge_frame()

    # Identity at strength=0
    out0 = apply_chromatic_aberration_fix(clean, red_scale=1.03, blue_scale=0.97, strength=0.0)
    assert np.array_equal(out0, clean)
    assert out0 is not clean

    # Identity when scales are 1.0 even with strength=1.0
    out_unit = apply_chromatic_aberration_fix(clean, red_scale=1.0, blue_scale=1.0, strength=1.0)
    assert np.array_equal(out_unit, clean)

    # Synthetically introduce radial chromatic aberration by scaling R up and B down
    b_clean, g_clean, r_clean = cv2.split(clean)
    r_shifted = _radial_scale_channel(r_clean, 1.03)
    b_shifted = _radial_scale_channel(b_clean, 0.97)
    aberrated = cv2.merge([b_shifted, g_clean, r_shifted])

    err_r_before = float(np.mean(np.abs(aberrated[:, :, 2].astype(np.float32) - g_clean.astype(np.float32))))
    err_b_before = float(np.mean(np.abs(aberrated[:, :, 0].astype(np.float32) - g_clean.astype(np.float32))))
    assert err_r_before > 5.0 and err_b_before > 5.0

    fixed = apply_chromatic_aberration_fix(
        aberrated,
        red_scale=1.0 / 1.03,
        blue_scale=1.0 / 0.97,
        strength=1.0,
    )
    assert fixed.shape == aberrated.shape
    assert fixed.dtype == np.uint8

    err_r_after = float(np.mean(np.abs(fixed[:, :, 2].astype(np.float32) - g_clean.astype(np.float32))))
    err_b_after = float(np.mean(np.abs(fixed[:, :, 0].astype(np.float32) - g_clean.astype(np.float32))))

    assert err_r_after < err_r_before * 0.5, f"Red channel not realigned: {err_r_before:.2f} -> {err_r_after:.2f}"
    assert err_b_after < err_b_before * 0.5, f"Blue channel not realigned: {err_b_before:.2f} -> {err_b_after:.2f}"

    # Strength > 1 clamps cleanly to 1.0
    fixed_over = apply_chromatic_aberration_fix(
        aberrated,
        red_scale=1.0 / 1.03,
        blue_scale=1.0 / 0.97,
        strength=2.5,
    )
    assert np.array_equal(fixed, fixed_over)


# ---------------------------------------------------------------------------
# build_echo_reduction_af & transcode_passthrough integration
# ---------------------------------------------------------------------------


def test_build_echo_reduction_af_and_transcode_passthrough(tmp_path: Path) -> None:
    assert build_echo_reduction_af(0.0) == []
    assert build_echo_reduction_af(-0.5) == []
    assert build_echo_reduction_af(1e-5) == []

    af = build_echo_reduction_af(0.6)
    assert len(af) >= 3
    assert any(f.startswith("highpass=") for f in af)
    assert any(f.startswith("agate=") for f in af)
    assert any(f.startswith("afftdn=") for f in af)

    # Clamping above 1.0
    assert build_echo_reduction_af(1.0) == build_echo_reduction_af(4.0)

    # Real FFmpeg transcode through transcode_passthrough
    src_hash_before = _sha256(CLIP_1080P)
    src_info = probe_media(CLIP_1080P)
    assert src_info.has_audio, "Expected synth_h264_1080p_30fps.mp4 to have audio"

    out_mp4 = tmp_path / "echo_reduced_1080p.mp4"
    res = transcode_passthrough(
        CLIP_1080P,
        out_mp4,
        af_chain=af,
        audio_passthrough=False,
    )
    assert res["ok"] is True
    assert out_mp4.exists() and out_mp4.stat().st_size > 0

    out_info = probe_media(out_mp4)
    assert out_info.has_video and out_info.has_audio
    assert out_info.width == src_info.width
    assert out_info.height == src_info.height
    assert out_info.color_space == "bt709"
    assert abs(out_info.duration_s - src_info.duration_s) < 0.25
    assert _sha256(CLIP_1080P) == src_hash_before


# ---------------------------------------------------------------------------
# Source clip manifest immutability
# ---------------------------------------------------------------------------


def test_source_clips_unchanged() -> None:
    assert MANIFEST_PATH.exists(), f"Missing manifest: {MANIFEST_PATH}"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for clip_key, meta in manifest.items():
        clip = Path(clip_key) if Path(clip_key).is_absolute() else CLIPS_DIR / clip_key
        expected_hash = meta["sha256"] if isinstance(meta, dict) else meta
        assert clip.exists(), f"Missing source clip: {clip}"
        assert _sha256(clip) == expected_hash, f"Source clip hash changed: {clip_key}"
