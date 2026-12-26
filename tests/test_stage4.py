"""Independent QA tests for Creator Engine Stage 4.

Tests:
- bbox_iou exact math (identical, disjoint, partial overlap, zero-area edge case)
- detect_faces and detect_bodies on real frames from synth_h264_1080p_30fps.mp4
- SubjectTracker (persistent track_id, primary subject selection preferring face/largest area,
  occlusion survival & reacquisition within max_missing_frames, stale pruning after max_missing_frames)
- estimate_motion accuracy on known synthetic pixel shift (dx, dy) + flat frame edge case
- smooth_transforms jitter variance reduction on synthetic jittery trajectory
- warp_stabilize_frame shape/dtype preservation and absence of black border artifacts
- compute_reframe_crop even dimensions, strict source bounds, 16:9->9:16 & 9:16->16:9, center_xy & clamping
- apply_face_exposure measurable dark face brightening, distant corner invariance, identity at strength=0
- EXPORT_PRESETS, get_export_preset rejection of unknown names, build_export_vf real FFmpeg renders
  for reels (1080x1920) and youtube (1920x1080) on synth_lowlight_noisy_360p.mp4
- Source clips manifest SHA-256 immutability
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from engine.effects.stabilise import (
    apply_face_exposure,
    compute_reframe_crop,
    estimate_motion,
    smooth_transforms,
    warp_stabilize_frame,
)
from engine.export.presets import (
    EXPORT_PRESETS,
    build_export_vf,
    get_export_preset,
)
from engine.media.ffmpeg_io import transcode_passthrough
from engine.media.probe import probe_media
from engine.tracking.subject import (
    Detection,
    SubjectTracker,
    bbox_iou,
    detect_bodies,
    detect_faces,
)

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


def _read_first_frame(video_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Failed to open video: {video_path}"
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None, f"Failed to read first frame from {video_path}"
    return frame


def _make_textured_gray(h: int = 360, w: int = 640, seed: int = 42) -> np.ndarray:
    """Create a rich corner-filled grayscale image suitable for LK optical flow."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 30, dtype=np.uint8)
    for _ in range(80):
        x = int(rng.integers(40, w - 60))
        y = int(rng.integers(40, h - 60))
        bw = int(rng.integers(12, 36))
        bh = int(rng.integers(12, 36))
        val = int(rng.integers(120, 245))
        cv2.rectangle(img, (x, y), (x + bw, y + bh), val, -1)
    for _ in range(30):
        cx = int(rng.integers(40, w - 40))
        cy = int(rng.integers(40, h - 40))
        r = int(rng.integers(6, 18))
        val = int(rng.integers(100, 250))
        cv2.circle(img, (cx, cy), r, val, -1)
    return img


class TestBboxIou:
    def test_identical_boxes(self) -> None:
        assert bbox_iou((10, 20, 100, 80), (10, 20, 100, 80)) == pytest.approx(1.0)

    def test_disjoint_boxes(self) -> None:
        assert bbox_iou((0, 0, 50, 50), (100, 100, 50, 50)) == pytest.approx(0.0)
        # Touching edge without overlap has zero intersection area
        assert bbox_iou((0, 0, 50, 50), (50, 0, 50, 50)) == pytest.approx(0.0)

    def test_partial_overlap_exact_math(self) -> None:
        # Box A: (0,0)-(100,100) area=10000
        # Box B: (50,0)-(150,100) area=10000
        # Intersection: (50,0)-(100,100) area=5000, Union=15000 -> 1/3
        assert bbox_iou((0, 0, 100, 100), (50, 0, 100, 100)) == pytest.approx(5000.0 / 15000.0)

        # Box C: (20,20)-(60,60) area=1600 inside Box D: (0,0)-(100,100) area=10000 -> 0.16
        assert bbox_iou((20, 20, 40, 40), (0, 0, 100, 100)) == pytest.approx(0.16)

    def test_zero_area_box_returns_zero(self) -> None:
        assert bbox_iou((10, 10, 0, 50), (10, 10, 50, 50)) == pytest.approx(0.0)
        assert bbox_iou((0, 0, 0, 0), (0, 0, 0, 0)) == pytest.approx(0.0)


class TestDetectorsOnRealFrames:
    def test_detect_faces_returns_detection_list(self) -> None:
        assert CLIP_1080P.exists(), f"Missing clip: {CLIP_1080P}"
        frame = _read_first_frame(CLIP_1080P)
        assert frame.shape[:2] == (1080, 1920)

        faces = detect_faces(frame)
        assert isinstance(faces, list)
        assert all(isinstance(d, Detection) and d.label == "face" for d in faces)

    def test_detect_bodies_returns_detection_list(self) -> None:
        assert CLIP_1080P.exists(), f"Missing clip: {CLIP_1080P}"
        frame = _read_first_frame(CLIP_1080P)
        assert frame.shape[:2] == (1080, 1920)

        bodies = detect_bodies(frame)
        assert isinstance(bodies, list)
        assert all(isinstance(d, Detection) and d.label == "body" for d in bodies)


class TestSubjectTracker:
    def test_tracks_moving_detection_with_persistent_id(self) -> None:
        tracker = SubjectTracker(iou_threshold=0.2, max_center_dist=140.0, max_missing_frames=5)
        tracks = tracker.update([Detection(100, 100, 80, 80, label="face")])
        assert len(tracks) == 1
        tid = tracks[0].track_id

        for step in range(1, 6):
            det = Detection(100 + step * 15, 100 + step * 5, 80, 80, label="face")
            tracks = tracker.update([det])
            assert len(tracks) == 1
            assert tracks[0].track_id == tid
            assert tracks[0].frames_seen == step + 1
            assert tracks[0].frames_missing == 0
            assert tracks[0].bbox == det.box
            assert len(tracks[0].history) == step + 1

    def test_primary_subject_prefers_face_and_largest_area(self) -> None:
        tracker = SubjectTracker()
        big_body = Detection(0, 0, 300, 500, label="body")
        small_face = Detection(400, 100, 60, 60, label="face")
        big_face = Detection(600, 100, 120, 120, label="face")

        tracker.update([big_body, small_face, big_face])
        primary = tracker.get_primary_track()
        assert primary is not None
        assert primary.label == "face"
        assert primary.bbox == big_face.box

        # When only bodies exist, pick largest area
        body_tracker = SubjectTracker()
        small_body = Detection(0, 0, 100, 200, label="body")
        large_body = Detection(300, 0, 200, 400, label="body")
        body_tracker.update([small_body, large_body])
        primary_body = body_tracker.get_primary_track()
        assert primary_body is not None
        assert primary_body.label == "body"
        assert primary_body.bbox == large_body.box

    def test_survives_brief_occlusion_and_drops_stale_track(self) -> None:
        max_missing = 3
        tracker = SubjectTracker(iou_threshold=0.2, max_center_dist=140.0, max_missing_frames=max_missing)
        initial = Detection(200, 200, 90, 90, label="face")
        tracks = tracker.update([initial])
        orig_id = tracks[0].track_id
        assert tracker.primary_track_id == orig_id

        # Occlude for exactly max_missing frames: track must remain alive
        for m in range(1, max_missing + 1):
            tracks = tracker.update([])
            assert len(tracks) == 1
            assert tracks[0].track_id == orig_id
            assert tracks[0].frames_missing == m

        # Reappear within max_missing_frames (and nearby): must reacquire same track_id
        reacq = Detection(230, 210, 90, 90, label="face")
        tracks = tracker.update([reacq])
        assert len(tracks) == 1
        assert tracks[0].track_id == orig_id
        assert tracks[0].frames_missing == 0
        assert tracks[0].frames_seen == 2

        # Now occlude for max_missing + 1 frames: track must be pruned
        for _ in range(max_missing + 1):
            tracks = tracker.update([])
        assert tracks == []
        assert tracker.get_primary_track() is None
        assert tracker.primary_track_id is None


class TestStabilisation:
    def test_estimate_motion_detects_known_pixel_shift(self) -> None:
        prev_gray = _make_textured_gray(360, 640, seed=101)
        true_dx, true_dy = 12.0, -7.0
        m = np.array([[1.0, 0.0, true_dx], [0.0, 1.0, true_dy]], dtype=np.float32)
        curr_gray = cv2.warpAffine(prev_gray, m, (640, 360), borderMode=cv2.BORDER_REFLECT)

        dx, dy, da = estimate_motion(prev_gray, curr_gray)
        assert abs(dx - true_dx) < 1.0, f"dx mismatch: got {dx}, expected {true_dx}"
        assert abs(dy - true_dy) < 1.0, f"dy mismatch: got {dy}, expected {true_dy}"
        assert abs(da) < 0.02, f"unexpected rotation: got {da}"

    def test_estimate_motion_flat_frame_returns_zero(self) -> None:
        flat = np.full((120, 160), 128, dtype=np.uint8)
        assert estimate_motion(flat, flat) == (0.0, 0.0, 0.0)

    def test_smooth_transforms_reduces_jitter_variance(self) -> None:
        rng = np.random.default_rng(2026)
        n = 60
        raw_dx = rng.normal(0.0, 8.0, size=n)
        raw_dy = rng.normal(0.0, 6.0, size=n)
        raw_da = rng.normal(0.0, 0.02, size=n)
        transforms = [(float(x), float(y), float(a)) for x, y, a in zip(raw_dx, raw_dy, raw_da)]

        smoothed = smooth_transforms(transforms, radius=8)
        assert len(smoothed) == len(transforms)

        # Compensated trajectory: raw_traj + (corrected - raw) == smoothed_trajectory
        raw = np.array(transforms, dtype=np.float64)
        corrected = np.array(smoothed, dtype=np.float64)
        raw_traj = np.cumsum(raw, axis=0)
        stab_traj = raw_traj + (corrected - raw)
        for col, name in enumerate(("dx", "dy", "da")):
            assert float(np.var(stab_traj[:, col])) < float(np.var(raw_traj[:, col])), (
                f"Expected reduced {name} trajectory variance: "
                f"raw={np.var(raw_traj[:, col])}, smooth={np.var(stab_traj[:, col])}"
            )
            raw_jitter = float(np.var(np.diff(raw_traj[:, col], n=2)))
            stab_jitter = float(np.var(np.diff(stab_traj[:, col], n=2)))
            assert stab_jitter < raw_jitter * 0.1, (
                f"Expected strong {name} jitter reduction: raw={raw_jitter}, smooth={stab_jitter}"
            )

        assert smooth_transforms([]) == []

    def test_warp_stabilize_frame_shape_dtype_and_no_black_borders(self) -> None:
        # Uniform mid-gray image with bright stripes so any black border fill would stand out as 0
        frame = np.full((240, 320, 3), 140, dtype=np.uint8)
        frame[::20, :, :] = 200
        frame[:, ::20, :] = 180

        warped = warp_stabilize_frame(frame, dx=10.0, dy=-8.0, da=0.03, border_zoom=1.04)
        assert warped.shape == frame.shape
        assert warped.dtype == np.uint8

        # Check all 4 border edges for black fill artifacts
        top = warped[0, :, :]
        bottom = warped[-1, :, :]
        left = warped[:, 0, :]
        right = warped[:, -1, :]
        for name, edge in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
            assert float(edge.min()) >= 100.0, f"Black border artifact detected on {name}: min={edge.min()}"


class TestReframeCrop:
    def test_landscape_to_portrait_9_16(self) -> None:
        x, y, cw, ch = compute_reframe_crop(1920, 1080, 9.0 / 16.0)
        assert cw % 2 == 0 and ch % 2 == 0
        assert 0 <= x and 0 <= y
        assert x + cw <= 1920 and y + ch <= 1080
        assert abs((cw / ch) - (9.0 / 16.0)) < 0.01

    def test_portrait_to_landscape_16_9(self) -> None:
        x, y, cw, ch = compute_reframe_crop(1080, 1920, 16.0 / 9.0)
        assert cw % 2 == 0 and ch % 2 == 0
        assert 0 <= x and 0 <= y
        assert x + cw <= 1080 and y + ch <= 1920
        assert abs((cw / ch) - (16.0 / 9.0)) < 0.01

    def test_respects_center_xy_and_clamps_to_bounds(self) -> None:
        # Left edge request
        x_left, y_left, cw, ch = compute_reframe_crop(1920, 1080, 9.0 / 16.0, center_xy=(0.0, 540.0))
        assert x_left == 0 and y_left == 0 and x_left + cw <= 1920 and y_left + ch <= 1080

        # Right edge request
        x_right, y_right, cw_r, ch_r = compute_reframe_crop(1920, 1080, 9.0 / 16.0, center_xy=(1920.0, 540.0))
        assert x_right == 1920 - cw_r and y_right == 0 and x_right + cw_r <= 1920 and y_right + ch_r <= 1080

        # Centered subject request
        x_mid, _, cw_m, _ = compute_reframe_crop(1920, 1080, 9.0 / 16.0, center_xy=(1200.0, 540.0))
        crop_center_x = x_mid + cw_m * 0.5
        assert abs(crop_center_x - 1200.0) <= 1.0

    def test_invalid_dimensions_raise(self) -> None:
        with pytest.raises(ValueError):
            compute_reframe_crop(0, 1080, 16.0 / 9.0)
        with pytest.raises(ValueError):
            compute_reframe_crop(1920, 1080, -1.0)


class TestFaceExposure:
    def test_identity_at_zero_strength(self) -> None:
        frame = np.full((240, 320, 3), 60, dtype=np.uint8)
        out = apply_face_exposure(frame, (120, 80, 80, 80), target_luma=135.0, strength=0.0)
        assert np.array_equal(out, frame)
        assert out is not frame

    def test_brightens_dark_face_roi_and_preserves_distant_corners(self) -> None:
        frame = np.full((360, 640, 3), 100, dtype=np.uint8)
        # Dark face ROI in center
        fx, fy, fw, fh = 270, 130, 100, 100
        frame[fy : fy + fh, fx : fx + fw] = 55

        out = apply_face_exposure(frame, (fx, fy, fw, fh), target_luma=135.0, strength=1.0)
        assert out.shape == frame.shape
        assert out.dtype == np.uint8

        before_luma = float(np.mean(frame[fy : fy + fh, fx : fx + fw]))
        after_luma = float(np.mean(out[fy : fy + fh, fx : fx + fw]))
        assert after_luma > before_luma + 15.0, f"Expected measurable face lift: {before_luma} -> {after_luma}"

        # Distant 20x20 corners must be strictly unchanged
        corners = [
            (slice(0, 20), slice(0, 20)),
            (slice(0, 20), slice(620, 640)),
            (slice(340, 360), slice(0, 20)),
            (slice(340, 360), slice(620, 640)),
        ]
        for rs, cs in corners:
            assert np.array_equal(out[rs, cs], frame[rs, cs]), "Distant corner pixels should remain unchanged"


class TestExportPresets:
    def test_required_presets_exist_and_unknown_rejected(self) -> None:
        for key in ("reels", "shorts", "youtube", "linkedin"):
            assert key in EXPORT_PRESETS
            preset = get_export_preset(key)
            assert preset.name == key

        # Case-insensitive lookup with whitespace
        assert get_export_preset("  Reels  ").name == "reels"

        with pytest.raises(KeyError):
            get_export_preset("does_not_exist_preset")

        # default_h264 has source dimensions -> no crop/scale filter
        assert build_export_vf(get_export_preset("default_h264"), 1920, 1080) is None

    def test_build_export_vf_renders_reels_and_youtube_real_outputs(self, tmp_path: Path) -> None:
        assert CLIP_LOWLIGHT.exists(), f"Missing clip: {CLIP_LOWLIGHT}"
        src_info = probe_media(CLIP_LOWLIGHT)

        reels = get_export_preset("reels")
        youtube = get_export_preset("youtube")

        vf_reels = build_export_vf(reels, src_info.width, src_info.height)
        vf_youtube = build_export_vf(youtube, src_info.width, src_info.height)
        assert vf_reels is not None and "1080:1920" in vf_reels
        assert vf_youtube is not None and "1920:1080" in vf_youtube

        out_reels = tmp_path / "export_reels.mp4"
        out_youtube = tmp_path / "export_youtube.mp4"

        res_reels = transcode_passthrough(
            CLIP_LOWLIGHT,
            out_reels,
            vf_chain=[vf_reels],
            audio_passthrough=True,
        )
        res_youtube = transcode_passthrough(
            CLIP_LOWLIGHT,
            out_youtube,
            vf_chain=[vf_youtube],
            audio_passthrough=True,
        )

        assert res_reels["ok"] is True
        assert res_youtube["ok"] is True
        assert out_reels.exists() and out_reels.stat().st_size > 0
        assert out_youtube.exists() and out_youtube.stat().st_size > 0

        info_reels = probe_media(out_reels)
        info_youtube = probe_media(out_youtube)

        assert info_reels.has_video
        assert (info_reels.width, info_reels.height) == (1080, 1920)
        assert info_reels.nb_frames == src_info.nb_frames

        assert info_youtube.has_video
        assert (info_youtube.width, info_youtube.height) == (1920, 1080)
        assert info_youtube.nb_frames == src_info.nb_frames


def test_source_clips_manifest_sha256_unchanged() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert len(manifest) > 0
    for clip_str, meta in manifest.items():
        fp = Path(clip_str)
        assert fp.exists(), f"Missing synthetic clip: {fp}"
        assert _sha256(fp) == meta["sha256"], f"Source clip hash changed: {fp}"
        assert fp.stat().st_size == meta["size_bytes"], f"Source clip size changed: {fp}"
