"""Independent QA tests for Creator Engine Stage 3.

Tests reference analysis, skin-tone mask, Lab colour match, full creator grade
pipeline, 3D .cube LUT generation + real FFmpeg `lut3d` application on
`synth_lowlight_noisy_360p.mp4`, ProfileStore CRUD/export/import/validation,
CLI sidecar `profiles_list`, and source clip SHA-256 immutability.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from engine.effects.color_grade import (
    ReferenceStats,
    analyze_reference,
    apply_color_match,
    apply_grade,
    generate_cube_lut,
    skin_tone_mask,
)
from engine.effects.profiles import ColorProfile, ProfileStore
from engine.media.ffmpeg_io import transcode_passthrough
from engine.media.probe import probe_media

CLIPS_DIR = Path(r"E:\CreatorEngine\work\synthetic_clips")
CLIP_LOWLIGHT = CLIPS_DIR / "synth_lowlight_noisy_360p.mp4"
MANIFEST_PATH = CLIPS_DIR / "manifest.sha256.json"
REPO_ROOT = Path(r"E:\CreatorEngine")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _ffmpeg_filter_escape(path: Path) -> str:
    """Escape a Windows path for FFmpeg filter option values (e.g. lut3d=...)."""
    s = path.resolve().as_posix()
    s = s.replace(":", r"\:")
    s = s.replace("'", r"\'")
    return f"'{s}'"


def _read_first_frame(video_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Failed to open video: {video_path}"
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None, f"Failed to read first frame from {video_path}"
    return frame


def _make_skin_and_blue_frame(size: int = 128) -> np.ndarray:
    """Create a BGR frame with a synthetic skin-like patch on left and blue patch on right."""
    frame = np.zeros((size, size, 3), dtype=np.uint8)
    # Skin-like BGR (falls squarely inside YCrCb [20..250, 133..173, 77..127])
    frame[:, : size // 2, :] = (120, 155, 210)
    # Saturated blue BGR (outside skin YCrCb range)
    frame[:, size // 2 :, :] = (220, 80, 20)
    return frame


class TestReferenceAnalysis:
    def test_analyze_reference_valid_fields_and_ranges(self) -> None:
        rng = np.random.default_rng(7)
        frame = np.clip(
            np.full((128, 128, 3), [80, 130, 180], dtype=np.float32)
            + rng.normal(0.0, 12.0, (128, 128, 3)),
            0,
            255,
        ).astype(np.uint8)

        stats = analyze_reference(frame)
        assert isinstance(stats, ReferenceStats)
        assert len(stats.lab_mean) == 3
        assert len(stats.lab_std) == 3
        assert all(0.0 <= v <= 255.0 for v in stats.lab_mean)
        assert all(v >= 1.0 for v in stats.lab_std)
        assert 0.0 <= stats.luma_p5 <= stats.luma_p50 <= stats.luma_p95 <= 255.0
        assert 0.0 <= stats.mean_saturation <= 255.0

        d = stats.to_dict()
        assert set(d.keys()) == {
            "lab_mean",
            "lab_std",
            "luma_p5",
            "luma_p50",
            "luma_p95",
            "mean_saturation",
        }

    def test_analyze_reference_semantic_ordering_and_flat_std_floor(self) -> None:
        dark = np.full((64, 64, 3), 30, dtype=np.uint8)
        bright = np.full((64, 64, 3), 210, dtype=np.uint8)
        sat = np.full((64, 64, 3), (20, 20, 230), dtype=np.uint8)

        s_dark = analyze_reference(dark)
        s_bright = analyze_reference(bright)
        s_sat = analyze_reference(sat)

        assert s_bright.luma_p50 > s_dark.luma_p50
        assert s_sat.mean_saturation > s_dark.mean_saturation
        # Flat frame must still clamp lab_std to >= 1.0 to avoid div-by-zero downstream
        assert all(v >= 1.0 for v in s_dark.lab_std)


class TestSkinToneMask:
    def test_skin_tone_mask_response_and_dtype(self) -> None:
        frame = _make_skin_and_blue_frame(128)
        mask = skin_tone_mask(frame, blur_ksize=15)

        assert mask.dtype == np.float32
        assert mask.shape == frame.shape[:2]
        assert float(mask.min()) >= 0.0
        assert float(mask.max()) <= 1.0

        # Interior of skin patch vs interior of blue patch (away from blur seam)
        skin_resp = float(mask[20:108, 10:50].mean())
        blue_resp = float(mask[20:108, 78:118].mean())
        assert skin_resp > 0.8, f"Expected strong skin response, got {skin_resp}"
        assert blue_resp < 0.05, f"Expected near-zero blue response, got {blue_resp}"
        assert skin_resp > blue_resp

    def test_skin_tone_mask_even_blur_ksize_handled(self) -> None:
        frame = _make_skin_and_blue_frame(64)
        mask = skin_tone_mask(frame, blur_ksize=14)
        assert mask.dtype == np.float32
        assert mask.shape == (64, 64)


class TestColorMatch:
    def test_apply_color_match_identity_at_zero_strength(self) -> None:
        src = _make_skin_and_blue_frame(96)
        ref = np.full((96, 96, 3), (40, 200, 100), dtype=np.uint8)
        ref_stats = analyze_reference(ref)

        out = apply_color_match(src, ref_stats, strength=0.0, skin_protect=0.7)
        assert np.array_equal(out, src)
        assert out is not src

    def test_apply_color_match_shifts_lab_means_toward_reference(self) -> None:
        rng = np.random.default_rng(11)
        src = np.clip(
            np.full((128, 128, 3), [180, 110, 70], dtype=np.float32)
            + rng.normal(0.0, 15.0, (128, 128, 3)),
            0,
            255,
        ).astype(np.uint8)
        ref = np.clip(
            np.full((128, 128, 3), [70, 150, 210], dtype=np.float32)
            + rng.normal(0.0, 15.0, (128, 128, 3)),
            0,
            255,
        ).astype(np.uint8)

        src_stats = analyze_reference(src)
        ref_stats = analyze_reference(ref)

        matched_half = apply_color_match(src, ref_stats, strength=0.5, skin_protect=0.0)
        matched_full = apply_color_match(src, ref_stats, strength=1.0, skin_protect=0.0)

        half_stats = analyze_reference(matched_half)
        full_stats = analyze_reference(matched_full)

        dist_src = float(np.linalg.norm(np.array(src_stats.lab_mean) - np.array(ref_stats.lab_mean)))
        dist_half = float(np.linalg.norm(np.array(half_stats.lab_mean) - np.array(ref_stats.lab_mean)))
        dist_full = float(np.linalg.norm(np.array(full_stats.lab_mean) - np.array(ref_stats.lab_mean)))

        assert dist_half < dist_src, f"strength=0.5 did not move toward ref: {dist_src} -> {dist_half}"
        assert dist_full < dist_half, f"strength=1.0 should be closer than 0.5: {dist_half} -> {dist_full}"

    def test_apply_color_match_skin_protect_attenuates_skin_delta(self) -> None:
        frame = _make_skin_and_blue_frame(128)
        # Strong green/cool reference so colour shift is unmistakable
        ref = np.full((128, 128, 3), (60, 210, 60), dtype=np.uint8)
        ref_stats = analyze_reference(ref)

        no_prot = apply_color_match(frame, ref_stats, strength=1.0, skin_protect=0.0)
        full_prot = apply_color_match(frame, ref_stats, strength=1.0, skin_protect=1.0)

        # Skin patch interior
        skin_slice = (slice(20, 108), slice(10, 50))
        delta_no_prot = float(np.mean(np.abs(no_prot[skin_slice].astype(np.float32) - frame[skin_slice].astype(np.float32))))
        delta_full_prot = float(np.mean(np.abs(full_prot[skin_slice].astype(np.float32) - frame[skin_slice].astype(np.float32))))

        assert delta_no_prot > 10.0, f"Expected substantial shift without skin protection, got {delta_no_prot}"
        assert delta_full_prot < delta_no_prot * 0.1, (
            f"Expected skin_protect=1.0 to strongly attenuate change: no_prot={delta_no_prot}, full_prot={delta_full_prot}"
        )


class TestApplyGrade:
    def test_contrast_increases_dynamic_spread(self) -> None:
        grad = np.tile(np.linspace(40, 210, 128, dtype=np.uint8), (64, 1))
        frame = np.stack([grad, grad, grad], axis=-1)

        out = apply_grade(frame, contrast=0.5)
        assert float(out.std()) > float(frame.std())

    def test_shadows_and_highlights_balance(self) -> None:
        frame = np.zeros((128, 128, 3), dtype=np.uint8)
        frame[:64, :, :] = 30    # dark shadow band
        frame[64:, :, :] = 230   # bright highlight band

        lifted = apply_grade(frame, shadows=0.6)
        assert float(lifted[:64].mean()) > float(frame[:64].mean())
        assert np.allclose(lifted[64:], frame[64:], atol=1)

        pulled = apply_grade(frame, highlights=-0.6)
        assert float(pulled[64:].mean()) < float(frame[64:].mean())
        assert np.allclose(pulled[:64], frame[:64], atol=1)

    def test_saturation_and_selective_hue_saturation(self) -> None:
        # Left half: blue (OpenCV HSV H ~ 120), Right half: green (OpenCV HSV H ~ 60)
        frame = np.zeros((128, 128, 3), dtype=np.uint8)
        frame[:, :64, :] = (200, 100, 100)  # muted blue
        frame[:, 64:, :] = (100, 200, 100)  # muted green

        sat_up = apply_grade(frame, saturation=0.5, skin_protect=0.0)
        sat_zero = apply_grade(frame, saturation=-1.0, skin_protect=0.0)

        s_orig = float(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
        s_up = float(cv2.cvtColor(sat_up, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
        s_zero = float(cv2.cvtColor(sat_zero, cv2.COLOR_BGR2HSV)[:, :, 1].mean())

        assert s_up > s_orig
        assert s_zero < 1.0

        # Boost only green hue range (45..75)
        sel = apply_grade(
            frame,
            selective_hue_range=(45, 75),
            selective_sat_delta=0.8,
            skin_protect=0.0,
        )
        sel_hsv = cv2.cvtColor(sel, cv2.COLOR_BGR2HSV)
        orig_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        blue_delta = float(abs(sel_hsv[:, :64, 1].astype(np.float32).mean() - orig_hsv[:, :64, 1].astype(np.float32).mean()))
        green_delta = float(sel_hsv[:, 64:, 1].astype(np.float32).mean() - orig_hsv[:, 64:, 1].astype(np.float32).mean())

        assert green_delta > 20.0, f"Expected green saturation boost, got {green_delta}"
        assert blue_delta < 2.0, f"Expected blue untouched by green selective sat, got {blue_delta}"

    def test_rolloff_compresses_highlights(self) -> None:
        frame = np.full((64, 64, 3), 240, dtype=np.uint8)
        out = apply_grade(frame, rolloff=0.8)
        assert float(out.mean()) < float(frame.mean())

    def test_film_styles_warm_and_cool(self) -> None:
        frame = np.full((64, 64, 3), 128, dtype=np.uint8)

        none_out = apply_grade(frame, film_style="none")
        warm = apply_grade(frame, film_style="warm_film")
        cool = apply_grade(frame, film_style="cool_cinema")

        assert np.array_equal(none_out, frame)
        # BGR order: [0]=B, [1]=G, [2]=R
        assert float(warm[:, :, 2].mean()) > float(warm[:, :, 0].mean())
        assert float(cool[:, :, 0].mean()) > float(cool[:, :, 2].mean())

    def test_deterministic_grain(self) -> None:
        frame = np.full((96, 96, 3), 128, dtype=np.uint8)

        no_grain = apply_grade(frame, grain=0.0, grain_seed=42)
        assert np.array_equal(no_grain, frame)

        g1 = apply_grade(frame, grain=0.4, grain_seed=1234)
        g2 = apply_grade(frame, grain=0.4, grain_seed=1234)
        g3 = apply_grade(frame, grain=0.4, grain_seed=9999)

        assert np.array_equal(g1, g2), "Same grain seed must produce identical output"
        assert not np.array_equal(g1, g3), "Different grain seeds must produce different output"
        assert float(g1.std()) > 0.5


class TestCubeLut:
    def test_generate_cube_lut_structure_and_validation(self, tmp_path: Path) -> None:
        size = 9
        lut_path = generate_cube_lut(
            tmp_path / "identity.cube",
            lambda img: img,
            size=size,
            title="TestIdentity",
        )
        assert lut_path.exists()
        lines = [ln.strip() for ln in lut_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert lines[0] == 'TITLE "TestIdentity"'
        assert lines[1] == f"LUT_3D_SIZE {size}"
        assert lines[2] == "DOMAIN_MIN 0.0 0.0 0.0"
        assert lines[3] == "DOMAIN_MAX 1.0 1.0 1.0"

        rows = lines[4:]
        assert len(rows) == size ** 3
        first = [float(x) for x in rows[0].split()]
        last = [float(x) for x in rows[-1].split()]
        assert len(first) == 3 and np.allclose(first, [0.0, 0.0, 0.0], atol=1e-5)
        assert len(last) == 3 and np.allclose(last, [1.0, 1.0, 1.0], atol=1e-5)

        for r in rows:
            vals = [float(x) for x in r.split()]
            assert len(vals) == 3
            assert all(0.0 <= v <= 1.0 for v in vals)

        with pytest.raises(ValueError):
            generate_cube_lut(tmp_path / "bad_small.cube", lambda img: img, size=1)
        with pytest.raises(ValueError):
            generate_cube_lut(tmp_path / "bad_large.cube", lambda img: img, size=66)

    def test_cube_lut_applies_cleanly_via_ffmpeg_lut3d(self, tmp_path: Path) -> None:
        lut_path = generate_cube_lut(
            tmp_path / "warm_cinema.cube",
            lambda img: apply_grade(img, contrast=0.25, saturation=0.2, film_style="warm_film", rolloff=0.3),
            size=17,
            title="WarmCinemaQA",
        )
        assert lut_path.exists()

        out_base = tmp_path / "base_passthrough.mp4"
        out_lut = tmp_path / "graded_lut3d.mp4"

        res_base = transcode_passthrough(CLIP_LOWLIGHT, out_base, audio_passthrough=True)
        res_lut = transcode_passthrough(
            CLIP_LOWLIGHT,
            out_lut,
            vf_chain=[f"lut3d={_ffmpeg_filter_escape(lut_path)}"],
            audio_passthrough=True,
        )

        assert res_base["ok"] is True
        assert res_lut["ok"] is True
        assert out_lut.exists() and out_lut.stat().st_size > 0

        info_in = probe_media(CLIP_LOWLIGHT)
        info_out = probe_media(out_lut)
        assert info_out.has_video
        assert info_out.width == info_in.width and info_out.height == info_in.height
        assert info_out.nb_frames == info_in.nb_frames

        f_base = _read_first_frame(out_base)
        f_lut = _read_first_frame(out_lut)
        mean_diff = float(np.mean(np.abs(f_lut.astype(np.float32) - f_base.astype(np.float32))))
        assert mean_diff > 1.0, f"Expected lut3d to visibly alter frame pixels, got mean_diff={mean_diff}"


class TestProfileStore:
    def test_seeds_four_builtins_disabled_by_default(self, tmp_path: Path) -> None:
        ps = ProfileStore(tmp_path / "profiles")
        profiles = ps.list_profiles()
        assert len(profiles) == 4
        names = {p.name for p in profiles}
        assert names == {"natural", "warm_studio", "clean_cinema", "crisp_podcast"}
        assert all(p.enabled_by_default is False for p in profiles)

    def test_save_get_export_import_roundtrip(self, tmp_path: Path) -> None:
        store_a = ProfileStore(tmp_path / "store_a")
        custom = ColorProfile(
            name="qa_custom_look",
            description="QA test profile",
            enabled_by_default=False,
            contrast=0.18,
            shadows=0.07,
            highlights=-0.09,
            saturation=0.11,
            rolloff=0.35,
            film_style="warm_film",
            grain=0.08,
            skin_protect=0.85,
            reference_stats={"lab_mean": [120.0, 128.0, 130.0]},
            metadata={"author": "qa"},
        )
        saved_path = store_a.save_profile(custom)
        assert saved_path.exists()

        fetched = store_a.get_profile("qa_custom_look")
        assert fetched.to_dict() == custom.to_dict()

        export_path = tmp_path / "exports" / "qa_custom_look.json"
        store_a.export_profile("qa_custom_look", export_path)
        assert export_path.exists()

        store_b = ProfileStore(tmp_path / "store_b")
        imported = store_b.import_profile(export_path)
        assert imported.to_dict() == custom.to_dict()
        assert store_b.get_profile("qa_custom_look").to_dict() == custom.to_dict()

    @pytest.mark.parametrize(
        "bad_name",
        ["", "a/b", r"a\b", "a:b", "a*b", "a?b", 'a"b', "a<b", "a>b", "a|b"],
    )
    def test_save_profile_rejects_invalid_names(self, tmp_path: Path, bad_name: str) -> None:
        ps = ProfileStore(tmp_path / "profiles")
        with pytest.raises(ValueError):
            ps.save_profile(ColorProfile(name=bad_name))

    def test_get_missing_profile_raises(self, tmp_path: Path) -> None:
        ps = ProfileStore(tmp_path / "profiles")
        with pytest.raises(FileNotFoundError):
            ps.get_profile("does_not_exist")


class TestSidecarProfilesList:
    def test_cli_sidecar_profiles_list(self) -> None:
        req = json.dumps({"id": "qa-1", "cmd": "profiles_list", "args": {}}) + "\n"
        proc = subprocess.run(
            [sys.executable, "-m", "cli.main", "sidecar"],
            input=req,
            text=True,
            capture_output=True,
            cwd=str(REPO_ROOT),
            timeout=30,
        )
        assert proc.returncode == 0, f"sidecar stderr: {proc.stderr}"
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        assert len(lines) == 1, f"Expected 1 JSON line, got: {proc.stdout!r}"
        resp = json.loads(lines[0])
        assert resp["id"] == "qa-1"
        assert resp["type"] == "result"
        assert resp["ok"] is True
        profiles = resp["data"]["profiles"]
        assert isinstance(profiles, list) and len(profiles) >= 4
        names = {p["name"] for p in profiles}
        assert {"natural", "warm_studio", "clean_cinema", "crisp_podcast"}.issubset(names)


def test_source_clips_manifest_sha256_unchanged() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert len(manifest) > 0
    for clip_str, meta in manifest.items():
        fp = Path(clip_str)
        assert fp.exists(), f"Missing synthetic clip: {fp}"
        assert _sha256(fp) == meta["sha256"], f"Source clip hash changed: {fp}"
        assert fp.stat().st_size == meta["size_bytes"], f"Source clip size changed: {fp}"
