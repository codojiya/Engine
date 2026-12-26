"""Independent QA tests for Creator Engine Stage 2.

Tests real frame analysis, core video effects, FFmpeg vf_chain execution,
audio analysis/clipping detection, FFmpeg af_chain execution, edge cases,
and source clip immutability.
"""

from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path

import cv2
import numpy as np
import pytest

from engine.analysis.metrics import analyze_video_frames, estimate_noise_sigma
from engine.audio.enhance import analyze_audio, build_audio_filter_chain
from engine.effects.basic_video import (
    apply_denoise_frame,
    apply_exposure,
    apply_highlight_recovery,
    apply_sharpen_frame,
    apply_white_balance,
    build_stage2_vf_chain,
)
from engine.media.ffmpeg_io import transcode_passthrough
from engine.media.probe import probe_media

CLIPS_DIR = Path(r"E:\CreatorEngine\work\synthetic_clips")
CLIP_CLEAN_1080P = CLIPS_DIR / "synth_h264_1080p_30fps.mp4"
CLIP_LOWLIGHT = CLIPS_DIR / "synth_lowlight_noisy_360p.mp4"
MANIFEST_PATH = CLIPS_DIR / "manifest.sha256.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_clipped_wav(path: Path, sample_rate: int = 48000, duration_s: float = 1.0) -> Path:
    """Write a deterministic 16-bit PCM WAV with intentional hard clipping near 0 dBFS."""
    n = int(sample_rate * duration_s)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    # 440 Hz sine scaled to 1.5x so peaks hard-clip at +/- 32767 (0 dBFS)
    sig = np.clip(1.5 * np.sin(2.0 * np.pi * 440.0 * t), -1.0, 1.0)
    pcm = (sig * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def _make_quiet_wav(path: Path, sample_rate: int = 48000, duration_s: float = 1.0) -> Path:
    """Write a deterministic 16-bit PCM WAV well below 0 dBFS (no clipping)."""
    n = int(sample_rate * duration_s)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    sig = 0.1 * np.sin(2.0 * np.pi * 440.0 * t)
    pcm = (sig * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


class TestVideoAnalysis:
    def test_analyze_video_frames_real_metrics_and_lowlight_comparison(self) -> None:
        m_low = analyze_video_frames(CLIP_LOWLIGHT, max_samples=10)
        m_clean = analyze_video_frames(CLIP_CLEAN_1080P, max_samples=10)

        assert m_low.frames_sampled > 0
        assert m_clean.frames_sampled > 0
        assert 0.0 <= m_low.mean_luma <= 255.0
        assert 0.0 <= m_clean.mean_luma <= 255.0
        assert m_low.mean_luma < m_clean.mean_luma, (
            f"Expected lowlight mean_luma ({m_low.mean_luma}) < clean ({m_clean.mean_luma})"
        )
        assert m_low.noise_sigma > m_clean.noise_sigma, (
            f"Expected lowlight noise_sigma ({m_low.noise_sigma}) > clean ({m_clean.noise_sigma})"
        )
        assert len(m_low.wb_gains_bgr) == 3
        assert all(0.7 <= g <= 1.4 for g in m_low.wb_gains_bgr)
        assert m_low.sharpness_laplacian >= 0.0
        d = m_low.to_dict()
        assert "mean_luma" in d and "noise_sigma" in d

    def test_analyze_video_frames_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            analyze_video_frames(tmp_path / "does_not_exist.mp4")

    def test_estimate_noise_sigma_tiny_frame_returns_zero(self) -> None:
        tiny = np.zeros((8, 8), dtype=np.uint8)
        assert estimate_noise_sigma(tiny) == 0.0


class TestBasicVideoEffects:
    def test_apply_exposure_direction_and_identity(self) -> None:
        rng = np.random.default_rng(42)
        frame = np.full((128, 128, 3), 100, dtype=np.uint8)
        frame = np.clip(frame.astype(np.int16) + rng.integers(-10, 11, frame.shape), 0, 255).astype(np.uint8)

        id_ev0 = apply_exposure(frame, ev=0.0, strength=1.0)
        id_s0 = apply_exposure(frame, ev=1.5, strength=0.0)
        assert np.array_equal(id_ev0, frame)
        assert np.array_equal(id_s0, frame)
        assert id_ev0 is not frame  # returns copy

        brighter = apply_exposure(frame, ev=1.0, strength=1.0)
        darker = apply_exposure(frame, ev=-1.0, strength=1.0)
        assert float(brighter.mean()) > float(frame.mean())
        assert float(darker.mean()) < float(frame.mean())

    def test_apply_white_balance_corrects_warm_and_cool_casts(self) -> None:
        # Warm cast: R high, B low (BGR order)
        warm = np.zeros((128, 128, 3), dtype=np.uint8)
        warm[:, :, 0] = 90   # B
        warm[:, :, 1] = 128  # G
        warm[:, :, 2] = 170  # R
        warm_spread_before = float(abs(warm[:, :, 2].mean() - warm[:, :, 0].mean()))

        warm_fixed = apply_white_balance(warm, gains_bgr=None, strength=1.0)
        warm_spread_after = float(abs(warm_fixed[:, :, 2].mean() - warm_fixed[:, :, 0].mean()))
        assert warm_spread_after < warm_spread_before, (
            f"Warm cast not reduced: before={warm_spread_before}, after={warm_spread_after}"
        )

        # Cool/blue cast: B high, R low
        cool = np.zeros((128, 128, 3), dtype=np.uint8)
        cool[:, :, 0] = 175  # B
        cool[:, :, 1] = 128  # G
        cool[:, :, 2] = 85   # R
        cool_spread_before = float(abs(cool[:, :, 0].mean() - cool[:, :, 2].mean()))

        cool_fixed = apply_white_balance(cool, gains_bgr=None, strength=1.0)
        cool_spread_after = float(abs(cool_fixed[:, :, 0].mean() - cool_fixed[:, :, 2].mean()))
        assert cool_spread_after < cool_spread_before, (
            f"Cool cast not reduced: before={cool_spread_before}, after={cool_spread_after}"
        )

        # Identity at strength=0
        assert np.array_equal(apply_white_balance(warm, strength=0.0), warm)

    def test_apply_highlight_recovery_lowers_bright_without_altering_dark(self) -> None:
        frame = np.zeros((128, 128, 3), dtype=np.uint8)
        frame[:64, :, :] = 40   # dark region well below threshold=0.72 (~184)
        frame[64:, :, :] = 245  # bright highlight region above threshold

        recovered = apply_highlight_recovery(frame, strength=1.0, threshold=0.72)
        assert float(recovered[64:, :, :].mean()) < float(frame[64:, :, :].mean())
        assert np.array_equal(recovered[:64, :, :], frame[:64, :, :])
        assert np.array_equal(apply_highlight_recovery(frame, strength=0.0), frame)

    def test_apply_denoise_frame_reduces_noise_sigma(self) -> None:
        rng = np.random.default_rng(123)
        base = np.full((160, 160, 3), 120, dtype=np.float32)
        noisy = np.clip(base + rng.normal(0.0, 18.0, base.shape), 0, 255).astype(np.uint8)

        sigma_before = estimate_noise_sigma(cv2.cvtColor(noisy, cv2.COLOR_BGR2GRAY))
        denoised = apply_denoise_frame(noisy, strength=0.8)
        sigma_after = estimate_noise_sigma(cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY))

        assert sigma_after < sigma_before, (
            f"Expected noise_sigma to decrease: before={sigma_before}, after={sigma_after}"
        )
        assert np.array_equal(apply_denoise_frame(noisy, strength=0.0), noisy)

    def test_apply_sharpen_frame_increases_laplacian_variance(self) -> None:
        img = np.full((160, 160, 3), 60, dtype=np.uint8)
        cv2.rectangle(img, (30, 30), (130, 130), (220, 220, 220), -1)
        cv2.circle(img, (80, 80), 25, (20, 20, 20), -1)
        blurred = cv2.GaussianBlur(img, (9, 9), 2.0)

        var_before = float(cv2.Laplacian(cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        sharpened = apply_sharpen_frame(blurred, strength=0.8, sigma=1.2)
        var_after = float(cv2.Laplacian(cv2.cvtColor(sharpened, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())

        assert var_after > var_before, (
            f"Expected Laplacian variance to increase: before={var_before}, after={var_after}"
        )
        assert np.array_equal(apply_sharpen_frame(blurred, strength=0.0), blurred)

    def test_build_stage2_vf_chain_disabled_empty_and_enabled_executes(self, tmp_path: Path) -> None:
        assert build_stage2_vf_chain({}) == []
        assert (
            build_stage2_vf_chain(
                {
                    "denoise": {"enabled": False, "strength": 0.8},
                    "exposure": {"enabled": True, "strength": 0.0, "ev": 0.5},
                    "white_balance": {"enabled": False, "strength": 1.0, "gains_bgr": [1.1, 1.0, 0.9]},
                    "highlight_recovery": {"enabled": False, "strength": 0.5},
                    "sharpen": {"enabled": False, "strength": 0.5},
                }
            )
            == []
        )

        vf_chain = build_stage2_vf_chain(
            {
                "denoise": {"enabled": True, "strength": 0.5},
                "exposure": {"enabled": True, "strength": 0.7, "ev": 0.5},
                "white_balance": {"enabled": True, "strength": 0.5, "gains_bgr": [1.05, 1.0, 0.95]},
                "highlight_recovery": {"enabled": True, "strength": 0.4},
                "sharpen": {"enabled": True, "strength": 0.3},
            }
        )
        assert len(vf_chain) == 5
        assert any(f.startswith("hqdn3d=") for f in vf_chain)
        assert any(f.startswith("eq=") for f in vf_chain)
        assert any(f.startswith("colorchannelmixer=") for f in vf_chain)
        assert any(f.startswith("curves=") for f in vf_chain)
        assert any(f.startswith("unsharp=") for f in vf_chain)

        out = tmp_path / "lowlight_stage2_vf.mp4"
        res = transcode_passthrough(CLIP_LOWLIGHT, out, vf_chain=vf_chain, audio_passthrough=True)
        assert res["ok"] is True
        assert out.exists() and out.stat().st_size > 0
        info = probe_media(out)
        assert info.has_video
        assert info.nb_frames is not None and info.nb_frames > 0


class TestAudioStage2:
    def test_analyze_audio_on_clean_clip(self) -> None:
        am = analyze_audio(CLIP_CLEAN_1080P)
        assert am.max_volume_db is not None
        assert am.mean_volume_db is not None
        assert am.integrated_lufs is not None
        assert am.true_peak_dbtp is not None
        assert isinstance(am.clipping_detected, bool)
        d = am.to_dict()
        assert "integrated_lufs" in d and "clipping_detected" in d

    def test_analyze_audio_detects_clipping_and_non_clipping_wav(self, tmp_path: Path) -> None:
        clipped_wav = _make_clipped_wav(tmp_path / "clipped.wav")
        quiet_wav = _make_quiet_wav(tmp_path / "quiet.wav")

        m_clip = analyze_audio(clipped_wav)
        m_quiet = analyze_audio(quiet_wav)

        assert m_clip.clipping_detected is True, f"Expected clipping on {clipped_wav}, got {m_clip}"
        assert m_clip.max_volume_db is not None and m_clip.max_volume_db >= -0.3
        assert m_quiet.clipping_detected is False, f"Unexpected clipping on {quiet_wav}, got {m_quiet}"

    def test_analyze_audio_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            analyze_audio(tmp_path / "missing_audio.wav")

    def test_build_audio_filter_chain_disabled_empty_and_enabled_executes(self, tmp_path: Path) -> None:
        assert build_audio_filter_chain() == []

        af_chain = build_audio_filter_chain(
            highpass_enabled=True,
            highpass_hz=80.0,
            denoise_enabled=True,
            denoise_nr_db=10.0,
            voice_clarity_enabled=True,
            clarity_strength=0.5,
            loudness_enabled=True,
            target_lufs=-16.0,
            true_peak_db=-1.5,
        )
        assert any(f.startswith("highpass=") for f in af_chain)
        assert any(f.startswith("afftdn=") for f in af_chain)
        assert any(f.startswith("equalizer=") for f in af_chain)
        assert any(f.startswith("acompressor=") for f in af_chain)
        assert any(f.startswith("loudnorm=") for f in af_chain)

        out = tmp_path / "clean_stage2_af.mp4"
        res = transcode_passthrough(CLIP_CLEAN_1080P, out, af_chain=af_chain, audio_passthrough=False)
        assert res["ok"] is True
        assert out.exists() and out.stat().st_size > 0
        info = probe_media(out)
        assert info.has_video and info.has_audio


def test_source_clips_manifest_sha256_unchanged() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert len(manifest) > 0
    for clip_str, meta in manifest.items():
        fp = Path(clip_str)
        assert fp.exists(), f"Missing synthetic clip: {fp}"
        assert _sha256(fp) == meta["sha256"], f"Source clip hash changed: {fp}"
        assert fp.stat().st_size == meta["size_bytes"], f"Source clip size changed: {fp}"
