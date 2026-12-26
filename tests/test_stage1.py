"""Independent QA tests for Stage 1 (HARD GATE) of Creator Engine."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path

import pytest

from engine.jobs.gpu_lock import gpu_lock
from engine.jobs.logger import JobLogger
from engine.jobs.store import JobStore
from engine.media.ffmpeg_io import transcode_passthrough
from engine.media.hashes import sha256_file, verify_manifest
from engine.media.probe import probe_media
from engine.planner.plan import RENDER_ORDER, EffectSpec, EnhancementPlan

ROOT = Path(r"E:\CreatorEngine")
SYNTH_DIR = ROOT / "work" / "synthetic_clips"
MANIFEST_PATH = SYNTH_DIR / "manifest.sha256.json"
ENGINE_EXE = ROOT / ".venv" / "Scripts" / "engine.exe"

CLIP_H264 = SYNTH_DIR / "synth_h264_1080p_30fps.mp4"
CLIP_HEVC = SYNTH_DIR / "synth_hevc_1080p_30fps.mp4"
CLIP_ROTATED = SYNTH_DIR / "synth_rotated_90_720p.mp4"
CLIP_VFR = SYNTH_DIR / "synth_vfr_720p.mkv"
CLIP_LOWLIGHT = SYNTH_DIR / "synth_lowlight_noisy_360p.mp4"

EXPECTED_RENDER_ORDER = [
    "color_space",
    "lens_fringing",
    "compression_noise",
    "motion_deblur",
    "stabilise_crop",
    "exposure_wb_highlights",
    "lighting_depth",
    "creator_grade",
    "upscale_face_detail",
    "sharpen",
    "grain",
    "encode",
]


def _run_engine(*args: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(ENGINE_EXE), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


class TestProbeMedia:
    def test_probe_h264_clip(self) -> None:
        info = probe_media(CLIP_H264)
        assert info.has_video is True
        assert info.has_audio is True
        assert info.video_codec == "h264"
        assert info.width == 1920
        assert info.height == 1080
        assert info.display_width == 1920
        assert info.display_height == 1080
        assert info.rotation == 0
        assert info.duration_s > 0.0
        assert info.size_bytes == CLIP_H264.stat().st_size
        assert info.audio_codec is not None
        assert info.to_dict()["video_codec"] == "h264"

    def test_probe_hevc_clip(self) -> None:
        info = probe_media(CLIP_HEVC)
        assert info.has_video is True
        assert info.video_codec == "hevc"
        assert info.width == 1920
        assert info.height == 1080
        assert info.duration_s > 0.0

    def test_probe_rotated_90_clip_swaps_display_dims(self) -> None:
        info = probe_media(CLIP_ROTATED)
        assert info.has_video is True
        assert info.rotation in (90, 270), f"Expected 90/270 rotation, got {info.rotation}"
        assert info.display_width == info.height
        assert info.display_height == info.width

    def test_probe_vfr_clip_valid_rates(self) -> None:
        info = probe_media(CLIP_VFR)
        assert info.has_video is True
        assert info.duration_s > 0.0
        assert info.r_frame_rate is not None and info.r_frame_rate != "0/0"
        assert info.avg_frame_rate is not None and info.avg_frame_rate != "0/0"
        assert isinstance(info.is_vfr, bool)

    def test_probe_missing_file_raises(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.mp4"
        with pytest.raises(FileNotFoundError):
            probe_media(missing)

    def test_probe_directory_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            probe_media(tmp_path)

    def test_probe_corrupt_file_raises(self, tmp_path: Path) -> None:
        bad = tmp_path / "corrupt.mp4"
        bad.write_bytes(b"not a real video file at all")
        with pytest.raises(RuntimeError):
            probe_media(bad)


class TestTranscodePassthrough:
    def test_passthrough_preserves_streams_duration_resolution_color_and_source_hash(
        self, tmp_path: Path
    ) -> None:
        src_hash_before = sha256_file(CLIP_H264)
        src_info = probe_media(CLIP_H264)
        out = tmp_path / "h264_passthrough.mp4"

        res = transcode_passthrough(CLIP_H264, out, video_encoder="h264_nvenc")
        assert res["ok"] is True
        assert out.is_file() and out.stat().st_size > 0

        out_info = probe_media(out)
        assert out_info.has_video is True
        assert out_info.has_audio == src_info.has_audio
        if src_info.audio_codec == "aac":
            assert out_info.audio_codec == "aac"
        assert abs(out_info.duration_s - src_info.duration_s) <= 0.1, (
            f"Duration drift: src={src_info.duration_s}, out={out_info.duration_s}"
        )
        assert out_info.width == src_info.width
        assert out_info.height == src_info.height
        assert out_info.display_width == src_info.display_width
        assert out_info.display_height == src_info.display_height
        assert out_info.color_space == "bt709"
        assert out_info.color_transfer == "bt709"
        assert out_info.color_primaries == "bt709"

        src_hash_after = sha256_file(CLIP_H264)
        assert src_hash_after == src_hash_before

    def test_passthrough_rotated_clip_auto_orients_and_clears_rotate_tag(
        self, tmp_path: Path
    ) -> None:
        src_hash_before = sha256_file(CLIP_ROTATED)
        src_info = probe_media(CLIP_ROTATED)
        out = tmp_path / "rotated_passthrough.mp4"

        res = transcode_passthrough(CLIP_ROTATED, out, video_encoder="h264_nvenc")
        assert res["ok"] is True
        assert out.is_file() and out.stat().st_size > 0

        out_info = probe_media(out)
        assert out_info.rotation == 0, f"Expected stale rotate tag cleared to 0, got {out_info.rotation}"
        assert out_info.display_width == src_info.display_width
        assert out_info.display_height == src_info.display_height
        assert out_info.width == src_info.display_width
        assert out_info.height == src_info.display_height
        assert abs(out_info.duration_s - src_info.duration_s) <= 0.1
        assert sha256_file(CLIP_ROTATED) == src_hash_before

    def test_passthrough_refuses_to_overwrite_source(self) -> None:
        src_hash_before = sha256_file(CLIP_LOWLIGHT)
        with pytest.raises(ValueError, match="overwrite source"):
            transcode_passthrough(CLIP_LOWLIGHT, CLIP_LOWLIGHT)
        assert sha256_file(CLIP_LOWLIGHT) == src_hash_before

    def test_passthrough_cpu_fallback_libx264(self, tmp_path: Path) -> None:
        src_hash_before = sha256_file(CLIP_LOWLIGHT)
        src_info = probe_media(CLIP_LOWLIGHT)
        out = tmp_path / "lowlight_x264.mp4"

        res = transcode_passthrough(CLIP_LOWLIGHT, out, video_encoder="libx264")
        assert res["ok"] is True
        assert res["encoder_used"] == "libx264"
        assert res["fallback_from"] is None
        assert out.is_file() and out.stat().st_size > 0

        out_info = probe_media(out)
        assert out_info.video_codec == "h264"
        assert out_info.width == src_info.width
        assert out_info.height == src_info.height
        assert abs(out_info.duration_s - src_info.duration_s) <= 0.1
        assert sha256_file(CLIP_LOWLIGHT) == src_hash_before


class TestJobStore:
    def test_job_crud_and_plan_storage(self, tmp_path: Path) -> None:
        db = tmp_path / "test_jobs.db"
        store = JobStore(db_path=db)

        assert store.get_job("nonexistent") is None
        assert store.list_jobs() == []

        plan = EnhancementPlan(
            source_path="E:/input/a.mp4",
            source_sha256="abc123",
            profile="passthrough",
            notes=["unit test"],
        ).to_dict()

        created = store.create_job(
            source_path="E:/input/a.mp4",
            source_sha256="abc123",
            output_path="E:/output/a.mp4",
            plan=plan,
            job_id="job-001",
        )
        assert created["id"] == "job-001"
        assert created["status"] == "pending"
        assert created["stage"] == "queued"
        assert created["progress"] == 0.0
        assert created["flagged"] is False
        assert created["plan"] == plan

        fetched = store.get_job("job-001")
        assert fetched is not None
        assert fetched["source_sha256"] == "abc123"
        assert fetched["plan"]["render_order"] == EXPECTED_RENDER_ORDER

        store.create_job(
            source_path="E:/input/b.mp4",
            source_sha256="def456",
            job_id="job-002",
        )
        all_jobs = store.list_jobs()
        assert len(all_jobs) == 2

        updated = store.update_job(
            "job-001",
            status="running",
            stage="render",
            progress=42.5,
            error_message="none",
            flagged=True,
        )
        assert updated is not None
        assert updated["status"] == "running"
        assert updated["stage"] == "render"
        assert updated["progress"] == 42.5
        assert updated["error_message"] == "none"
        assert updated["flagged"] is True

        running = store.list_jobs(status="running")
        assert [j["id"] for j in running] == ["job-001"]
        pending = store.list_jobs(status="pending")
        assert [j["id"] for j in pending] == ["job-002"]

    def test_segment_upsert_and_ordered_list(self, tmp_path: Path) -> None:
        store = JobStore(db_path=tmp_path / "segments.db")
        store.create_job("E:/in.mp4", "deadbeef", job_id="seg-job")

        # Insert out of order
        store.upsert_segment("seg-job", 2, 10.0, 15.0, "pending", None, attempts=0)
        store.upsert_segment("seg-job", 0, 0.0, 5.0, "completed", "E:/seg0.mp4", attempts=1)
        store.upsert_segment("seg-job", 1, 5.0, 10.0, "failed", None, attempts=1)

        # Upsert segment 1 to completed with incremented attempts
        store.upsert_segment("seg-job", 1, 5.0, 10.0, "completed", "E:/seg1.mp4", attempts=2)

        segs = store.list_segments("seg-job")
        assert [s["segment_index"] for s in segs] == [0, 1, 2]
        assert segs[1]["status"] == "completed"
        assert segs[1]["output_path"] == "E:/seg1.mp4"
        assert segs[1]["attempts"] == 2


class TestJobLogger:
    def test_write_and_read_valid_jsonl(self, tmp_path: Path) -> None:
        logger = JobLogger("log-job-1", log_dir=tmp_path)
        assert logger.read_all() == []

        e1 = logger.info("job_start", "started", {"encoder": "h264_nvenc"})
        e2 = logger.warning("low_vram", "tight memory")
        e3 = logger.error("job_failed", "boom", {"code": 1})

        assert e1["level"] == "INFO"
        assert e2["level"] == "WARNING"
        assert e3["level"] == "ERROR"

        lines = logger.log_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 3
        for line in lines:
            parsed = json.loads(line)
            assert {"ts", "job_id", "level", "event", "message"}.issubset(parsed.keys())
            assert parsed["job_id"] == "log-job-1"

        readback = logger.read_all()
        assert len(readback) == 3
        assert readback[0]["event"] == "job_start"
        assert readback[0]["extra"] == {"encoder": "h264_nvenc"}
        assert "extra" not in readback[1]
        assert readback[2]["extra"] == {"code": 1}


class TestGpuLock:
    def test_lock_acquire_release_and_cleanup_on_error(self, tmp_path: Path) -> None:
        lp = tmp_path / "test_gpu.lock"
        with gpu_lock(lock_path=lp, timeout_s=1.0):
            assert lp.exists()
        assert not lp.exists()

        with pytest.raises(RuntimeError, match="inner error"):
            with gpu_lock(lock_path=lp, timeout_s=1.0):
                assert lp.exists()
                raise RuntimeError("inner error")
        assert not lp.exists()

    def test_concurrent_lock_times_out(self, tmp_path: Path) -> None:
        lp = tmp_path / "busy_gpu.lock"
        acquired = threading.Event()
        release = threading.Event()

        def holder() -> None:
            with gpu_lock(lock_path=lp, timeout_s=2.0):
                acquired.set()
                release.wait(timeout=5.0)

        t = threading.Thread(target=holder, daemon=True)
        t.start()
        assert acquired.wait(timeout=2.0), "Holder failed to acquire lock"

        try:
            t0 = time.monotonic()
            with pytest.raises(TimeoutError):
                with gpu_lock(lock_path=lp, timeout_s=0.25):
                    pass
            elapsed = time.monotonic() - t0
            assert elapsed >= 0.2
        finally:
            release.set()
            t.join(timeout=3.0)

        assert not lp.exists()


class TestEnhancementPlan:
    def test_exact_render_order_and_defaults(self) -> None:
        assert RENDER_ORDER == EXPECTED_RENDER_ORDER
        assert len(RENDER_ORDER) == 12

        plan = EnhancementPlan()
        assert plan.render_order == EXPECTED_RENDER_ORDER
        assert plan.profile == "passthrough"
        assert plan.effects == []
        assert plan.audio_effects == []

        eff = EffectSpec(name="denoise", stage="compression_noise")
        assert eff.enabled is False
        assert eff.strength == 0.0

    def test_json_save_load_roundtrip(self, tmp_path: Path) -> None:
        plan = EnhancementPlan(
            version=1,
            source_path=str(CLIP_H264),
            source_sha256="deadbeef",
            profile="natural",
            effects=[
                EffectSpec(
                    name="exposure_wb",
                    stage="exposure_wb_highlights",
                    enabled=False,
                    strength=0.3,
                    reason="slightly underexposed",
                    params={"ev": 0.2},
                )
            ],
            audio_effects=[
                EffectSpec(
                    name="loudness",
                    stage="audio",
                    enabled=False,
                    strength=1.0,
                    reason="target -14 LUFS",
                )
            ],
            export_preset="youtube_1080p",
            notes=["roundtrip test"],
        )
        out = tmp_path / "plan.json"
        plan.save(out)
        loaded = EnhancementPlan.load(out)

        assert loaded == plan
        assert loaded.render_order == EXPECTED_RENDER_ORDER
        assert loaded.effects[0].enabled is False
        assert loaded.effects[0].params == {"ev": 0.2}


class TestCLIEndToEnd:
    def test_cli_analyze(self) -> None:
        assert ENGINE_EXE.is_file(), f"Missing CLI binary: {ENGINE_EXE}"
        proc = _run_engine("analyze", str(CLIP_H264))
        assert proc.returncode == 0, f"analyze failed: {proc.stderr}"
        data = json.loads(proc.stdout)
        assert data["media"]["video_codec"] == "h264"
        assert data["source_sha256"] == sha256_file(CLIP_H264)
        assert data["plan"]["render_order"] == EXPECTED_RENDER_ORDER

    def test_cli_render_and_resume_completed_job(self, tmp_path: Path) -> None:
        src_hash = sha256_file(CLIP_LOWLIGHT)
        out_path = tmp_path / "cli_rendered.mp4"

        proc = _run_engine("render", str(CLIP_LOWLIGHT), "-o", str(out_path))
        assert proc.returncode == 0, f"render failed: {proc.stderr}"
        data = json.loads(proc.stdout)
        assert data["status"] == "completed"
        assert data["source_sha256_unchanged"] is True
        assert out_path.is_file() and out_path.stat().st_size > 0
        assert sha256_file(CLIP_LOWLIGHT) == src_hash

        job_id = data["job_id"]
        res_proc = _run_engine("resume", job_id)
        assert res_proc.returncode == 0, f"resume failed: {res_proc.stderr}"
        res_data = json.loads(res_proc.stdout)
        assert res_data["job_id"] == job_id
        assert res_data["status"] == "completed"
        assert "already completed" in res_data.get("message", "").lower()

    def test_cli_sidecar_protocol(self) -> None:
        requests = [
            {"id": "req-1", "cmd": "ping", "args": {}},
            {"id": "req-2", "cmd": "env_info", "args": {}},
            {"id": "req-3", "cmd": "analyze", "args": {"file": str(CLIP_LOWLIGHT)}},
            {"id": "req-4", "cmd": "totally_unknown_cmd", "args": {}},
        ]
        stdin_payload = "\n".join(json.dumps(r) for r in requests) + "\n"
        proc = subprocess.run(
            [str(ENGINE_EXE), "sidecar"],
            input=stdin_payload,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, f"sidecar failed: {proc.stderr}"
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        assert len(lines) == 4, f"Expected 4 JSONL responses, got {len(lines)}: {lines}"

        r1, r2, r3, r4 = [json.loads(ln) for ln in lines]

        assert r1["id"] == "req-1" and r1["type"] == "result" and r1["ok"] is True
        assert r1["data"]["status"] == "pong"

        assert r2["id"] == "req-2" and r2["type"] == "result" and r2["ok"] is True
        assert isinstance(r2["data"], dict)

        assert r3["id"] == "req-3" and r3["type"] == "result" and r3["ok"] is True
        assert r3["data"]["media"]["video_codec"] == "h264"
        assert r3["data"]["source_sha256"] == sha256_file(CLIP_LOWLIGHT)

        assert r4["id"] == "req-4" and r4["type"] == "result" and r4["ok"] is False
        assert "unknown" in r4.get("error", "").lower()


class TestSourceIntegrity:
    def test_synthetic_clips_manifest_unchanged(self) -> None:
        assert MANIFEST_PATH.is_file(), f"Missing manifest: {MANIFEST_PATH}"
        result = verify_manifest(MANIFEST_PATH)
        assert result["ok"] is True, f"Source clips modified: {result['mismatches']}"
