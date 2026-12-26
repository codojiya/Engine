"""Independent QA tests for Creator Engine Stage 5.

Tests:
- auto_quality_assess flags underexposure, clipped highlights, color cast, high noise, soft focus
  accurately and scores clean metrics higher than degraded metrics
- apply_fallback_policy: attempt 1 halves strengths of enabled effects (flagged=False),
  attempt 2 disables all effects (flagged=True), original plan not mutated
- build_auto_plan on synth_lowlight_noisy_360p.mp4 detects real issues, recommends a profile,
  keeps visual effects enabled=False by default, records exact source SHA-256
- verify_output passes on a real transcoded output, fails on missing output, fails on 0-byte output,
  and fails on tampered expected source hash
- plan_segments covers full duration contiguously with non-negative overlap metadata and edge cases
- render_segmented_with_resume (temp JobStore & work_dir in tmp_path) renders
  synth_h264_1080p_30fps.mp4 in 2s segments, joins + muxes original audio as one stream,
  passes verify_output, and on second call skips all completed segments
  (segments_resumed_skipped == segments_total)
- enqueue_folder (temp folder with copied synthetic clips & temp JobStore) enqueues videos once,
  ignores non-video files, and skips duplicates (including renamed copies) by SHA-256
- Source clips manifest SHA-256 immutability
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from engine.analysis.metrics import VideoMetrics
from engine.jobs.batch import enqueue_folder, scan_folder_videos
from engine.jobs.queue_runner import plan_segments, render_segmented_with_resume
from engine.jobs.store import JobStore
from engine.media.ffmpeg_io import transcode_passthrough
from engine.media.hashes import sha256_file
from engine.media.probe import probe_media
from engine.planner.auto_plan import build_auto_plan
from engine.planner.plan import EffectSpec, EnhancementPlan
from engine.quality.qa_check import (
    apply_fallback_policy,
    auto_quality_assess,
    verify_output,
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


def _clean_metrics() -> VideoMetrics:
    return VideoMetrics(
        frames_sampled=12,
        mean_luma=128.0,
        shadow_clip_pct=0.2,
        highlight_clip_pct=0.3,
        wb_gains_bgr=[1.0, 1.0, 1.0],
        color_cast_strength=0.01,
        noise_sigma=1.5,
        sharpness_laplacian=220.0,
    )


class TestAutoQualityAssess:
    def test_clean_metrics_score_perfect_with_no_findings(self) -> None:
        res = auto_quality_assess(_clean_metrics())
        assert res["score"] == 100.0
        assert res["findings"] == []

    @pytest.mark.parametrize(
        "field,value,expected_issue",
        [
            ("mean_luma", 45.0, "underexposed"),
            ("highlight_clip_pct", 10.5, "clipped_highlights"),
            ("color_cast_strength", 0.25, "color_cast"),
            ("noise_sigma", 11.5, "high_noise"),
            ("sharpness_laplacian", 30.0, "soft_focus"),
        ],
    )
    def test_flags_individual_issues(self, field: str, value: float, expected_issue: str) -> None:
        clean = _clean_metrics()
        degraded = _clean_metrics()
        setattr(degraded, field, value)

        clean_res = auto_quality_assess(clean)
        deg_res = auto_quality_assess(degraded)

        issues = [f["issue"] for f in deg_res["findings"]]
        assert expected_issue in issues
        matching = next(f for f in deg_res["findings"] if f["issue"] == expected_issue)
        assert 0.0 < matching["severity"] <= 1.0
        assert matching["reason"]
        assert clean_res["score"] > deg_res["score"]

    def test_multiple_issues_score_lower_and_floor_at_zero(self) -> None:
        clean_res = auto_quality_assess(_clean_metrics())
        mild = _clean_metrics()
        mild.mean_luma = 70.0
        mild_res = auto_quality_assess(mild)

        severe = VideoMetrics(
            frames_sampled=12,
            mean_luma=5.0,
            shadow_clip_pct=50.0,
            highlight_clip_pct=40.0,
            wb_gains_bgr=[1.4, 0.7, 1.3],
            color_cast_strength=0.9,
            noise_sigma=40.0,
            sharpness_laplacian=2.0,
        )
        severe_res = auto_quality_assess(severe)
        found = {f["issue"] for f in severe_res["findings"]}
        assert found == {
            "underexposed",
            "clipped_highlights",
            "color_cast",
            "high_noise",
            "soft_focus",
        }
        assert clean_res["score"] > mild_res["score"] > severe_res["score"]
        assert severe_res["score"] >= 0.0


class TestFallbackPolicy:
    def _sample_plan(self) -> EnhancementPlan:
        return EnhancementPlan(
            source_path=str(CLIP_LOWLIGHT),
            source_sha256="abc123",
            profile="warm_studio",
            effects=[
                EffectSpec(name="exposure", stage="exposure_wb_highlights", enabled=True, strength=0.8, reason="dark"),
                EffectSpec(name="denoise", stage="compression_noise", enabled=True, strength=0.5, reason="noisy"),
                EffectSpec(name="sharpen", stage="sharpen", enabled=False, strength=0.4, reason="disabled"),
            ],
        )

    def test_attempt_1_halves_enabled_strengths_not_flagged(self) -> None:
        plan = self._sample_plan()
        updated, flagged = apply_fallback_policy(plan, attempt=1)

        assert flagged is False
        by_name = {e.name: e for e in updated.effects}
        assert by_name["exposure"].enabled is True
        assert by_name["exposure"].strength == pytest.approx(0.4)
        assert by_name["denoise"].enabled is True
        assert by_name["denoise"].strength == pytest.approx(0.25)
        # Disabled effect must remain untouched
        assert by_name["sharpen"].enabled is False
        assert by_name["sharpen"].strength == pytest.approx(0.4)
        # Original plan must not be mutated
        assert plan.effects[0].strength == pytest.approx(0.8)
        assert any("attempt 1" in n.lower() for n in updated.notes)

    def test_attempt_2_disables_all_effects_and_flags(self) -> None:
        plan = self._sample_plan()
        updated, flagged = apply_fallback_policy(plan, attempt=2)

        assert flagged is True
        for e in updated.effects:
            assert e.enabled is False
            assert e.strength == 0.0
        # Original plan must not be mutated
        assert plan.effects[0].enabled is True
        assert any("attempt 2" in n.lower() or "flagged" in n.lower() for n in updated.notes)


class TestBuildAutoPlan:
    def test_lowlight_clip_detects_issues_and_keeps_visual_effects_off(self) -> None:
        assert CLIP_LOWLIGHT.exists(), f"Missing fixture: {CLIP_LOWLIGHT}"
        diag = build_auto_plan(CLIP_LOWLIGHT)

        qa = diag["quality_assessment"]
        assert len(qa["findings"]) >= 1, f"Expected real issues on lowlight clip, got: {qa}"
        assert qa["score"] < 100.0

        assert diag["recommended_profile"] in {"natural", "warm_studio", "crisp_podcast"}

        plan = diag["plan"]
        assert plan["source_sha256"] == sha256_file(CLIP_LOWLIGHT)
        assert plan["profile"] == diag["recommended_profile"]
        assert len(plan["effects"]) >= 1
        for eff in plan["effects"]:
            assert eff["enabled"] is False, f"Visual effect {eff['name']} must default to enabled=False"


class TestVerifyOutput:
    def test_passes_real_transcode_fails_missing_empty_and_tampered_hash(self, tmp_path: Path) -> None:
        assert CLIP_LOWLIGHT.exists(), f"Missing fixture: {CLIP_LOWLIGHT}"
        src_hash = sha256_file(CLIP_LOWLIGHT)
        out_mp4 = tmp_path / "transcoded.mp4"

        transcode_passthrough(CLIP_LOWLIGHT, out_mp4)

        ok_report = verify_output(CLIP_LOWLIGHT, out_mp4, src_hash)
        assert ok_report.passed is True, f"Expected pass, got issues: {ok_report.issues}"
        assert ok_report.issues == []
        assert ok_report.metrics["source_sha256_ok"] is True

        # Missing output must fail
        missing_report = verify_output(CLIP_LOWLIGHT, tmp_path / "does_not_exist.mp4", src_hash)
        assert missing_report.passed is False
        assert any("missing" in i.lower() for i in missing_report.issues)

        # Empty 0-byte output must fail
        empty_file = tmp_path / "empty.mp4"
        empty_file.write_bytes(b"")
        empty_report = verify_output(CLIP_LOWLIGHT, empty_file, src_hash)
        assert empty_report.passed is False

        # Tampered expected source hash must fail
        bad_hash = "0" * 64
        tampered_report = verify_output(CLIP_LOWLIGHT, out_mp4, bad_hash)
        assert tampered_report.passed is False
        assert tampered_report.metrics["source_sha256_ok"] is False
        assert any("hash" in i.lower() or "sha-256" in i.lower() for i in tampered_report.issues)


class TestPlanSegments:
    def test_covers_full_duration_with_non_negative_overlap(self) -> None:
        duration = 6.3
        specs = plan_segments(duration, segment_s=2.0, overlap_s=0.25)
        assert len(specs) == 4
        assert specs[0].start_s == 0.0
        assert specs[0].pad_before_s == 0.0
        assert specs[-1].end_s == pytest.approx(duration, abs=1e-3)
        assert specs[-1].pad_after_s == 0.0

        for i, s in enumerate(specs):
            assert s.index == i
            assert s.end_s > s.start_s
            assert s.pad_before_s >= 0.0
            assert s.pad_after_s >= 0.0
            if i > 0:
                assert s.start_s == pytest.approx(specs[i - 1].end_s, abs=1e-4)

    def test_edge_cases(self) -> None:
        assert plan_segments(0.0) == []
        assert plan_segments(-5.0) == []
        one = plan_segments(1.2, segment_s=2.0, overlap_s=0.25)
        assert len(one) == 1
        assert one[0].start_s == 0.0
        assert one[0].end_s == pytest.approx(1.2, abs=1e-3)
        assert one[0].pad_before_s == 0.0
        assert one[0].pad_after_s == 0.0


class TestRenderSegmentedWithResume:
    def test_renders_joins_muxes_verifies_and_resumes(self, tmp_path: Path) -> None:
        assert CLIP_1080P.exists(), f"Missing fixture: {CLIP_1080P}"
        src_hash = sha256_file(CLIP_1080P)
        src_info = probe_media(CLIP_1080P)

        store = JobStore(tmp_path / "jobs.db")
        work_dir = tmp_path / "seg_work"
        out_mp4 = tmp_path / "segmented_out.mp4"

        job = store.create_job(str(CLIP_1080P.resolve()), src_hash, str(out_mp4.resolve()), {"effects": []})
        jid = job["id"]

        # Must refuse to overwrite source
        with pytest.raises(ValueError):
            render_segmented_with_resume(jid, CLIP_1080P, CLIP_1080P, store, work_dir=work_dir, segment_s=2.0)

        # First render
        res1 = render_segmented_with_resume(
            jid,
            CLIP_1080P,
            out_mp4,
            store,
            work_dir=work_dir,
            segment_s=2.0,
        )
        assert res1["segments_total"] >= 2
        assert res1["segments_resumed_skipped"] == 0
        assert out_mp4.exists() and out_mp4.stat().st_size > 0

        # Verify output passes QA checks (hash, duration, resolution, audio)
        report = verify_output(CLIP_1080P, out_mp4, src_hash)
        assert report.passed is True, f"verify_output failed: {report.issues}"

        out_info = probe_media(out_mp4)
        if src_info.has_audio:
            assert out_info.has_audio is True
        assert out_info.display_width == src_info.display_width
        assert out_info.display_height == src_info.display_height

        saved_job = store.get_job(jid)
        assert saved_job is not None
        assert saved_job["status"] == "completed"
        assert saved_job["progress"] == 100.0

        # Second call must skip all already-completed segments
        res2 = render_segmented_with_resume(
            jid,
            CLIP_1080P,
            out_mp4,
            store,
            work_dir=work_dir,
            segment_s=2.0,
        )
        assert res2["segments_total"] == res1["segments_total"]
        assert res2["segments_resumed_skipped"] == res2["segments_total"]


class TestEnqueueFolder:
    def test_enqueues_once_and_skips_duplicates_by_hash(self, tmp_path: Path) -> None:
        assert CLIP_LOWLIGHT.exists(), f"Missing fixture: {CLIP_LOWLIGHT}"
        assert CLIP_1080P.exists(), f"Missing fixture: {CLIP_1080P}"

        in_dir = tmp_path / "inbox"
        out_dir = tmp_path / "outbox"
        in_dir.mkdir()
        shutil.copy2(CLIP_LOWLIGHT, in_dir / "a_lowlight.mp4")
        shutil.copy2(CLIP_1080P, in_dir / "b_1080p.mp4")
        # Non-video file must be ignored
        (in_dir / "notes.txt").write_text("not a video", encoding="utf-8")

        found = scan_folder_videos(in_dir)
        assert len(found) == 2

        store = JobStore(tmp_path / "batch.db")
        first = enqueue_folder(in_dir, store, output_dir=out_dir, dedupe_by_hash=True)
        assert first["enqueued"] == 2
        assert first["skipped_duplicates"] == 0
        assert len(first["jobs"]) == 2
        for j in first["jobs"]:
            for eff in j["plan"]["effects"]:
                assert eff["enabled"] is False

        # Second call on same folder skips all duplicates
        second = enqueue_folder(in_dir, store, output_dir=out_dir, dedupe_by_hash=True)
        assert second["enqueued"] == 0
        assert second["skipped_duplicates"] == 2

        # Renamed duplicate copy must also be skipped by SHA-256
        shutil.copy2(CLIP_LOWLIGHT, in_dir / "a_lowlight_copy.mp4")
        third = enqueue_folder(in_dir, store, output_dir=out_dir, dedupe_by_hash=True)
        assert third["enqueued"] == 0
        assert third["skipped_duplicates"] == 3

        # Non-directory must raise
        with pytest.raises(NotADirectoryError):
            scan_folder_videos(tmp_path / "missing_dir")


def test_source_clips_manifest_unchanged() -> None:
    assert MANIFEST_PATH.exists(), f"Missing manifest: {MANIFEST_PATH}"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert len(manifest) > 0
    for path_str, meta in manifest.items():
        fp = Path(path_str)
        assert fp.exists(), f"Source clip missing: {fp}"
        expected_hash = meta["sha256"] if isinstance(meta, dict) else meta
        actual_hash = _sha256(fp)
        assert actual_hash == expected_hash, f"Source clip modified: {fp} expected={expected_hash} actual={actual_hash}"
        if isinstance(meta, dict) and "size_bytes" in meta:
            assert fp.stat().st_size == meta["size_bytes"], f"Source clip size changed: {fp}"
