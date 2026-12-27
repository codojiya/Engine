"""Creator Engine CLI: analyze, preview, render, batch, resume, env-check, sidecar."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2

from engine.audio.enhance import build_audio_filter_chain
from engine.config.settings import load_settings, reset_settings, update_settings
from engine.effects.basic_video import build_stage2_vf_chain
from engine.effects.cinema_presets import CINEMA_PRESETS
from engine.effects.profiles import ProfileStore
from engine.env_check import run_env_check
from engine.export.presets import EXPORT_PRESETS
from engine.jobs.batch_runner import run_canonical_batch
from engine.jobs.gpu_lock import gpu_lock
from engine.jobs.logger import JobLogger
from engine.jobs.queue_runner import render_segmented_with_resume
from engine.jobs.store import JobStore
from engine.media.ffmpeg_io import transcode_passthrough
from engine.media.hashes import sha256_file
from engine.media.probe import probe_media
from engine.pipeline.modes import MODE_NAMES, PRODUCTION_MODES
from engine.pipeline.profiles import RUNTIME_PROFILES
from engine.planner.auto_plan import build_auto_plan
from engine.planner.plan import EnhancementPlan
from engine.pipeline.runner import PipelineOptions, run_canonical_pipeline
from engine.portable import get_runtime_capabilities
from engine.quality.qa_check import verify_output
from engine.tracking.subject import SubjectTracker, detect_faces, get_detector_status

DEFAULT_OUTPUT_DIR = Path(r"E:\CreatorEngine\output")


def cmd_analyze(file_path: str) -> Dict[str, Any]:
    fp = Path(file_path)
    info = probe_media(fp)
    src_hash = sha256_file(fp)
    plan = EnhancementPlan(
        source_path=str(fp.resolve()),
        source_sha256=src_hash,
        profile="passthrough",
        notes=["Stage 1 baseline plan; all visual effects off by default."],
    )
    return {
        "media": info.to_dict(),
        "source_sha256": src_hash,
        "plan": plan.to_dict(),
    }


def cmd_render(
    file_path: str,
    out_path: str | None = None,
    *,
    encoder: str = "h264_nvenc",
    store: JobStore | None = None,
    job_id: str | None = None,
) -> Dict[str, Any]:
    fp = Path(file_path)
    info = probe_media(fp)
    src_hash = sha256_file(fp)
    out = Path(out_path) if out_path else DEFAULT_OUTPUT_DIR / f"{fp.stem}_enhanced{fp.suffix}"
    if fp.resolve() == out.resolve():
        raise ValueError("Refusing to overwrite source file.")

    js = store or JobStore()
    plan = EnhancementPlan(source_path=str(fp.resolve()), source_sha256=src_hash, profile="passthrough")
    if job_id and js.get_job(job_id):
        job = js.get_job(job_id)
        assert job is not None
    else:
        job = js.create_job(str(fp.resolve()), src_hash, str(out.resolve()), plan.to_dict(), job_id=job_id)
    jid = job["id"]
    logger = JobLogger(jid)
    logger.info("job_start", f"Starting render for {fp.name}", {"encoder": encoder, "output": str(out)})
    js.update_job(jid, status="running", stage="render", progress=10.0, output_path=str(out.resolve()))

    try:
        with gpu_lock():
            result = transcode_passthrough(fp, out, video_encoder=encoder)
        # Re-verify source hash untouched
        after_hash = sha256_file(fp)
        if after_hash != src_hash:
            raise RuntimeError("CRITICAL: Source file hash changed during render!")
        js.update_job(jid, status="completed", stage="done", progress=100.0)
        logger.info("job_done", "Render complete", {"encoder_used": result["encoder_used"]})
        return {
            "job_id": jid,
            "status": "completed",
            "output": str(out.resolve()),
            "encoder_used": result["encoder_used"],
            "fallback_from": result["fallback_from"],
            "source_sha256_unchanged": True,
            "input_media": info.to_dict(),
        }
    except Exception as exc:
        js.update_job(jid, status="failed", stage="error", error_message=str(exc))
        logger.error("job_failed", str(exc))
        raise


def cmd_preview(file_path: str, out_path: str | None = None) -> Dict[str, Any]:
    fp = Path(file_path)
    out = Path(out_path) if out_path else Path(r"E:\CreatorEngine\work") / f"{fp.stem}_preview.mp4"
    return cmd_render(str(fp), str(out), encoder="h264_nvenc")


def cmd_resume(job_id: str, store: JobStore | None = None) -> Dict[str, Any]:
    js = store or JobStore()
    job = js.get_job(job_id)
    if not job:
        raise ValueError(f"Job not found: {job_id}")
    if job["status"] == "completed":
        return {"job_id": job_id, "status": "completed", "message": "Job already completed."}
    return cmd_render(job["source_path"], job["output_path"], store=js, job_id=job_id)


def _sample_vram_mb() -> int | None:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            return int(float(r.stdout.strip().splitlines()[0]))
    except Exception:
        pass
    return None


def _run_face_tracking(src_path: Path, sample_every: int = 3) -> Dict[str, Any]:
    status = get_detector_status()
    if status["face_backend"] == "none_model_required":
        return {"enabled": False, "backend": status["face_backend"], "frames_checked": 0, "detections": 0, "tracks": 0}
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        return {"enabled": False, "backend": status["face_backend"], "error": "Failed to open video"}
    tracker = SubjectTracker()
    checked = 0
    total_dets = 0
    track_ids: set[int] = set()
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx % max(1, sample_every) == 0:
                dets = detect_faces(frame)
                total_dets += len(dets)
                tracks = tracker.update(dets)
                for t in tracks:
                    track_ids.add(t.track_id)
                checked += 1
            idx += 1
    finally:
        cap.release()
    primary = tracker.get_primary_track()
    return {
        "enabled": True,
        "backend": status["face_backend"],
        "frames_checked": checked,
        "total_frames": idx,
        "sample_every": sample_every,
        "detections": total_dets,
        "unique_track_ids": len(track_ids),
        "primary_track_id": primary.track_id if primary else None,
        "primary_bbox": list(primary.bbox) if primary else None,
    }


def cmd_process(
    file_path: str,
    out_path: str | None = None,
    *,
    enable_basic: bool = False,
    encoder: str = "h264_nvenc",
    segment_s: float = 2.0,
    overlap_s: float = 0.25,
    store: JobStore | None = None,
) -> Dict[str, Any]:
    """One command end-to-end: analyze -> plan -> face track -> segmented enhance -> audio mux -> verify."""
    t0 = time.perf_counter()
    peak_vram = _sample_vram_mb() or 0
    stop_vram = threading.Event()

    def _poll() -> None:
        nonlocal peak_vram
        while not stop_vram.is_set():
            v = _sample_vram_mb()
            if v is not None and v > peak_vram:
                peak_vram = v
            time.sleep(0.1)

    vt = threading.Thread(target=_poll, daemon=True)
    vt.start()

    try:
        fp = Path(file_path)
        out = Path(out_path) if out_path else DEFAULT_OUTPUT_DIR / f"{fp.stem}_enhanced{fp.suffix}"
        if fp.resolve() == out.resolve():
            raise ValueError("Refusing to overwrite source video.")

        # 1. Analyze & auto-plan
        diag = build_auto_plan(fp, auto_enable_visual_effects=False)
        src_hash = diag["plan"]["source_sha256"]
        vm = diag["video_metrics"]
        plan_dict = diag["plan"]

        # 2. Build effect chains (OFF by default unless enable_basic=True)
        vf_params: Dict[str, dict] = {}
        af_chain: List[str] = []
        effects_applied: List[str] = []
        if enable_basic:
            # Exposure: gentle lift if dark, subtle neutral balance otherwise
            ev = 0.35 if vm["mean_luma"] < 110.0 else (0.12 if vm["mean_luma"] < 130.0 else 0.05)
            vf_params["exposure"] = {"enabled": True, "strength": 0.6, "ev": ev}
            effects_applied.append(f"exposure(ev={ev},strength=0.6)")

            # White balance: gentle correction using diagnosed gains
            vf_params["white_balance"] = {"enabled": True, "strength": 0.5, "gains_bgr": vm["wb_gains_bgr"]}
            effects_applied.append(f"white_balance(gains={vm['wb_gains_bgr']},strength=0.5)")

            # Highlight recovery if diagnosed (> 2%)
            if vm["highlight_clip_pct"] > 2.0:
                hr_s = round(min(0.7, vm["highlight_clip_pct"] / 18.0), 2)
                vf_params["highlight_recovery"] = {"enabled": True, "strength": hr_s}
                effects_applied.append(f"highlight_recovery(strength={hr_s})")

            # Denoise: gentle floor on clean clips, stronger on noisy clips
            dn_s = round(min(0.7, max(0.2, (vm["noise_sigma"] - 1.5) / 10.0 + 0.2)), 2)
            vf_params["denoise"] = {"enabled": True, "strength": dn_s}
            effects_applied.append(f"denoise(hqdn3d,strength={dn_s})")

            # Sharpen: mild crispness, stronger if soft
            sh_s = round(0.45 if vm["sharpness_laplacian"] < 80.0 else 0.25, 2)
            vf_params["sharpen"] = {"enabled": True, "strength": sh_s}
            effects_applied.append(f"sharpen(unsharp,strength={sh_s})")

            # Audio cleanup (only if clip has audio)
            if diag["media"]["has_audio"]:
                af_chain = build_audio_filter_chain(
                    highpass_enabled=True,
                    highpass_hz=80.0,
                    denoise_enabled=True,
                    denoise_nr_db=10.0,
                    voice_clarity_enabled=True,
                    clarity_strength=0.45,
                    loudness_enabled=True,
                    target_lufs=-16.0,
                    true_peak_db=-1.5,
                )
                effects_applied.append("audio_cleanup(highpass+afftdn+clarity+loudnorm)")

            plan_dict["notes"].append("Basic enhancement effects explicitly enabled for this run.")
            plan_dict["applied_vf_chain"] = build_stage2_vf_chain(vf_params)
            plan_dict["applied_af_chain"] = af_chain

        vf_chain = build_stage2_vf_chain(vf_params)

        # 3. Create job & log
        js = store or JobStore()
        job = js.create_job(str(fp.resolve()), src_hash, str(out.resolve()), plan_dict)
        jid = job["id"]
        logger = JobLogger(jid)
        logger.info("process_start", f"Processing {fp.name}", {"enable_basic": enable_basic, "encoder": encoder})

        # 4. Face tracking (YuNet ONNX when present)
        tracking = _run_face_tracking(fp, sample_every=3)
        if tracking.get("enabled"):
            effects_applied.append(f"face_tracking({tracking['backend']},dets={tracking['detections']},tracks={tracking['unique_track_ids']})")
        logger.info("face_tracking", "Face tracking complete", tracking)

        # 5. Segmented render with real overlap decode/trim + single-stream audio mux
        with gpu_lock():
            seg_res = render_segmented_with_resume(
                jid,
                fp,
                out,
                js,
                segment_s=segment_s,
                overlap_s=overlap_s,
                video_encoder=encoder,
                vf_chain=vf_chain,
                af_chain=af_chain,
            )

        # 6. Verify output & source immutability
        qa_rep = verify_output(fp, out, src_hash)
        if not qa_rep.passed:
            js.update_job(jid, status="flagged", flagged=True, error_message="; ".join(qa_rep.issues))
            logger.error("verify_failed", "; ".join(qa_rep.issues))
        else:
            logger.info("verify_passed", "Output verified", qa_rep.metrics)

        elapsed_s = round(time.perf_counter() - t0, 3)
        report = {
            "job_id": jid,
            "source": str(fp.resolve()),
            "output": str(out.resolve()),
            "status": "completed" if qa_rep.passed else "flagged",
            "elapsed_s": elapsed_s,
            "peak_vram_mb": peak_vram if peak_vram > 0 else None,
            "encoder_used": seg_res["encoder_used"],
            "fallback_from": seg_res["fallback_from"],
            "segments_total": seg_res["segments_total"],
            "overlap_s": seg_res["overlap_s"],
            "effects_applied": effects_applied,
            "vf_chain": vf_chain,
            "af_chain": af_chain,
            "face_tracking": tracking,
            "diagnosis": {
                "video_metrics": vm,
                "audio_metrics": diag["audio_metrics"],
                "quality_assessment": diag["quality_assessment"],
                "recommended_profile": diag["recommended_profile"],
            },
            "verification": qa_rep.to_dict(),
        }
        report_path = out.with_suffix(out.suffix + ".report.json")
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        stop_vram.set()
        vt.join(timeout=1.0)


def cmd_batch(
    folder_path: str,
    *,
    output_dir: str | None = None,
    options: PipelineOptions | None = None,
    store: JobStore | None = None,
    dedupe_by_hash: bool = False,
    cancel_event: threading.Event | None = None,
    on_progress=None,
) -> Dict[str, Any]:
    """Canonical Phase 8 batch execution across all videos in a folder."""
    s = load_settings()
    opts = options or PipelineOptions(
        mode=s.mode,
        backend=s.backend,
        export_preset=s.export_preset,
        encoder=s.encoder,
        nvenc_cq=s.nvenc_cq,
        enable_audio_cleanup=s.enable_audio_cleanup,
        neural_mode=s.neural_mode,
        pad_on_tight_reframe=s.pad_on_tight_reframe,
        framing_preset=s.framing_preset,
        lock_mode=s.lock_mode,
    )
    return run_canonical_batch(
        folder_path,
        output_dir or s.output_dir,
        options=opts,
        store=store,
        dedupe_by_hash=dedupe_by_hash,
        cancel_event=cancel_event,
        on_progress=on_progress,
    )


def _options_from_dict(args: Dict[str, Any]) -> PipelineOptions:
    s = load_settings()
    reframe = args.get("reframe", "source")
    target_aspect = args.get("target_aspect")
    if target_aspect is None:
        if reframe == "9:16":
            target_aspect = 9.0 / 16.0
        elif reframe == "16:9":
            target_aspect = 16.0 / 9.0
    mode = args.get("mode", s.mode)
    # Use project root resolved dynamically relative to this file when preset exists
    default_preset = Path(__file__).resolve().parent.parent / "data" / "presets" / "clean_grade.json"
    return PipelineOptions(
        mode=mode,
        preset_path=args.get("preset", str(default_preset)),
        runtime_profile=args.get("profile", "fast" if mode == "auto_enhance" else "creator"),
        backend=args.get("backend", s.backend),
        export_preset=args.get("export_preset", s.export_preset),
        enable_clean_grade=not bool(args.get("disable_clean_grade", False)),
        enable_restoration=not bool(args.get("disable_restoration", False)),
        enable_deblur=bool(args.get("enable_deblur", False)),
        lighting_preset=args.get("lighting", "none"),
        lighting_strength=float(args.get("lighting_strength", 0.30)),
        cinema_preset=args.get("cinema_preset", "none"),
        seg_backend=args.get("seg_backend", "pphumanseg"),
        seg_stride=int(args.get("seg_stride", 3)),
        enable_depth_blur=bool(args.get("depth_blur", False)),
        subject_lock=bool(args.get("subject_lock", False) or target_aspect is not None),
        lock_mode=args.get("lock_mode", s.lock_mode),
        framing_preset=args.get("framing", s.framing_preset),
        pad_on_tight_reframe=bool(args.get("pad_on_tight_reframe", s.pad_on_tight_reframe)),
        target_aspect=target_aspect,
        match_ref_path=args.get("match_ref"),
        match_intensity=float(args.get("match_intensity", 0.70)),
        neural_mode=args.get("neural", s.neural_mode),
        neural_scope=args.get("neural_scope", "full_frame"),
        neural_strength=args.get("neural_strength"),
        enable_audio_cleanup=not bool(args.get("disable_audio_cleanup", not s.enable_audio_cleanup)),
        exposure_offset=float(args.get("exposure_offset", 0.0)),
        warmth_offset=float(args.get("warmth_offset", 0.0)),
        detail_scale=float(args.get("detail_scale", 1.0)),
        denoise_scale=float(args.get("denoise_scale", 1.0)),
        encoder=args.get("encoder", s.encoder),
        nvenc_cq=args.get("cq"),
        sample_stride=args.get("sample_stride"),
        keep_temp=bool(args.get("keep_temp", False)),
    )


def _generate_thumbnail(fp: Path, thumb_dir: Path, max_width: int = 320) -> Dict[str, Any]:
    """Generate and cache a JPEG thumbnail for any local video file."""
    import hashlib
    thumb_dir.mkdir(parents=True, exist_ok=True)
    st = fp.stat()
    key = hashlib.sha256(f"{fp.resolve()}|{st.st_size}|{int(st.st_mtime)}|{max_width}".encode("utf-8")).hexdigest()[:16]
    out_jpg = thumb_dir / f"{key}.jpg"
    info = probe_media(fp)
    if not out_jpg.exists():
        cap = cv2.VideoCapture(str(fp))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {fp}")
        try:
            total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
            seek_idx = min(total - 1, max(0, int(total * 0.12)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, seek_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"Could not read a frame from: {fp}")
            h, w = frame.shape[:2]
            if w > max_width:
                nh = max(2, int(round(h * max_width / w)))
                frame = cv2.resize(frame, (max_width, nh), interpolation=cv2.INTER_AREA)
            ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if not ok_enc:
                raise RuntimeError("Thumbnail encoding failed")
            out_jpg.write_bytes(buf.tobytes())
        finally:
            cap.release()
    from engine.media.probe import _parse_ratio
    fps_val = _parse_ratio(info.avg_frame_rate) or _parse_ratio(info.r_frame_rate) or 30.0
    return {
        "name": fp.name,
        "path": str(fp.resolve()),
        "size_bytes": st.st_size,
        "modified_ts": int(st.st_mtime),
        "duration_s": round(info.duration_s, 3),
        "width": info.display_width or info.width,
        "height": info.display_height or info.height,
        "fps": round(fps_val, 3),
        "nb_frames": info.nb_frames or 0,
        "video_codec": info.video_codec,
        "color_space": info.color_space or "unknown",
        "has_audio": info.has_audio,
        "audio_sample_rate": info.audio_sample_rate,
        "thumbnail_path": str(out_jpg.resolve()),
    }


def _render_preview_clip(
    src_path: Path,
    args: Dict[str, Any],
    *,
    cancel_event: threading.Event,
    on_progress=None,
) -> Dict[str, Any]:
    """Extract a short 4-second snippet (with audio) and enhance it with actual selected options."""
    import hashlib
    root = Path(__file__).resolve().parent.parent
    preview_dir = root / "tmp" / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    # Keep preview cache small (remove oldest beyond 12 files)
    existing = sorted(preview_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
    for old in existing[:-10]:
        try:
            old.unlink()
        except OSError:
            pass

    info = probe_media(src_path)
    duration_s = float(args.get("duration_s", 4.0))
    duration_s = max(1.0, min(8.0, duration_s))
    start_s = float(args.get("start_s", 0.0))
    if info.duration_s > duration_s:
        start_s = max(0.0, min(info.duration_s - duration_s, start_s))
    else:
        start_s = 0.0
        duration_s = max(0.5, info.duration_s)

    key_payload = json.dumps({"p": str(src_path.resolve()), "s": round(start_s, 2), "d": round(duration_s, 2), "a": {k: v for k, v in args.items() if k not in ("id", "file")}}, sort_keys=True)
    tag = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:12]
    src_slice = preview_dir / f"src_{tag}.mp4"
    enh_slice = preview_dir / f"enh_{tag}.mp4"

    # Trim with FFmpeg (stream copy video when possible for speed, else fast re-encode)
    if on_progress:
        on_progress({"stage": "preparing_preview", "progress": 5.0})
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start_s:.3f}",
        "-i", str(src_path),
        "-t", f"{duration_s:.3f}",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart",
        str(src_slice),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    if res.returncode != 0 or not src_slice.exists():
        raise RuntimeError(f"Failed to prepare preview clip: {res.stderr.strip() or 'ffmpeg error'}")

    if cancel_event.is_set():
        return {"status": "cancelled"}

    opts = _options_from_dict(args)
    rep = run_canonical_pipeline(
        src_slice,
        enh_slice,
        opts,
        cancel_event=cancel_event,
        on_progress=on_progress,
    )
    return {
        "status": rep.get("status", "completed"),
        "source_clip_path": str(src_slice.resolve()),
        "enhanced_clip_path": str(enh_slice.resolve()),
        "start_s": round(start_s, 3),
        "duration_s": round(duration_s, 3),
        "processing_fps": rep.get("processing_fps"),
        "encoder_used": rep.get("encoder_used"),
        "timings_s": rep.get("timings_s"),
    }


def _collect_diagnostics(store: JobStore) -> Dict[str, Any]:
    root = Path(__file__).resolve().parent.parent
    log_dir = root / "data" / "logs"
    recent_logs: List[Dict[str, Any]] = []
    if log_dir.is_dir():
        files = sorted(log_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:5]
        for lf in files:
            lines = [ln for ln in lf.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            for ln in lines[-20:]:
                try:
                    recent_logs.append(json.loads(ln))
                except json.JSONDecodeError:
                    recent_logs.append({"level": "RAW", "message": ln, "job_id": lf.stem})
    recent_logs.sort(key=lambda x: str(x.get("ts", "")), reverse=True)
    return {
        "root": str(root),
        "log_dir": str(log_dir),
        "settings_path": str(root / "data" / "settings.json"),
        "total_jobs": len(store.list_jobs()),
        "recent_logs": recent_logs[:40],
        "capabilities": get_runtime_capabilities(),
    }


def run_sidecar() -> int:
    """Concurrent, cancellable IPC v2 JSON Lines loop over stdin/stdout."""
    root = Path(__file__).resolve().parent.parent
    thumb_dir = root / "tmp" / "thumbs"
    video_exts = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}
    store = JobStore()
    active_cancels: Dict[str, threading.Event] = {}
    active_lock = threading.Lock()
    active_state: Dict[str, Any] = {"running": False, "cancel": None, "job_id": None}
    write_lock = threading.Lock()

    def _emit(payload: Dict[str, Any]) -> None:
        with write_lock:
            sys.stdout.write(json.dumps(payload) + "\n")
            sys.stdout.flush()

    def _emit_err(req_id: Any, code: str, message: str) -> None:
        _emit({"id": req_id, "type": "result", "ok": False, "code": code, "error": message})

    def _scan_dir(d: Path, recursive: bool = False) -> List[Dict[str, Any]]:
        if not d.is_dir():
            return []
        it = d.rglob("*") if recursive else d.iterdir()
        items: List[Dict[str, Any]] = []
        for p in sorted(it):
            if p.is_file() and p.suffix.lower() in video_exts:
                try:
                    st = p.stat()
                    items.append({
                        "name": p.name,
                        "path": str(p.resolve()),
                        "size_bytes": st.st_size,
                        "modified_ts": int(st.st_mtime),
                    })
                except OSError:
                    continue
        return items

    def _spawn_gpu_job(req_id: Any, cmd: str, args: Dict[str, Any]) -> None:
        with active_lock:
            if active_state["running"]:
                _emit_err(req_id, "GPU_BUSY", "Another video is currently processing. Wait for it to finish or cancel it first.")
                return
            cancel_ev = threading.Event()
            key_id = str(args.get("job_id") or args.get("batch_id") or req_id)
            active_state["running"] = True
            active_state["cancel"] = cancel_ev
            active_state["job_id"] = key_id
            active_cancels[key_id] = cancel_ev

        def _worker() -> None:
            def _progress_cb(evt: Dict[str, Any]) -> None:
                # Also map internal job_id generated inside runner so cancel-by-id works immediately
                if evt.get("job_id"):
                    active_cancels[str(evt["job_id"])] = cancel_ev
                _emit({"id": req_id, "type": "progress", **evt})

            try:
                if cmd == "process":
                    opts = _options_from_dict(args)
                    out_p = args.get("out") or str(Path(load_settings().output_dir) / f"{Path(args['file']).stem}_enhanced{Path(args['file']).suffix}")
                    data = run_canonical_pipeline(args["file"], out_p, opts, store=store, cancel_event=cancel_ev, on_progress=_progress_cb)
                elif cmd == "batch":
                    opts = _options_from_dict(args)
                    sources = args.get("files") if args.get("files") else args["folder"]
                    data = run_canonical_batch(
                        sources,
                        args.get("out_dir") or load_settings().output_dir,
                        options=opts,
                        store=store,
                        dedupe_by_hash=bool(args.get("dedupe_by_hash", False)),
                        cancel_event=cancel_ev,
                        on_progress=_progress_cb,
                        suffix_tag=str(args.get("suffix_tag", "_enhanced")),
                    )
                elif cmd == "preview_clip":
                    data = _render_preview_clip(Path(args["file"]), args, cancel_event=cancel_ev, on_progress=_progress_cb)
                elif cmd == "render":
                    data = cmd_render(args["file"], args.get("out"), store=store)
                elif cmd == "preview":
                    data = cmd_preview(args["file"], args.get("out"))
                elif cmd == "resume":
                    data = cmd_resume(args["job_id"], store=store)
                else:
                    raise ValueError(f"Unsupported background command: {cmd}")
                _emit({"id": req_id, "type": "result", "ok": True, "data": data})
            except FileNotFoundError as exc:
                _emit_err(req_id, "NOT_FOUND", str(exc))
            except (KeyError, ValueError) as exc:
                _emit_err(req_id, "INVALID_ARGS", str(exc))
            except Exception as exc:
                _emit_err(req_id, "ERROR", str(exc))
            finally:
                with active_lock:
                    active_state["running"] = False
                    active_state["cancel"] = None
                    active_state["job_id"] = None
                    # Clean up entries pointing to this cancel event
                    stale = [k for k, v in active_cancels.items() if v is cancel_ev]
                    for k in stale:
                        active_cancels.pop(k, None)

        threading.Thread(target=_worker, daemon=True).start()

    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        req_id = None
        try:
            req = json.loads(raw)
            req_id = req.get("id")
            cmd = req.get("cmd")
            args = req.get("args") or {}

            # Heavy GPU jobs run on a dedicated worker thread so stdin stays responsive!
            if cmd in ("process", "batch", "preview_clip", "render", "preview", "resume"):
                _spawn_gpu_job(req_id, cmd, args)
                continue

            if cmd == "ping":
                data: Any = {"status": "pong", "schema_version": 2, "busy": bool(active_state["running"])}
            elif cmd == "capabilities":
                data = get_runtime_capabilities()
            elif cmd == "env_info":
                data = run_env_check()
            elif cmd == "diagnostics":
                data = _collect_diagnostics(store)
            elif cmd == "settings_get":
                data = load_settings().to_dict()
            elif cmd == "settings_set":
                data = update_settings(args.get("patch", args)).to_dict()
            elif cmd == "settings_reset":
                data = reset_settings().to_dict()
            elif cmd == "modes_list":
                data = {"modes": [m.to_dict() for m in PRODUCTION_MODES.values()]}
            elif cmd == "presets_list":
                data = {"cinema_presets": list(CINEMA_PRESETS.keys()), "runtime_profiles": [p.to_dict() for p in RUNTIME_PROFILES.values()]}
            elif cmd == "export_presets_list":
                data = {"export_presets": [p.to_dict() for p in EXPORT_PRESETS.values()]}
            elif cmd == "analyze":
                data = cmd_analyze(args["file"])
            elif cmd == "media_list":
                data = {
                    "input": _scan_dir(Path(args.get("input_dir", str(root / "input")))),
                    "output": _scan_dir(Path(args.get("output_dir", load_settings().output_dir))),
                }
            elif cmd == "scan_folder":
                folder = Path(args["folder"])
                if not folder.is_dir():
                    raise FileNotFoundError(f"Folder not found: {folder}")
                data = {"folder": str(folder.resolve()), "files": _scan_dir(folder, recursive=bool(args.get("recursive", False)))}
            elif cmd == "thumbnail":
                fp = Path(args["file"])
                if not fp.exists():
                    raise FileNotFoundError(f"Video not found: {fp}")
                data = _generate_thumbnail(fp, thumb_dir, max_width=int(args.get("max_width", 320)))
            elif cmd == "probe_files":
                probed: List[Dict[str, Any]] = []
                errors: List[Dict[str, str]] = []
                for p_str in args.get("files", []):
                    fp = Path(str(p_str))
                    if not fp.exists() or not fp.is_file():
                        errors.append({"path": str(p_str), "error": "File not found."})
                        continue
                    try:
                        probed.append(_generate_thumbnail(fp, thumb_dir, max_width=int(args.get("max_width", 320))))
                    except Exception as exc:
                        errors.append({"path": str(fp), "error": str(exc)})
                data = {"files": probed, "errors": errors}
            elif cmd == "frame_preview":
                import base64
                fp = Path(args["file"])
                if not fp.exists():
                    raise FileNotFoundError(f"Video not found: {fp}")
                max_w = int(args.get("max_width", 960))
                cap = cv2.VideoCapture(str(fp))
                if not cap.isOpened():
                    raise RuntimeError(f"Failed to open video: {fp}")
                try:
                    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
                    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                    idx = max(0, min(total - 1, int(args.get("frame_index", total // 2))))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, frame = cap.read()
                finally:
                    cap.release()
                if not ok or frame is None:
                    raise RuntimeError(f"Failed to decode frame {idx} from {fp}")
                h, w = frame.shape[:2]
                if w > max_w:
                    nh = max(2, int(round(h * max_w / w)))
                    frame = cv2.resize(frame, (max_w, nh), interpolation=cv2.INTER_AREA)
                ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if not ok_enc:
                    raise RuntimeError("JPEG encode failed")
                data = {
                    "file": str(fp.resolve()),
                    "frame_index": idx,
                    "total_frames": total,
                    "fps": round(fps, 3),
                    "width": w,
                    "height": h,
                    "data_url": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii"),
                }
            elif cmd == "jobs_list":
                data = {"jobs": store.list_jobs(status=args.get("status"))}
            elif cmd == "job_status":
                job = store.get_job(args["job_id"])
                if not job:
                    _emit_err(req_id, "NOT_FOUND", f"Job not found: {args['job_id']}")
                    continue
                data = {"job": job}
            elif cmd == "job_cancel":
                jid = str(args.get("job_id") or "")
                signalled = False
                with active_lock:
                    if jid and jid in active_cancels:
                        active_cancels[jid].set()
                        signalled = True
                    elif active_state["cancel"] is not None:
                        active_state["cancel"].set()
                        signalled = True
                job = store.update_job(jid, status="cancelled", stage="cancelled") if (jid and store.get_job(jid)) else None
                data = {"job": job, "signalled": signalled}
            elif cmd == "profiles_list":
                ps = ProfileStore()
                data = {"profiles": [p.to_dict() for p in ps.list_profiles()]}
            else:
                _emit_err(req_id, "UNKNOWN_CMD", f"Unknown command: {cmd}")
                continue
            _emit({"id": req_id, "type": "result", "ok": True, "data": data})
        except FileNotFoundError as exc:
            _emit_err(req_id, "NOT_FOUND", str(exc))
        except (KeyError, ValueError) as exc:
            _emit_err(req_id, "INVALID_ARGS", str(exc))
        except Exception as exc:
            _emit_err(req_id, "ERROR", str(exc))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="engine", description="Creator Engine CLI")
    sub = p.add_subparsers(dest="command", required=True)

    pa = sub.add_parser("analyze", help="Inspect media and build baseline plan")
    pa.add_argument("file")

    pp = sub.add_parser("preview", help="Render preview copy")
    pp.add_argument("file")
    pp.add_argument("-o", "--out", default=None)

    pr = sub.add_parser("render", help="Render enhanced copy")
    pr.add_argument("file")
    pr.add_argument("-o", "--out", default=None)
    pr.add_argument("--encoder", default="h264_nvenc")

    pproc = sub.add_parser("process", help="Canonical Phase 8 streaming pipeline (VFR-safe, zero-PNG)")
    pproc.add_argument("file")
    pproc.add_argument("-o", "--out", default=None)
    pproc.add_argument("--mode", default=None, choices=list(MODE_NAMES), help="auto_enhance (default fast), creator, cinematic, or custom")
    pproc.add_argument("--preset", default=r"E:\CreatorEngine\data\presets\clean_grade.json")
    pproc.add_argument("--profile", default="fast", choices=["fast", "creator", "studio"])
    pproc.add_argument("--backend", default="auto", choices=["auto", "native_cpp", "cpu_python"])
    pproc.add_argument("--export-preset", default="default_h264", choices=sorted(EXPORT_PRESETS.keys()))
    pproc.add_argument("--match-ref", default=None, help="Reference image for Creator Match grading")
    pproc.add_argument("--match-intensity", type=float, default=0.70)
    pproc.add_argument("--neural", default="off", choices=["off", "auto", "dncnn", "scunet"], help="Optional non-generative ONNX restoration")
    pproc.add_argument("--neural-scope", default="full_frame", choices=["full_frame", "face_roi"])
    pproc.add_argument("--neural-strength", type=float, default=None)
    pproc.add_argument("--enable-basic", action="store_true", help="Alias keeping Clean Grade + restoration + audio enabled")
    pproc.add_argument("--disable-clean-grade", action="store_true")
    pproc.add_argument("--disable-restoration", action="store_true")
    pproc.add_argument("--disable-audio-cleanup", action="store_true")
    pproc.add_argument("--enable-deblur", action="store_true", help="Confidence-gated motion deblur")
    pproc.add_argument("--lighting", default="none", choices=["none", "window", "soft_studio", "directional_fill", "balanced_ambient"])
    pproc.add_argument("--lighting-strength", type=float, default=0.30)
    pproc.add_argument(
        "--cinema-preset",
        default="none",
        choices=["none", "natural_creator", "natural_daylight", "clean_tech", "clean_studio", "soft_cinema", "premium_podcast", "neutral_documentary", "auto_creator_match"],
        help="Adaptive Phase 7 Virtual Cinematographer preset (recommended: natural_creator)",
    )
    pproc.add_argument("--seg-backend", default="pphumanseg", choices=["auto", "pphumanseg", "modnet"])
    pproc.add_argument("--seg-stride", type=int, default=3)
    pproc.add_argument("--depth-blur", action="store_true", help="Enable MiDaS-Small depth-guided subtle background blur")
    pproc.add_argument("--subject-lock", action="store_true", help="Enable smooth subject follow + stabilization")
    pproc.add_argument("--lock-mode", default="cinematic_follow", choices=["face_lock", "body_lock", "cinematic_follow"])
    pproc.add_argument("--framing", default="chest_up", choices=["medium_close_up", "chest_up", "full_body"])
    pproc.add_argument("--pad-vertical", action="store_true", help="Optional blurred-background padding for tight 9:16 reframes (off by default)")
    pproc.add_argument("--reframe", default="source", choices=["source", "9:16", "16:9"])
    pproc.add_argument("--sample-stride", type=int, default=None)
    pproc.add_argument("--encoder", default="h264_nvenc")
    pproc.add_argument("--cq", type=int, default=None)
    pproc.add_argument("--keep-temp", action="store_true")

    pb = sub.add_parser("batch", help="Process all videos in folder using canonical pipeline")
    pb.add_argument("folder")
    pb.add_argument("-o", "--out-dir", default=None)
    pb.add_argument("--mode", default="auto_enhance", choices=list(MODE_NAMES))
    pb.add_argument("--export-preset", default="default_h264", choices=sorted(EXPORT_PRESETS.keys()))
    pb.add_argument("--dedupe", action="store_true", help="Skip already-completed videos by SHA-256")

    ps = sub.add_parser("settings", help="View, update, or reset persistent engine settings")
    ps.add_argument("action", choices=["get", "set", "reset"], nargs="?", default="get")
    ps.add_argument("key", nargs="?", default=None)
    ps.add_argument("value", nargs="?", default=None)

    sub.add_parser("modes", help="List the four production processing modes")
    sub.add_parser("capabilities", help="Inspect portable CPU/GPU/DirectML/NVENC/model capabilities")

    pres = sub.add_parser("resume", help="Resume a job by ID")
    pres.add_argument("job_id")

    sub.add_parser("env-check", help="Run environment check")
    sub.add_parser("sidecar", help="Run IPC v2 JSON Lines sidecar loop")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "analyze":
        print(json.dumps(cmd_analyze(args.file), indent=2))
    elif args.command == "preview":
        print(json.dumps(cmd_preview(args.file, args.out), indent=2))
    elif args.command == "render":
        print(json.dumps(cmd_render(args.file, args.out, encoder=args.encoder), indent=2))
    elif args.command == "process":
        target_aspect = None
        if args.reframe == "9:16":
            target_aspect = 9.0 / 16.0
        elif args.reframe == "16:9":
            target_aspect = 16.0 / 9.0
        fp = Path(args.file)
        out = args.out or str(DEFAULT_OUTPUT_DIR / f"{fp.stem}_p2.mp4")
        opts = PipelineOptions(
            mode=args.mode,
            preset_path=args.preset,
            runtime_profile=args.profile,
            backend=args.backend,
            export_preset=args.export_preset,
            enable_clean_grade=not args.disable_clean_grade,
            enable_restoration=not args.disable_restoration,
            enable_deblur=args.enable_deblur,
            lighting_preset=args.lighting,
            lighting_strength=args.lighting_strength,
            cinema_preset=args.cinema_preset,
            seg_backend=args.seg_backend,
            seg_stride=args.seg_stride,
            enable_depth_blur=args.depth_blur,
            subject_lock=(args.subject_lock or target_aspect is not None),
            lock_mode=args.lock_mode,
            framing_preset=args.framing,
            pad_on_tight_reframe=args.pad_vertical,
            target_aspect=target_aspect,
            match_ref_path=args.match_ref,
            match_intensity=args.match_intensity,
            neural_mode=args.neural,
            neural_scope=args.neural_scope,
            neural_strength=args.neural_strength,
            enable_audio_cleanup=not args.disable_audio_cleanup,
            encoder=args.encoder,
            nvenc_cq=args.cq,
            sample_stride=args.sample_stride,
            keep_temp=args.keep_temp,
        )
        rep = run_canonical_pipeline(fp, out, opts)
        print(json.dumps(rep, indent=2))
    elif args.command == "batch":
        s = load_settings()
        b_opts = PipelineOptions(mode=args.mode, export_preset=args.export_preset, backend=s.backend)
        print(json.dumps(cmd_batch(args.folder, output_dir=args.out_dir, options=b_opts, dedupe_by_hash=args.dedupe), indent=2))
    elif args.command == "settings":
        if args.action == "get":
            print(json.dumps(load_settings().to_dict(), indent=2))
        elif args.action == "reset":
            print(json.dumps(reset_settings().to_dict(), indent=2))
        elif args.action == "set":
            if not args.key or args.value is None:
                raise SystemExit("Usage: engine settings set <key> <value>")
            val: Any = args.value
            if val.lower() in ("true", "false"):
                val = val.lower() == "true"
            elif val.isdigit():
                val = int(val)
            print(json.dumps(update_settings({args.key: val}).to_dict(), indent=2))
    elif args.command == "modes":
        print(json.dumps([m.to_dict() for m in PRODUCTION_MODES.values()], indent=2))
    elif args.command == "capabilities":
        print(json.dumps(get_runtime_capabilities(), indent=2))
    elif args.command == "resume":
        print(json.dumps(cmd_resume(args.job_id), indent=2))
    elif args.command == "env-check":
        print(json.dumps(run_env_check(), indent=2))
    elif args.command == "sidecar":
        return run_sidecar()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
