"""Creator Engine CLI: analyze, preview, render, batch, resume, env-check, sidecar."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

from engine.env_check import run_env_check
from engine.effects.profiles import ProfileStore
from engine.jobs.gpu_lock import gpu_lock
from engine.jobs.logger import JobLogger
from engine.jobs.store import JobStore
from engine.media.ffmpeg_io import transcode_passthrough
from engine.media.hashes import sha256_file
from engine.media.probe import probe_media
from engine.planner.plan import EnhancementPlan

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


def cmd_batch(folder_path: str) -> Dict[str, Any]:
    folder = Path(folder_path)
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")
    exts = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}
    files = sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts])
    results = []
    for f in files:
        results.append(cmd_render(str(f)))
    return {"folder": str(folder.resolve()), "count": len(results), "jobs": results}


def run_sidecar() -> int:
    """JSON Lines loop over stdin/stdout per docs/IPC_SCHEMA.md."""
    store = JobStore()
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
            if cmd == "ping":
                data: Any = {"status": "pong"}
            elif cmd == "env_info":
                data = run_env_check()
            elif cmd == "analyze":
                data = cmd_analyze(args["file"])
            elif cmd == "render":
                data = cmd_render(args["file"], args.get("out"), store=store)
            elif cmd == "preview":
                data = cmd_preview(args["file"], args.get("out"))
            elif cmd == "batch":
                data = cmd_batch(args["folder"])
            elif cmd == "resume":
                data = cmd_resume(args["job_id"], store=store)
            elif cmd == "jobs_list":
                data = {"jobs": store.list_jobs()}
            elif cmd == "job_cancel":
                job = store.update_job(args["job_id"], status="cancelled", stage="cancelled")
                data = {"job": job}
            elif cmd == "profiles_list":
                ps = ProfileStore()
                data = {"profiles": [p.to_dict() for p in ps.list_profiles()]}
            else:
                raise ValueError(f"Unknown command: {cmd}")
            sys.stdout.write(json.dumps({"id": req_id, "type": "result", "ok": True, "data": data}) + "\n")
            sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(json.dumps({"id": req_id, "type": "result", "ok": False, "error": str(exc), "code": "ERROR"}) + "\n")
            sys.stdout.flush()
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

    pb = sub.add_parser("batch", help="Process all videos in folder")
    pb.add_argument("folder")

    pres = sub.add_parser("resume", help="Resume a job by ID")
    pres.add_argument("job_id")

    sub.add_parser("env-check", help="Run environment check")
    sub.add_parser("sidecar", help="Run JSON Lines IPC sidecar loop")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "analyze":
        print(json.dumps(cmd_analyze(args.file), indent=2))
    elif args.command == "preview":
        print(json.dumps(cmd_preview(args.file, args.out), indent=2))
    elif args.command == "render":
        print(json.dumps(cmd_render(args.file, args.out, encoder=args.encoder), indent=2))
    elif args.command == "batch":
        print(json.dumps(cmd_batch(args.folder), indent=2))
    elif args.command == "resume":
        print(json.dumps(cmd_resume(args.job_id), indent=2))
    elif args.command == "env-check":
        print(json.dumps(run_env_check(), indent=2))
    elif args.command == "sidecar":
        return run_sidecar()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
