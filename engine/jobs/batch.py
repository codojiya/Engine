"""Stage 5 folder watcher/scanner & batch queue with SHA-256 deduplication."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Set

from engine.jobs.store import JobStore
from engine.media.hashes import sha256_file
from engine.planner.auto_plan import build_auto_plan

VIDEO_EXTENSIONS: Set[str] = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}


def scan_folder_videos(folder: str | Path) -> List[Path]:
    p = Path(folder)
    if not p.is_dir():
        raise NotADirectoryError(f"Not a directory: {p}")
    return sorted([f for f in p.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS])


def enqueue_folder(
    folder: str | Path,
    store: JobStore,
    output_dir: str | Path = r"E:\CreatorEngine\output",
    *,
    dedupe_by_hash: bool = True,
) -> Dict[str, object]:
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    existing_hashes = {j["source_sha256"] for j in store.list_jobs()} if dedupe_by_hash else set()
    enqueued: List[Dict[str, object]] = []
    skipped: List[str] = []

    for vf in scan_folder_videos(folder):
        h = sha256_file(vf)
        if dedupe_by_hash and h in existing_hashes:
            skipped.append(str(vf))
            continue
        diag = build_auto_plan(vf, auto_enable_visual_effects=False)
        out_path = out_root / f"{vf.stem}_enhanced{vf.suffix}"
        job = store.create_job(str(vf.resolve()), h, str(out_path.resolve()), diag["plan"])
        existing_hashes.add(h)
        enqueued.append(job)

    return {"enqueued": len(enqueued), "skipped_duplicates": len(skipped), "jobs": enqueued}
