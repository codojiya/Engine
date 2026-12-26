"""Phase 8 Canonical Batch Runner.

Runs `run_canonical_pipeline` consistently across a folder or explicit file list with:
- Shared JobStore tracking
- Thread-safe cancellation via `threading.Event`
- Structured per-clip & overall progress callbacks
- Optional SHA-256 deduplication
- Export presets (encoder, CQ, vertical/horizontal reframe)
"""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from engine.export.presets import get_export_preset
from engine.jobs.batch import scan_folder_videos
from engine.jobs.store import JobStore
from engine.media.hashes import sha256_file
from engine.pipeline.runner import PipelineOptions, run_canonical_pipeline


def run_canonical_batch(
    sources: str | Path | Sequence[str | Path],
    output_dir: str | Path = r"E:\CreatorEngine\output",
    *,
    options: Optional[PipelineOptions] = None,
    store: Optional[JobStore] = None,
    dedupe_by_hash: bool = False,
    cancel_event: Optional[threading.Event] = None,
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    suffix_tag: str = "_enhanced",
) -> Dict[str, Any]:
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    base_opts = options or PipelineOptions()
    js = store or JobStore()

    if isinstance(sources, (str, Path)):
        p = Path(sources)
        files = scan_folder_videos(p) if p.is_dir() else [p]
    else:
        files = [Path(x) for x in sources]

    seen_hashes = {j["source_sha256"] for j in js.list_jobs() if j["status"] == "completed"} if dedupe_by_hash else set()
    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    completed = 0
    failed = 0
    cancelled = 0
    skipped = 0
    total_frames_out = 0
    total_proc_s = 0.0
    peak_vram_mb = 0.0

    # Resolve export preset once for output suffix/aspect
    exp = get_export_preset(base_opts.export_preset) if base_opts.export_preset else None
    n_files = len(files)

    for idx, src in enumerate(files):
        if cancel_event is not None and cancel_event.is_set():
            cancelled += (n_files - idx)
            break

        if not src.exists():
            failed += 1
            results.append({"source": str(src), "status": "failed", "error": "Source file not found."})
            continue

        if dedupe_by_hash:
            h = sha256_file(src)
            if h in seen_hashes:
                skipped += 1
                results.append({"source": str(src), "status": "skipped_duplicate", "sha256": h})
                continue

        out_path = out_root / f"{src.stem}{suffix_tag}{src.suffix}"
        if src.resolve() == out_path.resolve():
            out_path = out_root / f"{src.stem}{suffix_tag}_copy{src.suffix}"

        # Per-clip progress wrapper maps clip [0..100] -> batch [0..100]
        def _clip_prog(evt: Dict[str, Any], _i: int = idx, _name: str = src.name) -> None:
            if on_progress is None:
                return
            clip_p = float(evt.get("progress", 0.0))
            batch_p = ((_i + clip_p / 100.0) / max(1, n_files)) * 100.0
            on_progress({
                **evt,
                "batch_index": _i + 1,
                "batch_total": n_files,
                "batch_file": _name,
                "batch_progress": round(batch_p, 1),
            })

        clip_opts = replace(base_opts)
        try:
            rep = run_canonical_pipeline(
                src,
                out_path,
                clip_opts,
                store=js,
                cancel_event=cancel_event,
                on_progress=_clip_prog,
            )
            results.append(rep)
            if rep["status"] == "cancelled":
                cancelled += 1
                cancelled += (n_files - idx - 1)
                break
            elif rep["status"] == "completed":
                completed += 1
                total_frames_out += int(rep["frames_output"])
                total_proc_s += float(rep["timings_s"]["stream_process_encode"])
                peak_vram_mb = max(peak_vram_mb, float(rep["peak_vram_mb"]))
                if dedupe_by_hash:
                    seen_hashes.add(rep["analysis"]["source_sha256"])
            else:
                failed += 1
        except Exception as exc:
            failed += 1
            results.append({"source": str(src), "status": "failed", "error": str(exc)})

    elapsed_s = time.perf_counter() - t0
    sustained_fps = round(total_frames_out / max(total_proc_s, 1e-4), 2) if total_frames_out else 0.0
    status = "cancelled" if cancelled > 0 and completed == 0 else ("completed" if failed == 0 and cancelled == 0 else ("partial" if completed > 0 else "failed"))
    return {
        "status": status,
        "output_dir": str(out_root.resolve()),
        "export_preset": exp.name if exp else "default_h264",
        "total_files": n_files,
        "completed": completed,
        "failed": failed,
        "cancelled": cancelled,
        "skipped_duplicates": skipped,
        "total_frames_output": total_frames_out,
        "total_process_encode_s": round(total_proc_s, 3),
        "total_elapsed_s": round(elapsed_s, 3),
        "sustained_processing_fps": sustained_fps,
        "peak_vram_mb": round(peak_vram_mb, 1),
        "jobs": results,
    }
