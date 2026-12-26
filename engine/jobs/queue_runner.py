"""Stage 5 segmented rendering with overlapping context metadata, resume, concat, and single-stream audio mux."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any

from engine.jobs.store import JobStore
from engine.media.probe import probe_media


@dataclass
class SegmentSpec:
    index: int
    start_s: float
    end_s: float
    pad_before_s: float
    pad_after_s: float


def plan_segments(duration_s: float, segment_s: float = 2.0, overlap_s: float = 0.25) -> List[SegmentSpec]:
    if duration_s <= 0:
        return []
    seg = max(0.5, float(segment_s))
    ov = max(0.0, min(overlap_s, seg * 0.25))
    specs: List[SegmentSpec] = []
    idx = 0
    t = 0.0
    while t < duration_s - 1e-4:
        end = min(duration_s, t + seg)
        specs.append(SegmentSpec(
            index=idx,
            start_s=round(t, 4),
            end_s=round(end, 4),
            pad_before_s=round(min(t, ov), 4),
            pad_after_s=round(min(duration_s - end, ov), 4),
        ))
        t = end
        idx += 1
    return specs


def _run(cmd: List[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"FFmpeg segment command failed:\n{r.stderr.strip()}")


def render_segmented_with_resume(
    job_id: str,
    src_path: str | Path,
    out_path: str | Path,
    store: JobStore,
    *,
    work_dir: str | Path = r"E:\CreatorEngine\work\segments",
    segment_s: float = 2.0,
    video_encoder: str = "h264_nvenc",
    quality: int = 20,
) -> Dict[str, Any]:
    src = Path(src_path)
    out = Path(out_path)
    if src.resolve() == out.resolve():
        raise ValueError("Refusing to overwrite source video.")

    info = probe_media(src)
    specs = plan_segments(info.duration_s, segment_s=segment_s)
    seg_root = Path(work_dir) / job_id
    seg_root.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)

    existing = {s["segment_index"]: s for s in store.list_segments(job_id)}
    seg_files: List[Path] = []
    resumed_skipped = 0

    for spec in specs:
        seg_out = seg_root / f"seg_{spec.index:04d}.mp4"
        prev = existing.get(spec.index)
        if prev and prev["status"] == "completed" and seg_out.exists() and seg_out.stat().st_size > 0:
            seg_files.append(seg_out)
            resumed_skipped += 1
            continue

        dur = max(0.05, spec.end_s - spec.start_s)
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{spec.start_s:.4f}",
            "-t", f"{dur:.4f}",
            "-i", str(src),
            "-map", "0:v:0", "-an",
            "-c:v", video_encoder,
        ]
        if video_encoder in ("h264_nvenc", "hevc_nvenc"):
            cmd.extend(["-preset", "p4", "-cq", str(quality), "-pix_fmt", "yuv420p"])
        else:
            cmd.extend(["-preset", "fast", "-crf", str(quality), "-pix_fmt", "yuv420p"])
        cmd.extend(["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", str(seg_out)])

        attempts = (prev["attempts"] + 1) if prev else 1
        store.upsert_segment(job_id, spec.index, spec.start_s, spec.end_s, "running", str(seg_out), attempts)
        _run(cmd)
        store.upsert_segment(job_id, spec.index, spec.start_s, spec.end_s, "completed", str(seg_out), attempts)
        seg_files.append(seg_out)
        pct = round(((spec.index + 1) / max(1, len(specs))) * 90.0, 1)
        store.update_job(job_id, status="running", stage=f"segment {spec.index + 1}/{len(specs)}", progress=pct)

    # Concat video segments + mux original audio as one continuous stream
    concat_txt = seg_root / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in seg_files) + "\n", encoding="utf-8")

    mux_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(concat_txt),
    ]
    if info.has_audio:
        mux_cmd.extend(["-i", str(src), "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "copy"])
    else:
        mux_cmd.extend(["-map", "0:v:0", "-c:v", "copy"])
    mux_cmd.extend(["-shortest", "-movflags", "+faststart", str(out)])
    _run(mux_cmd)

    store.update_job(job_id, status="completed", stage="done", progress=100.0, output_path=str(out.resolve()))
    return {
        "job_id": job_id,
        "segments_total": len(specs),
        "segments_resumed_skipped": resumed_skipped,
        "output": str(out.resolve()),
    }
