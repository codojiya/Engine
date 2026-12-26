"""Stage 5 segmented rendering with real overlap context decode/trim, resume, CPU fallback,
concat demuxer join (quote-escaped), and single-stream audio processing + mux.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from engine.jobs.store import JobStore
from engine.media.ffmpeg_io import _choose_video_encoder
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


def _escape_concat_path(path: Path) -> str:
    return path.as_posix().replace("'", "'\\''")


def _run_with_fallback(cmd: List[str], enc: str) -> tuple[str, Optional[str]]:
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode == 0:
        return enc, None
    if enc in ("h264_nvenc", "hevc_nvenc"):
        fb_enc = "libx265" if enc == "hevc_nvenc" else "libx264"
        fb_cmd = cmd.copy()
        idx = fb_cmd.index(enc)
        fb_cmd[idx] = fb_enc
        if "-preset" in fb_cmd:
            fb_cmd[fb_cmd.index("-preset") + 1] = "fast"
        if "-cq" in fb_cmd:
            fb_cmd[fb_cmd.index("-cq")] = "-crf"
        r_fb = subprocess.run(fb_cmd, capture_output=True, text=True, check=False)
        if r_fb.returncode == 0:
            return fb_enc, enc
        raise RuntimeError(f"FFmpeg segment failed ({enc} + {fb_enc} fallback):\n{r_fb.stderr.strip()}")
    raise RuntimeError(f"FFmpeg segment command failed:\n{r.stderr.strip()}")


def render_segmented_with_resume(
    job_id: str,
    src_path: str | Path,
    out_path: str | Path,
    store: JobStore,
    *,
    work_dir: str | Path = r"E:\CreatorEngine\work\segments",
    segment_s: float = 2.0,
    overlap_s: float = 0.25,
    video_encoder: str = "h264_nvenc",
    quality: int = 20,
    vf_chain: Optional[List[str]] = None,
    af_chain: Optional[List[str]] = None,
) -> Dict[str, Any]:
    src = Path(src_path)
    out = Path(out_path)
    if src.resolve() == out.resolve():
        raise ValueError("Refusing to overwrite source video.")

    info = probe_media(src)
    specs = plan_segments(info.duration_s, segment_s=segment_s, overlap_s=overlap_s)
    seg_root = Path(work_dir) / job_id
    seg_root.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)

    enc = _choose_video_encoder(video_encoder)
    existing = {s["segment_index"]: s for s in store.list_segments(job_id)}
    seg_files: List[Path] = []
    resumed_skipped = 0
    encoder_used = enc
    fallback_from: Optional[str] = None

    for spec in specs:
        seg_out = seg_root / f"seg_{spec.index:04d}.mp4"
        prev = existing.get(spec.index)
        if prev and prev["status"] == "completed" and seg_out.exists() and seg_out.stat().st_size > 0:
            seg_files.append(seg_out)
            resumed_skipped += 1
            continue

        # Decode padded context window so temporal filters (e.g. hqdn3d) see real neighbor frames,
        # then trim strictly back to [spec.start_s, spec.end_s].
        dur = max(0.05, spec.end_s - spec.start_s)
        decode_start = max(0.0, spec.start_s - spec.pad_before_s)
        actual_pad_before = spec.start_s - decode_start
        decode_dur = actual_pad_before + dur + spec.pad_after_s

        filters: List[str] = []
        if vf_chain:
            filters.extend([f for f in vf_chain if f])
        if actual_pad_before > 1e-4 or spec.pad_after_s > 1e-4:
            filters.append(f"trim=start={actual_pad_before:.4f}:duration={dur:.4f}")
            filters.append("setpts=PTS-STARTPTS")

        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{decode_start:.4f}",
            "-t", f"{decode_dur:.4f}",
            "-i", str(src),
            "-map", "0:v:0", "-an",
            "-fps_mode", "passthrough",
        ]
        if filters:
            cmd.extend(["-vf", ",".join(filters)])

        cmd.extend(["-c:v", enc])
        if enc in ("h264_nvenc", "hevc_nvenc"):
            cmd.extend(["-preset", "p4", "-cq", str(quality), "-pix_fmt", "yuv420p"])
        else:
            cmd.extend(["-preset", "fast", "-crf", str(quality), "-pix_fmt", "yuv420p"])

        cmd.extend([
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-colorspace", "bt709",
            "-color_range", "tv",
        ])
        if enc in ("h264_nvenc", "libx264"):
            cmd.extend(["-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0"])
        elif enc in ("hevc_nvenc", "libx265"):
            cmd.extend(["-bsf:v", "hevc_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0"])
        cmd.append(str(seg_out))

        attempts = (prev["attempts"] + 1) if prev else 1
        store.upsert_segment(job_id, spec.index, spec.start_s, spec.end_s, "running", str(seg_out), attempts)
        used, fb = _run_with_fallback(cmd, enc)
        encoder_used = used
        if fb:
            fallback_from = fb
        store.upsert_segment(job_id, spec.index, spec.start_s, spec.end_s, "completed", str(seg_out), attempts)
        seg_files.append(seg_out)
        pct = round(((spec.index + 1) / max(1, len(specs))) * 90.0, 1)
        store.update_job(job_id, status="running", stage=f"segment {spec.index + 1}/{len(specs)}", progress=pct)

    # Concat video segments + process/mux original audio as ONE continuous stream
    concat_txt = seg_root / "concat.txt"
    concat_txt.write_text(
        "\n".join(f"file '{_escape_concat_path(p)}'" for p in seg_files) + "\n",
        encoding="utf-8",
    )

    mux_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(concat_txt),
    ]
    if info.has_audio:
        mux_cmd.extend(["-i", str(src), "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy"])
        active_af = [f for f in (af_chain or []) if f]
        if active_af:
            sr = info.audio_sample_rate or 48000
            mux_cmd.extend(["-af", ",".join(active_af), "-ar", str(sr), "-c:a", "aac", "-b:a", "192k"])
        else:
            mux_cmd.extend(["-c:a", "copy"])
    else:
        mux_cmd.extend(["-map", "0:v:0", "-c:v", "copy"])

    if out.suffix.lower() in (".mp4", ".mov", ".m4v"):
        mux_cmd.extend(["-movflags", "+faststart+write_colr"])
    mux_cmd.extend(["-shortest", str(out)])
    r_mux = subprocess.run(mux_cmd, capture_output=True, text=True, check=False)
    if r_mux.returncode != 0:
        raise RuntimeError(f"FFmpeg concat/mux failed:\n{r_mux.stderr.strip()}")

    store.update_job(job_id, status="completed", stage="done", progress=100.0, output_path=str(out.resolve()))
    return {
        "job_id": job_id,
        "segments_total": len(specs),
        "segments_resumed_skipped": resumed_skipped,
        "overlap_s": overlap_s,
        "encoder_used": encoder_used,
        "fallback_from": fallback_from,
        "output": str(out.resolve()),
    }
