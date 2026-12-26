"""FFmpeg decode/encode/transcode with VFR preservation, rotation handling, HDR->SDR, audio passthrough."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List, Optional

from engine.media.probe import MediaInfo, probe_media


def _safe_output_path(src: Path, out: Path) -> None:
    if src.resolve() == out.resolve():
        raise ValueError(f"Refusing to overwrite source video: {src}")


def build_hdr_to_sdr_filter() -> str:
    return (
        "zscale=t=linear:npl=100,format=gbrpf32le,"
        "zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
        "zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
    )


def _audio_args(info: MediaInfo, out_ext: str, passthrough: bool = True) -> List[str]:
    if not info.has_audio:
        return ["-an"]
    if passthrough:
        if out_ext.lower() in (".mp4", ".mov", ".m4v") and info.audio_codec in ("aac", "mp3", "alac", "ac3", "eac3"):
            return ["-c:a", "copy"]
        if out_ext.lower() in (".mkv", ".webm"):
            return ["-c:a", "copy"]
    return ["-c:a", "aac", "-b:a", "192k"]


def _choose_video_encoder(preferred: str = "h264_nvenc") -> str:
    # Check quickly if preferred encoder is supported; fall back to libx264 if NVENC unavailable.
    if preferred in ("libx264", "libx265"):
        return preferred
    r = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=False,
    )
    if preferred in r.stdout:
        return preferred
    return "libx264"


def transcode_passthrough(
    src_path: str | Path,
    out_path: str | Path,
    *,
    video_encoder: str = "h264_nvenc",
    quality: int = 20,
    vf_chain: Optional[List[str]] = None,
    af_chain: Optional[List[str]] = None,
    audio_passthrough: bool = True,
    preserve_vfr: bool = True,
    tonemap_hdr: bool = True,
    extra_video_args: Optional[List[str]] = None,
) -> dict:
    """Transcode src -> out without modifying src. Returns command summary."""
    src = Path(src_path)
    out = Path(out_path)
    _safe_output_path(src, out)
    out.parent.mkdir(parents=True, exist_ok=True)

    info = probe_media(src)
    if not info.has_video:
        raise ValueError(f"Input file has no video stream: {src}")

    filters: List[str] = []
    if tonemap_hdr and info.is_hdr:
        filters.append(build_hdr_to_sdr_filter())
    if vf_chain:
        filters.extend([f for f in vf_chain if f])

    enc = _choose_video_encoder(video_encoder)
    cmd: List[str] = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src)]

    if preserve_vfr:
        cmd.extend(["-fps_mode", "passthrough"])

    # Always strip stale rotate tag after FFmpeg auto-rotates decoded frames
    cmd.extend(["-map", "0:v:0"])
    if info.has_audio:
        cmd.extend(["-map", "0:a:0?"])

    if filters:
        cmd.extend(["-vf", ",".join(filters)])

    cmd.extend(["-c:v", enc])
    if enc in ("h264_nvenc", "hevc_nvenc"):
        cmd.extend(["-preset", "p4", "-cq", str(quality), "-pix_fmt", "yuv420p"])
    else:
        cmd.extend(["-preset", "fast", "-crf", str(quality), "-pix_fmt", "yuv420p"])

    # Tag SDR Rec.709 cleanly (both container colr atom and bitstream VUI metadata)
    if not info.is_hdr or tonemap_hdr:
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

    if extra_video_args:
        cmd.extend(extra_video_args)

    if af_chain and info.has_audio:
        cmd.extend(["-af", ",".join([f for f in af_chain if f]), "-c:a", "aac", "-b:a", "192k"])
    else:
        cmd.extend(_audio_args(info, out.suffix, passthrough=audio_passthrough))

    cmd.extend(["-metadata:s:v:0", "rotate=0"])
    if out.suffix.lower() in (".mp4", ".mov", ".m4v"):
        cmd.extend(["-movflags", "+faststart+write_colr"])
    cmd.append(str(out))

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 and enc in ("h264_nvenc", "hevc_nvenc"):
        # Clean CPU fallback if NVENC fails at runtime
        fallback_enc = "libx265" if enc == "hevc_nvenc" else "libx264"
        fb_cmd = cmd.copy()
        idx = fb_cmd.index(enc)
        fb_cmd[idx] = fallback_enc
        if "-preset" in fb_cmd:
            fb_cmd[fb_cmd.index("-preset") + 1] = "fast"
        if "-cq" in fb_cmd:
            fb_cmd[fb_cmd.index("-cq")] = "-crf"
        proc_fb = subprocess.run(fb_cmd, capture_output=True, text=True, check=False)
        if proc_fb.returncode != 0:
            raise RuntimeError(f"FFmpeg encode failed (NVENC + {fallback_enc} fallback):\n{proc_fb.stderr.strip()}")
        return {"ok": True, "encoder_used": fallback_enc, "fallback_from": enc, "cmd": fb_cmd, "output": str(out)}

    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg encode failed:\n{proc.stderr.strip()}")

    return {"ok": True, "encoder_used": enc, "fallback_from": None, "cmd": cmd, "output": str(out)}
