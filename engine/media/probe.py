"""ffprobe wrapper for video/audio metadata, VFR, rotation, and HDR detection."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class MediaInfo:
    path: str
    format_name: str
    duration_s: float
    size_bytes: int
    has_video: bool
    has_audio: bool
    video_codec: Optional[str] = None
    width: int = 0
    height: int = 0
    rotation: int = 0
    display_width: int = 0
    display_height: int = 0
    r_frame_rate: Optional[str] = None
    avg_frame_rate: Optional[str] = None
    is_vfr: bool = False
    pix_fmt: Optional[str] = None
    color_space: Optional[str] = None
    color_transfer: Optional[str] = None
    color_primaries: Optional[str] = None
    is_hdr: bool = False
    nb_frames: Optional[int] = None
    audio_codec: Optional[str] = None
    audio_sample_rate: Optional[int] = None
    audio_channels: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _parse_ratio(val: Optional[str]) -> Optional[float]:
    if not val or val in ("0/0", "N/A"):
        return None
    if "/" in val:
        a, b = val.split("/", 1)
        try:
            bf = float(b)
            return float(a) / bf if bf != 0 else None
        except ValueError:
            return None
    try:
        return float(val)
    except ValueError:
        return None


def _extract_rotation(vstream: Dict[str, Any]) -> int:
    tags = vstream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(float(tags["rotate"])) % 360
        except ValueError:
            pass
    for sd in vstream.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                return int(round(float(sd["rotation"]))) % 360
            except ValueError:
                pass
    return 0


def probe_media(path: str | Path) -> MediaInfo:
    fp = Path(path)
    if not fp.exists():
        raise FileNotFoundError(f"Media file not found: {fp}")
    if not fp.is_file():
        raise ValueError(f"Path is not a file: {fp}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(fp),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {fp}: {r.stderr.strip()}")

    data = json.loads(r.stdout)
    fmt = data.get("format") or {}
    streams = data.get("streams") or []

    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration_s = 0.0
    if fmt.get("duration") not in (None, "N/A"):
        try:
            duration_s = float(fmt["duration"])
        except ValueError:
            duration_s = 0.0

    info = MediaInfo(
        path=str(fp.resolve()),
        format_name=str(fmt.get("format_name") or ""),
        duration_s=duration_s,
        size_bytes=fp.stat().st_size,
        has_video=vstream is not None,
        has_audio=astream is not None,
    )

    if vstream:
        w = int(vstream.get("width") or 0)
        h = int(vstream.get("height") or 0)
        rot = _extract_rotation(vstream)
        disp_w, disp_h = (h, w) if rot in (90, 270) else (w, h)
        rf = vstream.get("r_frame_rate")
        af = vstream.get("avg_frame_rate")
        rf_val = _parse_ratio(rf)
        af_val = _parse_ratio(af)
        is_vfr = False
        if rf_val and af_val and max(rf_val, af_val) > 0:
            is_vfr = abs(rf_val - af_val) / max(rf_val, af_val) > 0.01

        trc = vstream.get("color_transfer")
        prim = vstream.get("color_primaries")
        is_hdr = (trc in ("smpte2084", "arib-std-b67")) or (prim == "bt2020")

        nb = None
        if vstream.get("nb_frames") not in (None, "N/A"):
            try:
                nb = int(vstream["nb_frames"])
            except ValueError:
                nb = None

        info.video_codec = vstream.get("codec_name")
        info.width = w
        info.height = h
        info.rotation = rot
        info.display_width = disp_w
        info.display_height = disp_h
        info.r_frame_rate = rf
        info.avg_frame_rate = af
        info.is_vfr = is_vfr
        info.pix_fmt = vstream.get("pix_fmt")
        info.color_space = vstream.get("color_space")
        info.color_transfer = trc
        info.color_primaries = prim
        info.is_hdr = is_hdr
        info.nb_frames = nb

    if astream:
        info.audio_codec = astream.get("codec_name")
        sr = astream.get("sample_rate")
        info.audio_sample_rate = int(sr) if sr else None
        info.audio_channels = int(astream["channels"]) if astream.get("channels") else None

    return info
