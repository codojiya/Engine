"""Export presets for Reels, Shorts, YouTube, LinkedIn."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

from engine.effects.stabilise import compute_reframe_crop


@dataclass(frozen=True)
class ExportPreset:
    name: str
    width: int
    height: int
    max_fps: int
    video_encoder: str
    cq_or_crf: int
    audio_bitrate: str
    aspect_label: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


EXPORT_PRESETS: Dict[str, ExportPreset] = {
    "default_h264": ExportPreset("default_h264", 0, 0, 60, "h264_nvenc", 20, "192k", "source"),
    "reels": ExportPreset("reels", 1080, 1920, 60, "h264_nvenc", 20, "192k", "9:16"),
    "shorts": ExportPreset("shorts", 1080, 1920, 60, "h264_nvenc", 20, "192k", "9:16"),
    "youtube": ExportPreset("youtube", 1920, 1080, 60, "h264_nvenc", 19, "256k", "16:9"),
    "youtube_4k": ExportPreset("youtube_4k", 3840, 2160, 60, "hevc_nvenc", 20, "320k", "16:9"),
    "linkedin": ExportPreset("linkedin", 1920, 1080, 30, "h264_nvenc", 21, "192k", "16:9"),
}


def get_export_preset(name: str) -> ExportPreset:
    key = name.strip().lower()
    if key not in EXPORT_PRESETS:
        raise KeyError(f"Unknown export preset: {name!r}. Valid: {sorted(EXPORT_PRESETS.keys())}")
    return EXPORT_PRESETS[key]


def build_export_vf(
    preset: ExportPreset,
    src_w: int,
    src_h: int,
    focus_xy: Optional[Tuple[float, float]] = None,
) -> Optional[str]:
    if preset.width <= 0 or preset.height <= 0:
        return None
    target_aspect = preset.width / preset.height
    x, y, cw, ch = compute_reframe_crop(src_w, src_h, target_aspect, focus_xy)
    return f"crop={cw}:{ch}:{x}:{y},scale={preset.width}:{preset.height}"
