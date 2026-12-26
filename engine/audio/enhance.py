"""Stage 2 audio analysis & enhancement: noise removal, clarity, loudness, clipping detection, high-pass."""

from __future__ import annotations

import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class AudioMetrics:
    max_volume_db: Optional[float]
    mean_volume_db: Optional[float]
    integrated_lufs: Optional[float]
    true_peak_dbtp: Optional[float]
    clipping_detected: bool
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def analyze_audio(path: str | Path) -> AudioMetrics:
    fp = Path(path)
    if not fp.exists():
        raise FileNotFoundError(f"Audio/video file not found: {fp}")

    # Run volumedetect
    r_vol = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(fp), "-vn", "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    txt_vol = r_vol.stderr
    max_m = re.search(r"max_volume:\s*([-\d.]+)\s*dB", txt_vol)
    mean_m = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", txt_vol)
    max_db = float(max_m.group(1)) if max_m else None
    mean_db = float(mean_m.group(1)) if mean_m else None

    # Run ebur128
    r_ebur = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(fp), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    txt_e = r_ebur.stderr
    lufs_m = re.findall(r"I:\s*([-\d.]+)\s*LUFS", txt_e)
    tp_m = re.findall(r"Peak:\s*([-\d.]+)\s*dBFS", txt_e)
    lufs = float(lufs_m[-1]) if lufs_m else None
    tp = float(tp_m[-1]) if tp_m else None

    clipping = (max_db is not None and max_db >= -0.3) or (tp is not None and tp >= -0.1)
    reason = "Clipping detected near 0 dBFS." if clipping else "No clipping detected."
    return AudioMetrics(
        max_volume_db=max_db,
        mean_volume_db=mean_db,
        integrated_lufs=lufs,
        true_peak_dbtp=tp,
        clipping_detected=clipping,
        reason=reason,
    )


def build_audio_filter_chain(
    *,
    highpass_enabled: bool = False,
    highpass_hz: float = 80.0,
    denoise_enabled: bool = False,
    denoise_nr_db: float = 12.0,
    voice_clarity_enabled: bool = False,
    clarity_strength: float = 0.5,
    loudness_enabled: bool = False,
    target_lufs: float = -16.0,
    true_peak_db: float = -1.5,
) -> List[str]:
    """Build real FFmpeg audio filter chain. All toggles default OFF."""
    filters: List[str] = []
    if highpass_enabled:
        filters.append(f"highpass=f={round(max(20.0, min(250.0, highpass_hz)), 1)}")
    if denoise_enabled:
        nr = round(max(1.0, min(30.0, denoise_nr_db)), 1)
        filters.append(f"afftdn=nr={nr}:nf=-25")
    if voice_clarity_enabled:
        s = max(0.0, min(1.0, clarity_strength))
        gain = round(1.0 + s * 4.0, 2)
        filters.append(f"equalizer=f=2800:width_type=o:width=1.5:g={gain}")
        filters.append("acompressor=threshold=-18dB:ratio=2.5:attack=10:release=120")
    if loudness_enabled:
        filters.append(f"loudnorm=I={round(target_lufs, 1)}:TP={round(true_peak_db, 1)}:LRA=11")
    return filters
