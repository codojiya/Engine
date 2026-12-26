"""Render 3 stronger contrast & rich colour-grade looks for E:\\CreatorEngine\\input\\vid.mp4.

Preserves VFR timestamps, BT.709 tags, 48kHz enhanced audio, and source SHA-256.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from engine.analysis.metrics import analyze_video_frames
from engine.audio.enhance import build_audio_filter_chain
from engine.media.hashes import sha256_file
from engine.media.probe import probe_media

SRC = Path(r"E:\CreatorEngine\input\vid.mp4")
OUT_ROOT = Path(r"E:\CreatorEngine\output")
CMP_DIR = OUT_ROOT / "compare_vid_grade"
FULLRES_DIR = CMP_DIR / "fullres"

BASE_CLEAN = "deblock=filter=strong:block=8:alpha=0.12:beta=0.07,hqdn3d=1.4:1.0:4.0:3.0"

LOOKS: Dict[str, str] = {
    "rich_pop": (
        f"{BASE_CLEAN},"
        "curves=all='0/0 0.18/0.11 0.5/0.51 0.80/0.86 1/1',"
        "colorbalance=rs=-0.02:gs=0.0:bs=0.02:rm=0.04:gm=0.01:bm=-0.03:rh=0.0:gh=0.0:bh=0.0,"
        "eq=contrast=1.18:saturation=1.42:gamma=1.02,"
        "vibrance=intensity=0.35,"
        "unsharp=5:5:0.30:5:5:0.0"
    ),
    "cinema_warm": (
        f"{BASE_CLEAN},"
        "curves=all='0/0 0.20/0.115 0.5/0.50 0.82/0.87 1/1',"
        "colorbalance=rs=-0.03:gs=0.0:bs=0.045:rm=0.065:gm=0.02:bm=-0.045:rh=0.02:gh=0.005:bh=-0.015,"
        "eq=contrast=1.22:saturation=1.35:gamma=1.00,"
        "vibrance=intensity=0.30,"
        "unsharp=5:5:0.28:5:5:0.0"
    ),
    "vivid_creator": (
        f"{BASE_CLEAN},"
        "curves=all='0/0 0.16/0.095 0.5/0.52 0.78/0.87 1/1',"
        "colorbalance=rm=0.045:gm=0.01:bm=-0.035:rh=0.0:gh=0.0:bh=0.0,"
        "eq=contrast=1.25:saturation=1.60:gamma=1.04,"
        "vibrance=intensity=0.50,"
        "unsharp=5:5:0.32:5:5:0.0"
    ),
}


def _run(cmd: List[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"FFmpeg failed:\n{' '.join(cmd)}\n{r.stderr.strip()}")


def _label_header(img: np.ndarray, text: str, hh: int = 34) -> np.ndarray:
    _, w = img.shape[:2]
    band = np.full((hh, w, 3), 18, dtype=np.uint8)
    cv2.putText(band, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (245, 245, 245), 1, cv2.LINE_AA)
    return np.vstack([band, img])


def _extract_frame(mp4_path: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, fr = cap.read()
    cap.release()
    if not ok or fr is None:
        raise RuntimeError(f"Could not read frame {frame_idx} from {mp4_path}")
    return fr


def main() -> int:
    CMP_DIR.mkdir(parents=True, exist_ok=True)
    FULLRES_DIR.mkdir(parents=True, exist_ok=True)
    src_hash = sha256_file(SRC)
    info = probe_media(SRC)

    af = build_audio_filter_chain(
        highpass_enabled=True, highpass_hz=80.0,
        denoise_enabled=True, denoise_nr_db=10.0,
        voice_clarity_enabled=True, clarity_strength=0.45,
        loudness_enabled=True, target_lufs=-16.0, true_peak_db=-1.5,
    )

    rendered: Dict[str, Path] = {"original": SRC}
    for name, vf in LOOKS.items():
        out_mp4 = OUT_ROOT / f"vid_{name}.mp4"
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(SRC),
            "-fps_mode", "passthrough",
            "-map", "0:v:0", "-map", "0:a:0?",
            "-vf", vf,
            "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "19", "-pix_fmt", "yuv420p",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            "-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
            "-af", ",".join(af), "-ar", "48000", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart+write_colr",
            str(out_mp4),
        ]
        _run(cmd)
        rendered[name] = out_mp4

    # 5-second 4-up comparison video with sound (2.0s–7.0s)
    v_grid = CMP_DIR / "video_4up_grades_5s.mp4"
    hh = 32
    fc = (
        f"[0:v]pad=iw:ih+{hh}:0:{hh}:color=0x121212,drawtext=text='ORIGINAL':x=(w-text_w)/2:y=8:fontsize=16:fontcolor=white[v0];"
        f"[1:v]pad=iw:ih+{hh}:0:{hh}:color=0x121212,drawtext=text='RICH POP':x=(w-text_w)/2:y=8:fontsize=16:fontcolor=white[v1];"
        f"[2:v]pad=iw:ih+{hh}:0:{hh}:color=0x121212,drawtext=text='CINEMA WARM':x=(w-text_w)/2:y=8:fontsize=16:fontcolor=white[v2];"
        f"[3:v]pad=iw:ih+{hh}:0:{hh}:color=0x121212,drawtext=text='VIVID CREATOR':x=(w-text_w)/2:y=8:fontsize=16:fontcolor=white[v3];"
        f"[v0][v1]hstack=inputs=2[top];[v2][v3]hstack=inputs=2[bot];[top][bot]vstack=inputs=2[vout]"
    )
    _run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", "2.0", "-t", "5.0", "-i", str(rendered["original"]),
        "-ss", "2.0", "-t", "5.0", "-i", str(rendered["rich_pop"]),
        "-ss", "2.0", "-t", "5.0", "-i", str(rendered["cinema_warm"]),
        "-ss", "2.0", "-t", "5.0", "-i", str(rendered["vivid_creator"]),
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "1:a:0?",
        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-movflags", "+faststart", "-shortest",
        str(v_grid),
    ])

    # Mid-clip 2x2 sheet & unlabelled full-res stills
    mid_idx = max(0, (info.nb_frames or 100) // 2)
    frames = {k: _extract_frame(p, mid_idx) for k, p in rendered.items()}
    for k, fr in frames.items():
        cv2.imwrite(str(FULLRES_DIR / f"{k}.png"), fr)

    top = np.hstack([_label_header(frames["original"], "ORIGINAL"), _label_header(frames["rich_pop"], "RICH POP")])
    bot = np.hstack([_label_header(frames["cinema_warm"], "CINEMA WARM"), _label_header(frames["vivid_creator"], "VIVID CREATOR")])
    sheet_path = CMP_DIR / "sheet_grades.png"
    cv2.imwrite(str(sheet_path), np.vstack([top, bot]))

    assert sha256_file(SRC) == src_hash, "CRITICAL: source hash changed!"

    # Measure basic metrics for each look
    metrics = {k: analyze_video_frames(p, max_samples=6).to_dict() for k, p in rendered.items()}
    print(json.dumps({
        "source_sha256_unchanged": True,
        "outputs": {k: str(v) for k, v in rendered.items() if k != "original"},
        "grid_video_5s": str(v_grid),
        "sheet": str(sheet_path),
        "metrics": metrics,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
