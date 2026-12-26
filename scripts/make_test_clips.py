"""Generate synthetic smoke-test clips (explicitly labelled synthetic) and hash manifest."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"E:\CreatorEngine")
sys.path.insert(0, str(ROOT))

from engine.media.hashes import build_manifest, save_manifest  # noqa: E402

OUT_DIR = ROOT / "work" / "synthetic_clips"
MANIFEST = OUT_DIR / "manifest.sha256.json"


def _run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {' '.join(cmd)}\n{r.stderr}")


def generate_clips() -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clips: list[Path] = []

    # 1. H.264 SDR 1080p CFR 30fps, 4s with 1kHz tone
    c_h264 = OUT_DIR / "synth_h264_1080p_30fps.mp4"
    _run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=4",
        "-f", "lavfi", "-i", "sine=frequency=1000:duration=4:sample_rate=48000",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
        "-movflags", "+faststart+write_colr",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest", str(c_h264),
    ])
    clips.append(c_h264)

    # 2. HEVC SDR 1080p CFR 30fps, 4s with 440Hz tone
    c_hevc = OUT_DIR / "synth_hevc_1080p_30fps.mp4"
    _run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=4",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=4:sample_rate=48000",
        "-c:v", "libx265", "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "fast",
        "-tag:v", "hvc1",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-bsf:v", "hevc_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
        "-movflags", "+faststart+write_colr",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest", str(c_hevc),
    ])
    clips.append(c_hevc)

    # 3. Rotated metadata clip (1280x720 bitstream with displaymatrix rotate 90 preserved as metadata)
    c_rot_tmp = OUT_DIR / "_rot_raw.mp4"
    c_rot = OUT_DIR / "synth_rotated_90_720p.mp4"
    try:
        _run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=3",
            "-f", "lavfi", "-i", "sine=frequency=880:duration=3:sample_rate=48000",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
            "-c:a", "aac", "-b:a", "128k",
            "-shortest", str(c_rot_tmp),
        ])
        _run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-display_rotation:v:0", "90",
            "-i", str(c_rot_tmp),
            "-c", "copy",
            "-metadata:s:v:0", "rotate=90",
            str(c_rot),
        ])
    finally:
        if c_rot_tmp.exists():
            c_rot_tmp.unlink()
    clips.append(c_rot)

    # 4. Noisy low-light-ish synthetic clip (640x360, quick tests for Stage 2 denoise/exposure)
    c_noisy = OUT_DIR / "synth_lowlight_noisy_360p.mp4"
    _run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=3",
        "-f", "lavfi", "-i", "anoisesrc=color=pink:amplitude=0.05:duration=3:sample_rate=48000",
        "-vf", "eq=brightness=-0.25:contrast=0.85,noise=alls=18:allf=t",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest", str(c_noisy),
    ])
    clips.append(c_noisy)

    # 5. Variable frame rate clip (simulated by concat of 20fps and 30fps segments with passthrough)
    seg_a = OUT_DIR / "_seg_a.mkv"
    seg_b = OUT_DIR / "_seg_b.mkv"
    concat_txt = OUT_DIR / "_concat.txt"
    c_vfr = OUT_DIR / "synth_vfr_720p.mkv"
    try:
        _run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=20:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=500:duration=2:sample_rate=48000",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            "-c:a", "aac", "-b:a", "128k", str(seg_a),
        ])
        _run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=700:duration=2:sample_rate=48000",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            "-c:a", "aac", "-b:a", "128k", str(seg_b),
        ])
        concat_txt.write_text(f"file '{seg_a.as_posix()}'\nfile '{seg_b.as_posix()}'\n", encoding="utf-8")
        _run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-c", "copy", str(c_vfr),
        ])
        clips.append(c_vfr)
    finally:
        for tmp in (seg_a, seg_b, concat_txt):
            if tmp.exists():
                tmp.unlink()

    manifest = build_manifest(clips)
    save_manifest(manifest, MANIFEST)
    return clips


def main() -> int:
    clips = generate_clips()
    print(json.dumps({
        "note": "SYNTHETIC test clips (not real camera footage)",
        "out_dir": str(OUT_DIR),
        "manifest": str(MANIFEST),
        "clips": [{"name": c.name, "size_bytes": c.stat().st_size} for c in clips],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
