"""Stage 0 benchmark: real FFmpeg decode/encode timings, CPU/RAM, and peak VRAM."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import psutil

ROOT = Path(r"E:\CreatorEngine")
CLIPS_DIR = ROOT / "work" / "synthetic_clips"
OUT_JSON = ROOT / "benchmarks" / "stage0_results.json"
TMP_OUT = ROOT / "tmp"


def _sample_vram_mb() -> int | None:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            return int(float(r.stdout.strip().splitlines()[0]))
    except Exception:
        pass
    return None


def _run_case(name: str, cmd: List[str], frames_hint: int | None = None) -> Dict[str, Any]:
    peak_vram = _sample_vram_mb() or 0
    stop_flag = threading.Event()

    def poller() -> None:
        nonlocal peak_vram
        while not stop_flag.is_set():
            v = _sample_vram_mb()
            if v is not None and v > peak_vram:
                peak_vram = v
            time.sleep(0.1)

    t = threading.Thread(target=poller, daemon=True)
    t.start()
    ram_before = psutil.virtual_memory().used
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed = time.perf_counter() - t0
    stop_flag.set()
    t.join(timeout=1.0)
    ram_after = psutil.virtual_memory().used
    fps = round(frames_hint / elapsed, 2) if (frames_hint and elapsed > 0 and proc.returncode == 0) else None
    return {
        "name": name,
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "elapsed_s": round(elapsed, 4),
        "approx_fps": fps,
        "peak_vram_mb": peak_vram if peak_vram > 0 else None,
        "ram_delta_mb": round((ram_after - ram_before) / (1024 * 1024), 2),
        "stderr_tail": proc.stderr.strip()[-400:] if proc.returncode != 0 else "",
    }


def run_benchmark() -> Dict[str, Any]:
    TMP_OUT.mkdir(parents=True, exist_ok=True)
    h264_in = CLIPS_DIR / "synth_h264_1080p_30fps.mp4"
    hevc_in = CLIPS_DIR / "synth_hevc_1080p_30fps.mp4"
    if not h264_in.exists() or not hevc_in.exists():
        raise FileNotFoundError("Run scripts/make_test_clips.py first.")

    cases = [
        (
            "decode_h264_cpu_null",
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(h264_in), "-f", "null", "-"],
            120,
        ),
        (
            "decode_h264_cuvid_null",
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-hwaccel", "cuda", "-c:v", "h264_cuvid", "-i", str(h264_in), "-f", "null", "-"],
            120,
        ),
        (
            "transcode_h264_to_h264_nvenc",
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(h264_in), "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "22", "-c:a", "copy", str(TMP_OUT / "bench_h264_nvenc.mp4")],
            120,
        ),
        (
            "transcode_hevc_to_hevc_nvenc",
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-hwaccel", "cuda", "-c:v", "hevc_cuvid", "-i", str(hevc_in), "-c:v", "hevc_nvenc", "-preset", "p4", "-cq", "24", "-c:a", "copy", str(TMP_OUT / "bench_hevc_nvenc.mp4")],
            120,
        ),
        (
            "transcode_h264_to_libx264",
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(h264_in), "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-c:a", "copy", str(TMP_OUT / "bench_libx264.mp4")],
            120,
        ),
        (
            "probe_av1_nvenc_expected_unsupported",
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(h264_in), "-frames:v", "10", "-c:v", "av1_nvenc", str(TMP_OUT / "bench_av1.mp4")],
            10,
        ),
    ]

    results = [_run_case(name, cmd, frames) for name, cmd, frames in cases]

    # Clean up temp outputs
    for f in TMP_OUT.glob("bench_*.mp4"):
        try:
            f.unlink()
        except OSError:
            pass

    payload = {
        "stage": 0,
        "source": "SYNTHETIC 1080p 30fps 4s (120 frames)",
        "cases": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    payload = run_benchmark()
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
