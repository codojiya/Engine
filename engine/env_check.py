"""Stage 0 environment check: GPU, VRAM, RAM, disk, FFmpeg, Python packages, caches."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import psutil


def _run(cmd: List[str], timeout: int = 15) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return (r.stdout + "\n" + r.stderr).strip()
    except Exception as exc:
        return f"ERROR: {exc}"


def check_gpu() -> Dict[str, Any]:
    out = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 5:
            gpus.append(
                {
                    "name": parts[0],
                    "vram_total_mb": int(float(parts[1])),
                    "vram_free_mb": int(float(parts[2])),
                    "driver_version": parts[3],
                    "compute_cap": parts[4],
                }
            )
    return {"available": len(gpus) > 0, "gpus": gpus, "raw": out if not gpus else None}


def check_ffmpeg() -> Dict[str, Any]:
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    if not ffmpeg_path or not ffprobe_path:
        return {"available": False, "ffmpeg": ffmpeg_path, "ffprobe": ffprobe_path}
    ver = _run([ffmpeg_path, "-version"]).splitlines()[0]
    hwaccels = [
        line.strip()
        for line in _run([ffmpeg_path, "-hide_banner", "-hwaccels"]).splitlines()
        if line.strip() and not line.lower().startswith("hardware")
    ]
    enc_text = _run([ffmpeg_path, "-hide_banner", "-encoders"])
    dec_text = _run([ffmpeg_path, "-hide_banner", "-decoders"])
    encoders = [e for e in ["h264_nvenc", "hevc_nvenc", "av1_nvenc", "libx264", "libx265"] if e in enc_text]
    decoders = [d for d in ["h264_cuvid", "hevc_cuvid", "av1_cuvid", "vp9_cuvid"] if d in dec_text]
    is_gpl = "--enable-gpl" in _run([ffmpeg_path, "-version"])
    return {
        "available": True,
        "ffmpeg": ffmpeg_path,
        "ffprobe": ffprobe_path,
        "version": ver,
        "gpl_build": is_gpl,
        "hwaccels": hwaccels,
        "encoders": encoders,
        "decoders": decoders,
    }


def check_packages() -> Dict[str, str]:
    pkgs: Dict[str, str] = {}
    for mod in ["numpy", "cv2", "psutil", "pytest", "onnxruntime", "mediapipe"]:
        try:
            m = __import__(mod)
            pkgs[mod] = getattr(m, "__version__", "installed")
        except ImportError:
            pkgs[mod] = "not_installed"
    return pkgs


def check_caches(root: str = r"E:\CreatorEngine") -> Dict[str, Any]:
    vars_to_check = [
        "PIP_CACHE_DIR",
        "npm_config_cache",
        "HF_HOME",
        "TORCH_HOME",
        "CARGO_HOME",
        "CARGO_TARGET_DIR",
        "TEMP",
        "TMP",
    ]
    env_map = {}
    all_on_root = True
    root_norm = os.path.normcase(os.path.abspath(root))
    for v in vars_to_check:
        val = os.environ.get(v)
        if val:
            val_norm = os.path.normcase(os.path.abspath(val))
            on_root = val_norm == root_norm or val_norm.startswith(root_norm + os.sep)
        else:
            on_root = False
        env_map[v] = {"value": val, "on_project_root": on_root}
        if not on_root:
            all_on_root = False
    return {"all_on_project_root": all_on_root, "vars": env_map}


def dir_size_mb(path: str | Path) -> float:
    p = Path(path)
    if not p.exists():
        return 0.0
    total = 0
    for f in p.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return round(total / (1024 * 1024), 2)


def run_env_check(root: str = r"E:\CreatorEngine") -> Dict[str, Any]:
    disk_e = shutil.disk_usage(root if Path(root).exists() else "E:\\")
    vm = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
        },
        "cpu": {
            "logical_cores": os.cpu_count(),
            "physical_cores": psutil.cpu_count(logical=False),
        },
        "ram": {
            "total_gb": round(vm.total / (1024**3), 2),
            "available_gb": round(vm.available / (1024**3), 2),
        },
        "disk_e": {
            "total_gb": round(disk_e.total / (1024**3), 2),
            "free_gb": round(disk_e.free / (1024**3), 2),
        },
        "project_size_mb": dir_size_mb(root),
        "gpu": check_gpu(),
        "ffmpeg": check_ffmpeg(),
        "packages": check_packages(),
        "caches": check_caches(root),
    }


def main() -> int:
    report = run_env_check()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
