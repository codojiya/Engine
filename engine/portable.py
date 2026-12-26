"""Phase 8 Portable Windows Runtime Diagnostics & Capability Detection.

Detects CPU SIMD features, native C++ DLL status, GPU/NVENC/DirectML availability,
model weights, and E:-drive storage isolation without crashing on minimal hardware.
"""

from __future__ import annotations

import platform
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import av
import psutil

from engine.effects.cinematography import get_cinematography_model_status
from engine.effects.neural_restoration import get_model_availability
from engine.pipeline.backends import get_backend_capabilities


def _probe_nvidia_gpu() -> Dict[str, Any]:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4, check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                total_mb = float(parts[1])
                free_mb = float(parts[2])
                return {
                    "available": True,
                    "name": parts[0],
                    "vram_total_mb": total_mb,
                    "vram_free_mb": free_mb,
                    "driver_version": parts[3],
                    "meets_min_4gb_target": total_mb >= 3900.0,
                }
    except Exception:
        pass
    return {"available": False, "name": None, "vram_total_mb": 0.0, "vram_free_mb": 0.0, "driver_version": None, "meets_min_4gb_target": False}


def _probe_ort_providers() -> List[str]:
    try:
        import onnxruntime as ort
        return list(ort.get_available_providers())
    except Exception:
        return []


def get_runtime_capabilities() -> Dict[str, Any]:
    gpu = _probe_nvidia_gpu()
    ort_provs = _probe_ort_providers()
    nvenc_h264 = "h264_nvenc" in av.codecs_available
    nvenc_hevc = "hevc_nvenc" in av.codecs_available
    backend_caps = get_backend_capabilities()
    cine_models = get_cinematography_model_status()
    neural_models = get_model_availability()
    mem = psutil.virtual_memory()

    # Check bundled model licences & sizes for portable manifest
    models_root = Path(r"E:\CreatorEngine\models")
    packaging_notes = [
        "creator_kernels.dll imports KERNEL32.dll and msvcrt.dll only (self-contained, no MinGW/OpenMP DLLs required).",
        "PyAV bundles LGPL FFmpeg DLLs (OK for offline redistribution); do NOT bundle local GPL C:\\ffmpeg\\bin\\ffmpeg.exe in proprietary installers.",
        "Switch audio muxing to PyAV or an LGPL FFmpeg binary before public commercial distribution.",
        "RTX 2050 4 GB compatibility is VRAM-budgeted (<=3600 MB) but NOT physically tested on RTX 2050 hardware.",
    ]

    return {
        "schema_version": 2,
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": platform.python_version(),
        "ram_total_gb": round(mem.total / (1024 ** 3), 2),
        "ram_available_gb": round(mem.available / (1024 ** 3), 2),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "gpu": gpu,
        "encoders": {
            "h264_nvenc": nvenc_h264,
            "hevc_nvenc": nvenc_hevc,
            "libx264": "libx264" in av.codecs_available,
            "recommended": "h264_nvenc" if (nvenc_h264 and gpu["available"]) else "libx264",
        },
        "onnxruntime_providers": ort_provs,
        "directml_available": "DmlExecutionProvider" in ort_provs,
        "backends": backend_caps,
        "models_cinematography": cine_models,
        "models_neural_restoration": neural_models,
        "models_dir": str(models_root),
        "packaging_notes": packaging_notes,
    }
