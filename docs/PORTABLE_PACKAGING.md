# Creator Engine — Portable Windows Packaging Checklist (Phase 8)

## 1. Self-Contained Runtime Artifacts
| Component | Path | Size | External DLLs / Deps | Licence | Redistributable? |
|---|---|---:|---|---|---|
| Native C++ Kernel | `engine/native/creator_kernels.dll` | `468,968 B` | **`KERNEL32.dll`, `msvcrt.dll` only** | Project source (built w/ GCC 16.2.0 Runtime Exception) | **YES — zero MinGW/OpenMP DLLs needed** |
| Python Runtime + Venv | `.venv` (`av`, `numpy`, `opencv-python-headless`, `onnxruntime-directml`, `psutil`) | ~300 MB | Standard Windows DX12 / VC++ runtime | PSF-2.0 / BSD-3 / MIT / Apache-2.0 | **YES** (audit OpenCV DLL notices) |
| `face_detection_yunet.onnx` | `models/face_detection_yunet.onnx` | `232 KB` | — | MIT | **YES** |
| `pphumanseg_2023mar.onnx` | `models/pphumanseg/pphumanseg_2023mar.onnx` | `6.16 MB` | — | Apache-2.0 | **YES** |
| `modnet.onnx` | `models/modnet/modnet.onnx` | `25.89 MB` | — | Apache-2.0 | **YES** |
| `midas_v21_small_256.onnx` | `models/midas_small/midas_v21_small_256.onnx` | `33.20 MB` | — | MIT | **YES** |
| `dncnn.onnx` (+ `.data`) | `models/dncnn/dncnn-onnx-float/dncnn_onnx/` | `2.30 MB` | — | MIT | **YES** (optional, off by default) |
| `scunet_color_real_psnr.onnx` (+ `.data`) | `models/scunet/` | `76.94 MB` | — | MIT / Apache-2.0 | **Optional** (exclude from slim installer; CPU-only `9.2 s/tile`) |
| `realesrgan-ncnn-vulkan` | `models/realesrgan-ncnn-vulkan/` | ~45 MB | Vulkan driver | MIT / BSD-3 | **Exclude** from standard installer (test-only) |
| **`C:\ffmpeg\bin\ffmpeg.exe`** | External dev tool | — | — | **GPL-3.0** | **NO for proprietary installers** — replace audio mux with PyAV/LGPL FFmpeg before public shipping |

## 2. Safe Hardware Capability Detection (`engine/portable.py`)
Run `engine capabilities` at app startup:
- **CPU SIMD:** `creator_kernels.dll` is compiled **without global `-mavx2`**; runtime `__builtin_cpu_supports("avx2")` chooses `avx2_dispatch` or safe portable scalar/OpenMP fallback on older x86-64 CPUs.
- **GPU Encode:** Detects `h264_nvenc` / `hevc_nvenc` via PyAV + `nvidia-smi`; automatically falls back to `libx264` if NVENC is absent or fails to initialize.
- **ONNX Acceleration:** Detects `DmlExecutionProvider` (Windows DX12 — works on NVIDIA, AMD, Intel) with automatic `CPUExecutionProvider` fallback.
- **VRAM Target:** RTX 2050 4 GB budget (`<= 3600 MB`) enforced inside `plan_selective_neural()`; measured peak across all Phase 5–7 features stayed `<= 1,087 MB` on RTX 3050 6 GB. **(RTX 2050 physical hardware NOT yet tested.)**
- **Cache Isolation:** Keep `PIP_CACHE_DIR`, `HF_HOME`, `TORCH_HOME`, `TEMP`, `TMP`, `data/`, `logs/`, `work/` scoped inside the app data / project directory (`E:\CreatorEngine` in dev).
