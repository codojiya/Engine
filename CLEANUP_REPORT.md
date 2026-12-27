# Creator Engine — Cleanup & Production Refactoring Report

**Date:** 2026-12-27  
**Git Checkpoint (before cleanup):** tag `pre-cleanup-checkpoint` at commit `8b43180`  
**Target:** `E:\CreatorEngine` (installed desktop app at `D:\Creator Engine`)

## 1. Disk Space Summary

| Measurement | Size | Notes |
|---|---:|---|
| Before cleanup | `3,839.73 MB` (`3.75 GB`) | Includes aborted MSVC target, caches, extracted zips, old scratch files |
| Immediately after cleanup (before rebuild) | `2,344.54 MB` (`2.29 GB`) | **`1,495.2 MB` (`1.46 GB`) recovered** (`-38.9%`) |
| After clean rebuild + full 242-test suite (after clearing `tmp/pytest-of-*`) | **`3,171.66 MB` (`3.10 GB`)** | Fresh GNU `cargo-target` (`~1.68 GB` w/ installers); well under `15 GB` limit |

### Protected User Data (Verified Untouched)
- `input/` (`9.66 MB`) — original source videos preserved
- `output/` (`417.66 MB`) — rendered user outputs preserved
- `data/profiles/` — saved color profiles preserved
- `data/presets/clean_grade.json` — production preset preserved
- `data/creator_engine.db` — SQLite job history preserved
- `docs/LICENSES.md` — licensing records updated and preserved
- `benchmarks/` (`0.16 MB`) — all benchmark scripts and JSON results preserved
- `tests/` (`1.16 MB`) — all 242 regression tests preserved

## 2. Removed Files & Artifacts

### Dead Code & Duplicate Documentation (0 runtime/test/benchmark references)
- `engine/effects/samples.py` — obsolete before/after PNG helper (0 references anywhere)
- `docs/cloudflare.design.md` — byte-for-byte duplicate of canonical `docs/DESIGN.md` (`36,409 B`)

### Obsolete One-Off Prototype Scripts (0 code references)
- `scripts/apply_clean_grade_preset.py`
- `scripts/clean_grade_and_esrgan.py`
- `scripts/grade_looks_vid.py`
- `scripts/make_comparisons.py`
- `scripts/process_vid.py`

*(Retained `scripts/env.ps1`, `scripts/make_test_clips.py` [used by `benchmarks/bench_stage0.py`], and updated `scripts/build_installer.ps1`.)*

### Unused Model Archives & Demo/Anime Assets (`models/`)
- `models/dncnn/dncnn-onnx-float.zip` (`2.08 MB`, already extracted)
- `models/realesrgan-ncnn-vulkan/input.jpg`, `input2.jpg`, `onepiece_demo.mp4` (demo media)
- `models/realesrgan-ncnn-vulkan/vcomp140d.dll` (unused debug CRT)
- `models/realesrgan-ncnn-vulkan/models/realesr-animevideov3-x{2,3,4}.{bin,param}` and `realesrgan-x4plus-anime.{bin,param}`

*(Retained all engine-referenced models: `face_detection_yunet.onnx`, `dncnn.onnx`, `pphumanseg_2023mar.onnx`, `modnet.onnx`, `midas_v21_small_256.onnx`, `scunet_color_real_psnr.onnx`, plus `realesrgan-x4plus` test-only binary/weights.)*

### Build Artifacts, Caches & Temporary Junk
- `work/cargo-target/release/` (`1,059.39 MB`) — aborted MSVC build directory
- `cache/realesrgan-ncnn-vulkan-20220424-windows.zip` (`43.37 MB`) — already extracted archive
- `cache/pip/` (`123.66 MB`) and `cache/npm/` (`218.68 MB`) — rebuildable package caches
- `work/samples/` (`15.76 MB`, 24 files) and `work/segments/` (`5.63 MB`, 7 files) — obsolete Stage 2–4 scratch renders
- `tmp/cc*` (~600 empty MinGW temp files), `tmp/node-compile-cache`, `tmp/pipeline_run`, `tmp/pytest-of-*`

*(Retained `cache/cargo/` (`323.91 MB`) so future Tauri rebuilds avoid re-downloading crates.)*

## 3. Dependencies Removed
- Frontend (`desktop/package.json`): removed unused **`@radix-ui/react-slider`** and **`@radix-ui/react-tabs`** (`7` transitive packages removed cleanly via `npm uninstall`; `0` vulnerabilities).
- Updated `docs/LICENSES.md` to reflect `@radix-ui/react-switch` only.

## 4. Code & Architecture Refactoring
- **Zero Rust compiler warnings:** removed unused `runtime: RuntimePaths` field from `SidecarInner` in `desktop/src-tauri/src/lib.rs`.
- **Unused Python imports removed:**
  - `engine/effects/restoration.py`: removed `Optional`, `cv2`, `np`
  - `engine/pipeline/runner.py`: removed `json`, `sha256_file`, `get_backend_capabilities`
  - `engine/tracking/speaker.py`: removed `Track`
- **Build script fixed:** updated `scripts/build_installer.ps1` to run `test_stage6.py` + `test_desktop_ipc.py`, `npm run build`, and `npx tauri build` with automatic `stable-x86_64-pc-windows-gnu` fallback when `link.exe` is unavailable (replacing the stale `cargo-tauri` warning).
- **Root `README.md` refreshed:** updated to reflect the canonical streaming pipeline (`engine process --mode auto_enhance`), current docs, and working installer build command.

## 5. Preserved Legacy-Tested Modules (Not Deleted)
These small modules have no callers inside `engine/` or `cli/`, but are actively covered by Stage 7–9 regression tests. They were intentionally preserved to keep the regression suite honest and unmodified:
- `engine/audio/echo.py` (`tests/test_stage7.py`)
- `engine/effects/lighting_depth.py` (`tests/test_stage8.py`)
- `engine/effects/restore_basic.py` (`tests/test_stage7.py`)
- `engine/models/registry.py` (`tests/test_stage9.py`)
- `engine/tracking/speaker.py` (`tests/test_stage7.py`)

`data/logs/` (`0.23 MB`, historical + test JSONL logs) was also left untouched.

## 6. Verification Results
- **Clean build (`powershell -ExecutionPolicy Bypass -File E:\CreatorEngine\scripts\build_installer.ps1`):**
  - Exit code: `0` (`5m41s`)
  - Desktop & IPC tests: **`11 passed in 11.29s`**
  - Frontend build (`tsc --noEmit && vite build`): exit `0`, **`3.40s`**, `index-B31FBM-6.css 22.46 kB`, `index-B2AR7NvZ.js 264.75 kB`
  - Rust/Tauri release build (`x86_64-pc-windows-gnu`): **0 warnings**, **0 errors**
  - NSIS installer: `Creator Engine_0.1.0_x64-setup.exe` (`3.96 MiB`, SHA-256 `7680B23ED4CB9496881B33DD93839923BF425A7D6B5C2CFE74D4E8563184716D`)
  - MSI installer: `Creator Engine_0.1.0_x64_en-US.msi` (`5.80 MiB`, SHA-256 `D5D7669D04C6130DCC442CF970E68912B1E6820F238F053B232CCD3D87C1614E`)
- **Complete Python regression suite (`pytest tests -v --tb=short`):**
  - **`242 passed in 69.06s (0:01:09)`** (100% pass across Stage 0–9, Phase 2–8, Desktop, and Live Concurrent IPC Cancel)
- **Installed Windows app smoke check (`D:\Creator Engine`):**
  - Silent install `/S /D=D:\Creator Engine` → exit `0`
  - Launch → PID `28840` alive, title `'Creator Engine'`, `MediaServer` loopback listeners: `1`, Python sidecar spawned (`cli.main sidecar`), closed cleanly after check.

*(Note: Interactive GUI mouse/keyboard walkthrough — drag-and-drop gesture, OS file dialogs, Light/Dark visual feel, and interactive A/V scrubbing sync — remains a quick manual verification step in the open desktop window.)*
