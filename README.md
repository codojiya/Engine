# Creator Engine

**Offline, local Windows desktop video enhancement engine for content creators.**  
Improves smartphone and talking-head footage—exposure, white balance, skin-tone protection, temporal noise reduction, virtual lighting, subtle depth blur, framing stabilization, and 48 kHz voice cleanup—while preserving original identity, natural skin texture, exact variable-frame-rate (VFR) timestamps, rotation metadata, and audio sync.

- **100% local & offline:** No cloud APIs, no uploads, no telemetry, no paid services.
- **Non-destructive:** Source videos are never modified or overwritten (SHA-256 checked before and after processing).
- **One GPU job at a time:** Designed around a conservative VRAM budget (`RTX 2050 4 GB` minimum target, developed and benchmarked on `RTX 3050 6 GB`).
- **Canonical streaming pipeline:** Zero PNG intermediates and zero lossy intermediate MP4 encoding. Bounded RAM via PyAV streaming + exact source PTS preservation.
- **Fast native core:** Fused C++ AVX2-dispatch pixel kernel (`creator_kernels.dll`) with zero external runtime dependencies beyond `KERNEL32.dll` and `msvcrt.dll`.

---

## Table of Contents

1. [Architecture](#architecture)
2. [Features](#features)
3. [Processing Modes & Presets](#processing-modes--presets)
4. [Measured Performance Benchmarks](#measured-performance-benchmarks)
5. [Hardware & Software Requirements](#hardware--software-requirements)
6. [Quick Start — Desktop App & Installers](#quick-start--desktop-app--installers)
7. [Quick Start — CLI](#quick-start--cli)
8. [Desktop Keyboard Shortcuts](#desktop-keyboard-shortcuts)
9. [Project Structure](#project-structure)
10. [AI Models & Licences](#ai-models--licences)
11. [Security & Privacy Model](#security--privacy-model)
12. [Testing](#testing)
13. [Known Limitations & Packaging Notes](#known-limitations--packaging-notes)
14. [Documentation Index](#documentation-index)

---

## Architecture

Creator Engine separates a lightweight native Windows desktop shell (**Tauri 2 + React + TypeScript**) from a concurrent Python/C++ processing engine over **IPC v2 (JSON Lines over `stdin`/`stdout`)**.

```mermaid
flowchart LR
    subgraph Desktop["Desktop App (Tauri 2 + React 18 + TS)"]
        UI["Editor / Queue / Settings UI<br/>(Light & Dark themes)"]
        Store["Zustand Store<br/>(separated IPC & event state)"]
        MS["Token-Scoped Loopback<br/>HTTP Byte-Range MediaServer"]
        Dialog["Native OS Dialogs &<br/>Drag-and-Drop"]
    end

    subgraph Sidecar["Python Sidecar (cli.main sidecar)"]
        Reader["Async Reader Thread<br/>(ping, cancel, probe, thumb, diagnostics)"]
        Worker["Single-GPU Worker Thread<br/>(process, batch, preview_clip)"]
    end

    subgraph Pipeline["Canonical Streaming Pipeline"]
        PyAV["PyAV Decode<br/>(exact PTS / VFR)"]
        Native["creator_kernels.dll<br/>(C++ AVX2-dispatch)"]
        Cinema["Optional DirectML ONNX<br/>(PP-HumanSeg / MODNet / MiDaS / DnCNN)"]
        Mux["Audio Cleanup & Mux<br/>(48 kHz preserved)"]
    end

    UI <--> Store
    Dialog --> Store
    UI <-->|"HTTP 206 Range"| MS
    Store <-->|"Non-blocking async IPC v2"| Reader
    Reader -->|"threading.Event cancel"| Worker
    Worker --> PyAV --> Native --> Cinema --> Mux
```

### Why this architecture stays fast and responsive
- **Non-blocking Rust IPC (`desktop/src-tauri/src/lib.rs`):** Holds the `stdin` lock only for the single-line write/flush. A dedicated stdout reader thread routes `progress` events to the frontend and resolves per-request channels by `id`.
- **Concurrent Python sidecar (`cli/main.py`):** Heavy GPU jobs execute on a single background worker thread while fast commands (`ping`, `job_cancel`, `jobs_list`, `probe_files`, `thumbnail`, `diagnostics`) respond immediately mid-render.
- **Secure `<video>` streaming (`desktop/src-tauri/src/media_server.rs`):** Serves only explicitly registered video/thumbnail IDs over `127.0.0.1:0` with a per-launch random token and RFC 7233 `Range` (`206 Partial Content`) support—no unrestricted filesystem scopes required.

---

## Features

### Desktop Studio (`Import → Enhance → Preview → Export`)
- **Compact 3-panel resizable Editor** with Light and Dark appearance modes (double-click any splitter to reset width).
- **Effortless importing:** Native Windows multi-file and folder pickers (`@tauri-apps/plugin-dialog`), OS drag-and-drop overlay, automatic cached thumbnails, video probing (duration, resolution, FPS, audio), and persistent recent files.
- **Real synchronized `<video>` preview:** Four modes—**Original**, **Enhanced**, draggable **Split**, and **Side by Side**—with real audio (duplicate video muted automatically), frame stepping, timeline scrubbing, volume/mute, speed (`0.5×`–`2×`), and fullscreen.
- **Preview 4s:** Renders a real 4-second enhanced clip at the current timestamp using your actual selected enhancement settings and loads it directly into the synchronized player.
- **Understandable creative controls:** Look selector (**Automatic**, **Creator**, **Cinematic**, **Custom**), **Exposure**, **Lighting**, **Color temperature**, **Detail**, **Noise reduction**, **Background blur**, **Subject tracking**, **Audio cleanup**, readable export format names (`Standard MP4`, `Instagram Reels`, `YouTube Shorts`, `YouTube 1080p`, `YouTube 4K`, `LinkedIn 1080p`), output folder picker, and a collapsible **Advanced** section.
- **Live Export Queue:** Real percentage, frame count, FPS, ETA, mid-render **Cancel**, **Retry/Resume**, **Preview**, and **Reveal in Explorer**.
- **Actionable errors & diagnostics:** Plain-language error banners with recovery actions (**Reconnect**, **Troubleshooting**, expandable raw details) plus copyable runtime diagnostics and recent local logs in **Settings**.

### Canonical Video & Audio Engine
- **Adaptive tone & grading (`clean_grade.py` + `creator_kernels.dll`):** Border-excluded luma analysis, soft highlight shoulder, controlled shadow treatment, EMA-smoothed exposure/WB gains (no pumping), subject-aware skin-tone protection, noise-adaptive CLAHE, and deadband-cored sharpening.
- **Restoration engine (`restoration.py`):** Estimates noise, blocking ratio, motion blur, and sharpness before selecting adaptive temporal denoising, deblocking, and optional confidence-gated motion deblurring.
- **Virtual Cinematographer (`cinematography.py`):** Temporally stabilized portrait matte (`PP-HumanSeg` or `MODNet`), luminance-dependent background balancing (preserves crisp whites and deep blacks), and optional `MiDaS-Small` gradual depth blur.
- **Subject Lock & Reframing (`subject_lock.py`):** `face_lock`, `body_lock`, or `cinematic_follow` with `chest_up`, `medium_close_up`, and `full_body` compositions, crop-quality warnings, and opt-in blurred vertical padding (off by default).
- **Creator Match (`creator_match.py`):** Reference-image color grading with adjustable intensity.
- **Audio cleanup (`audio/enhance.py`):** High-pass filter, spectral denoise, voice clarity, and loudness normalization while preserving 48 kHz sample rate.
- **Optional non-generative neural denoising (`neural_restoration.py`):** Off by default (`auto` activates `DnCNN` only when `noise_sigma >= 1.50`).

---

## Processing Modes & Presets

| Mode | UI Label | Baseline | Segmentation | Depth Blur | Neural Denoise | Audio Cleanup |
|---|---|---|---|---|---|---|
| `auto_enhance` *(default)* | **Automatic** | Phase 5 Native (`fast`) | Off | Off | Off | On |
| `creator` | **Creator** | Phase 5 Native (`creator`) | `PP-HumanSeg` (stride `3`) | Off | Off | On |
| `cinematic` | **Cinematic** | Phase 5 Native (`creator`) | `MODNet` (stride `3`) | `MiDaS-Small` | Off | On |
| `custom` | **Custom** | Explicit controls | User-selected | Toggle | Toggle / Auto | Toggle |

### Export Presets

| Internal ID | UI Label | Resolution | Aspect | Encoder Default | Default CQ/CRF | Audio Bitrate |
|---|---|---:|---|---|---:|---:|
| `default_h264` | Standard MP4 | Source | Source | `h264_nvenc` | `20` | `192k` |
| `reels` | Instagram Reels | `1080×1920` | `9:16` | `h264_nvenc` | `20` | `192k` |
| `shorts` | YouTube Shorts | `1080×1920` | `9:16` | `h264_nvenc` | `20` | `192k` |
| `youtube` | YouTube 1080p | `1920×1080` | `16:9` | `h264_nvenc` | `19` | `256k` |
| `youtube_4k` | YouTube 4K | `3840×2160` | `16:9` | `hevc_nvenc` | `20` | `320k` |
| `linkedin` | LinkedIn 1080p | `1920×1080` | `16:9` | `h264_nvenc` | `21` | `192k` |

*(If NVENC is unavailable on the host, encoding automatically falls back to `libx264`.)*

### Cinema Presets (available in `custom` mode)
`none` (Natural Baseline), `natural_creator`, `natural_daylight`, `clean_tech`, `clean_studio`, `soft_cinema`, `premium_podcast`, `neutral_documentary`, `auto_creator_match`.

---

## Measured Performance Benchmarks

Recorded on **Windows 11**, **i5-12450HX** (8C/12T), **15.71 GB RAM**, **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (`driver 581.86`), **Python 3.13.5**, native `creator_kernels.dll` (`avx2_dispatch`). Source: [`benchmarks/phase8_results.json`](benchmarks/phase8_results.json).

### Sustained 4-Clip Batch Summary (`759` total output frames)

| Mode | Total Process+Encode | Sustained FPS | Total Wall Time | Peak VRAM | Max PTS Error | Failures |
|---|---:|---:|---:|---:|---:|---:|
| **`auto_enhance`** | `12.902 s` | **`58.83 fps`** | `24.847 s` | `515 MB` | `0.0 s` | `0` |
| **`creator`** | `33.459 s` | **`22.68 fps`** | `47.537 s` | `515 MB` | `0.0 s` | `0` |

### Per-Clip Breakdown

| Clip | Frames (Src→Out) | `auto_enhance` FPS | `creator` FPS | Audio SR Out | Verification |
|---|---|---:|---:|---:|---|
| `vid.mp4` | `220 → 220` | `58.50 fps` | `25.13 fps` | `48000 Hz` | Exact, 0 issues |
| `WhatsApp Video ...mp4` | `329 → 329` | `69.33 fps` | `20.51 fps` | `48000 Hz` | Exact, 0 issues |
| `synth_lowlight_noisy_360p.mp4` | `90 → 90` | `57.03 fps` | `79.27 fps` | `48000 Hz` | Exact, 0 issues |
| `synth_h264_1080p_30fps.mp4` | `120 → 120` | **`42.59 fps`** | **`15.94 fps`** | `48000 Hz` | Exact, 0 issues |

*OpenCL `UMat` is intentionally disabled because CPU SIMD (`creator_kernels.dll`) benchmarked 2.15–5.4× faster in Phase 3.*  
*All source SHA-256 hashes were verified unchanged after every batch.*

---

## Hardware & Software Requirements

- **OS:** Windows 10 / 11 (x64) with Microsoft Edge WebView2 Runtime (pre-installed on Windows 11).
- **GPU:** Minimum target `RTX 2050 4 GB` (VRAM-budgeted `<= 3600 MB`, **not physically tested on RTX 2050**); development & verified target `RTX 3050 6 GB`. Falls back gracefully to CPU/DirectML/libx264 when needed.
- **RAM:** 8 GB minimum (16 GB recommended for 1080p cinematography).
- **Build toolchain (from source):**
  - Python `3.13` (or `>=3.11`) with venv on `E:\CreatorEngine\.venv`
  - Node.js `24+` & npm
  - Rust (`stable-x86_64-pc-windows-gnu` + `w64devkit`, or `msvc` with Visual Studio C++ Build Tools)
  - FFmpeg & `ffprobe` (for local development probing & preview slicing)

---

## Quick Start — Desktop App & Installers

### 1. Load Project Environment (keeps all caches & build artifacts on `E:`)
```powershell
. E:\CreatorEngine\scripts\env.ps1
```
This configures `PIP_CACHE_DIR`, `npm_config_cache`, `HF_HOME`, `TORCH_HOME`, `CARGO_HOME`, `CARGO_TARGET_DIR`, `TEMP`, and `TMP` inside `E:\CreatorEngine` without altering global Windows settings.

### 2. Run Desktop & IPC Checks + Build Installers
```powershell
powershell -ExecutionPolicy Bypass -File E:\CreatorEngine\scripts\build_installer.ps1
```
`build_installer.ps1` runs:
1. `pytest tests\test_stage6.py tests\test_desktop_ipc.py -v`
2. `npm run build` (`tsc --noEmit && vite build`) in `desktop/`
3. `npx tauri build` (automatically selects `stable-x86_64-pc-windows-gnu` if MSVC `link.exe` is not installed)

### 3. Produced Windows Installers
- **NSIS setup wizard (`.exe`):** `work\cargo-target\x86_64-pc-windows-gnu\release\bundle\nsis\Creator Engine_0.1.0_x64-setup.exe` (`3.96 MiB`)
- **Windows Installer (`.msi`):** `work\cargo-target\x86_64-pc-windows-gnu\release\bundle\msi\Creator Engine_0.1.0_x64_en-US.msi` (`5.80 MiB`)

### 4. Development Preview (Frontend Only)
```powershell
. E:\CreatorEngine\scripts\env.ps1
Push-Location E:\CreatorEngine\desktop
npm run dev
Pop-Location
```

---

## Quick Start — CLI

Always dot-source `. E:\CreatorEngine\scripts\env.ps1` first.

```powershell
# Inspect hardware, encoders, DirectML providers, native DLL, and models
engine capabilities

# Probe media metadata & SHA-256 without modifying the source
engine analyze E:\CreatorEngine\input\clip.mp4

# Fast default enhancement (Phase 5 Native, zero seg/depth/neural)
engine process E:\CreatorEngine\input\clip.mp4 -o E:\CreatorEngine\output\clip_auto.mp4 --mode auto_enhance

# Balanced Creator look (PP-HumanSeg + Natural Creator lighting)
engine process E:\CreatorEngine\input\clip.mp4 -o E:\CreatorEngine\output\clip_creator.mp4 --mode creator

# Cinematic look (MODNet + MiDaS-Small depth blur)
engine process E:\CreatorEngine\input\clip.mp4 -o E:\CreatorEngine\output\clip_cinema.mp4 --mode cinematic

# Vertical Reels export with smooth body tracking (opt-in blurred padding)
engine process E:\CreatorEngine\input\clip.mp4 -o E:\CreatorEngine\output\clip_reels.mp4 --mode creator --export-preset reels --lock-mode body_lock --framing chest_up --pad-vertical

# Batch enhance an entire folder (with optional SHA-256 duplicate skip)
engine batch E:\CreatorEngine\input --mode creator --dedupe

# Persistent local preferences (stored in data\settings.json)
engine settings get
engine settings set mode creator
engine settings reset

# Start the concurrent IPC v2 JSON Lines sidecar
engine sidecar
```

See [`docs/CLI_REFERENCE.md`](docs/CLI_REFERENCE.md) for every flag and [`docs/IPC_SCHEMA.md`](docs/IPC_SCHEMA.md) for the full IPC v2 protocol.

---

## Desktop Keyboard Shortcuts

| Key | Action |
|---|---|
| `Ctrl+O` | Import video files |
| `Space` | Play / Pause synchronized preview |
| `←` / `→` | Step 1 frame back / forward (`Shift` = 10 frames) |
| `1` | Original view |
| `2` | Enhanced view |
| `3` | Split-screen comparison view |
| `4` | Side-by-side comparison view |
| `M` | Mute / Unmute |
| `F` | Toggle fullscreen |

---

## Project Structure

```text
E:\CreatorEngine\
├── cli/
│   └── main.py                  # CLI entry point & concurrent cancellable IPC v2 sidecar
├── engine/
│   ├── analysis/                # Video frame metrics (luma, noise, blur, blocking, haze)
│   ├── audio/                   # Audio cleanup filter chain (highpass, denoise, clarity, loudnorm)
│   ├── config/                  # Persistent local settings (data/settings.json)
│   ├── effects/                 # Clean Grade, restoration, cinema presets, cinematography,
│   │                            # Creator Match, neural restoration, profiles, stabilization
│   ├── export/                  # Export presets (Standard MP4, Reels, Shorts, YouTube, LinkedIn)
│   ├── jobs/                    # SQLite job store, GPU lock, batch runner, JSONL logger
│   ├── media/                   # ffprobe wrapper, SHA-256 hashing, FFmpeg IO helpers
│   ├── models/                  # Model registry metadata
│   ├── native/                  # creator_kernels.dll (C++ OpenMP AVX2-dispatch kernel)
│   ├── pipeline/                # Canonical runner, modes, profiles, backends, analysis pass
│   ├── planner/                 # Auto-plan builder
│   ├── quality/                 # Output QA verification (frames, PTS, audio, source hash)
│   ├── tracking/                # YuNet face tracking, Subject Lock, framing & speaker energy
│   ├── env_check.py             # E:-drive & toolchain checks
│   └── portable.py              # Hardware/runtime capability inspection
├── desktop/
│   ├── src/
│   │   ├── components/          # LibraryPanel, PreviewWorkspace, InspectorPanel, QueueView, SettingsView
│   │   ├── lib/                 # Tauri IPC client, native dialogs, readable labels & error mapping
│   │   ├── store/               # Zustand state (separated connectivity & event-listener state)
│   │   ├── styles/              # tokens.css (Light & Dark), globals.css
│   │   └── App.tsx              # Compact desktop chrome, resizable panels, drag-and-drop
│   └── src-tauri/
│       ├── capabilities/        # Minimal Tauri v2 ACL for main window (default.json)
│       ├── icons/               # App icon set (.ico, .png)
│       ├── src/lib.rs           # Async non-blocking IPC, dynamic runtime discovery, safe open/reveal
│       ├── src/media_server.rs  # Token-scoped loopback HTTP Byte-Range video server
│       ├── runtime.json         # Bundled local runtime pointer (dev/this-PC installs)
│       └── tauri.conf.json      # Bundle config (NSIS + MSI), strict CSP
├── data/
│   ├── presets/clean_grade.json # Production grading preset
│   └── profiles/                # Saved user color profiles & LUTs
├── benchmarks/                  # Phase 0–8 benchmark scripts & measured JSON results
├── tests/                       # 242 automated tests (Stage 0–9, Phase 2–8, Desktop & IPC)
├── scripts/
│   ├── env.ps1                  # Project-scoped cache & env vars on E:
│   ├── build_installer.ps1      # End-to-end test + frontend + Tauri installer build
│   └── make_test_clips.py       # Synthetic benchmark clip generator
├── docs/                        # Audits, CLI/IPC references, design spec, licences, stage reports
├── CLEANUP_REPORT.md            # Codebase cleanup & refactoring audit (1.46 GB recovered)
└── pyproject.toml               # Python package & pytest config
```

*(Ignored in Git: `.venv/`, `cache/`, `tmp/`, `work/`, `data/`, `models/`, `input/`, `output/`, `desktop/node_modules/`, `desktop/dist/`.)*

---

## AI Models & Licences

Model weights live locally in `E:\CreatorEngine\models\` and are not committed to Git. Full dependency and licence details are tracked in [`docs/LICENSES.md`](docs/LICENSES.md).

| Model | Purpose | Size | Provider | Licence | Default Status |
|---|---|---:|---|---|---|
| `face_detection_yunet.onnx` | Face detection & tracking | `232 KB` | OpenCV DNN | **MIT** | Active when tracking/face lighting needed |
| `pphumanseg_2023mar.onnx` | Fast portrait segmentation | `6.16 MB` | DirectML | **Apache-2.0** | Used in `creator` mode |
| `modnet.onnx` | High-detail portrait matting | `25.89 MB` | DirectML | **Apache-2.0** | Used in `cinematic` mode |
| `midas_v21_small_256.onnx` | Monocular depth map | `33.20 MB` | DirectML | **MIT** | Used in `cinematic` mode (depth blur) |
| `dncnn.onnx` | Optional luma denoiser | `2.30 MB` | DirectML | **MIT** | **Off by default** (`auto` only if `noise_sigma >= 1.50`) |
| `scunet_color_real_psnr.onnx` | Optional heavy denoiser | `76.94 MB` | **CPU only** | **MIT / Apache-2.0** | **Off by default** (excluded from `auto`; crashes DirectML `1.24.4`) |
| `realesrgan-x4plus` | Separate SR test only | ~`40 MB` | Vulkan | **MIT / BSD-3-Clause** | Unused by production engine (`0.19 fps`, `3,926 MB` VRAM) |

### Core Application Licences
- **Desktop & Rust:** Tauri 2, `tauri-plugin-dialog`, `serde`, `serde_json` (**MIT / Apache-2.0**); React 18, Zustand, Framer Motion, Radix Switch, Vite, TypeScript, Tailwind CSS (**MIT**); Lucide Icons (**ISC**).
- **Python runtime:** NumPy, PyAV, psutil (**BSD-3-Clause**); OpenCV headless (**Apache-2.0**); `onnxruntime-directml` (**MIT**).
- **Local FFmpeg note:** `C:\ffmpeg\bin\ffmpeg.exe` is **GPL-3.0** and used for **local development only**. Do **not** bundle GPL FFmpeg inside a proprietary redistributed installer; use PyAV/LGPL FFmpeg instead.

---

## Security & Privacy Model

- **Zero network calls / zero telemetry** in the product.
- **Minimal Tauri v2 ACL (`desktop/src-tauri/capabilities/default.json`):** Scoped strictly to `main` window (`core:default`, `core:event:allow-listen`, `core:event:allow-unlisten`, `core:window:allow-set-fullscreen`, `core:window:allow-is-fullscreen`, `core:window:allow-toggle-maximize`, `dialog:allow-open`).
- **Strict CSP:** `default-src 'self'; img-src 'self' data: blob: http://127.0.0.1:*; media-src 'self' blob: http://127.0.0.1:*; connect-src 'self' ipc: http://ipc.localhost; style-src 'self' 'unsafe-inline'`.
- **Loopback MediaServer:** Bound to `127.0.0.1:0`, random per-launch token, rejects `..`, non-GET/HEAD, unknown IDs, and non-media extensions.
- **Safe OS open/reveal:** `open_in_system` blocks executable extensions (`.exe`, `.bat`, `.cmd`, `.ps1`, `.vbs`, `.js`, `.msi`, etc.).
- **Source immutability:** Pipeline refuses when resolved output path equals input path and checks source SHA-256 integrity.

---

## Testing

```powershell
. E:\CreatorEngine\scripts\env.ps1
pytest E:\CreatorEngine\tests -v --tb=short
```

Latest verified run (commit `e6742e2`):
- **`242 passed in 69.06s`** across all test suites (`test_stage0.py`–`test_stage9.py`, `test_phase2.py`–`test_phase8.py`, `test_desktop_ipc.py`).
- Includes live end-to-end IPC v2 tests on real footage (`probe_files`, cached thumbnail generation, `preview_clip` with creative overrides, non-blocking mid-render `ping`, and live `job_cancel`).
- Desktop build verified with **0 TypeScript errors** and **0 Rust compiler warnings**.

---

## Known Limitations & Packaging Notes

1. **This-PC Installer:** The built `.exe` and `.msi` installers bundle `runtime.json` pointing to `E:\CreatorEngine\.venv\Scripts\python.exe` and `E:\CreatorEngine\models\`. Distributing to other Windows PCs requires bundling embeddable Python, wheels, selected models, and an LGPL FFmpeg build (see [`docs/PORTABLE_PACKAGING.md`](docs/PORTABLE_PACKAGING.md)).
2. **RTX 2050 4 GB not physically tested:** Memory usage is budgeted conservatively (`515 MB` peak measured in Phase 8 `creator` batch on RTX 3050 6 GB), but physical RTX 2050 validation has not been performed.
3. **Simulated 2D lighting (not physical 3D relighting):** Virtual Cinematographer presets use portrait mattes and estimated 2D illumination masks; they do not reconstruct 3D scene geometry.
4. **GPL FFmpeg for local dev only:** Replace the `ffmpeg` subprocess call in audio muxing / `preview_clip` trimming with PyAV or an LGPL FFmpeg binary before any commercial/public proprietary release.
5. **Interactive GUI click-through:** Programmatic install, launch, sidecar spawn, MediaServer binding, thumbnail creation, uninstall, and reinstall are verified; interactive mouse/keyboard checks (drag-and-drop gesture, OS dialogs, visual Light/Dark feel, and interactive A/V scrubbing sync) remain manual checks.

---

## Documentation Index

- [`docs/CLI_REFERENCE.md`](docs/CLI_REFERENCE.md) — Complete CLI flag reference
- [`docs/IPC_SCHEMA.md`](docs/IPC_SCHEMA.md) — IPC v2 JSON Lines specification
- [`docs/DESIGN.md`](docs/DESIGN.md) — Visual design system specification
- [`docs/LICENSES.md`](docs/LICENSES.md) — Dependency, binary, and model licence ledger
- [`docs/PRODUCTION_READINESS.md`](docs/PRODUCTION_READINESS.md) — Phase 8 production readiness report
- [`docs/PORTABLE_PACKAGING.md`](docs/PORTABLE_PACKAGING.md) — Roadmap for standalone Windows distribution
- [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) — End-user guide
- [`CLEANUP_REPORT.md`](CLEANUP_REPORT.md) — Full cleanup & refactoring report
- [`docs/TECHNICAL_AUDIT.md`](docs/TECHNICAL_AUDIT.md) — Original baseline audit
- [`docs/PHASE2_AUDIT.md`](docs/PHASE2_AUDIT.md) … [`docs/PHASE7_AUDIT.md`](docs/PHASE7_AUDIT.md) — Phase-by-phase engineering audits
- [`docs/reports/`](docs/reports/) — Stage 0–10 milestone reports
