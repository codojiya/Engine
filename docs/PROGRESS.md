# Creator Engine — Run Progress & Feature Status

Updated honestly after processing real phone footage in `E:\CreatorEngine\input\`.

- **Repo root**: `E:\CreatorEngine`
- **Python**: `3.13.5` (`E:\CreatorEngine\.venv`)
- **Design file**: `docs/DESIGN.md` (copied from `docs/cloudflare.design.md`)
- **Size limit**: `15 GB`
- **FFmpeg**: GPL-3.0 build (`C:\ffmpeg\bin\ffmpeg.exe`) — local dev only
- **Rust**: Reuses existing toolchain (`C:\Users\Birendra Archana\.rustup`), `CARGO_HOME` and `CARGO_TARGET_DIR` on `E:`
- **Models downloaded**: `face_detection_yunet.onnx` (MIT, 232,589 bytes, OpenCV Zoo); `realesrgan-ncnn-vulkan` v0.2.5.0 (MIT/BSD-3-Clause, separate test only)
- **Phase 2 audit & benchmark**: `docs/PHASE2_AUDIT.md`, `benchmarks/phase2_results.json`
- **Phase 3 audit & benchmark**: `docs/PHASE3_AUDIT.md`, `benchmarks/phase3_profile.json`, `benchmarks/phase3_results.json`
- **Phase 4 audit & benchmark**: `docs/PHASE4_AUDIT.md`, `benchmarks/phase4_p3_profile.json`, `benchmarks/phase4_results.json`
- **Phase 5 audit & benchmark**: `docs/PHASE5_AUDIT.md`, `benchmarks/phase5_native_parity.json`, `benchmarks/phase5_results.json`
- **Phase 6 audit & benchmark**: `docs/PHASE6_AUDIT.md`, `benchmarks/phase6_results.json`
- **Phase 7 audit & benchmark**: `docs/PHASE7_AUDIT.md`, `benchmarks/phase7_results.json`
- **Phase 8 consolidation & readiness**: `docs/PRODUCTION_READINESS.md`, `docs/CLI_REFERENCE.md`, `docs/IPC_SCHEMA.md`, `docs/PORTABLE_PACKAGING.md`, `benchmarks/phase8_results.json`
- **Project size**: `1,625.39 MB` (`1.59 GB` / `15 GB` limit)

## Phase 8 Status
- 4 production modes (`auto_enhance` default fast Phase 5 Native, `creator`, `cinematic`, `custom`): **PASS** (zero redundant seg/depth/neural inference)
- Persistent local settings (`data/settings.json`), canonical batch runner, cancellation, live progress events, export presets, `--pad-vertical` opt-in (off by default), `DnCNN` `auto` threshold `>= 1.50`: **PASS**
- Portable runtime diagnostics (`engine/portable.py`) & stable IPC v2 contract (`docs/IPC_SCHEMA.md`, `6/6` live check): **PASS**
- Sustained 4-video batch (`759` frames each, `1,518` total): `auto_enhance` **`58.83 fps`** (`1080p`: `42.59 fps`, `≤515 MB` VRAM); `creator` **`22.68 fps`** (`1080p`: **`15.94 fps`**, `≤515 MB` VRAM); `0` failures, `max_pts_error_s=0.0`, `48000 Hz`, source SHA-256 unchanged.
- Remaining pre-release items: desktop UI IPC v2 wiring & Tauri bundle, replace local GPL FFmpeg audio mux before public distribution, physical RTX 2050 & real `1080p` portrait clip validation.

## Phase 7 Status
- Native C++ cinema compositor (`apply_cinema_composite`, zero external DLLs, Q16 scaling fix + `MAE < 3.0` parity test): **PASS** (`5.7×–6.8×` faster than Phase 6 at `1080p`)
- New default `natural_creator` preset (luminance-protected white walls, deep black shirts, halo suppression, subtle face lighting): **PASS** (visually confirmed on both real clips in 4-way sheets — fixed grey walls, shoulder halos & milky blacks!)
- `PP-HumanSeg` vs `MODNet`: **PASS** (`PP-HumanSeg` visually indistinguishable in `natural_creator`, faster & lower VRAM `586–635 MB`)
- Improved `chest_up` `9:16` framing + honest `crop_quality_warnings`: **PASS**
- Honest perf note: `1080p` `natural_creator` measured `3.56–4.23 fps` under laptop thermal throttling (`~50%` of native fallback `7.17 fps` in the same run) — below the `10 FPS` target in measured throttled conditions.

## Phase 6 Status
- Portrait matting & depth ONNX (`MODNet` Apache-2.0 `35.9 ms` DX12, `PP-HumanSeg` Apache-2.0 `2.6 ms` DX12, `MiDaS-Small` MIT `3.9 ms` DX12): **PASS** (shared cached inference, adaptive stride, temporal EMA, zero errors, `≤ 1,087 MB` VRAM)
- Subject-aware 2D lighting + independent background control + 6 adaptive presets + matte-derived `body_lock` / `9:16` reframe: **PASS** (all 10 benchmark runs `issues: []`, `max_pts_error_s=0.0`, `48 kHz` preserved; 5-way videos & sheets saved under `output/compare_phase6/`)
- Honest visual & perf notes: `MODNet` hair separation is clean and `9:16` framing works well; however white-wall greying on backlit clips, faint `~2–3 px` shoulder halo on darkened walls, slightly milky shirt blacks, and Python `float32` compositing speed (`3.46–4.97 fps` `480p`, `0.48–0.62 fps` `1080p`) remain for Phase 7 native C++ compositing.

## Phase 5 Status
- Stabilized native C++ backend (quarter-res block-averaged motion gate, portable AVX2 dispatch, zero external DLLs, separable Gaussian 3×3/5×5 sharpen, exact `CleanGradeNode` CLAHE ordering): **PASS** (`creator_kernels.dll` imports only `KERNEL32.dll` + `msvcrt.dll`; `vid.mp4` `43.88 dB` / `WhatsApp` `41.71 dB` parity; `1080p` `creator` `19.83 fps`, `noise 0.587→0.462`, `mc 2.43→1.26` closing Phase 4 gap!)
- Lightweight ONNX DirectML integration (`onnxruntime-directml 1.24.4`, `DnCNN` MIT `2.29 MB`, `SCUNet-PSNR` MIT/Apache-2.0 `76.9 MB`): **PASS (evaluated honestly)** — `DnCNN` runs cleanly on DirectML (`9.4 fps`, `≤732 MB` VRAM) and dramatically improves heavy-noise footage (`ll360`: `5.99→1.09`), **but over-smooths clean/moderate real phone portraits** (`vid.mp4`, `WhatsApp`), so kept OFF by default. `SCUNet-PSNR` crashed natively on DirectML `1.24.4` and ran at `9.2 s/tile` on CPU (forced to CPU & excluded from `auto`).
- Selective neural planner (`engine/effects/neural_restoration.py`): **PASS** (skips clean clips automatically, VRAM guard, feathered `face_roi`, motion-gated anti-flicker, graceful fallback).
- Honest gaps: only 2 real clips (`480×864` & `848×480`); no real `1080p` window/lowlight/walking clips supplied; RTX 2050 4 GB not physically tested.

## Phase 4 Status
- Hardware-independent backend interface (`engine/pipeline/backends.py`: `auto` | `native_cpp` | `cpu_python`): **PASS**
- Fused OpenMP C++ kernel (`engine/native/creator_kernels.cpp` → `creator_kernels.dll`, `369,423 B`): **PASS** (`19.7×` faster pixel loop vs Python; `7.10×–11.60×` end-to-end `1080p` `creator` speedup)
- `1080p` `creator` throughput: **PASS** (`17.60 fps` throttled run / `40.96 fps` turbo run; cleared `10 FPS` & `15 FPS` milestones in both runs; `fast`: `20.17–44.37 fps`; `480p` `creator`: `64.26–89.49 fps`; `480p` `fast`: `73.83–136.35 fps`)
- Temporal shot-cut reset + plateau round-to-nearest denoiser + `black_lift` parity fix: **PASS** (`WhatsApp` `mc_residual` improved `11.80→11.67`, beating P3 `11.76`; `max_pts_error_s=0.0`, exact frames `220→220` / `329→329` / `120→120`, `48 kHz` preserved)
- Honest remaining notes: `synth_1080p` `native_cpp` has slightly higher noise/residual than `cpu_python` (`0.618` vs `0.481`, `mc 2.07` vs `1.33`); RTX 2050 4 GB not physically tested; no real `1080p` phone clip in `input/`.

## Phase 3 Status
- Profiling & OpenCL-vs-CPU decision: **PASS** (CPU SIMD 2.15–5.4× faster than OpenCL UMat due to transfer overhead)
- Noise regression fix (ablation-backed): **PASS** (`vid.mp4` noise `0.359→0.317`, `1080p` `0.587→0.481`, `WhatsApp` P2 `0.933→0.650`)
- Runtime profiles (`fast`, `creator`, `studio`): **PASS** (`1080p` `fast` `6.92 fps` / `7.36×`, `creator` `2.56 fps` / `2.72×`; `480p` `fast` `17.6 fps` / `4.43×`, `creator` `7.02 fps`)
- Creator Match Engine + `.cube` LUT: **PASS** (`engine/effects/creator_match.py`, verified end-to-end on `vid.mp4`)
- Honest remaining gap: `creator` `1080p` (`2.56 fps`) is still below `10–15 fps` target — needs native C++/CUDA or FFmpeg filter/LUT graph.

## Phase 2 Status
- Canonical PyAV streaming pipeline (`engine/pipeline/{nodes,analysis_pass,runner}.py`): **PASS** (`max_pts_error_s=0.0`, exact frame counts `220→220` / `329→329` / `120→120`, `48 kHz` preserved, `17×` less intermediate disk, auto-cleanup)
- Upgraded Clean Grade (`engine/effects/clean_grade.py`): **PASS** (black-border exclusion detected `[0,112,480,640]` on `vid.mp4`, highlight clip `23.56%→0.0%`)
- Intelligent restoration (`engine/effects/restoration.py`): **PASS** (adaptive deblock/denoise, confidence-gated deblur, Real-ESRGAN opt-in only)
- Face-aware simulated lighting (`engine/effects/face_lighting.py`): **PASS** (4 presets, clearly simulated 2D)
- Subject Lock (`engine/tracking/subject_lock.py`): **PASS** (tested on `vid.mp4` with simulated window light)
- Known bottleneck: CPU Python per-frame processing runs at `3.97 fps` (`480p`) / `0.94 fps` (`1080p`) — GPU shader / FFmpeg LUT offload recommended for Phase 3.

## Stage Status
| Stage | Name | Status | Report | Notes |
|---|---|---|---|---|
| 0 | Env check, layout, test clips, benchmark | PASS | `docs/reports/stage-0.md` | 38/38 tests passed |
| 1 | Decode, encode, audio passthrough, jobs, logs, CLI | PASS | `docs/reports/stage-1.md` | 22/22 tests passed; real clip probed & encoded via `h264_nvenc` |
| 2 | Core video & audio enhancement | PASS | `docs/reports/stage-2.md` | 14/14 tests passed; basic video + audio cleanup verified on real clip |
| 3 | Reference colour matching, LUTs, grading, profiles | PASS | `docs/reports/stage-3.md` | 30/30 tests passed; synthetic/unit verified only |
| 4 | Tracking, stabilise, reframe, export presets | PASS | `docs/reports/stage-4.md` | 22/22 tests passed; YuNet face tracking verified on real clip |
| 5 | Folder batch, queue, resume, auto QA engine | PASS | `docs/reports/stage-5.md` | 16/16 tests passed; real overlap decode/trim fixed & verified on real clip |
| 6 | Desktop app (Tauri 2 + React) | PARTIAL | `docs/reports/stage-6.md` | Frontend `dist/` builds cleanly (8/8 static tests); native `cargo tauri build` & interactive playback not built/verified |
| 7 | Multi-person, compression, lens, echo reduction | PASS (unit/synth) | `docs/reports/stage-7.md` | 9/9 tests passed; synthetic/unit only |
| 8 | Subject separation, depth, bokeh, relighting | PASS (unit/synth) | `docs/reports/stage-8.md` | 11/11 tests passed; fallback radial mask only (no neural matting/depth weights) |
| 9 | Motion deblur, upscale, face detail (off by default) | PASS (unit/synth) | `docs/reports/stage-9.md` | 24/24 tests passed; DSP/Lanczos fallback only (no neural SR/face-restore weights) |
| 10 | Installer, licence review, user docs | PARTIAL | `docs/reports/stage-10.md` | Docs, licences, packaging script complete; `.exe`/`.msi` installer not compiled |

## Honest Feature Status Matrix
Status labels: **working on real footage** | **synthetic only** | **placeholder** | **not built**

| Feature | Status | Details |
|---|---|---|
| Environment check & cache isolation (`env.ps1`, `env_check.py`) | **working on real footage** | Verified on machine, all caches/temps on `E:` |
| Probe media metadata (`probe.py`: codecs, duration, fps, colour, audio) | **working on real footage** | Verified on `WhatsApp Video 2026-12-26 at 10.01.32 PM.mp4` |
| End-to-end single command (`engine process <file> --enable-basic`) | **working on real footage** | Runs analyze → plan → YuNet face track → segmented render → audio cleanup → mux → verify |
| Segmented render with overlap decode/trim + CPU fallback (`queue_runner.py`) | **working on real footage** | 6 segments with `0.25 s` overlap decoded & trimmed, joined, single-stream audio muxed |
| NVENC hardware encode (`h264_nvenc`) | **working on real footage** | Used on real clip (`fallback_from: null`, peak VRAM `326 MB`) |
| Exposure, white balance, highlight recovery, denoise (`hqdn3d`), sharpen (`unsharp`) | **working on real footage** | Applied via FFmpeg `vf_chain` in `engine process --enable-basic` |
| Audio cleanup (highpass, `afftdn`, voice clarity EQ/comp, `loudnorm`) | **working on real footage** | Applied as one continuous stream during mux |
| Automatic diagnosis & plan builder (`build_auto_plan`) | **working on real footage** | Flagged `clipped_highlights` (12.12%) and `soft_focus` (68.2) on real clip |
| Output verification & source SHA-256 immutability (`verify_output`) | **working on real footage** | Source hash unchanged, duration delta `0.092 s`, audio & resolution preserved |
| YuNet face detection & `SubjectTracker` (`face_detection_yunet.onnx`, MIT) | **working on real footage** | 109 detections / 110 sampled frames, 1 continuous track |
| SQLite job store, JSONL logs, GPU mutex | **working on real footage** | Used during real clip processing |
| HDR → SDR tone mapping (`zscale` + `tonemap=hable`) | **synthetic only** | Not yet exercised on real HDR phone footage |
| VFR timestamp preservation (`-fps_mode passthrough`) | **synthetic only** | Real WhatsApp clip was CFR (`is_vfr: false`) |
| Rotated metadata auto-orientation | **synthetic only** | Real WhatsApp clip had `rotation: 0` |
| Reference colour matching, Lab transfer, skin-tone mask, `.cube` LUT, grading, profiles | **synthetic only** | Unit & FFmpeg `lut3d` tested on synthetic clips; not run on real clip yet |
| Optical-flow stabilisation, reframing crops, face exposure, export presets (Reels/Shorts/YT/LinkedIn) | **synthetic only** | Unit & synthetic clip tested; not run on real clip yet |
| Folder batch SHA-256 dedupe (`enqueue_folder`) & fallback policy (`apply_fallback_policy`) | **synthetic only** | Unit/temp-folder tested |
| Active-speaker tracking (`ActiveSpeakerTracker`) | **synthetic only** | Unit tested with synthetic dual-face detections |
| Deblocking (`apply_deblock`/`build_deblock_vf`), lens correction, chromatic aberration fix, echo DSP | **synthetic only** | Unit & synthetic clip tested |
| Aperture bokeh, FG/BG colour split, 6 lighting presets | **synthetic only** | Works on any `[0,1]` mask; currently uses radial elliptical fallback mask |
| Motion deblur (Wiener FFT), tiled Lanczos4 upscale, face detail micro-contrast | **synthetic only** | Classical DSP/Lanczos fallback, off by default |
| Body / person detection (`detect_bodies`) | **placeholder** | OpenCV 5.1 removed `HOGDescriptor`; returns `[]` (`none_model_required`) |
| Desktop UI (`desktop/src/App.tsx`) | **placeholder** | Builds cleanly (`vite build`), 5 screens exist, **but** live `<video>` playback, drag-drop handlers, profile dialogs, queue pause/retry buttons are disabled/unwired |
| Neural portrait matting / segmentation (MODNet/RVM) | **not built** | No ONNX weights downloaded |
| Neural monocular depth estimation | **not built** | No ONNX weights downloaded |
| Neural echo/dereverb, neural super-resolution, neural face restoration | **not built** | No ONNX weights downloaded |
| Native Tauri desktop executable / `.msi`/`.exe` installer | **not built** | `cargo tauri build` not run; `scripts/build_installer.ps1` only |
| Local offline `.woff2` font bundles (Inter, JetBrains Mono) | **not built** | CSS font stacks only |
