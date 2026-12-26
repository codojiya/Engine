# Creator Engine — Comprehensive Technical Audit

**Audit date:** 2026-12-26  
**Repository root:** `E:\CreatorEngine`  
**Code modified during audit:** None (strictly read-only audit + temporary benchmark script in `E:\CreatorEngine\tmp\audit_bench.py`, cleaned up after run).  
**Evidence convention:** Every claim is tagged as **[Measured]** (observed command/report output), **[Code]** (verified directly from source), or **[Assumption]** (inference not directly benchmarked).

---

## 1. Current Architecture

### 1.1 Project Directory Tree
**[Measured]** (excluding `.venv`, `node_modules`, `.git`, `__pycache__`, `cache`, `tmp`):

```text
E:\CreatorEngine\
├── AGENTS.md (1,140 B)
├── pyproject.toml (591 B)
├── README.md (976 B)
├── .gitignore (280 B)
├── benchmarks/
│   ├── bench_stage0.py (4,592 B)
│   └── stage0_results.json (1,962 B)
├── cli/
│   ├── __init__.py (38 B)
│   └── main.py (17,935 B)
├── data/
│   ├── creator_engine.db (28,672 B)
│   ├── logs/*.jsonl (6 job logs)
│   ├── presets/
│   │   └── clean_grade.json (469 B)
│   └── profiles/
│       ├── clean_cinema.json (359 B)
│       ├── crisp_podcast.json (348 B)
│       ├── natural.json (333 B)
│       └── warm_studio.json (354 B)
├── desktop/
│   ├── index.html, package.json, package-lock.json, vite.config.ts,
│   │   tsconfig.json, tailwind.config.js, postcss.config.js
│   ├── dist/ (built Vite production bundle: index.html, 297 KB JS, 13 KB CSS)
│   ├── src/
│   │   ├── main.tsx, App.tsx (16,699 B)
│   │   ├── lib/engine.ts (1,916 B)
│   │   ├── store/useAppStore.ts (3,955 B)
│   │   └── styles/{tokens.css, globals.css}
│   └── src-tauri/
│       ├── Cargo.toml, build.rs, tauri.conf.json
│       └── src/{main.rs, lib.rs}
├── docs/
│   ├── BUILD_PROMPT.md, DESIGN_PROMPT.md, DESIGN.md, cloudflare.design.md
│   ├── IPC_SCHEMA.md, LICENSES.md, PROGRESS.md, USER_GUIDE.md
│   └── reports/stage-0.md .. stage-10.md
├── engine/
│   ├── __init__.py, env_check.py (5,100 B)
│   ├── analysis/metrics.py (3,340 B)
│   ├── audio/{enhance.py (3,241 B), echo.py (814 B)}
│   ├── effects/
│   │   ├── basic_video.py (5,000 B)
│   │   ├── color_grade.py (7,618 B)
│   │   ├── lighting_depth.py (5,499 B)
│   │   ├── profiles.py (4,009 B)
│   │   ├── restore_advanced.py (4,724 B)
│   │   ├── restore_basic.py (2,549 B)
│   │   ├── samples.py (1,206 B)
│   │   └── stabilise.py (4,787 B)
│   ├── export/presets.py (1,772 B)
│   ├── jobs/{batch.py, gpu_lock.py, logger.py, queue_runner.py, store.py}
│   ├── media/{ffmpeg_io.py, hashes.py, probe.py}
│   ├── models/registry.py (2,172 B)
│   ├── planner/{auto_plan.py, plan.py}
│   ├── quality/qa_check.py (4,739 B)
│   └── tracking/{speaker.py, subject.py}
├── input/
│   ├── vid.mp4 (3,799,522 B)
│   └── WhatsApp Video 2026-12-26 at 10.01.32 PM.mp4 (2,523,474 B)
├── models/
│   ├── face_detection_yunet.onnx (232,589 B)
│   └── realesrgan-ncnn-vulkan/ (binary + ncnn .param/.bin weights, ~51 MB)
├── output/
│   ├── vid_enhanced.mp4 (+ .report.json)
│   ├── vid_rich_pop.mp4, vid_cinema_warm.mp4, vid_vivid_creator.mp4
│   ├── vid_natural_film.mp4, vid_natural_film_plus.mp4
│   ├── vid_clean_grade_tuned.mp4
│   ├── WhatsApp Video 2026-12-26 at 10.01.32 PM_enhanced.mp4 (+ .report.json)
│   └── compare/, compare_clean_grade/, compare_vid/, compare_vid_grade/, compare_vid_natural/, compare_vid_plus/
├── scripts/
│   ├── env.ps1, build_installer.ps1, make_test_clips.py
│   ├── make_comparisons.py, clean_grade_and_esrgan.py
│   ├── process_vid.py, grade_looks_vid.py, apply_clean_grade_preset.py
├── tests/test_stage0.py .. test_stage9.py (194 tests total)
└── work/
    ├── synthetic_clips/ (5 clips + manifest.sha256.json)
    ├── samples/stage2..stage9/
    ├── segments/73d1ae7204df/
    ├── clean_grade_run/
    └── clean_grade_tuned/
```

### 1.2 Top-Level Disk Footprint on `E:` **[Measured]**
| Folder | Size (MB) |
|---|---:|
| `work` | `737.36` |
| `cache` | `313.19` |
| `.venv` | `208.88` |
| `tmp` | `155.80` |
| `desktop` | `103.81` |
| `output` | `96.49` |
| `models` | `51.18` |
| `input` | `6.03` |
| `tests` | `0.86` |
| `engine` | `0.27` |
| `.git` | `0.25` |
| `docs` | `0.11` |
| `scripts` | `0.07` |
| `cli` | `0.04` |
| `data` | `0.03` |
| `benchmarks` | `0.01` |
| `.pytest_cache` | `0.02` |
| **Total** | **`1,674.39 MB` (~1.64 GB / 15 GB limit)** |

### 1.3 Technology Stack & Exact Installed Versions **[Measured]**
- **OS:** Windows 11 Home Single Language (`10.0.26300`, Build `26300`)
- **Hardware:** Intel Core i5-12450HX (8C/12T), 15.71 GB RAM, NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6144 MiB`, Compute Cap `8.6`, driver `581.86`, CUDA `13.0` reported by driver; `nvcc` not installed)
- **Python (`.venv`):** `3.13.5`
  - `creator-engine 0.1.0` (editable at `E:\CreatorEngine`)
  - `numpy 2.5.5`
  - `opencv-python-headless 5.1.0.95`
  - `psutil 7.2.2`
  - `pytest 9.2.0` (`colorama 0.4.6`, `iniconfig 2.3.1`, `packaging 26.4`, `pluggy 1.7.0`, `Pygments 2.21.1`)
  - `setuptools 84.2.1`, `pip 26.3.1`
- **External binaries:**
  - `ffmpeg` / `ffprobe` `N-122158-gb9078c0939-20251215` (`--enable-gpl --enable-version3`, local dev only)
  - `realesrgan-ncnn-vulkan.exe` `v0.2.5.0` (Vulkan portable binary)
- **Desktop toolchain:** `node v24.12.0`, `npm 11.6.2`, `pnpm 11.9.0`, `cargo 1.98.1`, `rustc 1.98.1`, `git 2.50.1.windows.1`
- **Not installed:** `PyTorch`, `TensorRT`, `onnxruntime` / `onnxruntime-gpu`, `mediapipe`.

### 1.4 Exact End-to-End Pipelines (Execution Order)
There are **two distinct execution paths** in the repo today **[Code]**:

**Path A — CLI `engine process <file> --enable-basic` (`cli/main.py:cmd_process`)**
1. Compute SHA-256 of source (`engine/media/hashes.py`).
2. `probe_media()` via `ffprobe` JSON (`engine/media/probe.py`).
3. `analyze_video_frames()` sampling 12 frames via OpenCV (`engine/analysis/metrics.py`).
4. `analyze_audio()` via FFmpeg `volumedetect` + `ebur128` (`engine/audio/enhance.py`).
5. `auto_quality_assess()` + `build_auto_plan()` (`engine/quality/qa_check.py`, `engine/planner/auto_plan.py`).
6. Build FFmpeg `vf_chain` (`build_stage2_vf_chain`) and `af_chain` (`build_audio_filter_chain`).
7. Create SQLite job record (`JobStore.create_job`) and JSONL logger (`JobLogger`).
8. Run YuNet face detection + `SubjectTracker` every 3rd frame (`_run_face_tracking`). *(Note: tracking results are logged only — NOT fed into video filters in `cmd_process`.)*
9. Acquire single-GPU mutex (`gpu_lock`).
10. Call `render_segmented_with_resume()`:
    - Split duration into segments (`segment_s=2.0`, `overlap_s=0.25`).
    - For each segment: decode padded window `[start - pad_before, end + pad_after]`, apply `vf_chain`, trim back to `[pad_before, pad_before + dur]`, reset PTS, encode with `h264_nvenc` (CPU fallback `libx264`).
    - Join segments with FFmpeg concat demuxer (`-c:v copy`).
    - Process audio as ONE continuous stream (`af_chain`, AAC 192k) and mux with `-shortest`.
11. `verify_output()` (source SHA-256 unchanged, video/audio stream present, duration delta ≤ 0.15 s, resolution match).
12. Save `<out>.report.json`.

**Path B — Preset Script `scripts/apply_clean_grade_preset.py` (`clean_grade.json`)**
1. Load `E:\CreatorEngine\data\presets\clean_grade.json`.
2. Probe source + extract per-frame `best_effort_timestamp_time` via `ffprobe`.
3. FFmpeg Pass 1 (CPU): `deblock` + `hqdn3d` → intermediate `libx264 -crf 10` MP4 (`pre_denoised.mp4`).
4. OpenCV decode ALL frames of both source MP4 and `pre_denoised.mp4` into RAM.
5. Compute per-frame luma `p1`, `p50`, `p99` + guardrails (`black_point_target`, `median_luma_range`, `highlight_p99_max`).
6. Per-frame CPU loop:
   - EMA-smoothed exposure gain
   - Sine S-curve (`s_curve_strength`)
   - Soft highlight knee roll-off (`highlight_p99_max`)
   - YuNet face detect **every frame** → feathered ellipse → EMA mask (`face_mask_smoothing`) → `face_lift_ev`
   - BGR → HSV saturation × `saturation` blended via YCrCb `skin_tone_mask()` (`skin_protect`)
   - Sobel edge-gated unsharp mask (`sharpen_amount`, `sharpen_edge_gate`)
   - Write each processed frame to disk as PNG (`work/clean_grade_tuned/out_png/frame_XXXX.png`).
7. Write `frames.ffconcat` with per-frame `duration` (repeats final frame entry — produces `N+1` frames!).
8. FFmpeg Pass 2: read `ffconcat`, encode video (`h264_nvenc -cq 18`), process original audio (`af_chain`, `-ar 48000`), mux to `output/vid_clean_grade_tuned.mp4`.
9. Re-decode final MP4 to measure output `p1/p50/p99`, export comparison video/stills/200% crop + JSON report.

### 1.5 Feature Implementation Status Matrix **[Code + Measured]**
| Category | Status | Notes |
|---|---|---|
| FFprobe metadata, VFR/rotation/HDR detection | **Implemented & real-clip tested** | Tested on `vid.mp4` (VFR) & WhatsApp clip |
| Source SHA-256 immutability guard | **Implemented & real-clip tested** | Verified on every run |
| SQLite job store, JSONL logs, GPU mutex | **Implemented & real-clip tested** | `data/creator_engine.db` |
| Segmented render w/ overlap decode/trim + resume | **Implemented & real-clip tested** | Fixed & verified on WhatsApp clip |
| Deblock, `hqdn3d`, exposure, WB, highlight curve, unsharp | **Implemented & real-clip tested** | FFmpeg filters |
| Audio cleanup (highpass, `afftdn`, EQ/comp, `loudnorm`) | **Implemented & real-clip tested** | `-43.9 → -19.5 LUFS` on `vid.mp4` |
| YuNet face detection & `SubjectTracker` | **Implemented & real-clip tested** | CPU inference on OpenCV 5.1 |
| `clean_grade.json` preset pipeline | **Implemented & real-clip tested** | Standalone script `scripts/apply_clean_grade_preset.py` (not wired into `cli/main.py` yet) |
| Real-ESRGAN tiled test (`realesrgan-ncnn-vulkan`) | **Implemented as standalone test only** | `scripts/clean_grade_and_esrgan.py`, not integrated into CLI |
| Lab colour match, `.cube` LUT, built-in profiles | **Implemented (unit/synthetic only)** | Not wired into `engine process` |
| Optical-flow stabilise, reframe crop, face exposure, export presets | **Implemented (unit/synthetic only)** | Not wired into `engine process` |
| Active speaker, lens undistort, CA fix, echo DSP | **Implemented (unit/synthetic only)** | Not wired into `engine process` |
| Aperture bokeh, FG/BG tint, 6 lighting presets | **Implemented (fallback radial mask only)** | No neural segmentation/depth |
| Motion deblur (Wiener FFT), tiled Lanczos4 upscale, face detail | **Implemented (classical DSP fallback, unit only)** | No neural weights |
| Body/person detection (`detect_bodies`) | **Stub / returns `[]`** | OpenCV 5.1 removed `HOGDescriptor` |
| Dehazing | **Not implemented** | No module exists |
| Desktop UI (`desktop/src/App.tsx`) | **Partial / UI shell** | Vite build passes; `<video>` playback, drag-drop, profile dialogs, queue pause/retry disabled; `cargo tauri build` never run |
| Neural matting / depth / dereverb / SR / face restore | **Not implemented** | No ONNX weights downloaded |

---

## 2. Video Processing

### 2.1 Decoding & Encoding **[Code]**
- **Decoding:** FFmpeg software decode (default in `ffmpeg_io.py`, `queue_runner.py`, and scripts). Hardware decode (`h264_cuvid`, `hevc_cuvid`) was benchmarked in Stage 0 (`stage0_results.json`) only and is **not** used by default in `transcode_passthrough` or `render_segmented_with_resume`.
- **Encoding:** `h264_nvenc` (`-preset p4 -cq 18|19|20 -pix_fmt yuv420p`) with automatic runtime fallback to `libx264` (`-preset fast -crf ...`) in `engine/media/ffmpeg_io.py` and `engine/jobs/queue_runner.py`. Intermediate pre-denoise in `apply_clean_grade_preset.py` uses `libx264 -crf 10 -preset fast`.
- **Colour tagging:** `-color_primaries bt709 -color_trc bt709 -colorspace bt709 -color_range tv`, bitstream VUI injection via `-bsf:v h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0`, and container atom via `-movflags +faststart+write_colr`.

### 2.2 CPU vs GPU Processing **[Code + Measured]**
| Stage / Operation | Runs On | Library / Backend |
|---|---|---|
| FFmpeg decode (`vid.mp4` H.264) | CPU | libavcodec |
| `deblock`, `hqdn3d`, `curves`, `colorbalance`, `eq`, `vibrance`, `unsharp` | CPU | FFmpeg libavfilter |
| Audio (`highpass`, `afftdn`, `equalizer`, `acompressor`, `loudnorm`) | CPU | FFmpeg libavfilter |
| `libx264` intermediate encode | CPU | libx264 |
| OpenCV decode, `skin_tone_mask`, Sobel, GaussianBlur, HSV, S-curve | CPU | OpenCV 5.1 / NumPy |
| YuNet face detection | **CPU** | OpenCV 5.1 graph engine ignores GPU target (`WARN: Targets are not supported`) |
| `h264_nvenc` / `hevc_nvenc` final encode | **GPU (NVENC ASIC)** | NVIDIA NVENC |
| `realesrgan-ncnn-vulkan` (separate test script only) | **GPU (Vulkan)** | ncnn + Vulkan |

### 2.3 Frame Formats, Colour Spaces, Bit Depths **[Code]**
- Input & output video: **8-bit `yuv420p`**, limited/TV range (`tv`), Rec.709 (`bt709`).
- Inside Python (`apply_clean_grade_preset.py`, `color_grade.py`): OpenCV decodes `yuv420p` → 8-bit **BGR** (`uint8`), converts to `float32` `[0, 1]` for curve/lift math, converts to 8-bit **HSV** (saturation) & 8-bit **YCrCb** (skin mask), back to 8-bit **BGR**, written as 8-bit RGB PNG, then re-converted to 8-bit **`yuv420p`** for NVENC.
- **No 10-bit / 16-bit internal pipeline** exists anywhere in the repo.
- HDR → SDR tone mapping (`zscale` + `tonemap=hable`) exists in `ffmpeg_io.py:build_hdr_to_sdr_filter()` but has **not** been tested on real HDR footage.

### 2.4 Frame Rates, Timestamps & Audio Sync **[Code + Measured]**
- `ffmpeg_io.py` and `queue_runner.py` pass `-fps_mode passthrough`.
- `process_vid.py` and `grade_looks_vid.py` preserved exact frame count (`220` → `220`) and VFR flag (`is_vfr: true`) on `vid.mp4`.
- `queue_runner.py` (used by `engine process` on WhatsApp CFR clip) produced `332` frames (`11.10 s`) vs source `329` frames (`11.008 s`, delta `0.092 s`) due to segment trim rounding.
- `apply_clean_grade_preset.py` used `ffconcat` with per-frame `duration` from `ffprobe` PTS, **but** repeated the last file line (standard ffconcat syntax quirk), resulting in **`221` output frames** instead of `220` (`avg_fps` reported as `13/1`).
- Audio sample rate: `engine process` omitted `-ar 48000`, so FFmpeg `loudnorm` resampled `48 kHz` → **`96 kHz`**. Later scripts (`process_vid.py`, `grade_looks_vid.py`, `apply_clean_grade_preset.py`) explicitly pass `-ar 48000` to keep `48 kHz`.

---

## 3. Enhancement Algorithms

Every implemented enhancement below is classified as **Traditional image/signal processing (DSP)** or **AI / Neural**.

| Operation | Source File | Type | Algorithm & Key Params | Limitations |
|---|---|---|---|---|
| **Denoising** | `engine/effects/basic_video.py`, `scripts/*.py` | Traditional | FFmpeg `hqdn3d=ls:cs:lt:ct` (temporal+spatial); OpenCV `fastNlMeansDenoisingColored` (frame preview only) | `hqdn3d` smears fine motion if spatial/temporal too high; NLM is CPU-heavy & unused in full video renders |
| **Deblocking** | `engine/effects/restore_basic.py`, `scripts/*.py` | Traditional | FFmpeg `deblock=filter=strong:block=8:alpha:beta`; OpenCV `bilateralFilter` (`apply_deblock`) | Bilateral saturates on extreme >60-level block jumps; FFmpeg `deblock` operates on fixed 8×8 grid |
| **Sharpening** | `engine/effects/basic_video.py`, `scripts/apply_clean_grade_preset.py` | Traditional | FFmpeg `unsharp=5:5:amt:5:5:0.0`; Python Sobel edge-gated unsharp (`edge_gate=22.0`, `sigma=1.0`, `sharpen_amount=0.30`) | Cannot invent missing detail; edge gate is static gradient threshold (no texture/noise adaptivity) |
| **Deblurring** | `engine/effects/restore_advanced.py` | Traditional | Regularized Wiener FFT linear motion deconvolution (`_motion_psf`, `nsr=0.025`) | Circular FFT (border ringing possible); requires known `angle_deg`/`kernel_len`; **not wired to CLI**; no neural deblur |
| **Dehazing** | **None** | **Not implemented** | — | No dehazing algorithm exists anywhere |
| **Exposure correction** | `engine/effects/basic_video.py`, `scripts/apply_clean_grade_preset.py` | Traditional | FFmpeg `eq=gamma:brightness`; Python `f * 2^ev` with EMA-smoothed `p50` luma target | Global gain can push highlights/noise; no HDR multi-exposure fusion |
| **White balance** | `engine/analysis/metrics.py`, `engine/effects/basic_video.py` | Traditional | Grey-world channel-mean ratio clamped `[0.7, 1.4]` → FFmpeg `colorchannelmixer` | Grey-world fails on strongly colored scenes/backgrounds; unused in `apply_clean_grade_preset.py` |
| **Color grading** | `engine/effects/color_grade.py`, `scripts/*.py` | Traditional | FFmpeg `curves`, `colorbalance`, `eq`, `vibrance`; Python Reinhard Lab match, sine S-curve, shadow/highlight masks, filmic roll-off, `.cube` 3D LUT | 8-bit processing introduces slight banding under heavy curves; Lab match not wired into CLI |
| **Skin-tone preservation** | `engine/effects/color_grade.py` | Traditional | YCrCb fixed box (`Cr∈[133,173], Cb∈[77,127]`) + Gaussian blur `k=15`, clipped `[0,1]` | Fixed box can miss darker/warmer/cooler lighting skin tones and catch beige walls/wood |
| **Lighting correction** | `engine/effects/lighting_depth.py` | Traditional | 6 parametric gradient/Sobel masks (`sunlight`, `window`, `studio`, `golden_hour`, `fill`, `rim`) | **Fallback radial elliptical mask only**; no real scene depth/normals |
| **Face enhancement** | `engine/effects/restore_advanced.py`, `engine/effects/stabilise.py` | Traditional | Localized feathered ellipse exposure lift (`apply_face_exposure`) + high-pass micro-contrast (`apply_face_detail_restore`, OFF by default) | Not generative; cannot restore lost facial detail |
| **Face detection / tracking** | `engine/tracking/subject.py`, `engine/tracking/speaker.py` | **AI (detection)** + Traditional (tracking) | **YuNet ONNX** CNN detector (`cv2.FaceDetectorYN`); IoU+centroid `SubjectTracker`; mouth-diff `ActiveSpeakerTracker` | YuNet runs CPU-only on OpenCV 5.1; `detect_bodies` returns `[]` |
| **Stabilization** | `engine/effects/stabilise.py` | Traditional | Shi-Tomasi + Lucas-Kanade optical flow + `estimateAffinePartial2D` + moving-average trajectory smoothing + `warpAffine` reflect border | **Not wired into CLI**; no rolling-shutter correction |
| **AI Upscaling (test only)** | `scripts/clean_grade_and_esrgan.py` | **AI** | `realesrgan-ncnn-vulkan` (`realesrgan-x4plus`, 4× tiled `-t 256`, downscaled back to native w×h, blended 25%/50%) | **~5.2 s/frame** (474.6 s for 91 frames); peak VRAM `3926 MB`; separate script only |

---

## 4. Preset Implementation

### 4.1 `Natural Film+` (`scripts/grade_looks_vid.py` ad-hoc run)
- **Single-pass FFmpeg filter graph (CPU, encoded by `h264_nvenc -cq 19`):**
  ```text
  deblock=filter=strong:block=8:alpha=0.12:beta=0.07,
  hqdn3d=1.4:1.0:4.0:3.0,
  curves=all='0/0 0.16/0.14 0.5/0.51 0.80/0.79 0.94/0.92 1/0.985',
  colorbalance=rm=0.022:gm=0.004:bm=-0.018:rh=0.0:gh=0.0:bh=0.0,
  eq=contrast=1.09:saturation=1.24:gamma=1.01,
  vibrance=intensity=0.22,
  unsharp=5:5:0.30:5:5:0.0
  ```
- **Audio:** `highpass=f=80.0, afftdn=nr=10.0:nf=-25, equalizer=f=2800:width_type=o:width=1.5:g=2.8, acompressor=threshold=-18dB:ratio=2.5:attack=10:release=120, loudnorm=I=-16.0:TP=-1.5:LRA=11` (`-ar 48000`, AAC 192k).
- **Mathematically:** Fixed global piecewise-linear tone curve + midtone warm RGB shift (`+2.2% R, +0.4% G, -1.8% B`) + multiplicative contrast `1.09` around midpoint + **unmasked global** saturation `1.24` + vibrance `0.22` + **unmasked global** unsharp `0.30`. No skin mask, no highlight cap, no face lift.

### 4.2 `Clean Grade` (`data/presets/clean_grade.json` + `scripts/apply_clean_grade_preset.py`)
- **Stored JSON values:** `black_point_target=20` (accept `[18,22]`), `median_luma_range=[135,150]`, `highlight_p99_max=250`, `s_curve_strength=0.10`, `saturation=1.10`, `skin_protect=0.70`, `face_lift_ev=0.20`, `face_mask_smoothing=0.20`, `sharpen_amount=0.30`, `sharpen_edge_gate=22.0`, `audio_sample_rate=48000`, `nvenc_cq=18`.
- **Sequence:**
  1. FFmpeg `deblock=filter=strong:block=8:alpha=0.12:beta=0.07,hqdn3d=1.4:1.0:4.0:3.0` → `libx264 -crf 10`.
  2. Guardrail-checked `black_point_target` (skipped on `vid.mp4` because `25.9%` near-black pixels).
  3. EMA-smoothed exposure (`0.88 * prev + 0.12 * curr`, capped `±0.18 EV`).
  4. Analytical sine S-curve: `f' = f - (0.10 * 0.35) * sin(2πf)`.
  5. Hyperbolic soft highlight knee above `0.88` targeting `cap = 250/255 = 0.9804`: `rolled = 0.88 + span * over / (over + span)`.
  6. Temporally smoothed (`α=0.20`) YuNet ellipse face lift: `lifted = f * 2^(0.20 * 0.65)`.
  7. HSV saturation `×1.10` **blended via YCrCb skin mask** (`skin_protect=0.70` → effective skin multiplier `≈ 1.03`).
  8. Sobel edge-gated unsharp (`mag > 22`, `amount=0.30`).
  9. Same audio chain (`-ar 48000`), encoded `h264_nvenc -cq 18`.
- **Mathematical difference vs Natural Film+:**
  - `Clean Grade` has **no warm colorbalance shift** (neutral skin), **skin-protected saturation** (`1.03` on skin vs `1.24`+vibrance in Natural Film+), a **soft asymptotic highlight shoulder** (prevents blowout), **localized face lift**, and **edge-gated sharpening** (avoids flat-area dots).

### 4.3 Other Existing Presets / Profiles (`data/profiles/*.json`, all `enabled_by_default: false`, **not wired into CLI**)
| Profile | contrast | shadows | highlights | saturation | rolloff | film_style | grain | skin_protect |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `natural` | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `none` | `0.00` | `0.70` |
| `warm_studio` | `0.12` | `0.05` | `-0.06` | `0.08` | `0.20` | `warm_film` (`B-0.025, G+0.005, R+0.03`) | `0.05` | `0.70` |
| `clean_cinema` | `0.22` | `-0.05` | `-0.12` | `-0.05` | `0.45` | `cool_cinema` (`B+0.03, G+0.005, R-0.025`) | `0.12` | `0.70` |
| `crisp_podcast` | `0.15` | `0.04` | `-0.04` | `0.05` | `0.15` | `crisp_neutral` | `0.00` | `0.70` |

*Export presets (`engine/export/presets.py`):* `default_h264`, `reels` (`1080×1920`), `shorts` (`1080×1920`), `youtube` (`1920×1080`), `youtube_4k` (`3840×2160`, `hevc_nvenc`), `linkedin` (`1920×1080`). No `.cube` LUT files are shipped in `data/`.

---

## 5. AI Models

| Model | File / Source | Precision / Input | VRAM (Measured) | Loading / Unloading | Temporal Consistency | Licence |
|---|---|---|---|---|---|---|
| **YuNet Face Detector** (`2023mar`) | `E:\CreatorEngine\models\face_detection_yunet.onnx` (`232,589 B`, `opencv/opencv_zoo`) | FP32 ONNX, dynamic `setInputSize((w, h))` | `0 MB` GPU (**runs CPU-only** on OpenCV 5.1) | Singleton lazy-load in `engine/tracking/subject.py`; never unloaded | `SubjectTracker` IoU+centroid IDs; EMA mask (`α=0.20`) in `apply_clean_grade_preset.py` | **MIT** |
| **Real-ESRGAN `x4plus`** (standalone test only) | `E:\CreatorEngine\models\realesrgan-ncnn-vulkan\` (`v0.2.5.0`, zip `45.47 MB`) | ncnn FP16/FP32 Vulkan, tiled `-t 256` (`4×` upscale) | **`3926 MB` peak** [Measured] | External subprocess invoked per folder; exits/frees VRAM after batch | **None** (single-frame inference; blended 25%/50% over temporally denoised frames) | **MIT** (wrapper) / **BSD-3-Clause** (weights & ncnn) |
| `portrait_matte`, `monocular_depth`, `upscale_x2`, `face_restore` | Registry entries only in `engine/models/registry.py` | Not present | Not measured (budgeted `< 4 GB`) | Not downloaded | — | Pending review (`face_restore` flagged `commercial_ok=False`) |

---

## 6. Current Performance **[Measured]**

### 6.1 Test Clip & Outputs (`E:\CreatorEngine\input\vid.mp4`)
| Artifact | Resolution | FPS (`avg_frame_rate`) | Frames | Codec | Size | Bitrate |
|---|---|---|---:|---|---:|---:|
| Input `vid.mp4` | `480×864` | `9900000/764101` (`~12.96`, VFR) | `220` | `h264` | `3.80 MB` | `1.79 Mbps` |
| `vid_natural_film_plus.mp4` | `480×864` | `309375/23843` (`~12.98`, VFR) | `220` | `h264` | `3.34 MB` | `1.57 Mbps` |
| `vid_clean_grade_tuned.mp4` | `480×864` | `13/1` | **`221`** | `h264` | `3.37 MB` | `1.58 Mbps` |

### 6.2 Stage-by-Stage Benchmark (`vid.mp4`, 220 frames) **[Measured]**
*(Temporary benchmark script `tmp/audit_bench.py`, `psutil` + `nvidia-smi` polled every 100 ms; system total RAM 15.71 GB.)*

| Pipeline Stage | Elapsed (s) | Throughput (FPS) | Peak VRAM (MB) | Peak GPU % | Avg / Peak CPU % | Peak Sys RAM (GB) |
|---|---:|---:|---:|---:|---:|---:|
| `ffprobe` metadata | `0.0792` | `2,777.6` | `0.0` | `0.0%` | `0.0 / 0.0%` | — |
| `Natural Film+` full FFmpeg render (`h264_nvenc` + audio) | **`2.8003`** | **`78.56`** | **`104.0`** | `1.0%` | `62.5 / 87.8%` | `11.89` |
| `Clean Grade` Pass 1: `deblock+hqdn3d` (`libx264 crf=10`) | `1.1357` | `193.71` | `0.0` | `1.0%` | `69.8 / 100.0%` | `11.84` |
| `Clean Grade` OpenCV decode (220 frames) | `0.6062` | `362.94` | `0.0` | `0.0%` | `19.9 / 39.7%` | `11.98` |
| `Clean Grade` YuNet face detect (220 frames, CPU) | `4.9058` | `44.84` | `0.0` | `0.0%` | `59.6 / 91.2%` | `12.07` |
| `Clean Grade` CPU grade + skin mask + Sobel + blur | `6.0082` | `36.62` | `0.0` | `0.0%` | `34.7 / 63.0%` | `12.07` |
| `Clean Grade` PNG disk write (220 PNGs, **`43.5 MB`**) | `2.5981` | `84.68` | `0.0` | `0.0%` | `28.0 / 52.4%` | `12.18` |
| Full `apply_clean_grade_preset.py` end-to-end (incl. Pass 2 encode + compare exports) | **`52.0`** *(prior task log)* | `~4.2` | — | — | — | — |
| `Real-ESRGAN x4plus` (91 frames of `848×480` WhatsApp clip, `-t 256`) | **`474.612`** *(prior report)* | **`0.19`** | **`3,926.0`** | `100%` | — | — |

- **Intermediate disk usage:** `clean_grade` writes `4.72 MB` (`pre.mp4`) + `43.5 MB` (220 PNGs) per 17-second `480×864` clip (`work/` currently holds **`737.36 MB`** total of uncleaned intermediates).
- **Stage 0 reference (`1080p` 4s synthetic):** `decode_h264_cpu` `554.7 fps`, `decode_h264_cuvid` `202.1 fps`, `h264_nvenc` `154.4 fps` (`426 MB` VRAM), `libx264` `97.5 fps`.

---

## 7. Output Quality Analysis (`vid.mp4`: Original vs Natural Film+ vs Clean Grade)

### 7.1 Quantitative Measurements **[Measured]**
| Metric | Original | Natural Film+ | Clean Grade |
|---|---:|---:|---:|
| `p1` avg (0–255) | `0.00` | `0.00` | `0.00` |
| `p50` avg (median luma) | `127.00` | `126.00` | `129.80` |
| `p99` avg (highlights) | `251.91` | `254.38` | **`236.57`** |
| Highlight clip % (`≥250`) | `17.768%` | `24.918%` | **`0.06%`** |
| Shadow clip % (`≤5`) | `25.926%` | `25.926%` | `25.926%` |
| Colour cast strength | `0.0120` | `0.0289` | `0.0166` |
| Noise sigma (Immerkaer) | `0.287` | `0.329` | **`0.284`** |
| Sharpness (Laplacian var) | `191.96` | `234.75` | **`235.59`** |

### 7.2 Qualitative & Visual Assessment **[Measured from 200% NN crop uploaded by user + code analysis]**
- **Facial detail retention:** Both processed versions look crisper on glasses frame, eyebrows, lips, and beard edges than `Original`, **but** this is **edge-contrast enhancement (sharpening + tone curve)**, not genuine optical detail restoration (no new texture is reconstructed).
- **Skin colour accuracy:** `Natural Film+` shifts skin slightly too orange-red (unmasked `colorbalance` + `sat=1.24` + `vibrance=0.22`). `Clean Grade` preserves neutral, lifelike skin via `skin_tone_mask()` (`skin_protect=0.70`), though slightly cool/flat compared to Natural Film+.
- **Noise reduction & compression artifacts:** Both reduce 8×8 blocking via `deblock` + light `hqdn3d`; `Clean Grade` achieves lower measured noise (`0.284` vs `0.287` original) because its sharpen is Sobel edge-gated.
- **Haze:** Slight haze reduction comes strictly from S-curve contrast — **no dedicated dehazing exists**.
- **Motion blur:** **Unchanged** (no motion deblur enabled).
- **Highlight clipping:** `Natural Film+` **worsened** clipping (`17.77% → 24.92%`); `Clean Grade` **fixed** clipping (`17.77% → 0.06%`, `p99=236.57`).
- **Oversharpening:** Mild and controlled on `Clean Grade` (`0.30` edge-gated); no harsh halos visible in the 200% crop.
- **Temporal flickering:** **Not formally re-measured on `vid.mp4`**. On the WhatsApp 3s clip, frame-to-frame abs diff stayed stable across `original` (`12.37`), `cleaned_graded` (`12.64`), `ai_blend_low` (`12.57`), and `ai_blend_medium` (`12.51`) **[Measured]**.

### 7.3 Core Honesty Verdict
Improvements in `Natural Film+` and `Clean Grade` come from **traditional deblocking, temporal denoise, tone-curve contrast, highlight roll-off, colour balance, saturation, and edge-gated sharpening** — **NOT** genuine AI detail restoration. Only the standalone `Real-ESRGAN` test performed neural hallucination/upscaling, and at `5.2 s/frame` (`3926 MB` VRAM).

---

## 8. Bottlenecks & Technical Debt

1. **Multi-pass disk I/O in `apply_clean_grade_preset.py` [Code + Measured]:** Writes an intermediate `libx264 crf=10` MP4 (`4.72 MB`), decodes all frames into RAM twice (source + pre), writes 220 PNGs (`43.5 MB`) to disk, then re-reads via `ffconcat` into NVENC. Replacing PNG disk round-trips with a raw BGR24 stdin pipe to FFmpeg would eliminate ~2.6+ s per 17s clip and tens of MB of disk churn (much bigger at 1080p/4K).
2. **`ffconcat` frame-count off-by-one bug [Measured]:** Repeating the last PNG entry turns `220` source frames into `221` output frames (`avg_fps=13/1`).
3. **Unnecessary Python per-frame CPU overhead [Measured]:** `skin_tone_mask()` + `Sobel` + `GaussianBlur` + `float32` trig (`sin(2πf)`) runs at `36.6 fps` on `480×864` (~`6–8 fps` at `1080p` **[Assumption]**). Converting the S-curve + highlight knee to a 256-entry LUT (or running in FFmpeg `curves`/`lut3d`) would be an order of magnitude faster.
4. **YuNet runs on every frame on CPU [Measured]:** `4.91 s` (`44.8 fps`) for 220 frames of `480×864` because OpenCV 5.1 ignores GPU targets (`setPreferableTarget`). Running YuNet every 3rd–5th frame with tracker/EMA interpolation cuts this 3–5× immediately.
5. **Redundant / uncleaned `work/` artifacts [Measured]:** `work/` has grown to **`737.36 MB`** (`clean_grade_run`, `clean_grade_tuned`, `segments`). No automatic cleanup policy exists.
6. **Disconnected codebase vs ad-hoc scripts [Code]:** `clean_grade.json` lives in `scripts/apply_clean_grade_preset.py` instead of `engine/` + `cli/main.py`; `engine/effects/{color_grade,stabilise,restore_basic,lighting_depth,restore_advanced}.py` are mostly unit-tested modules not wired into `engine process`.
7. **`loudnorm` sample-rate quirk in `cli/main.py` / `queue_runner.py` [Measured]:** Missing `-ar <src_rate>` causes FFmpeg `loudnorm` to silently upsample `48 kHz` → `96 kHz`.
8. **8-bit YUV→BGR→HSV→YCrCb→BGR→YUV round-trips [Code]:** Repeated 8-bit quantization can introduce banding on smooth gradients.
9. **Fixed-box YCrCb skin mask [Code]:** Can miss skin under warm/cool casts or include beige backgrounds.
10. **GPL-3.0 FFmpeg binary [Measured]:** Local dev only; must switch to LGPL or user-provided FFmpeg before external distribution.
11. **Desktop shell incomplete [Code]:** `desktop/src/App.tsx` lacks live `<video>` playback, drag-drop handlers, profile CRUD dialogs, and queue pause/retry wiring; `cargo tauri build` has not been run.
12. **Segment trim rounding [Measured]:** `queue_runner.py` produced `332` frames vs `329` on the 30 fps WhatsApp clip (`+0.092 s`).

---

## 9. Relevant Source Code Index

Key implementation files (all under `E:\CreatorEngine\`):
- **CLI & end-to-end orchestrator:** `cli/main.py` (`cmd_analyze`, `cmd_render`, `cmd_process`, `run_sidecar`)
- **Media I/O & probe:** `engine/media/probe.py`, `engine/media/ffmpeg_io.py`, `engine/media/hashes.py`
- **Segmented render & resume:** `engine/jobs/queue_runner.py` (`plan_segments`, `render_segmented_with_resume`)
- **Analysis & auto-plan:** `engine/analysis/metrics.py`, `engine/planner/auto_plan.py`, `engine/planner/plan.py`
- **Video & audio effects:** `engine/effects/basic_video.py`, `engine/effects/color_grade.py`, `engine/effects/restore_basic.py`, `engine/effects/restore_advanced.py`, `engine/effects/lighting_depth.py`, `engine/effects/stabilise.py`, `engine/audio/enhance.py`, `engine/audio/echo.py`
- **Tracking & models:** `engine/tracking/subject.py`, `engine/tracking/speaker.py`, `engine/models/registry.py`
- **Presets & profiles:** `data/presets/clean_grade.json`, `data/profiles/*.json`, `engine/effects/profiles.py`, `engine/export/presets.py`
- **Run scripts (not yet consolidated into `engine/`):** `scripts/apply_clean_grade_preset.py`, `scripts/grade_looks_vid.py`, `scripts/process_vid.py`, `scripts/clean_grade_and_esrgan.py`
- **Desktop shell:** `desktop/src/App.tsx`, `desktop/src/store/useAppStore.ts`, `desktop/src/lib/engine.ts`, `desktop/src/styles/tokens.css`, `desktop/src-tauri/src/lib.rs`
- **QA suite:** `tests/test_stage0.py` .. `tests/test_stage9.py` (194 tests passed on last full run)
