# Creator Engine — Phase 3 Audit & Performance Report

**Date:** 2026-12-27  
**Status:** Complete & committed on `main` (`E:\CreatorEngine`). Desktop frontend unchanged.  
**Hardware tested:** Intel i5-12450HX (8C/12T), 15.71 GB RAM, NVIDIA RTX 3050 6 GB Laptop GPU (`581.86`). **RTX 2050 4 GB was NOT physically tested** (only VRAM headroom `< 810 MB` measured).  
**1080p footage note:** No real 1080p 30 fps phone portrait clip was supplied in `input/`; synthetic `1920×1080` (`synth_h264_1080p_30fps.mp4`) was used strictly for throughput/memory validation.

---

## 1. Per-Operation Profiling (`benchmarks/phase3_profile.json`) **[Measured]**

### Median / p95 ms per frame (`1920×1080`, 30 frames)
| Operation | Median (ms) | p95 (ms) | Notes |
|---|---:|---:|---|
| `face_lighting` (Phase 2 float32) | `329.49` | `418.26` | **#1 bottleneck** → replaced w/ quarter-res mask + int16 |
| `sobel_sharpen_f32` (Phase 2) | `206.18` | `223.15` | **#2 bottleneck** → replaced w/ cored int16 + `THRESH_BINARY` |
| `temporal_denoise_f32` (Phase 2) | `178.11` | `222.43` | **#3 bottleneck** → replaced w/ quarter-res motion gate + SIMD `addWeighted` |
| `yunet_detect` (native 1080p) | `134.66` | `139.65` | **#4 bottleneck** → downscaled to max `640 px` + adaptive stride |
| `skin_mask` (Phase 2) | `35.63` | `37.39` | Replaced w/ half-res YCrCb + face-ROI chroma refine |
| `tone_lut_f32` | `34.56` | `37.69` | Replaced w/ `cv2.LUT` uint8 (**`2.56 ms` — 13.5× faster!**) |
| `clahe_lab` | `14.70` | `15.62` | Damped on noisy clips, runs on smoothed `L` |
| `hsv_ycrcb_lab_cvt` | `13.92` | `15.01` | — |
| `nvenc_encode` | `12.42` | `20.67` | GPU NVENC ASIC (**80.5 fps ceiling**) |
| `bilateral_d3` (CPU) | `7.74` | `9.80` | Disabled in `fast`/`creator` profiles |
| `decode_bgr` | `4.68` | `10.93` | PyAV multi-threaded decode |
| `face_mask_quarter_res` | `4.29` | `4.64` | Shared between `CleanGradeNode` & `FaceAwareLightingNode` |
| `gaussian_spatial_denoise` | `4.32` | `4.77` | — |
| `alloc_copy` | `2.61` | `3.04` | — |

### CPU vs OpenCL (`cv2.UMat`) Decision **[Measured]**
| Op (`1080p`) | CPU Median | OpenCL Median (+ upload/download) | Winner |
|---|---:|---:|---|
| `GaussianBlur` | **`4.32 ms`** | `17.50 + 2.95 + 2.94 = 23.39 ms` | **CPU (5.4× faster)** |
| `bilateralFilter(d=3)` | **`7.74 ms`** | `10.77 + 2.95 + 2.94 = 16.66 ms` | **CPU (2.15× faster)** |

**Decision:** Keep CPU OpenCV SIMD + `cv2.LUT` + NVENC ASIC encoding. Do **not** adopt OpenCL `UMat` or introduce extra heavy GPU frameworks.

---

## 2. Noise & Temporal Ablation Findings (`benchmarks/phase3_profile.json`) **[Measured]**

| Variant | `vid.mp4` `noise_sigma` | `vid.mp4` flat lap std | `vid.mp4` temp diff | `WhatsApp` `noise_sigma` | `WhatsApp` flat lap std | `WhatsApp` temp diff |
|---|---:|---:|---:|---:|---:|---:|
| `original` | `0.3541` | `4.9231` | `3.2794` | `0.5839` | `6.2289` | `12.5097` |
| `p2_full` | **`0.4734`** | **`6.1448`** | `3.3820` | **`0.9332`** | **`8.2877`** | `13.3209` |
| `no_sharpen` | `0.3989` | `5.1441` | `3.3152` | **`0.7714`** | **`7.0742`** | `13.1022` |
| `no_clahe` | `0.4241` | `5.9932` | `3.2292` | `0.8327` | `7.7857` | `12.7368` |
| `no_exposure_tone` | `0.4542` | `5.8060` | `3.2213` | `0.8673` | `7.7244` | `12.5439` |
| `no_face_lift` | `0.4586` | `6.0804` | `3.2867` | `0.9134` | `8.2209` | `13.1468` |
| `no_spatial_denoise` | `0.4738` | `6.1448` | `3.3823` | `0.9382` | `8.3222` | `13.3250` |
| `no_temporal_denoise` | `0.4700` | `6.1431` | **`3.4922`** | `0.9057` | `8.2442` | **`13.6514`** |

**Root causes confirmed:**
1. **#1 culprit: Sharpening** (boosted flat-region noise & Laplacian std sharply).
2. **#2 culprit: Un-damped CLAHE** (amplified grain in flat regions).
3. **#3 culprit: Exposure/tone curve slope**.
4. **Temporal denoise genuinely improved stability** (removing it increased temporal diff on both clips).

**Fixes implemented:**
- Deadband **coring** + **contrast-limited delta cap** (`±14`) + higher noise-adaptive edge gate in `CleanGradeNode`.
- **Noise-adaptive CLAHE** damped aggressively above `noise_sigma=0.30` and run on a `3×3` pre-smoothed `L` copy.
- Quarter-res motion-gated temporal denoise with fast OpenCV SIMD blending.

---

## 3. Phase 2 vs Phase 3 Benchmark (`benchmarks/phase3_results.json`) **[Measured]**

| Clip / Profile | Phase 2 FPS | Phase 3 FPS | Speedup | Total Time (s) | Process RSS (MB) | Peak VRAM (MB) | Inter Disk (MB) | Frames / PTS Err |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `vid.mp4` (`fast`) | `3.97` | **`17.60`** | **`4.43×`** | `15.08` | `95.3` | `504` | `2.43` | `220→220` / `0.0 s` |
| `vid.mp4` (`creator`) | `3.97` | **`7.02`** | **`1.77×`** | `34.97` | `136.4` | `624` | `2.59` | `220→220` / `0.0 s` |
| `WhatsApp` (`creator`) | `3.97` | **`7.03`** | **`1.77×`** | `50.61` | `142.5` | `617` | `6.10` | `329→329` / `0.0 s` |
| `1080p` (`fast`, synth*) | `0.94` | **`6.92`** | **`7.36×`** | `22.04` | `224.1` | `756` | `7.11` | `120→120` / `0.0 s` |
| `1080p` (`creator`, synth*) | `0.94` | **`2.56`** | **`2.72×`** | `52.76` | `210.8` | `807` | `7.41` | `120→120` / `0.0 s` |
| `1080p` (`studio`, synth*) | — | **`2.57`** | — | `53.77` | `236.5` | `728` | `7.42` | `120→120` / `0.0 s` |

### Noise & Motion-Compensated Temporal Quality (Phase 3) **[Measured]**
| Clip / Profile | `noise_sigma` (src → out) | Flat Laplacian Std (src → out) | MC Residual (src → out) |
|---|---:|---:|---:|
| `vid.mp4` (`fast`) | `0.359 → 0.286` *(↓20%)* | `4.63 → 4.02` *(↓13%)* | `3.12 → 2.91` *(smoother)* |
| `vid.mp4` (`creator`) | `0.359 → 0.317` *(↓12%)* | `4.63 → 4.55` *(↓2%)* | `3.12 → 3.10` *(smoother)* |
| `WhatsApp` (`creator`) | `0.603 → 0.650` *(vs `0.933` in P2!)* | `4.57 → 4.90` | `10.81 → 11.76` |
| `1080p` (`fast`, synth*) | `0.587 → 0.408` *(↓31%)* | `5.94 → 3.53` *(↓41%)* | `2.43 → 1.26` *(↓48%)* |
| `1080p` (`creator`, synth*) | `0.587 → 0.481` *(↓18%)* | `5.94 → 4.00` *(↓33%)* | `2.43 → 1.33` *(↓45%)* |

### Target Assessment (Honest)
- **Engineering target of `10–15 FPS` at `1080p` in `creator` mode:** **NOT YET MET** (`2.56 fps` measured in `creator`, `6.92 fps` in `fast`).
- **Why:** Python per-frame orchestration of `cv2.Sobel`, `int16` masked sharpening, `HSV` conversion, and `subject_aware_skin_mask` still runs sequentially on CPU. Reaching `15+ fps` at `1080p` requires moving the pixel kernel graph into compiled C++/CUDA or an FFmpeg native filter/3D-LUT pipeline (Phase 4 work).
- **Noise regression:** **FIXED** on `vid.mp4` and `1080p` (output noise and flat-region variance are now **lower than original**!), and reduced dramatically on `WhatsApp` (`0.933 → 0.650`).

---

## 4. Creator Match Engine & Profiles
- New module: `engine/effects/creator_match.py` (`CreatorMatchProfile`, `analyze_reference_image`, `build_creator_match_lut_u8`, `apply_creator_match_frame`, `export_match_cube_lut`, `CreatorMatchNode`).
- Verified end-to-end on `vid.mp4` (`220→220`, `6.45 fps`, exported reusable LUT `data/profiles/natural_warm_ref.cube`).
- CLI flags added: `--profile fast|creator|studio`, `--match-ref <image>`, `--match-intensity <0..1>`.

## 5. Comparison Outputs (`E:\CreatorEngine\output\compare_phase3\`)
- `vid_480x864_creator_original_vs_p3.mp4` & `vid_480x864_creator_fullres_sheet.png`
- `whatsapp_848x480_creator_original_vs_p3.mp4` & `whatsapp_848x480_creator_fullres_sheet.png`
- `vid_p3_creator_match.mp4`
- Reusable LUT: `data/profiles/natural_warm_ref.cube`

## 6. Remaining Limitations & Honesty Notes
- **Not genuine optical detail restoration:** Improvements remain traditional DSP / LUT / adaptive denoising / simulated 2D lighting — not neural hallucination or 3D relighting.
- **No real `1080p` 30 fps phone portrait clip** was available in `input/`.
- **RTX 2050 4 GB not physically tested** (peak measured VRAM stayed `< 810 MB`).
- Native `creator` `1080p` throughput (`2.56 fps`) still falls short of `10–15 fps`.
- Desktop frontend remains untouched per instructions.
