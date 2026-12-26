# Creator Engine — Phase 4 Audit: Native Accelerated Runtime

**Date:** 2026-12-27  
**Status:** Complete & tested (`E:\CreatorEngine`). Desktop frontend (`desktop/`) unchanged.  
**Hardware tested:** Intel Core i5-12450HX (8C/12T), 15.71 GB RAM, NVIDIA GeForce RTX 3050 6 GB Laptop GPU (driver `581.86`). **RTX 2050 4 GB was NOT physically tested** (peak measured VRAM `464–546 MB`).  
**1080p footage note:** No real `1080p` 30 fps phone portrait clip exists in `E:\CreatorEngine\input\`; synthetic `1920×1080` (`synth_h264_1080p_30fps.mp4`) was used strictly for throughput, memory, and parity benchmarking.

---

## 1. Architecture & Backends

A hardware-independent `FrameBackend` interface was introduced in `engine/pipeline/backends.py` with identical configuration and output semantics, orchestrated from Python:

- **`native_cpp` (default when DLL loads):** `engine/native/creator_kernels.cpp` compiled via local MinGW-w64 `g++` (GCC `16.2.0`, `w64devkit`) with `-O3 -shared -fopenmp -mavx2 -static-libgcc -static-libstdc++` → `engine/native/creator_kernels.dll` (`369,423 B`). Zero Python per-pixel loops; pre-allocated reusable buffers; fused Pass 1 (motion-gated temporal denoise + combined tone/WB/warmth LUT + quarter-res bilinear face lift + integer BT.601 YCrCb subject-aware skin-protected luma-preserving saturation) + optional Pass 2 (3×3 Sobel edge-gated, deadband-cored, contrast-limited sharpen).
- **`cpu_python` (fallback):** Preserved Phase 3 OpenCV SIMD / Python backend.
- **`auto`:** Selects `native_cpp` when `creator_kernels.dll` loads cleanly, else falls back transparently to `cpu_python`.
- **OpenCL `UMat`:** Remains disabled (Phase 3 measured CPU SIMD `2.15–5.4×` faster than OpenCL after transfer overhead).
- **CLI flag:** `engine process --backend auto|native_cpp|cpu_python` added to `cli/main.py`.
- **CUDA / `nvcc`:** Not installed on this machine; no heavy GPU frameworks (PyTorch/TensorRT) were installed because fused OpenMP C++ + NVENC already exceeded the `10 FPS` and `15 FPS` targets.

### Temporal Processing Improvements
- **Shot-transition detection & reset:** `frame_mean_diff_fast()` checks a `4×4`-subsampled grid; mean abs diff `> 28.0` resets temporal blending immediately (`shot_cut_reset=1`) to eliminate cross-cut ghosting. Counter reported as `shot_cuts_detected`.
- **Local 3-tap motion diff & plateau:** In `process_frame_fused`, motion diff averages `(x-1, x, x+1)` horizontally so isolated noise spikes don't defeat the motion gate, applies a full-strength plateau below `0.375 × motion_thresh` (`~6.0`), and uses symmetric round-to-nearest integer blending instead of floor-biased `>> 8`.
- **Quarter-res EMA face mask reuse:** Quarter-resolution mask is computed once per frame and shared between native face lift and `FaceAwareLightingNode`.
- **Parity fix:** Fixed a subtle omission in `runner.py` where `native_cpp` initially hardcoded `black_lift=0.0` instead of reusing `grade_node._compute_guardrails(...)`.

---

## 2. Fresh Phase 3 Profiling (`benchmarks/phase4_p3_profile.json`) **[Measured]**

### Actual Phase 3 Python pixel-loop bottlenecks (median / p95 ms per frame)
| Clip / Profile | `temporal_denoise` | `combined_cv2_lut` | `clahe_lab` | `face_lift_int16` | `hsv_sat_lut` | `skin_mask_blend` | `cored_sobel_sharpen` | Total Pixel Loop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1080p` `fast` | `10.24 / 12.44` | `4.91 / 6.65` | `0.00` | `0.00` | `8.61 / 10.60` | **`94.38 / 204.16`** | `0.00` | **`118.30 ms`** (`8.45 fps`) |
| `1080p` `creator` | `9.65 / 14.76` | `4.55 / 7.75` | `31.42 / 81.45` | **`159.38 / 188.14`** | `8.87 / 13.13` | **`78.40 / 98.82`** | **`236.34 / 266.84`** | **`528.02 ms`** (`1.89 fps`) |
| `WhatsApp` `creator` | `32.69 / 37.22` | `1.12 / 1.52` | `6.03 / 9.42` | `29.62 / 32.94` | `1.62 / 2.46` | `16.91 / 19.73` | **`45.64 / 52.95`** | **`133.02 ms`** (`7.52 fps`) |

Why `creator` lagged `fast` by `4.46×` in Phase 3: three Python/NumPy per-pixel passes (`cored_sobel_sharpen` `236 ms` + `face_lift_int16` `159 ms` + `clahe_lab` `31 ms`) dominated runtime, while `fast` still spent `79.8%` of its time in `skin_mask_blend` (`94 ms`).

### Phase 4 `native_cpp` stage-level diagnostic (pre-fix kernel, median ms per frame)
| Clip (`creator`) | `decode_bgr` | `median_lut` | `fused_cpp` | `clahe` | `enc_wrap` | Total Before NVENC |
|---|---:|---:|---:|---:|---:|---:|
| `1080p` (synth) | `11.32` | `3.94` | **`26.87`** *(19.7× vs Python)* | `0.01` *(skipped)* | `3.02` | `45.15 ms` |
| `WhatsApp` (`848×480`) | `3.22` | `1.01` | **`6.76`** *(19.7× vs Python)* | **`6.27`** *(still active)* | `0.73` | `18.00 ms` |

---

## 3. CPU vs Native C++ Benchmark (`benchmarks/phase4_results.json`) **[Measured]**

### Final Run (`task-694` — plateau temporal denoiser + round-to-nearest + `black_lift` fix)
| Clip / Profile / Backend | Processing FPS | Analysis (s) | Stream+Enc (s) | Mux (s) | Total (s) | RSS (MB) | Peak VRAM (MB) | Inter Disk (MB) | Frames / PTS Err | Audio SR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `vid.mp4` (`fast`, `native_cpp`) | **`136.35`** | `0.86` | `1.61` | `0.57` | `3.33` | `228.5` | `464` | `2.44` | `220→220` / `0.0 s` | `48000` |
| `vid.mp4` (`creator`, `native_cpp`) | **`89.49`** | `1.15` | `2.46` | `0.56` | `4.49` | `272.9` | `464` | `2.60` | `220→220` / `0.0 s` | `48000` |
| `WhatsApp` (`creator`, `native_cpp`) | **`87.91`** | `1.29` | `3.74` | `0.54` | `5.86` | `275.6` | `473` | `6.11` | `329→329` / `0.0 s` | `48000` |
| `1080p` (`fast`, `native_cpp`, synth*) | **`44.37`** | `2.45` | `2.70` | `0.52` | `5.94` | `357.6` | `546` | `7.65` | `120→120` / `0.0 s` | `48000` |
| `1080p` (`creator`, `native_cpp`, synth*) | **`40.96`** | `3.05` | `2.93` | `0.48` | `6.79` | `358.0` | `542` | `7.77` | `120→120` / `0.0 s` | `48000` |
| `1080p` (`creator`, `cpu_python`, synth*) | `3.53` | `2.86` | `33.99` | `0.51` | `37.65` | `361.2` | `542` | `7.41` | `120→120` / `0.0 s` | `48000` |

- **Apples-to-apples speedup (`1080p` `creator`, same run):** **`11.60×`** (`40.96` vs `3.53 fps`).
- **Clock/thermal variance disclosure:** An earlier run (`task-649`, pre-plateau kernel, lower CPU boost/higher load) measured `1080p` `creator` at **`17.60 fps`** (`native_cpp`) vs **`2.48 fps`** (`cpu_python`, **`7.10×`**), `1080p` `fast` at `20.17 fps`, `WhatsApp` `creator` at `42.44 fps`, `vid.mp4` `creator` at `64.26 fps`, and `vid.mp4` `fast` at `73.83 fps`. Even in the slower throttled run, **`1080p` `creator` cleared both the `10 FPS` and `15 FPS` milestones** (`17.60 fps`), and in the unthrottled run cleared `30 FPS` (`40.96 fps`). Real-world sustained bulk throughput will sit in the `17–41 fps` band depending on laptop thermals and power mode.

### Quality & Motion-Compensated Temporal Consistency **[Measured]**
| Clip / Profile / Backend | `noise_sigma` (src → out) | Flat Lap Std (src → out) | MC Residual (src → out) |
|---|---:|---:|---:|
| `vid.mp4` (`fast`, `native_cpp`) | `0.3592 → 0.2961` *(↓18%)* | `4.6299 → 4.5292` *(↓2%)* | `3.1195 → 2.9188` *(smoother)* |
| `vid.mp4` (`creator`, `native_cpp`) | `0.3592 → 0.3315` *(↓8%)* | `4.6299 → 5.2567` *(↑14%)* | `3.1195 → 3.0906` *(smoother)* |
| `WhatsApp` (`creator`, `native_cpp`) | `0.6030 → 0.6503` *(P3: `0.6498`)* | `4.5744 → 4.9596` *(P3: `4.8990`)* | `10.8068 → 11.6716` *(beats P3 `11.7639`)* |
| `1080p` (`fast`, `native_cpp`, synth*) | `0.5873 → 0.5639` *(↓4%)* | `5.9414 → 4.9577` *(↓17%)* | `2.4334 → 2.0057` *(↓18%)* |
| `1080p` (`creator`, `native_cpp`, synth*) | `0.5873 → 0.6180` *(↑5%)* | `5.9414 → 5.4304` *(↓9%)* | `2.4334 → 2.0688` *(↓15%)* |
| `1080p` (`creator`, `cpu_python`, synth*) | `0.5873 → 0.4809` *(↓18%)* | `5.9414 → 3.9982` *(↓33%)* | `2.4334 → 1.3303` *(↓45%)* |

---

## 4. WhatsApp Noise/Temporal & `native_cpp` vs `cpu_python` Parity Investigation

1. **Why `WhatsApp` moves slightly above source (`noise 0.603 → 0.650`, `mc_residual 10.81 → 11.67`):**
   - `WhatsApp` has measured `haze_score = 0.329 > 0.20` and `noise_sigma = 0.584`, so `noise_damp = 0.602 > 0.15` — **CLAHE still runs** (costing `6.27 ms/frame`, nearly matching the entire `6.76 ms` fused C++ kernel!) and boosts compressed flat-region contrast and frame-to-frame mosquito variation.
   - `WhatsApp` also has heavy compression (`~1.8 Mbps`) and rapid head motion (`mc_residual_src = 10.81`, ~`3.5×` higher than `vid.mp4`).
   - Fixing the native temporal denoiser plateau + rounding improved `WhatsApp` over our initial P4 kernel (`noise 0.6633 → 0.6503`, `mc_residual 11.8024 → 11.6716`, slightly smoother temporally than Phase 3's `11.7639`).
2. **Known remaining parity gap on synthetic `1080p`:**
   - `cpu_python` achieved stronger denoising (`noise 0.4809`, `mc_residual 1.3303`) than `native_cpp` (`0.6180`, `2.0688`) on `synth_1080p` (`blocking_ratio = 2.80`, `noise = 0.598`).
   - Root cause: `cpu_python` computes its motion gate at `1/4-res` (`INTER_AREA`, which averages out synthetic noise/blocking across `4×4` cells) and blends static frames uniformly with `cv2.addWeighted`; `native_cpp` uses a `3-tap` horizontal filter on full-res pixels (so high blocking edges partially lower temporal weight), and its `3×3` box-blur unsharp has a slightly sharper high-frequency cutoff than OpenCV's Gaussian unsharp.
   - **Follow-up recommendation:** Port the `1/4-res` block-averaged motion gate into C++ (single extra small scratch array) and swap the `3×3` box blur for a `3×3` `[1,2,1]/4` separable Gaussian blur if tighter `native_cpp` ↔ `cpu_python` numerical parity is desired.

---

## 5. Target Assessment (Honest)
| Target (`1080p` `creator`) | Result | Status |
|---|---|---|
| Milestone 1: `10 FPS` | `17.60 fps` (throttled run) / `40.96 fps` (turbo run) | **MET** |
| Milestone 2: `15 FPS` | `17.60 fps` (throttled run) / `40.96 fps` (turbo run) | **MET** |
| Long-term: `30 FPS` | `17.60–40.96 fps` (depends on laptop thermals/power mode) | **MET ON AC/TURBO; thermal-sensitive** |
| `fast` near-real-time | `20.17 fps` (throttled run) / `44.37 fps` (turbo run) | **MET ON AC/TURBO; thermal-sensitive** |

No enhancements were silently disabled to claim speed. Both `vid.mp4` and `WhatsApp` comparison sheets show clean, natural rendering (deeper blacks, preserved whites, natural skin without orange shift, crisp hair/glasses).

---

## 6. Visual Comparison Outputs (`E:\CreatorEngine\output\compare_phase4\`)
- `vid_480x864_creator_native_orig_vs_native_cpp.mp4` (`5,929,675 B`)
- `vid_480x864_creator_native_sheet.png` (`407,901 B`)
- `whatsapp_848x480_creator_native_orig_vs_native_cpp.mp4` (`13,474,188 B`)
- `whatsapp_848x480_creator_native_sheet.png` (`902,348 B`)

Enhanced full outputs:
- `E:\CreatorEngine\output\vid_p4_native_creator.mp4`
- `E:\CreatorEngine\output\whatsapp_p4_native_creator.mp4`

---

## 7. Regression, Storage & Honesty Notes
- **Exact frames & PTS:** `220→220`, `329→329`, `120→120`; `max_pts_error_s = 0.0`; `audio_sr = 48000`; `issues = []`; auto-cleaned temp dirs.
- **Automated regression tests:** `pytest tests -v` → **`218 passed in 43.17s`** (including `7/7` new tests in `tests/test_phase4.py`).
- **Source integrity:** Original SHA-256 hashes verified unchanged (`vid.mp4`: `48C5F027...6DD6F8`, `WhatsApp`: `2020A018...57F9AB`).
- **Project size:** `1,213.2 MB` (`1.18 GB` / `15 GB` limit).
- **Licences:** Added `GCC / MinGW-w64 (w64devkit, 16.2.0)` (`GPL-3.0 with GCC Runtime Library Exception`) to `docs/LICENSES.md` (runtime `libgomp-1.dll` is loaded from local `w64devkit\bin`).
- **Limitations:** Not genuine neural optical detail restoration; RTX 2050 4 GB not physically tested; no real `1080p` phone portrait clip available; desktop frontend untouched; `native_cpp` depends on local `w64devkit\bin\libgomp-1.dll` for OpenMP unless statically bundled before external redistribution.
