# Creator Engine — Phase 5 Audit: Computational Camera Quality Restoration

**Date:** 2026-12-27  
**Status:** Complete (`E:\CreatorEngine`). Desktop frontend (`desktop/`) and source clips (`input/`) unchanged.  
**Hardware tested:** Intel Core i5-12450HX (8C/12T), 15.71 GB RAM, NVIDIA GeForce RTX 3050 6 GB Laptop GPU (driver `581.86`). **RTX 2050 4 GB was NOT physically tested** (peak measured VRAM `398–732 MB`).  

---

## 1. Real-World Footage Coverage (Honest Gap Disclosure)
Only two original phone clips exist in `E:\CreatorEngine\input\`. The following scenario matrix states honestly what was tested vs missing:

| Requested Scenario | Available Footage | Status |
|---|---|---|
| Talking head under indoor/wall light (`480×864` VFR) | `vid.mp4` (real, `220` frames) | **TESTED** |
| Backlit bright-curtain portrait + fast head movement (`848×480` CFR) | `WhatsApp Video 2026-12-26 at 10.01.32 PM.mp4` (real, `329` frames) | **TESTED** |
| Low-light noisy footage | `synth_lowlight_noisy_360p.mp4` (synthetic stress clip, `noise_sigma=5.99`) | **SYNTHETIC ONLY** |
| `1080p` 30 FPS portrait / throughput | `synth_h264_1080p_30fps.mp4` (synthetic `1920×1080`) | **SYNTHETIC ONLY** |
| Talking head under natural window light (`1080p`) | None in `input/` | **NOT SUPPLIED** |
| Poor indoor lighting (`1080p`) | None in `input/` | **NOT SUPPLIED** |
| Walking and speaking (`1080p`) | None in `input/` | **NOT SUPPLIED** |

---

## 2. Stabilized Native Backend (`engine/native/creator_kernels.cpp`)
Upgrades completed and compiled cleanly into **`E:\CreatorEngine\engine\native\creator_kernels.dll` (`463,720 B`)**:

1. **Quarter-resolution block-averaged temporal motion gate ported to C++:** Exact `4×4` box-average downsampling (`compute_quarter_res_motion_gate`), matching Python's `_MotionGatedTemporalDenoiser` (`mean_static > 0.88` uniform blend, `< 0.08` pass-through, bilinear spatial mask in between) with round-to-nearest integer blending and AVX2-dispatched `frame_mean_diff_fast` shot-cut reset (`> 28.0`).
2. **Separable Gaussian sharpening added & evaluated:** Added `sharpen_mode`: `0 = 3×3 box`, `1 = 3×3 separable Gaussian [1,2,1]/4`, `2 = 5×5 separable Gaussian [1,4,6,4,1]/16` (default).
3. **Exact `CleanGradeNode` stage ordering & shared activation helpers:** Extracted `compute_clahe_blend()` and `compute_adaptive_sharpen_params()` in `engine/effects/clean_grade.py`. Fixed a Phase 4 ordering mismatch where `native_cpp` ran CLAHE *after* sharpening; now when `clahe_blend > 0`, `native_cpp` runs `run_temporal_and_lut()` → `CLAHE` → `process_frame_fused(..., skip_td_lut=1)` (matching `CleanGradeNode`). Also passed subject ROI `(cr_med, cb_med)` skin chroma bounds to `native_cpp`.
4. **Portable build + runtime AVX2 dispatch:** Compiled **without global `-mavx2`** (`-O3 -shared -fopenmp -static-libgcc -static-libstdc++`), exposing `get_cpu_features()` (`mask=3`: SSE4.2 + AVX2) and `get_simd_dispatch_name()` (`avx2_dispatch` on this host; safe portable scalar/OpenMP fallback on older x86-64 CPUs).
5. **Self-contained Windows packaging:** Verified via `objdump -p` that `creator_kernels.dll` imports **only `KERNEL32.dll` and `msvcrt.dll`** — zero external MinGW/OpenMP DLLs required!

### Native Parity & Sharpen-Kernel Evaluation (`benchmarks/phase5_native_parity.json`) **[Measured]**
| Clip | `cpu_python` (ms, noise, mc) | `box_3x3` (ms, MAE, PSNR, noise, mc) | `gauss_3x3` (ms, MAE, PSNR, noise, mc) | `gauss_5x5` (ms, MAE, PSNR, noise, mc) |
|---|---:|---:|---:|---:|
| `vid.mp4` (`480×864`, real) | `147.94`, `0.3703`, `2.8763` | `17.47`, `0.983`, `43.87 dB`, `0.3516`, `2.9224` | `17.92`, **`0.980`**, **`43.88 dB`**, **`0.3465`**, `2.8423` | `30.63`, `0.982`, **`43.88 dB`**, `0.3529`, **`2.7671`** |
| `WhatsApp` (`848×480`, real) | `177.40`, `0.7985`, `11.5566` | `19.15`, `1.612`, `41.67 dB`, `0.7825`, **`11.4417`** | `19.75`, **`1.603`**, **`41.71 dB`**, **`0.7677`**, `11.6925` | `28.71`, `1.611`, `41.67 dB`, `0.7868`, `11.8667` |
| `1080p` (`1920×1080`, synth*) | `353.23`, `0.5368`, `1.5319` | `44.76`, `6.094`, `28.72 dB`, `0.5188`, `1.4499` | `43.80`, `6.092`, `28.73 dB`, `0.5199`, **`1.4390`** | **`21.13`**, `6.094`, `28.72 dB`, **`0.5192`**, `1.4495` |

- **Phase 4 `synth_1080p` temporal parity gap is CLOSED:** `native_cpp` dropped from Phase 4's `noise 0.6180 / mc 2.0688` to **`noise 0.4618 / mc 1.2601`** end-to-end (actually **beating** Phase 3 `cpu_python`'s `0.4809 / 1.3303`!).
- **Remaining MAE on `synth_1080p` (`6.094` vs `0.98` / `1.60` on real clips):** Explained by luma-preserving integer BT.601 YCrCb saturation in C++ vs OpenCV HSV saturation on pure-chroma synthetic test bars.

---

## 3. Lightweight Neural Restoration Model Evaluation

Runtime installed into `E:\CreatorEngine\.venv`: **`onnxruntime-directml==1.24.4`** (MIT, `25.1 MB` wheel, DirectX 12 GPU EP — zero CUDA toolkit download).

| Model | Task | Weight Size | Licence | Commercial? | Status & Measured Perf (RTX 3050 DX12) |
|---|---|---:|---|---|---|
| **`DnCNN`** (`qualcomm/DnCNN`) | Grayscale luma denoising (chroma untouched!) | **`2.29 MB`** | **MIT** | Yes | **TESTED on DirectML:** `21.2 ms/256² tile`. Full-frame `848×480`: `7.81 fps` (`664 MB` VRAM); `face_roi`: `9.40 fps` (`732 MB` VRAM). `360p` low-light: `9.44 fps` (`685 MB` VRAM). |
| **`SCUNet-PSNR`** (`Heliosoph/scunet-onnx`) | Real-world blind RGB denoise + deblock (non-GAN) | `76.9 MB` | **MIT** / **Apache-2.0** | Yes | **DirectML FAILED** (native exit code `1` during Swin-Transformer execution on `onnxruntime-directml 1.24.4`). **CPU OK but `9,217.9 ms/256² tile`** — forced onto `CPUExecutionProvider` & excluded from `auto` video. |
| `NAFNet` (`opencv/deblurring_nafnet`) | Mild motion deblurring | `~91.7 MB` | **MIT** | Yes | Evaluated only (not downloaded). Best future deblur candidate. |
| `FBCNN` | JPEG/compression artifact removal | `~130–288 MB` | **Apache-2.0** | Yes | Evaluated only (not downloaded). |
| `GFPGAN` | Face restoration | Large | **Apache-2.0** (code) | Audit deps | Evaluated only; generative facial hallucination risk. |
| `FastDVDnet` | Video denoising | ~10 MB | **GPL-3.0** | ⚠️ Copyleft | Evaluated only; skipped for proprietary bundling. |
| `Zero-DCE` | Low-light curve CNN | `< 1 MB` | **CC BY-NC 4.0** | ❌ Non-comm | Evaluated only; official weights non-commercial. |
| `CodeFormer` | Face restoration | Large | **S-Lab 1.0** | ❌ Non-comm | Evaluated only; non-commercial + generative risk. |
| `SCI` | Low-light enhancement | `< 1 MB` | Repo-dependent | Caution | Evaluated only; verify upstream fork terms. |
| `Real-ESRGAN x4plus` | 4× SR (prior test) | `33.4 MB` bin | **BSD-3-Clause** | Yes | Previously measured `0.19 fps` / `3,926 MB` VRAM — excluded from bulk video. |

---

## 4. Selective Neural Architecture (`engine/effects/neural_restoration.py`)
- **OFF by default** (`--neural off|auto|dncnn|scunet`, `--neural-scope full_frame|face_roi`, `--neural-strength`).
- **Selective planner (`plan_selective_neural`):** Computes restoration need from `noise_sigma`, `blocking_ratio`, and `luma_p50_avg`. Automatically **skips** clean/moderate clips (`vid.mp4`: `need_conf=0.24 < 0.25`; `WhatsApp`: `need_conf=0.173 < 0.25`).
- **Anti-flicker & anti-hallucination guards:** Non-GAN pixel-loss models only, blend strength capped `≤ 0.75`, feathered elliptical mask for `face_roi`, motion-gated temporal smoothing on restored frames, conservative VRAM budget (`≤ 3600 MB` targeting RTX 2050 4 GB), and graceful fallback to native processing on any init/runtime error.

---

## 5. End-to-End Benchmark: Native vs Selective Neural (`benchmarks/phase5_results.json`) **[Measured]**

| Clip / Mode | Backend / Provider | FPS | Total (s) | RSS (MB) | Peak VRAM (MB) | `noise_sigma` (src → out) | Flat Lap Std (src → out) | MC Residual (src → out) | Frames / PTS Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `vid.mp4` (`creator`, native) | `native_cpp` | **`68.70`** | `5.87` | `131.4` | **`423`** | `0.3592 → 0.3167` | `4.6299 → 4.6256` | `3.1195 → 3.0985` | `220→220` / `0.0 s` |
| `WhatsApp` (`creator`, native) | `native_cpp` | **`31.22`** | `15.57` | `139.2` | **`398`** | `0.6030 → 0.6504` | `4.5744 → 4.9410` | `10.8068 → 11.7259` | `329→329` / `0.0 s` |
| `ll360` (`creator`, native, synth*) | `native_cpp` | **`62.70`** | `3.57` | `131.4` | **`414`** | `5.9895 → 2.5398` | `21.8031 → 12.1359` | `8.5140 → 5.1527` | `90→90` / `0.0 s` |
| `1080p` (`fast`, native, synth*) | `native_cpp` | **`19.86`** | `10.84` | `219.6` | **`448`** | `0.5873 → 0.4074` | `5.9414 → 3.4196` | `2.4334 → 1.2059` | `120→120` / `0.0 s` |
| `1080p` (`creator`, native, synth*) | `native_cpp` | **`19.83`** | `11.57` | `221.9` | **`526`** | **`0.5873 → 0.4618`** | `5.9414 → 3.9569` | **`2.4334 → 1.2601`** | `120→120` / `0.0 s` |
| `WhatsApp` + `DnCNN` `full_frame` | `DmlExecutionProvider` | `7.81` | `45.40` | `358.4` | `664` | `0.6030 → 0.4071` | `4.5744 → 2.8456` | `10.8068 → 10.6652` | `329→329` / `0.0 s` |
| `WhatsApp` + `DnCNN` `face_roi` | `DmlExecutionProvider` | `9.40` | `37.69` | `343.1` | `732` | `0.6030 → 0.5308` | `4.5744 → 3.9994` | `10.8068 → 11.0125` | `329→329` / `0.0 s` |
| `ll360` + `DnCNN` `full_frame` | `DmlExecutionProvider` | `9.44` | `11.98` | `365.2` | `685` | **`5.9895 → 1.0897`** | `21.8031 → 6.4028` | **`8.5140 → 3.3738`** | `90→90` / `0.0 s` |
| `vid.mp4` + `DnCNN` `face_roi` | `DmlExecutionProvider` | `11.76` | `22.80` | `378.4` | `628` | `0.3592 → 0.2595` | `4.6299 → 3.7313` | `3.1195 → 2.9312` | `220→220` / `0.0 s` |

All runs preserved `audio_sr = 48000`, `issues = []`, and exact frame counts/PTS.

---

## 6. Visual Inspection Verdict (Normal Resolution — Not Metrics Alone!)
Inspected all four triple comparison sheets in `E:\CreatorEngine\output\compare_phase5\`:
1. **`ll360_dncnn_full_sheet.png` (heavy noise `5.99`, synthetic):** **`DnCNN` clearly WINS.** Massive noise reduction (`5.99 → 1.09`, `↓82%`) and temporal residual drop (`8.51 → 3.37`) while preserving crisp text and checkerboard edges.
2. **`vid_dncnn_face_roi_sheet.png` (clean/moderate real portrait, `noise=0.36`):** **`PHASE 5 NATIVE` clearly WINS.** `DnCNN` (trained for heavier Gaussian noise) visibly over-smooths glasses frames, beard, hair, and skin texture into a soft/waxy look despite lower `noise_sigma`.
3. **`whatsapp_dncnn_full_sheet.png` & `whatsapp_dncnn_face_roi_sheet.png` (real backlit clip, `noise=0.60`):** **`PHASE 5 NATIVE` clearly WINS.** Native keeps glasses, eyes, hair, beard, and curtain detail sharper and more natural, while `DnCNN` softens fine facial detail without recovering optical sharpness.

**Engineering decision:** Keep **`neural_mode="off"` by default** for creator portrait workflows, and keep `auto` restricted to genuinely noisy footage (`noise_sigma ≥ 0.70` / `need_conf ≥ 0.25`), where `DnCNN` actually adds value. **Do NOT use a σ=25 denoiser on clean phone portraits.**

---

## 7. Comparison Outputs (`E:\CreatorEngine\output\compare_phase5\`)
- `whatsapp_dncnn_full_orig_native_neural.mp4` & `whatsapp_dncnn_full_sheet.png`
- `whatsapp_dncnn_face_roi_orig_native_neural.mp4` & `whatsapp_dncnn_face_roi_sheet.png`
- `vid_dncnn_face_roi_orig_native_neural.mp4` & `vid_dncnn_face_roi_sheet.png`
- `ll360_dncnn_full_orig_native_neural.mp4` & `ll360_dncnn_full_sheet.png`

Full outputs: `vid_p5_native_creator.mp4`, `vid_p5_dncnn_face_roi.mp4`, `whatsapp_p5_native_creator.mp4`, `whatsapp_p5_dncnn_full.mp4`, `whatsapp_p5_dncnn_face_roi.mp4`.

---

## 8. Integrity, Storage & Honesty Notes
- **Source SHA-256 unchanged:** `vid.mp4` (`48C5F027...6DD6F8`), `WhatsApp` (`2020A018...57F9AB`).
- **Automated regression tests:** `pytest tests -v` → **`225 passed in 65.16s`** (including `7/7` new tests in `tests/test_phase5.py`).
- **Project size:** `1,555.52 MB` (`1.52 GB` / `15 GB` limit).
- **Hardware limits:** RTX 2050 4 GB **not physically tested** (peak VRAM `≤ 732 MB` with `DnCNN`, `≤ 526 MB` native).
- **Limitations:** No natural-window / poor-indoor / walking `1080p` original phone clips in `input/`; `DnCNN` is too aggressive for moderate real phone portraits; `SCUNet-PSNR` crashes DirectML `1.24.4` and is too slow on CPU (`9.2 s/tile`); genuine optical deblurring (`NAFNet`) remains untested/not downloaded; `desktop/` untouched.
