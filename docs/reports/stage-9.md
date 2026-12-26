# Stage 9 Report — Motion Deblur, Upscaling, Face Detail Restoration, Model Registry

**Status:** PASS (24/24 Stage 9 QA tests passed; all effects strictly OFF by default, awaiting visual approval)

## What Was Built
- `engine/models/registry.py`: `MODEL_REGISTRY` & `list_model_status()` tracking expected ONNX models (`yunet_face`, `portrait_matte`, `monocular_depth`, `upscale_x2`, `face_restore`), all sized < 4096 MB VRAM (RTX 2050 4 GB safe), with licence metadata and `installed` checks. `face_restore` is `enabled_by_default=False` and `commercial_ok=False`.
- `engine/effects/restore_advanced.py`:
  - `apply_motion_deblur()`: regularized Wiener FFT motion deconvolution (classical DSP, offline).
  - `apply_upscale_tiled()`: memory-safe tiled Lanczos4 + gentle unsharp fallback (`"lanczos_sharpen_fallback"`).
  - `apply_face_detail_restore()`: skin-safe micro-contrast face detail boost, strictly **OFF by default (`enabled=False`)** even when `strength=1.0`.

## Real Commands & Outputs
- `E:\CreatorEngine\.venv\Scripts\python.exe -m pytest E:\CreatorEngine\tests\test_stage9.py -v` → **24 passed in 0.63s**

## Before/After Samples (awaiting visual approval)
- `E:\CreatorEngine\work\samples\stage9\motion_deblur.png`
- `E:\CreatorEngine\work\samples\stage9\upscale_2x_preview.png`
- `E:\CreatorEngine\work\samples\stage9\face_detail_enabled.png`

## Known Problems / Notes
- Neural weights for motion deblur, super-resolution (`upscale_x2`), and face restoration (`face_restore`) are **not downloaded**; explicit DSP/tiled fallbacks are labelled honestly.
- `apply_motion_deblur()` performs circular FFT without edge tapering (minor wrap-around ringing possible on high-contrast borders) and assumes `kernel_len <= min(h, w)`.
