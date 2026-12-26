# Stage 7 Report — Multi-Person & Active Speaker, Deblock, Lens/Fringing, Echo Reduction

**Status:** PASS (9/9 Stage 7 QA tests passed; all visual/audio effects off by default, awaiting visual approval)

## What Was Built
- `engine/tracking/speaker.py`: `ActiveSpeakerTracker` (extends `SubjectTracker`) scoring active speaker via smoothed mouth-region frame-diff motion gated by `audio_rms >= audio_threshold`.
- `engine/effects/restore_basic.py`: `apply_deblock()` (bilateral smoothing), `build_deblock_vf()` (FFmpeg `deblock=filter=strong:block=8`), `apply_lens_correction()` (Brown-Conrady `cv2.undistort`), `apply_chromatic_aberration_fix()` (radial R/B channel alignment).
- `engine/audio/echo.py`: `build_echo_reduction_af()` (classical DSP `highpass` + `agate` + `afftdn` baseline).

## Real Commands & Outputs
- `E:\CreatorEngine\.venv\Scripts\python.exe -m pytest E:\CreatorEngine\tests\test_stage7.py -v` → **9 passed in 2.26s**

## Before/After Samples (awaiting visual approval)
- `E:\CreatorEngine\work\samples\stage7\deblock.png`
- `E:\CreatorEngine\work\samples\stage7\lens_correction.png`
- `E:\CreatorEngine\work\samples\stage7\chromatic_fix.png`

## Known Problems / Notes
- `apply_deblock()` handles realistic compression blocking (±22); extreme high-contrast block steps (>60) saturate bilateral `sigmaColor` — FFmpeg `deblock` filter is preferred for heavy blocking.
- Echo reduction is a classical DSP baseline; neural dereverb requires licence-reviewed ONNX weights.
