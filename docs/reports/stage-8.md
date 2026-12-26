# Stage 8 Report — Subject Separation, Depth, Aperture Bokeh, Relighting

**Status:** PASS (11/11 Stage 8 QA tests passed; all effects off by default, awaiting visual approval)

## What Was Built
- `engine/effects/lighting_depth.py`:
  - `make_radial_subject_mask()`: smooth elliptical `[0, 1]` fallback mask when neural matting weights are absent.
  - `apply_aperture_bokeh()`: simulated f-stop (`f/1.2`–`f/16`) background blur keeping subject sharp.
  - `apply_fg_bg_color()`: independent foreground/background colour tinting & background saturation.
  - `apply_lighting_preset()`: all 6 lighting presets (`sunlight`, `window`, `studio`, `golden_hour`, `fill`, `rim`).

## Real Commands & Outputs
- `E:\CreatorEngine\.venv\Scripts\python.exe -m pytest E:\CreatorEngine\tests\test_stage8.py -v` → **11 passed in 0.84s**

## Before/After Samples (awaiting visual approval)
- `E:\CreatorEngine\work\samples\stage8\aperture_bokeh.png`
- `E:\CreatorEngine\work\samples\stage8\fg_bg_color.png`
- `E:\CreatorEngine\work\samples\stage8\lighting_{sunlight,window,studio,golden_hour,fill,rim}.png`

## Known Problems / Notes
- Neural portrait matting (e.g. MODNet/RVM) and monocular depth estimation (e.g. Depth Anything) are **not downloaded yet** — requires licence-reviewed ONNX weights in `E:\CreatorEngine\models\`. Current compositing uses real `[0, 1]` masks and a documented radial fallback.
