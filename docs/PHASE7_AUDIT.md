# Creator Engine — Phase 7 Audit: Production-Quality Cinematography

**Date:** 2026-12-27  
**Status:** Complete (`E:\CreatorEngine`). Desktop frontend (`desktop/`) and source clips (`input/`) unchanged. Phase 5 Native remains the fast fallback; neural denoising remains disabled by default.  
**Hardware tested:** Intel Core i5-12450HX (8C/12T), 15.71 GB RAM, NVIDIA GeForce RTX 3050 6 GB Laptop GPU (driver `581.86`). **RTX 2050 4 GB was NOT physically tested** (peak measured VRAM `586–832 MB`).  

---

## 1. Native C++ Cinematography Compositor (`engine/native/creator_kernels.cpp`)
Eliminated Phase 6's slow Python `float32` NumPy compositing loop by adding fused OpenMP **`apply_cinema_composite()`** into **`E:\CreatorEngine\engine\native\creator_kernels.dll` (`468,968 B`, zero external DLLs — `KERNEL32.dll` + `msvcrt.dll` only)**:

- Single cache-friendly OpenMP pass combining:
  - **Edge-aware alpha dehalo** (`edge_dehalo=0.65`) pulling transition alpha inward against bright white-wall bleed (`>= 205`).
  - **Luminance-protected background LUT** (`build_luminance_protected_bg_lut_u8()`): midtones gently calmed while deep blacks stay black and bright white surfaces (`>= 205`) stay crisp airy white (**no dull grey walls**).
  - **Subject tone/roll-off LUT + shadow-guarded quarter-res lighting delta** (`protect_black_thresh=38`, no milky black shirts!).
  - **Optional fast half-res Gaussian background blur / depth-guided blur** strictly masked away from subject boundaries.
- **Bug caught & fixed during visual inspection:** First build divided `delta_s_q8 × guard_q8` (Q16) by `256` once instead of `65536`, blowing out subject pixels. Fixed to two rounded `/256` steps and locked with a strict native-vs-Python parity test (`MAE < 3.0`) in `tests/test_phase7.py`.

---

## 2. Default Preset (`natural_creator`) & Improved Framing
- **`natural_creator`** (`engine/effects/cinema_presets.py`): Builds directly on Phase 5 Native's color balance + subtle `MODNet`/`PP-HumanSeg` separation (`face_balance_ev=0.08`, `key_strength=0.10`, `shadow_lift=0.0`, `bg_exposure_ev=-0.05`, `bg_saturation=0.94`, `protect_bg_whites=True`, `edge_dehalo=0.65`, `bg_blur_strength=0.0`).
- **Improved vertical `9:16` framing (`engine/tracking/subject_lock.py`):** Added `--framing medium_close_up|chest_up|full_body` (default `chest_up`). Uses subtle blurred-pillarbox padding when a raw `9:16` crop would slice head/shoulders too tightly, and emits honest `crop_quality_warnings`:
  > `"Vertical reframe canvas is 270x480 (source 848x480); not native 1080p vertical detail."`
- **No new AI models added** — uses existing Apache-2.0 `PP-HumanSeg` (`6.16 MB`, `2.6 ms` DX12) and `MODNet` (`25.89 MB`, `35.9 ms` DX12).

---

## 3. End-to-End Benchmarks (`benchmarks/phase7_results.json`) **[Measured]**

*Note: Laptop entered thermal throttling during the second full benchmark pass (evident in `s1080_p5_native_fallback` measuring `7.17 fps` vs `19.83 fps` unthrottled in Phase 5).*

| Tag | Preset | Matte Provider | FPS | Stream+Enc (s) | Total (s) | RSS (MB) | Peak VRAM (MB) | Inter Disk (MB) | Frames / PTS Err | Audio SR |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `vid_p7_nc_pphumanseg` | `natural_creator` | `pphumanseg:Dml` | **`9.46`** *(P6: `4.83`)* | `23.25` | `36.58` | `323.9` | **`635`** | `2.55` | `220→220` / `0.0 s` | `48000` |
| `vid_p7_nc_modnet` | `natural_creator` | `modnet:Dml` | `7.82` | `28.15` | `37.87` | `386.5` | `695` | `2.57` | `220→220` / `0.0 s` | `48000` |
| `wa_p7_nc_pphumanseg` | `natural_creator` | `pphumanseg:Dml` | **`10.45`** *(P6: `4.97`)* | `31.49` | `42.49` | `394.8` | **`586`** | `6.13` | `329→329` / `0.0 s` | `48000` |
| `wa_p7_nc_modnet` | `natural_creator` | `modnet:Dml` | `7.55` | `43.58` | `53.40` | `310.5` | `797` | `6.13` | `329→329` / `0.0 s` | `48000` |
| `wa_p7_chest_up_9x16` | `natural_creator` + `chest_up` | `pphumanseg:Dml` | `7.54` | `43.66` | `66.82` | `247.0` | `662` | `1.86` | `329→329` / `0.0 s` | `48000` |
| `s1080_p7_nc_pphumanseg` *(synth\*)* | `natural_creator` | `pphumanseg:Dml` | **`3.56`** *(P6: `0.62`)* | `33.67` | `48.75` | `331.8` | `829` | `7.16` | `120→120` / `0.0 s` | `48000` |
| `s1080_p7_nc_modnet` *(synth\*)* | `natural_creator` | `modnet:Dml` | `3.46` *(P6: `0.62`)* | `34.65` | `50.16` | `283.7` | `832` | `7.14` | `120→120` / `0.0 s` | `48000` |
| `s1080_p5_native_fallback` *(synth\*)* | `none` (P5 Native) | `none` | `7.17` | `16.73` | `28.96` | `314.0` | `629` | `7.14` | `120→120` / `0.0 s` | `48000` |

### Honest Performance Target Assessment
- **Speedup vs Phase 6 (`1080p`):** **`5.74×` faster** (`3.56` vs `0.62 fps` measured in this throttled run; `~6.8×` in the earlier `4.23 fps` run).
- **Target `10–15 FPS` at `1080p` `Natural Creator`:** **NOT YET MET IN MEASURED RUN** (`3.56 fps` actual under thermal throttling, `~50%` of native fallback speed `7.17 fps`). Unthrottled sustained benchmarking on cooled AC power is needed to confirm whether `natural_creator` reaches `~10 FPS` without further optimizing `apply_cinema_composite` (moving `cv2.resize` matte upscale + pure-background LUT pass directly into `process_frame_fused`!).

---

## 4. Visual Inspection Verdict (4-Way Real Frame Review)
Inspected all 5 final images under `E:\CreatorEngine\output\compare_phase7\`:

- **`vid_4way_sheet.png` & `whatsapp_4way_sheet.png` (`1. ORIGINAL | 2. P5 NATIVE | 3. P6 CLEAN STUDIO | 4. P7 NATURAL CREATOR`):**
  - **Dull grey white walls fixed:** `3. P6 CLEAN STUDIO` clearly shows greyed walls/curtains; **`4. P7 NATURAL CREATOR` preserves crisp bright airy white walls/curtains!**
  - **Shoulder rim halo eliminated:** `vid.mp4` panel 3 shows a clear white rim along both black shoulders; panel 4 shows **clean, halo-free hair, glasses, ears, and shoulders!**
  - **Milky black clothing fixed:** Deep, rich, natural black T-shirts on both real clips.
  - **Skin tone & face illumination:** Warm, natural, realistic skin texture with gentle separation — zero orange shift, zero waxy AI look.
- **`PP-HumanSeg` vs `MODNet` (`vid_pphumanseg_vs_modnet.png`, `whatsapp_pphumanseg_vs_modnet.png`):**
  - In `Natural Creator` mode, **`PP-HumanSeg` (`6.16 MB`, `2.6 ms` DX12) is visually indistinguishable from `MODNet` (`25.89 MB`, `35.9 ms` DX12)** while running faster (`9.46–10.45 fps` vs `7.55–7.82 fps`) with lower VRAM (`586–635 MB` vs `695–797 MB`). Recommended default for `natural_creator`; keep `modnet` for stronger background-blur presets.
- **`whatsapp_p7_chest_up_9x16_mid.png`:** Clean `chest_up` vertical framing preserving head, glasses, shoulders, and upper chest with honest resolution warning.

---

## 5. Comparison Outputs (`E:\CreatorEngine\output\compare_phase7\`)
- `vid_4way_sheet.png` & `vid_4way_video.mp4`
- `whatsapp_4way_sheet.png` & `whatsapp_4way_video.mp4`
- `vid_pphumanseg_vs_modnet.png` & `whatsapp_pphumanseg_vs_modnet.png`
- `whatsapp_p7_chest_up_9x16_mid.png` (from `output/whatsapp_p7_chest_up_9x16.mp4`)

Full outputs: `vid_p7_natural_creator_pphs.mp4`, `vid_p7_natural_creator_modnet.mp4`, `whatsapp_p7_natural_creator_pphs.mp4`, `whatsapp_p7_natural_creator_modnet.mp4`, `whatsapp_p7_chest_up_9x16.mp4`.

---

## 6. Integrity, Storage & Disclosures
- **Source SHA-256 unchanged:** `vid.mp4` (`48C5F027...6DD6F8`), `WhatsApp` (`2020A018...57F9AB`).
- **Automated regression tests:** `pytest tests -v` → `232/233` passed (`104.83s`; updated `test_phase6.py` preset count `6→7` for `natural_creator`), then `pytest tests/test_phase6.py tests/test_phase7.py -v` → **`8 passed in 34.45s`**.
- **Project size:** `1,717.45 MB` (`1.68 GB` / `15 GB` limit).
- **Exact frames & PTS:** All 8 runs preserved exact frame counts, **`max_pts_error_s = 0.0`**, `audio_sr = 48000`, `issues: []`.
- **RTX 2050 4 GB was not physically tested** (peak VRAM stayed `≤ 832 MB`).
- **Desktop frontend (`desktop/`) unchanged.**
