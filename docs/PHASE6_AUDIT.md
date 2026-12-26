# Creator Engine — Phase 6 Audit: Virtual Cinematographer

**Date:** 2026-12-27  
**Status:** Complete (`E:\CreatorEngine`). Desktop frontend (`desktop/`) and source clips (`input/`) unchanged. Phase 5 native backend remains the production baseline; neural restoration remains disabled by default.  
**Hardware tested:** Intel Core i5-12450HX (8C/12T), 15.71 GB RAM, NVIDIA GeForce RTX 3050 6 GB Laptop GPU (driver `581.86`). **RTX 2050 4 GB was NOT physically tested** (peak measured VRAM `623–1,087 MB`).  

---

## 1. Models Evaluated & Downloaded (DirectML GPU Verified)

| Model | Task | Size | Licence | Measured Raw Latency (RTX 3050 DX12) | Status |
|---|---|---:|---|---|---|
| **`MODNet`** (`Xenova/modnet`) | Soft alpha portrait matting (hair/shoulders) | `25.89 MB` | **Apache-2.0** | `35.9 ms` (`288×512`, `~3.9 s` warmup) | **Integrated** (`--seg-backend modnet`, default) |
| **`PP-HumanSeg`** (`opencv/human_segmentation_pphumanseg`) | Lightweight human segmentation | `6.16 MB` | **Apache-2.0** | **`2.6 ms`** (`192×192`, `6.3 ms` warmup) | **Integrated** (`--seg-backend pphumanseg`) |
| **`MiDaS v2.1 Small`** (`simonguest/midas_v21_small_256x256-ONNX`) | Relative monocular depth | `33.20 MB` | **MIT** | **`3.9 ms`** (`256×256`, `10.9 ms` warmup) | **Integrated** (`--depth-blur`) |
| `Depth-Anything-V2-Small` | Higher-detail monocular depth | `~90–100 MB` | Apache-2.0 | Not downloaded | Alternative evaluated |
| `RMBG-2.0` | Heavy background removal | `~339–977 MB` | CC-BY-NC-4.0 | Not downloaded | Excluded (non-commercial + heavy) |

**Shared inference architecture:** `VirtualCinematographerNode` (`engine/effects/cinematography.py`) runs matting and optional depth at adaptive stride (`stride=3/4` + motion-jump refresh + temporal EMA smoothing) and caches `subject_matte_u8` and `depth_map_u8` in `ctx.state` so lighting, background control, and `SubjectLockNode` body tracking share ONE inference pass.

---

## 2. Features Delivered
- **Subject-aware 2D lighting (`cinematography.py`):** Face exposure balancing, soft virtual window light, directional key/fill, controlled shadow lift, soft highlight roll-off, adaptive temperature. **Explicitly disclosed as simulated 2D illumination using estimated alpha mattes and face ROI — NOT physical 3D relighting.**
- **Independent background control:** Darkening/recovery (`bg_exposure_ev`), desaturation (`bg_saturation`), contrast (`bg_contrast`), temperature (`bg_temp_shift`), and optional gradual depth-guided blur (`bg_blur_strength`).
- **6 adaptive presets (`cinema_presets.py`):** `natural_daylight`, `clean_tech` (alias `clean_studio`), `soft_cinema`, `premium_podcast`, `neutral_documentary`, `auto_creator_match`. Coordinate exposure, WB, lighting, skin protection, background balance, and grading (adapted gently to backlit/dark scenes; duplicate ellipse face lift disabled inside `CleanGradeNode`).
- **Motion-aware Subject Lock (`subject_lock.py`):** Real matte-derived `body_bbox` (replacing missing OpenCV 5.1 `HOGDescriptor`), `face_lock` / `body_lock` / `cinematic_follow`, brief-occlusion hold & subject reacquisition, optical-flow stabilization, automatic headroom, vertical `9:16` reframing, and strict `max_zoom_factor=1.25` cap.
- **CLI flags (`cli/main.py`):** `--cinema-preset`, `--seg-backend auto|modnet|pphumanseg`, `--seg-stride`, `--depth-blur`, `--lock-mode face_lock|body_lock|cinematic_follow`, `--reframe source|9:16|16:9`.

---

## 3. End-to-End Benchmark (`benchmarks/phase6_results.json`) **[Measured]**

| Tag | Preset | Matte / Depth Provider | FPS | Total (s) | RSS (MB) | Peak VRAM (MB) | Inter Disk (MB) | Frames / PTS Err | Audio SR |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| `vid_natural_daylight_modnet` | `natural_daylight` | `modnet:Dml` / `none` | `4.83` | `49.21` | `383.1` | `749` | `2.50` | `220→220` / `0.0 s` | `48000` |
| `vid_clean_studio_modnet_depth` | `clean_tech` | `modnet:Dml` / `midas:Dml` | `3.46` | `70.36` | `460.4` | `849` | `2.54` | `220→220` / `0.0 s` | `48000` |
| `vid_creator_match_modnet` | `auto_creator_match` | `modnet:Dml` / `midas:Dml` | `3.82` | `64.27` | `353.6` | `847` | `2.44` | `220→220` / `0.0 s` | `48000` |
| `vid_clean_studio_pphumanseg` | `clean_tech` | `pphumanseg:Dml` / `midas:Dml` | `4.35` | `56.92` | `323.1` | `654` | `2.45` | `220→220` / `0.0 s` | `48000` |
| `wa_body_lock_9x16` | `natural_daylight` | `pphumanseg:Dml` / `none` | `4.63` | `82.17` | `269.2` | `623` | `2.04` | `329→329` / `0.0 s` | `48000` |
| `wa_natural_daylight_modnet` | `natural_daylight` | `modnet:Dml` / `none` | `4.97` | `69.43` | `263.0` | `655` | `5.87` | `329→329` / `0.0 s` | `48000` |
| `wa_clean_studio_modnet_depth` | `clean_tech` | `modnet:Dml` / `midas:Dml` | `2.36` | `144.28` | `271.5` | `917` | `5.74` | `329→329` / `0.0 s` | `48000` |
| `wa_creator_match_modnet` | `auto_creator_match` | `modnet:Dml` / `midas:Dml` | `1.87` | `186.01` | `210.4` | `919` | `5.91` | `329→329` / `0.0 s` | `48000` |
| `s1080_daylight_modnet` *(synth\*)* | `natural_daylight` | `modnet:Dml` / `none` | `0.62` | `205.90` | `181.1` | `901` | `7.06` | `120→120` / `0.0 s` | `48000` |
| `s1080_studio_pphumanseg_depth` *(synth\*)* | `clean_tech` | `pphumanseg:Dml` / `midas:Dml` | `0.48` | `258.02` | `173.6` | `1,087` | `6.77` | `120→120` / `0.0 s` | `48000` |

*All 10 runs returned `status: "completed"`, `issues: []`, `fallback_reason: null`, exact frame counts, `max_pts_error_s = 0.0`, and `audio_sr = 48000`.*

---

## 4. Visual Inspection Verdict (5-Way Real Frame Review)
Inspected `vid_5way_sheet.png`, `whatsapp_5way_sheet.png`, and `whatsapp_9x16_mid.png` (`E:\CreatorEngine\output\compare_phase6\`):

### What works well
- **`MODNet` hair & shoulder matting:** Clean hair boundaries, glasses, ears, and shoulders — substantially more natural than an elliptical mask.
- **Subject separation & skin tone:** Subject reads clearly against the background with faithful warm skin texture (no orange shift, no waxy/plastic AI smoothing).
- **`body_lock` + `9:16` vertical reframe (`whatsapp_9x16_mid.png`):** Cleanly centered vertical portrait framing with balanced headroom and crisp eyes/glasses/beard.

### Honest visual & engineering limitations (not flagship camera equivalence!)
1. **White-wall greying (`vid.mp4` & `WhatsApp`, `3. DAYLIGHT` / `4. CLEAN STUDIO`):** Scene adaptation pulled `bg_exposure_ev` down too aggressively (`-0.20` to `-0.30 EV`) when `highlight_clip_pct > 5%`, shifting blown white walls/curtains toward slightly flat light grey instead of crisp airy white.
2. **Subtle shoulder rim halo (`vid.mp4`, `4. CLEAN STUDIO`):** Dark black shirt against a darkened white wall shows a faint `~2–3 px` bright edge transition where `MODNet` alpha feathers across the luminance step.
3. **Slightly lifted black shirt shadows (`WhatsApp` `3/4/5`):** `shadow_lift` + `fill_strength` made the black T-shirt look slightly milkier than **`2. P5 NATIVE`**, which kept richer, deeper blacks.
4. **Python `float32` compositing bottleneck:** Raw ONNX inference is fast (`MODNet` `12 ms/frame` amortized, `PP-HumanSeg` `< 1 ms`, `MiDaS` `1 ms`), **but `apply_subject_and_background_grade()` runs in Python `float32` NumPy**, dragging `vid.mp4` from `68.70 fps` (`P5 NATIVE`) to `3.46–4.83 fps` and `1080p` to `0.48–0.62 fps`. Porting the matte/background composite into `creator_kernels.cpp` is the highest-leverage next speedup.
5. **Simulated 2D lighting vs real 3D lighting:** Lighting effects remain mask-based 2D illumination — they cannot create physically accurate specular reflections, cast shadows, or recover clipped/blurred optical detail.

---

## 5. Comparison Outputs (`E:\CreatorEngine\output\compare_phase6\`)
- `vid_5way_sheet.png` & `vid_5way_video.mp4`
- `whatsapp_5way_sheet.png` & `whatsapp_5way_video.mp4`
- `whatsapp_9x16_mid.png` (from `output/whatsapp_p6_body_lock_9x16.mp4`)

Full outputs: `vid_p6_natural_daylight.mp4`, `vid_p6_clean_studio.mp4`, `vid_p6_creator_match.mp4`, `whatsapp_p6_natural_daylight.mp4`, `whatsapp_p6_clean_studio.mp4`, `whatsapp_p6_creator_match.mp4`, `whatsapp_p6_body_lock_9x16.mp4`.

---

## 6. Integrity & Notes
- **RTX 2050 4 GB was not physically tested** (peak VRAM stayed `≤ 1,087 MB`, leaving generous headroom below `4 GB`).
- **Source SHA-256 unchanged:** `vid.mp4` (`48C5F027...6DD6F8`) & `WhatsApp` (`2020A018...57F9AB`) untouched.
- **Automated regression tests:** `pytest tests -v` → **`229 passed in 134.85s`** (including `4/4` new tests in `tests/test_phase6.py`).
- **Project size:** `1,761.98 MB` (`1.72 GB` / `15 GB` limit).
- **Desktop frontend (`desktop/`) unchanged.**
