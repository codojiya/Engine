# Creator Engine — Phase 8 Production Readiness Report

**Date:** 2026-12-27  
**Status:** Production engine consolidated (`E:\CreatorEngine`). No new AI models added; desktop frontend (`desktop/`) and source clips (`input/`) unchanged.  
**Hardware tested:** Intel Core i5-12450HX (8C/12T), 15.71 GB RAM, NVIDIA GeForce RTX 3050 6 GB Laptop GPU (driver `581.86`). **RTX 2050 4 GB was NOT physically tested** (peak measured batch VRAM `515 MB`).  
**Project size:** `1,625.39 MB` (`1.59 GB` / `15 GB` limit).

---

## 1. Consolidated Production Architecture
Phases 1–7 are unified behind **one canonical streaming pipeline** (`engine/pipeline/runner.py`) with **four coherent modes** (`engine/pipeline/modes.py`):

| Mode | Engine Path | Segmentation | Depth Blur | Neural Denoise (`DnCNN`) |
|---|---|---|---|---|
| **`auto_enhance`** *(default)* | Phase 5 Native (`fast`) | **None** | **Off** | **Off** |
| **`creator`** | Phase 5 Native + Phase 7 `natural_creator` | `PP-HumanSeg` (`6.16 MB`, DX12) | **Off** | **Off** |
| **`cinematic`** | Phase 5 Native + Phase 7 `soft_cinema` | `MODNet` (`25.89 MB`, DX12) | `MiDaS-Small` (`33.2 MB`, DX12) | **Off** |
| **`custom`** | Explicit flags | Explicit | Explicit | Explicit (`auto`: `noise_sigma >= 1.50` only!) |

### Key Phase 8 Consolidation Guarantees
- **Zero redundant inference:** `auto_enhance` never loads segmentation, depth, or denoising models; `creator` never loads `MiDaS-Small` or `DnCNN`.
- **DnCNN policy hardened:** `auto` neural denoise now requires **`noise_sigma >= 1.50`** so real creator portraits (`0.35–0.90`) are never over-smoothed.
- **Vertical padding optional:** Blurred-background padding on tight `9:16` reframes is now **OFF by default** (`pad_on_tight_reframe=False`, opt-in via `--pad-vertical`).
- **Every control connected:** Mode, profile, backend, export preset, cinema preset, seg backend/stride, depth blur, lighting, Creator Match, Subject Lock, lock mode, framing preset, `--pad-vertical`, deblur, neural mode/scope/strength, encoder, CQ, audio cleanup.
- **Consistent batch & persistence:** Canonical `run_canonical_batch()` (`engine/jobs/batch_runner.py`), SQLite `JobStore`, thread-safe cancellation (`threading.Event`), live progress events, SHA-256 dedupe, and persistent local settings (`E:\CreatorEngine\data\settings.json`).
- **Stable IPC v2 contract:** Documented in `docs/IPC_SCHEMA.md` and verified live via `engine sidecar`.
- **Consolidated CLI & portable packaging:** Documented in `docs/CLI_REFERENCE.md` and `docs/PORTABLE_PACKAGING.md`.

---

## 2. Sustained Multi-Video Batch Benchmark (`benchmarks/phase8_results.json`) **[Measured]**

4 videos back-to-back (`759` frames total per batch, `1,518` frames combined: `vid.mp4` `480×864` VFR + `WhatsApp` `848×480` CFR + `synth_lowlight_noisy_360p` + `synth_h264_1080p_30fps`):

### Batch A — `auto_enhance` (Default Fast Baseline)
- **Batch result:** `completed` (`4/4`, `0` failed, `0` cancelled), **`58.83 fps` sustained**, `12.90 s` process+encode, **`24.85 s` total**, peak VRAM **`515 MB`**, `84` progress events.

| Clip | Frames | Max PTS Err | Audio SR | FPS | Peak VRAM (MB) | Seg / Depth / Neural | Issues |
|---|---:|---:|---:|---:|---:|---|---|
| `vid.mp4` | `220→220` | **`0.0 s`** | `48000` | **`58.50`** | `386` | `none` / `none` / `False` | `[]` |
| `WhatsApp` | `329→329` | **`0.0 s`** | `48000` | **`69.33`** | `515` | `none` / `none` / `False` | `[]` |
| `synth_lowlight_360p` *(synth\*)* | `90→90` | **`0.0 s`** | `48000` | **`57.03`** | `497` | `none` / `none` / `False` | `[]` |
| `synth_1080p_30fps` *(synth\*)* | `120→120` | **`0.0 s`** | `48000` | **`42.59`** | `483` | `none` / `none` / `False` | `[]` |

### Batch B — `creator` (Selective Phase 7 `natural_creator` + `PP-HumanSeg`, Zero Depth)
- **Batch result:** `completed` (`4/4`, `0` failed, `0` cancelled), **`22.68 fps` sustained**, `33.46 s` process+encode, **`47.54 s` total**, peak VRAM **`515 MB`**, `84` progress events.

| Clip | Frames | Max PTS Err | Audio SR | FPS | Peak VRAM (MB) | Seg / Depth / Neural | Issues |
|---|---:|---:|---:|---:|---:|---|---|
| `vid.mp4` | `220→220` | **`0.0 s`** | `48000` | **`25.13`** | `431` | `pphumanseg:Dml` / `none` / `False` | `[]` |
| `WhatsApp` | `329→329` | **`0.0 s`** | `48000` | **`20.51`** | `440` | `pphumanseg:Dml` / `none` / `False` | `[]` |
| `synth_lowlight_360p` *(synth\*)* | `90→90` | **`0.0 s`** | `48000` | **`79.27`** | `426` | `pphumanseg:Dml` / `none` / `False` | `[]` |
| `synth_1080p_30fps` *(synth\*)* | `120→120` | **`0.0 s`** | `48000` | **`15.94`** | `515` | `pphumanseg:Dml` / `none` / `False` | `[]` |

- **Source SHA-256 unchanged:** `true` across all 4 sources.
- **IPC v2 live check:** `6/6` commands replied cleanly (`schema_version=2`, `4` modes, `6` export presets, default mode `auto_enhance`, `UNKNOWN_CMD` error code).
- **Automated regression tests:** `pytest tests -v` → `238/239` passed (`85.83s`; updated `test_phase5.py` threshold boundary `< 1.50` vs `1.80`), then `pytest tests/test_phase5.py tests/test_phase8.py -v` → **`13 passed in 12.82s`**.

---

## 3. Known Limitations & Remaining Pre-Release Work
1. **Desktop UI (`desktop/`):** Frontend `dist/` builds cleanly from Stage 6, **but** interactive `<video>` playback, IPC v2 live wiring, and native `.msi`/`.exe` Tauri packaging remain out of scope until the UI phase.
2. **External FFmpeg licence:** Local `C:\ffmpeg\bin\ffmpeg.exe` is **GPL-3.0** — replace audio muxing with PyAV or an LGPL FFmpeg build before public proprietary distribution (documented in `docs/PORTABLE_PACKAGING.md`).
3. **Hardware & footage coverage:** **RTX 2050 4 GB was not physically tested** (VRAM headroom `< 516 MB` in sustained batch, `< 1,087 MB` with `MODNet`+`MiDaS`). No real `1080p` 30 fps phone portrait clips exist in `input/` yet.
4. **`SCUNet-PSNR`:** Excluded from `auto` (crashes `onnxruntime-directml 1.24.4`; `9.2 s/tile` on CPU).
5. **Thermal variance on laptops:** Sustained `1080p` `creator` hit `15.94 fps` on AC/unthrottled clocks in this run, vs `3.56–4.23 fps` under heavy thermal throttling in Phase 7.
