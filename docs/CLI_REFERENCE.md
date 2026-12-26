# Creator Engine — Consolidated CLI Reference (Phase 8)

All commands run from `E:\CreatorEngine` after loading project-scoped cache variables:

```powershell
. E:\CreatorEngine\scripts\env.ps1
```

---

## 1. Processing Modes (`--mode`)
| Mode | Baseline | Cinematography | Depth Blur | Neural Denoise (`DnCNN`) |
|---|---|---|---|---|
| **`auto_enhance`** *(default)* | Phase 5 Native (`fast`) | None (zero seg overhead) | Off | Off |
| **`creator`** | Phase 5 Native (`creator`) | Phase 7 `natural_creator` (`PP-HumanSeg`) | Off | Off |
| **`cinematic`** | Phase 5 Native (`creator`) | Phase 7 `soft_cinema` (`MODNet`) | On (`MiDaS-Small`) | Off |
| **`custom`** | Explicit flags | Explicit `--cinema-preset` | Explicit `--depth-blur` | Explicit `--neural` |

---

## 2. Core Commands

### `engine process <file> [options]`
Canonical zero-PNG, exact-PTS streaming pipeline with audio cleanup & verification.

```powershell
# Default fast baseline (Phase 5 Native, zero segmentation/depth/neural)
engine process input\clip.mp4 -o output\clip_auto.mp4 --mode auto_enhance

# Balanced Creator look (Natural Creator, PP-HumanSeg, crisp whites, deep blacks)
engine process input\clip.mp4 -o output\clip_creator.mp4 --mode creator

# Full Cinematic look (MODNet + MiDaS-Small depth blur)
engine process input\clip.mp4 -o output\clip_cinema.mp4 --mode cinematic

# Vertical Reels export with body tracking (blurred padding opt-in via --pad-vertical)
engine process input\clip.mp4 -o output\clip_reels.mp4 --mode creator --export-preset reels --lock-mode body_lock --framing chest_up --pad-vertical
```

| Flag | Values / Default | Purpose |
|---|---|---|
| `-o`, `--out` | path | Output path (never overwrites source) |
| `--mode` | `auto_enhance` \| `creator` \| `cinematic` \| `custom` | High-level production mode |
| `--profile` | `fast` \| `creator` \| `studio` | Underlying runtime profile (used in `custom`) |
| `--backend` | `auto` \| `native_cpp` \| `cpu_python` | Pixel engine backend |
| `--export-preset` | `default_h264` \| `reels` \| `shorts` \| `youtube` \| `youtube_4k` \| `linkedin` | Encoder/CQ/aspect preset |
| `--cinema-preset` | `none` \| `natural_creator` \| `natural_daylight` \| `clean_tech` \| `clean_studio` \| `soft_cinema` \| `premium_podcast` \| `neutral_documentary` \| `auto_creator_match` | Selective Phase 7 2D lighting + bg control |
| `--seg-backend` | `auto` \| `pphumanseg` \| `modnet` | Segmentation model |
| `--seg-stride` | int (default `3`) | Adaptive mask inference interval |
| `--depth-blur` | flag | Enable `MiDaS-Small` depth-guided background blur |
| `--lighting` | `none` \| `window` \| `soft_studio` \| `directional_fill` \| `balanced_ambient` | Legacy face-only 2D lighting (when no cinema preset) |
| `--lighting-strength` | float `0..1` (default `0.30`) | Strength for `--lighting` |
| `--match-ref` | image path | Reference image for Creator Match grading |
| `--match-intensity` | float `0..1` (default `0.70`) | Strength for Creator Match |
| `--subject-lock` | flag | Enable tracking, stabilization & headroom follow |
| `--lock-mode` | `face_lock` \| `body_lock` \| `cinematic_follow` | Tracking target mode |
| `--framing` | `medium_close_up` \| `chest_up` \| `full_body` | Vertical framing composition |
| `--pad-vertical` | flag (default **off**) | Opt-in blurred-background padding for tight `9:16` reframes |
| `--reframe` | `source` \| `9:16` \| `16:9` | Explicit output aspect ratio |
| `--neural` | `off` \| `auto` \| `dncnn` \| `scunet` | Optional ONNX denoiser (`auto` triggers only if `noise_sigma >= 1.50`) |
| `--neural-scope` | `full_frame` \| `face_roi` | Neural inference scope |
| `--neural-strength` | float `0..0.75` | Blend strength cap |
| `--enable-deblur` | flag | Confidence-gated Wiener FFT deblur |
| `--disable-clean-grade` | flag | Skip grading node |
| `--disable-restoration` | flag | Skip temporal denoise/deblock planning |
| `--disable-audio-cleanup` | flag | Stream-copy audio untouched |
| `--encoder` | `h264_nvenc` \| `hevc_nvenc` \| `libx264` | Video encoder (auto-falls back to `libx264`) |
| `--cq` | int | Override CQ/CRF |
| `--sample-stride` | int | Override analysis sampling stride |
| `--keep-temp` | flag | Keep temp directory for debugging |

### `engine batch <folder> [-o <out_dir>] [--mode <mode>] [--export-preset <name>] [--dedupe]`
Processes every video in `<folder>` through the canonical streaming pipeline with shared `JobStore`, progress tracking, optional SHA-256 deduplication, and summary report.

### `engine settings [get | set <key> <value> | reset]`
Manages persistent local settings in `E:\CreatorEngine\data\settings.json`.

### `engine modes` / `engine capabilities` / `engine env-check`
Inspects the four modes, portable CPU/GPU/DirectML/NVENC/model status, and E:-drive cache isolation.

### `engine analyze <file>` / `engine preview <file>` / `engine render <file>` / `engine resume <job_id>`
Media probe, passthrough preview/render, and job resume utilities.

### `engine sidecar`
Starts the stable **IPC v2** JSON Lines loop over `stdin`/`stdout` for the desktop shell (see `docs/IPC_SCHEMA.md`).
