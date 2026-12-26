# Stage 0 Report — Environment, Layout, Test Clips, Benchmark

**Status:** PASS (38/38 QA tests passed)

## What Was Built
- Repo root `E:\CreatorEngine` initialized with git (`main`), full directory layout (`engine/{media,analysis,planner,tracking,effects,audio,quality,export,models,jobs}`, `cli`, `desktop`, `tests`, `benchmarks`, `models`, `data`, `work`, `input`, `output`, `docs/reports`, `scripts`, `cache/*`, `tmp`).
- Copied `AGENTS.md`, `docs/BUILD_PROMPT.md`, `docs/DESIGN_PROMPT.md`, `docs/cloudflare.design.md` → `docs/DESIGN.md`.
- Created `scripts/env.ps1` setting project-scoped cache/temp vars on `E:` (reusing existing `RUSTUP_HOME` read-only, `CARGO_HOME` and `CARGO_TARGET_DIR` on `E:`).
- Created Python `3.13.5` venv at `E:\CreatorEngine\.venv` with `pytest 9.2.0`, `numpy 2.5.5`, `opencv-python-headless 5.1.0.95`, `psutil 7.2.2`.
- Created `engine/env_check.py`, `engine/media/hashes.py`, `scripts/make_test_clips.py`, `benchmarks/bench_stage0.py`, `docs/LICENSES.md`, `docs/IPC_SCHEMA.md`, `docs/PROGRESS.md`.
- Fixed 2 QA defects:
  1. `engine/env_check.py`: fixed sibling-prefix collision bug in `check_caches()`.
  2. `pyproject.toml`: added `pythonpath = ["."]` under `[tool.pytest.ini_options]`.

## Real Commands & Outputs
- `. E:\CreatorEngine\scripts\env.ps1; E:\CreatorEngine\.venv\Scripts\python.exe E:\CreatorEngine\engine\env_check.py` → Exit 0 (`project_size_mb: 265.59`, `all_on_project_root: true`, RTX 3050 6GB VRAM `6144 MiB`, Driver `581.86`, FFmpeg `N-122158-gb9078c0939-20251215` GPL).
- `E:\CreatorEngine\.venv\Scripts\python.exe E:\CreatorEngine\scripts\make_test_clips.py` → Exit 0 (5 synthetic clips generated + SHA-256 manifest in `work/synthetic_clips/manifest.sha256.json`).
- `E:\CreatorEngine\.venv\Scripts\python.exe E:\CreatorEngine\benchmarks\bench_stage0.py` → Exit 0 (`benchmarks/stage0_results.json`).
- `E:\CreatorEngine\.venv\Scripts\python.exe -m pytest E:\CreatorEngine\tests\test_stage0.py -v` → **38 passed in 2.44s**.

## Stage 0 Benchmark Results (Synthetic 1080p 30fps, 120 frames / 4s)
| Case | OK | Elapsed (s) | Approx FPS | Peak VRAM (MB) |
|---|---|---|---|---|
| `decode_h264_cpu_null` | True | 0.2163 | 554.72 | 236 |
| `decode_h264_cuvid_null` | True | 0.5939 | 202.05 | 369 |
| `transcode_h264_to_h264_nvenc` | True | 0.7771 | 154.42 | 426 |
| `transcode_hevc_to_hevc_nvenc` | True | 0.7540 | 159.15 | 498 |
| `transcode_h264_to_libx264` | True | 1.2313 | 97.46 | 236 |
| `probe_av1_nvenc_expected_unsupported` | False (expected) | 0.2961 | — | 255 |

## Before/After Samples
Not applicable (Stage 0 has no video processing effects).

## Known Problems / Notes
- Test clips in `work/synthetic_clips/` are **synthetic**; real phone footage has not yet been provided in `input/`.
- `av1_nvenc` is unsupported on RTX 3050 Ampere hardware (expected).
- GPL-3.0 FFmpeg is for local dev only.
- `pip install --no-build-isolation -e .` failed because `setuptools` is not yet installed in `.venv`; will install in Stage 1 so `engine` CLI works directly.
- System free RAM was low (~0.96–1.50 GB / 15.71 GB total) during inspection.

## Not Done
- Real phone footage clips (user-supplied).
- Desktop `node_modules` / Tauri crates (deferred to Stage 6).
