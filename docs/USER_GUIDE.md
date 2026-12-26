# Creator Engine — User Guide

## Requirements
- Windows 10/11 (64-bit)
- NVIDIA GPU (minimum RTX 2050 4 GB VRAM; dev GPU RTX 3050 6 GB VRAM) — CPU fallback supported for encoding (`libx264`/`libx265`)
- Python 3.13 (project venv at `E:\CreatorEngine\.venv`)
- FFmpeg / ffprobe on `PATH` (local dev uses GPL-3.0 build at `C:\ffmpeg\bin`; see `docs/LICENSES.md`)
- Node.js 24+ and Rust toolchain (for desktop UI builds)

## Project-Scoped Environment
Always activate the project environment in each PowerShell session so caches and temp files stay on `E:`:
```powershell
. E:\CreatorEngine\scripts\env.ps1
```
This redirects `PIP_CACHE_DIR`, `npm_config_cache`, `HF_HOME`, `TORCH_HOME`, `CARGO_HOME`, `CARGO_TARGET_DIR`, `TEMP`, and `TMP` to `E:\CreatorEngine` without changing global Windows settings.

## CLI Commands
| Command | Description |
|---|---|
| `engine env-check` | Inspect GPU, VRAM, driver, RAM, disk, FFmpeg, packages, and cache isolation |
| `engine analyze <file>` | Probe video/audio metadata, compute SHA-256, output baseline JSON plan |
| `engine preview <file> [-o out]` | Render a quick preview copy in `work/` |
| `engine render <file> [-o out] [--encoder h264_nvenc]` | Render enhanced copy (refuses to overwrite source; falls back to CPU if NVENC fails) |
| `engine batch <folder>` | Render all supported videos in folder |
| `engine resume <job-id>` | Resume an unfinished job from SQLite store |
| `engine sidecar` | Run JSON Lines IPC loop over stdin/stdout (used by Tauri desktop shell) |

## Folder Workflow
- Drop source videos into `E:\CreatorEngine\input\` (never modified).
- Outputs are written to `E:\CreatorEngine\output\`.
- Job database and logs live in `E:\CreatorEngine\data\`.
- Before/after visual sample sheets are saved in `E:\CreatorEngine\work\samples\stageN\`.

## Visual Effects Safety Policy
- All visual effects (exposure, white balance, highlight recovery, denoise, sharpen, colour match, grading profiles, face exposure, bokeh, relighting, motion deblur, upscale, face detail restoration) are **OFF by default** until you visually approve them on real phone footage.
- Face detail restoration (`apply_face_detail_restore`) stays strictly off even if strength is set to `1.0` unless `enabled=True` is explicitly passed.

## Packaging the Desktop Installer
Run `E:\CreatorEngine\scripts\build_installer.ps1` after closing heavy background apps (requires ~2–3 GB free RAM and ~2–4 GB disk for Cargo `target/`). Before distributing an installer externally, resolve the GPL-3.0 FFmpeg redistribution note in `docs/LICENSES.md`.
