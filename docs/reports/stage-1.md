# Stage 1 Report — Decode, Encode, Audio Passthrough, Jobs, Logs, CLI (HARD GATE)

**Status:** PASS (22/22 Stage 1 QA tests; 60/60 total passed)

## What Was Built
- `engine/media/probe.py`: ffprobe wrapper extracting resolution, rotation/displaymatrix, display dimensions, VFR detection, duration, pixel format, colour space/transfer/primaries (HDR detection), audio stream metadata.
- `engine/media/ffmpeg_io.py`: FFmpeg decode/encode pipeline preserving timestamps (VFR `-fps_mode passthrough`), auto-orienting rotated input (clearing stale `rotate=0`), HDR→SDR Rec.709 tone-mapping filter (`zscale` + `tonemap=hable`), Rec.709 `colr` + bitstream VUI tags (`h264_metadata`/`hevc_metadata`), audio passthrough (`-c:a copy`), `h264_nvenc`/`hevc_nvenc` with automatic CPU (`libx264`/`libx265`) fallback, strict source-overwrite refusal.
- `engine/planner/plan.py`: `EnhancementPlan` and `EffectSpec` with canonical 12-step `RENDER_ORDER` and visual effects `enabled=False` by default.
- `engine/jobs/gpu_lock.py`: Cross-process file-based single-GPU-job mutex.
- `engine/jobs/logger.py`: Structured JSONL per-job logger (`data/logs/<job_id>.jsonl`).
- `engine/jobs/store.py`: SQLite job store (`data/creator_engine.db`) with `jobs` and `segments` tables.
- `cli/main.py`: `engine analyze|preview|render|batch|resume|env-check|sidecar` (JSON Lines stdin/stdout IPC per `docs/IPC_SCHEMA.md`). Installed editable in `.venv` (`setuptools 84.2.1`).
- Fixed 2 QA-discovered bugs before passing:
  1. `scripts/make_test_clips.py`: preserved displaymatrix rotation metadata on 1280×720 bitstream via remux instead of baking pixels.
  2. `engine/media/ffmpeg_io.py` + `scripts/make_test_clips.py`: added `-bsf:v h264_metadata`/`hevc_metadata` + `-movflags +faststart+write_colr` so `color_primaries`, `color_transfer`, and `color_space` all read `bt709`.
  3. `cli/main.py`: added `"code": "ERROR"` on sidecar error responses.

## Real Commands & Outputs
- `E:\CreatorEngine\.venv\Scripts\python.exe -m pytest E:\CreatorEngine\tests\test_stage0.py E:\CreatorEngine\tests\test_stage1.py -v` → **60 passed in 10.13s**
- `engine analyze E:\CreatorEngine\work\synthetic_clips\synth_h264_1080p_30fps.mp4` → Exit 0 (valid JSON with full media metadata, SHA-256, 12-step `render_order`).
- `engine render E:\CreatorEngine\work\synthetic_clips\synth_h264_1080p_30fps.mp4 -o ...` → Exit 0 (`encoder_used: h264_nvenc`, `source_sha256_unchanged: true`).

## Known Problems / Notes
- `profiles_list` sidecar command not yet implemented (scheduled for Stage 3).
- Synthetic clips used for automated tests; real phone footage pending.

## Not Done
- Segment-level rendering & overlap join (scheduled for Stage 5).
