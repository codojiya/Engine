# Build prompt: Creator Engine

## Mission
Build a local engine and desktop app that turns ordinary phone footage into cleaner, better lit, steadier, consistently graded video, keeping the person's identity, skin texture and natural motion. Drop files in a folder, get enhanced copies.

## Stack
Python engine with CLI; FFmpeg (NVDEC/NVENC); OpenCV, NumPy; ONNX Runtime; MediaPipe (assume CPU until tested); SQLite; pytest.
Desktop: Tauri 2, React, TypeScript, Vite, Tailwind, Radix UI, Motion, Zustand.
App to engine: JSON lines over the sidecar's stdin/stdout.
No PyTorch or TensorRT in the shipped app unless a measured need is approved.

## Layout
E:\CreatorEngine: engine/{media,analysis,planner,tracking,effects,audio,quality,export,models,jobs}, cli, desktop, tests, benchmarks, models, data, work, input, output, docs.

## Pipeline
Ingest, analyse, plan, preview, render in segments, check, join, verify.
- Keep source timestamps (variable frame rate). Handle rotation. Tone map HDR input to SDR Rec.709.
- The plan is JSON, saved per job, with each effect's strength and reason.
- Render order: colour space, lens/fringing, compression and noise, motion deblur, stabilise+crop, exposure/white balance/highlights, lighting and depth, creator grade, upscale/face detail, sharpen, grain, encode.
- Segments use overlapping context frames and identical encoder settings. Resume from the first unfinished segment.
- Audio is processed as one stream and muxed at the end.
- Failed check: re-render the shot at lower strength, then disable the effect and flag the job.
- Out of memory: smaller tiles or resolution, then the fallback.

## Features (all are in scope, built in stage order)
0. Environment check, folder layout, test clips, benchmark script.
1. Decode, encode, audio passthrough, jobs, logs, CLI.
2. Exposure, white balance, highlight recovery, denoise, sharpening; audio noise removal, voice clarity, loudness, clipping detection, low-frequency removal.
3. Reference analysis, colour matching, adaptive LUT, skin-tone protection, contrast, shadow/highlight balance, selective colour, saturation, tone mapping, roll-off, film style and grain, profiles, presets import/export.
4. Face and body tracking, subject selection and reacquisition, stabilisation, reframing, face exposure; export presets for Reels, Shorts, YouTube, LinkedIn.
5. Folder batch, detection, queue, resume, previews, automatic quality assessment, algorithm and profile selection.
6. Desktop app: Library, Review (before/after), Profiles, Queue, Settings.
7. Multi-person and active-speaker tracking, compression artifact removal, lens and fringing correction, echo reduction.
8. Subject separation, depth, background blur with aperture control, foreground/background colour, sunlight, window, studio, golden-hour, fill and rim lighting, shadow and background correction.
9. Motion deblur, upscaling, face detail restoration (off by default).
10. Installer, licence review, user documentation.

## Commands
engine analyze|preview|render <file>, engine batch <folder>, engine resume <job-id>.

## How to work with agents
You are the lead agent. Plan, assign, review and merge. Use these roles:
- Media: ingest, FFmpeg, audio, export.
- Vision: analysis, tracking, effects, colour, models.
- Platform: planner, jobs, database, memory, CLI.
- Desktop: Tauri, Rust, React.
- QA: writes tests from the spec, tries to break each stage, never edits feature code.

Rules for parallel work:
- Define and commit module interfaces before parallel work starts.
- One agent per git worktree; each owns its own folders.
- Use few agents when tasks depend on each other. Desktop starts at stage 6.
- The agent that wrote a feature does not approve it. QA does.

## Gates
For each stage: write a short task plan; wait for my approval; implement; QA tests; report; wait for my approval before the next stage.
A stage report contains: what was built, commands run with real output, test results, time per stage and peak VRAM on the test clips, before/after samples, known problems, what was not done.

A stage passes only if:
1. Tests pass.
2. Sync, timestamps and colour are preserved unless a change is intended.
3. Source files are unchanged (compare hashes).
4. Visual changes are approved by me on real clips.
Features you cannot make stable are reported as such and left disabled.
