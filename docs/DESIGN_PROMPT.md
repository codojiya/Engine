# Design prompt: Creator Engine desktop

docs/DESIGN.md (Cloudflare-inspired) is the source for colours, type, spacing, radius, borders and component style. Read all of it first. If it is missing, stop and ask.

Use its visual language only. No Cloudflare name, logo, illustrations or marketing copy. The product is Creator Engine.

This is a desktop video tool, so where DESIGN.md describes website patterns (hero sections, pricing, footers), do not use them. List any gap or conflict and propose a solution before coding.

## Screens
- Library: drag and drop files or folders, thumbnails, status.
- Review: large video preview, before/after split slider, synced playback, diagnosis with reasons, master strength, per-effect controls, profile picker.
- Profiles: reference frames, create, import, export.
- Queue: progress, current stage, pause, resume, cancel, retry, error details.
- Settings: folders, GPU and VRAM, export presets.

## Requirements
- Design tokens in one file; no hard-coded colours in components.
- Video preview area stays neutral grey or black so colour can be judged.
- Empty, loading, progress, error and low-memory states for every screen.
- Keyboard access, visible focus, readable contrast, reduced-motion support.
- Short, purposeful animation. Works at 1366x768 and above.
- Connect to real engine messages. Any mock data is clearly labelled and removed before the stage passes.

First deliver: token file, app shell and the Review screen, with screenshots. Wait for approval before the other screens.
