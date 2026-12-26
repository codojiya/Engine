# Dependency & Model Weight Licences

Every dependency, external binary, font, and model weight used by Creator Engine must be recorded here with its licence and notes.

| Component | Version / Source | Type | Licence | Distribution Notes |
|---|---|---|---|---|
| Python | 3.13.5 (system) | Runtime | PSF-2.0 | Local dev / bundled per installer plan |
| FFmpeg / ffprobe | N-122158-gb9078c0939-20251215 (`C:\ffmpeg\bin`) | External binary | **GPL-3.0** (`--enable-gpl --enable-version3`) | **Local development only.** Switch to LGPL build or user-provided FFmpeg (or comply with GPLv3) before Stage 10 installer redistribution. |
| pytest | 9.2.0 | Dev Python pkg | MIT | Dev/test only |
| numpy | 2.5.5 | Python pkg | BSD-3-Clause | OK for offline desktop redistribution |
| opencv-python-headless | 5.1.0.95 | Python pkg | Apache-2.0 (includes BSD/MIT subcomponents) | OK; verify bundled DLL licences at Stage 10 |
| psutil | 7.2.2 | Python pkg | BSD-3-Clause | OK for offline desktop redistribution |
| colorama | 0.4.6 | Transitive (pytest) | BSD-3-Clause | Dev/test only |
| iniconfig | 2.3.1 | Transitive (pytest) | MIT | Dev/test only |
| packaging | 26.4 | Transitive (pytest) | Apache-2.0 / BSD-2-Clause | Dev/test only |
| pluggy | 1.7.0 | Transitive (pytest) | MIT | Dev/test only |
| Pygments | 2.21.1 | Transitive (pytest) | BSD-2-Clause | Dev/test only |
| setuptools | 84.2.1 | Build/editable install | MIT | Build/dev only |
| Rust toolchain (existing) | 1.98.1 | Build toolchain | MIT / Apache-2.0 | Build-time only |
| Node.js / npm / pnpm | 24.12.0 / 11.6.2 / 11.9.0 | Build toolchain | MIT / Artistic-2.0 | Build-time only |
| Inter (planned Stage 6) | Open-source font | Font | SIL OFL 1.1 | Substitute for FT Kunst Grotesk |
| JetBrains Mono (planned Stage 6) | Open-source font | Font | SIL OFL 1.1 | Substitute for Apercu Mono Pro |

## Model Weights
None downloaded yet.
