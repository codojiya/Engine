# Dependency & Model Weight Licences

Every dependency, external binary, font, and model weight used by Creator Engine is recorded here.

## Runtime & External Binaries
| Component | Version / Source | Type | Licence | Distribution Notes |
|---|---|---|---|---|
| Python | 3.13.5 (system) | Runtime | PSF-2.0 | Local dev / embeddable Python for Stage 10 redistribution |
| FFmpeg / ffprobe | N-122158-gb9078c0939-20251215 (`C:\ffmpeg\bin`) | External binary | **GPL-3.0** (`--enable-gpl --enable-version3`) | **LOCAL DEV ONLY.** Do NOT redistribute GPL FFmpeg in a proprietary installer; switch to an LGPL build or user-supplied FFmpeg before public distribution. |
| WebView2 Runtime | 159.0.4402.78 (Windows) | System runtime | Microsoft | Pre-installed on Windows 11 |

## Python Packages (`E:\CreatorEngine\.venv`)
| Package | Version | Type | Licence | Distribution Notes |
|---|---|---|---|---|
| numpy | 2.5.5 | Runtime | BSD-3-Clause | OK |
| opencv-python-headless | 5.1.0.95 | Runtime | Apache-2.0 (includes BSD/MIT subcomponents) | OK; audit bundled DLL notices before distribution |
| psutil | 7.2.2 | Runtime | BSD-3-Clause | OK |
| setuptools | 84.2.1 | Build/editable | MIT | Build/dev only |
| av (PyAV) | 19.1.0 | Runtime | BSD-3-Clause (bundles LGPL FFmpeg DLLs) | OK for offline redistribution |
| pytest | 9.2.0 | Dev/QA | MIT | Dev/test only |
| colorama | 0.4.6 | Transitive (pytest) | BSD-3-Clause | Dev/test only |
| iniconfig | 2.3.1 | Transitive (pytest) | MIT | Dev/test only |
| packaging | 26.4 | Transitive (pytest) | Apache-2.0 / BSD-2-Clause | Dev/test only |
| pluggy | 1.7.0 | Transitive (pytest) | MIT | Dev/test only |
| Pygments | 2.21.1 | Transitive (pytest) | BSD-2-Clause | Dev/test only |

## Desktop Frontend Packages (`E:\CreatorEngine\desktop\package.json`)
| Package | Range | Licence | Distribution Notes |
|---|---|---|---|
| react / react-dom | ^18.3.1 | MIT | OK |
| @radix-ui/react-{slider,switch,tabs} | ^1.1.3 / ^1.2.3 | MIT | OK |
| @tauri-apps/api | ^2.2.0 | MIT / Apache-2.0 | OK |
| framer-motion | ^11.15.0 | MIT | OK |
| lucide-react | ^0.469.0 | ISC | OK |
| zustand | ^5.0.2 | MIT | OK |
| vite / typescript / tailwindcss / postcss / autoprefixer | dev | MIT / Apache-2.0 | Build-time only |

## Rust / Tauri Crates (`E:\CreatorEngine\desktop\src-tauri\Cargo.toml`)
| Crate | Version | Licence | Distribution Notes |
|---|---|---|---|
| tauri | 2 | MIT / Apache-2.0 | OK |
| tauri-build | 2 | MIT / Apache-2.0 | Build-time only |
| serde / serde_json | 1 | MIT / Apache-2.0 | OK |

## Build Toolchains
| Tool | Version | Licence |
|---|---|---|
| Rust / Cargo (existing) | 1.98.1 | MIT / Apache-2.0 |
| GCC / MinGW-w64 (`w64devkit`, local) | 16.2.0 (`g++.exe`, `libgomp-1.dll`) | GPL-3.0 with GCC Runtime Library Exception |
| Node.js / npm / pnpm | 24.12.0 / 11.6.2 / 11.9.0 | MIT / Artistic-2.0 |

## Fonts
| Font | Substitute For | Licence | Status |
|---|---|---|---|
| Inter (CSS stack) | FT Kunst Grotesk | SIL OFL 1.1 | Referenced in `tokens.css`; local `.woff2` bundle deferred |
| JetBrains Mono (CSS stack) | Apercu Mono Pro | SIL OFL 1.1 | Referenced in `tokens.css`; local `.woff2` bundle deferred |

## Model Weights (`E:\CreatorEngine\models\`)
| Model File | Source | Size | SHA-256 | Licence | Status |
|---|---|---|---|---|---|
| `face_detection_yunet.onnx` | `opencv/opencv_zoo` `models/face_detection_yunet/face_detection_yunet_2023mar.onnx` | 232,589 bytes | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | **MIT** | **Downloaded & verified** |
| `realesrgan-ncnn-vulkan` (`v0.2.5.0`) + `realesrgan-x4plus` weights | `xinntao/Real-ESRGAN` release `realesrgan-ncnn-vulkan-20220424-windows.zip` | 45,474,481 bytes (zip) | `abc02804e17982a3be33675e4d471e91ea374e65b70167abc09e31acb412802d` | **MIT** (wrapper) / **BSD-3-Clause** (Real-ESRGAN code, weights & ncnn) | **Downloaded for separate test only** |

Planned (not downloaded):
- `portrait_matte.onnx` (Apache-2.0, verify before download) — not downloaded
- `depth_small.onnx` (Apache-2.0, verify before download) — not downloaded
- `upscale_x2.onnx` (BSD-3-Clause, verify before download) — not downloaded
- `face_restore.onnx` (REVIEW REQUIRED — some public weights are non-commercial; OFF by default) — not downloaded
