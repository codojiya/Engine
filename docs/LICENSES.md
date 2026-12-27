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
| onnxruntime-directml | 1.24.4 | Runtime (optional neural) | MIT | DirectX 12 GPU EP on Windows; zero CUDA toolkit needed |
| flatbuffers / protobuf / sympy / mpmath | 26.12.11 / 7.37.1 / 1.14.0 / 1.3.0 | Transitive (onnxruntime) | Apache-2.0 / BSD-3-Clause | OK |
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
| @tauri-apps/plugin-dialog | ^2.x | MIT / Apache-2.0 | OK (native OS open/folder pickers) |
| framer-motion | ^11.15.0 | MIT | OK |
| lucide-react | ^0.469.0 | ISC | OK |
| zustand | ^5.0.2 | MIT | OK |
| @tauri-apps/cli | ^2.13.1 (dev) | MIT / Apache-2.0 | Build-time only (NSIS/MSI bundler) |
| vite / typescript / tailwindcss / postcss / autoprefixer | dev | MIT / Apache-2.0 | Build-time only |

## Rust / Tauri Crates (`E:\CreatorEngine\desktop\src-tauri\Cargo.toml`)
| Crate | Version | Licence | Distribution Notes |
|---|---|---|---|
| tauri | 2 | MIT / Apache-2.0 | OK |
| tauri-plugin-dialog | 2 | MIT / Apache-2.0 | OK (native Windows file/folder dialog) |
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
| `scunet_color_real_psnr.onnx` (+ `.onnx.data`) | `Heliosoph/scunet-onnx` (upstream `cszn/SCUNet`) | 76,936,854 bytes total | `231be201...4e88c` / `98825ea1...f3feb` | **MIT** (`LICENSE.txt` upstream) / **Apache-2.0** (HF wrapper) | **Downloaded — optional Phase 5 denoiser (OFF by default)** |
| `dncnn.onnx` (+ `dncnn.data`) | `qualcomm/DnCNN` (`dncnn-onnx-float.zip` v0.70.0) | 2,295,549 bytes (extracted) | `fba6e595...b9d2` (zip) | **MIT** | **Downloaded — optional Phase 5 luma denoiser (OFF by default)** |
| `modnet.onnx` | `Xenova/modnet` (`onnx/model.onnx`) | 25,888,640 bytes | `07c308cf...584df9` | **Apache-2.0** | **Downloaded — Phase 6 portrait matting (`DmlExecutionProvider`)** |
| `pphumanseg_2023mar.onnx` | `opencv/human_segmentation_pphumanseg` | 6,163,938 bytes | `552d8a98...ddf24` | **Apache-2.0** | **Downloaded — Phase 6 lightweight segmentation (`DmlExecutionProvider`)** |
| `midas_v21_small_256.onnx` | `simonguest/midas_v21_small_256x256-ONNX` | 33,204,223 bytes | `32fadaa4...b138f` | **MIT** | **Downloaded — Phase 6 monocular depth (`DmlExecutionProvider`)** |

Evaluated but **NOT downloaded** in Phase 5 (documented in `docs/PHASE5_AUDIT.md`):
- `opencv/deblurring_nafnet` (`deblurring_nafnet_2025may.onnx`, ~91.7 MB) — **MIT** (commercial OK; candidate for future deblurring)
- `FBCNN` (JPEG/compression artifact removal, ~130–288 MB) — **Apache-2.0** (commercial OK)
- `GFPGAN` (face restoration) — **Apache-2.0** code (audit bundled deps; generative risk on identity)
- `FastDVDnet` (video denoising) — **GPL-3.0** (copyleft — incompatible with proprietary bundling)
- `Zero-DCE` (official repo low-light curve CNN) — **CC BY-NC 4.0** (non-commercial)
- `CodeFormer` (face restoration) — **S-Lab License 1.0** (non-commercial)
- `SCI` (low-light enhancement) — Research/repo-dependent terms (verify before commercial use)

Planned (not downloaded):
- `portrait_matte.onnx` (Apache-2.0, verify before download) — not downloaded
- `depth_small.onnx` (Apache-2.0, verify before download) — not downloaded
- `upscale_x2.onnx` (BSD-3-Clause, verify before download) — not downloaded
- `face_restore.onnx` (REVIEW REQUIRED — some public weights are non-commercial; OFF by default) — not downloaded
