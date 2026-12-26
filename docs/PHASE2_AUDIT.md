# Creator Engine — Phase 2 Architecture & Updated Technical Audit

**Date:** 2026-12-26  
**Status:** Phase 2 canonical streaming pipeline implemented, tested (`205/205` regression tests — see final commit), and benchmarked on real clips + `1080p`.  
**Desktop frontend:** Unchanged as instructed.

---

## 1. Consolidated Architecture (`engine/pipeline/`)
One canonical production pipeline replaced ad-hoc PNG/intermediate-MP4 scripts:

```text
engine/
├── pipeline/
│   ├── __init__.py
│   ├── nodes.py          # PipelineNode, FrameContext, BoundedBufferPool, AnalysisArtifacts, ExecutionPlan
│   ├── analysis_pass.py  # PyAV streaming shared analysis: border exclusion, blocking/haze/blur, adaptive YuNet
│   └── runner.py         # Canonical zero-PNG, zero-lossy-MP4, exact-PTS PyAV runner + audio mux + auto cleanup
├── effects/
│   ├── clean_grade.py    # Canonical Clean Grade (float32 LUT, border exclusion, skin refine, CLAHE, noise-aware sharpen)
│   ├── restoration.py    # Intelligent restoration planner & confidence-gated motion deblur node
│   └── face_lighting.py  # Simulated 2D face-aware lighting (window, soft_studio, directional_fill, balanced_ambient)
├── tracking/
│   └── subject_lock.py   # Smooth digital camera follow, headroom, stabilization, vertical reframe, max zoom cap
└── jobs/
    └── gpu_lock.py       # Stale-PID recovery using psutil.pid_exists()
```

Unified CLI (`cli/main.py`):
```powershell
engine process <file> [-o <out>] [--preset data/presets/clean_grade.json]
  [--lighting none|window|soft_studio|directional_fill|balanced_ambient]
  [--lighting-strength 0.30] [--subject-lock] [--reframe source|9:16|16:9]
  [--disable-clean-grade] [--disable-restoration] [--disable-audio-cleanup]
  [--enable-deblur] [--sample-stride 4] [--encoder h264_nvenc] [--cq 18] [--keep-temp]
```

---

## 2. Media Processing Fundamentals Fixed
- **Zero PNG intermediates** & **zero intermediate lossy MP4 encoding** (PyAV `19.1.0`, BSD-3-Clause, LGPL FFmpeg DLLs).
- **Exact VFR timestamps preserved (`max_pts_error_s = 0.0`)** via matching `cctx.time_base = stream.time_base = in_tb` and monotonic `frame.pts` passthrough.
- **Frame-count bugs fixed:**
  - `vid.mp4`: `220 → 220` *(was `221`)*
  - `WhatsApp clip`: `329 → 329` *(was `332`)*
  - `1080p synthetic`: `120 → 120`
- **Audio sample-rate bug fixed:** `loudnorm` preserves source `48000 Hz` *(was upsampled to `96000 Hz` in old `engine process`)*.
- **Automatic cleanup:** `run_*` temp directories deleted inside `finally:` unless `--keep-temp` is passed. `work/` shrunk from `737.36 MB` to **`39.16 MB`**.
- **Source originals untouched:** SHA-256 verified before and after every run.
- **Stale-PID `gpu_lock` recovery:** crashed/killed processes no longer wedge future GPU runs for 300 s.

---

## 3. Feature Honesty Matrix (Updated)
- **Working on real footage (measured):**
  - PyAV streaming exact-PTS encode (`h264_nvenc`, CPU fallback `libx264`)
  - Shared streaming analysis with **black-border exclusion** (`vid.mp4` auto-detected `[0, 112, 480, 640]`, excluding 112 px top/bottom letterbox bars!)
  - Adaptive temporal + light spatial motion-gated denoising (zero ghosting)
  - Upgraded Clean Grade (`float32` tone LUT, adaptive exposure, robust WB, highlight shoulder, subject-aware skin protection, Lab CLAHE dehaze/local contrast, noise-aware Sobel sharpen, 1/4-res EMA face lift mask)
  - Continuous single-stream 48 kHz audio cleanup (`highpass`, `afftdn`, clarity EQ/comp, `loudnorm`)
  - YuNet adaptive-stride face tracking + linear interpolation across frames
  - Simulated face-aware lighting (`window`, `soft_studio`, `directional_fill`, `balanced_ambient`) — **explicitly simulated 2D, NOT neural 3D relighting**
  - Subject Lock (smooth follow + headroom + optical-flow stabilization + max zoom cap) tested on `vid.mp4`
- **Synthetic/unit only or optional:**
  - HDR → SDR tone mapping, rotated metadata auto-orientation, vertical 9:16 reframe, confidence-gated Wiener FFT motion deblur
  - Standalone `Real-ESRGAN x4plus` test (`0.19 fps`, `3926 MB` VRAM) — **NOT enabled for bulk processing**
- **Not built / placeholder:**
  - Body detection (`detect_bodies` returns `[]` on OpenCV 5.1)
  - Neural portrait matting, monocular depth, neural dereverb, neural SR, neural face restoration
  - Desktop UI interactive playback/CRUD & native `.exe`/`.msi` Tauri bundle

---

## 4. Phase 2 Measured Benchmark (`benchmarks/phase2_results.json`)

| Clip | Note | Frames In→Out | Max PTS Err | Audio SR | Analysis (s) | Process+Enc (s) | Mux (s) | Total (s) | FPS | Peak VRAM (MB) | Peak RAM (GB) | Inter Disk (MB) | MC Residual (src→out) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vid.mp4` (`480×864` VFR) | Real | `220→220` | **`0.0 s`** | `48000` | `3.23` | `55.39` | `0.94` | `59.99` | `3.97` | `572` | `12.79` | **`2.83`** | `3.25 → 3.30` |
| `WhatsApp` (`848×480` CFR) | Real | `329→329` | **`0.0 s`** | `48000` | `2.85` | `82.87` | `0.75` | `86.82` | `3.97` | `681` | `12.89` | **`6.37`** | `10.81 → 12.03` |
| `1080p` (`1920×1080` CFR) | Synthetic* | `120→120` | **`0.0 s`** | `48000` | `9.51` | `127.16` | `0.69` | `137.75` | `0.94` | `759` | `13.50` | **`7.88`** | **`2.40 → 2.10`** |
| `vid.mp4` + Subject Lock + Window | Real | `220→220` | — | `48000` | `6.76` | `71.82` | `0.92` | `79.88` | `3.06` | — | — | — | — |

*\*No real 1080p portrait clip was supplied in `input/`; synthetic 1080p used strictly for throughput/memory validation.*

### Active-Region Quality Metrics (Black Borders Excluded)
| Clip | `p1` (src→out) | `p50` (src→out) | `p99` (src→out) | Highlight Clip % (src→out) | Noise σ (src→out) | Sharpness (src→out) |
|---|---:|---:|---:|---:|---:|---:|
| `vid.mp4` (`active_rect=[0,112,480,640]`) | `34.6 → 22.8` | `220.7 → 208.2` | `251.8 → 228.4` | **`23.56% → 0.0%`** | `0.354 → 0.357` | `50.1 → 79.5` |
| `WhatsApp` (`active_rect=[0,0,848,480]`) | `32.1 → 23.4` | `126.6 → 127.8` | `252.8 → 232.5` | **`10.05% → 0.0%`** | `0.637 → 0.782` | `69.0 → 115.5` |
| `1080p` (synthetic) | `29.0 → 35.0` | `143.5 → 116.4` | `222.0 → 197.2` | `0.0% → 0.0%` | `0.599 → 0.685` | `349.0 → 395.3` |

*(Reminder: higher Laplacian sharpness and 0% clipping are **traditional DSP contrast/tone improvements**, not neural optical detail restoration.)*

### Remaining Performance Bottleneck (Honest Next Step)
- Intermediate disk churn dropped **17×** (`48.2 MB → 2.83 MB`), VRAM is tiny (`572–759 MB`), and PTS/frame counts are **bit-exact** — **but** CPU Python per-frame `bilateralFilter` + `HSV` + `YCrCb` + `Sobel` + `BGR24` PyAV marshalling caps throughput at **`3.97 fps` (`480p`) / `0.94 fps` (`1080p`)**. Moving the tone/colour/denoise math to GPU (OpenCL/CUDA/Vulkan shader or FFmpeg `lut3d` + `nlmeans_opencl`) is the highest-leverage Phase 3 speedup.

### Comparison Outputs (`E:\CreatorEngine\output\compare_phase2\`)
- `vid_480x864_vfr_original_vs_p2.mp4`
- `vid_480x864_vfr_crop_face_200pct.png`
- `whatsapp_848x480_cfr_original_vs_p2.mp4`
- `whatsapp_848x480_cfr_crop_face_200pct.png`
- `vid_subject_lock_window_light.mp4`
