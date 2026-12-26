"""Phase 3 profiler (median & p95 ms/frame per op, CPU vs OpenCL w/ transfer overhead,
process RSS, VRAM) + noise & temporal ablation suite.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, List

import av
import cv2
import numpy as np
import psutil

from engine.analysis.metrics import estimate_noise_sigma
from engine.effects.clean_grade import CleanGradeConfig, build_tone_lut, subject_aware_skin_mask
from engine.effects.face_lighting import FaceAwareLightingNode
from engine.pipeline.nodes import AnalysisArtifacts, BoundedBufferPool, FrameContext, FrameTrackState
from engine.tracking.subject import detect_faces

OUT_JSON = Path(r"E:\CreatorEngine\benchmarks\phase3_profile.json")


def _stats_ms(times_s: List[float]) -> Dict[str, float]:
    ms = np.array(times_s, dtype=np.float64) * 1000.0
    return {
        "median_ms": round(float(np.median(ms)), 3),
        "p95_ms": round(float(np.percentile(ms, 95)), 3),
        "mean_ms": round(float(np.mean(ms)), 3),
    }


def _vram_mb() -> float:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            return float(r.stdout.strip().splitlines()[0])
    except Exception:
        pass
    return 0.0


def profile_video(path: Path, max_frames: int = 60) -> Dict[str, object]:
    proc = psutil.Process()
    rss_start = proc.memory_info().rss / (1024 * 1024)
    vram_start = _vram_mb()

    # Decode sample frames first
    t_dec: List[float] = []
    frames: List[np.ndarray] = []
    with av.open(str(path)) as c:
        vs = c.streams.video[0]
        vs.codec_context.thread_type = "AUTO"
        for i, f in enumerate(c.decode(video=0)):
            if i >= max_frames:
                break
            t0 = time.perf_counter()
            arr = f.to_ndarray(format="bgr24")
            t_dec.append(time.perf_counter() - t0)
            frames.append(arr)

    h, w = frames[0].shape[:2]
    lut = build_tone_lut(black_lift=0.0, ev_shift=0.05, s_curve_strength=0.10, highlight_p99_max=250.0)
    lut_u8 = np.clip(lut * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8))
    bbox = (w // 3, h // 5, w // 3, h // 2)

    def bench_op(fn: Callable[[int, np.ndarray], None]) -> Dict[str, float]:
        ts: List[float] = []
        for i, fr in enumerate(frames):
            t0 = time.perf_counter()
            fn(i, fr)
            ts.append(time.perf_counter() - t0)
        return _stats_ms(ts)

    # Individual CPU ops
    op_bilat = bench_op(lambda i, fr: cv2.bilateralFilter(fr, d=3, sigmaColor=20.0, sigmaSpace=8.0))
    op_bilat_d5 = bench_op(lambda i, fr: cv2.bilateralFilter(fr, d=5, sigmaColor=20.0, sigmaSpace=8.0))
    op_fast_denoise = bench_op(lambda i, fr: cv2.GaussianBlur(fr, (3, 3), 0.7))

    prev_ref = {"p": frames[0].copy()}
    def _td(i, fr):
        diff = cv2.absdiff(fr, prev_ref["p"])
        dg = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        w_m = np.clip((14.0 - dg.astype(np.float32)) / 14.0, 0.0, 1.0) * 0.25
        w3 = w_m[:, :, None]
        out = (fr.astype(np.float32) * (1.0 - w3) + prev_ref["p"].astype(np.float32) * w3).astype(np.uint8)
        prev_ref["p"] = out
    op_temp_dn_f32 = bench_op(_td)

    # Fast uint8 LUT-based temporal denoise benchmark
    w_lut = np.clip((14.0 - np.arange(256, dtype=np.float32)) / 14.0, 0.0, 1.0) * 0.25
    prev_u8 = {"p": frames[0].copy()}
    def _td_fast(i, fr):
        diff = cv2.absdiff(fr, prev_u8["p"])
        dg = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        wm = w_lut[dg][:, :, None]
        # blend using cv2 or float16? Measure exact numpy float32 vs cv2
        out = fr + ((prev_u8["p"].astype(np.float32) - fr.astype(np.float32)) * wm).astype(np.int8)
        prev_u8["p"] = out.astype(np.uint8)
    op_temp_dn_fast = bench_op(_td_fast)

    op_clahe = bench_op(lambda i, fr: clahe.apply(cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)[:, :, 0]))
    op_hsv_ycrcb_lab = bench_op(lambda i, fr: (cv2.cvtColor(fr, cv2.COLOR_BGR2HSV), cv2.cvtColor(fr, cv2.COLOR_BGR2YCrCb), cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)))
    op_tone_f32 = bench_op(lambda i, fr: lut[fr])
    op_tone_cvlut = bench_op(lambda i, fr: cv2.LUT(fr, lut_u8))
    op_skin_mask = bench_op(lambda i, fr: subject_aware_skin_mask(fr, bbox))

    def _face_mask_q(i, fr):
        sh, sw = max(16, h // 4), max(16, w // 4)
        m = np.zeros((sh, sw), dtype=np.float32)
        cv2.ellipse(m, (sw // 2, sh // 2), (sw // 6, sh // 4), 0, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (11, 11), 0)
        _ = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    op_face_mask = bench_op(_face_mask_q)

    art = AnalysisArtifacts(str(path), "x", w, h, len(frames), 2.0, False, False, False, 48000, (0, 0, w, h), False, 5, 4, 20, 130, 240, 1, 1, 45, 0.2, 0.5, 1.1, 80, 0.2, [1, 1, 1], 0.02)
    fl_node = FaceAwareLightingNode("soft_studio", 0.3)
    pool = BoundedBufferPool()
    tr = FrameTrackState(0, 0.0, face_bbox=bbox, face_score=0.9, track_id=1)
    op_face_light = bench_op(lambda i, fr: fl_node.process(FrameContext(i, 0.0, "1/30", fr.copy(), art, tr), pool))

    def _sobel_sh(i, fr):
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        em = cv2.GaussianBlur(np.clip((mag - 22.0) / 55.0, 0.0, 1.0), (5, 5), 0)[:, :, None]
        bl = cv2.GaussianBlur(fr, (0, 0), sigmaX=1.0).astype(np.float32)
        _ = np.clip(fr.astype(np.float32) + (fr.astype(np.float32) - bl) * 0.3 * em, 0, 255).astype(np.uint8)
    op_sobel_sh = bench_op(_sobel_sh)

    # Fast uint8 Sobel-masked sharpen using cv2 ops
    def _sobel_sh_fast(i, fr):
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(g, cv2.CV_16S, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_16S, 0, 1, ksize=3)
        mag = cv2.add(cv2.convertScaleAbs(gx), cv2.convertScaleAbs(gy))
        _, edge_u8 = cv2.threshold(mag, 28, 255, cv2.THRESH_TOZERO)
        bl = cv2.GaussianBlur(fr, (0, 0), sigmaX=1.0)
        sh = cv2.addWeighted(fr, 1.3, bl, -0.3, 0)
        _ = np.where(edge_u8[:, :, None] > 0, sh, fr)
    op_sobel_sh_fast = bench_op(_sobel_sh_fast)

    op_alloc_copy = bench_op(lambda i, fr: fr.copy())
    op_yunet = bench_op(lambda i, fr: detect_faces(fr))

    # OpenCL UMat benchmark INCLUDING upload + download transfer overhead
    ocl_res: Dict[str, object] = {"available": cv2.ocl.haveOpenCL()}
    if cv2.ocl.haveOpenCL():
        cv2.ocl.setUseOpenCL(True)
        # warmup
        u_w = cv2.UMat(frames[0])
        _ = cv2.GaussianBlur(u_w, (0, 0), sigmaX=1.0).get()
        t_up, t_ocl_g, t_ocl_b, t_dn = [], [], [], []
        for fr in frames:
            t0 = time.perf_counter()
            u = cv2.UMat(fr)
            t1 = time.perf_counter()
            ug = cv2.GaussianBlur(u, (0, 0), sigmaX=1.0)
            t2 = time.perf_counter()
            ub = cv2.bilateralFilter(ug, d=3, sigmaColor=20.0, sigmaSpace=8.0)
            t3 = time.perf_counter()
            _ = ub.get()
            t4 = time.perf_counter()
            t_up.append(t1 - t0)
            t_ocl_g.append(t2 - t1)
            t_ocl_b.append(t3 - t2)
            t_dn.append(t4 - t3)
        ocl_res["upload"] = _stats_ms(t_up)
        ocl_res["gaussian_blur"] = _stats_ms(t_ocl_g)
        ocl_res["bilateral_d3"] = _stats_ms(t_ocl_b)
        ocl_res["download"] = _stats_ms(t_dn)
        cv2.ocl.setUseOpenCL(False)

    # Encode NVENC benchmark
    enc_tmp = Path(r"E:\CreatorEngine\tmp\prof_enc.mp4")
    t_enc: List[float] = []
    with av.open(str(enc_tmp), mode="w") as oc:
        s = oc.add_stream("h264_nvenc", rate=30)
        cctx = s.codec_context
        cctx.width = w; cctx.height = h; cctx.pix_fmt = "yuv420p"
        cctx.options = {"preset": "p4", "cq": "18", "rc": "vbr"}
        for i, fr in enumerate(frames):
            t0 = time.perf_counter()
            vf = av.VideoFrame.from_ndarray(fr, format="bgr24")
            vf.pts = i
            for pkt in s.encode(vf):
                oc.mux(pkt)
            t_enc.append(time.perf_counter() - t0)
        for pkt in s.encode():
            oc.mux(pkt)
    enc_tmp.unlink(missing_ok=True)

    rss_end = proc.memory_info().rss / (1024 * 1024)
    vram_end = _vram_mb()

    return {
        "video": path.name,
        "resolution": f"{w}x{h}",
        "frames_profiled": len(frames),
        "process_rss_mb_start": round(rss_start, 1),
        "process_rss_mb_end": round(rss_end, 1),
        "vram_mb_start": round(vram_start, 1),
        "vram_mb_end": round(vram_end, 1),
        "ops_ms": {
            "decode_bgr": _stats_ms(t_dec),
            "bilateral_d3": op_bilat,
            "bilateral_d5": op_bilat_d5,
            "gaussian_spatial_denoise": op_fast_denoise,
            "temporal_denoise_f32": op_temp_dn_f32,
            "temporal_denoise_lut_fast": op_temp_dn_fast,
            "clahe_lab": op_clahe,
            "hsv_ycrcb_lab_cvt": op_hsv_ycrcb_lab,
            "tone_lut_f32": op_tone_f32,
            "tone_cv2_lut_u8": op_tone_cvlut,
            "skin_mask": op_skin_mask,
            "face_mask_quarter_res": op_face_mask,
            "face_lighting": op_face_light,
            "sobel_sharpen_f32": op_sobel_sh,
            "sobel_sharpen_fast_u8": op_sobel_sh_fast,
            "alloc_copy": op_alloc_copy,
            "yunet_detect": op_yunet,
            "nvenc_encode": _stats_ms(t_enc),
        },
        "opencl": ocl_res,
    }


def run_ablation(path: Path) -> Dict[str, object]:
    """Measure flat-region noise & temporal diff by turning off each Phase 2 stage individually."""
    from engine.effects.clean_grade import CleanGradeNode
    from engine.pipeline.analysis_pass import analyze_video_streaming, interpolate_track_states
    from engine.pipeline.runner import _MotionGatedTemporalDenoiser

    art = analyze_video_streaming(path, sample_stride=4, max_metric_samples=12, enable_tracking=True)
    ax, ay, aw, ah = art.active_rect

    frames: List[np.ndarray] = []
    with av.open(str(path)) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i >= 45:
                break
            frames.append(f.to_ndarray(format="bgr24"))
    tracks = interpolate_track_states(art.track_keyframes, len(frames))

    # Flat-region mask from frame 0 active area (low local variance -> honest noise measurement!)
    roi0 = cv2.cvtColor(frames[0][ay:ay + ah, ax:ax + aw], cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(roi0, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi0, cv2.CV_32F, 0, 1, ksize=3)
    flat_mask = np.hypot(gx, gy) < 12.0

    def measure_series(frs: List[np.ndarray]) -> Dict[str, float]:
        ns, flat_ns, td = [], [], []
        for i, f in enumerate(frs):
            g = cv2.cvtColor(f[ay:ay + ah, ax:ax + aw], cv2.COLOR_BGR2GRAY)
            ns.append(estimate_noise_sigma(g))
            if np.count_nonzero(flat_mask) > 500:
                lap = cv2.Laplacian(g.astype(np.float32), cv2.CV_32F)
                flat_ns.append(float(np.std(lap[flat_mask])))
            if i > 0:
                td.append(float(np.mean(cv2.absdiff(f, frs[i - 1]))))
        return {
            "noise_sigma": round(float(np.mean(ns)), 4),
            "flat_laplacian_std": round(float(np.mean(flat_ns)), 4) if flat_ns else 0.0,
            "temporal_abs_diff": round(float(np.mean(td)), 4) if td else 0.0,
        }

    variants = {
        "original": dict(spatial=False, temporal=False, grade=False),
        "p2_full": dict(spatial=True, temporal=True, grade=True, clahe=True, sharpen=True, face_lift=True, exposure=True),
        "no_clahe": dict(spatial=True, temporal=True, grade=True, clahe=False, sharpen=True, face_lift=True, exposure=True),
        "no_sharpen": dict(spatial=True, temporal=True, grade=True, clahe=True, sharpen=False, face_lift=True, exposure=True),
        "no_exposure_tone": dict(spatial=True, temporal=True, grade=True, clahe=True, sharpen=True, face_lift=True, exposure=False),
        "no_face_lift": dict(spatial=True, temporal=True, grade=True, clahe=True, sharpen=True, face_lift=False, exposure=True),
        "no_spatial_denoise": dict(spatial=False, temporal=True, grade=True, clahe=True, sharpen=True, face_lift=True, exposure=True),
        "no_temporal_denoise": dict(spatial=True, temporal=False, grade=True, clahe=True, sharpen=True, face_lift=True, exposure=True),
    }

    results = {}
    pool = BoundedBufferPool()
    for vname, kw in variants.items():
        if not kw.get("grade", False):
            results[vname] = measure_series(frames)
            continue
        cfg = CleanGradeConfig.from_json()
        if not kw["clahe"]:
            cfg.local_contrast_strength = 0.0
        if not kw["sharpen"]:
            cfg.sharpen_amount = 0.0
        if not kw["face_lift"]:
            cfg.face_lift_ev = 0.0
        if not kw["exposure"]:
            cfg.median_luma_range = (0.0, 255.0)
            cfg.s_curve_strength = 0.0
        node = CleanGradeNode(cfg)
        dn = _MotionGatedTemporalDenoiser(
            temporal_strength=0.25 if kw["temporal"] else 0.0,
            spatial_strength=0.14 if kw["spatial"] else 0.0,
        )
        out_frs = []
        for i, fr in enumerate(frames):
            x = dn.process(fr)
            ctx = FrameContext(i, 0.0, "1/30", x, art, tracks[i])
            out_frs.append(node.process(ctx, pool).frame_bgr)
        results[vname] = measure_series(out_frs)

    return {"video": path.name, "flat_pixels": int(np.count_nonzero(flat_mask)), "ablation": results}


def main() -> int:
    payload = {
        "profiles": [
            profile_video(Path(r"E:\CreatorEngine\input\vid.mp4"), max_frames=45),
            profile_video(Path(r"E:\CreatorEngine\work\synthetic_clips\synth_h264_1080p_30fps.mp4"), max_frames=30),
        ],
        "ablations": [
            run_ablation(Path(r"E:\CreatorEngine\input\vid.mp4")),
            run_ablation(Path(r"E:\CreatorEngine\input\WhatsApp Video 2026-12-26 at 10.01.32 PM.mp4")),
        ],
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
