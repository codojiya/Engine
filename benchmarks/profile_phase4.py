"""Fresh profiler for the ACTUAL Phase 3 pipeline (Fast vs Creator on 1080p & WhatsApp)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import av
import cv2
import numpy as np
import psutil

from engine.effects.clean_grade import CleanGradeConfig, CleanGradeNode, build_combined_bgr_lut_u8, subject_aware_skin_mask
from engine.pipeline.analysis_pass import analyze_video_streaming, interpolate_track_states
from engine.pipeline.nodes import BoundedBufferPool, FrameContext
from engine.pipeline.profiles import get_runtime_profile
from engine.pipeline.runner import _MotionGatedTemporalDenoiser

OUT_JSON = Path(r"E:\CreatorEngine\benchmarks\phase4_p3_profile.json")


def _stats(xs: List[float]) -> Dict[str, float]:
    a = np.array(xs, dtype=np.float64) * 1000.0
    return {"median_ms": round(float(np.median(a)), 3), "p95_ms": round(float(np.percentile(a, 95)), 3), "mean_ms": round(float(np.mean(a)), 3)}


def profile_p3(path: Path, profile_name: str, max_frames: int = 30) -> Dict[str, object]:
    rprof = get_runtime_profile(profile_name)
    art = analyze_video_streaming(path, sample_stride=rprof.sample_stride, max_metric_samples=rprof.max_metric_samples, enable_tracking=rprof.enable_face_lift)
    frames: List[np.ndarray] = []
    with av.open(str(path)) as c:
        vs = c.streams.video[0]
        vs.codec_context.thread_type = "AUTO"
        for i, f in enumerate(c.decode(video=0)):
            if i >= max_frames:
                break
            frames.append(f.to_ndarray(format="bgr24"))
    tracks = interpolate_track_states(art.track_keyframes, len(frames))

    cfg = CleanGradeConfig.from_json()
    cfg.enable_local_contrast = rprof.enable_local_contrast
    cfg.enable_sharpen = rprof.enable_sharpen
    cfg.enable_face_lift = rprof.enable_face_lift
    cfg.enable_skin_protect = rprof.enable_skin_protect

    dn = _MotionGatedTemporalDenoiser(temporal_strength=0.25, spatial_strength=0.0)
    lut = build_combined_bgr_lut_u8(black_lift=0.0, ev_shift=0.0, s_curve_strength=cfg.s_curve_strength, highlight_p99_max=cfg.highlight_p99_max, wb_gains_bgr=art.wb_gains_bgr, wb_strength=cfg.wb_strength, warmth_midtones=cfg.warmth_midtones)
    clahe = cv2.createCLAHE(clipLimit=1.25, tileGridSize=(8, 8))
    sat_lut = np.clip(np.arange(256, dtype=np.float32) * cfg.saturation, 0, 255).astype(np.uint8)
    face_lut = np.clip(np.arange(256, dtype=np.float32) * 1.07, 0, 255).astype(np.uint8)

    # Instrument each Phase 3 sub-step separately
    t_dn, t_lut, t_clahe, t_face, t_sat, t_skin, t_sharp, t_full = [], [], [], [], [], [], [], []
    h, w = frames[0].shape[:2]
    sh, sw = max(16, h // 4), max(16, w // 4)
    ema_m = np.zeros((sh, sw), dtype=np.uint8)
    cv2.ellipse(ema_m, (sw // 2, sh // 2), (sw // 6, sh // 4), 0, 0, 360, 255, -1)

    for i, fr in enumerate(frames):
        t0 = time.perf_counter()
        x = dn.process(fr)
        t1 = time.perf_counter()
        u = cv2.LUT(x, lut)
        t2 = time.perf_counter()
        if rprof.enable_local_contrast:
            lab = cv2.cvtColor(u, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = cv2.addWeighted(lab[:, :, 0], 0.85, clahe.apply(cv2.GaussianBlur(lab[:, :, 0], (3, 3), 0.7)), 0.15, 0)
            u = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        t3 = time.perf_counter()
        if rprof.enable_face_lift:
            lifted = cv2.LUT(u, face_lut)
            m_u8 = cv2.resize(ema_m, (w, h), interpolation=cv2.INTER_LINEAR)
            diff = lifted.astype(np.int16) - u.astype(np.int16)
            u = np.clip(u.astype(np.int16) + ((diff * m_u8[:, :, None].astype(np.uint16)) >> 8), 0, 255).astype(np.uint8)
        t4 = time.perf_counter()
        hsv = cv2.cvtColor(u, cv2.COLOR_BGR2HSV)
        s_o = hsv[:, :, 1]
        s_n = cv2.LUT(s_o, sat_lut)
        t5 = time.perf_counter()
        sf = subject_aware_skin_mask(u, tracks[i].face_bbox)
        prot = (sf * (cfg.skin_protect * 255.0)).astype(np.uint16)
        hsv[:, :, 1] = np.clip(s_n.astype(np.int16) + (((s_o.astype(np.int16) - s_n.astype(np.int16)) * prot) >> 8), 0, 255).astype(np.uint8)
        u = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        t6 = time.perf_counter()
        if rprof.enable_sharpen:
            g = cv2.cvtColor(u, cv2.COLOR_BGR2GRAY)
            mag = cv2.add(cv2.convertScaleAbs(cv2.Sobel(g, cv2.CV_16S, 1, 0, ksize=3)), cv2.convertScaleAbs(cv2.Sobel(g, cv2.CV_16S, 0, 1, ksize=3)))
            _, e = cv2.threshold(mag, 28, 255, cv2.THRESH_BINARY)
            e = cv2.GaussianBlur(e, (3, 3), 0)
            bl = cv2.GaussianBlur(u, (0, 0), sigmaX=1.0)
            d = u.astype(np.int16) - bl.astype(np.int16)
            d[np.abs(d) <= 3] = 0
            sc = np.clip(d.astype(np.float32) * 0.3, -14, 14).astype(np.int16)
            u = np.clip(u.astype(np.int16) + ((sc * e[:, :, None].astype(np.int16)) >> 8), 0, 255).astype(np.uint8)
        t7 = time.perf_counter()

        t_dn.append(t1 - t0); t_lut.append(t2 - t1); t_clahe.append(t3 - t2)
        t_face.append(t4 - t3); t_sat.append(t5 - t4); t_skin.append(t6 - t5)
        t_sharp.append(t7 - t6); t_full.append(t7 - t0)

    # Also measure WhatsApp flat/motion noise check
    return {
        "video": path.name,
        "resolution": f"{w}x{h}",
        "profile": profile_name,
        "frames": len(frames),
        "estimated_pixel_fps": round(1000.0 / max(_stats(t_full)["median_ms"], 0.1), 2),
        "ops_ms": {
            "temporal_denoise": _stats(t_dn),
            "combined_cv2_lut": _stats(t_lut),
            "clahe_lab": _stats(t_clahe),
            "face_lift_int16": _stats(t_face),
            "hsv_sat_lut": _stats(t_sat),
            "skin_mask_blend": _stats(t_skin),
            "cored_sobel_sharpen": _stats(t_sharp),
            "total_pixel_loop": _stats(t_full),
        },
        "process_rss_mb": round(psutil.Process().memory_info().rss / (1024 * 1024), 1),
    }


def main() -> int:
    payload = {
        "runs": [
            profile_p3(Path(r"E:\CreatorEngine\work\synthetic_clips\synth_h264_1080p_30fps.mp4"), "fast", 25),
            profile_p3(Path(r"E:\CreatorEngine\work\synthetic_clips\synth_h264_1080p_30fps.mp4"), "creator", 25),
            profile_p3(Path(r"E:\CreatorEngine\input\WhatsApp Video 2026-12-26 at 10.01.32 PM.mp4"), "creator", 30),
        ]
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
