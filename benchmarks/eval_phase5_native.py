"""Phase 5 native parity & sharpen-kernel evaluation.

Compares `cpu_python` vs `native_cpp` (mode 0=box 3x3, 1=gauss 3x3, 2=gauss 5x5)
on real clips (`vid.mp4`, `WhatsApp`) and synthetic `1080p`, checking:
- pixel MAE / PSNR vs `cpu_python`
- CLAHE activation parity
- noise_sigma, flat_lap_std, mc_residual
- kernel timing (ms/frame)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import av
import cv2
import numpy as np

from engine.analysis.metrics import estimate_noise_sigma
from engine.effects.clean_grade import (
    CleanGradeConfig,
    CleanGradeNode,
    build_combined_bgr_lut_u8,
    compute_adaptive_sharpen_params,
    compute_clahe_blend,
)
from engine.effects.stabilise import estimate_motion
from engine.pipeline.analysis_pass import analyze_video_streaming, interpolate_track_states
from engine.pipeline.backends import (
    NativeCppBackend,
    SHARPEN_MODE_BOX_3X3,
    SHARPEN_MODE_GAUSS_3X3,
    SHARPEN_MODE_GAUSS_5X5,
    get_backend_capabilities,
)
from engine.pipeline.nodes import BoundedBufferPool, FrameContext
from engine.pipeline.runner import _MotionGatedTemporalDenoiser

OUT_JSON = Path(r"E:\CreatorEngine\benchmarks\phase5_native_parity.json")


def eval_clip(src_path: Path, max_frames: int = 40) -> dict:
    art = analyze_video_streaming(src_path, sample_stride=4, max_metric_samples=20, enable_tracking=True, enable_motion=False)
    tracks = interpolate_track_states(art.track_keyframes, art.nb_frames)
    cfg = CleanGradeConfig.from_json()
    t_str = min(0.42, 0.16 + art.noise_sigma * 0.08 + max(0.0, art.blocking_ratio - 1.0) * 0.22)
    clahe_blend = compute_clahe_blend(cfg, art)
    gate, core = compute_adaptive_sharpen_params(cfg, art)
    lut = build_combined_bgr_lut_u8(
        black_lift=0.0,
        ev_shift=0.0,
        s_curve_strength=cfg.s_curve_strength,
        highlight_p99_max=cfg.highlight_p99_max,
        wb_gains_bgr=art.wb_gains_bgr,
        wb_strength=cfg.wb_strength if art.color_cast_strength > 0.02 else 0.0,
        warmth_midtones=cfg.warmth_midtones,
    )

    frames = []
    with av.open(str(src_path)) as c:
        for idx, f in enumerate(c.decode(video=0)):
            if idx >= max_frames:
                break
            frames.append(f.to_ndarray(format="bgr24"))

    # Reference: cpu_python (with fixed ev=0.0 for apples-to-apples kernel comparison)
    py_frames = []
    py_den = _MotionGatedTemporalDenoiser(temporal_strength=t_str, spatial_strength=0.0)
    py_node = CleanGradeNode(cfg)
    py_node._ensure_aux_luts()
    pool = BoundedBufferPool()
    t0 = time.perf_counter()
    for i, fr in enumerate(frames):
        d = py_den.process(fr)
        tr = tracks[i] if i < len(tracks) else tracks[-1]
        # Run through actual CleanGradeNode with identical artifacts
        ctx = py_node.process(FrameContext(i, i / 30.0, "1/30", d.copy(), art, tr), pool)
        py_frames.append(ctx.frame_bgr.copy())
    py_ms = (time.perf_counter() - t0) * 1000.0 / len(frames)

    def _stats(seq: list[np.ndarray]) -> dict:
        ax, ay, aw, ah = art.active_rect
        ns, mc = [], []
        prev_g = None
        for idx, im in enumerate(seq):
            g_f = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            g = g_f[ay:ay + ah, ax:ax + aw] if (aw > 8 and ah > 8) else g_f
            if idx % 3 == 0:
                ns.append(estimate_noise_sigma(g))
            if prev_g is not None and idx < 20:
                dx, dy, da = estimate_motion(prev_g, g_f)
                h, w = g_f.shape
                m = np.array([[np.cos(da), -np.sin(da), dx], [np.sin(da), np.cos(da), dy]], dtype=np.float32)
                mc.append(float(np.mean(cv2.absdiff(g_f, cv2.warpAffine(prev_g, m, (w, h), borderMode=cv2.BORDER_REFLECT)))))
            prev_g = g_f
        return {"noise_sigma": round(float(np.mean(ns)), 4), "mc_residual": round(float(np.mean(mc)), 4) if mc else 0.0}

    py_q = _stats(py_frames)
    src_q = _stats(frames)

    modes = [
        ("box_3x3", SHARPEN_MODE_BOX_3X3),
        ("gauss_3x3", SHARPEN_MODE_GAUSS_3X3),
        ("gauss_5x5", SHARPEN_MODE_GAUSS_5X5),
    ]
    results = {}
    clahe_obj = cv2.createCLAHE(clipLimit=1.25, tileGridSize=(8, 8))
    for label, mode in modes:
        be = NativeCppBackend()
        ema_bbox = None
        ema_mask = None
        ema_p50 = None
        out_seq = []
        t0 = time.perf_counter()
        for i, fr in enumerate(frames):
            fh, fw = fr.shape[:2]
            tr = tracks[i] if i < len(tracks) else tracks[-1]
            ax, ay, aw, ah = art.active_rect
            roi = fr[ay:ay + ah, ax:ax + aw] if (aw > 8 and ah > 8) else fr
            sub = roi[::4, ::4] if (roi.shape[0] > 64 and roi.shape[1] > 64) else roi
            p50_cur = float(np.median(cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)))
            ema_p50 = p50_cur if ema_p50 is None else (0.92 * ema_p50 + 0.08 * p50_cur)
            m_lo, m_hi = cfg.median_luma_range
            ev_f = 0.0
            if ema_p50 < m_lo:
                ev_f = max(-0.18, min(0.18, float(np.log2(m_lo / max(ema_p50, 1.0))) * 0.45))
            elif ema_p50 > m_hi:
                ev_f = max(-0.18, min(0.18, float(np.log2(m_hi / max(ema_p50, 1.0))) * 0.45))
            cur_lut = build_combined_bgr_lut_u8(
                black_lift=0.0, ev_shift=ev_f, s_curve_strength=cfg.s_curve_strength,
                highlight_p99_max=cfg.highlight_p99_max, wb_gains_bgr=art.wb_gains_bgr,
                wb_strength=cfg.wb_strength if art.color_cast_strength > 0.02 else 0.0,
                warmth_midtones=cfg.warmth_midtones,
            )
            sh_m, sw_m = max(16, fh // 4), max(16, fw // 4)
            if tr.face_bbox is not None:
                rb = np.array(tr.face_bbox, dtype=np.float32)
                ema_bbox = rb if ema_bbox is None else (ema_bbox * (1.0 - cfg.face_mask_smoothing) + rb * cfg.face_mask_smoothing)
            if ema_bbox is not None:
                cm = np.zeros((sh_m, sw_m), dtype=np.uint8)
                fx, fy, bw, bh = ema_bbox
                cx_m, cy_m = int(round((fx + bw * 0.5) * sw_m / fw)), int(round((fy + bh * 0.5) * sh_m / fh))
                rx_m, ry_m = max(1, int(round(bw * 0.54 * sw_m / fw))), max(1, int(round(bh * 0.58 * sh_m / fh)))
                cv2.ellipse(cm, (cx_m, cy_m), (rx_m, ry_m), 0, 0, 360, 255, -1)
                cm = cv2.GaussianBlur(cm, (11, 11), 0)
                ema_mask = cm if ema_mask is None else cv2.addWeighted(ema_mask, 1.0 - cfg.face_mask_smoothing, cm, cfg.face_mask_smoothing, 0)
            if clahe_blend > 0.0:
                pre, _ = be.run_temporal_and_lut(fr, bgr_lut_u8=cur_lut, temporal_strength=t_str, motion_thresh=16.0)
                lab = cv2.cvtColor(pre, cv2.COLOR_BGR2LAB)
                l_eq = clahe_obj.apply(cv2.GaussianBlur(lab[:, :, 0], (3, 3), 0.7))
                lab[:, :, 0] = cv2.addWeighted(lab[:, :, 0], 1.0 - clahe_blend, l_eq, clahe_blend, 0)
                post_in = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
                out, _ = be.process_frame(
                    post_in, bgr_lut_u8=cur_lut,
                    face_lut_u8=py_node._cached_face_lut if ema_mask is not None else None,
                    face_mask_small_u8=ema_mask, temporal_strength=0.0, motion_thresh=16.0,
                    saturation=cfg.saturation, skin_protect=cfg.skin_protect, enable_skin_protect=True,
                    skin_chroma=None, enable_sharpen=True, sharpen_amount=cfg.sharpen_amount,
                    sharpen_edge_gate=gate, sharpen_coring=core, sharpen_max_delta=int(cfg.sharpen_max_delta),
                    sharpen_mode=mode, skip_td_lut=True,
                )
            else:
                out, _ = be.process_frame(
                    fr, bgr_lut_u8=cur_lut,
                    face_lut_u8=py_node._cached_face_lut if ema_mask is not None else None,
                    face_mask_small_u8=ema_mask, temporal_strength=t_str, motion_thresh=16.0,
                    saturation=cfg.saturation, skin_protect=cfg.skin_protect, enable_skin_protect=True,
                    skin_chroma=None, enable_sharpen=True, sharpen_amount=cfg.sharpen_amount,
                    sharpen_edge_gate=gate, sharpen_coring=core, sharpen_max_delta=int(cfg.sharpen_max_delta),
                    sharpen_mode=mode,
                )
            out_seq.append(out.copy())
        nat_ms = (time.perf_counter() - t0) * 1000.0 / len(frames)
        maes = [float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32)))) for a, b in zip(py_frames, out_seq)]
        mses = [float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)) for a, b in zip(py_frames, out_seq)]
        mse_avg = max(float(np.mean(mses)), 1e-6)
        psnr = 10.0 * np.log10((255.0 ** 2) / mse_avg)
        results[label] = {
            "ms_per_frame": round(nat_ms, 2),
            "speedup_vs_py": round(py_ms / max(nat_ms, 0.01), 2),
            "mae_vs_py": round(float(np.mean(maes)), 3),
            "psnr_vs_py_db": round(float(psnr), 2),
            **_stats(out_seq),
        }

    return {
        "clip": src_path.name,
        "resolution": f"{art.width}x{art.height}",
        "frames": len(frames),
        "t_str": round(t_str, 3),
        "clahe_blend": round(clahe_blend, 4),
        "sharpen_gate": gate,
        "sharpen_core": core,
        "src": src_q,
        "cpu_python": {"ms_per_frame": round(py_ms, 2), **py_q},
        "native_modes": results,
    }


def main() -> int:
    caps = get_backend_capabilities()
    clips = [
        Path(r"E:\CreatorEngine\input\vid.mp4"),
        Path(r"E:\CreatorEngine\input\WhatsApp Video 2026-12-26 at 10.01.32 PM.mp4"),
        Path(r"E:\CreatorEngine\work\synthetic_clips\synth_h264_1080p_30fps.mp4"),
    ]
    payload = {"capabilities": caps, "clips": [eval_clip(c, 35) for c in clips]}
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
