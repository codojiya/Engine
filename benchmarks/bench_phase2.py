"""Phase 2 comprehensive validation & benchmark script.

Measures pure processing time (excluding comparison exports), FPS, peak RAM/VRAM,
intermediate disk usage, exact frame counts, PTS timestamp accuracy, audio sync,
motion-compensated temporal consistency, noise & sharpness before vs after.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Dict, List

import av
import cv2
import numpy as np

from engine.analysis.metrics import estimate_noise_sigma
from engine.effects.stabilise import estimate_motion
from engine.pipeline.runner import PipelineOptions, run_canonical_pipeline
from engine.tracking.subject import detect_faces

OUT_CMP = Path(r"E:\CreatorEngine\output\compare_phase2")
RESULTS_JSON = Path(r"E:\CreatorEngine\benchmarks\phase2_results.json")


def _extract_pts_s(path: Path) -> List[float]:
    with av.open(str(path)) as c:
        vs = c.streams.video[0]
        tb = float(vs.time_base)
        return [float(f.pts * tb) for f in c.decode(video=0) if f.pts is not None]


def _motion_compensated_consistency(path: Path, max_pairs: int = 24) -> float:
    """Mean abs residual between consecutive frames after compensating global camera shift."""
    cap = cv2.VideoCapture(str(path))
    prev_gray = None
    residuals: List[float] = []
    idx = 0
    try:
        while len(residuals) < max_pairs:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                dx, dy, da = estimate_motion(prev_gray, gray)
                h, w = gray.shape
                m = np.array([[np.cos(da), -np.sin(da), dx], [np.sin(da), np.cos(da), dy]], dtype=np.float32)
                warped = cv2.warpAffine(prev_gray, m, (w, h), borderMode=cv2.BORDER_REFLECT)
                residuals.append(float(np.mean(cv2.absdiff(gray, warped))))
            prev_gray = gray
            idx += 1
    finally:
        cap.release()
    return round(float(np.mean(residuals)), 4) if residuals else 0.0


def _quick_quality(path: Path, active_rect: List[int]) -> Dict[str, float]:
    ax, ay, aw, ah = active_rect
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
    step = max(1, total // 10)
    p1s, p50s, p99s, hi_clips, sigmas, sharps = [], [], [], [], [], []
    for idx in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        roi = fr[ay:ay + ah, ax:ax + aw] if (aw > 8 and ah > 8) else fr
        g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        p1, p50, p99 = np.percentile(g, [1, 50, 99])
        p1s.append(float(p1))
        p50s.append(float(p50))
        p99s.append(float(p99))
        hi_clips.append(float(np.mean(g >= 250) * 100.0))
        sigmas.append(estimate_noise_sigma(g))
        sharps.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
    cap.release()
    return {
        "p1_avg": round(float(np.mean(p1s)), 2),
        "p50_avg": round(float(np.mean(p50s)), 2),
        "p99_avg": round(float(np.mean(p99s)), 2),
        "highlight_clip_pct": round(float(np.mean(hi_clips)), 3),
        "noise_sigma": round(float(np.mean(sigmas)), 3),
        "sharpness_laplacian": round(float(np.mean(sharps)), 2),
    }


def _export_sbs_and_crop(src: Path, out: Path, tag: str) -> Dict[str, str]:
    OUT_CMP.mkdir(parents=True, exist_ok=True)
    sbs_mp4 = OUT_CMP / f"{tag}_original_vs_p2.mp4"
    fc = (
        "[0:v]pad=iw:ih+34:0:34:color=0x121212,drawtext=text='ORIGINAL':x=(w-text_w)/2:y=9:fontsize=16:fontcolor=white[v0];"
        "[1:v]pad=iw:ih+34:0:34:color=0x121212,drawtext=text='PHASE 2 CLEAN GRADE':x=(w-text_w)/2:y=9:fontsize=16:fontcolor=white[v1];"
        "[v0][v1]hstack=inputs=2[vout]"
    )
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src), "-i", str(out),
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "1:a:0?",
        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "19", "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-movflags", "+faststart", "-shortest",
        str(sbs_mp4),
    ], check=True)

    # Mid-frame 200% NN face crop
    co, ce = cv2.VideoCapture(str(src)), cv2.VideoCapture(str(out))
    total = int(co.get(cv2.CAP_PROP_FRAME_COUNT) or 100)
    mid = total // 2
    co.set(cv2.CAP_PROP_POS_FRAMES, mid)
    ce.set(cv2.CAP_PROP_POS_FRAMES, mid)
    _, fo = co.read()
    _, fe = ce.read()
    co.release()
    ce.release()

    dets = detect_faces(fo)
    h, w = fo.shape[:2]
    fx, fy, fw, fh = dets[0].box if dets else (w // 4, h // 5, w // 2, h // 3)
    cs = min(140, w, h)
    cx = max(0, min(w - cs, fx + fw // 2 - cs // 2))
    cy = max(0, min(h - cs, fy + fh // 2 - cs // 2))
    zo = cv2.resize(fo[cy:cy + cs, cx:cx + cs], (cs * 2, cs * 2), interpolation=cv2.INTER_NEAREST)
    ze = cv2.resize(fe[cy:cy + cs, cx:cx + cs], (cs * 2, cs * 2), interpolation=cv2.INTER_NEAREST)

    def _hdr(img, txt):
        b = np.full((34, img.shape[1], 3), 18, dtype=np.uint8)
        cv2.putText(b, txt, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 245, 245), 1, cv2.LINE_AA)
        return np.vstack([b, img])

    crop_png = OUT_CMP / f"{tag}_crop_face_200pct.png"
    cv2.imwrite(str(crop_png), np.hstack([_hdr(zo, "ORIGINAL 200% NN"), _hdr(ze, "PHASE 2 200% NN")]))
    return {"sbs_video": str(sbs_mp4), "crop_face_200pct": str(crop_png)}


def main() -> int:
    jobs = [
        ("vid_480x864_vfr", Path(r"E:\CreatorEngine\input\vid.mp4"), Path(r"E:\CreatorEngine\output\vid_p2_clean_grade.mp4"), True),
        ("whatsapp_848x480_cfr", Path(r"E:\CreatorEngine\input\WhatsApp Video 2026-12-26 at 10.01.32 PM.mp4"), Path(r"E:\CreatorEngine\output\whatsapp_p2_clean_grade.mp4"), True),
        ("synth_1080p_30fps", Path(r"E:\CreatorEngine\work\synthetic_clips\synth_h264_1080p_30fps.mp4"), Path(r"E:\CreatorEngine\tmp\synth_1080p_p2.mp4"), False),
    ]

    results = []
    for tag, src, out, make_cmp in jobs:
        rep = run_canonical_pipeline(src, out, PipelineOptions())
        src_pts = _extract_pts_s(src)
        out_pts = _extract_pts_s(out)
        n_min = min(len(src_pts), len(out_pts))
        max_pts_err = max((abs(src_pts[i] - out_pts[i]) for i in range(n_min)), default=0.0)
        mc_src = _motion_compensated_consistency(src)
        mc_out = _motion_compensated_consistency(out)
        q_src = _quick_quality(src, rep["active_rect"])
        q_out = _quick_quality(out, rep["active_rect"])
        entry = {
            "tag": tag,
            "note": "real footage" if "synth" not in tag else "SYNTHETIC 1080p (no real 1080p portrait supplied)",
            "status": rep["status"],
            "frames_in": rep["frames_source"],
            "frames_out": rep["frames_output"],
            "frame_count_exact": rep["frame_count_exact"],
            "max_pts_error_s": round(max_pts_err, 6),
            "audio_sample_rate_out": rep["audio_sample_rate_out"],
            "duration_delta_s": rep["verification"]["metrics"]["duration_delta_s"],
            "timings_s": rep["timings_s"],
            "processing_fps": rep["processing_fps"],
            "peak_vram_mb": rep["peak_vram_mb"],
            "peak_sys_ram_gb": rep["peak_sys_ram_gb"],
            "intermediate_disk_mb": rep["intermediate_disk_mb"],
            "border_detected": rep["border_detected"],
            "active_rect": rep["active_rect"],
            "encoder_used": rep["encoder_used"],
            "fallback_from": rep["fallback_from"],
            "motion_comp_residual_src": mc_src,
            "motion_comp_residual_out": mc_out,
            "quality_src": q_src,
            "quality_out": q_out,
            "guardrail_notes": rep["guardrail_notes"],
            "restoration_reasons": rep["restoration"]["reasons"] if rep["restoration"] else [],
            "issues": rep["verification"]["issues"],
        }
        if make_cmp:
            entry["comparisons"] = _export_sbs_and_crop(src, out, tag)
        else:
            out.unlink(missing_ok=True)
        results.append(entry)

    # Also test Subject Lock + vertical reframe + face-aware simulated lighting on vid.mp4
    sl_out = OUT_CMP / "vid_subject_lock_window_light.mp4"
    sl_rep = run_canonical_pipeline(
        Path(r"E:\CreatorEngine\input\vid.mp4"),
        sl_out,
        PipelineOptions(
            lighting_preset="window",
            lighting_strength=0.35,
            subject_lock=True,
            target_aspect=None,
        ),
    )
    sl_summary = {
        "tag": "vid_subject_lock_plus_window_light",
        "status": sl_rep["status"],
        "frames_in": sl_rep["frames_source"],
        "frames_out": sl_rep["frames_output"],
        "frame_count_exact": sl_rep["frame_count_exact"],
        "timings_s": sl_rep["timings_s"],
        "processing_fps": sl_rep["processing_fps"],
        "output": str(sl_out),
    }

    payload = {"phase": 2, "runs": results, "feature_combo_test": sl_summary}
    RESULTS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
