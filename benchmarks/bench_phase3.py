"""Phase 3 full benchmark & acceptance comparison against Phase 2.

Tests `fast`, `creator` (default), and `studio` profiles on identical clips:
- vid.mp4 (480x864 VFR, real)
- WhatsApp (848x480 CFR, real)
- synth_h264_1080p_30fps.mp4 (1920x1080 CFR, synthetic — no real 1080p portrait supplied)

Reports processing-only FPS, end-to-end duration, process RSS peak RAM, peak VRAM,
exact frame counts, PTS error, audio SR, motion-compensated temporal consistency,
and flat-region noise before vs after.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Dict, List

import av
import cv2
import numpy as np
import psutil

from engine.analysis.metrics import estimate_noise_sigma
from engine.effects.creator_match import analyze_reference_image, export_match_cube_lut
from engine.effects.stabilise import estimate_motion
from engine.pipeline.runner import PipelineOptions, run_canonical_pipeline
from engine.tracking.subject import detect_faces

OUT_CMP = Path(r"E:\CreatorEngine\output\compare_phase3")
OUT_JSON = Path(r"E:\CreatorEngine\benchmarks\phase3_results.json")


def _extract_pts(path: Path) -> List[float]:
    with av.open(str(path)) as c:
        vs = c.streams.video[0]
        tb = float(vs.time_base)
        return [float(f.pts * tb) for f in c.decode(video=0) if f.pts is not None]


def _measure_quality_and_temporal(src: Path, out: Path, active_rect: List[int]) -> Dict[str, float]:
    ax, ay, aw, ah = active_rect
    cs, co = cv2.VideoCapture(str(src)), cv2.VideoCapture(str(out))
    total = int(cs.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
    step = max(1, total // 12)

    ns_src, ns_out, fn_src, fn_out, sh_src, sh_out = [], [], [], [], [], []
    mc_src, mc_out = [], []
    prev_s, prev_o = None, None
    flat_mask = None

    for idx in range(0, min(total, 60)):
        oks, fs = cs.read()
        oko, fo = co.read()
        if not oks or not oko:
            break
        gs_full = cv2.cvtColor(fs, cv2.COLOR_BGR2GRAY)
        go_full = cv2.cvtColor(fo, cv2.COLOR_BGR2GRAY)
        gs = gs_full[ay:ay + ah, ax:ax + aw] if (aw > 8 and ah > 8) else gs_full
        go = go_full[ay:ay + ah, ax:ax + aw] if (aw > 8 and ah > 8) else go_full

        if flat_mask is None:
            gx = cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=3)
            flat_mask = np.hypot(gx, gy) < 12.0

        if idx % step == 0 or idx < 12:
            ns_src.append(estimate_noise_sigma(gs))
            ns_out.append(estimate_noise_sigma(go))
            if flat_mask is not None and np.count_nonzero(flat_mask) > 500:
                fn_src.append(float(np.std(cv2.Laplacian(gs.astype(np.float32), cv2.CV_32F)[flat_mask])))
                fn_out.append(float(np.std(cv2.Laplacian(go.astype(np.float32), cv2.CV_32F)[flat_mask])))
            sh_src.append(float(cv2.Laplacian(gs, cv2.CV_64F).var()))
            sh_out.append(float(cv2.Laplacian(go, cv2.CV_64F).var()))

        if prev_s is not None and prev_o is not None and len(mc_src) < 20:
            dx, dy, da = estimate_motion(prev_s, gs_full)
            h, w = gs_full.shape
            m = np.array([[np.cos(da), -np.sin(da), dx], [np.sin(da), np.cos(da), dy]], dtype=np.float32)
            mc_src.append(float(np.mean(cv2.absdiff(gs_full, cv2.warpAffine(prev_s, m, (w, h), borderMode=cv2.BORDER_REFLECT)))))
            mc_out.append(float(np.mean(cv2.absdiff(go_full, cv2.warpAffine(prev_o, m, (w, h), borderMode=cv2.BORDER_REFLECT)))))
        prev_s, prev_o = gs_full, go_full

    cs.release()
    co.release()
    return {
        "noise_sigma_src": round(float(np.mean(ns_src)), 4),
        "noise_sigma_out": round(float(np.mean(ns_out)), 4),
        "flat_laplacian_std_src": round(float(np.mean(fn_src)), 4) if fn_src else 0.0,
        "flat_laplacian_std_out": round(float(np.mean(fn_out)), 4) if fn_out else 0.0,
        "sharpness_src": round(float(np.mean(sh_src)), 2),
        "sharpness_out": round(float(np.mean(sh_out)), 2),
        "mc_residual_src": round(float(np.mean(mc_src)), 4) if mc_src else 0.0,
        "mc_residual_out": round(float(np.mean(mc_out)), 4) if mc_out else 0.0,
    }


def _export_sbs(src: Path, out: Path, tag: str, label: str) -> Dict[str, str]:
    OUT_CMP.mkdir(parents=True, exist_ok=True)
    sbs = OUT_CMP / f"{tag}_original_vs_p3.mp4"
    fc = (
        f"[0:v]pad=iw:ih+34:0:34:color=0x121212,drawtext=text='ORIGINAL':x=(w-text_w)/2:y=9:fontsize=16:fontcolor=white[v0];"
        f"[1:v]pad=iw:ih+34:0:34:color=0x121212,drawtext=text='{label}':x=(w-text_w)/2:y=9:fontsize=16:fontcolor=white[v1];"
        f"[v0][v1]hstack=inputs=2[vout]"
    )
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src), "-i", str(out),
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "1:a:0?",
        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18", "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-movflags", "+faststart", "-shortest", str(sbs),
    ], check=True)

    co, ce = cv2.VideoCapture(str(src)), cv2.VideoCapture(str(out))
    mid = int(co.get(cv2.CAP_PROP_FRAME_COUNT) or 100) // 2
    co.set(cv2.CAP_PROP_POS_FRAMES, mid); ce.set(cv2.CAP_PROP_POS_FRAMES, mid)
    _, fo = co.read(); _, fe = ce.read()
    co.release(); ce.release()
    full_png = OUT_CMP / f"{tag}_fullres_sheet.png"
    def hdr(img, t):
        b = np.full((34, img.shape[1], 3), 18, dtype=np.uint8)
        cv2.putText(b, t, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 245, 245), 1, cv2.LINE_AA)
        return np.vstack([b, img])
    cv2.imwrite(str(full_png), np.hstack([hdr(fo, "ORIGINAL"), hdr(fe, label)]))
    return {"sbs_video": str(sbs), "fullres_sheet": str(full_png)}


def main() -> int:
    OUT_CMP.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process()
    runs = []

    matrix = [
        ("vid_480x864_fast", Path(r"E:\CreatorEngine\input\vid.mp4"), Path(r"E:\CreatorEngine\tmp\vid_p3_fast.mp4"), "fast", False),
        ("vid_480x864_creator", Path(r"E:\CreatorEngine\input\vid.mp4"), Path(r"E:\CreatorEngine\output\vid_p3_creator.mp4"), "creator", True),
        ("whatsapp_848x480_creator", Path(r"E:\CreatorEngine\input\WhatsApp Video 2026-12-26 at 10.01.32 PM.mp4"), Path(r"E:\CreatorEngine\output\whatsapp_p3_creator.mp4"), "creator", True),
        ("synth_1080p_fast", Path(r"E:\CreatorEngine\work\synthetic_clips\synth_h264_1080p_30fps.mp4"), Path(r"E:\CreatorEngine\tmp\s1080_fast.mp4"), "fast", False),
        ("synth_1080p_creator", Path(r"E:\CreatorEngine\work\synthetic_clips\synth_h264_1080p_30fps.mp4"), Path(r"E:\CreatorEngine\tmp\s1080_creator.mp4"), "creator", False),
        ("synth_1080p_studio", Path(r"E:\CreatorEngine\work\synthetic_clips\synth_h264_1080p_30fps.mp4"), Path(r"E:\CreatorEngine\tmp\s1080_studio.mp4"), "studio", False),
    ]

    for tag, src, out, prof, make_cmp in matrix:
        rss_before = proc.memory_info().rss / (1024 * 1024)
        rep = run_canonical_pipeline(src, out, PipelineOptions(runtime_profile=prof))
        rss_after = proc.memory_info().rss / (1024 * 1024)
        pts_s = _extract_pts(src)
        pts_o = _extract_pts(out)
        max_pts_err = max((abs(pts_s[i] - pts_o[i]) for i in range(min(len(pts_s), len(pts_o)))), default=0.0)
        q = _measure_quality_and_temporal(src, out, rep["active_rect"])
        entry = {
            "tag": tag,
            "profile": prof,
            "status": rep["status"],
            "frames_in": rep["frames_source"],
            "frames_out": rep["frames_output"],
            "frame_count_exact": rep["frame_count_exact"],
            "max_pts_error_s": round(max_pts_err, 6),
            "audio_sr_out": rep["audio_sample_rate_out"],
            "timings_s": rep["timings_s"],
            "processing_fps": rep["processing_fps"],
            "process_rss_mb_after": round(rss_after, 1),
            "peak_vram_mb": rep["peak_vram_mb"],
            "inter_disk_mb": rep["intermediate_disk_mb"],
            "encoder": rep["encoder_used"],
            "quality_temporal": q,
            "issues": rep["verification"]["issues"],
        }
        if make_cmp:
            entry["comparisons"] = _export_sbs(src, out, tag, f"PHASE 3 {prof.upper()}")
        else:
            out.unlink(missing_ok=True)
        runs.append(entry)

    # Creator Match Engine end-to-end validation + reusable .cube LUT export
    ref_img = Path(r"E:\CreatorEngine\output\compare_vid_natural\fullres\natural_film.png")
    cm_prof = analyze_reference_image(ref_img, name="natural_warm_ref")
    lut_path = export_match_cube_lut(cm_prof, Path(r"E:\CreatorEngine\data\profiles\natural_warm_ref.cube"), intensity=0.6)
    cm_out = OUT_CMP / "vid_p3_creator_match.mp4"
    cm_rep = run_canonical_pipeline(
        Path(r"E:\CreatorEngine\input\vid.mp4"),
        cm_out,
        PipelineOptions(runtime_profile="creator", match_ref_path=ref_img, match_intensity=0.6),
    )

    payload = {
        "phase": 3,
        "runs": runs,
        "creator_match_test": {
            "status": cm_rep["status"],
            "frames_in": cm_rep["frames_source"],
            "frames_out": cm_rep["frames_output"],
            "frame_count_exact": cm_rep["frame_count_exact"],
            "processing_fps": cm_rep["processing_fps"],
            "timings_s": cm_rep["timings_s"],
            "lut_exported": str(lut_path),
            "output": str(cm_out),
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
