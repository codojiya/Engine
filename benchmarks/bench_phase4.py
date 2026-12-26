"""Phase 4 head-to-head benchmark: `native_cpp` (fused OpenMP C++) vs `cpu_python`.

Measures processing-only FPS, total duration, process RSS, peak VRAM, frame/PTS exactness,
audio SR, noise in flat regions, and motion-compensated temporal consistency.
Also saves visual comparisons to E:\\CreatorEngine\\output\\compare_phase4\\.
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
from engine.effects.stabilise import estimate_motion
from engine.pipeline.backends import get_backend_capabilities
from engine.pipeline.runner import PipelineOptions, run_canonical_pipeline

OUT_CMP = Path(r"E:\CreatorEngine\output\compare_phase4")
OUT_JSON = Path(r"E:\CreatorEngine\benchmarks\phase4_results.json")


def _extract_pts(path: Path) -> List[float]:
    with av.open(str(path)) as c:
        vs = c.streams.video[0]
        tb = float(vs.time_base)
        return [float(f.pts * tb) for f in c.decode(video=0) if f.pts is not None]


def _measure_quality(src: Path, out: Path, active_rect: List[int]) -> Dict[str, float]:
    ax, ay, aw, ah = active_rect
    cs, co = cv2.VideoCapture(str(src)), cv2.VideoCapture(str(out))
    total = int(cs.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
    step = max(1, total // 12)
    ns_s, ns_o, fn_s, fn_o, mc_s, mc_o = [], [], [], [], [], []
    prev_s, prev_o = None, None
    flat = None
    for idx in range(0, min(total, 60)):
        oks, fs = cs.read()
        oko, fo = co.read()
        if not oks or not oko:
            break
        gs_f = cv2.cvtColor(fs, cv2.COLOR_BGR2GRAY)
        go_f = cv2.cvtColor(fo, cv2.COLOR_BGR2GRAY)
        gs = gs_f[ay:ay + ah, ax:ax + aw] if (aw > 8 and ah > 8) else gs_f
        go = go_f[ay:ay + ah, ax:ax + aw] if (aw > 8 and ah > 8) else go_f
        if flat is None:
            gx = cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=3)
            flat = np.hypot(gx, gy) < 12.0
        if idx % step == 0 or idx < 12:
            ns_s.append(estimate_noise_sigma(gs))
            ns_o.append(estimate_noise_sigma(go))
            if flat is not None and np.count_nonzero(flat) > 500:
                fn_s.append(float(np.std(cv2.Laplacian(gs.astype(np.float32), cv2.CV_32F)[flat])))
                fn_o.append(float(np.std(cv2.Laplacian(go.astype(np.float32), cv2.CV_32F)[flat])))
        if prev_s is not None and prev_o is not None and len(mc_s) < 20:
            dx, dy, da = estimate_motion(prev_s, gs_f)
            h, w = gs_f.shape
            m = np.array([[np.cos(da), -np.sin(da), dx], [np.sin(da), np.cos(da), dy]], dtype=np.float32)
            mc_s.append(float(np.mean(cv2.absdiff(gs_f, cv2.warpAffine(prev_s, m, (w, h), borderMode=cv2.BORDER_REFLECT)))))
            mc_o.append(float(np.mean(cv2.absdiff(go_f, cv2.warpAffine(prev_o, m, (w, h), borderMode=cv2.BORDER_REFLECT)))))
        prev_s, prev_o = gs_f, go_f
    cs.release()
    co.release()
    return {
        "noise_sigma_src": round(float(np.mean(ns_s)), 4),
        "noise_sigma_out": round(float(np.mean(ns_o)), 4),
        "flat_lap_std_src": round(float(np.mean(fn_s)), 4) if fn_s else 0.0,
        "flat_lap_std_out": round(float(np.mean(fn_o)), 4) if fn_o else 0.0,
        "mc_residual_src": round(float(np.mean(mc_s)), 4) if mc_s else 0.0,
        "mc_residual_out": round(float(np.mean(mc_o)), 4) if mc_o else 0.0,
    }


def _export_sbs(src: Path, out: Path, tag: str) -> Dict[str, str]:
    OUT_CMP.mkdir(parents=True, exist_ok=True)
    sbs = OUT_CMP / f"{tag}_orig_vs_native_cpp.mp4"
    fc = (
        "[0:v]pad=iw:ih+34:0:34:color=0x121212,drawtext=text='ORIGINAL':x=(w-text_w)/2:y=9:fontsize=16:fontcolor=white[v0];"
        "[1:v]pad=iw:ih+34:0:34:color=0x121212,drawtext=text='PHASE 4 NATIVE C++':x=(w-text_w)/2:y=9:fontsize=16:fontcolor=white[v1];"
        "[v0][v1]hstack=inputs=2[vout]"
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
    def hdr(img, t):
        b = np.full((34, img.shape[1], 3), 18, dtype=np.uint8)
        cv2.putText(b, t, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 245, 245), 1, cv2.LINE_AA)
        return np.vstack([b, img])
    sheet = OUT_CMP / f"{tag}_sheet.png"
    cv2.imwrite(str(sheet), np.hstack([hdr(fo, "ORIGINAL"), hdr(fe, "PHASE 4 NATIVE C++")]))
    return {"sbs_video": str(sbs), "sheet": str(sheet)}


def main() -> int:
    caps = get_backend_capabilities()
    proc = psutil.Process()
    runs = []

    matrix = [
        ("vid_480x864_fast_native", Path(r"E:\CreatorEngine\input\vid.mp4"), Path(r"E:\CreatorEngine\tmp\v_fn.mp4"), "fast", "native_cpp", False),
        ("vid_480x864_creator_native", Path(r"E:\CreatorEngine\input\vid.mp4"), Path(r"E:\CreatorEngine\output\vid_p4_native_creator.mp4"), "creator", "native_cpp", True),
        ("whatsapp_848x480_creator_native", Path(r"E:\CreatorEngine\input\WhatsApp Video 2026-12-26 at 10.01.32 PM.mp4"), Path(r"E:\CreatorEngine\output\whatsapp_p4_native_creator.mp4"), "creator", "native_cpp", True),
        ("synth_1080p_fast_native", Path(r"E:\CreatorEngine\work\synthetic_clips\synth_h264_1080p_30fps.mp4"), Path(r"E:\CreatorEngine\tmp\s1080_fn.mp4"), "fast", "native_cpp", False),
        ("synth_1080p_creator_native", Path(r"E:\CreatorEngine\work\synthetic_clips\synth_h264_1080p_30fps.mp4"), Path(r"E:\CreatorEngine\tmp\s1080_cn.mp4"), "creator", "native_cpp", False),
        ("synth_1080p_creator_cpu_py", Path(r"E:\CreatorEngine\work\synthetic_clips\synth_h264_1080p_30fps.mp4"), Path(r"E:\CreatorEngine\tmp\s1080_cp.mp4"), "creator", "cpu_python", False),
    ]

    for tag, src, out, prof, backend, make_cmp in matrix:
        rep = run_canonical_pipeline(src, out, PipelineOptions(runtime_profile=prof, backend=backend))
        rss = proc.memory_info().rss / (1024 * 1024)
        pts_s = _extract_pts(src)
        pts_o = _extract_pts(out)
        max_pts_err = max((abs(pts_s[i] - pts_o[i]) for i in range(min(len(pts_s), len(pts_o)))), default=0.0)
        q = _measure_quality(src, out, rep["active_rect"])
        entry = {
            "tag": tag,
            "profile": prof,
            "backend_used": rep["backend_used"],
            "shot_cuts_detected": rep["shot_cuts_detected"],
            "status": rep["status"],
            "frames": f"{rep['frames_source']}->{rep['frames_output']}",
            "frame_count_exact": rep["frame_count_exact"],
            "max_pts_error_s": round(max_pts_err, 6),
            "audio_sr": rep["audio_sample_rate_out"],
            "timings_s": rep["timings_s"],
            "processing_fps": rep["processing_fps"],
            "process_rss_mb": round(rss, 1),
            "peak_vram_mb": rep["peak_vram_mb"],
            "inter_disk_mb": rep["intermediate_disk_mb"],
            "quality_temporal": q,
            "issues": rep["verification"]["issues"],
        }
        if make_cmp:
            entry["comparisons"] = _export_sbs(src, out, tag)
        else:
            out.unlink(missing_ok=True)
        runs.append(entry)

    payload = {"phase": 4, "capabilities": caps, "runs": runs}
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
