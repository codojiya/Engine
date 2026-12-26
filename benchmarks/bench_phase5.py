"""Phase 5 end-to-end benchmark: original vs stabilized native_cpp vs selective neural (DnCNN / SCUNet).

Compares:
- Stabilized Phase 5 native_cpp across real clips (`vid.mp4`, `WhatsApp`) & synthetic clips
  (`synth_lowlight_noisy_360p.mp4`, `synth_h264_1080p_30fps.mp4`).
- Optional DirectML ONNX neural restoration:
  - `dncnn` (MIT, 2.29 MB, luma-only tiled 256x256): `full_frame` and `face_roi`
  - `scunet` (MIT/Apache-2.0, 76.9 MB, non-GAN PSNR RGB tiled 256x256): `face_roi` (and 3s test clip)
- Exports side-by-side comparison videos & PNG sheets to E:\\CreatorEngine\\output\\compare_phase5\\.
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
from engine.effects.neural_restoration import get_model_availability
from engine.effects.stabilise import estimate_motion
from engine.pipeline.backends import get_backend_capabilities
from engine.pipeline.runner import PipelineOptions, run_canonical_pipeline

OUT_CMP = Path(r"E:\CreatorEngine\output\compare_phase5")
OUT_JSON = Path(r"E:\CreatorEngine\benchmarks\phase5_results.json")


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


def _export_triple(src: Path, native_out: Path, neural_out: Path, tag: str, neural_label: str) -> Dict[str, str]:
    OUT_CMP.mkdir(parents=True, exist_ok=True)
    sbs = OUT_CMP / f"{tag}_orig_native_neural.mp4"
    fc = (
        "[0:v]pad=iw:ih+34:0:34:color=0x121212,drawtext=text='ORIGINAL':x=(w-text_w)/2:y=9:fontsize=16:fontcolor=white[v0];"
        "[1:v]pad=iw:ih+34:0:34:color=0x121212,drawtext=text='PHASE 5 NATIVE':x=(w-text_w)/2:y=9:fontsize=16:fontcolor=white[v1];"
        f"[2:v]pad=iw:ih+34:0:34:color=0x121212,drawtext=text='{neural_label}':x=(w-text_w)/2:y=9:fontsize=16:fontcolor=white[v2];"
        "[v0][v1][v2]hstack=inputs=3[vout]"
    )
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src), "-i", str(native_out), "-i", str(neural_out),
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "1:a:0?",
        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18", "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-movflags", "+faststart", "-shortest", str(sbs),
    ], check=True)
    c0, c1, c2 = cv2.VideoCapture(str(src)), cv2.VideoCapture(str(native_out)), cv2.VideoCapture(str(neural_out))
    mid = int(c0.get(cv2.CAP_PROP_FRAME_COUNT) or 100) // 2
    for c in (c0, c1, c2):
        c.set(cv2.CAP_PROP_POS_FRAMES, mid)
    _, f0 = c0.read(); _, f1 = c1.read(); _, f2 = c2.read()
    c0.release(); c1.release(); c2.release()
    def hdr(img, t):
        b = np.full((34, img.shape[1], 3), 18, dtype=np.uint8)
        cv2.putText(b, t, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 245, 245), 1, cv2.LINE_AA)
        return np.vstack([b, img])
    sheet = OUT_CMP / f"{tag}_sheet.png"
    cv2.imwrite(str(sheet), np.hstack([hdr(f0, "ORIGINAL"), hdr(f1, "PHASE 5 NATIVE"), hdr(f2, neural_label)]))
    return {"triple_video": str(sbs), "sheet": str(sheet)}


def _run_one(tag: str, src: Path, out: Path, opts: PipelineOptions) -> Dict:
    proc = psutil.Process()
    rep = run_canonical_pipeline(src, out, opts)
    rss = proc.memory_info().rss / (1024 * 1024)
    pts_s = _extract_pts(src)
    pts_o = _extract_pts(out)
    max_pts_err = max((abs(pts_s[i] - pts_o[i]) for i in range(min(len(pts_s), len(pts_o)))), default=0.0)
    q = _measure_quality(src, out, rep["active_rect"])
    return {
        "tag": tag,
        "profile": opts.runtime_profile,
        "backend_used": rep["backend_used"],
        "neural": rep["neural_restoration"],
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


def main() -> int:
    vid = Path(r"E:\CreatorEngine\input\vid.mp4")
    wa = Path(r"E:\CreatorEngine\input\WhatsApp Video 2026-12-26 at 10.01.32 PM.mp4")
    ll = Path(r"E:\CreatorEngine\work\synthetic_clips\synth_lowlight_noisy_360p.mp4")
    s1080 = Path(r"E:\CreatorEngine\work\synthetic_clips\synth_h264_1080p_30fps.mp4")

    OUT_DIR = Path(r"E:\CreatorEngine\output")
    runs = []

    # 1. Stabilized Phase 5 native baselines
    runs.append(_run_one("vid_native_creator", vid, OUT_DIR / "vid_p5_native_creator.mp4", PipelineOptions(runtime_profile="creator", backend="native_cpp", neural_mode="off")))
    runs.append(_run_one("wa_native_creator", wa, OUT_DIR / "whatsapp_p5_native_creator.mp4", PipelineOptions(runtime_profile="creator", backend="native_cpp", neural_mode="off")))
    runs.append(_run_one("ll360_native_creator", ll, Path(r"E:\CreatorEngine\tmp\ll360_native.mp4"), PipelineOptions(runtime_profile="creator", backend="native_cpp", neural_mode="off")))
    runs.append(_run_one("s1080_native_fast", s1080, Path(r"E:\CreatorEngine\tmp\s1080_p5_fast.mp4"), PipelineOptions(runtime_profile="fast", backend="native_cpp", neural_mode="off")))
    runs.append(_run_one("s1080_native_creator", s1080, Path(r"E:\CreatorEngine\tmp\s1080_p5_creator.mp4"), PipelineOptions(runtime_profile="creator", backend="native_cpp", neural_mode="off")))

    # 2. Selective Neural (DnCNN DirectML — full-frame on lowlight 360p + face_roi on WhatsApp + full_frame on vid.mp4)
    runs.append(_run_one("wa_dncnn_full", wa, OUT_DIR / "whatsapp_p5_dncnn_full.mp4", PipelineOptions(runtime_profile="creator", backend="native_cpp", neural_mode="dncnn", neural_scope="full_frame", neural_strength=0.55)))
    runs.append(_run_one("wa_dncnn_face_roi", wa, OUT_DIR / "whatsapp_p5_dncnn_face_roi.mp4", PipelineOptions(runtime_profile="creator", backend="native_cpp", neural_mode="dncnn", neural_scope="face_roi", neural_strength=0.60)))
    runs.append(_run_one("ll360_dncnn_full", ll, Path(r"E:\CreatorEngine\tmp\ll360_dncnn.mp4"), PipelineOptions(runtime_profile="creator", backend="native_cpp", neural_mode="dncnn", neural_scope="full_frame", neural_strength=0.60)))
    runs.append(_run_one("vid_dncnn_face_roi", vid, OUT_DIR / "vid_p5_dncnn_face_roi.mp4", PipelineOptions(runtime_profile="creator", backend="native_cpp", neural_mode="dncnn", neural_scope="face_roi", neural_strength=0.55)))

    # 3. Export triple comparisons (ORIGINAL | PHASE 5 NATIVE | DNCNN)
    cmps = {}
    cmps["whatsapp_dncnn_full"] = _export_triple(wa, OUT_DIR / "whatsapp_p5_native_creator.mp4", OUT_DIR / "whatsapp_p5_dncnn_full.mp4", "whatsapp_dncnn_full", "DNCNN LUMA FULL")
    cmps["whatsapp_dncnn_face_roi"] = _export_triple(wa, OUT_DIR / "whatsapp_p5_native_creator.mp4", OUT_DIR / "whatsapp_p5_dncnn_face_roi.mp4", "whatsapp_dncnn_face_roi", "DNCNN FACE ROI")
    cmps["vid_dncnn_face_roi"] = _export_triple(vid, OUT_DIR / "vid_p5_native_creator.mp4", OUT_DIR / "vid_p5_dncnn_face_roi.mp4", "vid_dncnn_face_roi", "DNCNN FACE ROI")
    cmps["ll360_dncnn_full"] = _export_triple(ll, Path(r"E:\CreatorEngine\tmp\ll360_native.mp4"), Path(r"E:\CreatorEngine\tmp\ll360_dncnn.mp4"), "ll360_dncnn_full", "DNCNN LUMA FULL")

    for tmp_p in (
        Path(r"E:\CreatorEngine\tmp\ll360_native.mp4"),
        Path(r"E:\CreatorEngine\tmp\ll360_dncnn.mp4"),
        Path(r"E:\CreatorEngine\tmp\s1080_p5_fast.mp4"),
        Path(r"E:\CreatorEngine\tmp\s1080_p5_creator.mp4"),
    ):
        tmp_p.unlink(missing_ok=True)

    payload = {
        "phase": 5,
        "capabilities": get_backend_capabilities(),
        "models": get_model_availability(),
        "runs": runs,
        "comparisons": cmps,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
