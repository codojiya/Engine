"""Phase 7 end-to-end benchmark & 4-way visual comparisons:

1. Original
2. Phase 5 Native
3. Phase 6 Clean Studio
4. Phase 7 Natural Creator (fused native C++ compositor + luminance-protected bg + dehalo)

Also directly compares PP-HumanSeg vs MODNet speed & visual hair/shoulder edges,
tests improved chest_up 9:16 vertical reframe with crop_quality_warnings, and measures
end-to-end 1080p FPS against the 10-15 FPS target!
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

from engine.pipeline.runner import PipelineOptions, run_canonical_pipeline

OUT_DIR = Path(r"E:\CreatorEngine\output")
OUT_CMP = OUT_DIR / "compare_phase7"
OUT_JSON = Path(r"E:\CreatorEngine\benchmarks\phase7_results.json")


def _extract_pts(path: Path) -> List[float]:
    with av.open(str(path)) as c:
        vs = c.streams.video[0]
        tb = float(vs.time_base)
        return [float(f.pts * tb) for f in c.decode(video=0) if f.pts is not None]


def _run_one(tag: str, src: Path, out: Path, opts: PipelineOptions) -> Dict:
    proc = psutil.Process()
    rep = run_canonical_pipeline(src, out, opts)
    rss = proc.memory_info().rss / (1024 * 1024)
    ps = _extract_pts(src)
    po = _extract_pts(out)
    max_pts_err = max((abs(ps[i] - po[i]) for i in range(min(len(ps), len(po)))), default=0.0)
    return {
        "tag": tag,
        "cinema_preset": rep["virtual_cinematographer"]["preset"],
        "matte_provider": rep["virtual_cinematographer"]["matte_provider"],
        "depth_provider": rep["virtual_cinematographer"]["depth_provider"],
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
        "framing": rep["framing"],
        "issues": rep["verification"]["issues"],
        "fallback_reason": rep["virtual_cinematographer"]["fallback_reason"],
    }


def _export_4way(orig: Path, p5: Path, p6: Path, p7: Path, tag: str) -> Dict[str, str]:
    OUT_CMP.mkdir(parents=True, exist_ok=True)
    paths = [orig, p5, p6, p7]
    labels = ["1. ORIGINAL", "2. P5 NATIVE", "3. P6 CLEAN STUDIO", "4. P7 NATURAL CREATOR"]
    caps = [cv2.VideoCapture(str(p)) for p in paths]
    mid = int(caps[0].get(cv2.CAP_PROP_FRAME_COUNT) or 100) // 2
    imgs = []
    for c, lbl in zip(caps, labels):
        c.set(cv2.CAP_PROP_POS_FRAMES, mid)
        _, im = c.read()
        c.release()
        b = np.full((34, im.shape[1], 3), 18, dtype=np.uint8)
        cv2.putText(b, lbl, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 245, 245), 1, cv2.LINE_AA)
        imgs.append(np.vstack([b, im]))
    sheet = OUT_CMP / f"{tag}_4way_sheet.png"
    cv2.imwrite(str(sheet), np.hstack(imgs))

    vid_out = OUT_CMP / f"{tag}_4way_video.mp4"
    fc = (
        "[0:v]scale=420:-2,pad=iw:ih+28:0:28:color=0x121212,drawtext=text='1. ORIGINAL':x=(w-text_w)/2:y=7:fontsize=13:fontcolor=white[v0];"
        "[1:v]scale=420:-2,pad=iw:ih+28:0:28:color=0x121212,drawtext=text='2. P5 NATIVE':x=(w-text_w)/2:y=7:fontsize=13:fontcolor=white[v1];"
        "[2:v]scale=420:-2,pad=iw:ih+28:0:28:color=0x121212,drawtext=text='3. P6 CLEAN STUDIO':x=(w-text_w)/2:y=7:fontsize=13:fontcolor=white[v2];"
        "[3:v]scale=420:-2,pad=iw:ih+28:0:28:color=0x121212,drawtext=text='4. P7 NATURAL CREATOR':x=(w-text_w)/2:y=7:fontsize=13:fontcolor=white[v3];"
        "[v0][v1][v2][v3]hstack=inputs=4[vout]"
    )
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(orig), "-i", str(p5), "-i", str(p6), "-i", str(p7),
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "1:a:0?",
        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18", "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-movflags", "+faststart", "-shortest", str(vid_out),
    ], check=True)
    return {"sheet_4way": str(sheet), "video_4way": str(vid_out)}


def _export_seg_compare(pphs_vid: Path, mod_vid: Path, tag: str) -> str:
    OUT_CMP.mkdir(parents=True, exist_ok=True)
    c1, c2 = cv2.VideoCapture(str(pphs_vid)), cv2.VideoCapture(str(mod_vid))
    mid = int(c1.get(cv2.CAP_PROP_FRAME_COUNT) or 100) // 2
    c1.set(cv2.CAP_PROP_POS_FRAMES, mid); c2.set(cv2.CAP_PROP_POS_FRAMES, mid)
    _, f1 = c1.read(); _, f2 = c2.read()
    c1.release(); c2.release()
    def hdr(im, t):
        b = np.full((34, im.shape[1], 3), 18, dtype=np.uint8)
        cv2.putText(b, t, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 245, 245), 1, cv2.LINE_AA)
        return np.vstack([b, im])
    out = OUT_CMP / f"{tag}_pphumanseg_vs_modnet.png"
    cv2.imwrite(str(out), np.hstack([hdr(f1, "PP-HUMANSEG (2.6ms DX12)"), hdr(f2, "MODNET (35.9ms DX12)")]))
    return str(out)


def main() -> int:
    vid = Path(r"E:\CreatorEngine\input\vid.mp4")
    wa = Path(r"E:\CreatorEngine\input\WhatsApp Video 2026-12-26 at 10.01.32 PM.mp4")
    s1080 = Path(r"E:\CreatorEngine\work\synthetic_clips\synth_h264_1080p_30fps.mp4")

    p5_vid = OUT_DIR / "vid_p5_native_creator.mp4"
    p6_vid = OUT_DIR / "vid_p6_clean_studio.mp4"
    p5_wa = OUT_DIR / "whatsapp_p5_native_creator.mp4"
    p6_wa = OUT_DIR / "whatsapp_p6_clean_studio.mp4"

    runs = []
    # vid.mp4: PP-HumanSeg vs MODNet
    v_pphs = OUT_DIR / "vid_p7_natural_creator_pphs.mp4"
    v_mod = OUT_DIR / "vid_p7_natural_creator_modnet.mp4"
    runs.append(_run_one("vid_p7_nc_pphumanseg", vid, v_pphs, PipelineOptions(cinema_preset="natural_creator", seg_backend="pphumanseg", seg_stride=3)))
    runs.append(_run_one("vid_p7_nc_modnet", vid, v_mod, PipelineOptions(cinema_preset="natural_creator", seg_backend="modnet", seg_stride=3)))

    # WhatsApp: PP-HumanSeg vs MODNet + improved chest_up 9:16 vertical reframe
    w_pphs = OUT_DIR / "whatsapp_p7_natural_creator_pphs.mp4"
    w_mod = OUT_DIR / "whatsapp_p7_natural_creator_modnet.mp4"
    w_916 = OUT_DIR / "whatsapp_p7_chest_up_9x16.mp4"
    runs.append(_run_one("wa_p7_nc_pphumanseg", wa, w_pphs, PipelineOptions(cinema_preset="natural_creator", seg_backend="pphumanseg", seg_stride=3)))
    runs.append(_run_one("wa_p7_nc_modnet", wa, w_mod, PipelineOptions(cinema_preset="natural_creator", seg_backend="modnet", seg_stride=3)))
    runs.append(_run_one("wa_p7_chest_up_9x16", wa, w_916, PipelineOptions(cinema_preset="natural_creator", seg_backend="pphumanseg", seg_stride=3, subject_lock=True, lock_mode="body_lock", framing_preset="chest_up", target_aspect=9.0/16.0)))

    # Synthetic 1080p end-to-end throughput test (target >= 10 FPS, toward 15+ FPS!)
    runs.append(_run_one("s1080_p7_nc_pphumanseg", s1080, Path(r"E:\CreatorEngine\tmp\s1080_p7_pphs.mp4"), PipelineOptions(cinema_preset="natural_creator", seg_backend="pphumanseg", seg_stride=4)))
    runs.append(_run_one("s1080_p7_nc_modnet", s1080, Path(r"E:\CreatorEngine\tmp\s1080_p7_mod.mp4"), PipelineOptions(cinema_preset="natural_creator", seg_backend="modnet", seg_stride=4)))
    runs.append(_run_one("s1080_p5_native_fallback", s1080, Path(r"E:\CreatorEngine\tmp\s1080_p7_nat.mp4"), PipelineOptions(cinema_preset="none")))

    cmps = {
        "vid_4way": _export_4way(vid, p5_vid, p6_vid, v_pphs, "vid"),
        "whatsapp_4way": _export_4way(wa, p5_wa, p6_wa, w_pphs, "whatsapp"),
        "vid_seg_cmp": _export_seg_compare(v_pphs, v_mod, "vid"),
        "whatsapp_seg_cmp": _export_seg_compare(w_pphs, w_mod, "whatsapp"),
    }

    # Save mid-frame of improved chest_up 9:16 reframe
    c916 = cv2.VideoCapture(str(w_916))
    c916.set(cv2.CAP_PROP_POS_FRAMES, 160)
    _, f916 = c916.read()
    c916.release()
    cv2.imwrite(str(OUT_CMP / "whatsapp_p7_chest_up_9x16_mid.png"), f916)

    for tp in (
        Path(r"E:\CreatorEngine\tmp\s1080_p7_pphs.mp4"),
        Path(r"E:\CreatorEngine\tmp\s1080_p7_mod.mp4"),
        Path(r"E:\CreatorEngine\tmp\s1080_p7_nat.mp4"),
    ):
        tp.unlink(missing_ok=True)

    payload = {"phase": 7, "runs": runs, "comparisons": cmps}
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
