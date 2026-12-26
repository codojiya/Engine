"""Phase 6 Virtual Cinematographer benchmark & 5-way visual comparisons:

Compares:
1. Original
2. Phase 5 Native
3. Phase 6 Natural Daylight (`MODNet` matte + virtual window key/fill + bg rolloff)
4. Phase 6 Clean Studio / Clean Tech (`MODNet` matte + `MiDaS-Small` depth blur + studio key/fill + darker bg)
5. Phase 6 Creator Match (reference frame from enhanced portrait + subject/bg balance)

Also benchmarks `pphumanseg` vs `modnet`, `body_lock` + `9:16` vertical reframe, and `1080p` speed/VRAM.
Saves outputs under E:\\CreatorEngine\\output\\compare_phase6\\.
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

from engine.effects.cinematography import get_cinematography_model_status
from engine.pipeline.runner import PipelineOptions, run_canonical_pipeline

OUT_DIR = Path(r"E:\CreatorEngine\output")
OUT_CMP = OUT_DIR / "compare_phase6"
OUT_JSON = Path(r"E:\CreatorEngine\benchmarks\phase6_results.json")


def _extract_pts(path: Path) -> List[float]:
    with av.open(str(path)) as c:
        vs = c.streams.video[0]
        tb = float(vs.time_base)
        return [float(f.pts * tb) for f in c.decode(video=0) if f.pts is not None]


def _run_one(tag: str, src: Path, out: Path, opts: PipelineOptions, check_pts: bool = True) -> Dict:
    proc = psutil.Process()
    rep = run_canonical_pipeline(src, out, opts)
    rss = proc.memory_info().rss / (1024 * 1024)
    max_pts_err = 0.0
    if check_pts:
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
        "issues": rep["verification"]["issues"],
        "fallback_reason": rep["virtual_cinematographer"]["fallback_reason"],
    }


def _export_5way_sheet_and_video(
    orig: Path,
    p5_nat: Path,
    daylight: Path,
    studio: Path,
    cmatch: Path,
    tag: str,
) -> Dict[str, str]:
    OUT_CMP.mkdir(parents=True, exist_ok=True)
    paths = [orig, p5_nat, daylight, studio, cmatch]
    labels = ["1. ORIGINAL", "2. P5 NATIVE", "3. NATURAL DAYLIGHT", "4. CLEAN STUDIO", "5. CREATOR MATCH"]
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
    sheet = OUT_CMP / f"{tag}_5way_sheet.png"
    cv2.imwrite(str(sheet), np.hstack(imgs))

    # Full-motion 5-way comparison video (scaled cleanly to fit standard display while keeping full-res sheet)
    vid_out = OUT_CMP / f"{tag}_5way_video.mp4"
    fc = (
        "[0:v]scale=384:-2,pad=iw:ih+28:0:28:color=0x121212,drawtext=text='1. ORIGINAL':x=(w-text_w)/2:y=7:fontsize=13:fontcolor=white[v0];"
        "[1:v]scale=384:-2,pad=iw:ih+28:0:28:color=0x121212,drawtext=text='2. P5 NATIVE':x=(w-text_w)/2:y=7:fontsize=13:fontcolor=white[v1];"
        "[2:v]scale=384:-2,pad=iw:ih+28:0:28:color=0x121212,drawtext=text='3. DAYLIGHT':x=(w-text_w)/2:y=7:fontsize=13:fontcolor=white[v2];"
        "[3:v]scale=384:-2,pad=iw:ih+28:0:28:color=0x121212,drawtext=text='4. CLEAN STUDIO':x=(w-text_w)/2:y=7:fontsize=13:fontcolor=white[v3];"
        "[4:v]scale=384:-2,pad=iw:ih+28:0:28:color=0x121212,drawtext=text='5. CREATOR MATCH':x=(w-text_w)/2:y=7:fontsize=13:fontcolor=white[v4];"
        "[v0][v1][v2][v3][v4]hstack=inputs=5[vout]"
    )
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(orig), "-i", str(p5_nat), "-i", str(daylight), "-i", str(studio), "-i", str(cmatch),
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "1:a:0?",
        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18", "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-movflags", "+faststart", "-shortest", str(vid_out),
    ], check=True)
    return {"sheet_5way": str(sheet), "video_5way": str(vid_out)}


def main() -> int:
    vid = Path(r"E:\CreatorEngine\input\vid.mp4")
    wa = Path(r"E:\CreatorEngine\input\WhatsApp Video 2026-12-26 at 10.01.32 PM.mp4")
    s1080 = Path(r"E:\CreatorEngine\work\synthetic_clips\synth_h264_1080p_30fps.mp4")

    p5_vid = OUT_DIR / "vid_p5_native_creator.mp4"
    p5_wa = OUT_DIR / "whatsapp_p5_native_creator.mp4"

    # Extract a clean daylight portrait reference from enhanced vid.mp4 (active region, no letterbox bars!)
    ref_png = Path(r"E:\CreatorEngine\data\profiles\phase6_ref_daylight.png")
    ref_png.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(p5_vid))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 90)
    _, rf = cap.read()
    cap.release()
    cv2.imwrite(str(ref_png), rf[112:752, :])

    runs = []
    # vid.mp4 (real 480x864 VFR)
    v_day = OUT_DIR / "vid_p6_natural_daylight.mp4"
    v_stu = OUT_DIR / "vid_p6_clean_studio.mp4"
    v_cm = OUT_DIR / "vid_p6_creator_match.mp4"
    runs.append(_run_one("vid_natural_daylight_modnet", vid, v_day, PipelineOptions(cinema_preset="natural_daylight", seg_backend="modnet", seg_stride=3)))
    runs.append(_run_one("vid_clean_studio_modnet_depth", vid, v_stu, PipelineOptions(cinema_preset="clean_studio", seg_backend="modnet", seg_stride=3, enable_depth_blur=True)))
    runs.append(_run_one("vid_creator_match_modnet", vid, v_cm, PipelineOptions(cinema_preset="auto_creator_match", seg_backend="modnet", seg_stride=3, match_ref_path=ref_png, match_intensity=0.65)))
    # Lightweight PP-HumanSeg speed comparison on vid.mp4
    runs.append(_run_one("vid_clean_studio_pphumanseg", vid, Path(r"E:\CreatorEngine\tmp\vid_pphs.mp4"), PipelineOptions(cinema_preset="clean_studio", seg_backend="pphumanseg", seg_stride=3, enable_depth_blur=True)))
    # Body lock + 9:16 vertical reframe on WhatsApp (landscape -> portrait Shorts/Reels!)
    runs.append(_run_one("wa_body_lock_9x16", wa, OUT_DIR / "whatsapp_p6_body_lock_9x16.mp4", PipelineOptions(cinema_preset="natural_daylight", seg_backend="pphumanseg", seg_stride=3, subject_lock=True, lock_mode="body_lock", target_aspect=9.0/16.0)))

    # WhatsApp (real 848x480 backlit + fast head movement)
    w_day = OUT_DIR / "whatsapp_p6_natural_daylight.mp4"
    w_stu = OUT_DIR / "whatsapp_p6_clean_studio.mp4"
    w_cm = OUT_DIR / "whatsapp_p6_creator_match.mp4"
    runs.append(_run_one("wa_natural_daylight_modnet", wa, w_day, PipelineOptions(cinema_preset="natural_daylight", seg_backend="modnet", seg_stride=3)))
    runs.append(_run_one("wa_clean_studio_modnet_depth", wa, w_stu, PipelineOptions(cinema_preset="clean_studio", seg_backend="modnet", seg_stride=3, enable_depth_blur=True)))
    runs.append(_run_one("wa_creator_match_modnet", wa, w_cm, PipelineOptions(cinema_preset="auto_creator_match", seg_backend="modnet", seg_stride=3, match_ref_path=ref_png, match_intensity=0.65)))

    # Synthetic 1080p throughput/VRAM check with MODNet & PP-HumanSeg
    runs.append(_run_one("s1080_daylight_modnet", s1080, Path(r"E:\CreatorEngine\tmp\s1080_mod.mp4"), PipelineOptions(cinema_preset="natural_daylight", seg_backend="modnet", seg_stride=4)))
    runs.append(_run_one("s1080_studio_pphumanseg_depth", s1080, Path(r"E:\CreatorEngine\tmp\s1080_pphs.mp4"), PipelineOptions(cinema_preset="clean_studio", seg_backend="pphumanseg", seg_stride=4, enable_depth_blur=True)))

    # Export 5-way sheets & videos
    cmps = {
        "vid": _export_5way_sheet_and_video(vid, p5_vid, v_day, v_stu, v_cm, "vid"),
        "whatsapp": _export_5way_sheet_and_video(wa, p5_wa, w_day, w_stu, w_cm, "whatsapp"),
    }

    for tp in (
        Path(r"E:\CreatorEngine\tmp\vid_pphs.mp4"),
        Path(r"E:\CreatorEngine\tmp\s1080_mod.mp4"),
        Path(r"E:\CreatorEngine\tmp\s1080_pphs.mp4"),
    ):
        tp.unlink(missing_ok=True)

    payload = {
        "phase": 6,
        "models": get_cinematography_model_status(),
        "runs": runs,
        "comparisons": cmps,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
