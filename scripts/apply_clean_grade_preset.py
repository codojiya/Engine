"""Apply E:\\CreatorEngine\\data\\presets\\clean_grade.json to input video with:
- Real wiring of every preset key
- Exact resolution, frame count, and VFR timestamps preserved (ffconcat per-frame durations)
- Temporal smoothing of tonal adjustments & YuNet face mask (no pumping)
- Honest guardrails (never force targets that crush shadows, grey blacks, clip highlights, or hurt skin)
- Luma (0-255) p1/p50/p99 min/avg/max measurement on original & result
- Exports to E:\\CreatorEngine\\output\\compare\\
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from engine.audio.enhance import build_audio_filter_chain
from engine.effects.color_grade import skin_tone_mask
from engine.media.hashes import sha256_file
from engine.media.probe import probe_media
from engine.tracking.subject import detect_faces

SRC = Path(r"E:\CreatorEngine\input\vid.mp4")
PRESET_PATH = Path(r"E:\CreatorEngine\data\presets\clean_grade.json")
OUT_VIDEO = Path(r"E:\CreatorEngine\output\vid_clean_grade_tuned.mp4")
CMP_DIR = Path(r"E:\CreatorEngine\output\compare")
WORK_DIR = Path(r"E:\CreatorEngine\work\clean_grade_tuned")


def _run(cmd: List[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed:\n{' '.join(cmd)}\n{r.stderr.strip()}")


def _get_frame_pts(mp4_path: Path) -> List[float]:
    r = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "frame=best_effort_timestamp_time",
            "-of", "csv=p=0", str(mp4_path),
        ],
        capture_output=True, text=True, check=False,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe pts failed: {r.stderr.strip()}")
    pts = [float(x.strip()) for x in r.stdout.splitlines() if x.strip() and x.strip() != "N/A"]
    return pts


def _luma_percentiles(frame_bgr: np.ndarray) -> Tuple[float, float, float]:
    y = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    p1, p50, p99 = np.percentile(y, [1, 50, 99])
    return float(p1), float(p50), float(p99)


def _summarize_stats(stats: List[Tuple[float, float, float]]) -> Dict[str, Dict[str, float]]:
    arr = np.array(stats, dtype=np.float64)
    out = {}
    for idx, key in enumerate(("p1", "p50_median", "p99")):
        col = arr[:, idx]
        out[key] = {
            "min": round(float(np.min(col)), 2),
            "avg": round(float(np.mean(col)), 2),
            "max": round(float(np.max(col)), 2),
        }
    return out


def _label_header(img: np.ndarray, text: str, hh: int = 34) -> np.ndarray:
    _, w = img.shape[:2]
    band = np.full((hh, w, 3), 18, dtype=np.uint8)
    cv2.putText(band, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (245, 245, 245), 1, cv2.LINE_AA)
    return np.vstack([band, img])


def _safe_crop(img: np.ndarray, x: int, y: int, cw: int, ch: int) -> np.ndarray:
    h, w = img.shape[:2]
    cw, ch = min(cw, w), min(ch, h)
    x = max(0, min(w - cw, x))
    y = max(0, min(h - ch, y))
    return img[y:y + ch, x:x + cw]


def main() -> int:
    preset = json.loads(PRESET_PATH.read_text(encoding="utf-8"))
    black_target = float(preset["black_point_target"])
    black_lo, black_hi = [float(v) for v in preset["black_point_accept"]]
    med_lo, med_hi = [float(v) for v in preset["median_luma_range"]]
    hi_p99_max = float(preset["highlight_p99_max"])
    s_curve = float(preset["s_curve_strength"])
    sat_target = float(preset["saturation"])
    skin_protect = float(preset.get("skin_protect", 0.70))
    face_lift_ev = float(preset["face_lift_ev"])
    mask_smooth = float(preset.get("face_mask_smoothing", 0.20))
    sharpen_amt = float(preset["sharpen_amount"])
    edge_gate = float(preset.get("sharpen_edge_gate", 22.0))
    audio_sr = int(preset["audio_sample_rate"])
    nvenc_cq = int(preset["nvenc_cq"])

    CMP_DIR.mkdir(parents=True, exist_ok=True)
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    (WORK_DIR / "denoised_png").mkdir(parents=True, exist_ok=True)
    (WORK_DIR / "out_png").mkdir(parents=True, exist_ok=True)

    src_hash_before = sha256_file(SRC)
    src_info = probe_media(SRC)
    pts = _get_frame_pts(SRC)

    # Step 1: Deblock + temporal/light spatial denoise BEFORE grading/sharpening
    pre_mp4 = WORK_DIR / "pre_denoised.mp4"
    _run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(SRC), "-fps_mode", "passthrough", "-an",
        "-vf", "deblock=filter=strong:block=8:alpha=0.12:beta=0.07,hqdn3d=1.4:1.0:4.0:3.0",
        "-c:v", "libx264", "-crf", "10", "-preset", "fast", "-pix_fmt", "yuv420p",
        str(pre_mp4),
    ])

    # Load all frames from source (for honest measurements) and pre-denoised (for grading)
    cap_src = cv2.VideoCapture(str(SRC))
    cap_pre = cv2.VideoCapture(str(pre_mp4))
    src_frames: List[np.ndarray] = []
    pre_frames: List[np.ndarray] = []
    while True:
        oks, fs = cap_src.read()
        okp, fp = cap_pre.read()
        if not oks or not okp or fs is None or fp is None:
            break
        src_frames.append(fs)
        pre_frames.append(fp)
    cap_src.release()
    cap_pre.release()

    n = len(pre_frames)
    src_stats = [_luma_percentiles(f) for f in src_frames]
    src_p1_avg = float(np.mean([s[0] for s in src_stats]))
    src_p50_avg = float(np.mean([s[1] for s in src_stats]))
    src_p99_avg = float(np.mean([s[2] for s in src_stats]))

    guardrail_notes: List[str] = []

    # Guardrail for black_point_target (18-22)
    shadow_zero_pct = float(np.mean([np.mean(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) <= 2) * 100.0 for f in src_frames[::max(1, n // 12)]]))
    apply_black_lift = 0.0
    if src_p1_avg < black_lo:
        if shadow_zero_pct > 15.0:
            guardrail_notes.append(
                f"black_point_target ({black_lo:.0f}-{black_hi:.0f}) NOT forced: source p1 avg is {src_p1_avg:.2f} "
                f"with {shadow_zero_pct:.1f}% near-black pixels (lifting pure blacks to {black_target:.0f} would wash out the dark background)."
            )
            apply_black_lift = 0.0
        else:
            apply_black_lift = min(black_target - src_p1_avg, 12.0)

    # Guardrail for median_luma_range (135-150)
    target_ev_global = 0.0
    if src_p50_avg < med_lo:
        ratio = med_lo / max(src_p50_avg, 1.0)
        target_ev_global = min(0.18, float(np.log2(ratio)))  # cap to prevent noise/highlight blowout
        if src_p99_avg >= hi_p99_max:
            guardrail_notes.append(
                f"median_luma_range ({med_lo:.0f}-{med_hi:.0f}) capped softly (ev=+{target_ev_global:.3f}) "
                f"because source p99 avg is already {src_p99_avg:.2f} (above {hi_p99_max:.0f})."
            )
    elif src_p50_avg > med_hi:
        ratio = med_hi / max(src_p50_avg, 1.0)
        target_ev_global = max(-0.18, float(np.log2(ratio)))

    # Smooth highlight shoulder factor when p99 exceeds highlight_p99_max
    if src_p99_avg > hi_p99_max:
        guardrail_notes.append(
            f"highlight_p99_max ({hi_p99_max:.0f}) engaged soft highlight knee (source p99 avg={src_p99_avg:.2f})."
        )

    # Process every frame with temporally smoothed exposure gain & face mask (no pumping!)
    ema_p50: Optional[float] = None
    ema_mask: Optional[np.ndarray] = None
    last_bbox: Optional[Tuple[int, int, int, int]] = None
    out_frames: List[np.ndarray] = []

    for i, frame in enumerate(pre_frames):
        h, w = frame.shape[:2]
        _, p50_cur, p99_cur = _luma_percentiles(frame)
        ema_p50 = p50_cur if ema_p50 is None else (0.88 * ema_p50 + 0.12 * p50_cur)

        # Smooth exposure adjustment (clamped, zero pumping)
        ev_frame = target_ev_global
        if ema_p50 < med_lo:
            ev_frame = max(-0.18, min(0.18, float(np.log2(med_lo / max(ema_p50, 1.0))) * 0.5))
        elif ema_p50 > med_hi:
            ev_frame = max(-0.18, min(0.18, float(np.log2(med_hi / max(ema_p50, 1.0))) * 0.5))

        f = frame.astype(np.float32) / 255.0

        # Black lift (only if guardrail allows)
        if apply_black_lift > 0.0:
            shift = apply_black_lift / 255.0
            f = f + shift * np.clip(1.0 - f * 2.5, 0.0, 1.0)

        # Smooth exposure gain
        if abs(ev_frame) > 1e-4:
            f = np.clip(f * (2.0 ** (ev_frame * 0.5)), 0.0, 1.0)

        # Gentle S-curve (s_curve_strength)
        if s_curve > 1e-4:
            f = np.clip(f - (s_curve * 0.35) * np.sin(2.0 * np.pi * f), 0.0, 1.0)

        # Soft highlight roll-off targeting highlight_p99_max (no greying midtones)
        cap = hi_p99_max / 255.0
        knee = 0.88
        over = np.maximum(0.0, f - knee)
        span = max(0.02, cap - knee)
        rolled = knee + span * (over / (over + span))
        f = np.where(f > knee, rolled, f)

        # Soft temporally smoothed face lift (face_lift_ev)
        dets = detect_faces(frame)
        if dets:
            last_bbox = max(dets, key=lambda d: d.area).box
        cur_mask = np.zeros((h, w), dtype=np.float32)
        if last_bbox is not None:
            fx, fy, fw, fh = last_bbox
            cx, cy = fx + fw // 2, fy + fh // 2
            cv2.ellipse(cur_mask, (cx, cy), (max(1, int(fw * 0.52)), max(1, int(fh * 0.56))), 0, 0, 360, 1.0, -1)
            cur_mask = np.clip(cv2.GaussianBlur(cur_mask, (41, 41), 0), 0.0, 1.0)
        if ema_mask is None:
            ema_mask = cur_mask
        else:
            ema_mask = ema_mask * (1.0 - mask_smooth) + cur_mask * mask_smooth

        if face_lift_ev > 1e-4:
            gain = 2.0 ** (face_lift_ev * 0.65)
            lifted = f * gain
            # Keep whites below cap
            lifted = np.where(lifted > knee, knee + span * (np.maximum(0.0, lifted - knee) / (np.maximum(0.0, lifted - knee) + span)), lifted)
            m3 = ema_mask[:, :, None]
            f = np.clip(f * (1.0 - m3) + lifted * m3, 0.0, 1.0)

        # Saturation with skin-tone protection
        u8 = np.clip(f * 255.0, 0, 255).astype(np.uint8)
        if abs(sat_target - 1.0) > 1e-3:
            hsv = cv2.cvtColor(u8, cv2.COLOR_BGR2HSV).astype(np.float32)
            orig_s = hsv[:, :, 1].copy()
            new_s = orig_s * sat_target
            skin = skin_tone_mask(u8)
            hsv[:, :, 1] = np.clip(orig_s * (skin * skin_protect) + new_s * (1.0 - skin * skin_protect), 0, 255)
            u8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        # Edge-masked light sharpen AFTER denoise (never amplify flat skin/blocks!)
        if sharpen_amt > 1e-4:
            gray = cv2.cvtColor(u8, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.hypot(gx, gy)
            emask = np.clip((mag - edge_gate) / 55.0, 0.0, 1.0)
            emask = cv2.GaussianBlur(emask, (5, 5), 0)[:, :, None]
            blur = cv2.GaussianBlur(u8, (0, 0), sigmaX=1.0).astype(np.float32)
            detail = u8.astype(np.float32) - blur
            u8 = np.clip(u8.astype(np.float32) + detail * sharpen_amt * emask, 0, 255).astype(np.uint8)

        out_frames.append(u8)
        cv2.imwrite(str(WORK_DIR / "out_png" / f"frame_{i:04d}.png"), u8)

    # Build ffconcat with exact source per-frame durations (preserves VFR timestamps & frame count!)
    concat_file = WORK_DIR / "frames.ffconcat"
    lines = ["ffconcat version 1.0"]
    avg_dur = src_info.duration_s / max(1, n)
    for i in range(n):
        fp = (WORK_DIR / "out_png" / f"frame_{i:04d}.png").as_posix()
        lines.append(f"file '{fp}'")
        if i + 1 < len(pts):
            dur = max(0.001, pts[i + 1] - pts[i])
        else:
            dur = max(0.001, avg_dur)
        lines.append(f"duration {dur:.6f}")
    # ffconcat quirk: repeat last file so its duration is honoured
    lines.append(f"file '{(WORK_DIR / 'out_png' / f'frame_{n - 1:04d}.png').as_posix()}'")
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Audio cleanup resampled strictly to audio_sample_rate from preset
    af = build_audio_filter_chain(
        highpass_enabled=True, highpass_hz=80.0,
        denoise_enabled=True, denoise_nr_db=10.0,
        voice_clarity_enabled=True, clarity_strength=0.45,
        loudness_enabled=True, target_lufs=-16.0, true_peak_db=-1.5,
    )
    _run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(concat_file),
        "-i", str(SRC),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-fps_mode", "passthrough",
        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(nvenc_cq), "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
        "-af", ",".join(af), "-ar", str(audio_sr), "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart+write_colr",
        "-shortest", str(OUT_VIDEO),
    ])

    # Measure final encoded output luma percentiles (not just pre-encode!)
    cap_res = cv2.VideoCapture(str(OUT_VIDEO))
    res_frames: List[np.ndarray] = []
    while True:
        ok, fr = cap_res.read()
        if not ok or fr is None:
            break
        res_frames.append(fr)
    cap_res.release()
    res_stats = [_luma_percentiles(f) for f in res_frames]

    # Export comparison artifacts to output/compare/
    sbs_out = CMP_DIR / "clean_grade_sbs_video.mp4"
    hh = 34
    fc = (
        f"[0:v]pad=iw:ih+{hh}:0:{hh}:color=0x121212,drawtext=text='ORIGINAL':x=(w-text_w)/2:y=9:fontsize=16:fontcolor=white[v0];"
        f"[1:v]pad=iw:ih+{hh}:0:{hh}:color=0x121212,drawtext=text='CLEAN GRADE':x=(w-text_w)/2:y=9:fontsize=16:fontcolor=white[v1];"
        f"[v0][v1]hstack=inputs=2[vout]"
    )
    _run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(SRC), "-i", str(OUT_VIDEO),
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "1:a:0?",
        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(nvenc_cq), "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-movflags", "+faststart", "-shortest",
        str(sbs_out),
    ])

    mid = min(len(src_frames), len(res_frames)) // 2
    orig_still = CMP_DIR / "clean_grade_fullres_original.png"
    res_still = CMP_DIR / "clean_grade_fullres_result.png"
    cv2.imwrite(str(orig_still), src_frames[mid])
    cv2.imwrite(str(res_still), res_frames[mid])

    dets_m = detect_faces(src_frames[mid])
    h, w = src_frames[mid].shape[:2]
    fx, fy, fw, fh = dets_m[0].box if dets_m else (w // 4, h // 5, w // 2, h // 3)
    cs = 140
    cx, cy = fx + fw // 2 - cs // 2, fy + fh // 2 - cs // 2
    co = cv2.resize(_safe_crop(src_frames[mid], cx, cy, cs, cs), (cs * 2, cs * 2), interpolation=cv2.INTER_NEAREST)
    cr = cv2.resize(_safe_crop(res_frames[mid], cx, cy, cs, cs), (cs * 2, cs * 2), interpolation=cv2.INTER_NEAREST)
    crop_out = CMP_DIR / "clean_grade_crop_face_200pct.png"
    cv2.imwrite(str(crop_out), np.hstack([_label_header(co, "ORIGINAL 200% NN"), _label_header(cr, "CLEAN GRADE 200% NN")]))

    out_info = probe_media(OUT_VIDEO).to_dict()
    src_hash_after = sha256_file(SRC)
    assert src_hash_before == src_hash_after, "CRITICAL: source hash changed!"

    report = {
        "input": str(SRC),
        "input_note": "No full-res original camera file present in input/; used vid.mp4 (480x864 VFR ~12.96fps, 1.79 Mbps). WhatsApp 848x480 clip also present.",
        "source_sha256_unchanged": True,
        "preset_file": str(PRESET_PATH),
        "preset_values": preset,
        "guardrail_notes": guardrail_notes,
        "frames_source": len(src_frames),
        "frames_output": out_info["nb_frames"],
        "resolution_preserved": (out_info["width"] == src_info.width and out_info["height"] == src_info.height),
        "duration_source_s": src_info.duration_s,
        "duration_output_s": out_info["duration_s"],
        "audio_sample_rate_output": out_info["audio_sample_rate"],
        "luma_original_0_255": _summarize_stats(src_stats),
        "luma_result_0_255": _summarize_stats(res_stats),
        "outputs": {
            "full_video": str(OUT_VIDEO),
            "sbs_video": str(sbs_out),
            "fullres_original": str(orig_still),
            "fullres_result": str(res_still),
            "crop_face_200pct": str(crop_out),
        },
    }
    rep_path = CMP_DIR / "clean_grade_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
