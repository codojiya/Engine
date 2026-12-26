"""Goal run: remove dots/blocks, rich grade, masked light sharpen, and separate tiled Real-ESRGAN test.

Outputs to E:\\CreatorEngine\\output\\compare_clean_grade\\:
  - 3s videos (original, cleaned_graded, ai_blend_low, ai_blend_medium, 4up comparison) with sound
  - Full-size stills (unlabelled PNGs in fullres/)
  - 200% nearest-neighbour (INTER_NEAREST) face crops
  - report.json with exact timings, peak VRAM, flicker metrics, and face stability check
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from engine.audio.enhance import build_audio_filter_chain
from engine.media.hashes import sha256_file
from engine.tracking.subject import detect_faces

SRC = Path(r"E:\CreatorEngine\input\WhatsApp Video 2026-12-26 at 10.01.32 PM.mp4")
OUT_DIR = Path(r"E:\CreatorEngine\output\compare_clean_grade")
FULLRES_DIR = OUT_DIR / "fullres"
WORK_DIR = Path(r"E:\CreatorEngine\work\clean_grade_run")
ESRGAN_EXE = Path(r"E:\CreatorEngine\models\realesrgan-ncnn-vulkan\realesrgan-ncnn-vulkan.exe")

START_S = 2.0
DUR_S = 3.0


def _run(cmd: List[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed:\n{' '.join(cmd)}\n{r.stderr.strip()}")


def _sample_vram_mb() -> Optional[int]:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            return int(float(r.stdout.strip().splitlines()[0]))
    except Exception:
        pass
    return None


def _soft_face_lift_and_masked_sharpen(frame_bgr: np.ndarray, face_bbox: Optional[Tuple[int, int, int, int]]) -> np.ndarray:
    """Apply soft localized face lift + light edge-masked sharpen (eyes/hair/glasses only, not flat skin/dots)."""
    h, w = frame_bgr.shape[:2]
    out = frame_bgr.astype(np.float32)

    # 1. Soft face lift (warm natural, preserves whites/background)
    if face_bbox is not None:
        fx, fy, fw, fh = face_bbox
        x1, y1 = max(0, fx), max(0, fy)
        x2, y2 = min(w, fx + fw), min(h, fy + fh)
        if x2 > x1 and y2 > y1:
            mask = np.zeros((h, w), dtype=np.float32)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            rx, ry = max(1, int(fw * 0.52)), max(1, int(fh * 0.55))
            cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)
            mask = np.clip(cv2.GaussianBlur(mask, (41, 41), 0), 0.0, 1.0)[:, :, None]
            # Lift midtones gently without clipping whites
            norm = out / 255.0
            lifted = norm + (norm * (1.0 - norm)) * 0.28
            out = out * (1.0 - mask) + (np.clip(lifted, 0.0, 1.0) * 255.0) * mask

    # 2. Light masked sharpen targeting eyes, hair, glasses (strong edges only — suppresses flat skin/dot noise!)
    base_u8 = np.clip(out, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(base_u8, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    # Gate out low-level flat skin/compression noise (< 22 gradient magnitude)
    edge_mask = np.clip((mag - 22.0) / 55.0, 0.0, 1.0)
    edge_mask = cv2.GaussianBlur(edge_mask, (5, 5), 0)

    # Boost slightly inside upper-face/hair/glasses zone if face detected
    if face_bbox is not None:
        fx, fy, fw, fh = face_bbox
        region = np.zeros((h, w), dtype=np.float32)
        ry1 = max(0, fy - int(fh * 0.35))
        ry2 = min(h, fy + int(fh * 0.72))
        rx1 = max(0, fx - int(fw * 0.2))
        rx2 = min(w, fx + int(fw * 1.2))
        region[ry1:ry2, rx1:rx2] = 1.0
        region = cv2.GaussianBlur(region, (31, 31), 0)
        sharp_mask = np.clip(edge_mask * (0.35 + 0.65 * region), 0.0, 1.0)[:, :, None]
    else:
        sharp_mask = (edge_mask * 0.5)[:, :, None]

    blur = cv2.GaussianBlur(base_u8, (0, 0), sigmaX=1.0).astype(np.float32)
    detail = base_u8.astype(np.float32) - blur
    sharpened = base_u8.astype(np.float32) + detail * 0.55 * sharp_mask
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def _encode_png_seq_with_audio(png_dir: Path, fps: float, audio_src: Path, out_mp4: Path, pattern: str = "frame_%04d.png") -> None:
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-framerate", f"{fps:.6f}",
        "-i", str(png_dir / pattern),
        "-i", str(audio_src),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "19", "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
        "-c:a", "copy",
        "-movflags", "+faststart+write_colr",
        "-shortest", str(out_mp4),
    ]
    _run(cmd)


def _label_header(img: np.ndarray, text: str, header_h: int = 34) -> np.ndarray:
    _, w = img.shape[:2]
    band = np.full((header_h, w, 3), 18, dtype=np.uint8)
    cv2.putText(band, text, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 1, cv2.LINE_AA)
    return np.vstack([band, img])


def _mean_temporal_diff(frames: List[np.ndarray]) -> float:
    if len(frames) < 2:
        return 0.0
    diffs = []
    for i in range(1, len(frames)):
        diffs.append(float(np.mean(cv2.absdiff(frames[i], frames[i - 1]))))
    return round(float(np.mean(diffs)), 4)


def _face_stability(frames: List[np.ndarray]) -> Dict[str, object]:
    centers = []
    scores = []
    for i in range(0, len(frames), 3):
        dets = detect_faces(frames[i])
        if dets:
            best = max(dets, key=lambda d: d.area)
            centers.append(best.center)
            scores.append(best.score)
    jitter = 0.0
    if len(centers) >= 2:
        d = [np.hypot(centers[i][0] - centers[i - 1][0], centers[i][1] - centers[i - 1][1]) for i in range(1, len(centers))]
        jitter = round(float(np.mean(d)), 3)
    return {
        "frames_checked": len(range(0, len(frames), 3)),
        "detected": len(scores),
        "mean_score": round(float(np.mean(scores)), 4) if scores else 0.0,
        "mean_center_step_px": jitter,
    }


def _safe_crop(img: np.ndarray, x: int, y: int, cw: int, ch: int) -> np.ndarray:
    h, w = img.shape[:2]
    cw, ch = min(cw, w), min(ch, h)
    x = max(0, min(w - cw, x))
    y = max(0, min(h - ch, y))
    return img[y:y + ch, x:x + cw]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FULLRES_DIR.mkdir(parents=True, exist_ok=True)
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    for sub in ("orig_png", "pregrade_png", "clean_grade_png", "esrgan_out", "ai_low_png", "ai_med_png"):
        (WORK_DIR / sub).mkdir(parents=True, exist_ok=True)

    src_hash_before = sha256_file(SRC)

    # 1. Extract 3s original segment (video + cleaned audio reference)
    orig_3s = WORK_DIR / "orig_3s.mp4"
    _run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{START_S:.3f}", "-t", f"{DUR_S:.3f}",
        "-i", str(SRC),
        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "48000", "-b:a", "192k",
        str(orig_3s),
    ])

    # Clean audio for enhanced variants
    audio_clean = WORK_DIR / "audio_clean.m4a"
    af = build_audio_filter_chain(
        highpass_enabled=True, highpass_hz=80.0,
        denoise_enabled=True, denoise_nr_db=10.0,
        voice_clarity_enabled=True, clarity_strength=0.45,
        loudness_enabled=True, target_lufs=-16.0, true_peak_db=-1.5,
    )
    _run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{START_S:.3f}", "-t", f"{DUR_S:.3f}",
        "-i", str(SRC), "-vn",
        "-af", ",".join(af), "-ar", "48000", "-c:a", "aac", "-b:a", "192k",
        str(audio_clean),
    ])

    # 2. Deblock + temporal + light spatial denoise + rich grade (KEEP WHITES CRISP!) via FFmpeg
    pregrade_vf = ",".join([
        # Step 1: Deblock + temporal + light spatial denoise (NO plastic skin)
        "deblock=filter=strong:block=8:alpha=0.14:beta=0.08",
        "hqdn3d=1.6:1.2:5.0:3.5",
        # Step 2: Deeper blacks, gentle S-curve, warm natural skin, slightly more colour, keep whites at 1/1
        "curves=all='0/0 0.14/0.115 0.5/0.51 0.82/0.84 1/1'",
        "colorbalance=rm=0.03:gm=0.005:bm=-0.025:rh=0.0:gh=0.0:bh=0.0",
        "eq=saturation=1.10:contrast=1.03",
    ])
    pregrade_mp4 = WORK_DIR / "pregrade_3s.mp4"
    _run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{START_S:.3f}", "-t", f"{DUR_S:.3f}",
        "-i", str(SRC), "-an",
        "-vf", pregrade_vf,
        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "17", "-pix_fmt", "yuv420p",
        str(pregrade_mp4),
    ])

    # 3. Extract PNGs from original & pregraded, detect face bbox per frame with YuNet,
    #    apply soft face lift + light edge-masked sharpen (LAST)
    cap_o = cv2.VideoCapture(str(orig_3s))
    cap_p = cv2.VideoCapture(str(pregrade_mp4))
    fps = cap_o.get(cv2.CAP_PROP_FPS) or 30.0
    orig_frames: List[np.ndarray] = []
    cg_frames: List[np.ndarray] = []
    last_bbox: Optional[Tuple[int, int, int, int]] = None
    idx = 0
    while True:
        oko, fo = cap_o.read()
        okp, fp = cap_p.read()
        if not oko or not okp or fo is None or fp is None:
            break
        dets = detect_faces(fp)
        if dets:
            best = max(dets, key=lambda d: d.area)
            last_bbox = best.box
        cg = _soft_face_lift_and_masked_sharpen(fp, last_bbox)
        orig_frames.append(fo)
        cg_frames.append(cg)
        cv2.imwrite(str(WORK_DIR / "orig_png" / f"frame_{idx:04d}.png"), fo)
        cv2.imwrite(str(WORK_DIR / "clean_grade_png" / f"frame_{idx:04d}.png"), cg)
        idx += 1
    cap_o.release()
    cap_p.release()
    n_frames = len(cg_frames)

    # 4. Separate test ONLY: Real-ESRGAN (tiled -t 256, Vulkan GPU, <4 GB VRAM)
    esrgan_ok = False
    esrgan_error = None
    esrgan_elapsed_s = 0.0
    peak_vram_mb = _sample_vram_mb() or 0
    stop_vram = threading.Event()

    def _poll() -> None:
        nonlocal peak_vram_mb
        while not stop_vram.is_set():
            v = _sample_vram_mb()
            if v is not None and v > peak_vram_mb:
                peak_vram_mb = v
            time.sleep(0.15)

    pt = threading.Thread(target=_poll, daemon=True)
    pt.start()
    ai_low_frames: List[np.ndarray] = []
    ai_med_frames: List[np.ndarray] = []
    try:
        if ESRGAN_EXE.exists():
            t0 = time.perf_counter()
            r = subprocess.run([
                str(ESRGAN_EXE),
                "-i", str(WORK_DIR / "clean_grade_png"),
                "-o", str(WORK_DIR / "esrgan_out"),
                "-n", "realesrgan-x4plus",
                "-s", "4",
                "-t", "256",
                "-f", "png",
            ], capture_output=True, text=True, check=False)
            esrgan_elapsed_s = round(time.perf_counter() - t0, 3)
            if r.returncode == 0:
                esrgan_ok = True
                h, w = cg_frames[0].shape[:2]
                for i in range(n_frames):
                    ep = WORK_DIR / "esrgan_out" / f"frame_{i:04d}.png"
                    e_img = cv2.imread(str(ep))
                    if e_img is None:
                        raise RuntimeError(f"Missing Real-ESRGAN output frame: {ep}")
                    e_down = cv2.resize(e_img, (w, h), interpolation=cv2.INTER_AREA)
                    low = np.clip(cg_frames[i].astype(np.float32) * 0.75 + e_down.astype(np.float32) * 0.25, 0, 255).astype(np.uint8)
                    med = np.clip(cg_frames[i].astype(np.float32) * 0.50 + e_down.astype(np.float32) * 0.50, 0, 255).astype(np.uint8)
                    ai_low_frames.append(low)
                    ai_med_frames.append(med)
                    cv2.imwrite(str(WORK_DIR / "ai_low_png" / f"frame_{i:04d}.png"), low)
                    cv2.imwrite(str(WORK_DIR / "ai_med_png" / f"frame_{i:04d}.png"), med)
            else:
                esrgan_error = (r.stderr or r.stdout).strip()[-600:]
        else:
            esrgan_error = f"Binary not found: {ESRGAN_EXE}"
    finally:
        stop_vram.set()
        pt.join(timeout=1.0)

    # 5. Export comparison videos with sound
    v_orig = OUT_DIR / "video_original_3s.mp4"
    v_cg = OUT_DIR / "video_cleaned_graded_3s.mp4"
    shutil.copy2(orig_3s, v_orig)
    _encode_png_seq_with_audio(WORK_DIR / "clean_grade_png", fps, audio_clean, v_cg)

    video_list = [str(v_orig), str(v_cg)]
    if esrgan_ok:
        v_low = OUT_DIR / "video_ai_blend_low_3s.mp4"
        v_med = OUT_DIR / "video_ai_blend_medium_3s.mp4"
        _encode_png_seq_with_audio(WORK_DIR / "ai_low_png", fps, audio_clean, v_low)
        _encode_png_seq_with_audio(WORK_DIR / "ai_med_png", fps, audio_clean, v_med)
        video_list.extend([str(v_low), str(v_med)])

        # 2x2 grid video with header bands
        v_grid = OUT_DIR / "video_4up_comparison_3s.mp4"
        hh = 32
        fc = (
            f"[0:v]pad=iw:ih+{hh}:0:{hh}:color=0x121212,drawtext=text='ORIGINAL':x=(w-text_w)/2:y=8:fontsize=16:fontcolor=white[v0];"
            f"[1:v]pad=iw:ih+{hh}:0:{hh}:color=0x121212,drawtext=text='CLEANED+GRADED':x=(w-text_w)/2:y=8:fontsize=16:fontcolor=white[v1];"
            f"[2:v]pad=iw:ih+{hh}:0:{hh}:color=0x121212,drawtext=text='AI BLEND LOW (25%)':x=(w-text_w)/2:y=8:fontsize=16:fontcolor=white[v2];"
            f"[3:v]pad=iw:ih+{hh}:0:{hh}:color=0x121212,drawtext=text='AI BLEND MED (50%)':x=(w-text_w)/2:y=8:fontsize=16:fontcolor=white[v3];"
            f"[v0][v1]hstack=inputs=2[top];[v2][v3]hstack=inputs=2[bot];[top][bot]vstack=inputs=2[vout]"
        )
        _run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(v_orig), "-i", str(v_cg), "-i", str(v_low), "-i", str(v_med),
            "-filter_complex", fc,
            "-map", "[vout]", "-map", "1:a:0?",
            "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-movflags", "+faststart", "-shortest", str(v_grid),
        ])
        video_list.append(str(v_grid))

    # 6. Full-size stills & 200% nearest-neighbour face crops (mid-clip frame)
    mid = n_frames // 2
    stills = {
        "original": orig_frames[mid],
        "cleaned_graded": cg_frames[mid],
    }
    if esrgan_ok:
        stills["ai_blend_low"] = ai_low_frames[mid]
        stills["ai_blend_medium"] = ai_med_frames[mid]

    fullres_paths = []
    for k, img in stills.items():
        p = FULLRES_DIR / f"{k}.png"
        cv2.imwrite(str(p), img)
        fullres_paths.append(str(p))

    # 200% NN face crop strip
    dets_mid = detect_faces(orig_frames[mid])
    h, w = orig_frames[mid].shape[:2]
    fx, fy, fw, fh = dets_mid[0].box if dets_mid else (w // 3, h // 6, w // 3, h // 2)
    cs = 160
    cx, cy = fx + fw // 2 - cs // 2, fy + fh // 2 - cs // 2
    crop_panels = []
    for k, img in stills.items():
        c = _safe_crop(img, cx, cy, cs, cs)
        z = cv2.resize(c, (c.shape[1] * 2, c.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
        crop_panels.append(_label_header(z, f"{k.upper()} 200% NN"))
    crop_strip_path = OUT_DIR / "crop_face_200pct.png"
    cv2.imwrite(str(crop_strip_path), np.hstack(crop_panels))

    # Sheet (2x2 if ESRGAN ok, else 1x2)
    if esrgan_ok:
        top = np.hstack([_label_header(stills["original"], "ORIGINAL"), _label_header(stills["cleaned_graded"], "CLEANED+GRADED")])
        bot = np.hstack([_label_header(stills["ai_blend_low"], "AI BLEND LOW (25%)"), _label_header(stills["ai_blend_medium"], "AI BLEND MED (50%)")])
        sheet = np.vstack([top, bot])
    else:
        sheet = np.hstack([_label_header(stills["original"], "ORIGINAL"), _label_header(stills["cleaned_graded"], "CLEANED+GRADED")])
    sheet_path = OUT_DIR / "sheet_comparison.png"
    cv2.imwrite(str(sheet_path), sheet)

    src_hash_after = sha256_file(SRC)
    assert src_hash_before == src_hash_after, "CRITICAL: source hash changed!"

    # Flicker & facial feature stability check
    report = {
        "source": str(SRC),
        "source_note": "No original camera file present in input/; used WhatsApp MP4.",
        "source_sha256_unchanged": True,
        "segment_s": [START_S, START_S + DUR_S],
        "frames_processed": n_frames,
        "pregrade_vf": pregrade_vf,
        "post_grade": "soft localized YuNet face lift + edge-masked sharpen (eyes/hair/glasses only)",
        "realesrgan": {
            "ran": esrgan_ok,
            "model": "realesrgan-x4plus (BSD-3-Clause weights; realesrgan-ncnn-vulkan MIT wrapper)",
            "tile_size": 256,
            "elapsed_s": esrgan_elapsed_s,
            "peak_vram_mb": peak_vram_mb,
            "error": esrgan_error,
        },
        "temporal_diff_flicker_metric": {
            "original": _mean_temporal_diff(orig_frames),
            "cleaned_graded": _mean_temporal_diff(cg_frames),
            "ai_blend_low": _mean_temporal_diff(ai_low_frames) if esrgan_ok else None,
            "ai_blend_medium": _mean_temporal_diff(ai_med_frames) if esrgan_ok else None,
        },
        "face_stability_yunet": {
            "original": _face_stability(orig_frames),
            "cleaned_graded": _face_stability(cg_frames),
            "ai_blend_low": _face_stability(ai_low_frames) if esrgan_ok else None,
            "ai_blend_medium": _face_stability(ai_med_frames) if esrgan_ok else None,
        },
        "outputs": {
            "videos": video_list,
            "sheet": str(sheet_path),
            "crop_face_200pct": str(crop_strip_path),
            "fullres": fullres_paths,
        },
    }
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
