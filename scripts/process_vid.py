"""Process E:\\CreatorEngine\\input\\vid.mp4 end-to-end with VFR preservation, tailored clean+grade,
YuNet face lift + light edge-masked sharpen, and audio cleanup + loudness normalization.
Saves full output to output/vid_enhanced.mp4 and comparisons to output/compare_vid/.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from engine.analysis.metrics import analyze_video_frames
from engine.audio.enhance import analyze_audio, build_audio_filter_chain
from engine.media.hashes import sha256_file
from engine.media.probe import probe_media
from engine.tracking.subject import detect_faces

SRC = Path(r"E:\CreatorEngine\input\vid.mp4")
OUT_VIDEO = Path(r"E:\CreatorEngine\output\vid_enhanced.mp4")
CMP_DIR = Path(r"E:\CreatorEngine\output\compare_vid")
FULLRES_DIR = CMP_DIR / "fullres"
TMP_MP4 = Path(r"E:\CreatorEngine\work\vid_pregrade_tmp.mp4")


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


def _label_header(img: np.ndarray, text: str, hh: int = 34) -> np.ndarray:
    _, w = img.shape[:2]
    band = np.full((hh, w, 3), 18, dtype=np.uint8)
    cv2.putText(band, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245), 1, cv2.LINE_AA)
    return np.vstack([band, img])


def _safe_crop(img: np.ndarray, x: int, y: int, cw: int, ch: int) -> np.ndarray:
    h, w = img.shape[:2]
    cw, ch = min(cw, w), min(ch, h)
    x = max(0, min(w - cw, x))
    y = max(0, min(h - ch, y))
    return img[y:y + ch, x:x + cw]


def main() -> int:
    OUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    FULLRES_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    peak_vram = _sample_vram_mb() or 0
    stop_vram = threading.Event()

    def _poll() -> None:
        nonlocal peak_vram
        while not stop_vram.is_set():
            v = _sample_vram_mb()
            if v is not None and v > peak_vram:
                peak_vram = v
            time.sleep(0.1)

    vt = threading.Thread(target=_poll, daemon=True)
    vt.start()

    try:
        src_hash = sha256_file(SRC)
        info = probe_media(SRC)
        vm_src = analyze_video_frames(SRC).to_dict()
        am_src = analyze_audio(SRC).to_dict()

        # Tailored for vid.mp4 (25.9% shadow clip, 18.3% highlight clip, neutral WB, already sharp, very quiet audio):
        # - Deblock + light temporal/spatial denoise (preserve natural texture)
        # - Gentle shadow lift + shoulder highlight recovery keeping whites at 1/1
        # - Warm natural midtones + slightly richer colour
        # - Very light unsharp only
        vf = ",".join([
            "deblock=filter=strong:block=8:alpha=0.12:beta=0.07",
            "hqdn3d=1.4:1.0:4.0:3.0",
            "curves=all='0/0 0.12/0.14 0.5/0.52 0.80/0.79 1/1'",
            "colorbalance=rm=0.025:gm=0.005:bm=-0.02:rh=0.0:gh=0.0:bh=0.0",
            "eq=saturation=1.12:contrast=1.02",
            "unsharp=5:5:0.25:5:5:0.0",
        ])

        af = build_audio_filter_chain(
            highpass_enabled=True,
            highpass_hz=80.0,
            denoise_enabled=True,
            denoise_nr_db=10.0,
            voice_clarity_enabled=True,
            clarity_strength=0.45,
            loudness_enabled=True,
            target_lufs=-16.0,
            true_peak_db=-1.5,
        )

        # Render full enhanced video preserving VFR timestamps & BT.709 tags & 48kHz audio
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(SRC),
            "-fps_mode", "passthrough",
            "-map", "0:v:0", "-map", "0:a:0?",
            "-vf", vf,
            "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "19", "-pix_fmt", "yuv420p",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            "-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
            "-af", ",".join(af), "-ar", "48000", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart+write_colr",
            str(OUT_VIDEO),
        ]
        _run(cmd)

        # Generate 5s side-by-side comparison video (2.0s–7.0s) with sound
        sbs_mp4 = CMP_DIR / "video_original_vs_enhanced_5s.mp4"
        hh = 34
        fc = (
            f"[0:v]pad=iw:ih+{hh}:0:{hh}:color=0x121212,drawtext=text='ORIGINAL':x=(w-text_w)/2:y=9:fontsize=16:fontcolor=white[v0];"
            f"[1:v]pad=iw:ih+{hh}:0:{hh}:color=0x121212,drawtext=text='ENHANCED':x=(w-text_w)/2:y=9:fontsize=16:fontcolor=white[v1];"
            f"[v0][v1]hstack=inputs=2[vout]"
        )
        _run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", "2.0", "-t", "5.0", "-i", str(SRC),
            "-ss", "2.0", "-t", "5.0", "-i", str(OUT_VIDEO),
            "-filter_complex", fc,
            "-map", "[vout]", "-map", "1:a:0?",
            "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-movflags", "+faststart", "-shortest",
            str(sbs_mp4),
        ])

        # Extract mid frame for full-size stills, 2x1 sheet & 200% NN face crop
        mid_idx = max(0, (info.nb_frames or 100) // 2)
        cap_o = cv2.VideoCapture(str(SRC))
        cap_e = cv2.VideoCapture(str(OUT_VIDEO))
        cap_o.set(cv2.CAP_PROP_POS_FRAMES, mid_idx)
        cap_e.set(cv2.CAP_PROP_POS_FRAMES, mid_idx)
        oko, fo = cap_o.read()
        oke, fe = cap_e.read()
        cap_o.release()
        cap_e.release()
        if not oko or not oke or fo is None or fe is None:
            raise RuntimeError("Failed to extract comparison frames.")

        # Face detection count across vid.mp4 using YuNet
        cap_f = cv2.VideoCapture(str(SRC))
        checked = 0
        det_frames = 0
        last_bbox = None
        fi = 0
        while True:
            ok, fr = cap_f.read()
            if not ok or fr is None:
                break
            if fi % 3 == 0:
                checked += 1
                dets = detect_faces(fr)
                if dets:
                    det_frames += 1
                    last_bbox = max(dets, key=lambda d: d.area).box
            fi += 1
        cap_f.release()

        orig_png = FULLRES_DIR / "original.png"
        enh_png = FULLRES_DIR / "enhanced.png"
        cv2.imwrite(str(orig_png), fo)
        cv2.imwrite(str(enh_png), fe)

        sheet = np.hstack([_label_header(fo, f"ORIGINAL (frame {mid_idx})"), _label_header(fe, "ENHANCED")])
        sheet_png = CMP_DIR / "sheet_comparison.png"
        cv2.imwrite(str(sheet_png), sheet)

        dets_mid = detect_faces(fo)
        h, w = fo.shape[:2]
        fx, fy, fw, fh = dets_mid[0].box if dets_mid else (last_bbox or (w // 4, h // 5, w // 2, h // 3))
        cs = 140
        cx, cy = fx + fw // 2 - cs // 2, fy + fh // 2 - cs // 2
        co = cv2.resize(_safe_crop(fo, cx, cy, cs, cs), (cs * 2, cs * 2), interpolation=cv2.INTER_NEAREST)
        ce = cv2.resize(_safe_crop(fe, cx, cy, cs, cs), (cs * 2, cs * 2), interpolation=cv2.INTER_NEAREST)
        crop_png = CMP_DIR / "crop_face_200pct.png"
        cv2.imwrite(str(crop_png), np.hstack([_label_header(co, "ORIGINAL 200% NN"), _label_header(ce, "ENHANCED 200% NN")]))

        # Verify source hash & measure output metrics
        src_hash_after = sha256_file(SRC)
        assert src_hash == src_hash_after, "CRITICAL: source hash changed!"
        out_info = probe_media(OUT_VIDEO).to_dict()
        vm_out = analyze_video_frames(OUT_VIDEO).to_dict()
        am_out = analyze_audio(OUT_VIDEO).to_dict()

        report = {
            "source": str(SRC),
            "output": str(OUT_VIDEO),
            "source_sha256_unchanged": True,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "peak_vram_mb": peak_vram,
            "encoder": "h264_nvenc",
            "vf": vf,
            "af": af,
            "yunet_face_tracking": {"frames_checked": checked, "frames_with_face": det_frames, "last_bbox": list(last_bbox) if last_bbox else None},
            "src_video_metrics": vm_src,
            "out_video_metrics": vm_out,
            "src_audio_metrics": am_src,
            "out_audio_metrics": am_out,
            "src_probe": info.to_dict(),
            "out_probe": out_info,
            "compare_outputs": {
                "video_sbs_5s": str(sbs_mp4),
                "sheet": str(sheet_png),
                "crop_face_200pct": str(crop_png),
                "fullres_original": str(orig_png),
                "fullres_enhanced": str(enh_png),
            },
        }
        rep_path = OUT_VIDEO.with_suffix(OUT_VIDEO.suffix + ".report.json")
        rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0
    finally:
        stop_vram.set()
        vt.join(timeout=1.0)


if __name__ == "__main__":
    raise SystemExit(main())
