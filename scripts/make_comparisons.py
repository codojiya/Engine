"""Generate honest, zero-extra-processing comparisons in E:\\CreatorEngine\\output\\compare\\.

Produces:
  a. 5-second side-by-side labelled MP4 clips with sound: original vs low / medium / strong
  b. 2x2 PNG sheets (original, low, medium, strong) at 3 data-selected moments:
     normal, fastest_head_movement, worst_lighting (labels in separate header band, no pixel overlay)
  c. 200% nearest-neighbour (INTER_NEAREST) zoomed crops: face, hair_edge, background
  d. Full-resolution separate PNGs in output/compare/fullres/ with zero labels or overlays
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from engine.analysis.metrics import analyze_video_frames
from engine.audio.enhance import build_audio_filter_chain
from engine.effects.basic_video import build_stage2_vf_chain
from engine.media.hashes import sha256_file
from engine.tracking.subject import detect_faces

SRC = Path(r"E:\CreatorEngine\input\WhatsApp Video 2026-12-26 at 10.01.32 PM.mp4")
OUT_DIR = Path(r"E:\CreatorEngine\output\compare")
FULLRES_DIR = OUT_DIR / "fullres"
TMP_DIR = OUT_DIR / "_variants"


def _run(cmd: List[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"FFmpeg failed:\n{' '.join(cmd)}\n{r.stderr.strip()}")


def _variant_filters(vm: dict, scale: float) -> Tuple[List[str], List[str]]:
    ev = round(0.08 * scale, 3)
    wb_s = round(0.75 * scale, 3)
    hr_s = round(0.85 * scale, 3) if vm["highlight_clip_pct"] > 2.0 else 0.0
    dn_s = round(0.45 * scale, 3)
    sh_s = round(0.65 * scale, 3)

    vf_params = {
        "exposure": {"enabled": True, "strength": 1.0, "ev": ev},
        "white_balance": {"enabled": True, "strength": wb_s, "gains_bgr": vm["wb_gains_bgr"]},
        "highlight_recovery": {"enabled": hr_s > 0, "strength": hr_s},
        "denoise": {"enabled": True, "strength": dn_s},
        "sharpen": {"enabled": True, "strength": sh_s},
    }
    vf = build_stage2_vf_chain(vf_params)
    af = build_audio_filter_chain(
        highpass_enabled=True,
        highpass_hz=80.0,
        denoise_enabled=True,
        denoise_nr_db=round(4.0 + 10.0 * scale, 1),
        voice_clarity_enabled=True,
        clarity_strength=round(0.2 + 0.5 * scale, 2),
        loudness_enabled=True,
        target_lufs=-16.0,
        true_peak_db=-1.5,
    )
    return vf, af


def _render_variant_5s(label: str, start_s: float, dur_s: float, vf: List[str], af: List[str], out_mp4: Path) -> None:
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}",
        "-i", str(SRC),
        "-map", "0:v:0", "-map", "0:a:0?",
    ]
    if vf:
        cmd.extend(["-vf", ",".join(vf)])
    cmd.extend([
        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
    ])
    if af:
        cmd.extend(["-af", ",".join(af), "-ar", "48000", "-c:a", "aac", "-b:a", "192k"])
    else:
        cmd.extend(["-c:a", "copy"])
    cmd.extend(["-movflags", "+faststart+write_colr", str(out_mp4)])
    _run(cmd)


def _render_side_by_side_video(orig_mp4: Path, enhanced_mp4: Path, label: str, out_mp4: Path) -> None:
    """Stack original | enhanced side-by-side with a separate header band above the pixels (zero overlay on frame)."""
    header_h = 36
    # Use drawtext on a padded black header band ONLY — video pixels untouched
    filter_complex = (
        f"[0:v]pad=iw:ih+{header_h}:0:{header_h}:color=0x121212,"
        f"drawtext=text='ORIGINAL':x=(w-text_w)/2:y=10:fontsize=18:fontcolor=white[v0];"
        f"[1:v]pad=iw:ih+{header_h}:0:{header_h}:color=0x121212,"
        f"drawtext=text='{label}':x=(w-text_w)/2:y=10:fontsize=18:fontcolor=white[v1];"
        f"[v0][v1]hstack=inputs=2[vout]"
    )
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(orig_mp4),
        "-i", str(enhanced_mp4),
        "-filter_complex", filter_complex,
        "-map", "[vout]", "-map", "1:a:0?",
        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
        "-c:a", "copy",
        "-movflags", "+faststart+write_colr",
        "-shortest", str(out_mp4),
    ]
    _run(cmd)


def _find_three_moments(src_mp4: Path) -> Dict[str, dict]:
    """Scan all frames of source clip to pick 3 real data-backed moments."""
    cap = cv2.VideoCapture(str(src_mp4))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    records = []
    prev_center = None
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            luma = float(np.mean(gray))
            hi_clip = float(np.mean(gray >= 250) * 100.0)
            dets = detect_faces(frame)
            bbox = None
            motion = 0.0
            if dets:
                best = max(dets, key=lambda d: d.area)
                bbox = list(best.box)
                cx, cy = best.center
                if prev_center is not None:
                    motion = float(np.hypot(cx - prev_center[0], cy - prev_center[1]))
                prev_center = (cx, cy)
            records.append({
                "frame_idx": idx,
                "timestamp_s": round(idx / fps, 3),
                "mean_luma": round(luma, 2),
                "highlight_clip_pct": round(hi_clip, 3),
                "head_motion_px": round(motion, 2),
                "face_bbox": bbox,
            })
            idx += 1
    finally:
        cap.release()

    with_face = [r for r in records if r["face_bbox"] is not None]
    pool = with_face if with_face else records

    # 1. Fastest head movement (real max YuNet face-center displacement)
    fastest = max(pool, key=lambda r: r["head_motion_px"])

    # 2. Worst lighting (highest highlight clipping %, tie-break by furthest luma from 128)
    worst = max(pool, key=lambda r: (r["highlight_clip_pct"], abs(r["mean_luma"] - 128.0)))

    # 3. Normal moment (closest to median luma and low motion, distinct from fastest & worst)
    med_luma = float(np.median([r["mean_luma"] for r in pool]))
    used = {fastest["frame_idx"], worst["frame_idx"]}
    normal_pool = [r for r in pool if r["frame_idx"] not in used] or pool
    normal = min(normal_pool, key=lambda r: abs(r["mean_luma"] - med_luma) + r["head_motion_px"] * 2.0)

    return {
        "normal": normal,
        "fastest_head_movement": fastest,
        "worst_lighting": worst,
    }


def _extract_frame(mp4_path: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to read frame {frame_idx} from {mp4_path}")
    return frame


def _label_header(img: np.ndarray, text: str, header_h: int = 34) -> np.ndarray:
    h, w = img.shape[:2]
    band = np.full((header_h, w, 3), 18, dtype=np.uint8)
    cv2.putText(band, text, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 1, cv2.LINE_AA)
    return np.vstack([band, img])


def _safe_crop(img: np.ndarray, x: int, y: int, cw: int, ch: int) -> np.ndarray:
    h, w = img.shape[:2]
    cw = min(cw, w)
    ch = min(ch, h)
    x = max(0, min(w - cw, x))
    y = max(0, min(h - ch, y))
    return img[y:y + ch, x:x + cw]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FULLRES_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    src_hash_before = sha256_file(SRC)
    vm = analyze_video_frames(SRC).to_dict()

    # Variant filter definitions (zero extra processing!)
    variants_spec = {
        "low": _variant_filters(vm, 0.4),
        "medium": _variant_filters(vm, 0.75),
        "strong": _variant_filters(vm, 1.0),
    }

    # Pick 3 moments from full source clip
    moments = _find_three_moments(SRC)

    # Render full-duration variant MP4s so all 3 moments come from the EXACT same pipeline as the videos
    variant_full: Dict[str, Path] = {"original": SRC}
    for name, (vf, af) in variants_spec.items():
        vp = TMP_DIR / f"full_{name}.mp4"
        _render_variant_5s(name, 0.0, 999.0, vf, af, vp)
        variant_full[name] = vp

    # (a) 5-second side-by-side comparison videos with sound (start at 2.0s for normal speech/movement)
    vid_start = 2.0
    vid_dur = 5.0
    orig_5s = TMP_DIR / "orig_5s.mp4"
    _render_variant_5s("original", vid_start, vid_dur, [], [], orig_5s)

    video_outputs = []
    for name in ("low", "medium", "strong"):
        vf, af = variants_spec[name]
        v5 = TMP_DIR / f"{name}_5s.mp4"
        _render_variant_5s(name, vid_start, vid_dur, vf, af, v5)
        out_sbs = OUT_DIR / f"video_original_vs_{name}_5s.mp4"
        _render_side_by_side_video(orig_5s, v5, name.upper(), out_sbs)
        video_outputs.append(str(out_sbs))

    # (b) Photo 2x2 sheets, (c) 200% nearest-neighbour crops, (d) full-res separate PNGs
    sheet_outputs = []
    crop_outputs = []
    fullres_outputs = []

    for moment_name, meta in moments.items():
        fidx = int(meta["frame_idx"])
        ts = meta["timestamp_s"]
        frames: Dict[str, np.ndarray] = {}
        for vname in ("original", "low", "medium", "strong"):
            fr = _extract_frame(variant_full[vname], fidx)
            frames[vname] = fr
            # (d) Full-res unlabelled PNG (zero extra processing)
            fp = FULLRES_DIR / f"{moment_name}_{vname}.png"
            cv2.imwrite(str(fp), fr)
            fullres_outputs.append(str(fp))

        # (b) 2x2 PNG sheet with header band ONLY (zero overlay on pixels)
        top_row = np.hstack([
            _label_header(frames["original"], f"ORIGINAL | {moment_name} ({ts:.2f}s, frame {fidx})"),
            _label_header(frames["low"], "LOW"),
        ])
        bot_row = np.hstack([
            _label_header(frames["medium"], "MEDIUM"),
            _label_header(frames["strong"], "STRONG"),
        ])
        sheet = np.vstack([top_row, bot_row])
        sheet_path = OUT_DIR / f"sheet_{moment_name}.png"
        cv2.imwrite(str(sheet_path), sheet)
        sheet_outputs.append(str(sheet_path))

        # (c) 200% nearest-neighbour zoomed crops: face, hair_edge, background
        h, w = frames["original"].shape[:2]
        bbox = meta["face_bbox"] or [w // 3, h // 5, w // 3, h // 2]
        fx, fy, fw, fh = bbox
        crop_size = 128
        regions = {
            "face": (fx + fw // 2 - crop_size // 2, fy + fh // 2 - crop_size // 2, crop_size, crop_size),
            "hair_edge": (fx + fw // 2 - crop_size // 2, max(0, fy - crop_size // 3), crop_size, crop_size),
            "background": (16, 16, crop_size, crop_size),
        }
        # If face overlaps top-left corner, use top-right corner for background
        if fx < crop_size + 32 and fy < crop_size + 32:
            regions["background"] = (w - crop_size - 16, 16, crop_size, crop_size)

        for rname, (rx, ry, rw, rh) in regions.items():
            panels = []
            for vname in ("original", "low", "medium", "strong"):
                raw_crop = _safe_crop(frames[vname], rx, ry, rw, rh)
                # Strictly 200% nearest-neighbour scaling (ZERO smoothing)
                zoomed = cv2.resize(raw_crop, (raw_crop.shape[1] * 2, raw_crop.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
                panels.append(_label_header(zoomed, f"{vname.upper()} 200% NN ({rname})"))
            strip = np.hstack(panels)
            cp = OUT_DIR / f"crop_{moment_name}_{rname}_200pct.png"
            cv2.imwrite(str(cp), strip)
            crop_outputs.append(str(cp))

    src_hash_after = sha256_file(SRC)
    assert src_hash_before == src_hash_after, "CRITICAL: source hash changed!"

    # Clean up intermediate full/5s variant files in _variants to keep folder clean
    for f in TMP_DIR.glob("*.mp4"):
        try:
            f.unlink()
        except OSError:
            pass
    try:
        TMP_DIR.rmdir()
    except OSError:
        pass

    summary = {
        "source": str(SRC),
        "source_sha256_unchanged": src_hash_before == src_hash_after,
        "moments_selected": moments,
        "variant_filters": {k: {"vf": v[0], "af": v[1]} for k, v in variants_spec.items()},
        "videos": video_outputs,
        "sheets": sheet_outputs,
        "crops_200pct_nearest": crop_outputs,
        "fullres": fullres_outputs,
    }
    meta_path = OUT_DIR / "comparison_manifest.json"
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
