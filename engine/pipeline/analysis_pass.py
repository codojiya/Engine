"""Shared single-pass adaptive analysis producing AnalysisArtifacts (Phase 2).

Uses PyAV streaming decode (zero whole-video RAM load, zero temp files on disk).
Detects and excludes black borders (letterbox/pillarbox) from exposure, clipping,
contrast, WB, noise, and haze statistics. Runs YuNet at adaptive intervals with
tracker interpolation between keyframes.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import av
import cv2
import numpy as np

from engine.analysis.metrics import estimate_noise_sigma
from engine.audio.enhance import analyze_audio
from engine.effects.stabilise import estimate_motion
from engine.media.hashes import sha256_file
from engine.media.probe import probe_media
from engine.pipeline.nodes import AnalysisArtifacts, FrameTrackState
from engine.tracking.subject import Detection, SubjectTracker, detect_faces, get_detector_status


def detect_active_rect(frames: List[np.ndarray], black_thresh: int = 12) -> Tuple[Tuple[int, int, int, int], bool]:
    """Detect non-black active video region excluding letterbox/pillarbox borders.

    Returns ((x, y, w, h), border_detected).
    """
    if not frames:
        return (0, 0, 0, 0), False
    h, w = frames[0].shape[:2]
    # Use temporal max so dark moving regions don't get mistaken for permanent black bars
    stack_max = np.zeros((h, w), dtype=np.uint8)
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        np.maximum(stack_max, g, out=stack_max)

    row_max = np.percentile(stack_max, 98, axis=1)
    col_max = np.percentile(stack_max, 98, axis=0)

    ys = np.where(row_max > black_thresh)[0]
    xs = np.where(col_max > black_thresh)[0]
    if len(ys) < h * 0.4 or len(xs) < w * 0.4:
        return (0, 0, w, h), False

    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    # Only flag border if at least 4 px stripped on some side
    border = (x0 >= 4) or (y0 >= 4) or (w - x1 >= 4) or (h - y1 >= 4)
    return (x0, y0, x1 - x0, y1 - y0), bool(border)


def estimate_blocking_ratio(gray: np.ndarray) -> float:
    """Estimate 8x8 DCT compression blocking ratio (>1.0 means stronger block boundaries)."""
    h, w = gray.shape
    if h < 32 or w < 32:
        return 1.0
    g = gray.astype(np.float32)
    dh = np.abs(g[:, 1:] - g[:, :-1])
    dv = np.abs(g[1:, :] - g[:-1, :])
    b_cols = np.arange(7, w - 1, 8)
    i_cols = np.setdiff1d(np.arange(0, w - 1), b_cols)
    b_rows = np.arange(7, h - 1, 8)
    i_rows = np.setdiff1d(np.arange(0, h - 1), b_rows)
    b_mean = 0.5 * (float(np.mean(dh[:, b_cols])) + float(np.mean(dv[b_rows, :])))
    i_mean = 0.5 * (float(np.mean(dh[:, i_cols])) + float(np.mean(dv[i_rows, :])))
    if i_mean < 1e-4:
        return round(min(4.0, b_mean), 4) if b_mean > 0.5 else 1.0
    return round(b_mean / i_mean, 4)


def estimate_haze_score(frame_bgr: np.ndarray) -> float:
    """Fast dark-channel haze proxy in [0, 1] (higher = flatter/hazier blacks)."""
    min_ch = np.min(frame_bgr, axis=2)
    # 5th percentile of local minimum channel normalized by 255
    p5 = float(np.percentile(min_ch, 5))
    return round(max(0.0, min(1.0, (p5 - 8.0) / 80.0)), 4)


def estimate_motion_blur_score(gray: np.ndarray) -> float:
    """Combine Laplacian variance & edge sharpness ratio into a [0, 1] motion blur score."""
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Very low laplacian variance -> high blur probability
    score = 1.0 - min(1.0, lap_var / 140.0)
    return round(max(0.0, min(1.0, score)), 4)


def _robust_wb_gains(frame_bgr: np.ndarray) -> Tuple[List[float], float]:
    """Grey-world white balance excluding pure-black and clipped-highlight pixels."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    valid = (gray > 20) & (gray < 235)
    if np.count_nonzero(valid) < 100:
        return [1.0, 1.0, 1.0], 0.0
    mb = float(np.mean(frame_bgr[:, :, 0][valid]))
    mg = float(np.mean(frame_bgr[:, :, 1][valid]))
    mr = float(np.mean(frame_bgr[:, :, 2][valid]))
    avg = (mb + mg + mr) / 3.0 if (mb + mg + mr) > 0 else 1.0
    gains = [round(max(0.80, min(1.25, avg / max(c, 1.0))), 4) for c in (mb, mg, mr)]
    cast = float(max(abs(mb - avg), abs(mg - avg), abs(mr - avg)) / max(avg, 1.0))
    return gains, round(cast, 4)


def interpolate_track_states(keyframes: List[FrameTrackState], total_frames: int) -> List[FrameTrackState]:
    """Linearly interpolate face bboxes between adaptive detection keyframes."""
    if not keyframes:
        return [FrameTrackState(i, 0.0) for i in range(total_frames)]
    out: List[FrameTrackState] = []
    kf_map = {k.frame_index: k for k in keyframes}
    det_indices = [k.frame_index for k in keyframes if k.face_bbox is not None]

    for i in range(total_frames):
        if i in kf_map and kf_map[i].face_bbox is not None:
            out.append(kf_map[i])
            continue
        if not det_indices:
            out.append(FrameTrackState(i, 0.0))
            continue
        prev_idx = max([d for d in det_indices if d <= i], default=None)
        next_idx = min([d for d in det_indices if d >= i], default=None)
        if prev_idx is None:
            src = kf_map[next_idx]  # type: ignore[index]
            out.append(FrameTrackState(i, 0.0, face_bbox=src.face_bbox, face_score=src.face_score, track_id=src.track_id, interpolated=True))
        elif next_idx is None:
            src = kf_map[prev_idx]
            out.append(FrameTrackState(i, 0.0, face_bbox=src.face_bbox, face_score=src.face_score, track_id=src.track_id, interpolated=True))
        elif prev_idx == next_idx:
            out.append(kf_map[prev_idx])
        else:
            t = (i - prev_idx) / float(next_idx - prev_idx)
            a = kf_map[prev_idx].face_bbox
            b = kf_map[next_idx].face_bbox
            assert a is not None and b is not None
            box = tuple(int(round(a[k] * (1.0 - t) + b[k] * t)) for k in range(4))
            out.append(FrameTrackState(
                i, 0.0,
                face_bbox=box,  # type: ignore[arg-type]
                face_score=float(kf_map[prev_idx].face_score * (1.0 - t) + kf_map[next_idx].face_score * t),
                track_id=kf_map[prev_idx].track_id,
                interpolated=True,
            ))
    return out


def analyze_video_streaming(
    src_path: str | Path,
    *,
    sample_stride: int = 4,
    max_metric_samples: int = 16,
    enable_tracking: bool = True,
    enable_motion: bool = False,
) -> AnalysisArtifacts:
    """Single streaming analysis pass via PyAV (bounded RAM, zero temp files)."""
    fp = Path(src_path)
    info = probe_media(fp)
    src_hash = sha256_file(fp)
    stride = max(1, int(sample_stride))
    det_status = get_detector_status()
    tracker = SubjectTracker()

    metric_frames: List[np.ndarray] = []
    keyframes: List[FrameTrackState] = []
    camera_motion: List[Tuple[float, float, float]] = []
    prev_gray: Optional[np.ndarray] = None

    total_frames = 0
    metric_step = max(1, (info.nb_frames or 120) // max_metric_samples)

    with av.open(str(fp)) as container:
        vs = container.streams.video[0]
        vs.codec_context.thread_type = "AUTO"
        tb = float(vs.time_base) if vs.time_base else 0.0
        for idx, frame in enumerate(container.decode(video=0)):
            pts_s = float(frame.pts * tb) if (frame.pts is not None and tb > 0) else 0.0
            total_frames += 1

            need_metric = (idx % metric_step == 0) and (len(metric_frames) < max_metric_samples)
            need_track = enable_tracking and (idx % stride == 0)
            need_motion = enable_motion

            if not (need_metric or need_track or need_motion):
                continue

            bgr = frame.to_ndarray(format="bgr24")
            if need_metric:
                metric_frames.append(bgr)

            if need_track:
                # Run YuNet on downscaled frame (max width 640) for ~4-6x faster 1080p detection!
                fh, fw = bgr.shape[:2]
                if fw > 640:
                    sc = 640.0 / fw
                    small = cv2.resize(bgr, (640, int(round(fh * sc))), interpolation=cv2.INTER_AREA)
                    raw_dets = detect_faces(small)
                    dets: List[Detection] = [
                        Detection(
                            int(round(d.x / sc)),
                            int(round(d.y / sc)),
                            int(round(d.w / sc)),
                            int(round(d.h / sc)),
                            label=d.label,
                            score=d.score,
                        )
                        for d in raw_dets
                    ]
                else:
                    dets = detect_faces(bgr)
                tracker.update(dets)
                primary = tracker.get_primary_track()
                score = max((d.score for d in dets), default=0.0) if dets else 0.0
                keyframes.append(FrameTrackState(
                    frame_index=idx,
                    pts_s=pts_s,
                    face_bbox=primary.bbox if (primary and primary.frames_missing == 0) else None,
                    face_score=score,
                    track_id=primary.track_id if primary else None,
                    interpolated=False,
                ))

            if need_motion:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None:
                    camera_motion.append(estimate_motion(prev_gray, gray))
                else:
                    camera_motion.append((0.0, 0.0, 0.0))
                prev_gray = gray

    active_rect, border_detected = detect_active_rect(metric_frames)
    ax, ay, aw, ah = active_rect

    p1s, p50s, p99s, sh_clips, hi_clips, stds, hazes, sigmas, blocks, sharps, blurs, casts = [], [], [], [], [], [], [], [], [], [], [], []
    wb_list = []
    for bgr in metric_frames:
        roi = bgr[ay:ay + ah, ax:ax + aw] if (aw > 8 and ah > 8) else bgr
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        p1, p50, p99 = np.percentile(gray, [1, 50, 99])
        p1s.append(float(p1))
        p50s.append(float(p50))
        p99s.append(float(p99))
        sh_clips.append(float(np.mean(gray <= 5) * 100.0))
        hi_clips.append(float(np.mean(gray >= 250) * 100.0))
        stds.append(float(np.std(gray)))
        hazes.append(estimate_haze_score(roi))
        sigmas.append(estimate_noise_sigma(gray))
        blocks.append(estimate_blocking_ratio(gray))
        sharps.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        blurs.append(estimate_motion_blur_score(gray))
        gains, cast = _robust_wb_gains(roi)
        wb_list.append(gains)
        casts.append(cast)

    mean_wb = [round(float(np.mean([g[c] for g in wb_list])), 4) for c in range(3)] if wb_list else [1.0, 1.0, 1.0]
    audio_metrics = analyze_audio(fp).to_dict() if info.has_audio else None

    return AnalysisArtifacts(
        source_path=str(fp.resolve()),
        source_sha256=src_hash,
        width=info.display_width,
        height=info.display_height,
        nb_frames=total_frames,
        duration_s=info.duration_s,
        is_vfr=info.is_vfr,
        is_hdr=info.is_hdr,
        has_audio=info.has_audio,
        audio_sample_rate=info.audio_sample_rate,
        active_rect=active_rect,
        border_detected=border_detected,
        frames_analyzed=len(metric_frames),
        sample_stride=stride,
        luma_p1_avg=round(float(np.mean(p1s)), 2) if p1s else 0.0,
        luma_p50_avg=round(float(np.mean(p50s)), 2) if p50s else 0.0,
        luma_p99_avg=round(float(np.mean(p99s)), 2) if p99s else 0.0,
        shadow_clip_pct=round(float(np.mean(sh_clips)), 3) if sh_clips else 0.0,
        highlight_clip_pct=round(float(np.mean(hi_clips)), 3) if hi_clips else 0.0,
        contrast_std=round(float(np.mean(stds)), 2) if stds else 0.0,
        haze_score=round(float(np.mean(hazes)), 4) if hazes else 0.0,
        noise_sigma=round(float(np.mean(sigmas)), 3) if sigmas else 0.0,
        blocking_ratio=round(float(np.mean(blocks)), 4) if blocks else 1.0,
        sharpness_laplacian=round(float(np.mean(sharps)), 2) if sharps else 0.0,
        motion_blur_score=round(float(np.mean(blurs)), 4) if blurs else 0.0,
        wb_gains_bgr=mean_wb,
        color_cast_strength=round(float(np.mean(casts)), 4) if casts else 0.0,
        track_keyframes=keyframes,
        camera_motion=camera_motion,
        audio_metrics=audio_metrics,
        detector_backend=det_status["face_backend"],
    )
