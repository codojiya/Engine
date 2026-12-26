"""Real frame-level video analysis (exposure, highlights, WB cast, noise, sharpness)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np


@dataclass
class VideoMetrics:
    frames_sampled: int
    mean_luma: float
    shadow_clip_pct: float
    highlight_clip_pct: float
    wb_gains_bgr: List[float]
    color_cast_strength: float
    noise_sigma: float
    sharpness_laplacian: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def estimate_noise_sigma(gray: np.ndarray) -> float:
    """Fast Immerkaer Laplacian noise estimator."""
    h, w = gray.shape
    if h < 16 or w < 16:
        return 0.0
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    conv = cv2.filter2D(gray.astype(np.float32), -1, kernel)
    sigma = float(np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2)))
    return round(sigma, 3)


def analyze_video_frames(path: str | Path, max_samples: int = 12) -> VideoMetrics:
    fp = Path(path)
    if not fp.exists():
        raise FileNotFoundError(f"Video not found: {fp}")
    cap = cv2.VideoCapture(str(fp))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {fp}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            indices = [0]
        else:
            step = max(1, total // max_samples)
            indices = list(range(0, total, step))[:max_samples]

        lumas, shadows, highlights, sigmas, sharps = [], [], [], [], []
        b_means, g_means, r_means = [], [], []

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            lumas.append(float(np.mean(gray)))
            shadows.append(float(np.mean(gray <= 5) * 100.0))
            highlights.append(float(np.mean(gray >= 250) * 100.0))
            sigmas.append(estimate_noise_sigma(gray))
            sharps.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            b_means.append(float(np.mean(frame[:, :, 0])))
            g_means.append(float(np.mean(frame[:, :, 1])))
            r_means.append(float(np.mean(frame[:, :, 2])))

        if not lumas:
            raise RuntimeError(f"No readable frames in video: {fp}")

        mb, mg, mr = float(np.mean(b_means)), float(np.mean(g_means)), float(np.mean(r_means))
        avg = (mb + mg + mr) / 3.0 if (mb + mg + mr) > 0 else 1.0
        gains = [round(max(0.7, min(1.4, avg / max(c, 1.0))), 3) for c in (mb, mg, mr)]
        cast = float(max(abs(mb - avg), abs(mg - avg), abs(mr - avg)) / max(avg, 1.0))

        return VideoMetrics(
            frames_sampled=len(lumas),
            mean_luma=round(float(np.mean(lumas)), 2),
            shadow_clip_pct=round(float(np.mean(shadows)), 3),
            highlight_clip_pct=round(float(np.mean(highlights)), 3),
            wb_gains_bgr=gains,
            color_cast_strength=round(cast, 4),
            noise_sigma=round(float(np.mean(sigmas)), 3),
            sharpness_laplacian=round(float(np.mean(sharps)), 2),
        )
    finally:
        cap.release()
