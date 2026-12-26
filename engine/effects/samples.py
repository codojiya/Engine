"""Generate side-by-side before/after PNG sample sheets for visual review."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def save_before_after_png(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    out_path: str | Path,
    label_before: str = "BEFORE",
    label_after: str = "AFTER (awaiting visual approval)",
) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    h, w = before_bgr.shape[:2]
    if after_bgr.shape[:2] != (h, w):
        after_bgr = cv2.resize(after_bgr, (w, h), interpolation=cv2.INTER_AREA)
    canvas = np.hstack([before_bgr, after_bgr])
    cv2.line(canvas, (w, 0), (w, h), (255, 255, 255), 2)
    cv2.putText(canvas, label_before, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, label_before, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, label_after, (w + 14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, label_after, (w + 14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out), canvas)
    return out
