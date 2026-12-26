"""Stage 7 multi-person & active-speaker tracking using mouth-region motion + audio energy gate."""

from __future__ import annotations

from typing import Dict, List, Optional

import cv2
import numpy as np

from engine.tracking.subject import Detection, SubjectTracker, Track


def compute_mouth_motion_energy(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    face_bbox: tuple[int, int, int, int],
) -> float:
    """Compute mean absolute diff in lower-third (mouth region) of a face bbox."""
    h, w = curr_gray.shape[:2]
    x, y, fw, fh = face_bbox
    mx1 = max(0, int(x + fw * 0.2))
    mx2 = min(w, int(x + fw * 0.8))
    my1 = max(0, int(y + fh * 0.6))
    my2 = min(h, int(y + fh * 0.95))
    if mx2 <= mx1 or my2 <= my1:
        return 0.0
    diff = cv2.absdiff(prev_gray[my1:my2, mx1:mx2], curr_gray[my1:my2, mx1:mx2])
    return float(np.mean(diff))


class ActiveSpeakerTracker(SubjectTracker):
    """Multi-person tracker scoring active speaker via smoothed mouth motion + audio activity."""

    def __init__(self, smoothing: float = 0.6, audio_threshold: float = 0.02, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.smoothing = max(0.0, min(0.95, smoothing))
        self.audio_threshold = audio_threshold
        self.activity_scores: Dict[int, float] = {}
        self.active_speaker_id: Optional[int] = None

    def update_with_motion(
        self,
        detections: List[Detection],
        prev_gray: Optional[np.ndarray],
        curr_gray: Optional[np.ndarray],
        audio_rms: float = 0.0,
    ) -> Optional[int]:
        tracks = self.update(detections)
        live_ids = {t.track_id for t in tracks}
        # Prune stale scores
        for tid in list(self.activity_scores.keys()):
            if tid not in live_ids:
                del self.activity_scores[tid]

        speech_active = audio_rms >= self.audio_threshold
        for tr in tracks:
            raw_energy = 0.0
            if speech_active and prev_gray is not None and curr_gray is not None and tr.frames_missing == 0:
                raw_energy = compute_mouth_motion_energy(prev_gray, curr_gray, tr.bbox)
            prev_score = self.activity_scores.get(tr.track_id, 0.0)
            self.activity_scores[tr.track_id] = prev_score * self.smoothing + raw_energy * (1.0 - self.smoothing)

        if not self.activity_scores:
            self.active_speaker_id = None
            return None

        best_tid = max(self.activity_scores, key=lambda k: self.activity_scores[k])
        if self.activity_scores[best_tid] > 0.0:
            self.active_speaker_id = best_tid
        elif self.active_speaker_id not in live_ids:
            self.active_speaker_id = self.primary_track_id
        return self.active_speaker_id
