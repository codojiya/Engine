"""Stage 4 face & body detection, subject tracking, selection, and reacquisition.

Supports:
- OpenCV `FaceDetectorYN` (YuNet ONNX) when `E:\\CreatorEngine\\models\\face_detection_yunet.onnx` is present.
- OpenCV 4.x `CascadeClassifier` (face) and `HOGDescriptor` (body) when available.
- On OpenCV 5.x without downloaded ONNX weights, detectors return `[]` gracefully (see `get_detector_status()`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

DEFAULT_YUNET_MODEL = Path(r"E:\CreatorEngine\models\face_detection_yunet.onnx")


@dataclass
class Detection:
    x: int
    y: int
    w: int
    h: int
    label: str = "face"  # "face" or "body"
    score: float = 1.0

    @property
    def box(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)

    @property
    def center(self) -> Tuple[float, float]:
        return (self.x + self.w * 0.5, self.y + self.h * 0.5)

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)


@dataclass
class Track:
    track_id: int
    label: str
    bbox: Tuple[int, int, int, int]
    last_center: Tuple[float, float]
    frames_seen: int = 1
    frames_missing: int = 0
    history: List[Tuple[int, int, int, int]] = field(default_factory=list)


def bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = max(0, aw * ah) + max(0, bw * bh) - inter
    return float(inter / union) if union > 0 else 0.0


def _load_face_cascade() -> Optional[Any]:
    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    if cascade_cls is None:
        return None
    if not hasattr(cv2, "data") or not hasattr(cv2.data, "haarcascades"):
        return None
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    clf = cascade_cls(path)
    return clf if not clf.empty() else None


_FACE_CASCADE: Optional[Any] = None
_FACE_CASCADE_CHECKED = False
_HOG: Optional[Any] = None
_HOG_CHECKED = False
_YUNET: Optional[Any] = None
_YUNET_CHECKED = False


def get_detector_status() -> Dict[str, str]:
    face_backend = "none_model_required"
    if DEFAULT_YUNET_MODEL.exists() and hasattr(cv2, "FaceDetectorYN"):
        face_backend = "yunet_onnx"
    elif getattr(cv2, "CascadeClassifier", None) is not None:
        face_backend = "haar_cascade"

    body_backend = "hog_svm" if getattr(cv2, "HOGDescriptor", None) is not None else "none_model_required"
    return {"face_backend": face_backend, "body_backend": body_backend}


def detect_faces(frame_bgr: np.ndarray, min_size: Tuple[int, int] = (32, 32)) -> List[Detection]:
    global _FACE_CASCADE, _FACE_CASCADE_CHECKED, _YUNET, _YUNET_CHECKED
    h, w = frame_bgr.shape[:2]

    # 1. Prefer YuNet ONNX if present
    if not _YUNET_CHECKED:
        _YUNET_CHECKED = True
        if DEFAULT_YUNET_MODEL.exists() and hasattr(cv2, "FaceDetectorYN"):
            _YUNET = cv2.FaceDetectorYN.create(str(DEFAULT_YUNET_MODEL), "", (w, h))
    if _YUNET is not None:
        _YUNET.setInputSize((w, h))
        _, faces = _YUNET.detect(frame_bgr)
        if faces is None:
            return []
        out: List[Detection] = []
        for f in faces:
            x, y, fw, fh = int(f[0]), int(f[1]), int(f[2]), int(f[3])
            score = float(f[14]) if len(f) > 14 else 1.0
            if fw >= min_size[0] and fh >= min_size[1]:
                out.append(Detection(x, y, fw, fh, label="face", score=score))
        return out

    # 2. OpenCV 4.x Haar cascade fallback
    if not _FACE_CASCADE_CHECKED:
        _FACE_CASCADE_CHECKED = True
        _FACE_CASCADE = _load_face_cascade()
    if _FACE_CASCADE is None:
        return []
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    rects = _FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=min_size)
    return [Detection(int(x), int(y), int(w), int(h), label="face", score=1.0) for (x, y, w, h) in rects]


def detect_bodies(frame_bgr: np.ndarray) -> List[Detection]:
    global _HOG, _HOG_CHECKED
    if not _HOG_CHECKED:
        _HOG_CHECKED = True
        hog_cls = getattr(cv2, "HOGDescriptor", None)
        if hog_cls is not None:
            hog = hog_cls()
            hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            _HOG = hog
    if _HOG is None:
        return []
    rects, weights = _HOG.detectMultiScale(frame_bgr, winStride=(8, 8), padding=(4, 4), scale=1.05)
    out: List[Detection] = []
    for (x, y, w, h), wt in zip(rects, weights):
        out.append(Detection(int(x), int(y), int(w), int(h), label="body", score=float(wt)))
    return out


class SubjectTracker:
    """IoU + centroid tracker with primary subject selection and reacquisition."""

    def __init__(
        self,
        iou_threshold: float = 0.2,
        max_center_dist: float = 140.0,
        max_missing_frames: int = 15,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_center_dist = max_center_dist
        self.max_missing_frames = max_missing_frames
        self._next_id = 1
        self.tracks: dict[int, Track] = {}
        self.primary_track_id: Optional[int] = None

    def update(self, detections: List[Detection]) -> List[Track]:
        # Age all existing tracks
        for tr in self.tracks.values():
            tr.frames_missing += 1

        unmatched_dets = list(range(len(detections)))
        matched_tracks: set[int] = set()

        # Match existing tracks by IoU first, then centroid distance (enables reacquisition)
        for tid in sorted(self.tracks.keys()):
            tr = self.tracks[tid]
            best_idx = None
            best_score = -1.0
            for idx in unmatched_dets:
                det = detections[idx]
                if det.label != tr.label:
                    continue
                iou = bbox_iou(tr.bbox, det.box)
                dx = det.center[0] - tr.last_center[0]
                dy = det.center[1] - tr.last_center[1]
                dist = float(np.hypot(dx, dy))
                if iou >= self.iou_threshold:
                    score = 10.0 + iou
                elif dist <= self.max_center_dist:
                    score = 1.0 - (dist / max(self.max_center_dist, 1.0))
                else:
                    continue
                if score > best_score:
                    best_score = score
                    best_idx = idx
            if best_idx is not None:
                det = detections[best_idx]
                tr.bbox = det.box
                tr.last_center = det.center
                tr.frames_seen += 1
                tr.frames_missing = 0
                tr.history.append(det.box)
                matched_tracks.add(tid)
                unmatched_dets.remove(best_idx)

        # Spawn new tracks for unmatched detections
        for idx in unmatched_dets:
            det = detections[idx]
            tid = self._next_id
            self._next_id += 1
            self.tracks[tid] = Track(
                track_id=tid,
                label=det.label,
                bbox=det.box,
                last_center=det.center,
                frames_seen=1,
                frames_missing=0,
                history=[det.box],
            )

        # Prune tracks missing too long
        stale = [tid for tid, tr in self.tracks.items() if tr.frames_missing > self.max_missing_frames]
        for tid in stale:
            del self.tracks[tid]
            if self.primary_track_id == tid:
                self.primary_track_id = None

        # Maintain or pick primary subject (largest active area, preferring faces)
        if self.primary_track_id not in self.tracks and self.tracks:
            self.primary_track_id = self.select_primary_subject()

        return list(self.tracks.values())

    def select_primary_subject(self) -> Optional[int]:
        if not self.tracks:
            return None
        def key_fn(tr: Track) -> Tuple[int, int, int]:
            _, _, w, h = tr.bbox
            active = 1 if tr.frames_missing == 0 else 0
            is_face = 1 if tr.label == "face" else 0
            return (active, is_face, w * h)
        best = max(self.tracks.values(), key=key_fn)
        self.primary_track_id = best.track_id
        return best.track_id

    def get_primary_track(self) -> Optional[Track]:
        if self.primary_track_id is None:
            return None
        return self.tracks.get(self.primary_track_id)
