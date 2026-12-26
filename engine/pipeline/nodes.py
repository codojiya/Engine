"""Explicit processing-node interfaces, bounded buffer pool, shared analysis artifacts, and execution plan."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class FrameTrackState:
    frame_index: int
    pts_s: float
    face_bbox: Optional[Tuple[int, int, int, int]] = None
    body_bbox: Optional[Tuple[int, int, int, int]] = None
    face_score: float = 0.0
    track_id: Optional[int] = None
    interpolated: bool = False


@dataclass
class AnalysisArtifacts:
    """Shared per-job analysis data computed once and reused by every pipeline node."""

    source_path: str
    source_sha256: str
    width: int
    height: int
    nb_frames: int
    duration_s: float
    is_vfr: bool
    is_hdr: bool
    has_audio: bool
    audio_sample_rate: Optional[int]
    active_rect: Tuple[int, int, int, int]  # (x, y, w, h) excluding black borders
    border_detected: bool
    frames_analyzed: int
    sample_stride: int
    luma_p1_avg: float
    luma_p50_avg: float
    luma_p99_avg: float
    shadow_clip_pct: float
    highlight_clip_pct: float
    contrast_std: float
    haze_score: float  # 0..1 (higher = flatter/hazier dark channel)
    noise_sigma: float
    blocking_ratio: float  # >1.0 indicates 8x8 block boundary artifacts
    sharpness_laplacian: float
    motion_blur_score: float  # 0..1 (higher = stronger likely motion blur)
    wb_gains_bgr: List[float]
    color_cast_strength: float
    track_keyframes: List[FrameTrackState] = field(default_factory=list)
    camera_motion: List[Tuple[float, float, float]] = field(default_factory=list)
    audio_metrics: Optional[Dict[str, Any]] = None
    detector_backend: str = "none"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


@dataclass
class FrameContext:
    """Per-frame mutable context passed through pipeline nodes (strictly bounded memory)."""

    frame_index: int
    pts_s: float
    time_base: str
    frame_bgr: np.ndarray
    artifacts: AnalysisArtifacts
    track: FrameTrackState
    state: Dict[str, Any] = field(default_factory=dict)


class BoundedBufferPool:
    """Reusable fixed-capacity pool of frame buffers to avoid unbounded RAM growth and GC churn."""

    def __init__(self, max_buffers: int = 8) -> None:
        self.max_buffers = max(1, int(max_buffers))
        self._pool: Deque[np.ndarray] = deque()
        self.allocations = 0
        self.reuses = 0

    def acquire(self, shape: Tuple[int, ...], dtype: np.dtype | type = np.uint8) -> np.ndarray:
        for i in range(len(self._pool)):
            buf = self._pool[i]
            if buf.shape == shape and buf.dtype == np.dtype(dtype):
                del self._pool[i]
                self.reuses += 1
                return buf
        self.allocations += 1
        return np.empty(shape, dtype=dtype)

    def release(self, buf: np.ndarray) -> None:
        if len(self._pool) < self.max_buffers:
            self._pool.append(buf)

    def clear(self) -> None:
        self._pool.clear()


class PipelineNode(ABC):
    """Contract for every video processing node in the canonical pipeline."""

    name: str = "node"

    @abstractmethod
    def process(self, ctx: FrameContext, pool: BoundedBufferPool) -> FrameContext:
        """Transform ctx.frame_bgr in place or swap it safely, returning ctx."""


@dataclass
class NodeConfig:
    name: str
    enabled: bool = False
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionPlan:
    version: int = 2
    preset: str = "clean_grade"
    encoder: str = "h264_nvenc"
    nvenc_cq: int = 18
    audio_sample_rate: int = 48000
    enable_audio_cleanup: bool = True
    nodes: List[NodeConfig] = field(default_factory=list)
    ffmpeg_prefilters: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    neural_sr_enabled: bool = False
    max_vram_mb: int = 3800

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
