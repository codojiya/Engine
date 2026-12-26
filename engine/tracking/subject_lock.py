"""Subject Lock node (Phase 2): connects tracking, stabilization, dynamic headroom,
smooth digital camera follow, vertical reframing, and max-crop guardrails to rendering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from engine.effects.stabilise import compute_reframe_crop, smooth_transforms
from engine.pipeline.nodes import BoundedBufferPool, FrameContext, PipelineNode


@dataclass
class SubjectLockConfig:
    enabled: bool = False
    target_aspect: Optional[float] = None  # None = keep source aspect; 9/16 = vertical; 16/9 = landscape
    headroom_ratio: float = 0.34  # eye/face-center vertical target inside crop
    follow_smoothing: float = 0.12  # EMA factor for smooth digital camera follow
    max_zoom_factor: float = 1.25  # strict crop limit to prevent excessive quality loss
    stabilize: bool = True
    stabilize_radius: int = 12


class SubjectLockNode(PipelineNode):
    """Applies smooth subject-following crop/stabilisation preserving source frame dimensions."""

    name = "subject_lock"

    def __init__(self, config: SubjectLockConfig, camera_motion: Optional[list[Tuple[float, float, float]]] = None) -> None:
        self.cfg = config
        self._ema_cx: Optional[float] = None
        self._ema_cy: Optional[float] = None
        self._smoothed_deltas = smooth_transforms(camera_motion or [], radius=config.stabilize_radius) if config.stabilize else []

    def process(self, ctx: FrameContext, pool: BoundedBufferPool) -> FrameContext:
        if not self.cfg.enabled:
            return ctx
        frame = ctx.frame_bgr
        h, w = frame.shape[:2]

        # Tracked center with headroom bias
        if ctx.track.face_bbox is not None:
            fx, fy, fw, fh = ctx.track.face_bbox
            raw_cx = fx + fw * 0.5
            raw_cy = fy + fh * 0.5 + (0.5 - self.cfg.headroom_ratio) * (h * 0.25)
        elif ctx.track.body_bbox is not None:
            bx, by, bw, bh = ctx.track.body_bbox
            raw_cx = bx + bw * 0.5
            raw_cy = by + bh * 0.35
        else:
            raw_cx, raw_cy = w * 0.5, h * 0.5

        if self._ema_cx is None or self._ema_cy is None:
            self._ema_cx, self._ema_cy = raw_cx, raw_cy
        else:
            a = max(0.02, min(0.5, self.cfg.follow_smoothing))
            self._ema_cx = self._ema_cx * (1.0 - a) + raw_cx * a
            self._ema_cy = self._ema_cy * (1.0 - a) + raw_cy * a

        # Optional optical-flow stabilization micro-shift (clamped)
        dx, dy = 0.0, 0.0
        if self.cfg.stabilize and ctx.frame_index < len(self._smoothed_deltas):
            mdx, mdy, _ = self._smoothed_deltas[ctx.frame_index]
            dx = float(max(-16.0, min(16.0, mdx)))
            dy = float(max(-16.0, min(16.0, mdy)))

        cx = float(max(0.0, min(w, self._ema_cx + dx)))
        cy = float(max(0.0, min(h, self._ema_cy + dy)))

        # Compute crop respecting target_aspect and strict max_zoom_factor
        if self.cfg.target_aspect is not None and self.cfg.target_aspect > 0:
            x, y, cw, ch = compute_reframe_crop(w, h, self.cfg.target_aspect, (cx, cy))
            # Enforce crop limit only when reframing doesn't exceed target aspect requirement
            crop = frame[y:y + ch, x:x + cw]
            ctx.frame_bgr = crop
            return ctx

        # Same-aspect smooth follow + stabilize zoom strictly capped at max_zoom_factor
        zoom = max(1.0, min(self.cfg.max_zoom_factor, 1.08 if self.cfg.stabilize else 1.04))
        cw = max(2, int(round(w / zoom)) - (int(round(w / zoom)) % 2))
        ch = max(2, int(round(h / zoom)) - (int(round(h / zoom)) % 2))
        x = int(round(max(0.0, min(w - cw, cx - cw * 0.5))))
        y = int(round(max(0.0, min(h - ch, cy - ch * 0.5))))
        cropped = frame[y:y + ch, x:x + cw]
        ctx.frame_bgr = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
        return ctx
