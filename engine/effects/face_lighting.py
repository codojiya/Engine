"""Face-aware SIMULATED lighting node (Phase 2).

NOTE: This is **simulated 2D lighting**, NOT neural/3D physical relighting.
It reuses YuNet face detection/tracking results to build temporally stable,
subject-aware feathered masks with zero visible hard boundaries or flicker.
Presets: none, window, soft_studio, directional_fill, balanced_ambient.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from engine.pipeline.nodes import BoundedBufferPool, FrameContext, PipelineNode

FACE_LIGHTING_PRESETS: Tuple[str, ...] = (
    "none",
    "window",
    "soft_studio",
    "directional_fill",
    "balanced_ambient",
)


class FaceAwareLightingNode(PipelineNode):
    """Applies smooth, temporally stable simulated portrait lighting using tracked face masks."""

    name = "face_lighting"

    def __init__(
        self,
        preset: str = "none",
        strength: float = 0.35,
        smoothing: float = 0.18,
    ) -> None:
        key = preset.strip().lower()
        if key not in FACE_LIGHTING_PRESETS:
            raise ValueError(f"Unknown face lighting preset: {preset!r}. Valid: {FACE_LIGHTING_PRESETS}")
        self.preset = key
        self.strength = max(0.0, min(1.0, float(strength)))
        self.smoothing = max(0.02, min(0.8, float(smoothing)))
        self._ema_mask: Optional[np.ndarray] = None
        self._ema_bbox: Optional[np.ndarray] = None

    def _get_smooth_mask(self, ctx: FrameContext, h: int, w: int) -> np.ndarray:
        # Reuse mask computed by CleanGradeNode when present to avoid double blur work
        shared = ctx.state.get("face_mask")
        if shared is not None and shared.shape == (h, w):
            return shared

        if ctx.track.face_bbox is not None:
            raw = np.array(ctx.track.face_bbox, dtype=np.float32)
            self._ema_bbox = raw if self._ema_bbox is None else (
                self._ema_bbox * (1.0 - self.smoothing) + raw * self.smoothing
            )

        cur = np.zeros((h, w), dtype=np.float32)
        if self._ema_bbox is not None:
            fx, fy, fw, fh = [int(round(v)) for v in self._ema_bbox]
            cx, cy = fx + fw // 2, fy + fh // 2
            cv2.ellipse(cur, (cx, cy), (max(1, int(fw * 0.62)), max(1, int(fh * 0.72))), 0, 0, 360, 1.0, -1)
            cur = np.clip(cv2.GaussianBlur(cur, (61, 61), 0), 0.0, 1.0)
        self._ema_mask = cur if self._ema_mask is None else (
            self._ema_mask * (1.0 - self.smoothing) + cur * self.smoothing
        )
        return self._ema_mask

    def process(self, ctx: FrameContext, pool: BoundedBufferPool) -> FrameContext:
        if self.preset == "none" or self.strength < 1e-4:
            return ctx
        frame = ctx.frame_bgr
        h, w = frame.shape[:2]
        m = self._get_smooth_mask(ctx, h, w)
        if float(np.max(m)) < 1e-3:
            return ctx

        f = frame.astype(np.float32) / 255.0
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn = xx / max(1.0, w - 1.0)
        s = self.strength
        m3 = m[:, :, None]

        # Midtone guard prevents blowing out specular highlights or washing out pure blacks
        luma = (0.114 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.299 * f[:, :, 2])[:, :, None]
        mid_guard = np.clip(4.0 * luma * (1.0 - luma), 0.15, 1.0)

        if self.preset == "window":
            # Soft cool-neutral side daylight from left onto face
            side = np.clip(1.15 - xn * 1.15, 0.0, 1.0)[:, :, None]
            tint = np.array([1.03, 1.01, 0.99], dtype=np.float32)
            out = f + (side * tint * 0.14 * s) * m3 * mid_guard
        elif self.preset == "soft_studio":
            # Gentle face key lift + subtle background roll-off for subject pop
            key = m3 * (0.12 * s) * mid_guard
            bg_dim = (1.0 - m3) * (0.06 * s) * luma
            out = f + key - bg_dim
        elif self.preset == "directional_fill":
            # Lifts darker side shadows on the subject gently
            shadow_w = np.clip(1.0 - luma * 1.9, 0.0, 1.0)
            out = f + shadow_w * (0.18 * s) * m3
        elif self.preset == "balanced_ambient":
            # Very mild even lift balancing face vs ambient background
            out = f + (0.08 * s) * m3 * mid_guard - (0.03 * s) * (1.0 - m3) * luma
        else:
            out = f

        ctx.frame_bgr = np.clip(out * 255.0, 0, 255).astype(np.uint8)
        return ctx
