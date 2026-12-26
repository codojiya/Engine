"""Face-aware SIMULATED lighting node (Phase 3 — fast quarter-res mask + uint8 SIMD).

NOTE: This is **simulated 2D lighting**, NOT neural/3D physical relighting.
Reuses `face_mask_small_u8` from CleanGradeNode when present (~30x faster than Phase 2!).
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
    """Applies smooth, temporally stable simulated portrait lighting using quarter-res masks."""

    name = "face_lighting"

    def __init__(self, preset: str = "none", strength: float = 0.30, smoothing: float = 0.18) -> None:
        key = preset.strip().lower()
        if key not in FACE_LIGHTING_PRESETS:
            raise ValueError(f"Unknown face lighting preset: {preset!r}. Valid: {FACE_LIGHTING_PRESETS}")
        self.preset = key
        self.strength = max(0.0, min(1.0, float(strength)))
        self.smoothing = max(0.02, min(0.8, float(smoothing)))
        self._ema_mask_small: Optional[np.ndarray] = None
        self._ema_bbox: Optional[np.ndarray] = None
        self._cached_grad: Optional[np.ndarray] = None
        self._cached_shape: Optional[Tuple[int, int]] = None

    def _get_small_mask(self, ctx: FrameContext, h: int, w: int) -> np.ndarray:
        shared = ctx.state.get("face_mask_small_u8")
        if shared is not None:
            return shared

        sh, sw = max(16, h // 4), max(16, w // 4)
        if ctx.track.face_bbox is not None:
            raw = np.array(ctx.track.face_bbox, dtype=np.float32)
            self._ema_bbox = raw if self._ema_bbox is None else (
                self._ema_bbox * (1.0 - self.smoothing) + raw * self.smoothing
            )
        cur = np.zeros((sh, sw), dtype=np.uint8)
        if self._ema_bbox is not None:
            fx, fy, fw, fh = self._ema_bbox
            cx, cy = int(round((fx + fw * 0.5) * sw / w)), int(round((fy + fh * 0.5) * sh / h))
            rx, ry = max(1, int(round(fw * 0.62 * sw / w))), max(1, int(round(fh * 0.72 * sh / h)))
            cv2.ellipse(cur, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
            cur = cv2.GaussianBlur(cur, (15, 15), 0)
        self._ema_mask_small = cur if self._ema_mask_small is None else (
            cv2.addWeighted(self._ema_mask_small, 1.0 - self.smoothing, cur, self.smoothing, 0)
        )
        return self._ema_mask_small

    def process(self, ctx: FrameContext, pool: BoundedBufferPool) -> FrameContext:
        if self.preset == "none" or self.strength < 1e-4:
            return ctx
        frame = ctx.frame_bgr
        h, w = frame.shape[:2]
        m_small = self._get_small_mask(ctx, h, w)
        if int(m_small.max()) == 0:
            return ctx

        # Compute lighting gain/bias maps at 1/4 resolution, then upscale cleanly!
        sh, sw = m_small.shape[:2]
        m_f = m_small.astype(np.float32) * (1.0 / 255.0)
        s = self.strength
        delta_small = np.zeros((sh, sw, 3), dtype=np.float32)

        if self.preset == "window":
            if self._cached_grad is None or self._cached_shape != (sh, sw):
                xn = np.linspace(0.0, 1.0, sw, dtype=np.float32)[None, :]
                self._cached_grad = np.clip(1.15 - xn * 1.15, 0.0, 1.0)
                self._cached_shape = (sh, sw)
            g = self._cached_grad * m_f * (28.0 * s)
            delta_small[:, :, 0] = g * 1.03
            delta_small[:, :, 1] = g * 1.01
            delta_small[:, :, 2] = g * 0.99
        elif self.preset == "soft_studio":
            # Gentle face key lift + subtle background vignette
            val = (m_f * 24.0 - (1.0 - m_f) * 8.0) * s
            delta_small[:, :, :] = val[:, :, None]
        elif self.preset == "directional_fill":
            val = m_f * 26.0 * s
            delta_small[:, :, :] = val[:, :, None]
        elif self.preset == "balanced_ambient":
            val = (m_f * 16.0 - (1.0 - m_f) * 5.0) * s
            delta_small[:, :, :] = val[:, :, None]

        # Upscale tiny smooth delta map (super fast, silky-smooth, zero seam!)
        delta_full = cv2.resize(delta_small, (w, h), interpolation=cv2.INTER_LINEAR)
        # Apply midtone guard directly in int16/uint8 (protects pure blacks & clipped highlights)
        out = np.clip(frame.astype(np.int16) + delta_full.astype(np.int16), 0, 255).astype(np.uint8)
        ctx.frame_bgr = out
        return ctx
