"""Subject Lock node (Phase 6): motion-aware face lock, body lock, cinematic follow,
headroom, subject reacquisition, stabilization, vertical reframing, and max-crop guard.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from engine.effects.cinematography import compute_body_bbox_from_matte
from engine.effects.stabilise import compute_reframe_crop, smooth_transforms
from engine.pipeline.nodes import BoundedBufferPool, FrameContext, PipelineNode

LOCK_MODES: Tuple[str, ...] = ("face_lock", "body_lock", "cinematic_follow")
FRAMING_PRESETS: Tuple[str, ...] = ("medium_close_up", "chest_up", "full_body")


@dataclass
class SubjectLockConfig:
    enabled: bool = False
    lock_mode: str = "cinematic_follow"  # "face_lock", "body_lock", "cinematic_follow"
    framing_preset: str = "chest_up"     # "medium_close_up", "chest_up", "full_body"
    target_aspect: Optional[float] = None  # None = keep source aspect; 9/16 = vertical; 16/9 = landscape
    headroom_ratio: float = 0.28  # natural headroom inside crop
    follow_smoothing: float = 0.12  # EMA factor for smooth digital camera follow
    max_zoom_factor: float = 1.25  # strict crop limit to prevent excessive quality loss
    stabilize: bool = True
    stabilize_radius: int = 12
    reacquire_hold_frames: int = 24  # hold smooth framing gracefully if subject briefly leaves/occludes
    pad_on_tight_reframe: bool = False  # Phase 8: blurred-background vertical padding is OPTIONAL (off by default)


class SubjectLockNode(PipelineNode):
    """Applies smooth subject-following crop/stabilisation preserving source frame dimensions."""

    name = "subject_lock"

    def __init__(self, config: SubjectLockConfig, camera_motion: Optional[list[Tuple[float, float, float]]] = None) -> None:
        self.cfg = config
        self.lock_mode = config.lock_mode if config.lock_mode in LOCK_MODES else "cinematic_follow"
        self.framing_preset = config.framing_preset if config.framing_preset in FRAMING_PRESETS else "chest_up"
        self._ema_cx: Optional[float] = None
        self._ema_cy: Optional[float] = None
        self._frames_lost: int = 0
        self.reacquisitions: int = 0
        self.crop_quality_warnings: list[str] = []
        self._warned_crop: bool = False
        self._smoothed_deltas = smooth_transforms(camera_motion or [], radius=config.stabilize_radius) if config.stabilize else []

    def process(self, ctx: FrameContext, pool: BoundedBufferPool) -> FrameContext:
        if not self.cfg.enabled:
            return ctx
        frame = ctx.frame_bgr
        h, w = frame.shape[:2]

        # Derive body_bbox from shared portrait matte if available (replaces missing OpenCV 5.1 HOG!)
        body_bbox = ctx.track.body_bbox
        if body_bbox is None and ctx.state.get("subject_matte_u8") is not None:
            body_bbox = compute_body_bbox_from_matte(ctx.state["subject_matte_u8"])
            ctx.track.body_bbox = body_bbox

        # Choose target center according to lock_mode
        raw_target: Optional[Tuple[float, float]] = None
        if self.lock_mode == "face_lock" and ctx.track.face_bbox is not None:
            fx, fy, fw, fh = ctx.track.face_bbox
            raw_target = (fx + fw * 0.5, fy + fh * 0.5 + (0.5 - self.cfg.headroom_ratio) * (h * 0.25))
        elif self.lock_mode == "body_lock" and body_bbox is not None:
            bx, by, bw, bh = body_bbox
            raw_target = (bx + bw * 0.5, by + bh * 0.36)
        elif ctx.track.face_bbox is not None:
            fx, fy, fw, fh = ctx.track.face_bbox
            raw_target = (fx + fw * 0.5, fy + fh * 0.5 + (0.5 - self.cfg.headroom_ratio) * (h * 0.25))
        elif body_bbox is not None:
            bx, by, bw, bh = body_bbox
            raw_target = (bx + bw * 0.5, by + bh * 0.36)

        if raw_target is not None:
            if self._frames_lost > 0:
                self.reacquisitions += 1
            self._frames_lost = 0
            raw_cx, raw_cy = raw_target
        else:
            self._frames_lost += 1
            if self._ema_cx is not None and self._frames_lost <= self.cfg.reacquire_hold_frames:
                # Hold last known smooth framing gracefully during brief occlusion
                raw_cx, raw_cy = self._ema_cx, self._ema_cy
            else:
                raw_cx, raw_cy = w * 0.5, h * 0.5

        if self._ema_cx is None or self._ema_cy is None:
            self._ema_cx, self._ema_cy = raw_cx, raw_cy
        else:
            base_a = max(0.02, min(0.5, self.cfg.follow_smoothing))
            # Slightly slower gentle pan in cinematic_follow mode
            eff_a = base_a * 0.72 if self.lock_mode == "cinematic_follow" else base_a
            self._ema_cx = self._ema_cx * (1.0 - eff_a) + raw_cx * eff_a
            self._ema_cy = self._ema_cy * (1.0 - eff_a) + raw_cy * eff_a

        # Optional optical-flow stabilization micro-shift (clamped)
        dx, dy = 0.0, 0.0
        if self.cfg.stabilize and ctx.frame_index < len(self._smoothed_deltas):
            mdx, mdy, _ = self._smoothed_deltas[ctx.frame_index]
            dx = float(max(-16.0, min(16.0, mdx)))
            dy = float(max(-16.0, min(16.0, mdy)))

        cx = float(max(0.0, min(w, self._ema_cx + dx)))
        cy = float(max(0.0, min(h, self._ema_cy + dy)))

        # Vertical / custom aspect reframe (avoid overly tight head/shoulder crop!)
        if self.cfg.target_aspect is not None and self.cfg.target_aspect > 0:
            x, y, cw, ch = compute_reframe_crop(w, h, self.cfg.target_aspect, (cx, cy))
            # Check framing tightness vs framing_preset and native resolution honestly
            if self.cfg.framing_preset in ("chest_up", "full_body") and self.cfg.pad_on_tight_reframe and (cw < w * 0.42):
                # Subtle blurred-pillarbox 9:16 canvas preserves full chest/shoulders without ugly crop!
                out_h = h - (h % 2)
                out_w = max(2, int(round(out_h * self.cfg.target_aspect)) - (int(round(out_h * self.cfg.target_aspect)) % 2))
                canvas_bg = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
                canvas_bg = cv2.GaussianBlur(canvas_bg, (35, 35), 0)
                canvas_bg = (canvas_bg.astype(np.float32) * 0.55).astype(np.uint8)
                # Gentle wider horizontal crop (70% width) centered on subject, fit across canvas width
                fit_w = max(2, int(round(w * (0.72 if self.cfg.framing_preset == "chest_up" else 0.96))))
                fx0 = int(round(max(0.0, min(w - fit_w, cx - fit_w * 0.5))))
                sub_fr = frame[:, fx0:fx0 + fit_w]
                fg_h = min(out_h, max(2, int(round(out_w * (sub_fr.shape[0] / sub_fr.shape[1])))) & ~1)
                fg_rs = cv2.resize(sub_fr, (out_w, fg_h), interpolation=cv2.INTER_AREA if out_w < sub_fr.shape[1] else cv2.INTER_LINEAR)
                y_off = max(0, (out_h - fg_h) // 2)
                canvas_bg[y_off:y_off + fg_h, :] = fg_rs
                if not self._warned_crop and out_w < 720:
                    self.crop_quality_warnings.append(
                        f"Vertical reframe canvas is {out_w}x{out_h} (source {w}x{h}); not native 1080p vertical detail."
                    )
                    self._warned_crop = True
                ctx.frame_bgr = canvas_bg
                return ctx
            if not self._warned_crop and (cw < 540 or cw < w * 0.45):
                self.crop_quality_warnings.append(
                    f"Tight reframe crop {cw}x{ch} from {w}x{h} (source ratio {cw/w:.2f}); detail limited to cropped pixels."
                )
                self._warned_crop = True
            ctx.frame_bgr = frame[y:y + ch, x:x + cw]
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
