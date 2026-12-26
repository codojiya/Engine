"""Upgraded Clean Grade node (Phase 2 canonical baseline preset).

Features:
- Black-border exclusion (operates statistics on active_rect)
- Adaptive exposure with EMA temporal smoothing & highlight safety cap (no pumping)
- Robust white balance (excluding clipped highlights & pure blacks)
- Soft hyperbolic highlight shoulder & controlled shadow treatment (no crushed/grey blacks)
- Subject-aware skin-tone preservation (YCrCb refined around tracked face ROI)
- Adaptive local contrast (Lab CLAHE) for flat/hazy footage
- Noise-aware selective sharpening (applied AFTER denoise; never amplifies flat skin or blocks)
- Temporally stable face illumination (EMA-smoothed face mask)
- Higher-precision float32 working math + precomputed 256-entry LUT acceleration
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from engine.pipeline.nodes import BoundedBufferPool, FrameContext, PipelineNode

DEFAULT_CLEAN_GRADE_PATH = Path(r"E:\CreatorEngine\data\presets\clean_grade.json")


@dataclass
class CleanGradeConfig:
    black_point_target: float = 20.0
    black_point_accept: Tuple[float, float] = (18.0, 22.0)
    median_luma_range: Tuple[float, float] = (135.0, 150.0)
    highlight_p99_max: float = 250.0
    s_curve_strength: float = 0.10
    saturation: float = 1.12
    skin_protect: float = 0.72
    warmth_midtones: float = 0.010  # gentle natural warmth (no orange tint)
    local_contrast_strength: float = 0.25  # adaptive CLAHE for hazy/flat clips
    face_lift_ev: float = 0.20
    face_mask_smoothing: float = 0.20
    sharpen_amount: float = 0.30
    sharpen_edge_gate: float = 22.0
    audio_sample_rate: int = 48000
    nvenc_cq: int = 18
    wb_strength: float = 0.45
    notes: list[str] = field(default_factory=list)

    @classmethod
    def from_json(cls, path: str | Path = DEFAULT_CLEAN_GRADE_PATH) -> "CleanGradeConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            black_point_target=float(data.get("black_point_target", 20.0)),
            black_point_accept=tuple(float(v) for v in data.get("black_point_accept", [18.0, 22.0])),  # type: ignore[arg-type]
            median_luma_range=tuple(float(v) for v in data.get("median_luma_range", [135.0, 150.0])),  # type: ignore[arg-type]
            highlight_p99_max=float(data.get("highlight_p99_max", 250.0)),
            s_curve_strength=float(data.get("s_curve_strength", 0.10)),
            saturation=float(data.get("saturation", 1.12)),
            skin_protect=float(data.get("skin_protect", 0.72)),
            warmth_midtones=float(data.get("warmth_midtones", 0.010)),
            local_contrast_strength=float(data.get("local_contrast_strength", 0.25)),
            face_lift_ev=float(data.get("face_lift_ev", 0.20)),
            face_mask_smoothing=float(data.get("face_mask_smoothing", 0.20)),
            sharpen_amount=float(data.get("sharpen_amount", 0.30)),
            sharpen_edge_gate=float(data.get("sharpen_edge_gate", 22.0)),
            audio_sample_rate=int(data.get("audio_sample_rate", 48000)),
            nvenc_cq=int(data.get("nvenc_cq", 18)),
            wb_strength=float(data.get("wb_strength", 0.45)),
        )


def build_tone_lut(
    *,
    black_lift: float,
    ev_shift: float,
    s_curve_strength: float,
    highlight_p99_max: float,
) -> np.ndarray:
    """Build a float32 256-entry tone curve LUT (fast, exact, smooth)."""
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    y = x.copy()

    # Controlled shadow lift only when guardrail permits
    if black_lift > 1e-4:
        shift = black_lift / 255.0
        y = y + shift * np.clip(1.0 - y * 2.5, 0.0, 1.0)

    # Adaptive exposure shift
    if abs(ev_shift) > 1e-4:
        y = np.clip(y * (2.0 ** (ev_shift * 0.5)), 0.0, 1.0)

    # Gentle analytical sine S-curve
    if s_curve_strength > 1e-4:
        y = np.clip(y - (s_curve_strength * 0.35) * np.sin(2.0 * np.pi * y), 0.0, 1.0)

    # Soft hyperbolic highlight shoulder keeping midtones untouched & whites clean
    cap = max(0.85, min(1.0, highlight_p99_max / 255.0))
    knee = 0.86
    span = max(0.02, cap - knee)
    over = np.maximum(0.0, y - knee)
    rolled = knee + span * (over / (over + span))
    y = np.where(y > knee, rolled, y)

    return np.clip(y, 0.0, 1.0).astype(np.float32)


def subject_aware_skin_mask(
    frame_bgr: np.ndarray,
    face_bbox: Optional[Tuple[int, int, int, int]] = None,
    blur_ksize: int = 15,
) -> np.ndarray:
    """YCrCb skin-tone mask refined with tracked face ROI chroma to avoid beige backgrounds."""
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    lower = np.array([25, 133, 77], dtype=np.uint8)
    upper = np.array([248, 173, 127], dtype=np.uint8)
    base_mask = cv2.inRange(ycrcb, lower, upper).astype(np.float32) / 255.0

    if face_bbox is not None:
        h, w = frame_bgr.shape[:2]
        fx, fy, fw, fh = face_bbox
        x1, y1 = max(0, fx + int(fw * 0.2)), max(0, fy + int(fh * 0.2))
        x2, y2 = min(w, fx + int(fw * 0.8)), min(h, fy + int(fh * 0.8))
        if x2 > x1 + 4 and y2 > y1 + 4:
            roi = ycrcb[y1:y2, x1:x2]
            roi_mask = base_mask[y1:y2, x1:x2] > 0.5
            if np.count_nonzero(roi_mask) > 20:
                cr_med = float(np.median(roi[:, :, 1][roi_mask]))
                cb_med = float(np.median(roi[:, :, 2][roi_mask]))
                # Soft Mahalanobis-like chroma proximity to subject's actual skin
                cr_d = (ycrcb[:, :, 1].astype(np.float32) - cr_med) / 14.0
                cb_d = (ycrcb[:, :, 2].astype(np.float32) - cb_med) / 14.0
                chroma_w = np.exp(-0.5 * (cr_d * cr_d + cb_d * cb_d))
                base_mask = np.clip(base_mask * (0.35 + 0.65 * chroma_w), 0.0, 1.0)

    k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    return np.clip(cv2.GaussianBlur(base_mask, (min(k, 9), min(k, 9)), 0), 0.0, 1.0).astype(np.float32)


class CleanGradeNode(PipelineNode):
    """Canonical Clean Grade node operating in float32 with precomputed tone LUT & EMA smoothing."""

    name = "clean_grade"

    def __init__(self, config: Optional[CleanGradeConfig] = None) -> None:
        self.cfg = config or CleanGradeConfig.from_json()
        self._ema_p50: Optional[float] = None
        self._ema_mask: Optional[np.ndarray] = None
        self._ema_bbox: Optional[np.ndarray] = None
        self._guardrails_logged = False
        self.guardrail_notes: list[str] = []
        self._clahe = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8))
        self._last_lut_key: Optional[Tuple[int, int]] = None
        self._cached_lut: Optional[np.ndarray] = None

    def _compute_guardrails(self, ctx: FrameContext) -> Tuple[float, float]:
        art = ctx.artifacts
        b_lo, b_hi = self.cfg.black_point_accept
        m_lo, m_hi = self.cfg.median_luma_range
        black_lift = 0.0
        if art.luma_p1_avg < b_lo:
            if art.shadow_clip_pct > 15.0:
                if not self._guardrails_logged:
                    self.guardrail_notes.append(
                        f"black_point_target ({b_lo:.0f}-{b_hi:.0f}) held: active-area p1 avg is {art.luma_p1_avg:.2f} "
                        f"with {art.shadow_clip_pct:.1f}% near-black pixels."
                    )
            else:
                black_lift = min(self.cfg.black_point_target - art.luma_p1_avg, 10.0)

        base_ev = 0.0
        if art.luma_p50_avg < m_lo:
            base_ev = min(0.18, float(np.log2(m_lo / max(art.luma_p50_avg, 1.0))))
            if art.luma_p99_avg >= self.cfg.highlight_p99_max and not self._guardrails_logged:
                self.guardrail_notes.append(
                    f"median_luma_range capped softly (ev=+{base_ev:.3f}): active-area p99 avg already {art.luma_p99_avg:.2f}."
                )
        elif art.luma_p50_avg > m_hi:
            base_ev = max(-0.18, float(np.log2(m_hi / max(art.luma_p50_avg, 1.0))))

        if art.luma_p99_avg > self.cfg.highlight_p99_max and not self._guardrails_logged:
            self.guardrail_notes.append(
                f"highlight_p99_max ({self.cfg.highlight_p99_max:.0f}) soft knee engaged (active p99 avg={art.luma_p99_avg:.2f})."
            )
        self._guardrails_logged = True
        return black_lift, base_ev

    def process(self, ctx: FrameContext, pool: BoundedBufferPool) -> FrameContext:
        frame = ctx.frame_bgr
        h, w = frame.shape[:2]
        art = ctx.artifacts
        ax, ay, aw, ah = art.active_rect

        black_lift, _ = self._compute_guardrails(ctx)

        # Compute current active-region median luma (exclude black borders)
        roi = frame[ay:ay + ah, ax:ax + aw] if (aw > 8 and ah > 8) else frame
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        p50_cur = float(np.median(gray_roi))
        self._ema_p50 = p50_cur if self._ema_p50 is None else (0.90 * self._ema_p50 + 0.10 * p50_cur)

        m_lo, m_hi = self.cfg.median_luma_range
        ev_frame = 0.0
        if self._ema_p50 < m_lo:
            ev_frame = max(-0.18, min(0.18, float(np.log2(m_lo / max(self._ema_p50, 1.0))) * 0.5))
        elif self._ema_p50 > m_hi:
            ev_frame = max(-0.18, min(0.18, float(np.log2(m_hi / max(self._ema_p50, 1.0))) * 0.5))

        # Cached LUT lookup (quantized to 0.005 EV to keep transitions silky-smooth & fast)
        lut_key = (int(round(black_lift * 10)), int(round(ev_frame * 200)))
        if lut_key != self._last_lut_key or self._cached_lut is None:
            self._cached_lut = build_tone_lut(
                black_lift=black_lift,
                ev_shift=ev_frame,
                s_curve_strength=self.cfg.s_curve_strength,
                highlight_p99_max=self.cfg.highlight_p99_max,
            )
            self._last_lut_key = lut_key

        # 1. Float32 LUT tone mapping
        f = self._cached_lut[frame]

        # 2. Robust white balance (gentle, clamped, conservative on skin)
        if self.cfg.wb_strength > 1e-4 and art.color_cast_strength > 0.02:
            s_wb = min(1.0, max(0.0, self.cfg.wb_strength))
            gains = [1.0 + (max(0.88, min(1.14, g)) - 1.0) * s_wb for g in art.wb_gains_bgr]
            f = np.clip(f * np.array(gains, dtype=np.float32), 0.0, 1.0)

        # 3. Gentle natural midtone warmth (leaves shadows/highlights clean — no orange skin)
        if abs(self.cfg.warmth_midtones) > 1e-4:
            wm = self.cfg.warmth_midtones
            luma = 0.114 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.299 * f[:, :, 2]
            mid_w = np.clip(1.0 - np.abs(luma - 0.5) * 2.0, 0.0, 1.0)[:, :, None]
            offset = np.array([-wm * 0.8, wm * 0.15, wm], dtype=np.float32)
            f = np.clip(f + offset * mid_w, 0.0, 1.0)

        # 4. Adaptive local contrast / dehaze for flat or hazy footage (Lab CLAHE, gentle blend)
        u8 = np.clip(f * 255.0, 0, 255).astype(np.uint8)
        if self.cfg.local_contrast_strength > 1e-4 and (art.haze_score > 0.18 or art.contrast_std < 48.0):
            blend = min(0.35, self.cfg.local_contrast_strength * max(art.haze_score, (48.0 - art.contrast_std) / 48.0))
            if blend > 0.02:
                lab = cv2.cvtColor(u8, cv2.COLOR_BGR2LAB)
                l_eq = self._clahe.apply(lab[:, :, 0])
                lab[:, :, 0] = np.clip(
                    lab[:, :, 0].astype(np.float32) * (1.0 - blend) + l_eq.astype(np.float32) * blend,
                    0, 255,
                ).astype(np.uint8)
                u8 = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
                f = u8.astype(np.float32) / 255.0

        # 5. Temporally stable subject-aware face illumination (computed at 1/4 res for speed!)
        if ctx.track.face_bbox is not None:
            raw_box = np.array(ctx.track.face_bbox, dtype=np.float32)
            if self._ema_bbox is None:
                self._ema_bbox = raw_box
            else:
                self._ema_bbox = self._ema_bbox * (1.0 - self.cfg.face_mask_smoothing) + raw_box * self.cfg.face_mask_smoothing

        sh, sw = max(16, h // 4), max(16, w // 4)
        cur_small = np.zeros((sh, sw), dtype=np.float32)
        if self._ema_bbox is not None:
            fx, fy, fw, fh = self._ema_bbox
            cx, cy = int(round((fx + fw * 0.5) * sw / w)), int(round((fy + fh * 0.5) * sh / h))
            rx, ry = max(1, int(round(fw * 0.54 * sw / w))), max(1, int(round(fh * 0.58 * sh / h)))
            cv2.ellipse(cur_small, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)
            cur_small = np.clip(cv2.GaussianBlur(cur_small, (11, 11), 0), 0.0, 1.0)
        cur_mask = cv2.resize(cur_small, (w, h), interpolation=cv2.INTER_LINEAR)
        self._ema_mask = cur_mask if self._ema_mask is None else (
            self._ema_mask * (1.0 - self.cfg.face_mask_smoothing) + cur_mask * self.cfg.face_mask_smoothing
        )

        # Share mask with downstream face-aware lighting node
        ctx.state["face_mask"] = self._ema_mask
        ctx.state["smooth_face_bbox"] = tuple(int(round(v)) for v in self._ema_bbox) if self._ema_bbox is not None else None

        if self.cfg.face_lift_ev > 1e-4 and self._ema_mask is not None:
            gain = 2.0 ** (self.cfg.face_lift_ev * 0.55)
            cap = max(0.85, min(1.0, self.cfg.highlight_p99_max / 255.0))
            knee = 0.86
            span = max(0.02, cap - knee)
            lifted = f * gain
            over = np.maximum(0.0, lifted - knee)
            lifted = np.where(lifted > knee, knee + span * (over / (over + span)), lifted)
            m3 = self._ema_mask[:, :, None]
            f = np.clip(f * (1.0 - m3) + lifted * m3, 0.0, 1.0)

        u8 = np.clip(f * 255.0, 0, 255).astype(np.uint8)

        # 6. Subject-aware skin-protected saturation
        if abs(self.cfg.saturation - 1.0) > 1e-3:
            skin = subject_aware_skin_mask(u8, ctx.state.get("smooth_face_bbox"))
            hsv = cv2.cvtColor(u8, cv2.COLOR_BGR2HSV).astype(np.float32)
            s_orig = hsv[:, :, 1]
            s_new = np.clip(s_orig * self.cfg.saturation, 0.0, 255.0)
            w_prot = skin * self.cfg.skin_protect
            hsv[:, :, 1] = s_orig * w_prot + s_new * (1.0 - w_prot)
            u8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        # 7. Noise-aware selective sharpening (applied LAST; never amplifies flat skin or blocks)
        if self.cfg.sharpen_amount > 1e-4:
            # Raise edge gate automatically when source noise/blocking is high
            adaptive_gate = max(self.cfg.sharpen_edge_gate, art.noise_sigma * 14.0 + max(0.0, art.blocking_ratio - 1.0) * 28.0)
            gray = cv2.cvtColor(u8, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.hypot(gx, gy)
            emask = np.clip((mag - adaptive_gate) / 55.0, 0.0, 1.0)
            emask = cv2.GaussianBlur(emask, (5, 5), 0)[:, :, None]
            blur = cv2.GaussianBlur(u8, (0, 0), sigmaX=1.0).astype(np.float32)
            detail = u8.astype(np.float32) - blur
            u8 = np.clip(u8.astype(np.float32) + detail * self.cfg.sharpen_amount * emask, 0, 255).astype(np.uint8)

        ctx.frame_bgr = u8
        return ctx
