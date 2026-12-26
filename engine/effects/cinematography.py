"""Phase 6 Virtual Cinematographer: Portrait Matting, Depth Estimation,
Subject-Aware 2D Lighting, and Independent Background Control.

HONESTY NOTE:
- Lighting and background effects use estimated 2D alpha mattes (`MODNet` / `PP-HumanSeg`)
  and relative monocular depth (`MiDaS v2.1 Small`). This is **computational 2D
  cinematography**, NOT physical 3D relighting or optical shallow depth of field.
- Outputs are cached in `ctx.state["subject_matte_u8"]` and `ctx.state["depth_map_u8"]`
  so lighting, background grading, and gradual blur share ONE inference pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from engine.pipeline.nodes import BoundedBufferPool, FrameContext, PipelineNode

MODNET_ONNX_PATH = Path(r"E:\CreatorEngine\models\modnet\modnet.onnx")
PPHUMANSEG_ONNX_PATH = Path(r"E:\CreatorEngine\models\pphumanseg\pphumanseg_2023mar.onnx")
MIDAS_SMALL_ONNX_PATH = Path(r"E:\CreatorEngine\models\midas_small\midas_v21_small_256.onnx")


def get_cinematography_model_status() -> dict:
    has_ort = False
    try:
        import onnxruntime as _ort  # noqa: F401
        has_ort = True
    except Exception:
        pass
    return {
        "onnxruntime_available": has_ort,
        "modnet_available": MODNET_ONNX_PATH.exists(),
        "modnet_path": str(MODNET_ONNX_PATH),
        "pphumanseg_available": PPHUMANSEG_ONNX_PATH.exists(),
        "pphumanseg_path": str(PPHUMANSEG_ONNX_PATH),
        "midas_small_available": MIDAS_SMALL_ONNX_PATH.exists(),
        "midas_small_path": str(MIDAS_SMALL_ONNX_PATH),
    }


def compute_body_bbox_from_matte(matte_u8: np.ndarray, thresh: int = 110) -> Optional[Tuple[int, int, int, int]]:
    """Derive a clean human/upper-body bounding box from the segmentation alpha matte."""
    mask = (matte_u8 >= thresh).astype(np.uint8)
    nz = cv2.findNonZero(mask)
    if nz is None or len(nz) < 80:
        return None
    x, y, w, h = cv2.boundingRect(nz)
    mh, mw = matte_u8.shape[:2]
    if w * h < 0.015 * mw * mh:
        return None
    return (int(x), int(y), int(w), int(h))


class SubjectMatteEngine:
    """Temporally stable portrait matte extractor (`modnet` or `pphumanseg`)."""

    def __init__(
        self,
        backend: str = "modnet",
        *,
        stride: int = 3,
        smoothing: float = 0.35,
        prefer_dml: bool = True,
    ) -> None:
        import onnxruntime as ort

        key = backend.strip().lower()
        if key == "auto":
            key = "modnet" if MODNET_ONNX_PATH.exists() else ("pphumanseg" if PPHUMANSEG_ONNX_PATH.exists() else "none")
        if key == "none":
            raise FileNotFoundError("No portrait matting/segmentation ONNX model found.")

        self.backend = key
        self.stride = max(1, int(stride))
        self.smoothing = max(0.05, min(0.95, float(smoothing)))
        model_path = MODNET_ONNX_PATH if key == "modnet" else PPHUMANSEG_ONNX_PATH
        if not model_path.exists():
            raise FileNotFoundError(f"Segmentation model not found: {model_path}")

        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"] if prefer_dml else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
        self.active_provider = self.session.get_providers()[0]
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape

        self._ema_matte: Optional[np.ndarray] = None
        self._prev_thumb: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._ema_matte = None
        self._prev_thumb = None

    def _infer_raw(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if self.backend == "modnet":
            # Keep aspect ratio, shortest side ~256..384 (multiple of 32) for RTX 2050 speed & VRAM safety
            scale = 288.0 / min(h, w)
            rw = max(128, int(round((w * scale) / 32.0)) * 32)
            rh = max(128, int(round((h * scale) / 32.0)) * 32)
            rz = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA)
            norm = (rz - 0.5) / 0.5
            inp = np.transpose(norm, (2, 0, 1))[None, :, :, :].astype(np.float32)
            out = self.session.run([self.output_name], {self.input_name: inp})[0]
            alpha = np.squeeze(out).astype(np.float32)
            alpha = np.clip(alpha, 0.0, 1.0)
        else:
            # PP-HumanSeg (192x192 NCHW, ImageNet-ish or 0.5/0.5 normalized)
            rz = cv2.resize(rgb, (192, 192), interpolation=cv2.INTER_AREA)
            norm = (rz - 0.5) / 0.5
            inp = np.transpose(norm, (2, 0, 1))[None, :, :, :].astype(np.float32)
            out = self.session.run([self.output_name], {self.input_name: inp})[0]
            arr = np.squeeze(out).astype(np.float32)
            if arr.ndim == 3 and arr.shape[0] == 2:
                # Softmax foreground probability
                e0 = np.exp(arr[0] - np.max(arr, axis=0))
                e1 = np.exp(arr[1] - np.max(arr, axis=0))
                alpha = e1 / np.maximum(e0 + e1, 1e-6)
            else:
                alpha = np.clip(arr, 0.0, 1.0)

        # Gentle anti-halo edge shaping: trim very faint background haze (< 0.06) while keeping hair alpha
        alpha = np.clip((alpha - 0.05) / 0.90, 0.0, 1.0)
        alpha_u8 = (alpha * 255.0).astype(np.uint8)
        # Upscale cleanly at half-res/full-res as needed
        return cv2.resize(alpha_u8, (w, h), interpolation=cv2.INTER_LINEAR)

    def get_matte(self, bgr: np.ndarray, frame_index: int) -> np.ndarray:
        thumb = cv2.resize(bgr, (64, 36), interpolation=cv2.INTER_AREA)
        motion_jump = False
        if self._prev_thumb is not None:
            diff = float(np.mean(cv2.absdiff(thumb, self._prev_thumb)))
            motion_jump = diff > 10.0
        self._prev_thumb = thumb

        should_infer = (self._ema_matte is None) or (self._ema_matte.shape[:2] != bgr.shape[:2]) or (frame_index % self.stride == 0) or motion_jump
        if should_infer:
            raw = self._infer_raw(bgr)
            if self._ema_matte is None or self._ema_matte.shape != raw.shape or motion_jump:
                self._ema_matte = raw
            else:
                # Slightly smoother on still frames, responsive on movement
                self._ema_matte = cv2.addWeighted(self._ema_matte, 1.0 - self.smoothing, raw, self.smoothing, 0)
        assert self._ema_matte is not None
        return self._ema_matte


class DepthEstimatorEngine:
    """Lightweight relative monocular depth estimator (`midas_v21_small_256.onnx`, MIT)."""

    def __init__(self, *, stride: int = 4, smoothing: float = 0.25, prefer_dml: bool = True) -> None:
        import onnxruntime as ort

        if not MIDAS_SMALL_ONNX_PATH.exists():
            raise FileNotFoundError(f"MiDaS-Small model not found: {MIDAS_SMALL_ONNX_PATH}")
        self.stride = max(1, int(stride))
        self.smoothing = max(0.05, min(0.95, float(smoothing)))

        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"] if prefer_dml else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(MIDAS_SMALL_ONNX_PATH), sess_options=so, providers=providers)
        self.active_provider = self.session.get_providers()[0]
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self._ema_depth: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._ema_depth = None

    def get_depth(self, bgr: np.ndarray, frame_index: int) -> np.ndarray:
        """Return uint8 normalized inverse depth map (255 = closest, 0 = farthest)."""
        h, w = bgr.shape[:2]
        if self._ema_depth is None or self._ema_depth.shape[:2] != (h, w) or (frame_index % self.stride == 0):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            rz = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            norm = (rz - mean) / std
            inp = np.transpose(norm, (2, 0, 1))[None, :, :, :].astype(np.float32)
            out = self.session.run([self.output_name], {self.input_name: inp})[0]
            d = np.squeeze(out).astype(np.float32)
            d_min, d_max = float(np.min(d)), float(np.max(d))
            d_norm = (d - d_min) / max(d_max - d_min, 1e-6)
            d_u8 = cv2.resize((np.clip(d_norm, 0.0, 1.0) * 255.0).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
            if self._ema_depth is None or self._ema_depth.shape != d_u8.shape:
                self._ema_depth = d_u8
            else:
                self._ema_depth = cv2.addWeighted(self._ema_depth, 1.0 - self.smoothing, d_u8, self.smoothing, 0)
        assert self._ema_depth is not None
        return self._ema_depth


@dataclass
class SubjectLightingParams:
    """Coordinated 2D subject-aware illumination and background control parameters."""

    # Subject illumination
    subject_exposure_ev: float = 0.0
    face_balance_ev: float = 0.0
    key_side: str = "none"          # "none", "left", "right", "center"
    key_strength: float = 0.0       # 0..0.45
    fill_strength: float = 0.0      # 0..0.35
    shadow_lift: float = 0.0        # 0..0.25
    highlight_rolloff: float = 0.15 # 0..0.40
    subject_temp_shift: float = 0.0 # -0.15 cool .. +0.15 warm

    # Background control (independent of subject!)
    bg_exposure_ev: float = 0.0     # negative darkens, positive lifts
    bg_saturation: float = 1.0      # <1 desaturates softly
    bg_contrast: float = 1.0        # gentle contrast multiplier
    bg_temp_shift: float = 0.0      # -0.15 cool .. +0.15 warm
    bg_blur_strength: float = 0.0   # 0..1 gradual bokeh blur (0 = off)


def apply_subject_and_background_grade(
    frame_bgr: np.ndarray,
    matte_u8: np.ndarray,
    params: SubjectLightingParams,
    *,
    face_bbox: Optional[Tuple[int, int, int, int]] = None,
    depth_u8: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply smooth, halo-free 2D subject illumination + independent background control.

    Uses quarter-res lighting bias maps + fast LUTs so overhead stays tiny.
    """
    h, w = frame_bgr.shape[:2]
    sh, sw = max(16, h // 4), max(16, w // 4)

    # Soft subject alpha (preserved at full res only for final crisp composite)
    m_f = matte_u8.astype(np.float32) * (1.0 / 255.0)
    m_small = cv2.resize(m_f, (sw, sh), interpolation=cv2.INTER_AREA)

    # --- 1. Subject layer ---
    subj = frame_bgr.astype(np.float32) / 255.0
    ev_s = params.subject_exposure_ev
    if abs(ev_s) > 1e-3:
        subj *= (2.0 ** ev_s)

    # Controlled shadow lift (curve only in lower midtones/shadows)
    if params.shadow_lift > 1e-3:
        sh_w = np.clip(1.0 - subj * 2.2, 0.0, 1.0)
        subj = subj + sh_w * (params.shadow_lift * 0.14)

    # Natural soft highlight roll-off (protects specular skin & white walls)
    if params.highlight_rolloff > 1e-3:
        knee = 0.80
        span = max(0.05, 0.99 - knee)
        over = np.maximum(0.0, subj - knee)
        rolled = knee + span * (over / (over + span * (1.0 + params.highlight_rolloff)))
        subj = np.where(subj > knee, rolled, subj)

    # Virtual directional key / fill / face balance (computed at 1/4 res!)
    delta_s = np.zeros((sh, sw, 3), dtype=np.float32)
    if params.key_side in ("left", "right", "center") and params.key_strength > 1e-3:
        xn = np.linspace(0.0, 1.0, sw, dtype=np.float32)[None, :]
        if params.key_side == "left":
            grad = np.clip(1.15 - xn * 1.15, 0.0, 1.0)
        elif params.key_side == "right":
            grad = np.clip(xn * 1.15 - 0.15, 0.0, 1.0)
        else:
            grad = np.clip(1.0 - np.abs(xn - 0.5) * 1.8, 0.0, 1.0)
        g_map = grad * m_small * (params.key_strength * 0.16)
        # Soft virtual window/key slight warmth
        delta_s[:, :, 0] += g_map * (1.0 - params.subject_temp_shift * 0.6)
        delta_s[:, :, 1] += g_map
        delta_s[:, :, 2] += g_map * (1.0 + params.subject_temp_shift * 0.8)

    if params.fill_strength > 1e-3:
        f_map = m_small * (params.fill_strength * 0.10)
        delta_s[:, :, :] += f_map[:, :, None]

    if face_bbox is not None and abs(params.face_balance_ev) > 1e-3:
        fx, fy, fw, fh = face_bbox
        fm = np.zeros((sh, sw), dtype=np.float32)
        cx, cy = int(round((fx + fw * 0.5) * sw / w)), int(round((fy + fh * 0.5) * sh / h))
        rx, ry = max(1, int(round(fw * 0.60 * sw / w))), max(1, int(round(fh * 0.68 * sh / h)))
        cv2.ellipse(fm, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)
        fm = cv2.GaussianBlur(fm, (15, 15), 0) * m_small
        gain_f = (2.0 ** params.face_balance_ev) - 1.0
        delta_s += (fm * gain_f * 0.45)[:, :, None]

    if np.max(np.abs(delta_s)) > 1e-4:
        d_full = cv2.resize(delta_s, (w, h), interpolation=cv2.INTER_LINEAR)
        # Guard against pushing highlights or pure blacks
        mid_guard = np.clip(4.0 * subj * (1.0 - subj), 0.12, 1.0)
        subj += d_full * mid_guard

    if abs(params.subject_temp_shift) > 1e-3:
        ts = params.subject_temp_shift
        subj[:, :, 2] *= (1.0 + ts * 0.25)
        subj[:, :, 0] *= (1.0 - ts * 0.22)

    subj = np.clip(subj, 0.0, 1.0)

    # --- 2. Independent background layer ---
    has_bg = (
        abs(params.bg_exposure_ev) > 1e-3
        or abs(params.bg_saturation - 1.0) > 1e-3
        or abs(params.bg_contrast - 1.0) > 1e-3
        or abs(params.bg_temp_shift) > 1e-3
        or params.bg_blur_strength > 1e-3
    )
    if not has_bg:
        out = subj * m_f[:, :, None] + (frame_bgr.astype(np.float32) / 255.0) * (1.0 - m_f[:, :, None])
        return np.clip(out * 255.0, 0, 255).astype(np.uint8)

    bg = frame_bgr.astype(np.float32) / 255.0
    if abs(params.bg_exposure_ev) > 1e-3:
        bg *= (2.0 ** params.bg_exposure_ev)
    if abs(params.bg_contrast - 1.0) > 1e-3:
        bg = (bg - 0.5) * params.bg_contrast + 0.5
    if abs(params.bg_saturation - 1.0) > 1e-3:
        luma = (0.114 * bg[:, :, 0] + 0.587 * bg[:, :, 1] + 0.299 * bg[:, :, 2])[:, :, None]
        bg = luma + (bg - luma) * params.bg_saturation
    if abs(params.bg_temp_shift) > 1e-3:
        tb = params.bg_temp_shift
        bg[:, :, 2] *= (1.0 + tb * 0.25)
        bg[:, :, 0] *= (1.0 - tb * 0.22)
    bg = np.clip(bg, 0.0, 1.0)

    # Optional gradual background blur (strictly masked away from hair/edges to avoid halo!)
    if params.bg_blur_strength > 1e-3:
        k_val = int(round(5 + params.bg_blur_strength * 14)) | 1
        bg_u8 = (bg * 255.0).astype(np.uint8)
        blurred = cv2.GaussianBlur(bg_u8, (k_val, k_val), 0).astype(np.float32) / 255.0
        if depth_u8 is not None:
            # Farther background (lower depth value) receives more blur
            far_w = np.clip(1.0 - depth_u8.astype(np.float32) / 255.0, 0.0, 1.0)
            blur_mix = np.clip(far_w * (1.0 - m_f) * min(1.0, params.bg_blur_strength * 1.15), 0.0, 1.0)[:, :, None]
        else:
            # Soft ramp away from subject boundary prevents artificial cutout halo
            bg_dist = cv2.GaussianBlur(1.0 - m_f, (19, 19), 0)
            blur_mix = np.clip(bg_dist * params.bg_blur_strength, 0.0, 1.0)[:, :, None]
        bg = bg * (1.0 - blur_mix) + blurred * blur_mix

    # Final halo-free alpha composite
    alpha = m_f[:, :, None]
    out = subj * alpha + bg * (1.0 - alpha)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


class VirtualCinematographerNode(PipelineNode):
    """Pipeline node sharing ONE matte (+ optional depth) inference across lighting & bg control."""

    name = "virtual_cinematographer"

    def __init__(
        self,
        params: SubjectLightingParams,
        *,
        seg_backend: str = "modnet",
        enable_depth_blur: bool = False,
        seg_stride: int = 3,
        depth_stride: int = 4,
    ) -> None:
        self.params = params
        self.seg_backend = seg_backend
        self.enable_depth_blur = bool(enable_depth_blur and params.bg_blur_strength > 1e-3)
        self.matte_engine: Optional[SubjectMatteEngine] = None
        self.depth_engine: Optional[DepthEstimatorEngine] = None
        self.fallback_reason: Optional[str] = None
        self.matte_provider: str = "ellipse_fallback"
        self.depth_provider: str = "none"

        try:
            self.matte_engine = SubjectMatteEngine(seg_backend, stride=seg_stride)
            self.matte_provider = f"{self.matte_engine.backend}:{self.matte_engine.active_provider}"
        except Exception as exc:
            self.fallback_reason = f"Segmentation unavailable ({exc}); using soft face-ellipse fallback."
            self.matte_engine = None

        if self.enable_depth_blur:
            try:
                self.depth_engine = DepthEstimatorEngine(stride=depth_stride)
                self.depth_provider = f"midas_small:{self.depth_engine.active_provider}"
            except Exception as exc:
                self.depth_provider = "distance_fallback"
                self.depth_engine = None

    def _fallback_ellipse_matte(self, ctx: FrameContext, h: int, w: int) -> np.ndarray:
        shared = ctx.state.get("face_mask_small_u8")
        if shared is not None:
            return cv2.resize(shared, (w, h), interpolation=cv2.INTER_LINEAR)
        m = np.zeros((h, w), dtype=np.uint8)
        if ctx.track.face_bbox is not None:
            fx, fy, fw, fh = ctx.track.face_bbox
            cv2.ellipse(m, (int(fx + fw * 0.5), int(fy + fh * 0.95)), (max(8, int(fw * 1.15)), max(8, int(fh * 1.55))), 0, 0, 360, 255, -1)
        else:
            cv2.ellipse(m, (w // 2, int(h * 0.62)), (int(w * 0.28), int(h * 0.42)), 0, 0, 360, 255, -1)
        return cv2.GaussianBlur(m, (51, 51), 0)

    def process(self, ctx: FrameContext, pool: BoundedBufferPool) -> FrameContext:
        h, w = ctx.frame_bgr.shape[:2]
        if self.matte_engine is not None:
            try:
                matte_u8 = self.matte_engine.get_matte(ctx.frame_bgr, ctx.frame_index)
            except Exception as exc:
                self.fallback_reason = f"Segmentation runtime error ({exc}); falling back."
                self.matte_engine = None
                matte_u8 = self._fallback_ellipse_matte(ctx, h, w)
        else:
            matte_u8 = self._fallback_ellipse_matte(ctx, h, w)

        # Share matte & body bbox with downstream nodes (SubjectLock, FaceLighting, etc.)
        ctx.state["subject_matte_u8"] = matte_u8
        if ctx.track.body_bbox is None:
            ctx.track.body_bbox = compute_body_bbox_from_matte(matte_u8)

        depth_u8 = None
        if self.depth_engine is not None:
            try:
                depth_u8 = self.depth_engine.get_depth(ctx.frame_bgr, ctx.frame_index)
                ctx.state["depth_map_u8"] = depth_u8
            except Exception:
                self.depth_engine = None

        ctx.frame_bgr = apply_subject_and_background_grade(
            ctx.frame_bgr,
            matte_u8,
            self.params,
            face_bbox=ctx.state.get("smooth_face_bbox") or ctx.track.face_bbox,
            depth_u8=depth_u8,
        )
        return ctx
