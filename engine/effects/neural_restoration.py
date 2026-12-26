"""Phase 5 Selective Neural Restoration Prototype (ONNX Runtime DirectML + CPU fallback).

Key design guarantees:
- Strictly OFF by default (`neural_mode="off"`).
- Non-generative pixel-loss models ONLY (no GAN face hallucination of eyes/teeth/skin):
  - `dncnn` (MIT, ~2.29 MB): grayscale luminance 256x256 tiled denoiser (chroma untouched!).
  - `scunet` (MIT upstream / Apache-2.0 HF card, ~76.9 MB): blind real-world PSNR RGB denoiser/deblocker.
- Selective planner decides whether traditional native processing is already sufficient.
- Supports `full_frame` and `face_roi` (tracked face crop with smooth feathered blend).
- Confidence-aware blend strength capped (<= 0.75) + motion-gated temporal delta smoothing to avoid AI flicker.
- Conservative VRAM budget check (default <= 3600 MB for RTX 2050 4 GB target) + graceful fallback to native.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from engine.pipeline.nodes import AnalysisArtifacts, BoundedBufferPool, FrameContext, PipelineNode

DNCNN_ONNX_PATH = Path(r"E:\CreatorEngine\models\dncnn\dncnn-onnx-float\dncnn_onnx\dncnn.onnx")
SCUNET_ONNX_PATH = Path(r"E:\CreatorEngine\models\scunet\scunet_color_real_psnr.onnx")

DEFAULT_VRAM_BUDGET_MB = 3600.0


@dataclass
class SelectiveNeuralPlan:
    requested_mode: str         # "off", "auto", "dncnn", "scunet"
    selected_model: str         # "none", "dncnn", "scunet"
    scope: str                  # "full_frame" or "face_roi"
    confidence: float           # 0..1
    blend_strength: float       # 0..0.75
    estimated_vram_mb: float
    activated: bool
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def is_onnxruntime_available() -> bool:
    try:
        import onnxruntime as _ort  # noqa: F401
        return True
    except Exception:
        return False


def get_model_availability() -> dict:
    return {
        "onnxruntime_available": is_onnxruntime_available(),
        "dncnn_available": DNCNN_ONNX_PATH.exists(),
        "dncnn_path": str(DNCNN_ONNX_PATH),
        "scunet_available": SCUNET_ONNX_PATH.exists() and SCUNET_ONNX_PATH.with_suffix(".onnx.data").exists(),
        "scunet_path": str(SCUNET_ONNX_PATH),
    }


def plan_selective_neural(
    artifacts: AnalysisArtifacts,
    *,
    requested_mode: str = "off",
    scope: str = "full_frame",
    strength_override: Optional[float] = None,
    vram_budget_mb: float = DEFAULT_VRAM_BUDGET_MB,
    free_vram_mb: Optional[float] = None,
) -> SelectiveNeuralPlan:
    mode = requested_mode.strip().lower()
    sc = "face_roi" if scope == "face_roi" else "full_frame"

    if mode == "off":
        return SelectiveNeuralPlan(mode, "none", sc, 0.0, 0.0, 0.0, False, "Neural restoration disabled (default).")

    if not is_onnxruntime_available():
        return SelectiveNeuralPlan(mode, "none", sc, 0.0, 0.0, 0.0, False, "onnxruntime not installed; falling back to native.")

    # Compute restoration need confidence from measured noise, blocking, and low-light severity
    noise_need = max(0.0, min(1.0, (artifacts.noise_sigma - 0.35) / 1.5))
    block_need = max(0.0, min(1.0, (artifacts.blocking_ratio - 1.05) / 0.8))
    dark_need = max(0.0, min(1.0, (85.0 - artifacts.luma_p50_avg) / 55.0))
    need_conf = round(max(noise_need, block_need, dark_need * 0.75), 3)

    chosen = "none"
    reason = ""
    est_vram = 0.0

    if mode == "auto":
        # Phase 8 policy: keep DnCNN OFF unless genuinely severe noise justifies it
        # (measured in Phase 5: sigma=0.36-0.60 over-smooths real portraits; sigma>=1.50 benefits clearly).
        if artifacts.noise_sigma < 1.50:
            return SelectiveNeuralPlan(
                mode, "none", sc, need_conf, 0.0, 0.0, False,
                f"Native processing sufficient (noise_sigma={artifacts.noise_sigma:.3f} < 1.50 severe-noise threshold; prevents portrait over-smoothing).",
            )
        if DNCNN_ONNX_PATH.exists():
            chosen = "dncnn"
            est_vram = 350.0 if sc == "face_roi" else 650.0
            reason = f"Auto-selected DnCNN luma denoiser (need_conf={need_conf:.2f}, noise={artifacts.noise_sigma:.3f}, block={artifacts.blocking_ratio:.3f}; SCUNet excluded from auto video due to DirectML crash / 9.2s-per-tile CPU cost)."
        else:
            return SelectiveNeuralPlan(mode, "none", sc, need_conf, 0.0, 0.0, False, "No ONNX restoration weights available; fallback to native.")
    elif mode == "dncnn":
        if not DNCNN_ONNX_PATH.exists():
            return SelectiveNeuralPlan(mode, "none", sc, need_conf, 0.0, 0.0, False, f"DnCNN weights missing at {DNCNN_ONNX_PATH}; fallback to native.")
        chosen = "dncnn"
        est_vram = 350.0 if sc == "face_roi" else 650.0
        reason = f"Explicit DnCNN luma denoising requested (scope={sc})."
    elif mode == "scunet":
        if not (SCUNET_ONNX_PATH.exists() and SCUNET_ONNX_PATH.with_suffix(".onnx.data").exists()):
            return SelectiveNeuralPlan(mode, "none", sc, need_conf, 0.0, 0.0, False, f"SCUNet-PSNR weights missing at {SCUNET_ONNX_PATH}; fallback to native.")
        chosen = "scunet"
        est_vram = 1200.0 if sc == "face_roi" else 2200.0
        reason = f"Explicit SCUNet-PSNR real-world denoising requested (scope={sc})."
    else:
        return SelectiveNeuralPlan(mode, "none", sc, 0.0, 0.0, 0.0, False, f"Unknown neural mode '{mode}'; fallback to native.")

    # Conservative GPU memory check for RTX 2050 4 GB target
    if est_vram > vram_budget_mb:
        return SelectiveNeuralPlan(mode, "none", sc, need_conf, 0.0, est_vram, False, f"Estimated VRAM ({est_vram:.0f} MB) exceeds budget ({vram_budget_mb:.0f} MB).")
    if free_vram_mb is not None and est_vram > free_vram_mb * 0.90:
        return SelectiveNeuralPlan(mode, "none", sc, need_conf, 0.0, est_vram, False, f"Insufficient free VRAM ({free_vram_mb:.0f} MB) for {chosen} (~{est_vram:.0f} MB); fallback to native.")

    # Cap blend strength strictly <= 0.75 to preserve natural skin/hair texture
    base_str = strength_override if strength_override is not None else min(0.65, max(0.25, 0.25 + need_conf * 0.45))
    blend_str = round(max(0.0, min(0.75, float(base_str))), 3)

    return SelectiveNeuralPlan(mode, chosen, sc, need_conf, blend_str, est_vram, True, reason)


class OnnxRestorationEngine:
    """Lazy-loading ONNX Runtime engine (DirectML GPU with CPU fallback)."""

    def __init__(self, model_name: str, prefer_dml: bool = True) -> None:
        import onnxruntime as ort

        self.model_name = model_name
        model_path = DNCNN_ONNX_PATH if model_name == "dncnn" else SCUNET_ONNX_PATH
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Measured on Windows onnxruntime-directml 1.24.4 + RTX 3050:
        # SCUNet Swin-Transformer exits natively (code 1) under DmlExecutionProvider,
        # so force SCUNet safely onto CPUExecutionProvider; DnCNN runs cleanly on DirectML!
        if model_name == "scunet":
            providers = ["CPUExecutionProvider"]
        else:
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"] if prefer_dml else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
        self.active_provider = self.session.get_providers()[0]
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self._prev_restored: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_restored = None

    def _run_dncnn_tiled_y(self, bgr: np.ndarray, tile: int = 256, overlap: int = 16) -> np.ndarray:
        """Tiled 256x256 grayscale luminance denoising (chroma untouched!)."""
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        y_f = ycrcb[:, :, 0].astype(np.float32) / 255.0
        h, w = y_f.shape
        out_acc = np.zeros((h, w), dtype=np.float32)
        wgt_acc = np.zeros((h, w), dtype=np.float32)

        step = tile - overlap
        # Cosine feather window reduces tile seam visibility
        wy = np.hanning(tile).astype(np.float32)
        wx = np.hanning(tile).astype(np.float32)
        win = np.maximum(np.outer(wy, wx), 0.05)

        ys = list(range(0, max(1, h - tile + 1), step))
        if not ys or ys[-1] + tile < h:
            ys.append(max(0, h - tile))
        xs = list(range(0, max(1, w - tile + 1), step))
        if not xs or xs[-1] + tile < w:
            xs.append(max(0, w - tile))

        for y0 in ys:
            for x0 in xs:
                patch = y_f[y0:y0 + tile, x0:x0 + tile]
                ph, pw = patch.shape
                if ph < tile or pw < tile:
                    padded = np.pad(patch, ((0, tile - ph), (0, tile - pw)), mode="reflect")
                else:
                    padded = patch
                inp = padded[None, None, :, :].astype(np.float32)
                pred = self.session.run([self.output_name], {self.input_name: inp})[0][0, 0]
                pred_crop = np.clip(pred[:ph, :pw], 0.0, 1.0)
                ww = win[:ph, :pw]
                out_acc[y0:y0 + ph, x0:x0 + pw] += pred_crop * ww
                wgt_acc[y0:y0 + ph, x0:x0 + pw] += ww

        y_clean = np.clip((out_acc / np.maximum(wgt_acc, 1e-5)) * 255.0, 0, 255).astype(np.uint8)
        ycrcb[:, :, 0] = y_clean
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    def _run_scunet_tiled_rgb(self, bgr: np.ndarray, tile: int = 256, overlap: int = 32) -> np.ndarray:
        """Tiled Swin-Conv-UNet RGB inference (multiple-of-64 tiles stay safe within 4 GB VRAM!)."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        h, w, _ = rgb.shape
        out_acc = np.zeros((h, w, 3), dtype=np.float32)
        wgt_acc = np.zeros((h, w, 1), dtype=np.float32)

        step = max(64, tile - overlap)
        win_1d = np.hanning(tile).astype(np.float32)
        win = np.maximum(np.outer(win_1d, win_1d), 0.05)[:, :, None]

        ys = list(range(0, max(1, h - tile + 1), step))
        if not ys or ys[-1] + tile < h:
            ys.append(max(0, h - tile))
        xs = list(range(0, max(1, w - tile + 1), step))
        if not xs or xs[-1] + tile < w:
            xs.append(max(0, w - tile))

        for y0 in ys:
            for x0 in xs:
                patch = rgb[y0:y0 + tile, x0:x0 + tile]
                ph, pw = patch.shape[:2]
                if ph < tile or pw < tile:
                    padded = np.pad(patch, ((0, tile - ph), (0, tile - pw), (0, 0)), mode="reflect")
                else:
                    padded = patch
                inp = np.transpose(padded, (2, 0, 1))[None, :, :, :].astype(np.float32)
                pred = self.session.run([self.output_name], {self.input_name: inp})[0][0]
                pred_hwc = np.clip(np.transpose(pred, (1, 2, 0))[:ph, :pw], 0.0, 1.0)
                ww = win[:ph, :pw]
                out_acc[y0:y0 + ph, x0:x0 + pw] += pred_hwc * ww
                wgt_acc[y0:y0 + ph, x0:x0 + pw] += ww

        clean_rgb = np.clip((out_acc / np.maximum(wgt_acc, 1e-5)) * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2BGR)

    def restore_frame(
        self,
        bgr: np.ndarray,
        *,
        strength: float = 0.50,
        scope: str = "full_frame",
        face_bbox: Optional[Tuple[int, int, int, int]] = None,
        temporal_smooth: float = 0.20,
    ) -> np.ndarray:
        h, w = bgr.shape[:2]
        eff_str = max(0.0, min(0.75, float(strength)))
        if eff_str <= 1e-3:
            return bgr

        if scope == "face_roi":
            if face_bbox is None:
                return bgr
            fx, fy, fw, fh = face_bbox
            pad_x, pad_y = int(fw * 0.35), int(fh * 0.35)
            x1, y1 = max(0, fx - pad_x), max(0, fy - pad_y)
            x2, y2 = min(w, fx + fw + pad_x), min(h, fy + fh + pad_y)
            if x2 - x1 < 32 or y2 - y1 < 32:
                return bgr
            crop = bgr[y1:y2, x1:x2]
            restored_crop = (
                self._run_dncnn_tiled_y(crop) if self.model_name == "dncnn"
                else self._run_scunet_tiled_rgb(crop)
            )
            blended_crop = cv2.addWeighted(crop, 1.0 - eff_str, restored_crop, eff_str, 0)
            # Soft feathered ellipse mask avoids visible rectangular crop seam
            ch, cw = crop.shape[:2]
            mask = np.zeros((ch, cw), dtype=np.float32)
            cv2.ellipse(mask, (cw // 2, ch // 2), (int(cw * 0.44), int(ch * 0.46)), 0, 0, 360, 1.0, -1)
            k = max(11, (min(cw, ch) // 6) | 1)
            mask = cv2.GaussianBlur(mask, (k, k), 0)[:, :, None]
            out = bgr.copy()
            out[y1:y2, x1:x2] = np.clip(
                crop.astype(np.float32) * (1.0 - mask) + blended_crop.astype(np.float32) * mask,
                0, 255,
            ).astype(np.uint8)
        else:
            restored = (
                self._run_dncnn_tiled_y(bgr) if self.model_name == "dncnn"
                else self._run_scunet_tiled_rgb(bgr)
            )
            out = cv2.addWeighted(bgr, 1.0 - eff_str, restored, eff_str, 0)

        # Motion-gated temporal consistency on the restored output to prevent AI flickering
        if self._prev_restored is not None and self._prev_restored.shape == out.shape and temporal_smooth > 1e-3:
            sw, sh = max(16, w // 4), max(16, h // 4)
            diff_s = cv2.absdiff(
                cv2.resize(out, (sw, sh), interpolation=cv2.INTER_AREA),
                cv2.resize(self._prev_restored, (sw, sh), interpolation=cv2.INTER_AREA),
            )
            dg = cv2.cvtColor(diff_s, cv2.COLOR_BGR2GRAY)
            static_ratio = float(np.mean(np.clip((12.0 - dg.astype(np.float32)) / 12.0, 0.0, 1.0)))
            if static_ratio > 0.35:
                a = min(0.30, temporal_smooth * static_ratio)
                out = cv2.addWeighted(out, 1.0 - a, self._prev_restored, a, 0)
        self._prev_restored = out.copy()
        return out


class NeuralRestorationNode(PipelineNode):
    """Optional pipeline node that gracefully falls back to native passthrough on any error."""

    name = "neural_restoration"

    def __init__(self, plan: SelectiveNeuralPlan, prefer_dml: bool = True) -> None:
        self.plan = plan
        self.fallback_reason: Optional[str] = None
        self.engine: Optional[OnnxRestorationEngine] = None
        self.active_provider: str = "none"
        if plan.activated and plan.selected_model != "none":
            try:
                self.engine = OnnxRestorationEngine(plan.selected_model, prefer_dml=prefer_dml)
                self.active_provider = self.engine.active_provider
            except Exception as exc:
                self.fallback_reason = f"ONNX init failed ({exc}); falling back to native."
                self.engine = None

    def process(self, ctx: FrameContext, pool: BoundedBufferPool) -> FrameContext:
        if self.engine is None or not self.plan.activated:
            return ctx
        try:
            ctx.frame_bgr = self.engine.restore_frame(
                ctx.frame_bgr,
                strength=self.plan.blend_strength,
                scope=self.plan.scope,
                face_bbox=ctx.state.get("smooth_face_bbox") or ctx.track.face_bbox,
            )
        except Exception as exc:
            self.fallback_reason = f"ONNX runtime error ({exc}); disabling neural node for remainder of clip."
            self.engine = None
        return ctx
