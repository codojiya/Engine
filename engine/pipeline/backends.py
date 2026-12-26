"""Hardware-independent processing backend interface (Phase 5).

Backends share identical configuration & output semantics:
- `native_cpp`: Stabilized fused OpenMP C++ kernel (`engine/native/creator_kernels.dll`)
  with portable x86-64 build + runtime AVX2 dispatch, quarter-res block-averaged
  motion-gated temporal denoise, separable Gaussian sharpening, and zero external DLLs.
- `cpu_python`: Existing optimized Phase 3 Python/OpenCV SIMD backend (fallback)
- `auto`: Selects `native_cpp` when DLL loads cleanly, else `cpu_python`
"""

from __future__ import annotations

import ctypes
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

NATIVE_DLL_PATH = Path(r"E:\CreatorEngine\engine\native\creator_kernels.dll")

SHARPEN_MODE_BOX_3X3 = 0
SHARPEN_MODE_GAUSS_3X3 = 1
SHARPEN_MODE_GAUSS_5X5 = 2


class FrameBackend(ABC):
    name: str = "abstract"

    @abstractmethod
    def process_frame(
        self,
        src_bgr: np.ndarray,
        *,
        bgr_lut_u8: np.ndarray,          # shape (1, 256, 3) uint8
        face_lut_u8: Optional[np.ndarray],
        face_mask_small_u8: Optional[np.ndarray],
        temporal_strength: float,
        motion_thresh: float,
        saturation: float,
        skin_protect: float,
        enable_skin_protect: bool,
        skin_chroma: Optional[Tuple[int, int]],
        enable_sharpen: bool,
        sharpen_amount: float,
        sharpen_edge_gate: int,
        sharpen_coring: int,
        sharpen_max_delta: int,
        sharpen_mode: int = SHARPEN_MODE_GAUSS_5X5,
    ) -> Tuple[np.ndarray, bool]:
        """Return (processed_bgr, shot_cut_detected)."""

    @abstractmethod
    def reset(self) -> None:
        """Reset temporal state (e.g., new clip)."""


class NativeCppBackend(FrameBackend):
    """Fused OpenMP C++ kernel backend (portable + runtime AVX2 dispatch, zero external DLLs)."""

    name = "native_cpp"

    def __init__(self, dll_path: str | Path = NATIVE_DLL_PATH) -> None:
        dp = Path(dll_path)
        if not dp.exists():
            raise FileNotFoundError(f"Native kernel DLL not found: {dp}")
        self._lib = ctypes.CDLL(str(dp))
        self._lib.get_cpu_features.argtypes = []
        self._lib.get_cpu_features.restype = ctypes.c_int
        self._lib.get_simd_dispatch_name.argtypes = []
        self._lib.get_simd_dispatch_name.restype = ctypes.c_char_p

        self._lib.frame_mean_diff_fast.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._lib.frame_mean_diff_fast.restype = ctypes.c_float

        self._lib.run_temporal_and_lut.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),  # src
            ctypes.POINTER(ctypes.c_uint8),  # dst
            ctypes.POINTER(ctypes.c_uint8),  # prev
            ctypes.POINTER(ctypes.c_uint8),  # motion_buf
            ctypes.POINTER(ctypes.c_uint8),  # bgr_lut
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # w, h, sw_m, sh_m
            ctypes.c_float, ctypes.c_float, ctypes.c_int,            # t_str, m_thresh, shot_cut
        ]
        self._lib.run_temporal_and_lut.restype = None

        self._lib.process_frame_fused.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),  # src
            ctypes.POINTER(ctypes.c_uint8),  # work
            ctypes.POINTER(ctypes.c_uint8),  # dst
            ctypes.POINTER(ctypes.c_uint8),  # prev
            ctypes.POINTER(ctypes.c_uint8),  # motion_buf
            ctypes.POINTER(ctypes.c_uint8),  # blur_tmp
            ctypes.POINTER(ctypes.c_uint8),  # blur_out
            ctypes.POINTER(ctypes.c_uint8),  # bgr_lut (256*3)
            ctypes.POINTER(ctypes.c_uint8),  # face_lut (256)
            ctypes.POINTER(ctypes.c_uint8),  # face_mask_s
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # w, h, sw, sh
            ctypes.c_int, ctypes.c_int,                              # sw_m, sh_m
            ctypes.c_float, ctypes.c_float, ctypes.c_int,            # t_str, m_thresh, shot_cut
            ctypes.c_int,                                            # skip_td_lut
            ctypes.c_float, ctypes.c_float, ctypes.c_int,            # sat, sp, en_sp
            ctypes.c_int, ctypes.c_int,                              # cr_med, cb_med
            ctypes.c_int, ctypes.c_int, ctypes.c_float,              # en_sh, sh_mode, sh_amt
            ctypes.c_int, ctypes.c_int, ctypes.c_int,                # gate, coring, max_delta
        ]
        self._lib.process_frame_fused.restype = None

        self._lib.apply_cinema_composite.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),    # src
            ctypes.POINTER(ctypes.c_uint8),    # matte_u8
            ctypes.POINTER(ctypes.c_uint8),    # depth_u8 (nullable)
            ctypes.POINTER(ctypes.c_uint8),    # blur_bg_bgr (nullable)
            ctypes.POINTER(ctypes.c_uint8),    # subj_lut (256*3)
            ctypes.POINTER(ctypes.c_uint8),    # bg_lut (256*3)
            ctypes.POINTER(ctypes.c_int16),    # delta_s_q8 (nullable)
            ctypes.POINTER(ctypes.c_uint8),    # dst
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # w, h, sw, sh
            ctypes.c_float, ctypes.c_float, ctypes.c_float,          # bg_sat, bg_blur, dehalo
            ctypes.c_int, ctypes.c_int,                              # protect_black, protect_white
        ]
        self._lib.apply_cinema_composite.restype = None

        self.cpu_features: int = int(self._lib.get_cpu_features())
        self.simd_dispatch: str = (self._lib.get_simd_dispatch_name() or b"portable").decode("ascii", errors="ignore")

        self._prev: Optional[np.ndarray] = None
        self._work: Optional[np.ndarray] = None
        self._dst: Optional[np.ndarray] = None
        self._cinema_dst: Optional[np.ndarray] = None
        self._motion_buf: Optional[np.ndarray] = None
        self._blur_tmp: Optional[np.ndarray] = None
        self._blur_out: Optional[np.ndarray] = None
        self._last_lut_id: Optional[bytes] = None
        self._lut_flat: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev = None

    def _ensure_buffers(self, src: np.ndarray, need_blur: bool) -> Tuple[int, int, int, int]:
        h, w = src.shape[:2]
        sw_m, sh_m = max(16, w // 4), max(16, h // 4)
        if self._work is None or self._work.shape != src.shape:
            self._work = np.empty_like(src)
            self._dst = np.empty_like(src)
            self._motion_buf = np.empty((sh_m, sw_m), dtype=np.uint8)
            self._blur_tmp = None
            self._blur_out = None
        if need_blur and (self._blur_tmp is None or self._blur_tmp.shape != src.shape):
            self._blur_tmp = np.empty_like(src)
            self._blur_out = np.empty_like(src)
        return w, h, sw_m, sh_m

    def _update_lut(self, bgr_lut_u8: np.ndarray) -> np.ndarray:
        lut_bytes = bgr_lut_u8.tobytes()
        if lut_bytes != self._last_lut_id or self._lut_flat is None:
            self._lut_flat = np.ascontiguousarray(bgr_lut_u8.reshape(256, 3), dtype=np.uint8)
            self._last_lut_id = lut_bytes
        return self._lut_flat

    def _check_shot_cut(self, src: np.ndarray, w: int, h: int) -> bool:
        if self._prev is None or self._prev.shape != src.shape:
            self._prev = np.empty_like(src)
            return True
        diff = float(self._lib.frame_mean_diff_fast(
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._prev.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w, h,
        ))
        return diff > 28.0

    def run_temporal_and_lut(
        self,
        src_bgr: np.ndarray,
        *,
        bgr_lut_u8: np.ndarray,
        temporal_strength: float,
        motion_thresh: float = 16.0,
    ) -> Tuple[np.ndarray, bool]:
        """Run quarter-res temporal denoise + combined LUT only (used before CLAHE)."""
        src = np.ascontiguousarray(src_bgr, dtype=np.uint8)
        w, h, sw_m, sh_m = self._ensure_buffers(src, need_blur=False)
        shot_cut = self._check_shot_cut(src, w, h)
        lut = self._update_lut(bgr_lut_u8)
        assert self._work is not None and self._prev is not None and self._motion_buf is not None
        self._lib.run_temporal_and_lut(
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._work.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._prev.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._motion_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            lut.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w, h, sw_m, sh_m,
            float(temporal_strength),
            float(motion_thresh),
            1 if shot_cut else 0,
        )
        return self._work, shot_cut

    def process_frame(
        self,
        src_bgr: np.ndarray,
        *,
        bgr_lut_u8: np.ndarray,
        face_lut_u8: Optional[np.ndarray],
        face_mask_small_u8: Optional[np.ndarray],
        temporal_strength: float,
        motion_thresh: float,
        saturation: float,
        skin_protect: float,
        enable_skin_protect: bool,
        skin_chroma: Optional[Tuple[int, int]],
        enable_sharpen: bool,
        sharpen_amount: float,
        sharpen_edge_gate: int,
        sharpen_coring: int,
        sharpen_max_delta: int,
        sharpen_mode: int = SHARPEN_MODE_GAUSS_5X5,
        skip_td_lut: bool = False,
    ) -> Tuple[np.ndarray, bool]:
        src = np.ascontiguousarray(src_bgr, dtype=np.uint8)
        need_blur = bool(enable_sharpen and sharpen_mode in (SHARPEN_MODE_GAUSS_3X3, SHARPEN_MODE_GAUSS_5X5))
        w, h, sw_m, sh_m = self._ensure_buffers(src, need_blur=need_blur)
        if skip_td_lut:
            shot_cut = False
        else:
            shot_cut = self._check_shot_cut(src, w, h)
        lut = self._update_lut(bgr_lut_u8)

        flut_ptr = None
        if face_lut_u8 is not None:
            flut = np.ascontiguousarray(face_lut_u8, dtype=np.uint8)
            flut_ptr = flut.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        fmask_ptr = None
        sw, sh = 0, 0
        if face_mask_small_u8 is not None and face_mask_small_u8.size > 0:
            fm = np.ascontiguousarray(face_mask_small_u8, dtype=np.uint8)
            sh, sw = fm.shape[:2]
            fmask_ptr = fm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        cr_med, cb_med = (-1, -1) if skin_chroma is None else (int(skin_chroma[0]), int(skin_chroma[1]))

        out_buf = self._dst if enable_sharpen else self._work
        assert out_buf is not None and self._work is not None and self._motion_buf is not None
        prev_ptr = self._prev.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if self._prev is not None else None
        bt_ptr = self._blur_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if (need_blur and self._blur_tmp is not None) else None
        bo_ptr = self._blur_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if (need_blur and self._blur_out is not None) else None

        self._lib.process_frame_fused(
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._work.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            prev_ptr,
            self._motion_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bt_ptr,
            bo_ptr,
            lut.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            flut_ptr,
            fmask_ptr,
            w, h, sw, sh,
            sw_m, sh_m,
            float(temporal_strength),
            float(motion_thresh),
            1 if shot_cut else 0,
            1 if skip_td_lut else 0,
            float(saturation),
            float(skin_protect),
            1 if enable_skin_protect else 0,
            cr_med, cb_med,
            1 if enable_sharpen else 0,
            int(sharpen_mode),
            float(sharpen_amount),
            int(sharpen_edge_gate),
            int(sharpen_coring),
            int(sharpen_max_delta),
        )
        return out_buf, shot_cut

    def apply_cinema_composite(
        self,
        src_bgr: np.ndarray,
        matte_u8: np.ndarray,
        *,
        subj_lut_u8: np.ndarray,
        bg_lut_u8: np.ndarray,
        delta_s_q8: Optional[np.ndarray] = None,
        depth_u8: Optional[np.ndarray] = None,
        blur_bg_bgr: Optional[np.ndarray] = None,
        bg_saturation: float = 1.0,
        bg_blur_strength: float = 0.0,
        edge_dehalo: float = 0.55,
        protect_black_thresh: int = 38,
        protect_white_thresh: int = 205,
    ) -> np.ndarray:
        """Execute fused native C++ subject/background compositor (zero Python float32 loops)."""
        src = np.ascontiguousarray(src_bgr, dtype=np.uint8)
        mt = np.ascontiguousarray(matte_u8, dtype=np.uint8)
        sl = np.ascontiguousarray(subj_lut_u8.reshape(256, 3), dtype=np.uint8)
        bl = np.ascontiguousarray(bg_lut_u8.reshape(256, 3), dtype=np.uint8)
        h, w = src.shape[:2]
        if self._cinema_dst is None or self._cinema_dst.shape != src.shape:
            self._cinema_dst = np.empty_like(src)

        dp_ptr = None
        if depth_u8 is not None:
            dp = np.ascontiguousarray(depth_u8, dtype=np.uint8)
            dp_ptr = dp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        bb_ptr = None
        if blur_bg_bgr is not None:
            bb = np.ascontiguousarray(blur_bg_bgr, dtype=np.uint8)
            bb_ptr = bb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        ds_ptr = None
        sw, sh = 0, 0
        if delta_s_q8 is not None and delta_s_q8.size > 0:
            ds = np.ascontiguousarray(delta_s_q8, dtype=np.int16)
            sh, sw = ds.shape[:2]
            ds_ptr = ds.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))

        self._lib.apply_cinema_composite(
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            mt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            dp_ptr,
            bb_ptr,
            sl.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bl.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ds_ptr,
            self._cinema_dst.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w, h, sw, sh,
            float(bg_saturation),
            float(bg_blur_strength),
            float(edge_dehalo),
            int(protect_black_thresh),
            int(protect_white_thresh),
        )
        return self._cinema_dst


def select_backend(preferred: str = "auto") -> str:
    """Return available backend name ('native_cpp' or 'cpu_python')."""
    key = preferred.strip().lower()
    if key == "cpu_python":
        return "cpu_python"
    if key in ("auto", "native_cpp"):
        if NATIVE_DLL_PATH.exists():
            try:
                _ = NativeCppBackend(NATIVE_DLL_PATH)
                return "native_cpp"
            except Exception:
                if key == "native_cpp":
                    raise
    return "cpu_python"


def get_backend_capabilities() -> dict:
    has_native = False
    native_err = None
    simd_dispatch = None
    cpu_features = 0
    if NATIVE_DLL_PATH.exists():
        try:
            be = NativeCppBackend(NATIVE_DLL_PATH)
            has_native = True
            simd_dispatch = be.simd_dispatch
            cpu_features = be.cpu_features
        except Exception as exc:
            native_err = str(exc)
    return {
        "native_cpp_available": has_native,
        "native_dll_path": str(NATIVE_DLL_PATH),
        "native_dll_external_deps": ["KERNEL32.dll", "msvcrt.dll"],
        "native_simd_dispatch": simd_dispatch,
        "native_cpu_features_mask": cpu_features,
        "native_error": native_err,
        "cpu_python_available": True,
        "opencl_available": bool(cv2.ocl.haveOpenCL()),
        "opencl_policy": "disabled (CPU SIMD benchmarked 2.15-5.4x faster than OpenCL UMat)",
        "recommended_backend": "native_cpp" if has_native else "cpu_python",
    }
