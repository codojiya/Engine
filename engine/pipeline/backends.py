"""Hardware-independent processing backend interface (Phase 4).

Backends share identical configuration & output semantics:
- `native_cpp`: Fused multi-threaded OpenMP C++ kernel (`engine/native/creator_kernels.dll`)
- `cpu_python`: Existing optimized Phase 3 Python/OpenCV SIMD backend (fallback)
- `auto`: Selects `native_cpp` when DLL loads cleanly, else `cpu_python`
"""

from __future__ import annotations

import ctypes
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

NATIVE_DLL_PATH = Path(r"E:\CreatorEngine\engine\native\creator_kernels.dll")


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
    ) -> Tuple[np.ndarray, bool]:
        """Return (processed_bgr, shot_cut_detected)."""

    @abstractmethod
    def reset(self) -> None:
        """Reset temporal state (e.g., new clip)."""


class NativeCppBackend(FrameBackend):
    """Fused OpenMP C++ kernel backend (zero Python per-pixel loops, reusable buffers)."""

    name = "native_cpp"

    def __init__(self, dll_path: str | Path = NATIVE_DLL_PATH) -> None:
        dp = Path(dll_path)
        if not dp.exists():
            raise FileNotFoundError(f"Native kernel DLL not found: {dp}")
        # Add MinGW bin dir to DLL search path on Windows if needed for libgomp
        mingw_bin = Path(os.environ.get("USERPROFILE", "")) / "w64devkit" / "bin"
        if mingw_bin.exists() and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(mingw_bin))
        self._lib = ctypes.CDLL(str(dp))
        self._lib.frame_mean_diff_fast.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._lib.frame_mean_diff_fast.restype = ctypes.c_float
        self._lib.process_frame_fused.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),  # src
            ctypes.POINTER(ctypes.c_uint8),  # work
            ctypes.POINTER(ctypes.c_uint8),  # dst
            ctypes.POINTER(ctypes.c_uint8),  # prev
            ctypes.POINTER(ctypes.c_uint8),  # bgr_lut (256*3)
            ctypes.POINTER(ctypes.c_uint8),  # face_lut (256)
            ctypes.POINTER(ctypes.c_uint8),  # face_mask_s
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # w, h, sw, sh
            ctypes.c_float, ctypes.c_float, ctypes.c_int,            # t_str, m_thresh, shot_cut
            ctypes.c_float, ctypes.c_float, ctypes.c_int,            # sat, sp, en_sp
            ctypes.c_int, ctypes.c_int,                              # cr_med, cb_med
            ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # sharpen params
        ]
        self._lib.process_frame_fused.restype = None

        self._prev: Optional[np.ndarray] = None
        self._work: Optional[np.ndarray] = None
        self._dst: Optional[np.ndarray] = None
        self._last_lut_id: Optional[bytes] = None
        self._lut_flat: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev = None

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
    ) -> Tuple[np.ndarray, bool]:
        src = np.ascontiguousarray(src_bgr, dtype=np.uint8)
        h, w = src.shape[:2]

        # Reusable pre-allocated buffers (zero GC thrash!)
        if self._work is None or self._work.shape != src.shape:
            self._work = np.empty_like(src)
            self._dst = np.empty_like(src)
        if self._prev is None or self._prev.shape != src.shape:
            self._prev = np.empty_like(src)
            shot_cut = True
        else:
            diff = float(self._lib.frame_mean_diff_fast(
                src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self._prev.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                w, h,
            ))
            shot_cut = diff > 28.0

        lut_bytes = bgr_lut_u8.tobytes()
        if lut_bytes != self._last_lut_id or self._lut_flat is None:
            # Flatten (1, 256, 3) -> contiguous uint8[256*3]
            self._lut_flat = np.ascontiguousarray(bgr_lut_u8.reshape(256, 3), dtype=np.uint8)
            self._last_lut_id = lut_bytes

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
        assert out_buf is not None and self._work is not None and self._prev is not None
        self._lib.process_frame_fused(
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._work.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._prev.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._lut_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            flut_ptr,
            fmask_ptr,
            w, h, sw, sh,
            float(temporal_strength),
            float(motion_thresh),
            1 if shot_cut else 0,
            float(saturation),
            float(skin_protect),
            1 if enable_skin_protect else 0,
            cr_med, cb_med,
            1 if enable_sharpen else 0,
            float(sharpen_amount),
            int(sharpen_edge_gate),
            int(sharpen_coring),
            int(sharpen_max_delta),
        )
        return out_buf, shot_cut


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
    if NATIVE_DLL_PATH.exists():
        try:
            _ = NativeCppBackend(NATIVE_DLL_PATH)
            has_native = True
        except Exception as exc:
            native_err = str(exc)
    return {
        "native_cpp_available": has_native,
        "native_dll_path": str(NATIVE_DLL_PATH),
        "native_error": native_err,
        "cpu_python_available": True,
        "opencl_available": bool(cv2.ocl.haveOpenCL()),
        "opencl_policy": "disabled (CPU SIMD benchmarked 2.15-5.4x faster than OpenCL UMat)",
        "recommended_backend": "native_cpp" if has_native else "cpu_python",
    }
