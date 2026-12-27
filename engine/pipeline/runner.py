"""Canonical Production Pipeline Runner (Phase 2).

Key guarantees:
- Zero PNG intermediate files
- Zero lossy intermediate MP4 encoding
- Bounded RAM via PyAV streaming decode + BoundedBufferPool (never loads full video into RAM)
- Exact VFR timestamp & frame-count preservation (copies exact `frame.pts` & `time_base` directly!)
- Single-stream audio cleanup & mux (preserves original sample rate!)
- Automatic temporary file cleanup inside `finally:`
- Source SHA-256 immutability verified before and after
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import av
import cv2
import numpy as np
import psutil

from engine.audio.enhance import build_audio_filter_chain
from engine.effects.cinema_presets import apply_cinema_preset_to_grade_cfg, get_cinema_preset
from engine.effects.cinematography import VirtualCinematographerNode
from engine.effects.clean_grade import (
    CleanGradeConfig,
    CleanGradeNode,
    build_combined_bgr_lut_u8,
    compute_adaptive_sharpen_params,
    compute_clahe_blend,
)
from engine.effects.creator_match import CreatorMatchNode, analyze_reference_image
from engine.effects.face_lighting import FaceAwareLightingNode
from engine.effects.neural_restoration import NeuralRestorationNode, plan_selective_neural
from engine.effects.restoration import RestorationNode, plan_restoration
from engine.export.presets import get_export_preset
from engine.jobs.gpu_lock import gpu_lock
from engine.jobs.logger import JobLogger
from engine.jobs.store import JobStore
from engine.media.hashes import sha256_file
from engine.media.probe import probe_media
from engine.pipeline.analysis_pass import analyze_video_streaming, interpolate_track_states
from engine.pipeline.backends import NativeCppBackend, get_backend_capabilities, select_backend
from engine.pipeline.modes import get_processing_mode
from engine.pipeline.profiles import get_runtime_profile
from engine.pipeline.nodes import (
    AnalysisArtifacts,
    BoundedBufferPool,
    ExecutionPlan,
    FrameContext,
    NodeConfig,
    PipelineNode,
)
from engine.quality.qa_check import verify_output
from engine.tracking.subject_lock import SubjectLockConfig, SubjectLockNode


def _sample_vram_mb() -> float:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            return float(r.stdout.strip().splitlines()[0])
    except Exception:
        pass
    return 0.0


class _MotionGatedTemporalDenoiser:
    """Fast Phase 3 SIMD motion-gated temporal denoiser (quarter-res motion mask, ~15x faster!)."""

    def __init__(self, temporal_strength: float = 0.28, spatial_strength: float = 0.0, motion_thresh: float = 16.0) -> None:
        self.t_strength = max(0.0, min(0.50, float(temporal_strength)))
        self.s_strength = max(0.0, min(0.35, float(spatial_strength)))
        self.motion_thresh = max(4.0, float(motion_thresh))
        self._prev: Optional[np.ndarray] = None

    def process(self, bgr: np.ndarray) -> np.ndarray:
        cur = bgr
        if self.s_strength > 1e-3:
            sm = cv2.bilateralFilter(cur, d=3, sigmaColor=18.0, sigmaSpace=8.0)
            cur = cv2.addWeighted(cur, 1.0 - self.s_strength, sm, self.s_strength, 0)

        if self._prev is None or self._prev.shape != cur.shape or self.t_strength < 1e-3:
            self._prev = cur.copy()
            return cur

        h, w = cur.shape[:2]
        # Compute motion gate at 1/4 res (16x faster & spatially smoother — zero block flicker!)
        sw, sh = max(16, w // 4), max(16, h // 4)
        diff_s = cv2.absdiff(cv2.resize(cur, (sw, sh), interpolation=cv2.INTER_AREA), cv2.resize(self._prev, (sw, sh), interpolation=cv2.INTER_AREA))
        dg = cv2.cvtColor(diff_s, cv2.COLOR_BGR2GRAY)
        static_s = np.clip((self.motion_thresh - dg.astype(np.float32)) / self.motion_thresh, 0.0, 1.0)
        # Global scene-cut / fast pan check: blend smoothly via uniform scalar when mostly static,
        # otherwise fast uint16 integer alpha blend
        mean_static = float(np.mean(static_s))
        if mean_static > 0.88:
            # Nearly static frame: blazing-fast OpenCV SIMD addWeighted (~0.5 ms @ 1080p!)
            a = self.t_strength * mean_static
            out_u8 = cv2.addWeighted(cur, 1.0 - a, self._prev, a, 0)
        elif mean_static < 0.08:
            out_u8 = cur
        else:
            m_u8 = (cv2.resize(static_s, (w, h), interpolation=cv2.INTER_LINEAR) * (self.t_strength * 255.0)).astype(np.uint16)
            diff_full = self._prev.astype(np.int16) - cur.astype(np.int16)
            out_u8 = np.clip(cur.astype(np.int16) + ((diff_full * m_u8[:, :, None]) >> 8), 0, 255).astype(np.uint8)
        self._prev = out_u8
        return out_u8


@dataclass
class PipelineOptions:
    mode: Optional[str] = None  # "auto_enhance", "creator", "cinematic", "custom"
    preset_path: str | Path = r"E:\CreatorEngine\data\presets\clean_grade.json"
    runtime_profile: str = "fast"  # Phase 8 default: Phase 5 Native fast baseline
    backend: str = "auto"  # "auto", "native_cpp", or "cpu_python"
    export_preset: str = "default_h264"
    enable_clean_grade: bool = True
    enable_restoration: bool = True
    enable_deblur: bool = False
    lighting_preset: str = "none"
    lighting_strength: float = 0.30
    cinema_preset: str = "none"  # none, natural_creator, natural_daylight, clean_tech/clean_studio, soft_cinema, premium_podcast, neutral_documentary, auto_creator_match
    seg_backend: str = "pphumanseg"  # auto, pphumanseg, modnet
    seg_stride: int = 3
    enable_depth_blur: bool = False
    subject_lock: bool = False
    lock_mode: str = "cinematic_follow"  # face_lock, body_lock, cinematic_follow
    framing_preset: str = "chest_up"  # medium_close_up, chest_up, full_body
    pad_on_tight_reframe: bool = False  # Phase 8: blurred-bg vertical padding OPTIONAL (off by default!)
    target_aspect: Optional[float] = None  # e.g. 9/16 for vertical
    match_ref_path: Optional[str | Path] = None
    match_intensity: float = 0.70
    neural_mode: str = "off"  # "off", "auto", "dncnn", "scunet"
    neural_scope: str = "full_frame"  # "full_frame" or "face_roi"
    neural_strength: Optional[float] = None
    enable_audio_cleanup: bool = True
    exposure_offset: float = 0.0  # additive EV offset (-0.5..+0.5)
    warmth_offset: float = 0.0  # additive warmth shift (-0.04..+0.04)
    detail_scale: float = 1.0  # sharpen multiplier (0.0..2.0)
    denoise_scale: float = 1.0  # temporal/spatial denoise multiplier (0.0..2.0)
    encoder: str = "h264_nvenc"
    nvenc_cq: Optional[int] = None
    sample_stride: Optional[int] = None
    keep_temp: bool = False
    work_dir: str | Path = r"E:\CreatorEngine\tmp\pipeline_run"


def _choose_pyav_encoder(preferred: str = "h264_nvenc") -> str:
    if preferred in av.codecs_available:
        return preferred
    return "libx264"


def _open_output_video_stream(
    out_container: av.container.OutputContainer,
    enc_name: str,
    width: int,
    height: int,
    time_base: Fraction,
    avg_rate: Fraction,
    cq: int,
) -> av.video.stream.VideoStream:
    # Ensure even dimensions for yuv420p
    w = width - (width % 2)
    h = height - (height % 2)
    stream = out_container.add_stream(enc_name, rate=avg_rate)
    cctx = stream.codec_context
    cctx.width = w
    cctx.height = h
    cctx.pix_fmt = "yuv420p"
    cctx.time_base = time_base
    stream.time_base = time_base
    # Tag Rec.709 cleanly
    cctx.color_primaries = 1  # BT.709
    cctx.color_trc = 1  # BT.709
    cctx.colorspace = 1  # BT.709
    cctx.color_range = 1  # MPEG / TV limited range
    if enc_name in ("h264_nvenc", "hevc_nvenc"):
        cctx.options = {"preset": "p4", "cq": str(cq), "rc": "vbr"}
    else:
        cctx.options = {"preset": "fast", "crf": str(cq)}
    return stream


def _process_and_mux_audio(
    src_path: Path,
    vid_only_path: Path,
    final_out_path: Path,
    *,
    enable_audio_cleanup: bool,
    audio_sample_rate: int,
) -> None:
    """Mux stream-copied video with single-pass cleaned (or copied) audio."""
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(vid_only_path), "-i", str(src_path)]
    cmd.extend(["-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy"])
    if enable_audio_cleanup:
        af = build_audio_filter_chain(
            highpass_enabled=True,
            highpass_hz=80.0,
            denoise_enabled=True,
            denoise_nr_db=10.0,
            voice_clarity_enabled=True,
            clarity_strength=0.45,
            loudness_enabled=True,
            target_lufs=-16.0,
            true_peak_db=-1.5,
        )
        cmd.extend(["-af", ",".join(af), "-ar", str(audio_sample_rate), "-c:a", "aac", "-b:a", "192k"])
    else:
        cmd.extend(["-c:a", "copy"])
    if final_out_path.suffix.lower() in (".mp4", ".mov", ".m4v"):
        cmd.extend(["-movflags", "+faststart+write_colr"])
    cmd.append(str(final_out_path))
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"Audio mux failed:\n{r.stderr.strip()}")


def run_canonical_pipeline(
    src_path: str | Path,
    out_path: str | Path,
    options: Optional[PipelineOptions] = None,
    store: Optional[JobStore] = None,
    *,
    cancel_event: Optional[threading.Event] = None,
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Execute the single canonical production pipeline end-to-end."""
    opts = options or PipelineOptions()
    # Apply high-level production mode defaults when specified (and not 'custom')
    eff_mode = (opts.mode or "custom").strip().lower()
    if eff_mode != "custom" and opts.mode is not None:
        mspec = get_processing_mode(eff_mode)
        eff_profile = mspec.runtime_profile
        eff_cinema = mspec.cinema_preset
        eff_seg = mspec.seg_backend
        eff_seg_stride = mspec.seg_stride
        eff_depth = mspec.enable_depth_blur
        eff_neural = opts.neural_mode if opts.neural_mode != "off" else mspec.neural_mode
    else:
        eff_profile = opts.runtime_profile
        eff_cinema = opts.cinema_preset
        eff_seg = opts.seg_backend
        eff_seg_stride = opts.seg_stride
        eff_depth = opts.enable_depth_blur
        eff_neural = opts.neural_mode

    # Apply export preset defaults cleanly
    exp = get_export_preset(opts.export_preset) if opts.export_preset else None
    eff_encoder = opts.encoder if opts.encoder else (exp.video_encoder if exp else "h264_nvenc")
    eff_cq_override = opts.nvenc_cq if opts.nvenc_cq is not None else (exp.cq_or_crf if (exp and exp.name != "default_h264") else None)
    eff_target_aspect = opts.target_aspect
    if eff_target_aspect is None and exp and exp.width > 0 and exp.height > 0:
        eff_target_aspect = float(exp.width) / float(exp.height)

    src = Path(src_path)
    out = Path(out_path)
    if src.resolve() == out.resolve():
        raise ValueError(f"Refusing to overwrite source video: {src}")
    out.parent.mkdir(parents=True, exist_ok=True)

    run_tmp = Path(opts.work_dir) / f"run_{int(time.time() * 1000)}"
    run_tmp.mkdir(parents=True, exist_ok=True)
    vid_only_tmp = run_tmp / "video_only.mp4"

    t_total_0 = time.perf_counter()
    peak_vram = _sample_vram_mb()
    peak_ram_gb = psutil.virtual_memory().used / (1024 ** 3)
    stop_mon = threading.Event()

    def _monitor() -> None:
        nonlocal peak_vram, peak_ram_gb
        while not stop_mon.is_set():
            v = _sample_vram_mb()
            if v > peak_vram:
                peak_vram = v
            r = psutil.virtual_memory().used / (1024 ** 3)
            if r > peak_ram_gb:
                peak_ram_gb = r
            time.sleep(0.1)

    mt = threading.Thread(target=_monitor, daemon=True)
    mt.start()

    try:
        # 0. Resolve runtime profile ("fast", "creator", "studio")
        rprof = get_runtime_profile(eff_profile)
        eff_stride = opts.sample_stride if opts.sample_stride is not None else rprof.sample_stride
        if on_progress is not None:
            on_progress({"stage": "analysis", "progress": 2.0})

        # 1. Shared analysis pass (streaming, adaptive stride, border-excluded, downscaled YuNet)
        t_a0 = time.perf_counter()
        artifacts: AnalysisArtifacts = analyze_video_streaming(
            src,
            sample_stride=eff_stride,
            max_metric_samples=rprof.max_metric_samples,
            enable_tracking=(
                (opts.enable_clean_grade and rprof.enable_face_lift)
                or (eff_cinema != "none")
                or opts.lighting_preset != "none"
                or opts.subject_lock
            ),
            enable_motion=opts.subject_lock,
        )
        t_analysis = time.perf_counter() - t_a0
        src_hash = artifacts.source_sha256

        # 2. Load preset & build execution plan
        cfg = CleanGradeConfig.from_json(opts.preset_path)
        cfg.enable_local_contrast = rprof.enable_local_contrast
        cfg.enable_sharpen = rprof.enable_sharpen
        cfg.enable_face_lift = rprof.enable_face_lift
        cfg.enable_skin_protect = rprof.enable_skin_protect
        active_cinema_preset = None
        if eff_cinema and eff_cinema.strip().lower() != "none":
            active_cinema_preset = get_cinema_preset(eff_cinema, artifacts)
            apply_cinema_preset_to_grade_cfg(cfg, active_cinema_preset)
        # Apply optional user creative slider overrides (neutral defaults = unchanged)
        if abs(opts.exposure_offset) > 1e-4:
            cfg.exposure_offset = max(-0.5, min(0.5, float(opts.exposure_offset)))
        if abs(opts.warmth_offset) > 1e-4:
            cfg.warmth_midtones = max(-0.05, min(0.08, cfg.warmth_midtones + float(opts.warmth_offset)))
        if abs(opts.detail_scale - 1.0) > 1e-4:
            d_s = max(0.0, min(2.0, float(opts.detail_scale)))
            cfg.sharpen_amount = round(cfg.sharpen_amount * d_s, 4)
            if d_s <= 0.01:
                cfg.enable_sharpen = False
        cq = eff_cq_override if eff_cq_override is not None else cfg.nvenc_cq
        audio_sr = artifacts.audio_sample_rate or cfg.audio_sample_rate

        allow_deblur = opts.enable_deblur or rprof.allow_deblur_default
        rest_dec = plan_restoration(artifacts, allow_deblur=allow_deblur) if opts.enable_restoration else None
        nodes: List[PipelineNode] = []
        node_configs: List[NodeConfig] = []

        if rest_dec is not None:
            nodes.append(RestorationNode(rest_dec))
            node_configs.append(NodeConfig("restoration", True, rest_dec.to_dict()))

        vc_node: Optional[VirtualCinematographerNode] = None
        if active_cinema_preset is not None:
            # Avoid redundant depth inference when preset doesn't blur and user didn't request depth blur
            use_db = bool(eff_depth or active_cinema_preset.enable_depth_blur)
            vc_node = VirtualCinematographerNode(
                active_cinema_preset.lighting,
                seg_backend=eff_seg,
                enable_depth_blur=use_db,
                seg_stride=eff_seg_stride,
            )
            nodes.append(vc_node)
            node_configs.append(NodeConfig("virtual_cinematographer", True, {
                "preset": active_cinema_preset.name,
                "seg_backend": vc_node.matte_provider,
                "depth_provider": vc_node.depth_provider,
                "simulated_2d": True,
            }))

        sl_node: Optional[SubjectLockNode] = None
        if opts.subject_lock or eff_target_aspect is not None:
            sl_cfg = SubjectLockConfig(
                enabled=True,
                lock_mode=opts.lock_mode,
                framing_preset=opts.framing_preset,
                target_aspect=eff_target_aspect,
                pad_on_tight_reframe=opts.pad_on_tight_reframe,
            )
            sl_node = SubjectLockNode(sl_cfg, artifacts.camera_motion)
            nodes.append(sl_node)
            node_configs.append(NodeConfig("subject_lock", True, {
                "lock_mode": sl_cfg.lock_mode,
                "framing_preset": sl_cfg.framing_preset,
                "pad_on_tight_reframe": sl_cfg.pad_on_tight_reframe,
                "target_aspect": eff_target_aspect,
                "max_zoom": sl_cfg.max_zoom_factor,
            }))

        grade_node: Optional[CleanGradeNode] = None
        if opts.enable_clean_grade:
            grade_node = CleanGradeNode(cfg)
            nodes.append(grade_node)
            node_configs.append(NodeConfig("clean_grade", True, {"preset": str(opts.preset_path), "profile": rprof.name, "cq": cq}))

        if opts.match_ref_path is not None:
            cm_prof = analyze_reference_image(opts.match_ref_path)
            nodes.append(CreatorMatchNode(cm_prof, intensity=opts.match_intensity))
            node_configs.append(NodeConfig("creator_match", True, {"ref": str(opts.match_ref_path), "intensity": opts.match_intensity}))

        if opts.lighting_preset != "none" and vc_node is None:
            nodes.append(FaceAwareLightingNode(opts.lighting_preset, strength=opts.lighting_strength))
            node_configs.append(NodeConfig("face_lighting", True, {"preset": opts.lighting_preset, "strength": opts.lighting_strength, "simulated": True}))

        neural_plan = plan_selective_neural(
            artifacts,
            requested_mode=eff_neural,
            scope=opts.neural_scope,
            strength_override=opts.neural_strength,
        )
        neural_node: Optional[NeuralRestorationNode] = None
        if neural_plan.activated:
            neural_node = NeuralRestorationNode(neural_plan)
            nodes.append(neural_node)
            node_configs.append(NodeConfig("neural_restoration", True, {**neural_plan.to_dict(), "provider": neural_node.active_provider}))

        enc_name = _choose_pyav_encoder(eff_encoder)
        plan = ExecutionPlan(
            preset=f"{eff_mode}:{rprof.name}",
            encoder=enc_name,
            nvenc_cq=cq,
            audio_sample_rate=audio_sr,
            enable_audio_cleanup=opts.enable_audio_cleanup,
            nodes=node_configs,
            reasons=rest_dec.reasons if rest_dec else [],
        )

        # Create job record
        js = store or JobStore()
        job = js.create_job(str(src.resolve()), src_hash, str(out.resolve()), plan.to_dict())
        jid = job["id"]
        logger = JobLogger(jid)
        logger.info("pipeline_start", f"Phase 3 canonical pipeline ({rprof.name}) for {src.name}", plan.to_dict())
        js.update_job(jid, status="running", stage="stream_process", progress=10.0)

        # Interpolate tracking keyframes across ALL frames
        all_tracks = interpolate_track_states(artifacts.track_keyframes, artifacts.nb_frames)
        pool = BoundedBufferPool(max_buffers=8)

        # Select processing backend ("native_cpp" fused OpenMP vs "cpu_python" fallback)
        chosen_backend = select_backend(opts.backend)
        native_backend: Optional[NativeCppBackend] = None
        if chosen_backend == "native_cpp" and opts.enable_clean_grade:
            native_backend = NativeCppBackend()
            # Remove CleanGradeNode from Python node loop when fused native handles it
            nodes = [n for n in nodes if n.name != "clean_grade"]

        # Temporal denoiser (motion-gated, zero ghosting, zero disk I/O)
        t_str = 0.0
        s_str = 0.0
        if rprof.enable_temporal_denoise and rest_dec and (rest_dec.denoise_enabled or rest_dec.deblock_enabled):
            t_str = min(0.42, 0.16 + artifacts.noise_sigma * 0.08 + max(0.0, artifacts.blocking_ratio - 1.0) * 0.22)
            s_str = min(0.24, 0.08 + artifacts.noise_sigma * 0.05) if rprof.enable_spatial_denoise else 0.0
        if abs(opts.denoise_scale - 1.0) > 1e-4:
            dn_s = max(0.0, min(2.0, float(opts.denoise_scale)))
            t_str = min(0.50, t_str * dn_s)
            s_str = min(0.35, s_str * dn_s)
            if t_str == 0.0 and dn_s > 1.05:
                t_str = min(0.35, 0.14 * (dn_s - 0.5))

        denoiser: Optional[_MotionGatedTemporalDenoiser] = None
        if native_backend is None and (t_str > 0.0 or s_str > 0.0):
            denoiser = _MotionGatedTemporalDenoiser(temporal_strength=t_str, spatial_strength=s_str)

        # Precompute native fused LUTs & state if using native_cpp
        native_black_lift = 0.0
        if native_backend is not None and grade_node is not None:
            grade_node._ensure_aux_luts()
            native_black_lift = grade_node._compute_guardrails(
                FrameContext(0, 0.0, "1/30", np.zeros((16, 16, 3), dtype=np.uint8), artifacts, all_tracks[0])
            )

        # 3. Streaming decode -> process -> exact-PTS encode (NO PNGs, NO lossy MP4 intermediate!)
        t_p0 = time.perf_counter()
        frames_written = 0
        shot_cuts = 0
        fallback_from: Optional[str] = None
        src_pts_list: List[int] = []
        out_w, out_h = artifacts.width, artifacts.height
        if eff_target_aspect is not None:
            from engine.effects.stabilise import compute_reframe_crop
            _, _, out_w, out_h = compute_reframe_crop(artifacts.width, artifacts.height, eff_target_aspect)

        cancelled = False

        with gpu_lock():
            with av.open(str(src)) as in_c:
                in_vs = in_c.streams.video[0]
                in_vs.codec_context.thread_type = "AUTO"
                in_tb = in_vs.time_base or Fraction(1, 30000)
                avg_rate = in_vs.average_rate or in_vs.base_rate or Fraction(30, 1)

                # Try preferred encoder, fall back to libx264 cleanly if NVENC fails to open
                def _run_stream(use_enc: str) -> int:
                    nonlocal frames_written, src_pts_list, shot_cuts, cancelled
                    frames_written = 0
                    shot_cuts = 0
                    cancelled = False
                    src_pts_list = []
                    last_pts = -1
                    ema_p50: Optional[float] = None
                    ema_bbox: Optional[np.ndarray] = None
                    ema_mask_small: Optional[np.ndarray] = None
                    cached_lut: Optional[np.ndarray] = None
                    cached_lut_key: Optional[tuple] = None
                    clahe_obj = cv2.createCLAHE(clipLimit=1.25, tileGridSize=(8, 8))
                    if native_backend is not None:
                        native_backend.reset()
                    with av.open(str(vid_only_tmp), mode="w") as out_c:
                        out_vs = _open_output_video_stream(out_c, use_enc, out_w, out_h, in_tb, avg_rate, cq)
                        in_c.seek(0)
                        for idx, frame in enumerate(in_c.decode(video=0)):
                            if cancel_event is not None and cancel_event.is_set():
                                cancelled = True
                                break
                            bgr = frame.to_ndarray(format="bgr24")
                            # Keep even dims
                            if bgr.shape[0] != out_h or bgr.shape[1] != out_w:
                                if not (eff_target_aspect is not None):
                                    bgr = bgr[:out_h, :out_w]

                            tr = all_tracks[idx] if idx < len(all_tracks) else all_tracks[-1]
                            orig_pts = frame.pts
                            if orig_pts is None:
                                orig_pts = last_pts + 1
                            elif orig_pts <= last_pts:
                                orig_pts = last_pts + 1
                            last_pts = int(orig_pts)
                            pts_s = float(orig_pts * float(in_tb))
                            ctx = FrameContext(
                                frame_index=idx,
                                pts_s=pts_s,
                                time_base=str(in_tb),
                                frame_bgr=bgr,
                                artifacts=artifacts,
                                track=tr,
                            )

                            if native_backend is not None and grade_node is not None:
                                # Run pre-nodes (restoration deblur / neural restoration) BEFORE grading
                                for node in nodes:
                                    if node.name in ("restoration", "neural_restoration"):
                                        ctx = node.process(ctx, pool)

                                cur = ctx.frame_bgr
                                fh, fw = cur.shape[:2]
                                ax, ay, aw, ah = artifacts.active_rect
                                roi = cur[ay:ay + ah, ax:ax + aw] if (aw > 8 and ah > 8 and ay + ah <= fh and ax + aw <= fw) else cur
                                sub = roi[::4, ::4] if (roi.shape[0] > 64 and roi.shape[1] > 64) else roi
                                p50_cur = float(np.median(cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)))
                                ema_p50 = p50_cur if ema_p50 is None else (0.92 * ema_p50 + 0.08 * p50_cur)
                                m_lo, m_hi = cfg.median_luma_range
                                ev_f = 0.0
                                if ema_p50 < m_lo:
                                    ev_f = max(-0.18, min(0.18, float(np.log2(m_lo / max(ema_p50, 1.0))) * 0.45))
                                elif ema_p50 > m_hi:
                                    ev_f = max(-0.18, min(0.18, float(np.log2(m_hi / max(ema_p50, 1.0))) * 0.45))
                                if abs(cfg.exposure_offset) > 1e-4:
                                    ev_f = max(-0.65, min(0.65, ev_f + cfg.exposure_offset))
                                lut_key = (int(round(native_black_lift * 10)), int(round(ev_f * 200)))
                                if lut_key != cached_lut_key or cached_lut is None:
                                    wb_s = cfg.wb_strength if artifacts.color_cast_strength > 0.02 else 0.0
                                    cached_lut = build_combined_bgr_lut_u8(
                                        black_lift=native_black_lift,
                                        ev_shift=ev_f,
                                        s_curve_strength=cfg.s_curve_strength,
                                        highlight_p99_max=cfg.highlight_p99_max,
                                        wb_gains_bgr=artifacts.wb_gains_bgr,
                                        wb_strength=wb_s,
                                        warmth_midtones=cfg.warmth_midtones,
                                    )
                                    cached_lut_key = lut_key

                                # Quarter-res EMA face mask (reused by FaceAwareLightingNode!)
                                sh_m, sw_m = max(16, fh // 4), max(16, fw // 4)
                                if tr.face_bbox is not None:
                                    rb = np.array(tr.face_bbox, dtype=np.float32)
                                    ema_bbox = rb if ema_bbox is None else (ema_bbox * (1.0 - cfg.face_mask_smoothing) + rb * cfg.face_mask_smoothing)
                                if ema_bbox is not None and (cfg.enable_face_lift or opts.lighting_preset != "none"):
                                    cm = np.zeros((sh_m, sw_m), dtype=np.uint8)
                                    fx, fy, bw, bh = ema_bbox
                                    cx_m, cy_m = int(round((fx + bw * 0.5) * sw_m / fw)), int(round((fy + bh * 0.5) * sh_m / fh))
                                    rx_m, ry_m = max(1, int(round(bw * 0.54 * sw_m / fw))), max(1, int(round(bh * 0.58 * sh_m / fh)))
                                    cv2.ellipse(cm, (cx_m, cy_m), (rx_m, ry_m), 0, 0, 360, 255, -1)
                                    cm = cv2.GaussianBlur(cm, (11, 11), 0)
                                    ema_mask_small = cm if ema_mask_small is None else cv2.addWeighted(ema_mask_small, 1.0 - cfg.face_mask_smoothing, cm, cfg.face_mask_smoothing, 0)
                                    ctx.state["face_mask_small_u8"] = ema_mask_small

                                # Shared CLAHE activation & noise-adaptive sharpen params (exact parity w/ CleanGradeNode!)
                                clahe_blend = compute_clahe_blend(cfg, artifacts)
                                adaptive_gate, core_val = compute_adaptive_sharpen_params(cfg, artifacts)

                                # Optional subject skin chroma ROI tightening (matches CleanGradeNode)
                                skin_chroma = None
                                if cfg.enable_skin_protect and ema_bbox is not None:
                                    fx, fy, bw, bh = ema_bbox
                                    x1 = max(0, int(fx + bw * 0.25))
                                    y1 = max(0, int(fy + bh * 0.25))
                                    x2 = min(fw, int(fx + bw * 0.75))
                                    y2 = min(fh, int(fy + bh * 0.75))
                                    if x2 > x1 + 6 and y2 > y1 + 6:
                                        roi_s = cur[y1:y2:2, x1:x2:2]
                                        yc = cv2.cvtColor(roi_s, cv2.COLOR_BGR2YCrCb)
                                        msk = (yc[:, :, 0] >= 25) & (yc[:, :, 0] <= 248) & (yc[:, :, 1] >= 133) & (yc[:, :, 1] <= 173) & (yc[:, :, 2] >= 77) & (yc[:, :, 2] <= 127)
                                        if np.count_nonzero(msk) > 10:
                                            skin_chroma = (int(round(float(np.median(yc[:, :, 1][msk])))), int(round(float(np.median(yc[:, :, 2][msk])))))

                                is_cut = False
                                if clahe_blend > 0.0:
                                    # Exact CleanGradeNode ordering: temporal+LUT -> CLAHE -> face_lift/skin_sat/sharpen
                                    pre_u8, is_cut = native_backend.run_temporal_and_lut(
                                        cur,
                                        bgr_lut_u8=cached_lut,
                                        temporal_strength=t_str,
                                        motion_thresh=16.0,
                                    )
                                    lab = cv2.cvtColor(pre_u8, cv2.COLOR_BGR2LAB)
                                    l_eq = clahe_obj.apply(cv2.GaussianBlur(lab[:, :, 0], (3, 3), 0.7))
                                    lab[:, :, 0] = cv2.addWeighted(lab[:, :, 0], 1.0 - clahe_blend, l_eq, clahe_blend, 0)
                                    post_in = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
                                    fused_out, _ = native_backend.process_frame(
                                        post_in,
                                        bgr_lut_u8=cached_lut,
                                        face_lut_u8=grade_node._cached_face_lut if (cfg.enable_face_lift and ema_mask_small is not None) else None,
                                        face_mask_small_u8=ema_mask_small if cfg.enable_face_lift else None,
                                        temporal_strength=0.0,
                                        motion_thresh=16.0,
                                        saturation=cfg.saturation,
                                        skin_protect=cfg.skin_protect,
                                        enable_skin_protect=cfg.enable_skin_protect,
                                        skin_chroma=skin_chroma,
                                        enable_sharpen=cfg.enable_sharpen,
                                        sharpen_amount=cfg.sharpen_amount,
                                        sharpen_edge_gate=adaptive_gate,
                                        sharpen_coring=core_val,
                                        sharpen_max_delta=int(cfg.sharpen_max_delta),
                                        skip_td_lut=True,
                                    )
                                else:
                                    fused_out, is_cut = native_backend.process_frame(
                                        cur,
                                        bgr_lut_u8=cached_lut,
                                        face_lut_u8=grade_node._cached_face_lut if (cfg.enable_face_lift and ema_mask_small is not None) else None,
                                        face_mask_small_u8=ema_mask_small if cfg.enable_face_lift else None,
                                        temporal_strength=t_str,
                                        motion_thresh=16.0,
                                        saturation=cfg.saturation,
                                        skin_protect=cfg.skin_protect,
                                        enable_skin_protect=cfg.enable_skin_protect,
                                        skin_chroma=skin_chroma,
                                        enable_sharpen=cfg.enable_sharpen,
                                        sharpen_amount=cfg.sharpen_amount,
                                        sharpen_edge_gate=adaptive_gate,
                                        sharpen_coring=core_val,
                                        sharpen_max_delta=int(cfg.sharpen_max_delta),
                                    )
                                if is_cut and idx > 0:
                                    shot_cuts += 1
                                ctx.frame_bgr = fused_out

                                # Post-nodes in correct order: creator_match -> virtual_cinematographer (2D matte lighting + bg + body_bbox) -> face_lighting -> subject_lock
                                for node in nodes:
                                    if node.name in ("creator_match", "virtual_cinematographer", "face_lighting", "subject_lock"):
                                        ctx = node.process(ctx, pool)
                            else:
                                if denoiser is not None:
                                    ctx.frame_bgr = denoiser.process(ctx.frame_bgr)
                                for node in nodes:
                                    ctx = node.process(ctx, pool)

                            out_frame_arr = ctx.frame_bgr
                            if out_frame_arr.shape[1] != out_vs.codec_context.width or out_frame_arr.shape[0] != out_vs.codec_context.height:
                                out_frame_arr = cv2.resize(out_frame_arr, (out_vs.codec_context.width, out_vs.codec_context.height), interpolation=cv2.INTER_LINEAR)

                            out_vf = av.VideoFrame.from_ndarray(out_frame_arr, format="bgr24")
                            out_vf.pts = orig_pts
                            out_vf.time_base = in_tb
                            src_pts_list.append(int(orig_pts))
                            for packet in out_vs.encode(out_vf):
                                out_c.mux(packet)
                            frames_written += 1
                            if on_progress is not None and (frames_written % 10 == 0 or frames_written == artifacts.nb_frames):
                                pct = 10.0 + (frames_written / max(1, artifacts.nb_frames)) * 80.0
                                dt_p = max(time.perf_counter() - t_p0, 1e-4)
                                cur_fps = frames_written / dt_p
                                eta = max(0.0, (artifacts.nb_frames - frames_written) / max(cur_fps, 0.01))
                                on_progress({
                                    "job_id": jid,
                                    "stage": "stream_process",
                                    "progress": round(min(90.0, pct), 1),
                                    "frames_done": frames_written,
                                    "frames_total": artifacts.nb_frames,
                                    "fps": round(cur_fps, 2),
                                    "eta_s": round(eta, 1),
                                })

                        # Flush encoder
                        for packet in out_vs.encode():
                            out_c.mux(packet)
                    return frames_written

                try:
                    _run_stream(enc_name)
                except Exception as exc:
                    if enc_name in ("h264_nvenc", "hevc_nvenc"):
                        fallback_from = enc_name
                        enc_name = "libx264"
                        logger.warning("encoder_fallback", f"Falling back from {fallback_from} to {enc_name}: {exc}")
                        _run_stream(enc_name)
                    else:
                        raise

        t_process = time.perf_counter() - t_p0
        if cancelled:
            js.update_job(jid, status="cancelled", stage="cancelled", progress=round(10.0 + (frames_written / max(1, artifacts.nb_frames)) * 80.0, 1))
            logger.info("pipeline_cancelled", f"Cancelled after {frames_written}/{artifacts.nb_frames} frames")
            pool.clear()
            return {
                "job_id": jid,
                "status": "cancelled",
                "mode": eff_mode,
                "source": str(src.resolve()),
                "output": str(out.resolve()),
                "frames_source": artifacts.nb_frames,
                "frames_output": frames_written,
                "frame_count_exact": False,
                "peak_vram_mb": round(peak_vram, 1),
                "timings_s": {"analysis": round(t_analysis, 4), "stream_process_encode": round(t_process, 4), "audio_mux": 0.0, "total": round(time.perf_counter() - t_total_0, 4)},
            }

        intermediate_bytes = vid_only_tmp.stat().st_size if vid_only_tmp.exists() else 0

        # 4. Single-stream audio cleanup & mux (zero video re-encode)
        if on_progress is not None:
            on_progress({"job_id": jid, "stage": "audio_mux", "progress": 92.0})
        t_m0 = time.perf_counter()
        _process_and_mux_audio(
            src,
            vid_only_tmp,
            out,
            enable_audio_cleanup=opts.enable_audio_cleanup and artifacts.has_audio,
            audio_sample_rate=audio_sr,
        )
        t_mux = time.perf_counter() - t_m0

        # 5. Verify output integrity, frame count, and source SHA-256
        expect_same_res = not (eff_target_aspect is not None)
        qa_rep = verify_output(src, out, src_hash, expect_same_resolution=expect_same_res)
        out_info = probe_media(out)
        frame_count_exact = (out_info.nb_frames == artifacts.nb_frames)
        if not frame_count_exact:
            qa_rep.issues.append(f"Frame count mismatch: src={artifacts.nb_frames} out={out_info.nb_frames}")
            qa_rep.passed = False

        total_elapsed = time.perf_counter() - t_total_0
        status_str = "completed" if qa_rep.passed else "flagged"
        js.update_job(jid, status=status_str, stage="done" if qa_rep.passed else "flagged", progress=100.0, flagged=not qa_rep.passed)
        logger.info("pipeline_done", f"Completed with status={status_str}", {"frames_out": out_info.nb_frames, "elapsed_s": round(total_elapsed, 3)})

        pool.clear()
        report: Dict[str, Any] = {
            "job_id": jid,
            "status": status_str,
            "mode": eff_mode,
            "export_preset": exp.name if exp else "default_h264",
            "backend_used": chosen_backend,
            "shot_cuts_detected": shot_cuts,
            "source": str(src.resolve()),
            "output": str(out.resolve()),
            "encoder_used": enc_name,
            "fallback_from": fallback_from,
            "frames_source": artifacts.nb_frames,
            "frames_output": out_info.nb_frames,
            "frame_count_exact": frame_count_exact,
            "audio_sample_rate_out": out_info.audio_sample_rate,
            "timings_s": {
                "analysis": round(t_analysis, 4),
                "stream_process_encode": round(t_process, 4),
                "audio_mux": round(t_mux, 4),
                "total": round(total_elapsed, 4),
            },
            "processing_fps": round(frames_written / max(t_process, 1e-4), 2),
            "peak_vram_mb": round(peak_vram, 1),
            "peak_sys_ram_gb": round(peak_ram_gb, 2),
            "intermediate_disk_mb": round(intermediate_bytes / (1024 * 1024), 2),
            "active_rect": list(artifacts.active_rect),
            "border_detected": artifacts.border_detected,
            "guardrail_notes": grade_node.guardrail_notes if grade_node else [],
            "restoration": rest_dec.to_dict() if rest_dec else None,
            "neural_restoration": {
                **neural_plan.to_dict(),
                "active_provider": neural_node.active_provider if neural_node else "none",
                "fallback_reason": neural_node.fallback_reason if neural_node else None,
            },
            "virtual_cinematographer": {
                "preset": active_cinema_preset.name if active_cinema_preset else "none",
                "matte_provider": vc_node.matte_provider if vc_node else "none",
                "depth_provider": vc_node.depth_provider if vc_node else "none",
                "fallback_reason": vc_node.fallback_reason if vc_node else None,
                "simulated_2d_lighting": bool(vc_node is not None),
            },
            "framing": {
                "lock_mode": sl_node.lock_mode if sl_node else "none",
                "framing_preset": sl_node.framing_preset if sl_node else "none",
                "reacquisitions": sl_node.reacquisitions if sl_node else 0,
                "crop_quality_warnings": sl_node.crop_quality_warnings if sl_node else [],
            },
            "verification": qa_rep.to_dict(),
            "plan": plan.to_dict(),
            "analysis": artifacts.to_dict(),
        }
        return report
    finally:
        stop_mon.set()
        mt.join(timeout=1.0)
        if not opts.keep_temp and run_tmp.exists():
            shutil.rmtree(run_tmp, ignore_errors=True)
