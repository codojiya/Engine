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
from typing import Any, Dict, List, Optional

import av
import cv2
import numpy as np
import psutil

from engine.audio.enhance import build_audio_filter_chain
from engine.effects.clean_grade import CleanGradeConfig, CleanGradeNode
from engine.effects.face_lighting import FaceAwareLightingNode
from engine.effects.restoration import RestorationNode, plan_restoration
from engine.jobs.gpu_lock import gpu_lock
from engine.jobs.logger import JobLogger
from engine.jobs.store import JobStore
from engine.media.hashes import sha256_file
from engine.media.probe import probe_media
from engine.pipeline.analysis_pass import analyze_video_streaming, interpolate_track_states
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
    """Fast, zero-disk adaptive temporal + light spatial denoiser (no plastic skin/ghosting)."""

    def __init__(self, temporal_strength: float = 0.28, spatial_strength: float = 0.15, motion_thresh: float = 14.0) -> None:
        self.t_strength = max(0.0, min(0.55, float(temporal_strength)))
        self.s_strength = max(0.0, min(0.45, float(spatial_strength)))
        self.motion_thresh = max(4.0, float(motion_thresh))
        self._prev: Optional[np.ndarray] = None

    def process(self, bgr: np.ndarray) -> np.ndarray:
        cur = bgr
        if self.s_strength > 1e-3:
            # Fast edge-preserving spatial smoothing (lighter & much faster than full float bilateral)
            sm = cv2.bilateralFilter(cur, d=3, sigmaColor=16.0 + self.s_strength * 20.0, sigmaSpace=8.0)
            cur = cv2.addWeighted(cur, 1.0 - self.s_strength, sm, self.s_strength, 0)

        if self._prev is None or self._prev.shape != cur.shape or self.t_strength < 1e-3:
            self._prev = cur.copy()
            return cur

        # Fast uint8 absdiff via OpenCV SIMD (no int16/float32 whole-frame conversion!)
        diff = cv2.absdiff(cur, self._prev)
        diff_g = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        static_w = np.clip((self.motion_thresh - diff_g.astype(np.float32)) / self.motion_thresh, 0.0, 1.0)
        static_w = (static_w * self.t_strength)[:, :, None]
        out = cur.astype(np.float32) * (1.0 - static_w) + self._prev.astype(np.float32) * static_w
        out_u8 = out.astype(np.uint8)
        self._prev = out_u8
        return out_u8


@dataclass
class PipelineOptions:
    preset_path: str | Path = r"E:\CreatorEngine\data\presets\clean_grade.json"
    enable_clean_grade: bool = True
    enable_restoration: bool = True
    enable_deblur: bool = False
    lighting_preset: str = "none"
    lighting_strength: float = 0.30
    subject_lock: bool = False
    target_aspect: Optional[float] = None  # e.g. 9/16 for vertical
    enable_audio_cleanup: bool = True
    encoder: str = "h264_nvenc"
    nvenc_cq: Optional[int] = None
    sample_stride: int = 4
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
) -> Dict[str, Any]:
    """Execute the single canonical Phase 2 pipeline end-to-end."""
    opts = options or PipelineOptions()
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
        # 1. Shared analysis pass (streaming, adaptive stride, border-excluded)
        t_a0 = time.perf_counter()
        artifacts: AnalysisArtifacts = analyze_video_streaming(
            src,
            sample_stride=opts.sample_stride,
            enable_tracking=(opts.enable_clean_grade or opts.lighting_preset != "none" or opts.subject_lock),
            enable_motion=opts.subject_lock,
        )
        t_analysis = time.perf_counter() - t_a0
        src_hash = artifacts.source_sha256

        # 2. Load preset & build execution plan
        cfg = CleanGradeConfig.from_json(opts.preset_path)
        cq = opts.nvenc_cq if opts.nvenc_cq is not None else cfg.nvenc_cq
        audio_sr = artifacts.audio_sample_rate or cfg.audio_sample_rate

        rest_dec = plan_restoration(artifacts, allow_deblur=opts.enable_deblur) if opts.enable_restoration else None
        nodes: List[PipelineNode] = []
        node_configs: List[NodeConfig] = []

        if rest_dec is not None:
            nodes.append(RestorationNode(rest_dec))
            node_configs.append(NodeConfig("restoration", True, rest_dec.to_dict()))

        if opts.subject_lock:
            sl_cfg = SubjectLockConfig(enabled=True, target_aspect=opts.target_aspect)
            nodes.append(SubjectLockNode(sl_cfg, artifacts.camera_motion))
            node_configs.append(NodeConfig("subject_lock", True, {"target_aspect": opts.target_aspect, "max_zoom": sl_cfg.max_zoom_factor}))

        grade_node: Optional[CleanGradeNode] = None
        if opts.enable_clean_grade:
            grade_node = CleanGradeNode(cfg)
            nodes.append(grade_node)
            node_configs.append(NodeConfig("clean_grade", True, {"preset": str(opts.preset_path), "cq": cq}))

        if opts.lighting_preset != "none":
            nodes.append(FaceAwareLightingNode(opts.lighting_preset, strength=opts.lighting_strength))
            node_configs.append(NodeConfig("face_lighting", True, {"preset": opts.lighting_preset, "strength": opts.lighting_strength, "simulated": True}))

        enc_name = _choose_pyav_encoder(opts.encoder)
        plan = ExecutionPlan(
            preset="clean_grade",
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
        logger.info("pipeline_start", f"Phase 2 canonical pipeline for {src.name}", plan.to_dict())
        js.update_job(jid, status="running", stage="stream_process", progress=10.0)

        # Interpolate tracking keyframes across ALL frames
        all_tracks = interpolate_track_states(artifacts.track_keyframes, artifacts.nb_frames)
        pool = BoundedBufferPool(max_buffers=8)

        # Temporal denoiser (motion-gated, zero ghosting, zero disk I/O)
        denoiser: Optional[_MotionGatedTemporalDenoiser] = None
        if rest_dec and (rest_dec.denoise_enabled or rest_dec.deblock_enabled):
            t_str = min(0.40, 0.14 + artifacts.noise_sigma * 0.08 + max(0.0, artifacts.blocking_ratio - 1.0) * 0.25)
            s_str = min(0.28, 0.08 + artifacts.noise_sigma * 0.05)
            denoiser = _MotionGatedTemporalDenoiser(temporal_strength=t_str, spatial_strength=s_str)

        # 3. Streaming decode -> process -> exact-PTS encode (NO PNGs, NO lossy MP4 intermediate!)
        t_p0 = time.perf_counter()
        frames_written = 0
        fallback_from: Optional[str] = None
        src_pts_list: List[int] = []
        out_w, out_h = artifacts.width, artifacts.height
        if opts.subject_lock and opts.target_aspect:
            from engine.effects.stabilise import compute_reframe_crop
            _, _, out_w, out_h = compute_reframe_crop(artifacts.width, artifacts.height, opts.target_aspect)

        with gpu_lock():
            with av.open(str(src)) as in_c:
                in_vs = in_c.streams.video[0]
                in_vs.codec_context.thread_type = "AUTO"
                in_tb = in_vs.time_base or Fraction(1, 30000)
                avg_rate = in_vs.average_rate or in_vs.base_rate or Fraction(30, 1)

                # Try preferred encoder, fall back to libx264 cleanly if NVENC fails to open
                def _run_stream(use_enc: str) -> int:
                    nonlocal frames_written, src_pts_list
                    frames_written = 0
                    src_pts_list = []
                    last_pts = -1
                    with av.open(str(vid_only_tmp), mode="w") as out_c:
                        out_vs = _open_output_video_stream(out_c, use_enc, out_w, out_h, in_tb, avg_rate, cq)
                        in_c.seek(0)
                        for idx, frame in enumerate(in_c.decode(video=0)):
                            bgr = frame.to_ndarray(format="bgr24")
                            # Keep even dims
                            if bgr.shape[0] != out_h or bgr.shape[1] != out_w:
                                if not (opts.subject_lock and opts.target_aspect):
                                    bgr = bgr[:out_h, :out_w]

                            if denoiser is not None:
                                bgr = denoiser.process(bgr)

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
        intermediate_bytes = vid_only_tmp.stat().st_size if vid_only_tmp.exists() else 0

        # 4. Single-stream audio cleanup & mux (zero video re-encode)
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
        expect_same_res = not (opts.subject_lock and opts.target_aspect is not None)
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
