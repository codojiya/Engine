"""Phase 8 sustained multi-video batch benchmark & IPC v2 verification.

Runs a real back-to-back 4-video batch (759 frames total: 2 real phone clips +
low-light 360p + 1080p) in `auto_enhance` (default fast baseline) and `creator`
(selective Phase 7 PP-HumanSeg, zero depth), verifying exact frame counts, PTS,
audio SR, temp cleanup, source integrity, and sustained batch FPS.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import av

from engine.jobs.batch_runner import run_canonical_batch
from engine.jobs.store import JobStore
from engine.media.hashes import sha256_file
from engine.pipeline.runner import PipelineOptions
from engine.portable import get_runtime_capabilities

OUT_JSON = Path(r"E:\CreatorEngine\benchmarks\phase8_results.json")


def _extract_pts(path: Path) -> List[float]:
    with av.open(str(path)) as c:
        vs = c.streams.video[0]
        tb = float(vs.time_base)
        return [float(f.pts * tb) for f in c.decode(video=0) if f.pts is not None]


def _check_sidecar_v2() -> Dict:
    cmds = [
        {"id": 1, "cmd": "ping"},
        {"id": 2, "cmd": "modes_list"},
        {"id": 3, "cmd": "export_presets_list"},
        {"id": 4, "cmd": "settings_get"},
        {"id": 5, "cmd": "capabilities"},
        {"id": 6, "cmd": "nonexistent_cmd"},
    ]
    payload = "\n".join(json.dumps(c) for c in cmds) + "\n"
    r = subprocess.run(
        [sys.executable, "-m", "cli.main", "sidecar"],
        input=payload,
        text=True,
        capture_output=True,
        cwd=r"E:\CreatorEngine",
        timeout=30,
        check=True,
    )
    replies = [json.loads(ln) for ln in r.stdout.strip().splitlines() if ln.strip()]
    return {
        "commands_sent": len(cmds),
        "replies_received": len(replies),
        "ping_ok": replies[0].get("ok") is True and replies[0]["data"].get("schema_version") == 2,
        "modes_count": len(replies[1]["data"]["modes"]),
        "export_presets_count": len(replies[2]["data"]["export_presets"]),
        "settings_default_mode": replies[3]["data"]["mode"],
        "unknown_cmd_code": replies[5].get("code"),
    }


def main() -> int:
    sources = [
        Path(r"E:\CreatorEngine\input\vid.mp4"),
        Path(r"E:\CreatorEngine\input\WhatsApp Video 2026-12-26 at 10.01.32 PM.mp4"),
        Path(r"E:\CreatorEngine\work\synthetic_clips\synth_lowlight_noisy_360p.mp4"),
        Path(r"E:\CreatorEngine\work\synthetic_clips\synth_h264_1080p_30fps.mp4"),
    ]
    hashes_before = {str(p): sha256_file(p) for p in sources}

    store = JobStore(Path(r"E:\CreatorEngine\tmp\phase8_bench.db"))
    batches = {}
    for mode in ("auto_enhance", "creator"):
        out_dir = Path(r"E:\CreatorEngine\tmp\phase8_batch") / mode
        prog_events = []
        res = run_canonical_batch(
            sources,
            out_dir,
            options=PipelineOptions(mode=mode, work_dir=Path(r"E:\CreatorEngine\tmp\phase8_work")),
            store=store,
            on_progress=lambda e: prog_events.append(e.get("batch_progress")),
            suffix_tag=f"_{mode}",
        )
        per_clip = []
        for j in res["jobs"]:
            src = Path(j["source"])
            out = Path(j["output"])
            ps, po = _extract_pts(src), _extract_pts(out)
            pts_err = max((abs(ps[i] - po[i]) for i in range(min(len(ps), len(po)))), default=0.0)
            per_clip.append({
                "clip": src.name,
                "status": j["status"],
                "frames": f"{j['frames_source']}->{j['frames_output']}",
                "max_pts_error_s": round(pts_err, 6),
                "audio_sr": j["audio_sample_rate_out"],
                "fps": j["processing_fps"],
                "peak_vram_mb": j["peak_vram_mb"],
                "matte_provider": j["virtual_cinematographer"]["matte_provider"],
                "depth_provider": j["virtual_cinematographer"]["depth_provider"],
                "neural_activated": j["neural_restoration"]["activated"],
                "issues": j["verification"]["issues"],
            })
            out.unlink(missing_ok=True)
        batches[mode] = {
            "status": res["status"],
            "completed": res["completed"],
            "failed": res["failed"],
            "cancelled": res["cancelled"],
            "total_frames_output": res["total_frames_output"],
            "total_process_encode_s": res["total_process_encode_s"],
            "total_elapsed_s": res["total_elapsed_s"],
            "sustained_processing_fps": res["sustained_processing_fps"],
            "peak_vram_mb": res["peak_vram_mb"],
            "progress_events_count": len(prog_events),
            "per_clip": per_clip,
        }

    hashes_unchanged = all(sha256_file(Path(k)) == v for k, v in hashes_before.items())
    # Clean bench temp db & dir
    import gc
    import shutil
    del store
    gc.collect()
    try:
        Path(r"E:\CreatorEngine\tmp\phase8_bench.db").unlink(missing_ok=True)
    except OSError:
        pass
    shutil.rmtree(r"E:\CreatorEngine\tmp\phase8_batch", ignore_errors=True)
    shutil.rmtree(r"E:\CreatorEngine\tmp\phase8_work", ignore_errors=True)

    payload = {
        "phase": 8,
        "capabilities": get_runtime_capabilities(),
        "ipc_v2_check": _check_sidecar_v2(),
        "source_hashes_unchanged": hashes_unchanged,
        "batches": batches,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
