"""Phase 8 production consolidation regression tests:
- 4 production modes (auto_enhance default fast, creator, cinematic, custom)
- Zero redundant segmentation/depth/neural inference when unused
- Persistent settings (load/save/update/reset/validation)
- Optional blurred-background vertical padding OFF by default
- Canonical batch runner + cancellation + progress reporting + SHA-256 dedupe
- Portable runtime capability detection
- IPC v2 JSONL sidecar contract
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from engine.config.settings import (
    EngineSettings,
    load_settings,
    reset_settings,
    save_settings,
    update_settings,
)
from engine.jobs.batch_runner import run_canonical_batch
from engine.jobs.store import JobStore
from engine.media.hashes import sha256_file
from engine.pipeline.modes import MODE_NAMES, get_processing_mode, resolve_mode_defaults
from engine.pipeline.runner import PipelineOptions, run_canonical_pipeline
from engine.portable import get_runtime_capabilities
from engine.tracking.subject_lock import SubjectLockConfig


def test_four_production_modes_and_no_redundant_ai():
    assert set(MODE_NAMES) == {"auto_enhance", "creator", "cinematic", "custom"}
    ae = get_processing_mode("auto_enhance")
    assert ae.runtime_profile == "fast" and ae.cinema_preset == "none"
    assert ae.uses_segmentation is False and ae.uses_depth is False and ae.uses_neural_denoise is False

    cr = get_processing_mode("creator")
    assert cr.cinema_preset == "natural_creator" and cr.uses_segmentation is True
    assert cr.uses_depth is False and cr.uses_neural_denoise is False

    ci = get_processing_mode("cinematic")
    assert ci.cinema_preset == "soft_cinema" and ci.uses_depth is True and ci.uses_neural_denoise is False

    res = resolve_mode_defaults("auto_enhance", neural_mode="dncnn")
    assert res["neural_mode"] == "dncnn" and res["cinema_preset"] == "none"


def test_vertical_padding_off_by_default():
    assert SubjectLockConfig().pad_on_tight_reframe is False
    assert PipelineOptions().pad_on_tight_reframe is False
    assert EngineSettings().pad_on_tight_reframe is False


def test_persistent_settings_roundtrip_and_validation(tmp_path):
    sp = tmp_path / "settings.json"
    d = load_settings(sp)
    assert d.mode == "auto_enhance" and d.neural_mode == "off"
    save_settings(d, sp)
    u = update_settings({"mode": "creator", "nvenc_cq": 20, "pad_on_tight_reframe": True}, sp)
    assert u.mode == "creator" and u.nvenc_cq == 20 and u.pad_on_tight_reframe is True
    assert load_settings(sp).mode == "creator"
    r = reset_settings(sp)
    assert r.mode == "auto_enhance" and r.pad_on_tight_reframe is False
    with pytest.raises(ValueError):
        update_settings({"mode": "invalid_mode"}, sp)
    with pytest.raises(ValueError):
        update_settings({"nonexistent_key": 1}, sp)


def test_portable_runtime_capabilities():
    caps = get_runtime_capabilities()
    assert caps["schema_version"] == 2
    assert caps["encoders"]["recommended"] in ("h264_nvenc", "libx264")
    assert caps["backends"]["native_dll_external_deps"] == ["KERNEL32.dll", "msvcrt.dll"]
    assert isinstance(caps["packaging_notes"], list) and len(caps["packaging_notes"]) >= 2


def test_canonical_batch_progress_dedupe_and_cancel(tmp_path):
    src = Path(r"E:\CreatorEngine\work\synthetic_clips\synth_lowlight_noisy_360p.mp4")
    h0 = sha256_file(src)
    store = JobStore(tmp_path / "jobs.db")
    events = []
    res = run_canonical_batch(
        [src],
        tmp_path / "out",
        options=PipelineOptions(mode="auto_enhance", work_dir=tmp_path / "w"),
        store=store,
        dedupe_by_hash=True,
        on_progress=lambda e: events.append(e),
    )
    assert res["status"] == "completed" and res["completed"] == 1
    assert len(events) >= 2
    job = res["jobs"][0]
    assert job["virtual_cinematographer"]["matte_provider"] == "none"
    assert job["virtual_cinematographer"]["depth_provider"] == "none"
    assert job["neural_restoration"]["activated"] is False
    assert sha256_file(src) == h0

    # Dedupe skips duplicate hash
    res2 = run_canonical_batch([src], tmp_path / "out", store=store, dedupe_by_hash=True)
    assert res2["skipped_duplicates"] == 1 and res2["completed"] == 0

    # Pre-cancelled event stops cleanly with zero crash
    ev = threading.Event()
    ev.set()
    res3 = run_canonical_batch([src], tmp_path / "out2", store=store, cancel_event=ev)
    assert res3["status"] == "cancelled" and res3["cancelled"] == 1

    # In-flight cancel on single pipeline cleans temp dirs
    ev2 = threading.Event()
    ev2.set()
    rep_c = run_canonical_pipeline(src, tmp_path / "c.mp4", PipelineOptions(mode="auto_enhance", work_dir=tmp_path / "wc"), store=store, cancel_event=ev2)
    assert rep_c["status"] == "cancelled"
    assert not list((tmp_path / "wc").glob("run_*"))


def test_ipc_v2_sidecar_contract():
    cmds = [
        {"id": "p1", "cmd": "ping"},
        {"id": "m1", "cmd": "modes_list"},
        {"id": "e1", "cmd": "export_presets_list"},
        {"id": "c1", "cmd": "capabilities"},
        {"id": "x1", "cmd": "bogus_cmd"},
        {"id": "j1", "cmd": "job_status", "args": {"job_id": "does_not_exist"}},
    ]
    r = subprocess.run(
        [sys.executable, "-m", "cli.main", "sidecar"],
        input="\n".join(json.dumps(c) for c in cmds) + "\n",
        text=True,
        capture_output=True,
        cwd=r"E:\CreatorEngine",
        timeout=30,
        check=True,
    )
    out = [json.loads(ln) for ln in r.stdout.strip().splitlines() if ln.strip()]
    assert len(out) == len(cmds)
    assert out[0]["ok"] is True and out[0]["data"]["schema_version"] == 2
    assert len(out[1]["data"]["modes"]) == 4
    assert len(out[2]["data"]["export_presets"]) >= 5
    assert out[3]["ok"] is True and out[3]["data"]["schema_version"] == 2
    assert out[4]["ok"] is False and out[4]["code"] == "UNKNOWN_CMD"
    assert out[5]["ok"] is False and out[5]["code"] == "NOT_FOUND"
