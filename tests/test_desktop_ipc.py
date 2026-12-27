"""Live IPC v2 integration tests for desktop redesign: concurrent cancel, probe_files, preview_clip, diagnostics."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(r"E:\CreatorEngine")
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
SAMPLE_VIDEO = ROOT / "input" / "vid2.mp4"


class _SidecarClient:
    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [str(PYTHON), "-u", "-m", "cli.main", "sidecar"],
            cwd=str(ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.seq = 0
        self.responses: dict[str, dict] = {}
        self.progress: list[dict] = []
        self.cv = threading.Condition()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            with self.cv:
                if msg.get("type") == "progress":
                    self.progress.append(msg)
                else:
                    self.responses[str(msg.get("id"))] = msg
                self.cv.notify_all()

    def send(self, cmd: str, args: dict | None = None) -> str:
        self.seq += 1
        rid = f"t-{self.seq}"
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps({"id": rid, "cmd": cmd, "args": args or {}}) + "\n")
        self.proc.stdin.flush()
        return rid

    def wait(self, rid: str, timeout: float = 60.0) -> dict:
        deadline = time.monotonic() + timeout
        with self.cv:
            while rid not in self.responses:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out waiting for response {rid}")
                self.cv.wait(remaining)
            return self.responses.pop(rid)

    def call(self, cmd: str, args: dict | None = None, timeout: float = 60.0) -> dict:
        return self.wait(self.send(cmd, args), timeout=timeout)

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.terminate()
        self.proc.wait(timeout=5)


def test_sidecar_probe_thumbnail_preview_and_concurrent_cancel() -> None:
    assert SAMPLE_VIDEO.is_file(), f"Expected real sample clip: {SAMPLE_VIDEO}"
    c = _SidecarClient()
    try:
        # 1. Ping & diagnostics
        ping = c.call("ping")
        assert ping["ok"] is True and ping["data"]["schema_version"] == 2

        diag = c.call("diagnostics")
        assert diag["ok"] is True and "capabilities" in diag["data"]

        # 2. probe_files with thumbnail generation
        pr = c.call("probe_files", {"files": [str(SAMPLE_VIDEO)]})
        assert pr["ok"] is True
        assert len(pr["data"]["files"]) == 1
        item = pr["data"]["files"][0]
        assert item["width"] > 0 and item["duration_s"] > 1.0
        assert Path(item["thumbnail_path"]).is_file()

        # 3. Real 2s preview clip using actual creative overrides
        prev = c.call(
            "preview_clip",
            {
                "file": str(SAMPLE_VIDEO),
                "start_s": 1.0,
                "duration_s": 2.0,
                "mode": "auto_enhance",
                "exposure_offset": 0.1,
                "warmth_offset": 0.01,
                "detail_scale": 1.2,
                "denoise_scale": 1.1,
            },
            timeout=90.0,
        )
        assert prev["ok"] is True, f"preview_clip failed: {prev}"
        assert prev["data"]["status"] == "completed"
        assert Path(prev["data"]["source_clip_path"]).is_file()
        assert Path(prev["data"]["enhanced_clip_path"]).is_file()

        # 4. Concurrent cancel mid-render (proves IPC is non-blocking!)
        out_cancel = ROOT / "tmp" / "test_cancel_out.mp4"
        if out_cancel.exists():
            out_cancel.unlink()
        proc_id = c.send(
            "process",
            {
                "file": str(SAMPLE_VIDEO),
                "out": str(out_cancel),
                "mode": "cinematic",  # slower mode so cancel arrives mid-render
            },
        )
        # Wait briefly until progress begins, then ping + cancel concurrently!
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            with c.cv:
                if any(p.get("id") == proc_id and p.get("stage") == "stream_process" for p in c.progress):
                    break
            time.sleep(0.1)

        t0 = time.monotonic()
        mid_ping = c.call("ping", timeout=5.0)
        assert mid_ping["ok"] is True and mid_ping["data"]["busy"] is True
        assert (time.monotonic() - t0) < 2.0, "Ping blocked behind active render!"

        cancel_res = c.call("job_cancel", {}, timeout=5.0)
        assert cancel_res["ok"] is True and cancel_res["data"]["signalled"] is True

        final_proc = c.wait(proc_id, timeout=30.0)
        assert final_proc["ok"] is True
        assert final_proc["data"]["status"] == "cancelled", f"Expected cancelled, got {final_proc}"
    finally:
        c.close()
        out_cancel = ROOT / "tmp" / "test_cancel_out.mp4"
        if out_cancel.exists():
            try:
                out_cancel.unlink()
            except OSError:
                pass
