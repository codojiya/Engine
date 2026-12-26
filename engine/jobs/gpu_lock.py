"""Single-GPU-job-at-a-time mutex lock (file-based, cross-process safe)."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import psutil

DEFAULT_LOCK_PATH = Path(r"E:\CreatorEngine\work\gpu.lock")


def _is_stale_lock(lp: Path) -> bool:
    try:
        raw = lp.read_text(encoding="ascii").strip()
        if not raw:
            return False
        pid = int(raw)
        return not psutil.pid_exists(pid)
    except Exception:
        return False


@contextmanager
def gpu_lock(lock_path: str | Path = DEFAULT_LOCK_PATH, timeout_s: float = 300.0) -> Iterator[None]:
    lp = Path(lock_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_s
    fd = None
    while True:
        try:
            fd = os.open(str(lp), os.O_CREAT | os.O_EXCL | os.O_RDWR)
            os.write(fd, str(os.getpid()).encode("ascii"))
            break
        except FileExistsError:
            if _is_stale_lock(lp):
                try:
                    lp.unlink(missing_ok=True)
                    continue
                except OSError:
                    pass
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for GPU lock: {lp}")
            time.sleep(0.05)
    try:
        yield
    finally:
        if fd is not None:
            os.close(fd)
        try:
            lp.unlink(missing_ok=True)
        except OSError:
            pass
