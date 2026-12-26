"""Single-GPU-job-at-a-time mutex lock (file-based, cross-process safe)."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

DEFAULT_LOCK_PATH = Path(r"E:\CreatorEngine\work\gpu.lock")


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
