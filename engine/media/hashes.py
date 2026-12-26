"""Source-file SHA-256 hashing and immutability verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_manifest(paths: Iterable[str | Path]) -> Dict[str, dict]:
    manifest: Dict[str, dict] = {}
    for p in paths:
        fp = Path(p)
        if fp.is_file():
            manifest[str(fp.resolve())] = {
                "sha256": sha256_file(fp),
                "size_bytes": fp.stat().st_size,
            }
    return manifest


def save_manifest(manifest: Dict[str, dict], out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


def verify_manifest(manifest_path: str | Path) -> Dict[str, dict]:
    """Compare files on disk against a saved manifest.

    Returns dict with keys: ok (bool), checked (int), mismatches (list).
    """
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    mismatches = []
    for file_str, meta in data.items():
        fp = Path(file_str)
        if not fp.exists():
            mismatches.append({"file": file_str, "reason": "missing"})
            continue
        actual = sha256_file(fp)
        if actual != meta["sha256"]:
            mismatches.append(
                {
                    "file": file_str,
                    "reason": "hash_mismatch",
                    "expected": meta["sha256"],
                    "actual": actual,
                }
            )
    return {
        "ok": len(mismatches) == 0,
        "checked": len(data),
        "mismatches": mismatches,
    }
