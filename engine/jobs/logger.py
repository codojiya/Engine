"""Structured JSONL logger per job."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_LOG_DIR = Path(r"E:\CreatorEngine\data\logs")


class JobLogger:
    def __init__(self, job_id: str, log_dir: str | Path = DEFAULT_LOG_DIR) -> None:
        self.job_id = job_id
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / f"{job_id}.jsonl"

    def log(self, level: str, event: str, message: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        entry: Dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "job_id": self.job_id,
            "level": level.upper(),
            "event": event,
            "message": message,
        }
        if extra:
            entry["extra"] = extra
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return entry

    def info(self, event: str, message: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.log("INFO", event, message, extra)

    def warning(self, event: str, message: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.log("WARNING", event, message, extra)

    def error(self, event: str, message: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.log("ERROR", event, message, extra)

    def read_all(self) -> list[Dict[str, Any]]:
        if not self.log_path.exists():
            return []
        return [json.loads(line) for line in self.log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
