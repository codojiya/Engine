"""SQLite job store with job status, plans, segments, and resume support."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = Path(r"E:\CreatorEngine\data\creator_engine.db")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    source_path TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL,
                    output_path TEXT,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL DEFAULT 'queued',
                    progress REAL NOT NULL DEFAULT 0.0,
                    plan_json TEXT,
                    error_message TEXT,
                    flagged INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS segments (
                    job_id TEXT NOT NULL,
                    segment_index INTEGER NOT NULL,
                    start_s REAL NOT NULL,
                    end_s REAL NOT NULL,
                    status TEXT NOT NULL,
                    output_path TEXT,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (job_id, segment_index),
                    FOREIGN KEY (job_id) REFERENCES jobs(id)
                );
                """
            )

    def create_job(
        self,
        source_path: str,
        source_sha256: str,
        output_path: Optional[str] = None,
        plan: Optional[Dict[str, Any]] = None,
        job_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        jid = job_id or uuid.uuid4().hex[:12]
        ts = _now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (id, source_path, source_sha256, output_path, status, stage, progress, plan_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'pending', 'queued', 0.0, ?, ?, ?)
                """,
                (jid, source_path, source_sha256, output_path, json.dumps(plan) if plan else None, ts, ts),
            )
        return self.get_job(jid)  # type: ignore[return-value]

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["plan"] = json.loads(d["plan_json"]) if d.get("plan_json") else None
        d["flagged"] = bool(d.get("flagged"))
        return d

    def list_jobs(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if status:
                rows = conn.execute("SELECT * FROM jobs WHERE status = ? ORDER BY created_at DESC", (status,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC").fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["plan"] = json.loads(d["plan_json"]) if d.get("plan_json") else None
            d["flagged"] = bool(d.get("flagged"))
            out.append(d)
        return out

    def update_job(
        self,
        job_id: str,
        *,
        status: Optional[str] = None,
        stage: Optional[str] = None,
        progress: Optional[float] = None,
        output_path: Optional[str] = None,
        plan: Optional[Dict[str, Any]] = None,
        error_message: Optional[str] = None,
        flagged: Optional[bool] = None,
    ) -> Optional[Dict[str, Any]]:
        fields: List[str] = []
        params: List[Any] = []
        if status is not None:
            fields.append("status = ?")
            params.append(status)
        if stage is not None:
            fields.append("stage = ?")
            params.append(stage)
        if progress is not None:
            fields.append("progress = ?")
            params.append(float(progress))
        if output_path is not None:
            fields.append("output_path = ?")
            params.append(output_path)
        if plan is not None:
            fields.append("plan_json = ?")
            params.append(json.dumps(plan))
        if error_message is not None:
            fields.append("error_message = ?")
            params.append(error_message)
        if flagged is not None:
            fields.append("flagged = ?")
            params.append(1 if flagged else 0)
        if not fields:
            return self.get_job(job_id)
        fields.append("updated_at = ?")
        params.append(_now())
        params.append(job_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE id = ?", params)
        return self.get_job(job_id)

    def upsert_segment(
        self,
        job_id: str,
        segment_index: int,
        start_s: float,
        end_s: float,
        status: str,
        output_path: Optional[str] = None,
        attempts: int = 1,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO segments (job_id, segment_index, start_s, end_s, status, output_path, attempts)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id, segment_index) DO UPDATE SET
                    status=excluded.status,
                    output_path=excluded.output_path,
                    attempts=excluded.attempts
                """,
                (job_id, segment_index, start_s, end_s, status, output_path, attempts),
            )

    def list_segments(self, job_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM segments WHERE job_id = ? ORDER BY segment_index ASC",
                (job_id,),
            ).fetchall()
        return [dict(r) for r in rows]
