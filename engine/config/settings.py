"""Persistent settings stored locally on E: (no cloud sync, no telemetry)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

from engine.export.presets import EXPORT_PRESETS
from engine.pipeline.modes import MODE_NAMES

DEFAULT_SETTINGS_PATH = Path(r"E:\CreatorEngine\data\settings.json")


@dataclass
class EngineSettings:
    mode: str = "auto_enhance"
    backend: str = "auto"
    export_preset: str = "default_h264"
    output_dir: str = r"E:\CreatorEngine\output"
    encoder: str = "h264_nvenc"
    nvenc_cq: int = 18
    enable_audio_cleanup: bool = True
    neural_mode: str = "off"
    pad_on_tight_reframe: bool = False  # Blurred-background vertical padding OFF by default!
    framing_preset: str = "chest_up"
    lock_mode: str = "cinematic_follow"
    dedupe_batch_by_hash: bool = False

    def validate(self) -> "EngineSettings":
        if self.mode not in MODE_NAMES:
            raise ValueError(f"Invalid mode {self.mode!r}; valid: {MODE_NAMES}")
        if self.backend not in ("auto", "native_cpp", "cpu_python"):
            raise ValueError(f"Invalid backend {self.backend!r}")
        if self.export_preset not in EXPORT_PRESETS:
            raise ValueError(f"Invalid export_preset {self.export_preset!r}; valid: {sorted(EXPORT_PRESETS.keys())}")
        if self.neural_mode not in ("off", "auto", "dncnn", "scunet"):
            raise ValueError(f"Invalid neural_mode {self.neural_mode!r}")
        if self.framing_preset not in ("medium_close_up", "chest_up", "full_body"):
            raise ValueError(f"Invalid framing_preset {self.framing_preset!r}")
        if self.lock_mode not in ("face_lock", "body_lock", "cinematic_follow"):
            raise ValueError(f"Invalid lock_mode {self.lock_mode!r}")
        self.nvenc_cq = max(10, min(35, int(self.nvenc_cq)))
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_settings(path: str | Path = DEFAULT_SETTINGS_PATH) -> EngineSettings:
    fp = Path(path)
    if not fp.exists():
        return EngineSettings()
    raw = json.loads(fp.read_text(encoding="utf-8"))
    allowed = {k: v for k, v in raw.items() if k in EngineSettings.__dataclass_fields__}
    return EngineSettings(**allowed).validate()


def save_settings(settings: EngineSettings, path: str | Path = DEFAULT_SETTINGS_PATH) -> Path:
    settings.validate()
    fp = Path(path)
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(json.dumps(settings.to_dict(), indent=2), encoding="utf-8")
    return fp


def update_settings(patch: Dict[str, Any], path: str | Path = DEFAULT_SETTINGS_PATH) -> EngineSettings:
    cur = load_settings(path).to_dict()
    for k, v in patch.items():
        if k not in EngineSettings.__dataclass_fields__:
            raise ValueError(f"Unknown setting key: {k!r}")
        cur[k] = v
    updated = EngineSettings(**cur).validate()
    save_settings(updated, path)
    return updated


def reset_settings(path: str | Path = DEFAULT_SETTINGS_PATH) -> EngineSettings:
    defaults = EngineSettings()
    save_settings(defaults, path)
    return defaults
