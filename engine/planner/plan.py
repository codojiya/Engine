"""Per-job enhancement plan JSON schema & canonical render order."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

# Exact render order specified in docs/BUILD_PROMPT.md
RENDER_ORDER: List[str] = [
    "color_space",
    "lens_fringing",
    "compression_noise",
    "motion_deblur",
    "stabilise_crop",
    "exposure_wb_highlights",
    "lighting_depth",
    "creator_grade",
    "upscale_face_detail",
    "sharpen",
    "grain",
    "encode",
]


@dataclass
class EffectSpec:
    name: str
    stage: str
    enabled: bool = False  # Visual effects are OFF by default
    strength: float = 0.0
    reason: str = ""
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EnhancementPlan:
    version: int = 1
    source_path: str = ""
    source_sha256: str = ""
    profile: str = "passthrough"
    render_order: List[str] = field(default_factory=lambda: list(RENDER_ORDER))
    effects: List[EffectSpec] = field(default_factory=list)
    audio_effects: List[EffectSpec] = field(default_factory=list)
    export_preset: str = "default_h264"
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json(), encoding="utf-8")
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EnhancementPlan":
        return cls(
            version=int(data.get("version", 1)),
            source_path=str(data.get("source_path", "")),
            source_sha256=str(data.get("source_sha256", "")),
            profile=str(data.get("profile", "passthrough")),
            render_order=list(data.get("render_order", RENDER_ORDER)),
            effects=[EffectSpec(**e) for e in data.get("effects", [])],
            audio_effects=[EffectSpec(**e) for e in data.get("audio_effects", [])],
            export_preset=str(data.get("export_preset", "default_h264")),
            notes=list(data.get("notes", [])),
        )

    @classmethod
    def load(cls, path: str | Path) -> "EnhancementPlan":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
