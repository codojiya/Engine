"""Colour profiles & preset import/export."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_PROFILES_DIR = Path(r"E:\CreatorEngine\data\profiles")


@dataclass
class ColorProfile:
    name: str
    description: str = ""
    enabled_by_default: bool = False
    contrast: float = 0.0
    shadows: float = 0.0
    highlights: float = 0.0
    saturation: float = 0.0
    rolloff: float = 0.0
    film_style: str = "none"
    grain: float = 0.0
    skin_protect: float = 0.7
    reference_stats: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ColorProfile":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


BUILTIN_PROFILES: List[ColorProfile] = [
    ColorProfile(name="natural", description="Subtle neutral balance (off by default)"),
    ColorProfile(
        name="warm_studio",
        description="Warm creator studio tone with skin protection",
        contrast=0.12,
        shadows=0.05,
        highlights=-0.06,
        saturation=0.08,
        rolloff=0.2,
        film_style="warm_film",
        grain=0.05,
    ),
    ColorProfile(
        name="clean_cinema",
        description="Mild filmic contrast with highlight roll-off",
        contrast=0.22,
        shadows=-0.05,
        highlights=-0.12,
        saturation=-0.05,
        rolloff=0.45,
        film_style="cool_cinema",
        grain=0.12,
    ),
    ColorProfile(
        name="crisp_podcast",
        description="Clean punchy talking-head profile",
        contrast=0.15,
        shadows=0.04,
        highlights=-0.04,
        saturation=0.05,
        rolloff=0.15,
        film_style="crisp_neutral",
    ),
]


class ProfileStore:
    def __init__(self, profiles_dir: str | Path = DEFAULT_PROFILES_DIR) -> None:
        self.profiles_dir = Path(profiles_dir)
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        for p in BUILTIN_PROFILES:
            fp = self.profiles_dir / f"{p.name}.json"
            if not fp.exists():
                fp.write_text(json.dumps(p.to_dict(), indent=2), encoding="utf-8")

    def list_profiles(self) -> List[ColorProfile]:
        out: List[ColorProfile] = []
        for fp in sorted(self.profiles_dir.glob("*.json")):
            try:
                out.append(ColorProfile.from_dict(json.loads(fp.read_text(encoding="utf-8"))))
            except Exception:
                continue
        return out

    def get_profile(self, name: str) -> ColorProfile:
        fp = self.profiles_dir / f"{name}.json"
        if not fp.exists():
            raise FileNotFoundError(f"Profile not found: {name}")
        return ColorProfile.from_dict(json.loads(fp.read_text(encoding="utf-8")))

    def save_profile(self, profile: ColorProfile) -> Path:
        if (
            not profile.name
            or not profile.name.strip()
            or profile.name.strip() in (".", "..")
            or any(ch in profile.name for ch in r'\/:*?"<>|')
        ):
            raise ValueError(f"Invalid profile name: {profile.name!r}")
        fp = self.profiles_dir / f"{profile.name}.json"
        fp.write_text(json.dumps(profile.to_dict(), indent=2), encoding="utf-8")
        return fp

    def export_profile(self, name: str, dest_path: str | Path) -> Path:
        profile = self.get_profile(name)
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(profile.to_dict(), indent=2), encoding="utf-8")
        return dest

    def import_profile(self, src_path: str | Path) -> ColorProfile:
        data = json.loads(Path(src_path).read_text(encoding="utf-8"))
        profile = ColorProfile.from_dict(data)
        self.save_profile(profile)
        return profile
