"""Independent QA tests for Stage 6: Desktop app (Tauri 2 + React + TypeScript + Vite)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

ROOT = Path(r"E:\CreatorEngine")
DESKTOP = ROOT / "desktop"
SRC = DESKTOP / "src"
DIST = DESKTOP / "dist"
TAURI = DESKTOP / "src-tauri"

REQUIRED_TOKENS = [
    "--color-brand",
    "--color-cream",
    "--color-canvas",
    "--color-ink",
    "--color-hairline",
    "--color-preview-bg",
    "--color-danger",
    "--color-focus",
    "--font-sans",
    "--font-mono",
]

REQUIRED_SCREENS = ["Library", "Review", "Profiles", "Queue", "Settings"]

HEX_COLOR_RE = re.compile(r"#[0-9a-fA-F]{3,8}\b")


def dir_size_mb(path: Path) -> float:
    total_bytes = 0
    for dirpath, _dirnames, filenames in os.walk(path):
        for fname in filenames:
            fpath = os.path.join(dirpath, fname)
            try:
                if not os.path.islink(fpath):
                    total_bytes += os.path.getsize(fpath)
            except OSError:
                continue
    return total_bytes / (1024 * 1024)


def test_tokens_css_exists_and_defines_required_tokens() -> None:
    tokens_path = SRC / "styles" / "tokens.css"
    assert tokens_path.is_file(), f"Missing token file: {tokens_path}"
    content = tokens_path.read_text(encoding="utf-8")

    missing = [tok for tok in REQUIRED_TOKENS if not re.search(rf"{re.escape(tok)}\s*:", content)]
    assert not missing, f"Missing required design tokens in tokens.css: {missing}"


def test_no_hardcoded_hex_colors_in_ts_tsx() -> None:
    source_files = sorted(list(SRC.rglob("*.ts")) + list(SRC.rglob("*.tsx")))
    assert source_files, f"No .ts/.tsx files found under {SRC}"

    violations: list[str] = []
    for path in source_files:
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for match in HEX_COLOR_RE.finditer(line):
                violations.append(f"{path.relative_to(ROOT)}:{lineno}: {match.group(0)}")

    assert not violations, "Hard-coded hex colours found in TS/TSX components:\n" + "\n".join(violations)


def test_no_cloudflare_branding_in_desktop_src_and_index() -> None:
    files_to_check = [DESKTOP / "index.html"]
    files_to_check.extend(sorted(p for p in SRC.rglob("*") if p.is_file()))

    violations: list[str] = []
    for path in files_to_check:
        assert path.is_file(), f"Expected file missing: {path}"
        text = path.read_text(encoding="utf-8", errors="replace")
        if "cloudflare" in text.lower():
            for lineno, line in enumerate(text.splitlines(), start=1):
                if "cloudflare" in line.lower():
                    violations.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")

    assert not violations, "Cloudflare branding references found:\n" + "\n".join(violations)


def test_all_five_screens_exist_in_app_tsx() -> None:
    app_path = SRC / "App.tsx"
    assert app_path.is_file(), f"Missing App.tsx at {app_path}"
    content = app_path.read_text(encoding="utf-8")

    missing_labels = [name for name in REQUIRED_SCREENS if name not in content]
    assert not missing_labels, f"Missing screen references in App.tsx: {missing_labels}"

    missing_components = [
        f"{name}Screen" for name in REQUIRED_SCREENS if f"function {name}Screen" not in content
    ]
    assert not missing_components, f"Missing screen component definitions in App.tsx: {missing_components}"


def test_reduced_motion_and_focus_visible_support() -> None:
    globals_css = SRC / "styles" / "globals.css"
    app_tsx = SRC / "App.tsx"
    assert globals_css.is_file(), f"Missing globals.css at {globals_css}"
    assert app_tsx.is_file(), f"Missing App.tsx at {app_tsx}"

    css_text = globals_css.read_text(encoding="utf-8")
    app_text = app_tsx.read_text(encoding="utf-8")

    assert "prefers-reduced-motion" in css_text, "Missing prefers-reduced-motion media query in globals.css"
    assert ":focus-visible" in css_text, "Missing :focus-visible focus ring rule in globals.css"
    assert re.search(r'<MotionConfig\s+reducedMotion="user"', app_text), (
        'Missing <MotionConfig reducedMotion="user"> in App.tsx'
    )


def test_dist_build_artifacts_exist() -> None:
    index_html = DIST / "index.html"
    assert index_html.is_file(), f"Missing built index.html: {index_html}"
    assert index_html.stat().st_size > 0, f"Built index.html is empty: {index_html}"

    js_assets = [p for p in DIST.rglob("*.js") if p.is_file() and p.stat().st_size > 0]
    css_assets = [p for p in DIST.rglob("*.css") if p.is_file() and p.stat().st_size > 0]
    assert js_assets, f"No non-empty JS build assets found in {DIST}"
    assert css_assets, f"No non-empty CSS build assets found in {DIST}"


def test_tauri_project_files_and_engine_request_command() -> None:
    cargo_toml = TAURI / "Cargo.toml"
    tauri_conf = TAURI / "tauri.conf.json"
    build_rs = TAURI / "build.rs"
    main_rs = TAURI / "src" / "main.rs"
    lib_rs = TAURI / "src" / "lib.rs"

    for path in (cargo_toml, tauri_conf, build_rs, main_rs, lib_rs):
        assert path.is_file(), f"Missing Tauri file: {path}"
        assert path.stat().st_size > 0, f"Tauri file is empty: {path}"

    conf_data = json.loads(tauri_conf.read_text(encoding="utf-8"))
    assert isinstance(conf_data, dict), "tauri.conf.json must parse to a JSON object"
    assert conf_data.get("productName") == "Creator Engine", (
        f"Unexpected productName in tauri.conf.json: {conf_data.get('productName')!r}"
    )

    lib_text = lib_rs.read_text(encoding="utf-8")
    assert "fn engine_request" in lib_text, "src/lib.rs does not define fn engine_request"
    assert re.search(r"generate_handler!\[[^\]]*\bengine_request\b", lib_text), (
        "src/lib.rs does not register engine_request in tauri::generate_handler!"
    )


def test_project_size_under_limit() -> None:
    size_mb = dir_size_mb(ROOT)
    assert size_mb < 15000, f"E:\\CreatorEngine size {size_mb:.1f} MB exceeds 15000 MB limit"
