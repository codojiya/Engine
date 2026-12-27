"""QA tests for Creator Engine Desktop (Tauri 2 + React + TypeScript + Vite)."""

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

REQUIRED_COMPONENTS = [
    "LibraryPanel.tsx",
    "PreviewWorkspace.tsx",
    "InspectorPanel.tsx",
    "QueueView.tsx",
    "SettingsView.tsx",
]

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


def test_tokens_css_exists_and_defines_light_and_dark_themes() -> None:
    tokens_path = SRC / "styles" / "tokens.css"
    assert tokens_path.is_file(), f"Missing token file: {tokens_path}"
    content = tokens_path.read_text(encoding="utf-8")

    missing = [tok for tok in REQUIRED_TOKENS if not re.search(rf"{re.escape(tok)}\s*:", content)]
    assert not missing, f"Missing required design tokens in tokens.css: {missing}"
    assert '[data-theme="dark"]' in content, "Missing dark theme token definitions"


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


def test_desktop_workspace_components_and_real_video_playback() -> None:
    comp_dir = SRC / "components"
    for fname in REQUIRED_COMPONENTS:
        fpath = comp_dir / fname
        assert fpath.is_file(), f"Missing workspace component: {fpath}"
        assert fpath.stat().st_size > 200, f"Component file too small: {fpath}"

    preview_text = (comp_dir / "PreviewWorkspace.tsx").read_text(encoding="utf-8")
    assert "<video" in preview_text, "PreviewWorkspace must use real <video> playback elements"
    for mode in ("original", "enhanced", "split", "side_by_side"):
        assert mode in preview_text, f"PreviewWorkspace missing view mode: {mode}"


def test_store_separates_listener_readiness_from_connectivity() -> None:
    store_text = (SRC / "store" / "useAppStore.ts").read_text(encoding="utf-8")
    assert "listenerReady" in store_text, "Store must track listenerReady separately from connected"
    assert "listenerWarning" in store_text, "Store must track listenerWarning separately"
    # Verify listenerReady is only set to true inside try block AFTER await listenProgress
    idx_listen = store_text.index("await listenProgress")
    idx_ready = store_text.index("listenerReady: true")
    assert idx_ready > idx_listen, "listenerReady must only be marked true after listenProgress succeeds"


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


def test_tauri_capabilities_and_acl_minimal() -> None:
    cap_path = TAURI / "capabilities" / "default.json"
    assert cap_path.is_file(), f"Missing Tauri v2 capability file: {cap_path}"
    data = json.loads(cap_path.read_text(encoding="utf-8"))
    assert data.get("windows") == ["main"], "Capabilities should apply only to the main window"
    perms = set(data.get("permissions", []))
    for req in (
        "core:default",
        "core:event:allow-listen",
        "core:event:allow-unlisten",
        "core:window:allow-set-fullscreen",
        "dialog:allow-open",
    ):
        assert req in perms, f"Missing required minimal capability permission: {req}"
    assert not any("allow-all" in p or p == "*" for p in perms), "Overly broad permissions forbidden"


def test_dist_build_artifacts_exist() -> None:
    index_html = DIST / "index.html"
    assert index_html.is_file(), f"Missing built index.html: {index_html}"
    assert index_html.stat().st_size > 0, f"Built index.html is empty: {index_html}"

    js_assets = [p for p in DIST.rglob("*.js") if p.is_file() and p.stat().st_size > 0]
    css_assets = [p for p in DIST.rglob("*.css") if p.is_file() and p.stat().st_size > 0]
    assert js_assets, f"No non-empty JS build assets found in {DIST}"
    assert css_assets, f"No non-empty CSS build assets found in {DIST}"


def test_tauri_project_files_and_nonblocking_ipc() -> None:
    lib_rs = TAURI / "src" / "lib.rs"
    media_rs = TAURI / "src" / "media_server.rs"
    tauri_conf = TAURI / "tauri.conf.json"

    for path in (lib_rs, media_rs, tauri_conf):
        assert path.is_file() and path.stat().st_size > 0, f"Missing Tauri file: {path}"

    conf_data = json.loads(tauri_conf.read_text(encoding="utf-8"))
    assert conf_data.get("productName") == "Creator Engine"

    lib_text = lib_rs.read_text(encoding="utf-8")
    assert "async fn engine_request" in lib_text, "engine_request must be async/non-blocking"
    assert r"E:\CreatorEngine" not in lib_text, "lib.rs must not hardcode development path E:\\CreatorEngine"
    for cmd in ("engine_request", "get_runtime_status", "register_media_file", "open_in_system", "reveal_in_explorer"):
        assert re.search(rf"generate_handler!\[[^\]]*\b{cmd}\b", lib_text), f"Command not registered: {cmd}"


def test_project_size_under_limit() -> None:
    size_mb = dir_size_mb(ROOT)
    assert size_mb < 15000, f"E:\\CreatorEngine size {size_mb:.1f} MB exceeds 15000 MB limit"
