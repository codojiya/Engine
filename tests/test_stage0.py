"""Independent QA tests for Stage 0 of Creator Engine."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(r"E:\CreatorEngine")
SYNTH_DIR = ROOT / "work" / "synthetic_clips"
MANIFEST_PATH = SYNTH_DIR / "manifest.sha256.json"
BENCH_RESULTS_PATH = ROOT / "benchmarks" / "stage0_results.json"
ENV_PS1 = ROOT / "scripts" / "env.ps1"

CACHE_VARS = [
    "PIP_CACHE_DIR",
    "npm_config_cache",
    "HF_HOME",
    "TORCH_HOME",
    "CARGO_HOME",
    "CARGO_TARGET_DIR",
    "TEMP",
    "TMP",
]

REQUIRED_DIRS = [
    "engine/media",
    "engine/analysis",
    "engine/planner",
    "engine/tracking",
    "engine/effects",
    "engine/audio",
    "engine/quality",
    "engine/export",
    "engine/models",
    "engine/jobs",
    "cli",
    "desktop",
    "tests",
    "benchmarks",
    "models",
    "data",
    "work",
    "input",
    "output",
    "docs",
    "scripts",
]

REQUIRED_DOCS = [
    "AGENTS.md",
    "docs/BUILD_PROMPT.md",
    "docs/DESIGN_PROMPT.md",
    "docs/DESIGN.md",
    "docs/LICENSES.md",
    "docs/IPC_SCHEMA.md",
    "docs/PROGRESS.md",
]


def _is_under_root(path_str: str | None, root: Path = ROOT) -> bool:
    if not path_str:
        return False
    norm_val = os.path.normcase(os.path.abspath(path_str))
    norm_root = os.path.normcase(os.path.abspath(str(root)))
    return norm_val == norm_root or norm_val.startswith(norm_root + os.sep)


class TestStage0LayoutAndDocs:
    @pytest.mark.parametrize("rel_dir", REQUIRED_DIRS)
    def test_required_directory_exists(self, rel_dir: str) -> None:
        target = ROOT / rel_dir
        assert target.is_dir(), f"Missing required directory: {target}"

    @pytest.mark.parametrize("rel_doc", REQUIRED_DOCS)
    def test_required_doc_exists_and_nonempty(self, rel_doc: str) -> None:
        target = ROOT / rel_doc
        assert target.is_file(), f"Missing required doc: {target}"
        assert target.stat().st_size > 0, f"Required doc is empty: {target}"


class TestStage0EnvScript:
    def test_env_ps1_redirects_caches_and_preserves_rustup(self) -> None:
        assert ENV_PS1.is_file(), f"Missing env script: {ENV_PS1}"

        # Run in a clean PowerShell process with a known RUSTUP_HOME sentinel to confirm
        # env.ps1 does not clobber or break an existing RUSTUP_HOME.
        ps_cmd = (
            "$ErrorActionPreference = 'Stop'; "
            "$env:RUSTUP_HOME_BEFORE = $env:RUSTUP_HOME; "
            f". '{ENV_PS1}'; "
            "$out = @{ "
            "  vars = @{ "
            "    PIP_CACHE_DIR = $env:PIP_CACHE_DIR; "
            "    npm_config_cache = $env:npm_config_cache; "
            "    HF_HOME = $env:HF_HOME; "
            "    TORCH_HOME = $env:TORCH_HOME; "
            "    CARGO_HOME = $env:CARGO_HOME; "
            "    CARGO_TARGET_DIR = $env:CARGO_TARGET_DIR; "
            "    TEMP = $env:TEMP; "
            "    TMP = $env:TMP; "
            "    RUSTUP_HOME = $env:RUSTUP_HOME; "
            "    RUSTUP_HOME_BEFORE = $env:RUSTUP_HOME_BEFORE; "
            "    CREATOR_ENGINE_ROOT = $env:CREATOR_ENGINE_ROOT; "
            "  } "
            "}; "
            "$out | ConvertTo-Json -Compress -Depth 4"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert proc.returncode == 0, f"env.ps1 failed ({proc.returncode}): {proc.stderr}"
        data = json.loads(proc.stdout.strip())
        env_vars = data["vars"]

        for var in CACHE_VARS:
            val = env_vars.get(var)
            assert val, f"{var} was not set by env.ps1"
            assert _is_under_root(val), f"{var}={val!r} is not under {ROOT}"
            assert Path(val).is_dir(), f"{var}={val!r} directory does not exist after dot-sourcing env.ps1"

        # If RUSTUP_HOME was already set before sourcing env.ps1, it must be unchanged.
        before = env_vars.get("RUSTUP_HOME_BEFORE")
        after = env_vars.get("RUSTUP_HOME")
        if before:
            assert after == before, f"env.ps1 altered RUSTUP_HOME from {before!r} to {after!r}"
        elif after:
            assert Path(after).exists(), f"env.ps1 set RUSTUP_HOME to non-existent path: {after!r}"

    def test_env_ps1_does_not_override_explicit_rustup_home(self, tmp_path: Path) -> None:
        sentinel = str(tmp_path / "rustup_sentinel")
        env = os.environ.copy()
        env["RUSTUP_HOME"] = sentinel
        ps_cmd = f". '{ENV_PS1}'; Write-Output $env:RUSTUP_HOME"
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            env=env,
            timeout=20,
            check=False,
        )
        assert proc.returncode == 0, f"env.ps1 failed: {proc.stderr}"
        assert proc.stdout.strip() == sentinel


class TestStage0EnvCheck:
    def test_run_env_check_schema_and_values(self) -> None:
        from engine.env_check import run_env_check

        report = run_env_check(str(ROOT))
        expected_top_keys = {
            "os",
            "python",
            "cpu",
            "ram",
            "disk_e",
            "project_size_mb",
            "gpu",
            "ffmpeg",
            "packages",
            "caches",
        }
        assert expected_top_keys.issubset(report.keys()), f"Missing keys: {expected_top_keys - set(report.keys())}"

        # Python 3.13.x
        py_ver = report["python"]["version"]
        assert py_ver.startswith("3.13."), f"Expected Python 3.13.x, got {py_ver!r}"
        assert _is_under_root(report["python"]["executable"]), (
            f"Python executable not in project root: {report['python']['executable']}"
        )

        # GPU
        gpu = report["gpu"]
        assert gpu["available"] is True, f"GPU reported unavailable: {gpu}"
        assert isinstance(gpu["gpus"], list) and len(gpu["gpus"]) >= 1
        for g in gpu["gpus"]:
            assert g["name"]
            assert isinstance(g["vram_total_mb"], int) and g["vram_total_mb"] > 0
            assert isinstance(g["vram_free_mb"], int) and g["vram_free_mb"] >= 0
            assert g["driver_version"]

        # FFmpeg
        ff = report["ffmpeg"]
        assert ff["available"] is True, f"FFmpeg unavailable: {ff}"
        assert ff["ffmpeg"] and ff["ffprobe"]
        assert "h264_nvenc" in ff["encoders"]
        assert "hevc_nvenc" in ff["encoders"]
        assert "libx264" in ff["encoders"]

        # Caches all on project root
        caches = report["caches"]
        assert caches["all_on_project_root"] is True, f"Caches not all on E:\\CreatorEngine: {caches}"
        for var in CACHE_VARS:
            assert var in caches["vars"], f"Missing cache var in report: {var}"
            assert caches["vars"][var]["on_project_root"] is True, f"{var} not on project root: {caches['vars'][var]}"

        # Project size cap
        size_mb = report["project_size_mb"]
        assert isinstance(size_mb, (int, float))
        assert 0 < size_mb < 15000, f"Unexpected project_size_mb={size_mb} (expected < 15000)"

        # Core packages installed
        pkgs = report["packages"]
        for pkg in ("numpy", "cv2", "psutil", "pytest"):
            assert pkgs.get(pkg) not in (None, "not_installed"), f"Package {pkg} not installed: {pkgs}"

    def test_check_caches_detects_off_root_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from engine.env_check import check_caches

        monkeypatch.setenv("PIP_CACHE_DIR", r"C:\outside_creator_engine\pip")
        res = check_caches(str(ROOT))
        assert res["all_on_project_root"] is False
        assert res["vars"]["PIP_CACHE_DIR"]["on_project_root"] is False

    def test_check_caches_rejects_sibling_prefix_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from engine.env_check import check_caches

        monkeypatch.setenv("PIP_CACHE_DIR", r"E:\CreatorEngine_other\pip")
        res = check_caches(str(ROOT))
        assert res["all_on_project_root"] is False, (
            f"Prefix collision bug: {res['vars']['PIP_CACHE_DIR']} falsely matched {ROOT}"
        )


class TestStage0SyntheticClipsAndHashes:
    def test_synthetic_clips_exist_and_manifest_verifies(self) -> None:
        from engine.media.hashes import verify_manifest

        assert SYNTH_DIR.is_dir(), f"Missing synthetic clips dir: {SYNTH_DIR}"
        assert MANIFEST_PATH.is_file(), f"Missing manifest: {MANIFEST_PATH}"

        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        assert len(data) >= 5, f"Expected at least 5 synthetic clips in manifest, got {len(data)}"
        for file_str, meta in data.items():
            fp = Path(file_str)
            assert fp.is_file(), f"Clip listed in manifest does not exist: {fp}"
            assert fp.stat().st_size == meta["size_bytes"], f"Size mismatch for {fp}"
            assert len(meta["sha256"]) == 64

        result = verify_manifest(MANIFEST_PATH)
        assert result["ok"] is True, f"Manifest verification failed: {result}"
        assert result["checked"] == len(data)
        assert result["mismatches"] == []

    def test_verify_manifest_detects_tampered_copy(self, tmp_path: Path) -> None:
        from engine.media.hashes import build_manifest, save_manifest, verify_manifest

        sample_file = tmp_path / "sample.bin"
        sample_file.write_bytes(b"original-video-bytes-1234567890")
        manifest_file = tmp_path / "manifest.json"
        save_manifest(build_manifest([sample_file]), manifest_file)

        # Clean verification passes
        clean = verify_manifest(manifest_file)
        assert clean["ok"] is True
        assert clean["checked"] == 1
        assert clean["mismatches"] == []

        # Tamper with the copy in tmp_path only (never touch originals)
        sample_file.write_bytes(b"tampered-video-bytes-1234567890")
        tampered = verify_manifest(manifest_file)
        assert tampered["ok"] is False
        assert tampered["checked"] == 1
        assert len(tampered["mismatches"]) == 1
        assert tampered["mismatches"][0]["reason"] == "hash_mismatch"
        assert tampered["mismatches"][0]["expected"] != tampered["mismatches"][0]["actual"]

    def test_verify_manifest_detects_missing_file(self, tmp_path: Path) -> None:
        from engine.media.hashes import build_manifest, save_manifest, verify_manifest

        sample_file = tmp_path / "gone.bin"
        sample_file.write_bytes(b"temporary-content")
        manifest_file = tmp_path / "manifest.json"
        save_manifest(build_manifest([sample_file]), manifest_file)
        sample_file.unlink()

        missing = verify_manifest(manifest_file)
        assert missing["ok"] is False
        assert missing["checked"] == 1
        assert len(missing["mismatches"]) == 1
        assert missing["mismatches"][0]["reason"] == "missing"

    def test_real_clip_copy_tamper_detection_leaves_original_intact(self, tmp_path: Path) -> None:
        from engine.media.hashes import build_manifest, save_manifest, verify_manifest

        orig = SYNTH_DIR / "synth_lowlight_noisy_360p.mp4"
        assert orig.is_file(), f"Missing original clip: {orig}"

        orig_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        orig_expected_sha = orig_manifest[str(orig.resolve())]["sha256"]

        copy = tmp_path / orig.name
        shutil.copy2(orig, copy)
        copy_manifest = tmp_path / "copy_manifest.json"
        save_manifest(build_manifest([copy]), copy_manifest)

        # Flip one byte in the copy only
        raw = bytearray(copy.read_bytes())
        raw[len(raw) // 2] ^= 0xFF
        copy.write_bytes(bytes(raw))

        res = verify_manifest(copy_manifest)
        assert res["ok"] is False
        assert res["mismatches"][0]["reason"] == "hash_mismatch"

        # Original clip and manifest remain completely intact
        orig_check = verify_manifest(MANIFEST_PATH)
        assert orig_check["ok"] is True
        assert json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))[str(orig.resolve())]["sha256"] == orig_expected_sha


class TestStage0BenchmarkResults:
    def test_benchmark_json_has_expected_real_results(self) -> None:
        assert BENCH_RESULTS_PATH.is_file(), f"Missing benchmark results: {BENCH_RESULTS_PATH}"
        payload = json.loads(BENCH_RESULTS_PATH.read_text(encoding="utf-8"))
        assert payload.get("stage") == 0
        cases = {c["name"]: c for c in payload.get("cases", [])}

        expected_ok = [
            "decode_h264_cpu_null",
            "decode_h264_cuvid_null",
            "transcode_h264_to_h264_nvenc",
            "transcode_hevc_to_hevc_nvenc",
            "transcode_h264_to_libx264",
        ]
        for name in expected_ok:
            assert name in cases, f"Missing benchmark case: {name}"
            c = cases[name]
            assert c["ok"] is True, f"Expected ok=True for {name}, got {c}"
            assert c["returncode"] == 0
            assert isinstance(c["elapsed_s"], (int, float)) and c["elapsed_s"] > 0
            assert isinstance(c["approx_fps"], (int, float)) and c["approx_fps"] > 0
            assert isinstance(c["peak_vram_mb"], (int, float)) and c["peak_vram_mb"] > 0

        av1_name = "probe_av1_nvenc_expected_unsupported"
        assert av1_name in cases, f"Missing benchmark case: {av1_name}"
        av1 = cases[av1_name]
        assert av1["ok"] is False, f"Expected av1_nvenc failure on RTX 3050, got {av1}"
        assert av1["returncode"] != 0
        assert av1["approx_fps"] is None
        assert "av1_nvenc" in av1.get("stderr_tail", "").lower()
