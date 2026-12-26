# Project-scoped environment variables for Creator Engine.
# Dot-source in PowerShell:  . E:\CreatorEngine\scripts\env.ps1
# Does NOT modify global Windows environment variables.

$script:CREATOR_ENGINE_ROOT = "E:\CreatorEngine"
$env:CREATOR_ENGINE_ROOT = $script:CREATOR_ENGINE_ROOT

# Project caches and temp directories (all on E:)
$env:PIP_CACHE_DIR = "$script:CREATOR_ENGINE_ROOT\cache\pip"
$env:npm_config_cache = "$script:CREATOR_ENGINE_ROOT\cache\npm"
$env:HF_HOME = "$script:CREATOR_ENGINE_ROOT\cache\hf"
$env:TORCH_HOME = "$script:CREATOR_ENGINE_ROOT\cache\torch"
$env:CARGO_HOME = "$script:CREATOR_ENGINE_ROOT\cache\cargo"
$env:CARGO_TARGET_DIR = "$script:CREATOR_ENGINE_ROOT\work\cargo-target"
$env:TEMP = "$script:CREATOR_ENGINE_ROOT\tmp"
$env:TMP = "$script:CREATOR_ENGINE_ROOT\tmp"

# Reuse existing Rustup toolchain read-only (do NOT override RUSTUP_HOME if already present on C:)
if (-not $env:RUSTUP_HOME) {
    $defaultRustup = Join-Path $env:USERPROFILE ".rustup"
    if (Test-Path $defaultRustup) {
        $env:RUSTUP_HOME = $defaultRustup
    }
}

# Ensure directories exist
@(
    $env:PIP_CACHE_DIR,
    $env:npm_config_cache,
    $env:HF_HOME,
    $env:TORCH_HOME,
    $env:CARGO_HOME,
    $env:CARGO_TARGET_DIR,
    $env:TEMP
) | ForEach-Object {
    if (-not (Test-Path $_)) {
        New-Item -ItemType Directory -Path $_ -Force | Out-Null
    }
}

# Prefer project venv on PATH for this session
$venvScripts = "$script:CREATOR_ENGINE_ROOT\.venv\Scripts"
if ((Test-Path $venvScripts) -and ($env:PATH -notlike "$venvScripts*")) {
    $env:PATH = "$venvScripts;$env:PATH"
}
