# Creator Engine — Production Build & Packaging Script
# Compiles the React/TypeScript frontend and builds Windows NSIS (.exe) & MSI installers.
# All controllable caches, node_modules, and Cargo build artifacts live on E:\CreatorEngine.

$ErrorActionPreference = "Stop"
. E:\CreatorEngine\scripts\env.ps1

Write-Host "1/3 Running desktop & IPC QA tests..."
E:\CreatorEngine\.venv\Scripts\python.exe -m pytest E:\CreatorEngine\tests\test_stage6.py E:\CreatorEngine\tests\test_desktop_ipc.py -v

Write-Host "2/3 Building React/TypeScript frontend..."
Push-Location E:\CreatorEngine\desktop
try {
    npm run build
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

Write-Host "3/3 Building Tauri Windows installers (NSIS + MSI)..."
# Use GNU toolchain if MSVC link.exe is unavailable on this machine (session-local only).
if (-not (Get-Command link.exe -ErrorAction SilentlyContinue)) {
    $env:RUSTUP_TOOLCHAIN = "stable-x86_64-pc-windows-gnu"
    $targetArgs = @("--target", "x86_64-pc-windows-gnu")
} else {
    $targetArgs = @()
}

Push-Location E:\CreatorEngine\desktop
try {
    npx tauri build @targetArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
