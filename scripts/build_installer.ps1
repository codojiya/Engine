# Creator Engine — Full Build & Packaging Script (Stage 10)
# Run manually when ready to compile the native Tauri Windows installer (.exe / .msi).
# Requires sufficient free RAM (~2-3 GB+) and disk space (~2-4 GB for Cargo target).

$ErrorActionPreference = "Stop"
. E:\CreatorEngine\scripts\env.ps1

Write-Host "1/4 Running full Python QA suite..."
E:\CreatorEngine\.venv\Scripts\python.exe -m pytest E:\CreatorEngine\tests -v

Write-Host "2/4 Building React/TypeScript frontend..."
Push-Location E:\CreatorEngine\desktop
npm run build
Pop-Location

Write-Host "3/4 Checking Tauri CLI availability..."
if (-not (Get-Command cargo-tauri -ErrorAction SilentlyContinue)) {
    Write-Warning "cargo-tauri not installed. Run: cargo install tauri-cli --locked (or npx @tauri-apps/cli build)."
    exit 1
}

Write-Host "4/4 Building Tauri desktop bundle..."
Push-Location E:\CreatorEngine\desktop
cargo tauri build
Pop-Location
