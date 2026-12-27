# Creator Engine

Offline, local Windows desktop app and CLI for enhancing creator video footage while preserving identity, natural skin texture, exact timestamps (VFR), rotation metadata, and 48 kHz audio.

- **No cloud APIs, telemetry, or paid services.**
- **Source videos are never modified or overwritten** (SHA-256 verified).
- **One GPU job at a time** (minimum target: RTX 2050 4 GB; dev GPU: RTX 3050 6 GB).
- **Canonical streaming pipeline:** Zero PNG intermediates, native C++ AVX2-dispatch backend (`creator_kernels.dll`), optional DirectML cinematography/restoration.

## Quick Start (CLI)
```powershell
. E:\CreatorEngine\scripts\env.ps1
engine capabilities
engine analyze E:\CreatorEngine\input\clip.mp4
engine process E:\CreatorEngine\input\clip.mp4 --mode auto_enhance -o E:\CreatorEngine\output\clip_auto.mp4
engine batch E:\CreatorEngine\input --mode creator
```

## Desktop App & Installers
Build both `.exe` (NSIS) and `.msi` installers with:
```powershell
powershell -ExecutionPolicy Bypass -File E:\CreatorEngine\scripts\build_installer.ps1
```

## Documentation
- [CLI Reference](docs/CLI_REFERENCE.md)
- [IPC Schema](docs/IPC_SCHEMA.md)
- [Design System](docs/DESIGN.md)
- [Licences](docs/LICENSES.md)
- [Production Readiness](docs/PRODUCTION_READINESS.md)
- [Portable Packaging](docs/PORTABLE_PACKAGING.md)
- [User Guide](docs/USER_GUIDE.md)
- [Cleanup Report](CLEANUP_REPORT.md)
