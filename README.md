# Creator Engine

Offline, local Windows desktop app and CLI for enhancing creator video footage while preserving identity, skin texture, timestamps (VFR), rotation metadata, and natural motion.

- **No cloud APIs, telemetry, or paid services.**
- **Source videos are never modified or overwritten** (SHA-256 verified).
- **One GPU job at a time** (minimum target: RTX 2050 4 GB; dev GPU: RTX 3050 6 GB).
- **All visual effects remain OFF by default** until visually approved on real clips.

## Quick Start (PowerShell)
```powershell
. E:\CreatorEngine\scripts\env.ps1
engine env-check
engine analyze E:\CreatorEngine\input\clip.mp4
engine render E:\CreatorEngine\input\clip.mp4 -o E:\CreatorEngine\output\clip_enhanced.mp4
engine batch E:\CreatorEngine\input
engine resume <job-id>
```

## Documentation
- [User Guide](docs/USER_GUIDE.md)
- [Run Progress](docs/PROGRESS.md)
- [Licences](docs/LICENSES.md)
- [IPC Protocol](docs/IPC_SCHEMA.md)
- [Stage Reports](docs/reports/)
