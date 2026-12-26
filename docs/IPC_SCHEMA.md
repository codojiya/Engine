# JSON Lines IPC Protocol (Desktop ↔ Python Engine Sidecar)

Messages are UTF-8 JSON objects, one per line (`\n`), over the sidecar's `stdin` (commands) and `stdout` (events/responses). `stderr` is reserved for diagnostic crash logs only.

## Request (Desktop → Engine stdin)
```json
{"id": "req-1", "cmd": "ping", "args": {}}
{"id": "req-2", "cmd": "analyze", "args": {"file": "E:/.../clip.mp4"}}
{"id": "req-3", "cmd": "preview", "args": {"file": "E:/.../clip.mp4", "plan": {}}}
{"id": "req-4", "cmd": "render", "args": {"file": "E:/.../clip.mp4", "out": "E:/.../out.mp4", "plan": {}}}
{"id": "req-5", "cmd": "batch", "args": {"folder": "E:/CreatorEngine/input"}}
{"id": "req-6", "cmd": "resume", "args": {"job_id": "..."}}
{"id": "req-7", "cmd": "jobs_list", "args": {}}
{"id": "req-8", "cmd": "job_cancel", "args": {"job_id": "..."}}
{"id": "req-9", "cmd": "profiles_list", "args": {}}
{"id": "req-10", "cmd": "env_info", "args": {}}
```

## Response / Event (Engine stdout → Desktop)
```json
{"id": "req-1", "type": "result", "ok": true, "data": {"status": "pong"}}
{"id": "req-4", "type": "progress", "job_id": "...", "stage": "render", "percent": 42.5, "message": "Segment 2/4"}
{"id": "req-4", "type": "result", "ok": false, "error": "Human-readable error", "code": "ERROR_CODE"}
```
