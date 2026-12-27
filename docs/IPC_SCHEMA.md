# Creator Engine — Engine-to-Desktop IPC Specification (Schema v2)

Transport: **JSON Lines (UTF-8)** over `stdin` / `stdout` of `python -m cli.main sidecar`.  
Every request and response is a single newline-terminated JSON object.

---

## 1. Envelope Format

### Request (`desktop -> engine`)
```json
{ "id": "req-1", "cmd": "process", "args": { "file": "E:\\input\\a.mp4", "mode": "creator" } }
```

### Progress Event (`engine -> desktop`, optional 0..N before final result)
```json
{
  "id": "req-1",
  "type": "progress",
  "job_id": "a1b2c3d4e5f6",
  "stage": "stream_process",
  "progress": 52.4,
  "frames_done": 120,
  "frames_total": 220,
  "fps": 28.4,
  "eta_s": 3.5,
  "batch_index": 1,
  "batch_total": 4,
  "batch_file": "a.mp4",
  "batch_progress": 13.1
}
```
*(Batch fields `batch_*` are included on `batch` commands.)*

### Final Result (`engine -> desktop`)
Success:
```json
{ "id": "req-1", "type": "result", "ok": true, "data": { ... } }
```
Error:
```json
{ "id": "req-1", "type": "result", "ok": false, "code": "NOT_FOUND", "error": "Source file not found" }
```

### Error Codes
| Code | Meaning |
|---|---|
| `UNKNOWN_CMD` | Unrecognized `cmd` name |
| `INVALID_ARGS` | Missing/invalid parameter value or setting key |
| `NOT_FOUND` | File or `job_id` does not exist |
| `ERROR` | Runtime processing or I/O error |

---

## 2. Supported Commands

| `cmd` | `args` | Returns (`data`) |
|---|---|---|
| `ping` | `{}` | `{ "status": "pong", "schema_version": 2 }` |
| `capabilities` | `{}` | CPU/SIMD, GPU/VRAM, NVENC, DirectML, models, packaging notes |
| `env_info` | `{}` | `run_env_check()` output |
| `settings_get` | `{}` | Current `EngineSettings` object |
| `settings_set` | `{ "patch": { ... } }` (or flat keys) | Validated updated `EngineSettings` |
| `settings_reset` | `{}` | Reset defaults (`mode: "auto_enhance"`, `pad_on_tight_reframe: false`) |
| `modes_list` | `{}` | `{ "modes": [ProcessingModeSpec, ...] }` (4 modes) |
| `presets_list` | `{}` | `{ "cinema_presets": [...], "runtime_profiles": [...] }` |
| `export_presets_list` | `{}` | `{ "export_presets": [ExportPreset, ...] }` |
| `profiles_list` | `{}` | `{ "profiles": [...] }` (saved `ProfileStore` profiles) |
| `analyze` | `{ "file": "..." }` | `{ "media", "source_sha256", "plan" }` |
| `media_list` | `{ "input_dir"?, "output_dir"? }` | `{ "input": [...], "output": [...] }` real files with sizes & mtimes |
| `frame_preview` | `{ "file", "frame_index"?, "max_width"? }` | Real decoded JPEG `data_url`, dimensions, `total_frames`, `fps` |
| `process` | `{ "file", "out"?, "job_id"?, "mode"?, ...all CLI options }` | Full canonical pipeline report (emits `progress` events) |
| `batch` | `{ "folder", "out_dir"?, "batch_id"?, "dedupe_by_hash"?, ...options }` | Batch summary report (emits `progress` events) |
| `render` | `{ "file", "out"? }` | Passthrough render report |
| `preview` | `{ "file", "out"? }` | Preview render report |
| `resume` | `{ "job_id" }` | Resumed job report |
| `jobs_list` | `{ "status"? }` | `{ "jobs": [...] }` |
| `job_status` | `{ "job_id" }` | `{ "job": {...} }` or `NOT_FOUND` |
| `job_cancel` | `{ "job_id" }` | Sets active `threading.Event` cancellation + updates DB status to `cancelled` |

---

## 3. Cancellation Contract
When cancelling an active `process` or `batch` run from a desktop UI, send `job_cancel` with the running `job_id` (or manage a secondary control channel / terminate child process if blocked inside synchronous stdin loop). Active jobs check `cancel_event.is_set()` per decoded frame, close output streams cleanly, mark SQLite `status="cancelled"`, and remove temporary directories inside `finally:`.
