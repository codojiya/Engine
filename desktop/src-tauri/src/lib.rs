mod media_server;

use media_server::MediaServer;
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use tauri::{AppHandle, Emitter, State};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const BLOCKED_OPEN_EXTS: &[&str] = &[
    "exe", "bat", "cmd", "ps1", "vbs", "js", "msi", "scr", "com", "pif", "reg",
];

#[derive(Clone, Serialize)]
struct RuntimePaths {
    engine_root: PathBuf,
    python_exe: PathBuf,
    source: String,
}

#[derive(Serialize)]
struct RuntimeStatus {
    configured: bool,
    engine_root: Option<String>,
    python_exe: Option<String>,
    source: Option<String>,
    sidecar_running: bool,
    stderr_tail: Vec<String>,
    error: Option<String>,
}

struct SidecarInner {
    child: Child,
    stdin: ChildStdin,
    runtime: RuntimePaths,
}

struct SidecarState {
    inner: Arc<Mutex<Option<SidecarInner>>>,
    pending: Arc<Mutex<HashMap<String, mpsc::Sender<String>>>>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    media_server: MediaServer,
}

fn load_runtime_json(path: &Path, label: &str) -> Option<RuntimePaths> {
    let text = std::fs::read_to_string(path).ok()?;
    let val: serde_json::Value = serde_json::from_str(&text).ok()?;
    let root_str = val.get("engineRoot").and_then(|v| v.as_str())?;
    let py_str = val.get("pythonExe").and_then(|v| v.as_str())?;
    let root = PathBuf::from(root_str);
    let py = PathBuf::from(py_str);
    if root.join("cli").join("main.py").is_file() && py.is_file() {
        return Some(RuntimePaths {
            engine_root: root,
            python_exe: py,
            source: label.to_string(),
        });
    }
    None
}

fn resolve_runtime_paths() -> Result<RuntimePaths, String> {
    // 1. Explicit environment override
    if let Ok(env_root) = std::env::var("CREATOR_ENGINE_ROOT") {
        let root = PathBuf::from(env_root);
        let py_candidates = [
            root.join("python").join("python.exe"),
            root.join(".venv").join("Scripts").join("python.exe"),
        ];
        if root.join("cli").join("main.py").is_file() {
            for py in py_candidates {
                if py.is_file() {
                    return Ok(RuntimePaths {
                        engine_root: root,
                        python_exe: py,
                        source: "env:CREATOR_ENGINE_ROOT".to_string(),
                    });
                }
            }
        }
    }

    // 2. Portable layout adjacent to executable
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            for engine_dir in [exe_dir.join("engine"), exe_dir.to_path_buf()] {
                if engine_dir.join("cli").join("main.py").is_file() {
                    for py in [
                        exe_dir.join("python").join("python.exe"),
                        engine_dir.join("python").join("python.exe"),
                        engine_dir.join(".venv").join("Scripts").join("python.exe"),
                    ] {
                        if py.is_file() {
                            return Ok(RuntimePaths {
                                engine_root: engine_dir,
                                python_exe: py,
                                source: "portable".to_string(),
                            });
                        }
                    }
                }
            }
            // 3. runtime.json bundled beside executable (configured at build/install time)
            if let Some(rt) = load_runtime_json(&exe_dir.join("runtime.json"), "bundled:runtime.json") {
                return Ok(rt);
            }
            // 4. Parent directory search (covers dev runs inside repo target dir)
            let mut cur = Some(exe_dir);
            for _ in 0..6 {
                if let Some(dir) = cur {
                    let py = dir.join(".venv").join("Scripts").join("python.exe");
                    if dir.join("cli").join("main.py").is_file() && py.is_file() {
                        return Ok(RuntimePaths {
                            engine_root: dir.to_path_buf(),
                            python_exe: py,
                            source: "workspace".to_string(),
                        });
                    }
                    cur = dir.parent();
                } else {
                    break;
                }
            }
        }
    }

    // 5. Per-user config under %LOCALAPPDATA%\CreatorEngine\runtime.json
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        let cfg = PathBuf::from(local_app).join("CreatorEngine").join("runtime.json");
        if let Some(rt) = load_runtime_json(&cfg, "localappdata:runtime.json") {
            return Ok(rt);
        }
    }

    Err("Creator Engine runtime was not found. Reinstall Creator Engine or set CREATOR_ENGINE_ROOT to a valid engine folder containing cli\\main.py and .venv\\Scripts\\python.exe.".to_string())
}

fn ensure_sidecar(app: &AppHandle, state: &SidecarState) -> Result<(), String> {
    let mut guard = state
        .inner
        .lock()
        .map_err(|_| "Engine connection lock failed.".to_string())?;

    if let Some(inner) = guard.as_mut() {
        match inner.child.try_wait() {
            Ok(None) => return Ok(()),
            _ => {
                *guard = None;
            }
        }
    }

    let runtime = resolve_runtime_paths()?;
    let mut cmd = Command::new(&runtime.python_exe);
    cmd.args(["-u", "-m", "cli.main", "sidecar"])
        .current_dir(&runtime.engine_root)
        .env("CREATOR_ENGINE_ROOT", &runtime.engine_root)
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd.spawn().map_err(|e| {
        format!(
            "Failed to start processing engine at {}: {e}",
            runtime.python_exe.display()
        )
    })?;

    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| "Processing engine input pipe unavailable.".to_string())?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Processing engine output pipe unavailable.".to_string())?;
    let stderr = child.stderr.take();

    if let Some(err_stream) = stderr {
        let tail = Arc::clone(&state.stderr_tail);
        thread::spawn(move || {
            let reader = BufReader::new(err_stream);
            for line in reader.lines().flatten() {
                if let Ok(mut buf) = tail.lock() {
                    if buf.len() >= 50 {
                        buf.pop_front();
                    }
                    buf.push_back(line);
                }
            }
        });
    }

    let pending_map = Arc::clone(&state.pending);
    let inner_ref = Arc::clone(&state.inner);
    let app_handle = app.clone();
    thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line in reader.lines() {
            let Ok(text) = line else { break };
            let trimmed = text.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
                if val.get("type").and_then(|t| t.as_str()) == Some("progress") {
                    let _ = app_handle.emit("engine-progress", val);
                    continue;
                }
                if let Some(id) = val.get("id").and_then(|v| v.as_str()) {
                    let sender = pending_map.lock().ok().and_then(|mut m| m.remove(id));
                    if let Some(tx) = sender {
                        let _ = tx.send(trimmed.to_string());
                    }
                }
            }
        }
        // Sidecar closed stdout: clear handle and fail any waiting requests cleanly
        if let Ok(mut g) = inner_ref.lock() {
            *g = None;
        }
        if let Ok(mut map) = pending_map.lock() {
            for (id, tx) in map.drain() {
                let msg = serde_json::json!({
                    "id": id,
                    "type": "result",
                    "ok": false,
                    "code": "SIDECAR_EXITED",
                    "error": "The processing engine stopped unexpectedly. Click Retry to reconnect."
                });
                let _ = tx.send(msg.to_string());
            }
        }
        let _ = app_handle.emit(
            "engine-status",
            serde_json::json!({ "running": false }),
        );
    });

    *guard = Some(SidecarInner {
        child,
        stdin,
        runtime,
    });
    let _ = app.emit("engine-status", serde_json::json!({ "running": true }));
    Ok(())
}

#[tauri::command]
async fn engine_request(
    payload: String,
    app: AppHandle,
    state: State<'_, SidecarState>,
) -> Result<String, String> {
    let req_val: serde_json::Value = serde_json::from_str(&payload)
        .map_err(|e| format!("Invalid request payload: {e}"))?;
    let req_id = req_val
        .get("id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Request missing id field.".to_string())?
        .to_string();

    ensure_sidecar(&app, &state)?;

    let (tx, rx) = mpsc::channel::<String>();
    {
        let mut map = state
            .pending
            .lock()
            .map_err(|_| "Engine pending-request map failed.".to_string())?;
        map.insert(req_id.clone(), tx);
    }

    // Hold stdin lock ONLY for the single line write + flush so concurrent requests
    // (including job_cancel while rendering!) never block behind long jobs.
    let write_res: Result<(), String> = {
        let mut guard = state
            .inner
            .lock()
            .map_err(|_| "Engine connection lock failed.".to_string())?;
        if let Some(inner) = guard.as_mut() {
            writeln!(inner.stdin, "{payload}")
                .and_then(|_| inner.stdin.flush())
                .map_err(|e| format!("Failed to send command to engine: {e}"))
        } else {
            Err("Processing engine is not running.".to_string())
        }
    };

    if let Err(err) = write_res {
        if let Ok(mut map) = state.pending.lock() {
            map.remove(&req_id);
        }
        return Err(err);
    }

    let pending_ref = Arc::clone(&state.pending);
    tauri::async_runtime::spawn_blocking(move || match rx.recv() {
        Ok(resp) => Ok(resp),
        Err(_) => {
            if let Ok(mut map) = pending_ref.lock() {
                map.remove(&req_id);
            }
            Err("Engine connection closed before replying.".to_string())
        }
    })
    .await
    .map_err(|e| format!("Async IPC join error: {e}"))?
}

#[tauri::command]
fn get_runtime_status(state: State<'_, SidecarState>) -> RuntimeStatus {
    let stderr_tail = state
        .stderr_tail
        .lock()
        .map(|b| b.iter().cloned().collect())
        .unwrap_or_default();
    let running = state
        .inner
        .lock()
        .ok()
        .and_then(|mut g| g.as_mut().map(|i| matches!(i.child.try_wait(), Ok(None))))
        .unwrap_or(false);

    match resolve_runtime_paths() {
        Ok(rt) => RuntimeStatus {
            configured: true,
            engine_root: Some(rt.engine_root.to_string_lossy().to_string()),
            python_exe: Some(rt.python_exe.to_string_lossy().to_string()),
            source: Some(rt.source),
            sidecar_running: running,
            stderr_tail,
            error: None,
        },
        Err(err) => RuntimeStatus {
            configured: false,
            engine_root: None,
            python_exe: None,
            source: None,
            sidecar_running: false,
            stderr_tail,
            error: Some(err),
        },
    }
}

#[tauri::command]
fn register_media_file(path: String, state: State<'_, SidecarState>) -> Result<String, String> {
    state.media_server.register_file(&path)
}

#[tauri::command]
fn open_in_system(path: String) -> Result<(), String> {
    let p = Path::new(&path);
    if !p.exists() {
        return Err(format!("Path does not exist: {path}"));
    }
    if p.is_file() {
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if BLOCKED_OPEN_EXTS.contains(&ext.as_str()) {
            return Err(format!("Refusing to execute file type: .{ext}"));
        }
    }
    Command::new("explorer.exe")
        .arg(&path)
        .spawn()
        .map_err(|e| format!("Failed to open path: {e}"))?;
    Ok(())
}

#[tauri::command]
fn reveal_in_explorer(path: String) -> Result<(), String> {
    let p = Path::new(&path);
    if !p.exists() {
        return Err(format!("Path does not exist: {path}"));
    }
    let arg = if p.is_file() {
        format!("/select,{}", p.to_string_lossy())
    } else {
        p.to_string_lossy().to_string()
    };
    Command::new("explorer.exe")
        .arg(arg)
        .spawn()
        .map_err(|e| format!("Failed to reveal path in Explorer: {e}"))?;
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let media_server = MediaServer::start().expect("failed to start local preview media server");
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(SidecarState {
            inner: Arc::new(Mutex::new(None)),
            pending: Arc::new(Mutex::new(HashMap::new())),
            stderr_tail: Arc::new(Mutex::new(VecDeque::with_capacity(50))),
            media_server,
        })
        .invoke_handler(tauri::generate_handler![
            engine_request,
            get_runtime_status,
            register_media_file,
            open_in_system,
            reveal_in_explorer,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Creator Engine desktop");
}
