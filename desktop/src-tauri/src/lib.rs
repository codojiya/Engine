use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;
use tauri::{Emitter, State, Window};

struct SidecarState {
    process: Mutex<Option<(Child, ChildStdin, BufReader<ChildStdout>)>>,
}

fn spawn_sidecar() -> Result<(Child, ChildStdin, BufReader<ChildStdout>), String> {
    let mut child = Command::new(r"E:\CreatorEngine\.venv\Scripts\python.exe")
        .args(["-m", "cli.main", "sidecar"])
        .current_dir(r"E:\CreatorEngine")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("Failed to spawn Python sidecar: {e}"))?;

    let stdin = child.stdin.take().ok_or("Sidecar stdin unavailable")?;
    let stdout = child.stdout.take().ok_or("Sidecar stdout unavailable")?;
    Ok((child, stdin, BufReader::new(stdout)))
}

#[tauri::command]
fn engine_request(
    payload: String,
    window: Window,
    state: State<'_, SidecarState>,
) -> Result<String, String> {
    let mut guard = state
        .process
        .lock()
        .map_err(|_| "Sidecar mutex poisoned".to_string())?;
    if guard.is_none() {
        *guard = Some(spawn_sidecar()?);
    }
    let (_, stdin, stdout) = guard.as_mut().unwrap();
    writeln!(stdin, "{payload}").map_err(|e| format!("Sidecar write error: {e}"))?;
    stdin
        .flush()
        .map_err(|e| format!("Sidecar flush error: {e}"))?;

    // Stream any intermediate "type": "progress" JSONL events to the frontend
    // until the final "type": "result" line arrives.
    loop {
        let mut line = String::new();
        let n = stdout
            .read_line(&mut line)
            .map_err(|e| format!("Sidecar read error: {e}"))?;
        if n == 0 {
            *guard = None;
            return Err("Sidecar closed stdout unexpectedly".to_string());
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            if val.get("type").and_then(|t| t.as_str()) == Some("progress") {
                let _ = window.emit("engine-progress", val);
                continue;
            }
        }
        return Ok(trimmed.to_string());
    }
}

#[tauri::command]
fn open_in_system(path: String) -> Result<(), String> {
    let p = Path::new(&path);
    let root = Path::new(r"E:\CreatorEngine");
    if !p.exists() {
        return Err(format!("Path does not exist: {path}"));
    }
    let canon = p
        .canonicalize()
        .map_err(|e| format!("Invalid path: {e}"))?;
    let root_canon = root
        .canonicalize()
        .map_err(|e| format!("Root path unavailable: {e}"))?;
    if !canon.starts_with(&root_canon) {
        return Err("Refusing to open path outside E:\\CreatorEngine".to_string());
    }
    Command::new("explorer.exe")
        .arg(&path)
        .spawn()
        .map_err(|e| format!("Failed to open path: {e}"))?;
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(SidecarState {
            process: Mutex::new(None),
        })
        .invoke_handler(tauri::generate_handler![engine_request, open_in_system])
        .run(tauri::generate_context!())
        .expect("error while running Creator Engine desktop");
}
