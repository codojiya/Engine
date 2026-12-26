use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;
use tauri::State;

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
fn engine_request(payload: String, state: State<'_, SidecarState>) -> Result<String, String> {
    let mut guard = state.process.lock().map_err(|_| "Sidecar mutex poisoned".to_string())?;
    if guard.is_none() {
        *guard = Some(spawn_sidecar()?);
    }
    let (_, stdin, stdout) = guard.as_mut().unwrap();
    writeln!(stdin, "{payload}").map_err(|e| format!("Sidecar write error: {e}"))?;
    stdin.flush().map_err(|e| format!("Sidecar flush error: {e}"))?;

    let mut response = String::new();
    let n = stdout
        .read_line(&mut response)
        .map_err(|e| format!("Sidecar read error: {e}"))?;
    if n == 0 {
        *guard = None;
        return Err("Sidecar closed stdout unexpectedly".to_string());
    }
    Ok(response.trim().to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(SidecarState {
            process: Mutex::new(None),
        })
        .invoke_handler(tauri::generate_handler![engine_request])
        .run(tauri::generate_context!())
        .expect("error while running Creator Engine desktop");
}
