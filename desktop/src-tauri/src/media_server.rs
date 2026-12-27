use std::collections::hash_map::RandomState;
use std::collections::HashMap;
use std::fs::File;
use std::hash::{BuildHasher, Hasher};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::thread;

const ALLOWED_EXTS: &[&str] = &[
    "mp4", "mov", "mkv", "avi", "m4v", "webm", "jpg", "jpeg", "png", "webp",
];

fn random_hex_token() -> String {
    let mut parts = [0u64; 2];
    for slot in &mut parts {
        let mut h = RandomState::new().build_hasher();
        h.write_u32(std::process::id());
        if let Ok(d) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
            h.write_u128(d.as_nanos());
        }
        *slot = h.finish();
    }
    format!("{:016x}{:016x}", parts[0], parts[1])
}

fn content_type_for(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("mp4") | Some("m4v") => "video/mp4",
        Some("mov") => "video/quicktime",
        Some("webm") => "video/webm",
        Some("mkv") => "video/x-matroska",
        Some("avi") => "video/x-msvideo",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("png") => "image/png",
        Some("webp") => "image/webp",
        _ => "application/octet-stream",
    }
}

pub struct MediaServer {
    port: u16,
    token: String,
    by_id: Arc<RwLock<HashMap<String, PathBuf>>>,
    by_path: Arc<RwLock<HashMap<PathBuf, String>>>,
    counter: Arc<std::sync::atomic::AtomicU64>,
}

impl MediaServer {
    pub fn start() -> Result<Self, String> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .map_err(|e| format!("Failed to start local preview server: {e}"))?;
        let port = listener
            .local_addr()
            .map_err(|e| format!("Failed to query preview server port: {e}"))?
            .port();
        let token = random_hex_token();
        let by_id: Arc<RwLock<HashMap<String, PathBuf>>> = Arc::new(RwLock::new(HashMap::new()));
        let by_path: Arc<RwLock<HashMap<PathBuf, String>>> = Arc::new(RwLock::new(HashMap::new()));
        let counter = Arc::new(std::sync::atomic::AtomicU64::new(1));

        let by_id_srv = Arc::clone(&by_id);
        let token_srv = token.clone();
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let map = Arc::clone(&by_id_srv);
                let tok = token_srv.clone();
                thread::spawn(move || {
                    let _ = handle_client(stream, &tok, &map);
                });
            }
        });

        Ok(Self {
            port,
            token,
            by_id,
            by_path,
            counter,
        })
    }

    pub fn register_file(&self, path_str: &str) -> Result<String, String> {
        let path = Path::new(path_str);
        if !path.is_file() {
            return Err(format!("Media file not found: {path_str}"));
        }
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if !ALLOWED_EXTS.contains(&ext.as_str()) {
            return Err(format!("Unsupported media file type: .{ext}"));
        }
        let canon = path
            .canonicalize()
            .map_err(|e| format!("Invalid media path: {e}"))?;

        if let Ok(existing) = self.by_path.read() {
            if let Some(id) = existing.get(&canon) {
                return Ok(format!("http://127.0.0.1:{}/media/{}/{}", self.port, self.token, id));
            }
        }

        let seq = self.counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let id = format!("m{seq}");
        if let Ok(mut w) = self.by_id.write() {
            w.insert(id.clone(), canon.clone());
        }
        if let Ok(mut w) = self.by_path.write() {
            w.insert(canon, id.clone());
        }
        Ok(format!("http://127.0.0.1:{}/media/{}/{}", self.port, self.token, id))
    }
}

fn send_status(stream: &mut TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
}

fn handle_client(
    mut stream: TcpStream,
    expected_token: &str,
    by_id: &Arc<RwLock<HashMap<String, PathBuf>>>,
) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = request_line.trim().split_whitespace().collect();
    if parts.len() < 2 {
        send_status(&mut stream, "400 Bad Request", "Bad request");
        return Ok(());
    }
    let method = parts[0];
    let target = parts[1];
    if method != "GET" && method != "HEAD" {
        send_status(&mut stream, "405 Method Not Allowed", "Method not allowed");
        return Ok(());
    }

    let mut range_hdr: Option<String> = None;
    loop {
        let mut hline = String::new();
        if reader.read_line(&mut hline)? == 0 {
            break;
        }
        let trimmed = hline.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.trim().eq_ignore_ascii_case("range") {
                range_hdr = Some(v.trim().to_string());
            }
        }
    }

    let path_only = target.split('?').next().unwrap_or(target);
    if path_only.contains("..") {
        send_status(&mut stream, "400 Bad Request", "Invalid path");
        return Ok(());
    }
    let segs: Vec<&str> = path_only.trim_start_matches('/').split('/').collect();
    if segs.len() != 3 || segs[0] != "media" {
        send_status(&mut stream, "404 Not Found", "Not found");
        return Ok(());
    }
    if segs[1] != expected_token {
        send_status(&mut stream, "403 Forbidden", "Forbidden");
        return Ok(());
    }
    let file_path = match by_id.read().ok().and_then(|m| m.get(segs[2]).cloned()) {
        Some(p) => p,
        None => {
            send_status(&mut stream, "404 Not Found", "Unknown media item");
            return Ok(());
        }
    };

    let mut file = match File::open(&file_path) {
        Ok(f) => f,
        Err(_) => {
            send_status(&mut stream, "404 Not Found", "File missing");
            return Ok(());
        }
    };
    let total_len = file.metadata()?.len();
    let mime = content_type_for(&file_path);

    let (status, start, end) = if let Some(rh) = range_hdr {
        if let Some(spec) = rh.strip_prefix("bytes=") {
            let first = spec.split(',').next().unwrap_or("").trim();
            if let Some((s_str, e_str)) = first.split_once('-') {
                let start = s_str.trim().parse::<u64>().unwrap_or(0);
                let end = if e_str.trim().is_empty() {
                    total_len.saturating_sub(1)
                } else {
                    e_str.trim().parse::<u64>().unwrap_or(total_len.saturating_sub(1))
                };
                if start >= total_len || end < start {
                    let resp = format!(
                        "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{total_len}\r\nConnection: close\r\n\r\n"
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    return Ok(());
                }
                let clamped_end = end.min(total_len.saturating_sub(1));
                ("206 Partial Content", start, clamped_end)
            } else {
                ("200 OK", 0, total_len.saturating_sub(1))
            }
        } else {
            ("200 OK", 0, total_len.saturating_sub(1))
        }
    } else {
        ("200 OK", 0, total_len.saturating_sub(1))
    };

    let content_len = if total_len == 0 { 0 } else { end - start + 1 };
    let mut header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {mime}\r\nAccept-Ranges: bytes\r\nContent-Length: {content_len}\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n"
    );
    if status == "206 Partial Content" {
        header.push_str(&format!("Content-Range: bytes {start}-{end}/{total_len}\r\n"));
    }
    header.push_str("\r\n");
    stream.write_all(header.as_bytes())?;

    if method == "HEAD" || content_len == 0 {
        return Ok(());
    }

    file.seek(SeekFrom::Start(start))?;
    let mut remaining = content_len;
    let mut buf = [0u8; 65536];
    while remaining > 0 {
        let to_read = (buf.len() as u64).min(remaining) as usize;
        let n = file.read(&mut buf[..to_read])?;
        if n == 0 {
            break;
        }
        if stream.write_all(&buf[..n]).is_err() {
            break;
        }
        remaining -= n as u64;
    }
    Ok(())
}
