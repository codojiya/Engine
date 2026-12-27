import { invoke } from "@tauri-apps/api/core";
import { listen, UnlistenFn } from "@tauri-apps/api/event";
import { open } from "@tauri-apps/plugin-dialog";
import { getCurrentWebviewWindow } from "@tauri-apps/api/webviewWindow";

export interface EngineResponse<T = unknown> {
  id: string;
  type: "result";
  ok: boolean;
  data?: T;
  error?: string;
  code?: string;
}

export interface ProgressEvent {
  id: string;
  type: "progress";
  job_id?: string;
  stage?: string;
  progress: number;
  frames_done?: number;
  frames_total?: number;
  fps?: number;
  eta_s?: number;
  batch_index?: number;
  batch_total?: number;
  batch_file?: string;
  batch_progress?: number;
}

export interface RuntimeStatus {
  configured: boolean;
  engine_root: string | null;
  python_exe: string | null;
  source: string | null;
  sidecar_running: boolean;
  stderr_tail: string[];
  error: string | null;
}

export interface MediaFile {
  name: string;
  path: string;
  size_bytes: number;
  modified_ts: number;
  duration_s?: number;
  width?: number;
  height?: number;
  fps?: number;
  nb_frames?: number;
  video_codec?: string;
  color_space?: string;
  has_audio?: boolean;
  audio_sample_rate?: number | null;
  thumbnail_path?: string;
  thumbnail_url?: string;
}

export interface ModeSpec {
  name: string;
  label: string;
  description: string;
  runtime_profile: string;
  cinema_preset: string;
  seg_backend: string;
  seg_stride: number;
  enable_depth_blur: boolean;
  neural_mode: string;
  enable_audio_cleanup: boolean;
  uses_segmentation: boolean;
  uses_depth: boolean;
  uses_neural_denoise: boolean;
}

export interface ExportPresetItem {
  name: string;
  width: number;
  height: number;
  max_fps: number;
  video_encoder: string;
  cq_or_crf: number;
  audio_bitrate: string;
  aspect_label: string;
}

export interface EngineSettingsData {
  mode: string;
  backend: string;
  export_preset: string;
  output_dir: string;
  encoder: string;
  nvenc_cq: number;
  enable_audio_cleanup: boolean;
  neural_mode: string;
  pad_on_tight_reframe: boolean;
  framing_preset: string;
  lock_mode: string;
  dedupe_batch_by_hash: boolean;
}

export interface JobItem {
  id: string;
  source_path: string;
  source_sha256: string;
  output_path: string | null;
  status: string;
  stage: string;
  progress: number;
  error_message: string | null;
  flagged: boolean;
  updated_at: string;
}

export interface CapabilitiesInfo {
  schema_version: number;
  os: string;
  python: string;
  ram_total_gb: number;
  ram_available_gb: number;
  cpu_cores_logical: number;
  cpu_cores_physical: number;
  gpu: {
    available: boolean;
    name: string | null;
    vram_total_mb: number;
    vram_free_mb: number;
    driver_version: string | null;
    meets_min_4gb_target: boolean;
  };
  encoders: {
    h264_nvenc: boolean;
    hevc_nvenc: boolean;
    libx264: boolean;
    recommended: string;
  };
  onnxruntime_providers: string[];
  directml_available: boolean;
  backends: {
    native_cpp_available: boolean;
    native_dll_external_deps: string[];
    native_simd_dispatch: string | null;
    recommended_backend: string;
  };
  models_cinematography: {
    modnet_available: boolean;
    pphumanseg_available: boolean;
    midas_small_available: boolean;
  };
  models_neural_restoration: {
    dncnn_available: boolean;
    scunet_available: boolean;
  };
  packaging_notes: string[];
}

export interface DiagnosticsInfo {
  root: string;
  log_dir: string;
  settings_path: string;
  total_jobs: number;
  recent_logs: Array<{
    ts?: string;
    job_id?: string;
    level?: string;
    event?: string;
    message?: string;
  }>;
  capabilities: CapabilitiesInfo;
}

export interface PreviewClipResult {
  status: string;
  source_clip_path: string;
  enhanced_clip_path: string;
  start_s: number;
  duration_s: number;
  processing_fps?: number;
  encoder_used?: string;
}

export interface ProcessReport {
  job_id: string;
  status: string;
  mode: string;
  export_preset: string;
  backend_used: string;
  encoder_used: string;
  output: string;
  frames_source: number;
  frames_output: number;
  frame_count_exact: boolean;
  audio_sample_rate_out: number | null;
  processing_fps: number;
  peak_vram_mb: number;
  timings_s: {
    analysis: number;
    stream_process_encode: number;
    audio_mux: number;
    total: number;
  };
  framing: {
    lock_mode: string;
    framing_preset: string;
    crop_quality_warnings: string[];
  };
  verification: {
    passed: boolean;
    issues: string[];
  };
}

let reqSeq = 1;

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export async function engineRequest<T = unknown>(
  cmd: string,
  args: Record<string, unknown> = {}
): Promise<EngineResponse<T>> {
  const id = `req-${reqSeq++}`;
  if (!isTauriRuntime()) {
    return {
      id,
      type: "result",
      ok: false,
      error: "Desktop engine is only available inside the Creator Engine app.",
      code: "NO_SIDECAR",
    };
  }
  const raw = await invoke<string>("engine_request", {
    payload: JSON.stringify({ id, cmd, args }),
  });
  return JSON.parse(raw) as EngineResponse<T>;
}

export async function getRuntimeStatus(): Promise<RuntimeStatus | null> {
  if (!isTauriRuntime()) return null;
  return invoke<RuntimeStatus>("get_runtime_status");
}

export async function registerMediaFile(path: string): Promise<string | null> {
  if (!isTauriRuntime()) return null;
  return invoke<string>("register_media_file", { path });
}

export async function listenProgress(
  handler: (evt: ProgressEvent) => void
): Promise<UnlistenFn | null> {
  if (!isTauriRuntime()) return null;
  return listen<ProgressEvent>("engine-progress", (e) => handler(e.payload));
}

export async function listenEngineStatus(
  handler: (running: boolean) => void
): Promise<UnlistenFn | null> {
  if (!isTauriRuntime()) return null;
  return listen<{ running: boolean }>("engine-status", (e) => handler(Boolean(e.payload?.running)));
}

export async function pickVideoFiles(): Promise<string[]> {
  if (!isTauriRuntime()) return [];
  const res = await open({
    multiple: true,
    directory: false,
    title: "Import Videos",
    filters: [
      { name: "Video Files", extensions: ["mp4", "mov", "mkv", "avi", "m4v", "webm"] },
    ],
  });
  if (!res) return [];
  return Array.isArray(res) ? res : [res];
}

export async function pickFolder(title = "Select Folder"): Promise<string | null> {
  if (!isTauriRuntime()) return null;
  const res = await open({
    multiple: false,
    directory: true,
    title,
  });
  return typeof res === "string" ? res : null;
}

export async function pickImageFile(): Promise<string | null> {
  if (!isTauriRuntime()) return null;
  const res = await open({
    multiple: false,
    directory: false,
    title: "Choose Reference Image",
    filters: [{ name: "Images", extensions: ["png", "jpg", "jpeg", "webp"] }],
  });
  return typeof res === "string" ? res : null;
}

export async function subscribeFileDrop(
  onDrop: (paths: string[]) => void,
  onHover?: (hovering: boolean) => void
): Promise<UnlistenFn | null> {
  if (!isTauriRuntime()) return null;
  const win = getCurrentWebviewWindow();
  return win.onDragDropEvent((event) => {
    if (event.payload.type === "enter" || event.payload.type === "over") {
      onHover?.(true);
    } else if (event.payload.type === "leave") {
      onHover?.(false);
    } else if (event.payload.type === "drop") {
      onHover?.(false);
      onDrop(event.payload.paths ?? []);
    }
  });
}

export async function toggleWindowFullscreen(): Promise<boolean> {
  if (!isTauriRuntime()) return false;
  const win = getCurrentWebviewWindow();
  const isFull = await win.isFullscreen();
  await win.setFullscreen(!isFull);
  return !isFull;
}

export async function openInSystem(path: string): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("open_in_system", { path });
}

export async function revealInExplorer(path: string): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("reveal_in_explorer", { path });
}
