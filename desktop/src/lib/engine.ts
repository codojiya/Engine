import { invoke } from "@tauri-apps/api/core";
import { listen, UnlistenFn } from "@tauri-apps/api/event";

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

export interface MediaFile {
  name: string;
  path: string;
  size_bytes: number;
  modified_ts: number;
}

export interface FramePreview {
  file: string;
  frame_index: number;
  total_frames: number;
  fps: number;
  width: number;
  height: number;
  data_url: string;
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

export interface ProfileItem {
  name: string;
  description: string;
  enabled_by_default: boolean;
  contrast: number;
  shadows: number;
  highlights: number;
  saturation: number;
  rolloff: number;
  film_style: string;
  grain: number;
  skin_protect: number;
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

export interface AnalyzeData {
  media: {
    width: number;
    height: number;
    fps: number;
    duration_s: number;
    nb_frames: number;
    video_codec: string;
    color_space: string;
    has_audio: boolean;
    audio_sample_rate: number | null;
  };
  source_sha256: string;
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
  virtual_cinematographer: {
    preset: string;
    matte_provider: string;
    depth_provider: string;
  };
  neural_restoration: {
    requested_mode: string;
    selected_model: string;
    activated: boolean;
    reason: string;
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
      error: "Python IPC v2 sidecar is only attached inside the Tauri desktop shell.",
      code: "NO_SIDECAR",
    };
  }
  const raw = await invoke<string>("engine_request", {
    payload: JSON.stringify({ id, cmd, args }),
  });
  return JSON.parse(raw) as EngineResponse<T>;
}

export async function listenProgress(
  handler: (evt: ProgressEvent) => void
): Promise<UnlistenFn | null> {
  if (!isTauriRuntime()) return null;
  return listen<ProgressEvent>("engine-progress", (e) => handler(e.payload));
}

export async function openInSystem(path: string): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("open_in_system", { path });
}
