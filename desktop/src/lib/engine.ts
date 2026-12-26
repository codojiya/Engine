import { invoke } from "@tauri-apps/api/core";

export interface EngineResponse<T = unknown> {
  id: string;
  type: "result";
  ok: boolean;
  data?: T;
  error?: string;
  code?: string;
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

export interface EnvInfo {
  os: string;
  python: { version: string; executable: string };
  ram: { total_gb: number; available_gb: number };
  disk_e: { total_gb: number; free_gb: number };
  project_size_mb: number;
  gpu: {
    available: boolean;
    gpus: Array<{
      name: string;
      vram_total_mb: number;
      vram_free_mb: number;
      driver_version: string;
      compute_cap: string;
    }>;
  };
  ffmpeg: {
    available: boolean;
    version: string;
    gpl_build: boolean;
    encoders: string[];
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
      error: "Desktop shell not connected (running in standalone browser preview).",
      code: "NO_SIDECAR",
    };
  }
  const raw = await invoke<string>("engine_request", {
    payload: JSON.stringify({ id, cmd, args }),
  });
  return JSON.parse(raw) as EngineResponse<T>;
}
