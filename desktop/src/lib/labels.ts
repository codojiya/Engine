/** Human-readable labels translating internal engine identifiers into clear creative terms. */

export const MODE_LABELS: Record<string, { label: string; description: string }> = {
  auto_enhance: {
    label: "Automatic",
    description: "Fast, natural balance for everyday talking-head and mobile clips.",
  },
  creator: {
    label: "Creator",
    description: "Polished lighting, crisp skin tones, and cleaner background separation.",
  },
  cinematic: {
    label: "Cinematic",
    description: "Soft filmic contrast, gentle depth blur, and warm key-to-background balance.",
  },
  custom: {
    label: "Custom",
    description: "Fine-tune every enhancement control manually.",
  },
};

export const EXPORT_PRESET_LABELS: Record<string, { label: string; hint: string }> = {
  default_h264: { label: "Standard MP4", hint: "Source resolution · H.264" },
  reels: { label: "Instagram Reels", hint: "1080×1920 vertical" },
  shorts: { label: "YouTube Shorts", hint: "1080×1920 vertical" },
  youtube: { label: "YouTube 1080p", hint: "1920×1080 HD" },
  youtube_4k: { label: "YouTube 4K", hint: "3840×2160 HEVC" },
  linkedin: { label: "LinkedIn 1080p", hint: "1920×1080 · 30 fps" },
};

export const CINEMA_PRESET_LABELS: Record<string, string> = {
  none: "Natural Baseline",
  natural_creator: "Natural Creator",
  natural_daylight: "Natural Daylight",
  clean_tech: "Clean Tech",
  clean_studio: "Clean Studio",
  soft_cinema: "Soft Cinema",
  premium_podcast: "Warm Podcast",
  neutral_documentary: "Neutral Documentary",
  auto_creator_match: "Match Reference",
};

export const BACKEND_LABELS: Record<string, string> = {
  auto: "Automatic (Recommended)",
  native_cpp: "Fast Native Engine",
  cpu_python: "Compatibility Mode",
};

export const FRAMING_LABELS: Record<string, string> = {
  chest_up: "Chest up",
  medium_close_up: "Close-up",
  full_body: "Full body",
};

export const LOCK_MODE_LABELS: Record<string, string> = {
  cinematic_follow: "Smooth follow",
  face_lock: "Lock on face",
  body_lock: "Lock on body",
};

export const REFRAME_LABELS: Record<string, string> = {
  source: "Original framing",
  "9:16": "Vertical (9:16)",
  "16:9": "Landscape (16:9)",
};

export const SEG_LABELS: Record<string, string> = {
  pphumanseg: "Fast subject mask",
  modnet: "High-detail hair mask",
};

export const NEURAL_LABELS: Record<string, string> = {
  off: "Off (Fastest)",
  auto: "Auto on noisy clips",
  dncnn: "Light AI denoise",
  scunet: "Heavy AI denoise (slow)",
};

export function labelMode(key: string): string {
  return MODE_LABELS[key]?.label ?? key;
}

export function labelExportPreset(key: string): string {
  return EXPORT_PRESET_LABELS[key]?.label ?? key;
}

export function formatDuration(seconds: number | undefined): string {
  if (!seconds || !Number.isFinite(seconds) || seconds < 0) return "--:--";
  const s = Math.round(seconds);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  return `${m}:${String(rem).padStart(2, "0")}`;
}

export function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${bytes} B`;
}

export function formatQualityLabel(cq: number): string {
  if (cq <= 16) return "Master";
  if (cq <= 19) return "High";
  if (cq <= 22) return "Balanced";
  return "Smaller file";
}

export function friendlyError(raw: string, code?: string): { title: string; message: string; action?: "reconnect" | "settings" | "dismiss" } {
  const lower = raw.toLowerCase();
  if (code === "NO_SIDECAR") {
    return {
      title: "Desktop engine unavailable",
      message: "Video processing requires running the Creator Engine desktop app.",
      action: "dismiss",
    };
  }
  if (code === "GPU_BUSY" || lower.includes("currently processing")) {
    return {
      title: "Another video is already rendering",
      message: "Wait for the active job to finish or cancel it from the Queue before starting another.",
      action: "dismiss",
    };
  }
  if (code === "SIDECAR_EXITED" || lower.includes("stopped unexpectedly") || lower.includes("closed before replying")) {
    return {
      title: "Processing engine disconnected",
      message: "The local engine stopped unexpectedly. Reconnect to resume working.",
      action: "reconnect",
    };
  }
  if (lower.includes("not allowed by acl") || lower.includes("plugin:event")) {
    return {
      title: "Live progress updates unavailable",
      message: "The engine is still usable, though real-time progress notifications could not be registered.",
      action: "reconnect",
    };
  }
  if (lower.includes("runtime was not found")) {
    return {
      title: "Engine files missing",
      message: "Creator Engine could not locate its local processing runtime. Check troubleshooting details in Settings.",
      action: "settings",
    };
  }
  if (code === "NOT_FOUND" || lower.includes("not found") || lower.includes("does not exist")) {
    return {
      title: "File not found",
      message: "The selected video or folder was moved or deleted. Import it again to continue.",
      action: "dismiss",
    };
  }
  if (lower.includes("refusing to overwrite")) {
    return {
      title: "Output matches source file",
      message: "Choose a different export folder so your original video stays untouched.",
      action: "dismiss",
    };
  }
  return {
    title: "Something went wrong",
    message: raw.length > 180 ? "The operation could not be completed. Expand troubleshooting details for more information." : raw,
    action: "settings",
  };
}
