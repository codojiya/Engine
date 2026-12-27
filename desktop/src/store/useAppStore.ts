import { create } from "zustand";
import { UnlistenFn } from "@tauri-apps/api/event";
import {
  CapabilitiesInfo,
  DiagnosticsInfo,
  EngineSettingsData,
  ExportPresetItem,
  JobItem,
  MediaFile,
  ModeSpec,
  PreviewClipResult,
  ProcessReport,
  ProgressEvent,
  RuntimeStatus,
  engineRequest,
  getRuntimeStatus,
  listenEngineStatus,
  listenProgress,
  pickFolder,
  pickVideoFiles,
  registerMediaFile,
} from "../lib/engine";
import { friendlyError, labelMode } from "../lib/labels";

export type WorkspaceView = "editor" | "queue" | "settings";
export type PreviewMode = "original" | "enhanced" | "split" | "side_by_side";
export type ThemeMode = "light" | "dark";

export interface EnhanceOptions {
  mode: string;
  // Simple creative controls
  exposureOffset: number; // -0.5 .. +0.5 EV
  lightingStrength: number; // 0 .. 0.6
  warmthOffset: number; // -0.04 .. +0.04
  detailScale: number; // 0 .. 2
  denoiseScale: number; // 0 .. 2
  depthBlur: boolean;
  subjectLock: boolean;
  enableAudioCleanup: boolean;
  // Export controls
  outputDir: string;
  exportPreset: string;
  cq: number;
  reframe: string;
  // Advanced
  backend: string;
  cinemaPreset: string;
  segBackend: string;
  neuralMode: string;
  enableDeblur: boolean;
  padVertical: boolean;
  lockMode: string;
  framingPreset: string;
  matchRef: string;
  matchIntensity: number;
}

export interface FriendlyNotice {
  level: "info" | "success" | "warning" | "error";
  title: string;
  message: string;
  raw?: string;
  action?: "reconnect" | "settings" | "dismiss";
}

const STORAGE_RECENT_KEY = "ce_recent_files_v1";
const STORAGE_THEME_KEY = "ce_theme_v1";
const STORAGE_OUTPUT_DIR_KEY = "ce_output_dir_v1";

function loadTheme(): ThemeMode {
  try {
    const saved = localStorage.getItem(STORAGE_THEME_KEY);
    if (saved === "dark" || saved === "light") return saved;
  } catch {
    // ignore storage errors
  }
  return "light";
}

function applyTheme(theme: ThemeMode): void {
  if (typeof document !== "undefined") {
    document.documentElement.dataset.theme = theme;
  }
  try {
    localStorage.setItem(STORAGE_THEME_KEY, theme);
  } catch {
    // ignore
  }
}

function loadRecentPaths(): string[] {
  try {
    const raw = localStorage.getItem(STORAGE_RECENT_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter((x) => typeof x === "string").slice(0, 30) : [];
  } catch {
    return [];
  }
}

function saveRecentPaths(paths: string[]): void {
  try {
    localStorage.setItem(STORAGE_RECENT_KEY, JSON.stringify(paths.slice(0, 30)));
  } catch {
    // ignore
  }
}

function loadSavedOutputDir(): string {
  try {
    return localStorage.getItem(STORAGE_OUTPUT_DIR_KEY) || "";
  } catch {
    return "";
  }
}

const DEFAULT_OPTS: EnhanceOptions = {
  mode: "auto_enhance",
  exposureOffset: 0,
  lightingStrength: 0.3,
  warmthOffset: 0,
  detailScale: 1,
  denoiseScale: 1,
  depthBlur: false,
  subjectLock: false,
  enableAudioCleanup: true,
  outputDir: loadSavedOutputDir(),
  exportPreset: "default_h264",
  cq: 18,
  reframe: "source",
  backend: "auto",
  cinemaPreset: "none",
  segBackend: "pphumanseg",
  neuralMode: "off",
  enableDeblur: false,
  padVertical: false,
  lockMode: "cinematic_follow",
  framingPreset: "chest_up",
  matchRef: "",
  matchIntensity: 0.7,
};

let progressUnlisten: UnlistenFn | null = null;
let statusUnlisten: UnlistenFn | null = null;

interface AppState {
  activeView: WorkspaceView;
  setActiveView: (v: WorkspaceView) => void;

  theme: ThemeMode;
  setTheme: (t: ThemeMode) => void;

  // Separated connectivity vs event listener state
  connected: boolean;
  listenerReady: boolean;
  listenerWarning: string | null;
  connecting: boolean;
  runtimeStatus: RuntimeStatus | null;

  notice: FriendlyNotice | null;
  clearNotice: () => void;
  setNotice: (n: FriendlyNotice | null) => void;

  capabilities: CapabilitiesInfo | null;
  diagnostics: DiagnosticsInfo | null;
  settings: EngineSettingsData | null;
  modes: ModeSpec[];
  cinemaPresets: string[];
  exportPresets: ExportPresetItem[];
  jobs: JobItem[];

  libraryFiles: MediaFile[];
  outputFiles: MediaFile[];
  recentPaths: string[];
  selectedFile: MediaFile | null;

  // Real playback URLs from local token-scoped Byte-Range media server
  origVideoUrl: string | null;
  enhVideoUrl: string | null;
  enhClipLabel: string | null;
  enhClipIsTemp: boolean;
  enhClipStartS: number;
  previewMode: PreviewMode;
  setPreviewMode: (m: PreviewMode) => void;
  splitPosition: number;
  setSplitPosition: (val: number) => void;

  processing: boolean;
  previewRendering: boolean;
  activeJobId: string | null;
  progress: ProgressEvent | null;
  lastReport: ProcessReport | null;

  opts: EnhanceOptions;
  setOpt: <K extends keyof EnhanceOptions>(key: K, value: EnhanceOptions[K]) => void;
  applyModePreset: (mode: string) => void;
  resetCreativeControls: () => void;

  initListeners: () => Promise<boolean>;
  initialize: () => Promise<void>;
  refreshJobs: () => Promise<void>;
  loadDiagnostics: () => Promise<void>;

  importFilesFromDialog: () => Promise<void>;
  importFolderFromDialog: () => Promise<void>;
  importPaths: (paths: string[]) => Promise<void>;
  removeLibraryItem: (path: string) => void;
  selectVideo: (file: MediaFile) => Promise<void>;
  chooseOutputFolder: () => Promise<void>;

  loadEnhancedFile: (path: string, label: string, startS?: number, isTemp?: boolean) => Promise<void>;
  renderPreviewClip: (startS: number) => Promise<void>;
  exportSelected: () => Promise<void>;
  exportBatchAll: (dedupe: boolean) => Promise<void>;
  cancelActiveOrJob: (jobId?: string) => Promise<void>;
  resumeJob: (jobId: string) => Promise<void>;

  saveSettingsPatch: (patch: Partial<EngineSettingsData>) => Promise<void>;
  resetSettingsAll: () => Promise<void>;
}

const initialTheme = loadTheme();
applyTheme(initialTheme);

function buildEngineArgs(o: EnhanceOptions): Record<string, unknown> {
  // If user tweaks background blur contrary to mode default, promote cleanly to custom mode
  const isCustomOverride =
    o.mode !== "custom" &&
    ((o.mode === "auto_enhance" && o.depthBlur) ||
      (o.mode === "creator" && o.depthBlur) ||
      (o.mode === "cinematic" && !o.depthBlur));

  const effectiveMode = isCustomOverride ? "custom" : o.mode;
  const effectiveCinema = isCustomOverride
    ? o.mode === "cinematic"
      ? "soft_cinema"
      : o.mode === "creator"
      ? "natural_creator"
      : "none"
    : o.mode === "custom"
    ? o.cinemaPreset
    : undefined;

  return {
    mode: effectiveMode,
    cinema_preset: effectiveCinema,
    seg_backend: o.segBackend,
    depth_blur: o.depthBlur,
    subject_lock: o.subjectLock,
    lock_mode: o.lockMode,
    framing: o.framingPreset,
    reframe: o.reframe,
    pad_on_tight_reframe: o.padVertical,
    neural: o.neuralMode,
    disable_audio_cleanup: !o.enableAudioCleanup,
    enable_deblur: o.enableDeblur,
    export_preset: o.exportPreset,
    backend: o.backend,
    cq: o.cq,
    lighting: o.lightingStrength > 0.02 && o.mode === "custom" && o.cinemaPreset === "none" ? "soft_studio" : "none",
    lighting_strength: o.lightingStrength,
    exposure_offset: o.exposureOffset,
    warmth_offset: o.warmthOffset,
    detail_scale: o.detailScale,
    denoise_scale: o.denoiseScale,
    match_ref: o.matchRef.trim() ? o.matchRef.trim() : null,
    match_intensity: o.matchIntensity,
  };
}

export const useAppStore = create<AppState>((set, get) => ({
  activeView: "editor",
  setActiveView: (v) => set({ activeView: v }),

  theme: initialTheme,
  setTheme: (t) => {
    applyTheme(t);
    set({ theme: t });
  },

  connected: false,
  listenerReady: false,
  listenerWarning: null,
  connecting: false,
  runtimeStatus: null,

  notice: null,
  clearNotice: () => set({ notice: null }),
  setNotice: (n) => set({ notice: n }),

  capabilities: null,
  diagnostics: null,
  settings: null,
  modes: [],
  cinemaPresets: [],
  exportPresets: [],
  jobs: [],

  libraryFiles: [],
  outputFiles: [],
  recentPaths: loadRecentPaths(),
  selectedFile: null,

  origVideoUrl: null,
  enhVideoUrl: null,
  enhClipLabel: null,
  enhClipIsTemp: false,
  enhClipStartS: 0,
  previewMode: "split",
  setPreviewMode: (m) => set({ previewMode: m }),
  splitPosition: 50,
  setSplitPosition: (val) => set({ splitPosition: Math.max(2, Math.min(98, val)) }),

  processing: false,
  previewRendering: false,
  activeJobId: null,
  progress: null,
  lastReport: null,

  opts: DEFAULT_OPTS,
  setOpt: (key, value) => {
    if (key === "outputDir" && typeof value === "string") {
      try {
        localStorage.setItem(STORAGE_OUTPUT_DIR_KEY, value);
      } catch {
        // ignore
      }
    }
    set((s) => ({ opts: { ...s.opts, [key]: value } }));
  },
  applyModePreset: (mode) => {
    set((s) => ({
      opts: {
        ...s.opts,
        mode,
        depthBlur: mode === "cinematic",
        cinemaPreset: mode === "cinematic" ? "soft_cinema" : mode === "creator" ? "natural_creator" : s.opts.cinemaPreset,
        segBackend: mode === "cinematic" ? "modnet" : "pphumanseg",
      },
    }));
  },
  resetCreativeControls: () =>
    set((s) => ({
      opts: {
        ...s.opts,
        exposureOffset: 0,
        lightingStrength: 0.3,
        warmthOffset: 0,
        detailScale: 1,
        denoiseScale: 1,
      },
    })),

  initListeners: async () => {
    // Only mark listenerReady AFTER successful registration!
    if (progressUnlisten && get().listenerReady) return true;
    try {
      if (!progressUnlisten) {
        progressUnlisten = await listenProgress((evt) => {
          set({
            progress: evt,
            activeJobId: evt.job_id ?? get().activeJobId,
          });
        });
      }
      if (!statusUnlisten) {
        statusUnlisten = await listenEngineStatus((running) => {
          if (!running) {
            set({ connected: false });
          }
        });
      }
      set({ listenerReady: true, listenerWarning: null });
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      // Clean up partial registrations so retry works cleanly
      try {
        progressUnlisten?.();
      } catch {
        // ignore
      }
      progressUnlisten = null;
      set({
        listenerReady: false,
        listenerWarning: msg,
      });
      return false;
    }
  },

  initialize: async () => {
    set({ connecting: true });
    // Separate listener registration from engine connectivity!
    const okListener = await get().initListeners();
    if (!okListener) {
      const warn = get().listenerWarning ?? "";
      set({
        notice: {
          level: "warning",
          title: "Live progress notifications unavailable",
          message: "You can still import, preview, and export videos normally.",
          raw: warn,
          action: "reconnect",
        },
      });
    }

    try {
      const rt = await getRuntimeStatus();
      set({ runtimeStatus: rt });

      const [capRes, setRes, modeRes, presRes, expRes, jobRes, mediaRes] = await Promise.all([
        engineRequest<CapabilitiesInfo>("capabilities"),
        engineRequest<EngineSettingsData>("settings_get"),
        engineRequest<{ modes: ModeSpec[] }>("modes_list"),
        engineRequest<{ cinema_presets: string[] }>("presets_list"),
        engineRequest<{ export_presets: ExportPresetItem[] }>("export_presets_list"),
        engineRequest<{ jobs: JobItem[] }>("jobs_list"),
        engineRequest<{ input: MediaFile[]; output: MediaFile[] }>("media_list"),
      ]);

      if (!capRes.ok) {
        const info = friendlyError(capRes.error ?? "Engine unavailable", capRes.code);
        set({
          connected: false,
          connecting: false,
          notice: { level: "error", ...info, raw: capRes.error },
        });
        return;
      }

      const loadedSettings = setRes.ok && setRes.data ? setRes.data : null;
      const outFiles = mediaRes.ok && mediaRes.data ? mediaRes.data.output : [];
      const defaultIn = mediaRes.ok && mediaRes.data ? mediaRes.data.input : [];
      const savedOutDir = loadSavedOutputDir();

      set((s) => ({
        connected: true,
        connecting: false,
        capabilities: capRes.data ?? null,
        settings: loadedSettings,
        modes: modeRes.ok && modeRes.data ? modeRes.data.modes : [],
        cinemaPresets: presRes.ok && presRes.data ? presRes.data.cinema_presets : [],
        exportPresets: expRes.ok && expRes.data ? expRes.data.export_presets : [],
        jobs: jobRes.ok && jobRes.data ? jobRes.data.jobs : [],
        outputFiles: outFiles,
        opts: loadedSettings
          ? {
              ...s.opts,
              mode: loadedSettings.mode,
              backend: loadedSettings.backend,
              exportPreset: loadedSettings.export_preset,
              outputDir: savedOutDir || loadedSettings.output_dir,
              cq: loadedSettings.nvenc_cq,
              enableAudioCleanup: loadedSettings.enable_audio_cleanup,
              neuralMode: loadedSettings.neural_mode,
              padVertical: loadedSettings.pad_on_tight_reframe,
              framingPreset: loadedSettings.framing_preset,
              lockMode: loadedSettings.lock_mode,
              depthBlur: loadedSettings.mode === "cinematic",
            }
          : s.opts,
      }));

      // Probe recent paths + discovered input clips so library starts populated with thumbnails
      const combined = Array.from(
        new Set([...get().recentPaths, ...defaultIn.map((f) => f.path)])
      );
      if (combined.length > 0 && get().libraryFiles.length === 0) {
        await get().importPaths(combined);
      }
    } catch (err) {
      const raw = err instanceof Error ? err.message : String(err);
      const info = friendlyError(raw);
      set({
        connected: false,
        connecting: false,
        notice: { level: "error", ...info, raw },
      });
    }
  },

  refreshJobs: async () => {
    try {
      const [jobRes, mediaRes] = await Promise.all([
        engineRequest<{ jobs: JobItem[] }>("jobs_list"),
        engineRequest<{ input: MediaFile[]; output: MediaFile[] }>("media_list"),
      ]);
      set({
        jobs: jobRes.ok && jobRes.data ? jobRes.data.jobs : get().jobs,
        outputFiles: mediaRes.ok && mediaRes.data ? mediaRes.data.output : get().outputFiles,
      });
    } catch {
      // silent background refresh failure
    }
  },

  loadDiagnostics: async () => {
    try {
      const [rt, diagRes] = await Promise.all([
        getRuntimeStatus(),
        engineRequest<DiagnosticsInfo>("diagnostics"),
      ]);
      set({
        runtimeStatus: rt,
        diagnostics: diagRes.ok && diagRes.data ? diagRes.data : get().diagnostics,
      });
    } catch {
      // ignore
    }
  },

  importFilesFromDialog: async () => {
    try {
      const paths = await pickVideoFiles();
      if (paths.length > 0) {
        await get().importPaths(paths);
      }
    } catch (err) {
      const raw = err instanceof Error ? err.message : String(err);
      set({ notice: { level: "error", title: "Could not open file picker", message: raw, raw } });
    }
  },

  importFolderFromDialog: async () => {
    try {
      const folder = await pickFolder("Import Video Folder");
      if (!folder) return;
      const scanRes = await engineRequest<{ files: Array<{ path: string }> }>("scan_folder", {
        folder,
        recursive: false,
      });
      if (!scanRes.ok || !scanRes.data) {
        set({
          notice: {
            level: "error",
            title: "Could not read folder",
            message: scanRes.error ?? "Folder scan failed.",
            raw: scanRes.error,
          },
        });
        return;
      }
      const paths = scanRes.data.files.map((f) => f.path);
      if (paths.length === 0) {
        set({
          notice: {
            level: "info",
            title: "No videos found",
            message: "That folder does not contain supported video files (MP4, MOV, MKV, AVI, WebM).",
          },
        });
        return;
      }
      await get().importPaths(paths);
    } catch (err) {
      const raw = err instanceof Error ? err.message : String(err);
      set({ notice: { level: "error", title: "Could not import folder", message: raw, raw } });
    }
  },

  importPaths: async (paths) => {
    if (!paths.length) return;
    const videoExts = [".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"];
    const valid = paths.filter((p) => {
      const lower = p.toLowerCase();
      return videoExts.some((ext) => lower.endsWith(ext));
    });
    if (valid.length === 0) {
      set({
        notice: {
          level: "warning",
          title: "Unsupported file format",
          message: "Please drop or select MP4, MOV, MKV, AVI, M4V, or WebM videos.",
        },
      });
      return;
    }

    const res = await engineRequest<{ files: MediaFile[]; errors: Array<{ path: string; error: string }> }>(
      "probe_files",
      { files: valid, max_width: 320 }
    );
    if (!res.ok || !res.data) {
      // Fallback: avoid failing silently on offline/unconnected state
      return;
    }

    const enriched: MediaFile[] = [];
    for (const f of res.data.files) {
      let thumbUrl: string | undefined;
      if (f.thumbnail_path) {
        try {
          thumbUrl = (await registerMediaFile(f.thumbnail_path)) ?? undefined;
        } catch {
          thumbUrl = undefined;
        }
      }
      enriched.push({ ...f, thumbnail_url: thumbUrl });
    }

    if (enriched.length > 0) {
      const existing = get().libraryFiles;
      const byPath = new Map<string, MediaFile>();
      for (const item of [...enriched, ...existing]) {
        byPath.set(item.path.toLowerCase(), item);
      }
      const nextLibrary = Array.from(byPath.values());
      const nextRecent = Array.from(new Set([...enriched.map((x) => x.path), ...get().recentPaths])).slice(0, 30);
      saveRecentPaths(nextRecent);
      set({ libraryFiles: nextLibrary, recentPaths: nextRecent });

      if (!get().selectedFile) {
        await get().selectVideo(enriched[0]);
      }
    }

    if (res.data.errors.length > 0) {
      set({
        notice: {
          level: "warning",
          title: `${res.data.errors.length} file(s) could not be imported`,
          message: "Check that those files still exist and are valid videos.",
          raw: res.data.errors.map((e) => `${e.path}: ${e.error}`).join("\n"),
        },
      });
    }
  },

  removeLibraryItem: (path) => {
    const nextLib = get().libraryFiles.filter((f) => f.path !== path);
    const nextRecent = get().recentPaths.filter((p) => p !== path);
    saveRecentPaths(nextRecent);
    const sel = get().selectedFile;
    set({
      libraryFiles: nextLib,
      recentPaths: nextRecent,
      ...(sel?.path === path
        ? { selectedFile: null, origVideoUrl: null, enhVideoUrl: null, enhClipLabel: null }
        : {}),
    });
  },

  selectVideo: async (file) => {
    set({
      selectedFile: file,
      origVideoUrl: null,
      enhVideoUrl: null,
      enhClipLabel: null,
      enhClipIsTemp: false,
      enhClipStartS: 0,
      activeView: "editor",
    });
    try {
      const url = await registerMediaFile(file.path);
      set({ origVideoUrl: url });
    } catch (err) {
      const raw = err instanceof Error ? err.message : String(err);
      set({ notice: { level: "error", title: "Could not load video preview", message: raw, raw } });
      return;
    }

    // Auto-attach latest matching completed output if one already exists
    const stem = file.name.replace(/\.[^.]+$/, "").toLowerCase();
    const match =
      get().outputFiles.find((o) => o.name.toLowerCase().startsWith(`${stem}_creator`)) ||
      get().outputFiles.find((o) => o.name.toLowerCase().startsWith(`${stem}_auto_enhance`)) ||
      get().outputFiles.find((o) => o.name.toLowerCase().startsWith(`${stem}_enhanced`)) ||
      get().outputFiles.find((o) => o.name.toLowerCase().startsWith(stem));
    if (match) {
      await get().loadEnhancedFile(match.path, match.name, 0, false);
    }
  },

  chooseOutputFolder: async () => {
    const folder = await pickFolder("Choose Export Folder");
    if (folder) {
      get().setOpt("outputDir", folder);
    }
  },

  loadEnhancedFile: async (path, label, startS = 0, isTemp = false) => {
    try {
      const url = await registerMediaFile(path);
      set({
        enhVideoUrl: url,
        enhClipLabel: label,
        enhClipStartS: startS,
        enhClipIsTemp: isTemp,
      });
    } catch {
      // ignore if file missing
    }
  },

  renderPreviewClip: async (startS) => {
    const src = get().selectedFile;
    if (!src) return;
    if (get().processing || get().previewRendering) {
      set({
        notice: {
          level: "info",
          title: "Engine is busy",
          message: "Wait for the current task to finish or cancel it before generating a preview.",
        },
      });
      return;
    }
    set({
      previewRendering: true,
      progress: { id: "preview", type: "progress", progress: 2, stage: "preparing_preview" },
      notice: null,
    });
    try {
      const args = {
        file: src.path,
        start_s: startS,
        duration_s: 4.0,
        ...buildEngineArgs(get().opts),
      };
      const res = await engineRequest<PreviewClipResult>("preview_clip", args);
      if (!res.ok || !res.data || res.data.status === "cancelled") {
        set({ previewRendering: false, progress: null });
        if (res.data?.status !== "cancelled") {
          const info = friendlyError(res.error ?? "Preview failed", res.code);
          set({ notice: { level: "error", ...info, raw: res.error } });
        }
        return;
      }
      const [srcUrl, enhUrl] = await Promise.all([
        registerMediaFile(res.data.source_clip_path),
        registerMediaFile(res.data.enhanced_clip_path),
      ]);
      set({
        previewRendering: false,
        progress: null,
        origVideoUrl: srcUrl ?? get().origVideoUrl,
        enhVideoUrl: enhUrl,
        enhClipLabel: `${labelMode(get().opts.mode)} Preview (${res.data.duration_s.toFixed(1)}s)`,
        enhClipIsTemp: true,
        enhClipStartS: res.data.start_s,
        previewMode: "split",
        notice: {
          level: "success",
          title: "Preview ready",
          message: `Rendered ${res.data.duration_s.toFixed(1)}s clip using your current settings (${res.data.processing_fps ?? "-"} fps).`,
        },
      });
    } catch (err) {
      const raw = err instanceof Error ? err.message : String(err);
      const info = friendlyError(raw);
      set({ previewRendering: false, progress: null, notice: { level: "error", ...info, raw } });
    }
  },

  exportSelected: async () => {
    const src = get().selectedFile;
    if (!src) {
      set({ notice: { level: "info", title: "Select a video first", message: "Import and select a video from the library to export." } });
      return;
    }
    const o = get().opts;
    const outDir = o.outputDir || get().settings?.output_dir || "";
    if (!outDir) {
      set({ notice: { level: "warning", title: "Choose an export folder", message: "Select where to save your enhanced video first." } });
      return;
    }
    const stem = src.name.replace(/\.[^.]+$/, "");
    const ext = src.name.includes(".") ? src.name.slice(src.name.lastIndexOf(".")) : ".mp4";
    const modeTag = o.mode === "auto_enhance" ? "auto" : o.mode;
    const outPath = `${outDir.replace(/\\+$/, "")}\\${stem}_${modeTag}${ext}`;

    set({
      processing: true,
      progress: { id: "export", type: "progress", progress: 1, stage: "starting" },
      notice: null,
    });
    try {
      const res = await engineRequest<ProcessReport>("process", {
        file: src.path,
        out: outPath,
        ...buildEngineArgs(o),
      });
      if (!res.ok || !res.data) {
        const info = friendlyError(res.error ?? "Export failed", res.code);
        set({ processing: false, progress: null, activeJobId: null, notice: { level: "error", ...info, raw: res.error } });
        return;
      }
      const rep = res.data;
      if (rep.status === "cancelled") {
        set({
          processing: false,
          progress: null,
          activeJobId: null,
          notice: { level: "info", title: "Export cancelled", message: "Processing stopped cleanly. Original file untouched." },
        });
        await get().refreshJobs();
        return;
      }

      // Restore full-length original + load full-length exported video
      const origUrl = await registerMediaFile(src.path);
      const enhUrl = await registerMediaFile(rep.output);
      set({
        processing: false,
        progress: null,
        activeJobId: null,
        lastReport: rep,
        origVideoUrl: origUrl,
        enhVideoUrl: enhUrl,
        enhClipLabel: rep.output.split(/[\\/]/).pop() ?? "Exported",
        enhClipIsTemp: false,
        enhClipStartS: 0,
        notice: {
          level: "success",
          title: "Export complete",
          message: `Saved ${labelMode(rep.mode)} video (${rep.processing_fps} fps · exact ${rep.frames_output} frames).`,
        },
      });
      await get().refreshJobs();
    } catch (err) {
      const raw = err instanceof Error ? err.message : String(err);
      const info = friendlyError(raw);
      set({ processing: false, progress: null, activeJobId: null, notice: { level: "error", ...info, raw } });
    }
  },

  exportBatchAll: async (dedupe) => {
    const files = get().libraryFiles.map((f) => f.path);
    if (files.length === 0) return;
    const o = get().opts;
    const outDir = o.outputDir || get().settings?.output_dir || "";
    set({
      processing: true,
      progress: { id: "batch", type: "progress", progress: 1, stage: "batch_starting" },
      notice: null,
    });
    try {
      const res = await engineRequest<{
        status: string;
        completed: number;
        failed: number;
        cancelled: number;
        skipped_duplicates: number;
        sustained_processing_fps: number;
      }>("batch", {
        files,
        out_dir: outDir,
        dedupe_by_hash: dedupe,
        suffix_tag: `_${o.mode === "auto_enhance" ? "auto" : o.mode}`,
        ...buildEngineArgs(o),
      });
      if (!res.ok || !res.data) {
        const info = friendlyError(res.error ?? "Batch export failed", res.code);
        set({ processing: false, progress: null, activeJobId: null, notice: { level: "error", ...info, raw: res.error } });
        return;
      }
      const d = res.data;
      set({
        processing: false,
        progress: null,
        activeJobId: null,
        notice: {
          level: d.failed > 0 ? "warning" : d.status === "cancelled" ? "info" : "success",
          title: d.status === "cancelled" ? "Batch cancelled" : "Batch export finished",
          message: `${d.completed} completed, ${d.skipped_duplicates} skipped, ${d.failed} failed (${d.sustained_processing_fps} fps).`,
        },
      });
      await get().refreshJobs();
    } catch (err) {
      const raw = err instanceof Error ? err.message : String(err);
      const info = friendlyError(raw);
      set({ processing: false, progress: null, activeJobId: null, notice: { level: "error", ...info, raw } });
    }
  },

  cancelActiveOrJob: async (jobId) => {
    const targetId = jobId || get().activeJobId || "";
    try {
      await engineRequest("job_cancel", { job_id: targetId });
      set({
        notice: {
          level: "info",
          title: "Cancelling...",
          message: "Stopping processing cleanly after the current frame.",
        },
      });
      await get().refreshJobs();
    } catch (err) {
      const raw = err instanceof Error ? err.message : String(err);
      set({ notice: { level: "error", title: "Could not cancel", message: raw, raw } });
    }
  },

  resumeJob: async (jobId) => {
    try {
      const res = await engineRequest("resume", { job_id: jobId });
      if (!res.ok) {
        const info = friendlyError(res.error ?? "Resume failed", res.code);
        set({ notice: { level: "error", ...info, raw: res.error } });
      }
      await get().refreshJobs();
    } catch (err) {
      const raw = err instanceof Error ? err.message : String(err);
      set({ notice: { level: "error", title: "Could not resume job", message: raw, raw } });
    }
  },

  saveSettingsPatch: async (patch) => {
    const res = await engineRequest<EngineSettingsData>("settings_set", { patch });
    if (res.ok && res.data) {
      set({
        settings: res.data,
        notice: { level: "success", title: "Preferences saved", message: "Your defaults have been updated." },
      });
      if (patch.output_dir) {
        get().setOpt("outputDir", patch.output_dir);
      }
    } else {
      const info = friendlyError(res.error ?? "Could not save settings", res.code);
      set({ notice: { level: "error", ...info, raw: res.error } });
    }
  },

  resetSettingsAll: async () => {
    const res = await engineRequest<EngineSettingsData>("settings_reset");
    if (res.ok && res.data) {
      set({
        settings: res.data,
        notice: { level: "success", title: "Defaults restored", message: "Settings have been reset to recommended defaults." },
      });
      await get().initialize();
    }
  },
}));
