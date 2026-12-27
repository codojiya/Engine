import { create } from "zustand";
import {
  AnalyzeData,
  CapabilitiesInfo,
  EngineSettingsData,
  ExportPresetItem,
  FramePreview,
  JobItem,
  MediaFile,
  ModeSpec,
  ProcessReport,
  ProfileItem,
  ProgressEvent,
  engineRequest,
  listenProgress,
} from "../lib/engine";

export type ScreenId = "library" | "review" | "profiles" | "queue" | "settings";

export interface RunOptionsState {
  mode: string;
  cinemaPreset: string;
  segBackend: string;
  depthBlur: boolean;
  subjectLock: boolean;
  lockMode: string;
  framingPreset: string;
  reframe: string;
  padVertical: boolean;
  neuralMode: string;
  neuralScope: string;
  enableAudioCleanup: boolean;
  enableDeblur: boolean;
  exportPreset: string;
  backend: string;
  cq: number;
  matchRef: string;
  matchIntensity: number;
}

interface AppState {
  activeScreen: ScreenId;
  setActiveScreen: (screen: ScreenId) => void;

  connected: boolean;
  loading: boolean;
  processing: boolean;
  error: string | null;
  notice: string | null;

  capabilities: CapabilitiesInfo | null;
  settings: EngineSettingsData | null;
  modes: ModeSpec[];
  cinemaPresets: string[];
  exportPresets: ExportPresetItem[];
  profiles: ProfileItem[];
  jobs: JobItem[];
  inputFiles: MediaFile[];
  outputFiles: MediaFile[];

  selectedInput: MediaFile | null;
  selectedCompareOutput: MediaFile | null;
  analysis: AnalyzeData | null;
  lastReport: ProcessReport | null;
  progress: ProgressEvent | null;

  origPreview: FramePreview | null;
  enhPreview: FramePreview | null;
  frameIndex: number;
  splitPosition: number;

  opts: RunOptionsState;
  setOpt: <K extends keyof RunOptionsState>(key: K, value: RunOptionsState[K]) => void;
  setSplitPosition: (val: number) => void;
  clearNotice: () => void;

  initListeners: () => Promise<void>;
  refreshAll: () => Promise<void>;
  selectInputClip: (file: MediaFile) => Promise<void>;
  selectCompareOutput: (file: MediaFile | null) => Promise<void>;
  loadPreviewFrame: (index: number) => Promise<void>;
  runProcessSelected: () => Promise<void>;
  runBatchInput: (dedupe: boolean) => Promise<void>;
  saveSettingsPatch: (patch: Partial<EngineSettingsData>) => Promise<void>;
  resetSettingsAll: () => Promise<void>;
  cancelJob: (jobId: string) => Promise<void>;
  resumeJob: (jobId: string) => Promise<void>;
}

const DEFAULT_OPTS: RunOptionsState = {
  mode: "auto_enhance",
  cinemaPreset: "none",
  segBackend: "pphumanseg",
  depthBlur: false,
  subjectLock: false,
  lockMode: "cinematic_follow",
  framingPreset: "chest_up",
  reframe: "source",
  padVertical: false,
  neuralMode: "off",
  neuralScope: "full_frame",
  enableAudioCleanup: true,
  enableDeblur: false,
  exportPreset: "default_h264",
  backend: "auto",
  cq: 18,
  matchRef: "",
  matchIntensity: 0.7,
};

let progressListenerReady = false;

export const useAppStore = create<AppState>((set, get) => ({
  activeScreen: "review",
  setActiveScreen: (screen) => set({ activeScreen: screen }),

  connected: false,
  loading: false,
  processing: false,
  error: null,
  notice: null,

  capabilities: null,
  settings: null,
  modes: [],
  cinemaPresets: [],
  exportPresets: [],
  profiles: [],
  jobs: [],
  inputFiles: [],
  outputFiles: [],

  selectedInput: null,
  selectedCompareOutput: null,
  analysis: null,
  lastReport: null,
  progress: null,

  origPreview: null,
  enhPreview: null,
  frameIndex: 0,
  splitPosition: 50,

  opts: DEFAULT_OPTS,
  setOpt: (key, value) =>
    set((s) => ({
      opts: { ...s.opts, [key]: value },
    })),
  setSplitPosition: (val) => set({ splitPosition: Math.max(0, Math.min(100, val)) }),
  clearNotice: () => set({ notice: null }),

  initListeners: async () => {
    if (progressListenerReady) return;
    progressListenerReady = true;
    await listenProgress((evt) => {
      set({ progress: evt });
    });
  },

  refreshAll: async () => {
    set({ loading: true, error: null });
    try {
      await get().initListeners();
      const [capRes, setRes, modeRes, presRes, expRes, profRes, jobRes, mediaRes] =
        await Promise.all([
          engineRequest<CapabilitiesInfo>("capabilities"),
          engineRequest<EngineSettingsData>("settings_get"),
          engineRequest<{ modes: ModeSpec[] }>("modes_list"),
          engineRequest<{ cinema_presets: string[] }>("presets_list"),
          engineRequest<{ export_presets: ExportPresetItem[] }>("export_presets_list"),
          engineRequest<{ profiles: ProfileItem[] }>("profiles_list"),
          engineRequest<{ jobs: JobItem[] }>("jobs_list"),
          engineRequest<{ input: MediaFile[]; output: MediaFile[] }>("media_list"),
        ]);

      if (!capRes.ok) {
        set({ connected: false, loading: false, error: capRes.error ?? "Engine unavailable" });
        return;
      }

      const loadedSettings = setRes.ok && setRes.data ? setRes.data : null;
      const inFiles = mediaRes.ok && mediaRes.data ? mediaRes.data.input : [];
      const outFiles = mediaRes.ok && mediaRes.data ? mediaRes.data.output : [];

      set((s) => ({
        connected: true,
        loading: false,
        error: null,
        capabilities: capRes.data ?? null,
        settings: loadedSettings,
        modes: modeRes.ok && modeRes.data ? modeRes.data.modes : [],
        cinemaPresets: presRes.ok && presRes.data ? presRes.data.cinema_presets : [],
        exportPresets: expRes.ok && expRes.data ? expRes.data.export_presets : [],
        profiles: profRes.ok && profRes.data ? profRes.data.profiles : [],
        jobs: jobRes.ok && jobRes.data ? jobRes.data.jobs : [],
        inputFiles: inFiles,
        outputFiles: outFiles,
        opts: loadedSettings
          ? {
              ...s.opts,
              mode: loadedSettings.mode,
              backend: loadedSettings.backend,
              exportPreset: loadedSettings.export_preset,
              cq: loadedSettings.nvenc_cq,
              enableAudioCleanup: loadedSettings.enable_audio_cleanup,
              neuralMode: loadedSettings.neural_mode,
              padVertical: loadedSettings.pad_on_tight_reframe,
              framingPreset: loadedSettings.framing_preset,
              lockMode: loadedSettings.lock_mode,
            }
          : s.opts,
      }));

      // Auto-select first real input clip if none selected yet
      if (!get().selectedInput && inFiles.length > 0) {
        await get().selectInputClip(inFiles[0]);
      }
    } catch (err) {
      set({
        connected: false,
        loading: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  },

  selectInputClip: async (file) => {
    set({ selectedInput: file, activeScreen: "review", error: null, analysis: null, origPreview: null, enhPreview: null });
    const [anRes, prevRes] = await Promise.all([
      engineRequest<AnalyzeData>("analyze", { file: file.path }),
      engineRequest<FramePreview>("frame_preview", { file: file.path, max_width: 960 }),
    ]);
    const stem = file.name.replace(/\.[^.]+$/, "").toLowerCase();
    const matchedOut =
      get().outputFiles.find((o) => o.name.toLowerCase().startsWith(stem + "_creator")) ||
      get().outputFiles.find((o) => o.name.toLowerCase().startsWith(stem + "_auto_enhance")) ||
      get().outputFiles.find((o) => o.name.toLowerCase().startsWith(stem)) ||
      null;

    const enhRes = matchedOut
      ? await engineRequest<FramePreview>("frame_preview", {
          file: matchedOut.path,
          frame_index: prevRes.ok && prevRes.data ? prevRes.data.frame_index : 0,
          max_width: 960,
        })
      : null;

    set({
      analysis: anRes.ok && anRes.data ? anRes.data : null,
      origPreview: prevRes.ok && prevRes.data ? prevRes.data : null,
      frameIndex: prevRes.ok && prevRes.data ? prevRes.data.frame_index : 0,
      selectedCompareOutput: matchedOut,
      enhPreview: enhRes && enhRes.ok && enhRes.data ? enhRes.data : null,
    });
  },

  selectCompareOutput: async (file) => {
    set({ selectedCompareOutput: file, enhPreview: null });
    if (!file) return;
    const res = await engineRequest<FramePreview>("frame_preview", {
      file: file.path,
      frame_index: get().frameIndex,
      max_width: 960,
    });
    if (res.ok && res.data) {
      set({ enhPreview: res.data });
    }
  },

  loadPreviewFrame: async (index) => {
    const src = get().selectedInput;
    if (!src) return;
    set({ frameIndex: index });
    const cmp = get().selectedCompareOutput;
    const [oRes, eRes] = await Promise.all([
      engineRequest<FramePreview>("frame_preview", { file: src.path, frame_index: index, max_width: 960 }),
      cmp ? engineRequest<FramePreview>("frame_preview", { file: cmp.path, frame_index: index, max_width: 960 }) : Promise.resolve(null),
    ]);
    set({
      origPreview: oRes.ok && oRes.data ? oRes.data : get().origPreview,
      enhPreview: eRes && eRes.ok && eRes.data ? eRes.data : null,
    });
  },

  runProcessSelected: async () => {
    const src = get().selectedInput;
    if (!src) {
      set({ error: "Select an input video from Library first." });
      return;
    }
    const o = get().opts;
    const outDir = get().settings?.output_dir ?? "E:\\CreatorEngine\\output";
    const stem = src.name.replace(/\.[^.]+$/, "");
    const ext = src.name.includes(".") ? src.name.slice(src.name.lastIndexOf(".")) : ".mp4";
    const outPath = `${outDir}\\${stem}_${o.mode}${ext}`;

    set({ processing: true, error: null, notice: null, progress: { id: "run", type: "progress", progress: 1, stage: "starting" } });
    try {
      const res = await engineRequest<ProcessReport>("process", {
        file: src.path,
        out: outPath,
        mode: o.mode,
        cinema_preset: o.mode === "custom" ? o.cinemaPreset : undefined,
        seg_backend: o.segBackend,
        depth_blur: o.depthBlur,
        subject_lock: o.subjectLock,
        lock_mode: o.lockMode,
        framing: o.framingPreset,
        reframe: o.reframe,
        pad_on_tight_reframe: o.padVertical,
        neural: o.neuralMode,
        neural_scope: o.neuralScope,
        disable_audio_cleanup: !o.enableAudioCleanup,
        enable_deblur: o.enableDeblur,
        export_preset: o.exportPreset,
        backend: o.backend,
        cq: o.cq,
        match_ref: o.matchRef.trim() ? o.matchRef.trim() : null,
        match_intensity: o.matchIntensity,
      });
      if (!res.ok || !res.data) {
        set({ processing: false, progress: null, error: res.error ?? "Processing failed." });
        return;
      }
      const rep = res.data;
      set({
        processing: false,
        progress: null,
        lastReport: rep,
        notice: `Completed ${rep.mode} (${rep.frames_output}/${rep.frames_source} frames · ${rep.processing_fps} fps · ${rep.peak_vram_mb} MB VRAM).`,
      });
      await get().refreshAll();
      const created = get().outputFiles.find((f) => f.path.toLowerCase() === rep.output.toLowerCase());
      if (created) {
        await get().selectCompareOutput(created);
      }
    } catch (err) {
      set({ processing: false, progress: null, error: err instanceof Error ? err.message : String(err) });
    }
  },

  runBatchInput: async (dedupe) => {
    const o = get().opts;
    set({ processing: true, error: null, notice: null, progress: { id: "batch", type: "progress", progress: 1, stage: "batch_starting" } });
    try {
      const res = await engineRequest<{ status: string; completed: number; failed: number; skipped_duplicates: number; sustained_processing_fps: number }>("batch", {
        folder: "E:\\CreatorEngine\\input",
        mode: o.mode,
        export_preset: o.exportPreset,
        backend: o.backend,
        dedupe_by_hash: dedupe,
      });
      if (!res.ok || !res.data) {
        set({ processing: false, progress: null, error: res.error ?? "Batch failed." });
        return;
      }
      set({
        processing: false,
        progress: null,
        notice: `Batch ${res.data.status}: ${res.data.completed} done, ${res.data.skipped_duplicates} skipped, ${res.data.failed} failed (${res.data.sustained_processing_fps} fps sustained).`,
      });
      await get().refreshAll();
    } catch (err) {
      set({ processing: false, progress: null, error: err instanceof Error ? err.message : String(err) });
    }
  },

  saveSettingsPatch: async (patch) => {
    const res = await engineRequest<EngineSettingsData>("settings_set", { patch });
    if (res.ok && res.data) {
      set({ settings: res.data, notice: "Settings saved to E:\\CreatorEngine\\data\\settings.json." });
    } else {
      set({ error: res.error ?? "Failed to save settings." });
    }
  },

  resetSettingsAll: async () => {
    const res = await engineRequest<EngineSettingsData>("settings_reset");
    if (res.ok && res.data) {
      set({ settings: res.data, notice: "Settings reset to production defaults." });
      await get().refreshAll();
    } else {
      set({ error: res.error ?? "Failed to reset settings." });
    }
  },

  cancelJob: async (jobId) => {
    const res = await engineRequest("job_cancel", { job_id: jobId });
    if (!res.ok) set({ error: res.error ?? "Cancel failed." });
    await get().refreshAll();
  },

  resumeJob: async (jobId) => {
    const res = await engineRequest("resume", { job_id: jobId });
    if (!res.ok) set({ error: res.error ?? "Resume failed." });
    await get().refreshAll();
  },
}));
