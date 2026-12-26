import { create } from "zustand";
import { EnvInfo, JobItem, ProfileItem, engineRequest } from "../lib/engine";

export type ScreenId = "review" | "library" | "profiles" | "queue" | "settings";

export interface EffectToggle {
  id: string;
  label: string;
  enabled: boolean;
  strength: number;
  reason: string;
}

interface AppState {
  activeScreen: ScreenId;
  setActiveScreen: (screen: ScreenId) => void;

  envInfo: EnvInfo | null;
  jobs: JobItem[];
  profiles: ProfileItem[];
  selectedProfile: string;
  masterStrength: number;
  splitPosition: number;
  effects: EffectToggle[];

  loading: boolean;
  error: string | null;
  lowMemoryWarning: boolean;

  setSelectedProfile: (name: string) => void;
  setMasterStrength: (val: number) => void;
  setSplitPosition: (val: number) => void;
  toggleEffect: (id: string) => void;
  setEffectStrength: (id: string, val: number) => void;

  refreshAll: () => Promise<void>;
  cancelJob: (jobId: string) => Promise<void>;
  resumeJob: (jobId: string) => Promise<void>;
}

const DEFAULT_EFFECTS: EffectToggle[] = [
  { id: "exposure", label: "Exposure", enabled: false, strength: 0.4, reason: "Off by default (awaiting visual approval)" },
  { id: "white_balance", label: "White Balance", enabled: false, strength: 0.35, reason: "Off by default (awaiting visual approval)" },
  { id: "highlight_recovery", label: "Highlight Recovery", enabled: false, strength: 0.5, reason: "Off by default (awaiting visual approval)" },
  { id: "denoise", label: "Denoise", enabled: false, strength: 0.45, reason: "Off by default (awaiting visual approval)" },
  { id: "sharpen", label: "Sharpen", enabled: false, strength: 0.3, reason: "Off by default (awaiting visual approval)" },
  { id: "face_detail", label: "Face Detail Restore", enabled: false, strength: 0.0, reason: "Stage 9 — off by default" },
];

export const useAppStore = create<AppState>((set, get) => ({
  activeScreen: "review",
  setActiveScreen: (screen) => set({ activeScreen: screen }),

  envInfo: null,
  jobs: [],
  profiles: [],
  selectedProfile: "natural",
  masterStrength: 0.0,
  splitPosition: 50,
  effects: DEFAULT_EFFECTS,

  loading: false,
  error: null,
  lowMemoryWarning: false,

  setSelectedProfile: (name) => set({ selectedProfile: name }),
  setMasterStrength: (val) => set({ masterStrength: Math.max(0, Math.min(1, val)) }),
  setSplitPosition: (val) => set({ splitPosition: Math.max(0, Math.min(100, val)) }),
  toggleEffect: (id) =>
    set((state) => ({
      effects: state.effects.map((e) => (e.id === id ? { ...e, enabled: !e.enabled } : e)),
    })),
  setEffectStrength: (id, val) =>
    set((state) => ({
      effects: state.effects.map((e) => (e.id === id ? { ...e, strength: Math.max(0, Math.min(1, val)) } : e)),
    })),

  refreshAll: async () => {
    set({ loading: true, error: null });
    try {
      const [envRes, jobsRes, profRes] = await Promise.all([
        engineRequest<EnvInfo>("env_info"),
        engineRequest<{ jobs: JobItem[] }>("jobs_list"),
        engineRequest<{ profiles: ProfileItem[] }>("profiles_list"),
      ]);
      if (!envRes.ok) {
        set({ loading: false, error: envRes.error ?? "Engine unavailable" });
        return;
      }
      const env = envRes.data ?? null;
      const lowMem = env ? env.ram.available_gb < 2.0 : false;
      set({
        envInfo: env,
        jobs: jobsRes.ok && jobsRes.data ? jobsRes.data.jobs : [],
        profiles: profRes.ok && profRes.data ? profRes.data.profiles : [],
        lowMemoryWarning: lowMem,
        loading: false,
        error: null,
      });
    } catch (err) {
      set({ loading: false, error: err instanceof Error ? err.message : String(err) });
    }
  },

  cancelJob: async (jobId) => {
    await engineRequest("job_cancel", { job_id: jobId });
    await get().refreshAll();
  },

  resumeJob: async (jobId) => {
    await engineRequest("resume", { job_id: jobId });
    await get().refreshAll();
  },
}));
