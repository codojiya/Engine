import React, { useEffect } from "react";
import { MotionConfig, motion } from "framer-motion";
import * as Switch from "@radix-ui/react-switch";
import {
  FolderOpen,
  Film,
  Palette,
  ListChecks,
  Settings,
  AlertTriangle,
  RefreshCw,
  Play,
  Pause,
  XCircle,
} from "lucide-react";
import { ScreenId, useAppStore } from "./store/useAppStore";

const NAV_ITEMS: Array<{ id: ScreenId; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: "library", label: "Library", icon: FolderOpen },
  { id: "review", label: "Review", icon: Film },
  { id: "profiles", label: "Profiles", icon: Palette },
  { id: "queue", label: "Queue", icon: ListChecks },
  { id: "settings", label: "Settings", icon: Settings },
];

function StatusBanner() {
  const { error, lowMemoryWarning, loading, refreshAll } = useAppStore();
  if (!error && !lowMemoryWarning && !loading) return null;
  return (
    <div className="px-6 pt-3 flex flex-col gap-2">
      {loading && (
        <div className="px-3 py-2 rounded-md border border-hairline bg-[var(--color-info-bg)] text-[var(--color-info)] text-xs font-mono">
          Syncing state with local Python engine sidecar…
        </div>
      )}
      {lowMemoryWarning && (
        <div className="px-3 py-2 rounded-md border border-hairline bg-[var(--color-warning-bg)] text-[var(--color-warning)] text-xs flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>Low RAM detected (&lt; 2.0 GB free). Close background apps before heavy renders or ONNX jobs.</span>
        </div>
      )}
      {error && (
        <div className="px-3 py-2 rounded-md border border-hairline bg-[var(--color-danger-bg)] text-danger text-xs flex items-center justify-between gap-3">
          <span>Engine connection error: {error}</span>
          <button type="button" className="btn-secondary text-xs py-1 px-2" onClick={refreshAll}>
            Retry
          </button>
        </div>
      )}
    </div>
  );
}

function ReviewScreen() {
  const {
    profiles,
    selectedProfile,
    setSelectedProfile,
    masterStrength,
    setMasterStrength,
    splitPosition,
    setSplitPosition,
    effects,
    toggleEffect,
    setEffectStrength,
  } = useAppStore();

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[1fr_360px] gap-4 p-6 h-full min-h-0">
      {/* Large neutral preview canvas */}
      <section
        aria-label="Video preview"
        className="rounded-lg bg-preview-bg text-[var(--color-preview-text)] flex flex-col overflow-hidden border border-hairline min-h-[420px]"
      >
        <div className="flex items-center justify-between px-4 py-2 bg-preview-surface border-b border-[rgba(255,255,255,0.08)]">
          <span className="font-mono text-xs text-[var(--color-preview-muted)]">
            NEUTRAL PREVIEW CANVAS · SPLIT {splitPosition}%
          </span>
          <span className="font-mono text-xs text-[var(--color-preview-muted)]">
            PROFILE: {selectedProfile.toUpperCase()}
          </span>
        </div>

        <div className="relative flex-1 flex items-center justify-center p-6 select-none">
          <div className="relative w-full max-w-3xl aspect-video bg-preview-surface rounded-sm border border-[rgba(255,255,255,0.12)] overflow-hidden flex items-center justify-center">
            <div className="text-center px-6">
              <p className="text-sm font-medium text-[var(--color-preview-text)]">No clip loaded for review</p>
              <p className="text-xs text-[var(--color-preview-muted)] mt-1">
                Select a video from Library to inspect synced before/after playback.
              </p>
            </div>
            {/* Split divider handle */}
            <div
              className="absolute top-0 bottom-0 w-px bg-[var(--color-preview-text)] pointer-events-none opacity-60"
              style={{ left: `${splitPosition}%` }}
            />
          </div>
        </div>

        <div className="px-4 py-3 bg-preview-surface border-t border-[rgba(255,255,255,0.08)] flex items-center gap-4">
          <button type="button" className="btn-secondary text-xs py-1 px-3 flex items-center gap-1" disabled>
            <Play className="w-3.5 h-3.5" /> Play
          </button>
          <div className="flex-1 flex items-center gap-3">
            <label htmlFor="split-slider" className="font-mono text-xs text-[var(--color-preview-muted)] whitespace-nowrap">
              Before / After
            </label>
            <input
              id="split-slider"
              type="range"
              min={0}
              max={100}
              value={splitPosition}
              onChange={(e) => setSplitPosition(Number(e.target.value))}
              className="w-full accent-[var(--color-brand)]"
            />
          </div>
        </div>
      </section>

      {/* Diagnosis & Controls */}
      <aside className="card-hairline p-4 flex flex-col gap-4 overflow-y-auto">
        <div>
          <p className="mono-label uppercase">Profile</p>
          <div className="flex flex-wrap gap-2 mt-2">
            {(profiles.length ? profiles.map((p) => p.name) : ["natural", "warm_studio", "clean_cinema", "crisp_podcast"]).map(
              (name) => (
                <button
                  key={name}
                  type="button"
                  data-active={selectedProfile === name}
                  onClick={() => setSelectedProfile(name)}
                  className="tab-pill font-mono text-xs"
                >
                  {name}
                </button>
              )
            )}
          </div>
        </div>

        <div className="border-t border-hairline pt-3">
          <div className="flex items-center justify-between">
            <label htmlFor="master-strength" className="mono-label uppercase">
              Master Strength
            </label>
            <span className="font-mono text-xs text-ink">{Math.round(masterStrength * 100)}%</span>
          </div>
          <input
            id="master-strength"
            type="range"
            min={0}
            max={100}
            value={Math.round(masterStrength * 100)}
            onChange={(e) => setMasterStrength(Number(e.target.value) / 100)}
            className="w-full mt-2 accent-[var(--color-brand)]"
          />
        </div>

        <div className="border-t border-hairline pt-3 flex flex-col gap-3">
          <p className="mono-label uppercase">Effects (off by default)</p>
          {effects.map((eff) => (
            <div key={eff.id} className="p-2.5 rounded-md border border-hairline bg-[var(--color-surface-subtle)]">
              <div className="flex items-center justify-between gap-2">
                <span className="text-sm font-medium text-ink">{eff.label}</span>
                <Switch.Root
                  checked={eff.enabled}
                  onCheckedChange={() => toggleEffect(eff.id)}
                  aria-label={`Toggle ${eff.label}`}
                  className="w-9 h-5 rounded-pill border border-hairline-strong bg-canvas data-[state=checked]:bg-ink relative transition-colors"
                >
                  <Switch.Thumb className="block w-3.5 h-3.5 rounded-pill bg-ink data-[state=checked]:bg-cream translate-x-0.5 data-[state=checked]:translate-x-[18px] transition-transform" />
                </Switch.Root>
              </div>
              <p className="text-xs text-muted mt-1">{eff.reason}</p>
              <input
                type="range"
                aria-label={`${eff.label} strength`}
                min={0}
                max={100}
                disabled={!eff.enabled}
                value={Math.round(eff.strength * 100)}
                onChange={(e) => setEffectStrength(eff.id, Number(e.target.value) / 100)}
                className="w-full mt-2 accent-[var(--color-brand)]"
              />
            </div>
          ))}
        </div>
      </aside>
    </div>
  );
}

function LibraryScreen() {
  const { jobs } = useAppStore();
  return (
    <div className="p-6 flex flex-col gap-4">
      <div className="card-hairline p-8 border-dashed border-hairline-strong text-center bg-[var(--color-surface-subtle)]">
        <FolderOpen className="w-8 h-8 mx-auto text-muted" />
        <h2 className="text-base font-medium mt-2">Drop videos or a folder here</h2>
        <p className="text-sm text-muted mt-1">
          Source files are never modified. Enhanced copies are written to <code>E:\CreatorEngine\output</code>.
        </p>
      </div>
      {jobs.length === 0 ? (
        <p className="text-sm text-muted">No clips indexed yet. Enqueue via CLI or drop files above.</p>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
          {jobs.map((job) => (
            <div key={job.id} className="card-hairline p-4">
              <p className="mono-label truncate">{job.id}</p>
              <p className="text-sm font-medium truncate mt-1">{job.source_path}</p>
              <p className="text-xs text-muted mt-1">
                Status: <span className="font-mono">{job.status}</span> · {Math.round(job.progress)}%
              </p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function ProfilesScreen() {
  const { profiles } = useAppStore();
  return (
    <div className="p-6 flex flex-col gap-4">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-medium">Colour Profiles</h2>
          <p className="text-sm text-muted">Create, import, and export JSON grading presets.</p>
        </div>
        <div className="flex gap-2">
          <button type="button" className="btn-secondary" disabled>Import JSON</button>
          <button type="button" className="btn-primary" disabled>New Profile</button>
        </div>
      </div>
      {profiles.length === 0 ? (
        <div className="card-hairline p-6 text-sm text-muted">
          No profiles loaded yet. Connect to the local Python sidecar to view built-in and saved profiles.
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {profiles.map((p) => (
            <div key={p.name} className="card-hairline p-4">
              <div className="flex items-center justify-between">
                <span className="text-sm font-medium">{p.name}</span>
                <span className="mono-label">{p.film_style}</span>
              </div>
              <p className="text-xs text-muted mt-1">{p.description}</p>
              <div className="font-mono text-xs text-muted mt-2">
                contrast {p.contrast} · sat {p.saturation} · rolloff {p.rolloff} · grain {p.grain}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function QueueScreen() {
  const { jobs, cancelJob, resumeJob } = useAppStore();
  return (
    <div className="p-6 flex flex-col gap-3">
      <h2 className="text-lg font-medium">Render Queue</h2>
      {jobs.length === 0 ? (
        <div className="card-hairline p-6 text-sm text-muted">Queue is empty.</div>
      ) : (
        jobs.map((job) => (
          <div key={job.id} className="card-hairline p-4 flex flex-col gap-2">
            <div className="flex items-center justify-between gap-4">
              <div className="min-w-0">
                <p className="text-sm font-medium truncate">{job.source_path}</p>
                <p className="mono-label">
                  {job.id} · {job.status} · {job.stage}
                </p>
              </div>
              <div className="flex gap-2 shrink-0">
                <button type="button" className="btn-secondary text-xs py-1 px-2 flex items-center gap-1" onClick={() => resumeJob(job.id)}>
                  <Play className="w-3.5 h-3.5" /> Resume
                </button>
                <button type="button" className="btn-secondary text-xs py-1 px-2 flex items-center gap-1" disabled>
                  <Pause className="w-3.5 h-3.5" /> Pause
                </button>
                <button type="button" className="btn-secondary text-xs py-1 px-2 flex items-center gap-1" onClick={() => cancelJob(job.id)}>
                  <XCircle className="w-3.5 h-3.5" /> Cancel
                </button>
              </div>
            </div>
            <div className="h-2 rounded-pill bg-hairline overflow-hidden">
              <div className="h-full bg-ink transition-all" style={{ width: `${Math.min(100, Math.max(0, job.progress))}%` }} />
            </div>
            {job.error_message && (
              <p className="text-xs text-danger font-mono">{job.error_message}</p>
            )}
          </div>
        ))
      )}
    </div>
  );
}

function SettingsScreen() {
  const { envInfo } = useAppStore();
  return (
    <div className="p-6 flex flex-col gap-4 max-w-3xl">
      <h2 className="text-lg font-medium">Settings &amp; Hardware</h2>
      <div className="card-hairline p-4 flex flex-col gap-2">
        <p className="mono-label uppercase">Folders</p>
        <p className="text-sm font-mono">Root: E:\CreatorEngine</p>
        <p className="text-sm font-mono">Input: E:\CreatorEngine\input</p>
        <p className="text-sm font-mono">Output: E:\CreatorEngine\output</p>
      </div>
      <div className="card-hairline p-4 flex flex-col gap-2">
        <p className="mono-label uppercase">GPU &amp; System</p>
        {envInfo ? (
          <div className="text-sm font-mono flex flex-col gap-1">
            <span>Python: {envInfo.python.version}</span>
            <span>RAM: {envInfo.ram.available_gb} GB free / {envInfo.ram.total_gb} GB total</span>
            <span>Drive E: {envInfo.disk_e.free_gb} GB free · Project {envInfo.project_size_mb} MB</span>
            {envInfo.gpu.gpus.map((g) => (
              <span key={g.name}>
                GPU: {g.name} ({g.vram_free_mb} / {g.vram_total_mb} MiB, driver {g.driver_version})
              </span>
            ))}
            <span>FFmpeg: {envInfo.ffmpeg.gpl_build ? "GPL (local dev only)" : "LGPL"}</span>
          </div>
        ) : (
          <p className="text-sm text-muted">Hardware info loads when connected to the local engine sidecar.</p>
        )}
      </div>
      <div className="card-hairline p-4 flex flex-col gap-2">
        <p className="mono-label uppercase">Export Presets</p>
        <p className="text-sm text-muted font-mono">reels (9:16) · shorts (9:16) · youtube (16:9) · youtube_4k (16:9) · linkedin (16:9)</p>
      </div>
    </div>
  );
}

export default function App() {
  const { activeScreen, setActiveScreen, refreshAll } = useAppStore();

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  return (
    <MotionConfig reducedMotion="user">
      <div className="min-h-screen flex flex-col bg-canvas text-ink">
        <header className="h-[var(--topbar-height)] px-6 border-b border-hairline flex items-center justify-between gap-4 shrink-0">
          <div className="flex items-center gap-3">
            <div className="w-2.5 h-2.5 rounded-sm bg-brand" aria-hidden="true" />
            <span className="text-base font-medium tracking-tight">Creator Engine</span>
          </div>
          <nav aria-label="Primary" className="flex items-center gap-1.5">
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                type="button"
                data-active={activeScreen === id}
                onClick={() => setActiveScreen(id)}
                className="tab-pill flex items-center gap-1.5"
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{label}</span>
              </button>
            ))}
          </nav>
          <button type="button" className="btn-secondary text-xs py-1.5 px-3 flex items-center gap-1.5" onClick={() => void refreshAll()}>
            <RefreshCw className="w-3.5 h-3.5" />
            Refresh
          </button>
        </header>

        <StatusBanner />

        <main className="flex-1 min-h-0">
          <motion.div
            key={activeScreen}
            initial={{ opacity: 0, y: 4 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.14 }}
            className="h-full"
          >
            {activeScreen === "review" && <ReviewScreen />}
            {activeScreen === "library" && <LibraryScreen />}
            {activeScreen === "profiles" && <ProfilesScreen />}
            {activeScreen === "queue" && <QueueScreen />}
            {activeScreen === "settings" && <SettingsScreen />}
          </motion.div>
        </main>
      </div>
    </MotionConfig>
  );
}
