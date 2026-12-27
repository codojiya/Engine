import React, { useEffect, useState } from "react";
import { MotionConfig, motion } from "framer-motion";
import * as Switch from "@radix-ui/react-switch";
import {
  FolderOpen,
  Film,
  Palette,
  ListChecks,
  Settings,
  RefreshCw,
  Play,
  XCircle,
  ExternalLink,
  Check,
  AlertTriangle,
} from "lucide-react";
import { openInSystem } from "./lib/engine";
import { ScreenId, useAppStore } from "./store/useAppStore";

const NAV_ITEMS: Array<{ id: ScreenId; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: "library", label: "Library", icon: FolderOpen },
  { id: "review", label: "Review", icon: Film },
  { id: "profiles", label: "Profiles", icon: Palette },
  { id: "queue", label: "Queue", icon: ListChecks },
  { id: "settings", label: "Settings", icon: Settings },
];

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

function StatusStrip() {
  const { error, notice, loading, processing, progress, refreshAll, clearNotice } = useAppStore();
  if (!error && !notice && !loading && !processing) return null;
  return (
    <div className="px-8 pt-3 flex flex-col gap-2 shrink-0">
      {loading && (
        <div className="px-3 py-2 rounded-sm border border-hairline bg-[var(--color-info-bg)] text-[var(--color-info)] font-mono text-xs">
          syncing ipc v2 state with local python engine...
        </div>
      )}
      {processing && (
        <div className="px-3 py-2 rounded-sm border border-hairline bg-subtle flex flex-col gap-1.5">
          <div className="flex items-center justify-between font-mono text-xs text-ink">
            <span>
              {progress?.batch_file ? `[${progress.batch_index}/${progress.batch_total}] ${progress.batch_file} · ` : ""}
              stage: {progress?.stage ?? "running"}
              {progress?.frames_done !== undefined && progress?.frames_total !== undefined
                ? ` · ${progress.frames_done}/${progress.frames_total} frames`
                : ""}
              {progress?.fps !== undefined ? ` · ${progress.fps} fps` : ""}
              {progress?.eta_s !== undefined ? ` · eta ${progress.eta_s}s` : ""}
            </span>
            <span>{Math.round(progress?.batch_progress ?? progress?.progress ?? 0)}%</span>
          </div>
          <div className="h-1.5 rounded-pill border border-hairline overflow-hidden bg-canvas">
            <div
              className="h-full bg-brand transition-all duration-150"
              style={{ width: `${Math.min(100, Math.max(2, progress?.batch_progress ?? progress?.progress ?? 2))}%` }}
            />
          </div>
        </div>
      )}
      {notice && !processing && (
        <div className="px-3 py-2 rounded-sm border border-hairline bg-[var(--color-success-bg)] text-success text-xs font-mono flex items-center justify-between gap-3">
          <span className="flex items-center gap-2">
            <Check className="w-3.5 h-3.5 shrink-0" />
            {notice}
          </span>
          <button type="button" className="text-success underline" onClick={clearNotice}>
            dismiss
          </button>
        </div>
      )}
      {error && (
        <div className="px-3 py-2 rounded-sm border border-hairline bg-[var(--color-danger-bg)] text-danger text-xs flex items-center justify-between gap-3">
          <span className="flex items-center gap-2 font-mono">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
            {error}
          </span>
          <button type="button" className="btn-secondary text-xs h-7 px-2.5" onClick={() => void refreshAll()}>
            Retry
          </button>
        </div>
      )}
    </div>
  );
}

function LibraryScreen() {
  const {
    inputFiles,
    outputFiles,
    selectInputClip,
    runBatchInput,
    processing,
    capabilities,
    opts,
  } = useAppStore();
  const [dedupe, setDedupe] = useState(false);

  return (
    <div className="flex flex-col">
      {/* Signature flat orange canvas header block (voltage as canvas, cream pill CTA) */}
      <section className="bg-brand text-cream px-8 py-10 flex flex-col md:flex-row md:items-end justify-between gap-6">
        <div className="max-w-2xl">
          <p className="font-mono text-xs text-cream opacity-85 mb-2">
            offline desktop studio · e:\creatorengine · ipc schema v2
          </p>
          <h1 className="display-lg text-cream">
            Clean, natural video — rendered locally on your hardware.
          </h1>
          <p className="text-sm text-cream opacity-90 mt-3 max-w-xl">
            Originals are never overwritten. Zero cloud uploads, zero telemetry, exact source timestamps and 48 kHz audio preserved.
          </p>
        </div>
        <div className="flex flex-col items-start md:items-end gap-2.5 shrink-0">
          <button
            type="button"
            className="btn-cream-pill"
            disabled={processing || inputFiles.length === 0}
            onClick={() => void runBatchInput(dedupe)}
          >
            Process input batch ({inputFiles.length})
          </button>
          <label className="flex items-center gap-2 font-mono text-xs text-cream opacity-90 cursor-pointer">
            <input
              type="checkbox"
              checked={dedupe}
              onChange={(e) => setDedupe(e.target.checked)}
              className="rounded-xs"
            />
            mode: {opts.mode} · skip sha-256 duplicates
          </label>
        </div>
      </section>

      {/* Hairline-divided capability strip (product-domain accents strictly on domain chips) */}
      {capabilities && (
        <div className="grid grid-cols-2 lg:grid-cols-4 border-b border-hairline bg-canvas">
          <div className="px-8 py-4 border-r border-hairline">
            <span className="domain-chip text-domain-compute border-domain-compute">compute</span>
            <p className="text-sm font-medium mt-2">{capabilities.backends.native_simd_dispatch ?? "portable"}</p>
            <p className="mono-label">{capabilities.cpu_cores_physical}C/{capabilities.cpu_cores_logical}T · native c++</p>
          </div>
          <div className="px-8 py-4 lg:border-r border-hairline">
            <span className="domain-chip text-domain-ai border-domain-ai">ai runtime</span>
            <p className="text-sm font-medium mt-2">{capabilities.directml_available ? "DirectML DX12" : "CPU fallback"}</p>
            <p className="mono-label">{capabilities.gpu.name ?? "no discrete gpu"}</p>
          </div>
          <div className="px-8 py-4 border-r border-hairline border-t lg:border-t-0">
            <span className="domain-chip text-domain-sase border-domain-sase">encoder</span>
            <p className="text-sm font-medium mt-2">{capabilities.encoders.recommended}</p>
            <p className="mono-label">vram {Math.round(capabilities.gpu.vram_free_mb)} / {Math.round(capabilities.gpu.vram_total_mb)} mb</p>
          </div>
          <div className="px-8 py-4 border-t lg:border-t-0">
            <span className="domain-chip text-domain-storage border-domain-storage">local io</span>
            <p className="text-sm font-medium mt-2">E:\CreatorEngine</p>
            <p className="mono-label">{inputFiles.length} inputs · {outputFiles.length} outputs</p>
          </div>
        </div>
      )}

      {/* Real Input & Output Files */}
      <div className="px-8 py-8 grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="card-hairline p-6 flex flex-col gap-3">
          <div className="flex items-center justify-between border-b border-hairline pb-3">
            <div>
              <p className="mono-label">input directory</p>
              <h2 className="text-lg font-medium tracking-tight mt-0.5">Source Clips ({inputFiles.length})</h2>
            </div>
            <button type="button" className="btn-secondary text-xs h-8" onClick={() => void openInSystem("E:\\CreatorEngine\\input")}>
              <ExternalLink className="w-3.5 h-3.5 inline mr-1" /> Open
            </button>
          </div>
          {inputFiles.length === 0 ? (
            <p className="text-sm text-muted py-6">
              Place video files in <span className="font-mono text-xs">E:\CreatorEngine\input</span> and click Refresh.
            </p>
          ) : (
            <div className="flex flex-col divide-y divide-hairline">
              {inputFiles.map((f) => (
                <div key={f.path} className="py-3 flex items-center justify-between gap-3">
                  <div className="min-w-0">
                    <p className="text-sm font-medium truncate">{f.name}</p>
                    <p className="mono-label truncate">{formatBytes(f.size_bytes)} · read-only source</p>
                  </div>
                  <button
                    type="button"
                    className="btn-secondary text-xs h-8 shrink-0"
                    onClick={() => void selectInputClip(f)}
                  >
                    Open in Review
                  </button>
                </div>
              ))}
            </div>
          )}
        </section>

        <section className="card-hairline p-6 flex flex-col gap-3">
          <div className="flex items-center justify-between border-b border-hairline pb-3">
            <div>
              <p className="mono-label">output directory</p>
              <h2 className="text-lg font-medium tracking-tight mt-0.5">Enhanced Renders ({outputFiles.length})</h2>
            </div>
            <button type="button" className="btn-secondary text-xs h-8" onClick={() => void openInSystem("E:\\CreatorEngine\\output")}>
              <ExternalLink className="w-3.5 h-3.5 inline mr-1" /> Open
            </button>
          </div>
          {outputFiles.length === 0 ? (
            <p className="text-sm text-muted py-6">
              Rendered clips appear in <span className="font-mono text-xs">E:\CreatorEngine\output</span>.
            </p>
          ) : (
            <div className="flex flex-col divide-y divide-hairline max-h-[380px] overflow-y-auto pr-1">
              {outputFiles.map((f) => (
                <div key={f.path} className="py-2.5 flex items-center justify-between gap-3">
                  <div className="min-w-0">
                    <p className="text-sm font-medium truncate">{f.name}</p>
                    <p className="mono-label">{formatBytes(f.size_bytes)}</p>
                  </div>
                  <button
                    type="button"
                    className="btn-secondary text-xs h-8 shrink-0"
                    onClick={() => void openInSystem(f.path)}
                  >
                    Play
                  </button>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}

function ReviewScreen() {
  const {
    inputFiles,
    outputFiles,
    selectedInput,
    selectedCompareOutput,
    selectInputClip,
    selectCompareOutput,
    analysis,
    origPreview,
    enhPreview,
    frameIndex,
    loadPreviewFrame,
    splitPosition,
    setSplitPosition,
    modes,
    cinemaPresets,
    exportPresets,
    opts,
    setOpt,
    runProcessSelected,
    processing,
    lastReport,
  } = useAppStore();

  const totalFrames = origPreview?.total_frames ?? analysis?.media.nb_frames ?? 1;
  const activeModeSpec = modes.find((m) => m.name === opts.mode);

  return (
    <div className="grid grid-cols-1 xl:grid-cols-[1fr_380px] gap-4 p-6 h-full min-h-0">
      {/* Neutral matte preview canvas (zero orange bounce for accurate colour judgement) */}
      <section
        aria-label="Video preview"
        className="rounded-lg bg-preview-bg text-[var(--color-preview-text)] flex flex-col overflow-hidden border border-preview-border min-h-[480px]"
      >
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5 bg-preview-surface border-b border-preview-border">
          <div className="flex items-center gap-2 min-w-0">
            <select
              aria-label="Select source clip"
              className="bg-preview-bg text-[var(--color-preview-text)] border border-preview-border rounded-xs px-2 py-1 font-mono text-xs max-w-[230px]"
              value={selectedInput?.path ?? ""}
              onChange={(e) => {
                const hit = inputFiles.find((f) => f.path === e.target.value);
                if (hit) void selectInputClip(hit);
              }}
            >
              {inputFiles.length === 0 && <option value="">no input clips</option>}
              {inputFiles.map((f) => (
                <option key={f.path} value={f.path}>{f.name}</option>
              ))}
            </select>
            <span className="font-mono text-xs text-[var(--color-preview-muted)]">vs</span>
            <select
              aria-label="Select output comparison clip"
              className="bg-preview-bg text-[var(--color-preview-text)] border border-preview-border rounded-xs px-2 py-1 font-mono text-xs max-w-[250px]"
              value={selectedCompareOutput?.path ?? ""}
              onChange={(e) => {
                const hit = outputFiles.find((f) => f.path === e.target.value) ?? null;
                void selectCompareOutput(hit);
              }}
            >
              <option value="">none (original only)</option>
              {outputFiles.map((f) => (
                <option key={f.path} value={f.path}>{f.name}</option>
              ))}
            </select>
          </div>
          <span className="font-mono text-xs text-[var(--color-preview-muted)]">
            {analysis
              ? `${analysis.media.width}x${analysis.media.height} · ${analysis.media.fps.toFixed(2)} fps · ${analysis.media.color_space}`
              : "neutral stage · split " + splitPosition + "%"}
          </span>
        </div>

        {/* Real decoded frame-by-frame before/after split canvas */}
        <div className="relative flex-1 flex items-center justify-center p-4 select-none overflow-hidden">
          {origPreview ? (
            <div className="relative inline-block max-h-[520px] border border-preview-border rounded-sm overflow-hidden bg-preview-bg">
              <img
                src={origPreview.data_url}
                alt="Original frame"
                className="block max-h-[516px] w-auto object-contain"
                draggable={false}
              />
              {enhPreview && (
                <img
                  src={enhPreview.data_url}
                  alt="Enhanced frame"
                  className="absolute inset-0 w-full h-full object-contain pointer-events-none"
                  style={{ clipPath: `inset(0 0 0 ${splitPosition}%)` }}
                  draggable={false}
                />
              )}
              {enhPreview && (
                <>
                  <div
                    className="absolute top-0 bottom-0 w-px bg-[var(--color-preview-text)] pointer-events-none"
                    style={{ left: `${splitPosition}%` }}
                  />
                  <span className="absolute top-2 left-2 px-1.5 py-0.5 rounded-xs bg-preview-bg font-mono text-[10px] text-[var(--color-preview-text)] opacity-85">
                    original
                  </span>
                  <span className="absolute top-2 right-2 px-1.5 py-0.5 rounded-xs bg-preview-bg font-mono text-[10px] text-[var(--color-preview-text)] opacity-85">
                    enhanced
                  </span>
                </>
              )}
            </div>
          ) : (
            <div className="text-center px-6">
              <p className="text-sm font-medium text-[var(--color-preview-text)]">No clip loaded</p>
              <p className="text-xs text-[var(--color-preview-muted)] mt-1 font-mono">
                connect via desktop shell or choose a file from library
              </p>
            </div>
          )}
        </div>

        {/* Scrubber & Split Controls */}
        <div className="px-4 py-3 bg-preview-surface border-t border-preview-border flex flex-col gap-2.5">
          <div className="flex items-center gap-3">
            <label htmlFor="frame-scrubber" className="font-mono text-xs text-[var(--color-preview-muted)] w-28 shrink-0">
              frame {frameIndex}/{Math.max(0, totalFrames - 1)}
            </label>
            <input
              id="frame-scrubber"
              type="range"
              min={0}
              max={Math.max(0, totalFrames - 1)}
              value={frameIndex}
              disabled={!origPreview}
              onChange={(e) => void loadPreviewFrame(Number(e.target.value))}
              className="w-full accent-[var(--color-brand)]"
            />
            {selectedCompareOutput && (
              <button
                type="button"
                className="px-2.5 py-1 rounded-md border border-preview-border bg-preview-bg text-[var(--color-preview-text)] text-xs font-mono shrink-0"
                onClick={() => void openInSystem(selectedCompareOutput.path)}
              >
                <Play className="w-3 h-3 inline mr-1" /> Play
              </button>
            )}
          </div>
          <div className="flex items-center gap-3">
            <label htmlFor="split-slider" className="font-mono text-xs text-[var(--color-preview-muted)] w-28 shrink-0">
              split {splitPosition}%
            </label>
            <input
              id="split-slider"
              type="range"
              min={0}
              max={100}
              value={splitPosition}
              disabled={!enhPreview}
              onChange={(e) => setSplitPosition(Number(e.target.value))}
              className="w-full accent-[var(--color-brand)]"
            />
          </div>
        </div>
      </section>

      {/* Right Control Inspector (hairline-only, exact binary radii) */}
      <aside className="card-hairline p-5 flex flex-col gap-4 overflow-y-auto">
        <div>
          <p className="mono-label">processing mode</p>
          <div className="flex flex-wrap gap-1.5 mt-2">
            {(modes.length > 0
              ? modes.map((m) => ({ name: m.name, label: m.label }))
              : [
                  { name: "auto_enhance", label: "Auto Enhance" },
                  { name: "creator", label: "Creator" },
                  { name: "cinematic", label: "Cinematic" },
                  { name: "custom", label: "Custom" },
                ]
            ).map((m) => (
              <button
                key={m.name}
                type="button"
                data-active={opts.mode === m.name}
                onClick={() => setOpt("mode", m.name)}
                className="tab-pill text-xs px-3 h-8"
              >
                {m.label}
              </button>
            ))}
          </div>
          {activeModeSpec && (
            <p className="text-xs text-muted mt-2 leading-relaxed">{activeModeSpec.description}</p>
          )}
          {activeModeSpec && (
            <div className="flex flex-wrap gap-1.5 mt-2">
              <span className="domain-chip text-domain-compute border-domain-compute">
                {opts.backend}
              </span>
              <span className={`domain-chip ${activeModeSpec.uses_segmentation ? "text-domain-ai border-domain-ai" : "text-muted"}`}>
                seg: {activeModeSpec.uses_segmentation ? activeModeSpec.seg_backend : "off"}
              </span>
              <span className={`domain-chip ${activeModeSpec.uses_depth ? "text-domain-ai border-domain-ai" : "text-muted"}`}>
                depth: {activeModeSpec.uses_depth ? "midas" : "off"}
              </span>
            </div>
          )}
        </div>

        <div className="border-t border-hairline pt-3 flex flex-col gap-3">
          {opts.mode === "custom" && (
            <>
              <label className="flex flex-col gap-1">
                <span className="mono-label">cinema preset</span>
                <select
                  className="input-flat font-mono text-xs h-9"
                  value={opts.cinemaPreset}
                  onChange={(e) => setOpt("cinemaPreset", e.target.value)}
                >
                  <option value="none">none (phase 5 native)</option>
                  {cinemaPresets.map((p) => (
                    <option key={p} value={p}>{p}</option>
                  ))}
                </select>
              </label>

              <div className="grid grid-cols-2 gap-2">
                <label className="flex flex-col gap-1">
                  <span className="mono-label">segmentation</span>
                  <select
                    className="input-flat font-mono text-xs h-9"
                    value={opts.segBackend}
                    onChange={(e) => setOpt("segBackend", e.target.value)}
                  >
                    <option value="pphumanseg">pphumanseg</option>
                    <option value="modnet">modnet</option>
                  </select>
                </label>
                <label className="flex flex-col gap-1">
                  <span className="mono-label">neural denoise</span>
                  <select
                    className="input-flat font-mono text-xs h-9"
                    value={opts.neuralMode}
                    onChange={(e) => setOpt("neuralMode", e.target.value)}
                  >
                    <option value="off">off (default)</option>
                    <option value="auto">auto (&gt;=1.50)</option>
                    <option value="dncnn">dncnn</option>
                    <option value="scunet">scunet (cpu)</option>
                  </select>
                </label>
              </div>

              <label className="flex items-center justify-between text-sm">
                <span>Depth-guided background blur</span>
                <Switch.Root
                  checked={opts.depthBlur}
                  onCheckedChange={(v) => setOpt("depthBlur", v)}
                  className="w-9 h-5 rounded-pill border border-hairline-strong bg-canvas data-[state=checked]:bg-brand relative"
                >
                  <Switch.Thumb className="block w-3.5 h-3.5 rounded-pill bg-ink data-[state=checked]:bg-cream translate-x-0.5 data-[state=checked]:translate-x-[18px] transition-transform" />
                </Switch.Root>
              </label>

              <label className="flex items-center justify-between text-sm">
                <span>Motion deblur (confidence-gated)</span>
                <Switch.Root
                  checked={opts.enableDeblur}
                  onCheckedChange={(v) => setOpt("enableDeblur", v)}
                  className="w-9 h-5 rounded-pill border border-hairline-strong bg-canvas data-[state=checked]:bg-brand relative"
                >
                  <Switch.Thumb className="block w-3.5 h-3.5 rounded-pill bg-ink data-[state=checked]:bg-cream translate-x-0.5 data-[state=checked]:translate-x-[18px] transition-transform" />
                </Switch.Root>
              </label>
            </>
          )}

          <div className="grid grid-cols-2 gap-2">
            <label className="flex flex-col gap-1">
              <span className="mono-label">export preset</span>
              <select
                className="input-flat font-mono text-xs h-9"
                value={opts.exportPreset}
                onChange={(e) => setOpt("exportPreset", e.target.value)}
              >
                {(exportPresets.length > 0 ? exportPresets.map((p) => p.name) : ["default_h264", "reels", "shorts", "youtube", "youtube_4k", "linkedin"]).map((name) => (
                  <option key={name} value={name}>{name}</option>
                ))}
              </select>
            </label>
            <label className="flex flex-col gap-1">
              <span className="mono-label">reframe</span>
              <select
                className="input-flat font-mono text-xs h-9"
                value={opts.reframe}
                onChange={(e) => setOpt("reframe", e.target.value)}
              >
                <option value="source">source</option>
                <option value="9:16">9:16 vertical</option>
                <option value="16:9">16:9 landscape</option>
              </select>
            </label>
          </div>

          <label className="flex items-center justify-between text-sm">
            <span>Subject lock &amp; stabilize</span>
            <Switch.Root
              checked={opts.subjectLock}
              onCheckedChange={(v) => setOpt("subjectLock", v)}
              className="w-9 h-5 rounded-pill border border-hairline-strong bg-canvas data-[state=checked]:bg-brand relative"
            >
              <Switch.Thumb className="block w-3.5 h-3.5 rounded-pill bg-ink data-[state=checked]:bg-cream translate-x-0.5 data-[state=checked]:translate-x-[18px] transition-transform" />
            </Switch.Root>
          </label>

          {opts.subjectLock && (
            <div className="grid grid-cols-2 gap-2">
              <select
                aria-label="Lock mode"
                className="input-flat font-mono text-xs h-9"
                value={opts.lockMode}
                onChange={(e) => setOpt("lockMode", e.target.value)}
              >
                <option value="cinematic_follow">cinematic_follow</option>
                <option value="face_lock">face_lock</option>
                <option value="body_lock">body_lock</option>
              </select>
              <select
                aria-label="Framing preset"
                className="input-flat font-mono text-xs h-9"
                value={opts.framingPreset}
                onChange={(e) => setOpt("framingPreset", e.target.value)}
              >
                <option value="chest_up">chest_up</option>
                <option value="medium_close_up">medium_close_up</option>
                <option value="full_body">full_body</option>
              </select>
            </div>
          )}

          <label className="flex items-center justify-between text-sm">
            <span>Blurred vertical padding (opt-in)</span>
            <Switch.Root
              checked={opts.padVertical}
              onCheckedChange={(v) => setOpt("padVertical", v)}
              className="w-9 h-5 rounded-pill border border-hairline-strong bg-canvas data-[state=checked]:bg-brand relative"
            >
              <Switch.Thumb className="block w-3.5 h-3.5 rounded-pill bg-ink data-[state=checked]:bg-cream translate-x-0.5 data-[state=checked]:translate-x-[18px] transition-transform" />
            </Switch.Root>
          </label>

          <label className="flex items-center justify-between text-sm">
            <span>Audio cleanup (48 kHz preserved)</span>
            <Switch.Root
              checked={opts.enableAudioCleanup}
              onCheckedChange={(v) => setOpt("enableAudioCleanup", v)}
              className="w-9 h-5 rounded-pill border border-hairline-strong bg-canvas data-[state=checked]:bg-brand relative"
            >
              <Switch.Thumb className="block w-3.5 h-3.5 rounded-pill bg-ink data-[state=checked]:bg-cream translate-x-0.5 data-[state=checked]:translate-x-[18px] transition-transform" />
            </Switch.Root>
          </label>

          <div>
            <div className="flex items-center justify-between">
              <span className="mono-label">quality (cq/crf)</span>
              <span className="font-mono text-xs text-ink">{opts.cq}</span>
            </div>
            <input
              type="range"
              min={14}
              max={28}
              value={opts.cq}
              onChange={(e) => setOpt("cq", Number(e.target.value))}
              className="w-full mt-1 accent-[var(--color-brand)]"
            />
          </div>

          <label className="flex flex-col gap-1">
            <span className="mono-label">reference match image (optional)</span>
            <input
              type="text"
              placeholder="E:\CreatorEngine\data\profiles\ref.png"
              className="input-flat font-mono text-xs h-9"
              value={opts.matchRef}
              onChange={(e) => setOpt("matchRef", e.target.value)}
            />
          </label>
        </div>

        <button
          type="button"
          className="btn-primary w-full mt-1"
          disabled={processing || !selectedInput}
          onClick={() => void runProcessSelected()}
        >
          {processing ? "Processing…" : "Process Clip"}
        </button>

        {lastReport && (
          <div className="border-t border-hairline pt-3 font-mono text-xs text-muted flex flex-col gap-1">
            <span className="text-ink">last run · {lastReport.mode} · {lastReport.encoder_used}</span>
            <span>frames {lastReport.frames_output}/{lastReport.frames_source} ({lastReport.frame_count_exact ? "exact" : "mismatch"})</span>
            <span>{lastReport.processing_fps} fps · {lastReport.peak_vram_mb} mb vram · {lastReport.audio_sample_rate_out ?? "no audio"} hz</span>
            <span>matte: {lastReport.virtual_cinematographer.matte_provider} · depth: {lastReport.virtual_cinematographer.depth_provider}</span>
            {lastReport.framing.crop_quality_warnings.map((w) => (
              <span key={w} className="text-warning">{w}</span>
            ))}
          </div>
        )}
      </aside>
    </div>
  );
}

function ProfilesScreen() {
  const { cinemaPresets, exportPresets, profiles, setOpt, setActiveScreen } = useAppStore();
  return (
    <div className="p-8 flex flex-col gap-8 max-w-6xl">
      <div>
        <p className="mono-label">adaptive cinematography &amp; export</p>
        <h2 className="display-md mt-1">Profiles &amp; Presets</h2>
      </div>

      <section>
        <p className="mono-label mb-3">cinema presets (phase 7 native c++ compositor)</p>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 border-t border-l border-hairline">
          {cinemaPresets.map((name) => (
            <div key={name} className="p-6 border-r border-b border-hairline bg-canvas flex flex-col justify-between gap-3">
              <div>
                <span className="domain-chip text-domain-ai border-domain-ai">2d matte</span>
                <p className="text-base font-medium mt-2">{name}</p>
              </div>
              <button
                type="button"
                className="btn-secondary text-xs h-8 self-start"
                onClick={() => {
                  setOpt("mode", "custom");
                  setOpt("cinemaPreset", name);
                  setActiveScreen("review");
                }}
              >
                Load in Review
              </button>
            </div>
          ))}
        </div>
      </section>

      <section>
        <p className="mono-label mb-3">export presets</p>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 border-t border-l border-hairline">
          {exportPresets.map((ep) => (
            <div key={ep.name} className="p-5 border-r border-b border-hairline bg-canvas flex flex-col gap-1">
              <p className="text-sm font-medium">{ep.name}</p>
              <p className="mono-label">
                {ep.width > 0 ? `${ep.width}x${ep.height}` : "source"} · {ep.aspect_label} · cq {ep.cq_or_crf} · {ep.audio_bitrate}
              </p>
            </div>
          ))}
        </div>
      </section>

      {profiles.length > 0 && (
        <section>
          <p className="mono-label mb-3">saved colour profiles</p>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {profiles.map((p) => (
              <div key={p.name} className="card-hairline p-4">
                <div className="flex items-center justify-between">
                  <span className="text-sm font-medium">{p.name}</span>
                  <span className="mono-label">{p.film_style}</span>
                </div>
                <p className="text-xs text-muted mt-1">{p.description}</p>
                <p className="mono-label mt-2">
                  contrast {p.contrast} · sat {p.saturation} · rolloff {p.rolloff} · skin {p.skin_protect}
                </p>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}

function QueueScreen() {
  const { jobs, cancelJob, resumeJob } = useAppStore();
  const [filter, setFilter] = useState("all");
  const filtered = filter === "all" ? jobs : jobs.filter((j) => j.status === filter);

  return (
    <div className="p-8 flex flex-col gap-4 max-w-5xl">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="mono-label">sqlite job store · persistent history</p>
          <h2 className="display-md mt-1">Render Queue ({jobs.length})</h2>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {["all", "completed", "running", "cancelled", "flagged", "failed"].map((st) => (
            <button
              key={st}
              type="button"
              data-active={filter === st}
              onClick={() => setFilter(st)}
              className="tab-pill text-xs h-8 px-3 font-mono"
            >
              {st}
            </button>
          ))}
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="card-hairline p-6 text-sm text-muted">No jobs match filter <span className="font-mono">{filter}</span>.</div>
      ) : (
        <div className="flex flex-col gap-2.5">
          {filtered.map((job) => (
            <div key={job.id} className="card-hairline p-4 flex flex-col gap-2">
              <div className="flex items-center justify-between gap-4">
                <div className="min-w-0">
                  <p className="text-sm font-medium truncate">{job.source_path}</p>
                  <p className="mono-label truncate">
                    {job.id} · {job.status} · {job.stage} · {Math.round(job.progress)}%
                  </p>
                </div>
                <div className="flex gap-1.5 shrink-0">
                  {job.output_path && job.status === "completed" && (
                    <button type="button" className="btn-secondary text-xs h-8 px-2.5" onClick={() => void openInSystem(job.output_path!)}>
                      <ExternalLink className="w-3.5 h-3.5 inline mr-1" /> Open
                    </button>
                  )}
                  {(job.status === "failed" || job.status === "cancelled" || job.status === "pending") && (
                    <button type="button" className="btn-secondary text-xs h-8 px-2.5" onClick={() => void resumeJob(job.id)}>
                      <Play className="w-3.5 h-3.5 inline mr-1" /> Resume
                    </button>
                  )}
                  {(job.status === "running" || job.status === "pending") && (
                    <button type="button" className="btn-secondary text-xs h-8 px-2.5" onClick={() => void cancelJob(job.id)}>
                      <XCircle className="w-3.5 h-3.5 inline mr-1" /> Cancel
                    </button>
                  )}
                </div>
              </div>
              <div className="h-1.5 rounded-pill border border-hairline overflow-hidden bg-canvas">
                <div className="h-full bg-brand transition-all" style={{ width: `${Math.min(100, Math.max(0, job.progress))}%` }} />
              </div>
              {job.error_message && <p className="text-xs text-danger font-mono">{job.error_message}</p>}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function SettingsScreen() {
  const { settings, capabilities, saveSettingsPatch, resetSettingsAll } = useAppStore();
  const [draftMode, setDraftMode] = useState(settings?.mode ?? "auto_enhance");
  const [draftCq, setDraftCq] = useState(settings?.nvenc_cq ?? 18);
  const [draftExport, setDraftExport] = useState(settings?.export_preset ?? "default_h264");
  const [draftPad, setDraftPad] = useState(settings?.pad_on_tight_reframe ?? false);
  const [draftAudio, setDraftAudio] = useState(settings?.enable_audio_cleanup ?? true);

  useEffect(() => {
    if (!settings) return;
    setDraftMode(settings.mode);
    setDraftCq(settings.nvenc_cq);
    setDraftExport(settings.export_preset);
    setDraftPad(settings.pad_on_tight_reframe);
    setDraftAudio(settings.enable_audio_cleanup);
  }, [settings]);

  return (
    <div className="p-8 flex flex-col gap-6 max-w-4xl">
      <div>
        <p className="mono-label">persistent local configuration · e:\creatorengine\data\settings.json</p>
        <h2 className="display-md mt-1">Settings &amp; Hardware</h2>
      </div>

      <section className="card-hairline p-6 flex flex-col gap-4">
        <p className="mono-label">default pipeline settings</p>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <label className="flex flex-col gap-1">
            <span className="mono-label">default mode</span>
            <select className="input-flat font-mono text-xs" value={draftMode} onChange={(e) => setDraftMode(e.target.value)}>
              <option value="auto_enhance">auto_enhance</option>
              <option value="creator">creator</option>
              <option value="cinematic">cinematic</option>
              <option value="custom">custom</option>
            </select>
          </label>
          <label className="flex flex-col gap-1">
            <span className="mono-label">default export</span>
            <select className="input-flat font-mono text-xs" value={draftExport} onChange={(e) => setDraftExport(e.target.value)}>
              <option value="default_h264">default_h264</option>
              <option value="reels">reels</option>
              <option value="shorts">shorts</option>
              <option value="youtube">youtube</option>
              <option value="youtube_4k">youtube_4k</option>
              <option value="linkedin">linkedin</option>
            </select>
          </label>
          <label className="flex flex-col gap-1">
            <span className="mono-label">default cq/crf</span>
            <input type="number" min={10} max={35} className="input-flat font-mono text-xs" value={draftCq} onChange={(e) => setDraftCq(Number(e.target.value))} />
          </label>
        </div>

        <div className="flex flex-wrap gap-6 pt-1">
          <label className="flex items-center gap-2 text-sm">
            <input type="checkbox" checked={draftAudio} onChange={(e) => setDraftAudio(e.target.checked)} />
            Clean audio (48 kHz preserved)
          </label>
          <label className="flex items-center gap-2 text-sm">
            <input type="checkbox" checked={draftPad} onChange={(e) => setDraftPad(e.target.checked)} />
            Blurred vertical padding on tight 9:16
          </label>
        </div>

        <div className="flex gap-2 pt-2 border-t border-hairline">
          <button
            type="button"
            className="btn-primary"
            onClick={() =>
              void saveSettingsPatch({
                mode: draftMode,
                export_preset: draftExport,
                nvenc_cq: draftCq,
                enable_audio_cleanup: draftAudio,
                pad_on_tight_reframe: draftPad,
              })
            }
          >
            Save Settings
          </button>
          <button type="button" className="btn-secondary" onClick={() => void resetSettingsAll()}>
            Reset Defaults
          </button>
        </div>
      </section>

      <section className="card-hairline p-6 flex flex-col gap-2">
        <p className="mono-label">runtime capabilities &amp; packaging notes</p>
        {capabilities ? (
          <div className="font-mono text-xs text-ink-soft flex flex-col gap-1.5">
            <span>os: {capabilities.os} · python {capabilities.python}</span>
            <span>ram: {capabilities.ram_available_gb} GB free / {capabilities.ram_total_gb} GB total</span>
            <span>gpu: {capabilities.gpu.name ?? "none"} ({capabilities.gpu.vram_free_mb} / {capabilities.gpu.vram_total_mb} mb, driver {capabilities.gpu.driver_version})</span>
            <span>simd: {capabilities.backends.native_simd_dispatch} · dll deps: {capabilities.backends.native_dll_external_deps.join(", ")}</span>
            <span>encoders: h264_nvenc={String(capabilities.encoders.h264_nvenc)} · hevc_nvenc={String(capabilities.encoders.hevc_nvenc)} · recommended={capabilities.encoders.recommended}</span>
            <span>onnxruntime: {capabilities.onnxruntime_providers.join(", ") || "not installed"}</span>
            <span>models: pphumanseg={String(capabilities.models_cinematography.pphumanseg_available)} · modnet={String(capabilities.models_cinematography.modnet_available)} · midas={String(capabilities.models_cinematography.midas_small_available)} · dncnn={String(capabilities.models_neural_restoration.dncnn_available)}</span>
            <div className="pt-2 mt-1 border-t border-hairline flex flex-col gap-1 text-muted">
              {capabilities.packaging_notes.map((n) => (
                <span key={n}>· {n}</span>
              ))}
            </div>
          </div>
        ) : (
          <p className="text-sm text-muted">Connect inside the desktop shell to read live hardware capabilities.</p>
        )}
      </section>
    </div>
  );
}

export default function App() {
  const { activeScreen, setActiveScreen, refreshAll, connected } = useAppStore();

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  return (
    <MotionConfig reducedMotion="user">
      <div className="min-h-screen flex flex-col bg-canvas text-ink">
        <header className="h-[var(--topbar-height)] px-8 border-b border-hairline flex items-center justify-between gap-4 shrink-0 bg-canvas">
          <div className="flex items-center gap-2.5">
            <div className="w-3 h-3 rounded-xs bg-brand" aria-hidden="true" />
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

          <div className="flex items-center gap-3">
            <span className={`font-mono text-xs ${connected ? "text-success" : "text-nav-muted"}`}>
              {connected ? "ipc v2 · online" : "standalone preview"}
            </span>
            <button type="button" className="btn-secondary text-xs h-8 px-3 flex items-center gap-1.5" onClick={() => void refreshAll()}>
              <RefreshCw className="w-3.5 h-3.5" />
              Refresh
            </button>
          </div>
        </header>

        <StatusStrip />

        <main className="flex-1 min-h-0">
          <motion.div
            key={activeScreen}
            initial={{ opacity: 0, y: 3 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.12 }}
            className="h-full"
          >
            {activeScreen === "library" && <LibraryScreen />}
            {activeScreen === "review" && <ReviewScreen />}
            {activeScreen === "profiles" && <ProfilesScreen />}
            {activeScreen === "queue" && <QueueScreen />}
            {activeScreen === "settings" && <SettingsScreen />}
          </motion.div>
        </main>
      </div>
    </MotionConfig>
  );
}
