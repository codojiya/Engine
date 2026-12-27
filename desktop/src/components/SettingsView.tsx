import React, { useEffect, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  Copy,
  FolderOpen,
  Moon,
  RefreshCw,
  Sun,
} from "lucide-react";
import { useAppStore } from "../store/useAppStore";
import { openInSystem, pickFolder } from "../lib/engine";
import { EXPORT_PRESET_LABELS, MODE_LABELS, formatQualityLabel } from "../lib/labels";

export function SettingsView() {
  const {
    theme,
    setTheme,
    settings,
    capabilities,
    runtimeStatus,
    diagnostics,
    loadDiagnostics,
    saveSettingsPatch,
    resetSettingsAll,
    initialize,
    listenerReady,
    listenerWarning,
  } = useAppStore();

  const [draftMode, setDraftMode] = useState(settings?.mode ?? "auto_enhance");
  const [draftExport, setDraftExport] = useState(settings?.export_preset ?? "default_h264");
  const [draftCq, setDraftCq] = useState(settings?.nvenc_cq ?? 18);
  const [draftOutDir, setDraftOutDir] = useState(settings?.output_dir ?? "");
  const [draftAudio, setDraftAudio] = useState(settings?.enable_audio_cleanup ?? true);
  const [draftDedupe, setDraftDedupe] = useState(settings?.dedupe_batch_by_hash ?? false);
  const [draftPad, setDraftPad] = useState(settings?.pad_on_tight_reframe ?? false);
  const [showDiag, setShowDiag] = useState(false);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!settings) return;
    setDraftMode(settings.mode);
    setDraftExport(settings.export_preset);
    setDraftCq(settings.nvenc_cq);
    setDraftOutDir(settings.output_dir);
    setDraftAudio(settings.enable_audio_cleanup);
    setDraftDedupe(settings.dedupe_batch_by_hash);
    setDraftPad(settings.pad_on_tight_reframe);
  }, [settings]);

  useEffect(() => {
    if (showDiag) {
      void loadDiagnostics();
    }
  }, [showDiag, loadDiagnostics]);

  const copyDiagnostics = async () => {
    const payload = JSON.stringify(
      {
        runtimeStatus,
        listenerReady,
        listenerWarning,
        capabilities,
        recentLogs: diagnostics?.recent_logs?.slice(0, 15) ?? [],
      },
      null,
      2
    );
    try {
      await navigator.clipboard.writeText(payload);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore clipboard errors
    }
  };

  return (
    <div className="h-full overflow-y-auto p-6 bg-subtle">
      <div className="max-w-3xl mx-auto flex flex-col gap-5">
        <div>
          <h1 className="text-[18px] font-medium text-ink">Settings &amp; Preferences</h1>
          <p className="text-[12px] text-muted mt-0.5">
            All processing and preferences stay locally on your PC.
          </p>
        </div>

        {/* Appearance */}
        <section className="ce-panel p-5 flex items-center justify-between gap-4">
          <div>
            <h2 className="text-[13.5px] font-medium text-ink">Appearance</h2>
            <p className="text-[12px] text-muted mt-0.5">
              Choose between light workspace chrome and dark studio mode.
            </p>
          </div>
          <div className="ce-seg">
            <button
              type="button"
              data-active={theme === "light"}
              onClick={() => setTheme("light")}
              className="ce-seg-item inline-flex items-center gap-1.5"
            >
              <Sun className="w-3.5 h-3.5" />
              Light
            </button>
            <button
              type="button"
              data-active={theme === "dark"}
              onClick={() => setTheme("dark")}
              className="ce-seg-item inline-flex items-center gap-1.5"
            >
              <Moon className="w-3.5 h-3.5" />
              Dark
            </button>
          </div>
        </section>

        {/* Export Defaults */}
        <section className="ce-panel p-5 flex flex-col gap-4">
          <div>
            <h2 className="text-[13.5px] font-medium text-ink">Defaults</h2>
            <p className="text-[12px] text-muted mt-0.5">
              Starting settings used whenever you open Creator Engine.
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <label className="flex flex-col gap-1">
              <span className="text-[12px] text-ink-soft">Default look</span>
              <select
                className="ce-input"
                value={draftMode}
                onChange={(e) => setDraftMode(e.target.value)}
              >
                {Object.entries(MODE_LABELS).map(([k, info]) => (
                  <option key={k} value={k}>
                    {info.label}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex flex-col gap-1">
              <span className="text-[12px] text-ink-soft">Default format</span>
              <select
                className="ce-input"
                value={draftExport}
                onChange={(e) => setDraftExport(e.target.value)}
              >
                {Object.entries(EXPORT_PRESET_LABELS).map(([k, info]) => (
                  <option key={k} value={k}>
                    {info.label}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex flex-col gap-1">
              <span className="text-[12px] text-ink-soft">
                Export quality ({formatQualityLabel(draftCq)})
              </span>
              <input
                type="range"
                min={14}
                max={26}
                step={1}
                value={draftCq}
                onChange={(e) => setDraftCq(Number(e.target.value))}
                className="ce-slider mt-2"
              />
            </label>
          </div>

          <div className="flex flex-col gap-1">
            <span className="text-[12px] text-ink-soft">Default output folder</span>
            <div className="flex gap-2">
              <input
                type="text"
                className="ce-input mono-meta text-[11.5px]"
                value={draftOutDir}
                onChange={(e) => setDraftOutDir(e.target.value)}
              />
              <button
                type="button"
                className="ce-btn-secondary shrink-0"
                onClick={async () => {
                  const f = await pickFolder("Select Default Output Folder");
                  if (f) setDraftOutDir(f);
                }}
              >
                <FolderOpen className="w-3.5 h-3.5" />
                Browse
              </button>
            </div>
          </div>

          <div className="flex flex-col gap-2 pt-1">
            <label className="flex items-center gap-2 text-[12.5px] text-ink cursor-pointer">
              <input
                type="checkbox"
                checked={draftAudio}
                onChange={(e) => setDraftAudio(e.target.checked)}
              />
              Clean up audio automatically
            </label>
            <label className="flex items-center gap-2 text-[12.5px] text-ink cursor-pointer">
              <input
                type="checkbox"
                checked={draftDedupe}
                onChange={(e) => setDraftDedupe(e.target.checked)}
              />
              Skip duplicate videos during batch export
            </label>
            <label className="flex items-center gap-2 text-[12.5px] text-ink cursor-pointer">
              <input
                type="checkbox"
                checked={draftPad}
                onChange={(e) => setDraftPad(e.target.checked)}
              />
              Use soft blurred padding for tight vertical crops
            </label>
          </div>

          <div className="flex items-center gap-2 pt-3 border-t border-hairline">
            <button
              type="button"
              className="ce-btn-primary"
              onClick={() =>
                void saveSettingsPatch({
                  mode: draftMode,
                  export_preset: draftExport,
                  nvenc_cq: draftCq,
                  output_dir: draftOutDir,
                  enable_audio_cleanup: draftAudio,
                  dedupe_batch_by_hash: draftDedupe,
                  pad_on_tight_reframe: draftPad,
                })
              }
            >
              Save Preferences
            </button>
            <button
              type="button"
              className="ce-btn-secondary"
              onClick={() => void resetSettingsAll()}
            >
              Reset Defaults
            </button>
          </div>
        </section>

        {/* Expandable Troubleshooting & Diagnostics */}
        <section className="ce-panel overflow-hidden">
          <button
            type="button"
            onClick={() => setShowDiag((v) => !v)}
            className="w-full px-5 py-3.5 flex items-center justify-between text-left hover:bg-subtle transition-colors cursor-pointer"
          >
            <div>
              <h2 className="text-[13.5px] font-medium text-ink">Troubleshooting &amp; Diagnostics</h2>
              <p className="text-[12px] text-muted mt-0.5">
                Engine status, hardware details, and recent local logs.
              </p>
            </div>
            {showDiag ? <ChevronDown className="w-4 h-4 text-muted" /> : <ChevronRight className="w-4 h-4 text-muted" />}
          </button>

          {showDiag && (
            <div className="px-5 pb-5 pt-2 border-t border-hairline flex flex-col gap-3">
              <div className="flex flex-wrap gap-2">
                <button type="button" className="ce-btn-secondary" onClick={() => void initialize()}>
                  <RefreshCw className="w-3.5 h-3.5" />
                  Reconnect Engine
                </button>
                <button type="button" className="ce-btn-secondary" onClick={() => void copyDiagnostics()}>
                  <Copy className="w-3.5 h-3.5" />
                  {copied ? "Copied" : "Copy Diagnostics"}
                </button>
                {diagnostics?.log_dir && (
                  <button
                    type="button"
                    className="ce-btn-secondary"
                    onClick={() => void openInSystem(diagnostics.log_dir)}
                  >
                    <FolderOpen className="w-3.5 h-3.5" />
                    Open Logs Folder
                  </button>
                )}
              </div>

              <div className="p-3 rounded-sm bg-subtle border border-hairline font-mono text-[11px] text-ink-soft flex flex-col gap-1 overflow-x-auto">
                <span>Runtime: {runtimeStatus?.configured ? runtimeStatus.source : "not found"}</span>
                <span>Root: {runtimeStatus?.engine_root ?? "—"}</span>
                <span>Progress events: {listenerReady ? "connected" : `unavailable (${listenerWarning ?? "none"})`}</span>
                {capabilities && (
                  <>
                    <span>
                      GPU: {capabilities.gpu.name ?? "none"} ({Math.round(capabilities.gpu.vram_free_mb)} / {Math.round(capabilities.gpu.vram_total_mb)} MB free)
                    </span>
                    <span>Encoder: {capabilities.encoders.recommended} · Native SIMD: {capabilities.backends.native_simd_dispatch ?? "portable"}</span>
                    <span>RAM: {capabilities.ram_available_gb} GB free / {capabilities.ram_total_gb} GB</span>
                  </>
                )}
                {runtimeStatus?.error && <span className="text-danger">Error: {runtimeStatus.error}</span>}
              </div>

              {runtimeStatus && runtimeStatus.stderr_tail.length > 0 && (
                <div>
                  <span className="label-caps">Engine stderr (latest)</span>
                  <pre className="mt-1 p-2.5 rounded-sm bg-preview-bg text-[var(--color-preview-text)] font-mono text-[10.5px] max-h-36 overflow-auto whitespace-pre-wrap">
                    {runtimeStatus.stderr_tail.join("\n")}
                  </pre>
                </div>
              )}

              {diagnostics && diagnostics.recent_logs.length > 0 && (
                <div>
                  <span className="label-caps">Recent local log entries</span>
                  <div className="mt-1 max-h-40 overflow-y-auto border border-hairline rounded-sm divide-y divide-hairline bg-canvas">
                    {diagnostics.recent_logs.slice(0, 12).map((entry, i) => (
                      <div key={i} className="px-2.5 py-1.5 font-mono text-[10.5px] flex gap-2">
                        <span className="text-muted shrink-0">{entry.level ?? "LOG"}</span>
                        <span className="text-ink-soft break-all">{entry.message ?? entry.event}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
