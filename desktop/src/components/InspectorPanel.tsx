import React, { useState } from "react";
import * as Switch from "@radix-ui/react-switch";
import {
  ChevronDown,
  ChevronRight,
  FolderOpen,
  RotateCcw,
  Sparkles,
  XCircle,
} from "lucide-react";
import { useAppStore } from "../store/useAppStore";
import { pickImageFile } from "../lib/engine";
import {
  BACKEND_LABELS,
  CINEMA_PRESET_LABELS,
  EXPORT_PRESET_LABELS,
  FRAMING_LABELS,
  LOCK_MODE_LABELS,
  MODE_LABELS,
  NEURAL_LABELS,
  REFRAME_LABELS,
  SEG_LABELS,
  formatQualityLabel,
} from "../lib/labels";

function ToggleRow({
  label,
  hint,
  checked,
  onChange,
}: {
  label: string;
  hint?: string;
  checked: boolean;
  onChange: (v: boolean) => void;
}) {
  return (
    <label className="flex items-center justify-between gap-2 py-1 cursor-pointer" title={hint}>
      <span className="text-[12.5px] text-ink">{label}</span>
      <Switch.Root
        checked={checked}
        onCheckedChange={onChange}
        className="w-8 h-[18px] rounded-pill bg-hairline-strong data-[state=checked]:bg-brand relative transition-colors shrink-0 border-0"
      >
        <Switch.Thumb className="block w-3.5 h-3.5 rounded-pill bg-canvas translate-x-[2px] data-[state=checked]:translate-x-[16px] transition-transform shadow-sm" />
      </Switch.Root>
    </label>
  );
}

function SliderRow({
  label,
  valueText,
  hint,
  min,
  max,
  step,
  value,
  onChange,
}: {
  label: string;
  valueText: string;
  hint?: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (v: number) => void;
}) {
  return (
    <div className="flex flex-col gap-1" title={hint}>
      <div className="flex items-center justify-between">
        <span className="text-[12px] text-ink-soft">{label}</span>
        <span className="mono-meta text-[10.5px]">{valueText}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="ce-slider w-full"
      />
    </div>
  );
}

export function InspectorPanel() {
  const {
    opts,
    setOpt,
    applyModePreset,
    resetCreativeControls,
    cinemaPresets,
    exportPresets,
    libraryFiles,
    selectedFile,
    processing,
    progress,
    chooseOutputFolder,
    exportSelected,
    exportBatchAll,
    cancelActiveOrJob,
  } = useAppStore();

  const [showAdvanced, setShowAdvanced] = useState(false);

  const exportList =
    exportPresets.length > 0
      ? exportPresets.map((p) => p.name)
      : Object.keys(EXPORT_PRESET_LABELS);

  const modeMeta = MODE_LABELS[opts.mode];

  return (
    <aside
      aria-label="Enhancement Inspector"
      className="flex flex-col h-full min-h-0 bg-canvas select-none"
    >
      <div className="px-3 py-2.5 border-b border-hairline flex items-center justify-between shrink-0">
        <span className="label-caps">Enhance &amp; Export</span>
        <button
          type="button"
          className="ce-btn-ghost px-1.5 h-6 text-[11px]"
          title="Reset adjustments to neutral"
          onClick={resetCreativeControls}
        >
          <RotateCcw className="w-3 h-3" />
          Reset
        </button>
      </div>

      <div className="flex-1 overflow-y-auto px-3 py-3 flex flex-col gap-4">
        {/* Look Preset */}
        <section className="flex flex-col gap-1.5">
          <span className="label-caps">Look</span>
          <div className="grid grid-cols-2 gap-1">
            {["auto_enhance", "creator", "cinematic", "custom"].map((key) => {
              const info = MODE_LABELS[key];
              const active = opts.mode === key;
              return (
                <button
                  key={key}
                  type="button"
                  title={info.description}
                  onClick={() => applyModePreset(key)}
                  className={`h-8 px-2.5 rounded-sm border text-[12px] font-medium transition-colors cursor-pointer ${
                    active
                      ? "bg-brand-soft border-brand text-ink"
                      : "bg-subtle border-hairline text-ink-soft hover:bg-hover hover:text-ink"
                  }`}
                >
                  {info.label}
                </button>
              );
            })}
          </div>
          {modeMeta && (
            <p className="text-[11px] text-muted leading-snug">{modeMeta.description}</p>
          )}
        </section>

        {/* Simple Adjustments */}
        <section className="flex flex-col gap-2.5 pt-3 border-t border-hairline">
          <span className="label-caps">Adjustments</span>
          <SliderRow
            label="Exposure"
            hint="Brighten or darken overall video gently while protecting highlights"
            valueText={`${opts.exposureOffset >= 0 ? "+" : ""}${opts.exposureOffset.toFixed(2)} EV`}
            min={-0.45}
            max={0.45}
            step={0.05}
            value={opts.exposureOffset}
            onChange={(v) => setOpt("exposureOffset", v)}
          />
          <SliderRow
            label="Lighting"
            hint="Soften shadows around your face for more flattering illumination"
            valueText={`${Math.round((opts.lightingStrength / 0.6) * 100)}%`}
            min={0}
            max={0.6}
            step={0.03}
            value={opts.lightingStrength}
            onChange={(v) => setOpt("lightingStrength", v)}
          />
          <SliderRow
            label="Color temperature"
            hint="Shift slightly cooler or warmer while keeping skin tones natural"
            valueText={
              Math.abs(opts.warmthOffset) < 0.002
                ? "Neutral"
                : opts.warmthOffset > 0
                ? `Warm +${Math.round(opts.warmthOffset * 1000)}`
                : `Cool ${Math.round(opts.warmthOffset * 1000)}`
            }
            min={-0.03}
            max={0.03}
            step={0.005}
            value={opts.warmthOffset}
            onChange={(v) => setOpt("warmthOffset", v)}
          />
          <SliderRow
            label="Detail"
            hint="Control edge crispness without amplifying camera grain"
            valueText={`${Math.round(opts.detailScale * 100)}%`}
            min={0}
            max={2}
            step={0.1}
            value={opts.detailScale}
            onChange={(v) => setOpt("detailScale", v)}
          />
          <SliderRow
            label="Noise reduction"
            hint="Smooth grain and compression blocks while keeping hair and skin texture"
            valueText={`${Math.round(opts.denoiseScale * 100)}%`}
            min={0}
            max={2}
            step={0.1}
            value={opts.denoiseScale}
            onChange={(v) => setOpt("denoiseScale", v)}
          />

          <div className="pt-1 flex flex-col gap-0.5">
            <ToggleRow
              label="Background blur"
              hint="Gradually soften the background behind the subject"
              checked={opts.depthBlur}
              onChange={(v) => setOpt("depthBlur", v)}
            />
            <ToggleRow
              label="Subject tracking"
              hint="Stabilize camera shake and smoothly keep you centered"
              checked={opts.subjectLock}
              onChange={(v) => setOpt("subjectLock", v)}
            />
            <ToggleRow
              label="Audio cleanup"
              hint="Reduce background hiss, boost voice clarity, and level volume"
              checked={opts.enableAudioCleanup}
              onChange={(v) => setOpt("enableAudioCleanup", v)}
            />
          </div>
        </section>

        {/* Export Settings */}
        <section className="flex flex-col gap-2.5 pt-3 border-t border-hairline">
          <span className="label-caps">Export</span>

          <label className="flex flex-col gap-1">
            <span className="text-[12px] text-ink-soft">Format</span>
            <select
              className="ce-input"
              value={opts.exportPreset}
              onChange={(e) => setOpt("exportPreset", e.target.value)}
            >
              {exportList.map((name) => (
                <option key={name} value={name}>
                  {EXPORT_PRESET_LABELS[name]?.label ?? name}
                  {EXPORT_PRESET_LABELS[name]?.hint ? ` — ${EXPORT_PRESET_LABELS[name].hint}` : ""}
                </option>
              ))}
            </select>
          </label>

          <label className="flex flex-col gap-1">
            <span className="text-[12px] text-ink-soft">Framing</span>
            <select
              className="ce-input"
              value={opts.reframe}
              onChange={(e) => setOpt("reframe", e.target.value)}
            >
              {Object.entries(REFRAME_LABELS).map(([k, lbl]) => (
                <option key={k} value={k}>
                  {lbl}
                </option>
              ))}
            </select>
          </label>

          <SliderRow
            label="Export quality"
            hint="Higher quality produces larger files; balanced is ideal for social uploads"
            valueText={formatQualityLabel(opts.cq)}
            min={14}
            max={26}
            step={1}
            value={opts.cq}
            onChange={(v) => setOpt("cq", v)}
          />

          <div className="flex flex-col gap-1">
            <span className="text-[12px] text-ink-soft">Output folder</span>
            <div className="flex gap-1.5">
              <input
                type="text"
                className="ce-input mono-meta text-[11px] flex-1"
                value={opts.outputDir}
                placeholder="Choose destination folder"
                onChange={(e) => setOpt("outputDir", e.target.value)}
              />
              <button
                type="button"
                title="Browse output folder"
                className="ce-btn-secondary px-2 shrink-0"
                onClick={() => void chooseOutputFolder()}
              >
                <FolderOpen className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </section>

        {/* Collapsible Advanced Section */}
        <section className="pt-2 border-t border-hairline">
          <button
            type="button"
            onClick={() => setShowAdvanced((s) => !s)}
            className="w-full flex items-center justify-between py-1 text-[11.5px] font-medium text-muted hover:text-ink cursor-pointer"
          >
            <span>Advanced</span>
            {showAdvanced ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
          </button>

          {showAdvanced && (
            <div className="pt-2 flex flex-col gap-2.5">
              {opts.mode === "custom" && (
                <label className="flex flex-col gap-1">
                  <span className="text-[11.5px] text-ink-soft">Visual style</span>
                  <select
                    className="ce-input"
                    value={opts.cinemaPreset}
                    onChange={(e) => setOpt("cinemaPreset", e.target.value)}
                  >
                    <option value="none">{CINEMA_PRESET_LABELS.none}</option>
                    {cinemaPresets.map((p) => (
                      <option key={p} value={p}>
                        {CINEMA_PRESET_LABELS[p] ?? p}
                      </option>
                    ))}
                  </select>
                </label>
              )}

              <label className="flex flex-col gap-1">
                <span className="text-[11.5px] text-ink-soft">Processing engine</span>
                <select
                  className="ce-input"
                  value={opts.backend}
                  onChange={(e) => setOpt("backend", e.target.value)}
                >
                  {Object.entries(BACKEND_LABELS).map(([k, lbl]) => (
                    <option key={k} value={k}>
                      {lbl}
                    </option>
                  ))}
                </select>
              </label>

              <label className="flex flex-col gap-1">
                <span className="text-[11.5px] text-ink-soft">Subject cutout quality</span>
                <select
                  className="ce-input"
                  value={opts.segBackend}
                  onChange={(e) => setOpt("segBackend", e.target.value)}
                >
                  {Object.entries(SEG_LABELS).map(([k, lbl]) => (
                    <option key={k} value={k}>
                      {lbl}
                    </option>
                  ))}
                </select>
              </label>

              <label className="flex flex-col gap-1">
                <span className="text-[11.5px] text-ink-soft">AI noise cleanup</span>
                <select
                  className="ce-input"
                  value={opts.neuralMode}
                  onChange={(e) => setOpt("neuralMode", e.target.value)}
                >
                  {Object.entries(NEURAL_LABELS).map(([k, lbl]) => (
                    <option key={k} value={k}>
                      {lbl}
                    </option>
                  ))}
                </select>
              </label>

              {opts.subjectLock && (
                <div className="grid grid-cols-2 gap-1.5">
                  <label className="flex flex-col gap-1">
                    <span className="text-[11px] text-muted">Tracking</span>
                    <select
                      className="ce-input"
                      value={opts.lockMode}
                      onChange={(e) => setOpt("lockMode", e.target.value)}
                    >
                      {Object.entries(LOCK_MODE_LABELS).map(([k, lbl]) => (
                        <option key={k} value={k}>
                          {lbl}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="flex flex-col gap-1">
                    <span className="text-[11px] text-muted">Composition</span>
                    <select
                      className="ce-input"
                      value={opts.framingPreset}
                      onChange={(e) => setOpt("framingPreset", e.target.value)}
                    >
                      {Object.entries(FRAMING_LABELS).map(([k, lbl]) => (
                        <option key={k} value={k}>
                          {lbl}
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
              )}

              <ToggleRow
                label="Reduce motion blur"
                hint="Only activates when blur confidence is high to avoid artifacts"
                checked={opts.enableDeblur}
                onChange={(v) => setOpt("enableDeblur", v)}
              />
              <ToggleRow
                label="Soft vertical padding"
                hint="Pad tight vertical crops with a blurred edge instead of zooming further"
                checked={opts.padVertical}
                onChange={(v) => setOpt("padVertical", v)}
              />

              <div className="flex flex-col gap-1">
                <span className="text-[11.5px] text-ink-soft">Color match reference (optional)</span>
                <div className="flex gap-1.5">
                  <input
                    type="text"
                    placeholder="No reference selected"
                    className="ce-input flex-1 text-[11px]"
                    value={opts.matchRef}
                    onChange={(e) => setOpt("matchRef", e.target.value)}
                  />
                  <button
                    type="button"
                    className="ce-btn-secondary px-2 shrink-0"
                    onClick={async () => {
                      const img = await pickImageFile();
                      if (img) setOpt("matchRef", img);
                    }}
                  >
                    Browse
                  </button>
                </div>
              </div>
            </div>
          )}
        </section>
      </div>

      {/* Action Footer */}
      <div className="p-3 border-t border-hairline bg-subtle flex flex-col gap-2 shrink-0">
        {processing && (
          <div className="flex flex-col gap-1">
            <div className="flex items-center justify-between mono-meta text-[10.5px]">
              <span className="truncate">
                {progress?.batch_file ? `${progress.batch_file} · ` : ""}
                {Math.round(progress?.batch_progress ?? progress?.progress ?? 0)}%
                {progress?.eta_s !== undefined ? ` · ${Math.round(progress.eta_s)}s left` : ""}
              </span>
              {progress?.fps !== undefined && <span>{progress.fps} fps</span>}
            </div>
            <div className="h-1.5 rounded-pill bg-hairline overflow-hidden">
              <div
                className="h-full bg-brand transition-all duration-150"
                style={{
                  width: `${Math.min(100, Math.max(2, progress?.batch_progress ?? progress?.progress ?? 2))}%`,
                }}
              />
            </div>
            <button
              type="button"
              className="ce-btn-secondary w-full mt-0.5 text-danger"
              onClick={() => void cancelActiveOrJob()}
            >
              <XCircle className="w-3.5 h-3.5" />
              Cancel Export
            </button>
          </div>
        )}

        {!processing && (
          <>
            <button
              type="button"
              className="ce-btn-primary w-full h-9"
              disabled={!selectedFile}
              onClick={() => void exportSelected()}
            >
              <Sparkles className="w-3.5 h-3.5" />
              Enhance &amp; Export
            </button>
            {libraryFiles.length > 1 && (
              <button
                type="button"
                className="ce-btn-secondary w-full"
                onClick={() => void exportBatchAll(false)}
              >
                Export All ({libraryFiles.length} videos)
              </button>
            )}
          </>
        )}
      </div>
    </aside>
  );
}
