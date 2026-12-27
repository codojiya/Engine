import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Columns2,
  Eye,
  Maximize2,
  Pause,
  Play,
  Plus,
  Sparkles,
  SquareSplitHorizontal,
  Volume2,
  VolumeX,
} from "lucide-react";
import { PreviewMode, useAppStore } from "../store/useAppStore";
import { toggleWindowFullscreen } from "../lib/engine";
import { formatDuration } from "../lib/labels";

const VIEW_MODES: Array<{ id: PreviewMode; label: string; key: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: "original", label: "Original", key: "1", icon: Eye },
  { id: "enhanced", label: "Enhanced", key: "2", icon: Sparkles },
  { id: "split", label: "Split", key: "3", icon: SquareSplitHorizontal },
  { id: "side_by_side", label: "Side by Side", key: "4", icon: Columns2 },
];

export function PreviewWorkspace() {
  const {
    selectedFile,
    origVideoUrl,
    enhVideoUrl,
    enhClipLabel,
    outputFiles,
    previewMode,
    setPreviewMode,
    splitPosition,
    setSplitPosition,
    previewRendering,
    processing,
    renderPreviewClip,
    loadEnhancedFile,
    importFilesFromDialog,
  } = useAppStore();

  const origRef = useRef<HTMLVideoElement | null>(null);
  const enhRef = useRef<HTMLVideoElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const draggingSplit = useRef(false);

  const [playing, setPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [volume, setVolume] = useState(0.85);
  const [muted, setMuted] = useState(false);
  const [speed, setSpeed] = useState(1);

  const hasEnh = Boolean(enhVideoUrl);

  // Reset playback state whenever loaded source changes
  useEffect(() => {
    setPlaying(false);
    setCurrentTime(0);
    setDuration(0);
  }, [origVideoUrl]);

  // Apply volume/mute/speed to whichever element owns audio (never double-play audio!)
  useEffect(() => {
    const o = origRef.current;
    const e = enhRef.current;
    const enhOwnsAudio = hasEnh && (previewMode === "enhanced" || previewMode === "split");
    if (o) {
      o.volume = volume;
      o.muted = muted || enhOwnsAudio;
      o.playbackRate = speed;
    }
    if (e) {
      e.volume = volume;
      e.muted = muted || !enhOwnsAudio;
      e.playbackRate = speed;
    }
  }, [volume, muted, speed, hasEnh, previewMode, origVideoUrl, enhVideoUrl]);

  const syncEnhTime = useCallback((t: number) => {
    const e = enhRef.current;
    if (!e || !Number.isFinite(t)) return;
    if (Math.abs(e.currentTime - t) > 0.06) {
      e.currentTime = t;
    }
  }, []);

  const togglePlay = useCallback(() => {
    const o = origRef.current;
    const e = enhRef.current;
    if (!o && !e) return;
    if (playing) {
      o?.pause();
      e?.pause();
      setPlaying(false);
    } else {
      if (o && e && Math.abs(e.currentTime - o.currentTime) > 0.05) {
        e.currentTime = o.currentTime;
      }
      void o?.play().catch(() => {});
      void e?.play().catch(() => {});
      setPlaying(true);
    }
  }, [playing]);

  const seekTo = useCallback((t: number) => {
    const clamped = Math.max(0, Math.min(duration || 0, t));
    if (origRef.current) origRef.current.currentTime = clamped;
    if (enhRef.current) enhRef.current.currentTime = clamped;
    setCurrentTime(clamped);
  }, [duration]);

  const stepFrame = useCallback(
    (deltaFrames: number) => {
      const fps = selectedFile?.fps && selectedFile.fps > 1 ? selectedFile.fps : 30;
      const o = origRef.current;
      const e = enhRef.current;
      o?.pause();
      e?.pause();
      setPlaying(false);
      seekTo(currentTime + deltaFrames / fps);
    },
    [selectedFile, currentTime, seekTo]
  );

  // Global keyboard shortcuts for fast editing workflow
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      const tag = (ev.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (ev.code === "Space") {
        ev.preventDefault();
        togglePlay();
      } else if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        stepFrame(ev.shiftKey ? -10 : -1);
      } else if (ev.key === "ArrowRight") {
        ev.preventDefault();
        stepFrame(ev.shiftKey ? 10 : 1);
      } else if (ev.key.toLowerCase() === "m") {
        setMuted((m) => !m);
      } else if (ev.key.toLowerCase() === "f") {
        void toggleWindowFullscreen();
      } else if (ev.key === "1") {
        setPreviewMode("original");
      } else if (ev.key === "2" && hasEnh) {
        setPreviewMode("enhanced");
      } else if (ev.key === "3" && hasEnh) {
        setPreviewMode("split");
      } else if (ev.key === "4" && hasEnh) {
        setPreviewMode("side_by_side");
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [togglePlay, stepFrame, setPreviewMode, hasEnh]);

  // Split divider drag handlers
  const updateSplitFromClientX = useCallback(
    (clientX: number) => {
      const el = stageRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0) return;
      const pct = ((clientX - rect.left) / rect.width) * 100;
      setSplitPosition(pct);
    },
    [setSplitPosition]
  );

  useEffect(() => {
    const onMove = (e: PointerEvent) => {
      if (!draggingSplit.current) return;
      updateSplitFromClientX(e.clientX);
    };
    const onUp = () => {
      draggingSplit.current = false;
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, [updateSplitFromClientX]);

  const effectiveMode: PreviewMode = hasEnh ? previewMode : "original";
  const matchedOutputs = selectedFile
    ? outputFiles.filter((o) =>
        o.name
          .toLowerCase()
          .startsWith(selectedFile.name.replace(/\.[^.]+$/, "").toLowerCase())
      )
    : [];

  return (
    <section
      aria-label="Video preview workspace"
      className="flex flex-col h-full min-h-0 bg-preview-bg text-[var(--color-preview-text)]"
    >
      {/* Top Preview Toolbar */}
      <div className="h-10 px-3 bg-preview-surface border-b border-preview-border flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-1 min-w-0">
          {VIEW_MODES.map(({ id, label, key, icon: Icon }) => {
            const disabled = id !== "original" && !hasEnh;
            const active = effectiveMode === id;
            return (
              <button
                key={id}
                type="button"
                disabled={disabled}
                title={`${label} (${key})`}
                onClick={() => setPreviewMode(id)}
                className={`h-6 px-2 rounded-xs text-[11.5px] font-medium inline-flex items-center gap-1 transition-colors border ${
                  active
                    ? "bg-brand text-cream border-brand"
                    : disabled
                    ? "border-transparent text-[var(--color-preview-muted)] opacity-40 cursor-not-allowed"
                    : "border-transparent text-[var(--color-preview-muted)] hover:text-[var(--color-preview-text)] hover:bg-[var(--color-preview-border)]"
                }`}
              >
                <Icon className="w-3 h-3" />
                <span className="hidden sm:inline">{label}</span>
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2 min-w-0">
          {matchedOutputs.length > 0 && (
            <select
              aria-label="Compare version"
              className="h-6 px-1.5 rounded-xs bg-preview-bg border border-preview-border text-[11px] font-mono text-[var(--color-preview-text)] max-w-[170px]"
              value={matchedOutputs.find((m) => m.name === enhClipLabel)?.path ?? ""}
              onChange={(e) => {
                const hit = matchedOutputs.find((m) => m.path === e.target.value);
                if (hit) void loadEnhancedFile(hit.path, hit.name, 0, false);
              }}
            >
              <option value="" disabled>
                {enhClipLabel ?? "Select render"}
              </option>
              {matchedOutputs.map((m) => (
                <option key={m.path} value={m.path}>
                  {m.name}
                </option>
              ))}
            </select>
          )}
          <button
            type="button"
            disabled={!selectedFile || previewRendering || processing}
            title="Render a fast 4-second enhanced clip at the current timestamp using your exact settings"
            onClick={() => void renderPreviewClip(currentTime)}
            className="h-6 px-2.5 rounded-xs bg-[var(--color-preview-border)] hover:bg-brand text-[var(--color-preview-text)] hover:text-cream text-[11.5px] font-medium inline-flex items-center gap-1 transition-colors disabled:opacity-40 disabled:cursor-not-allowed shrink-0"
          >
            <Sparkles className="w-3 h-3" />
            {previewRendering ? "Rendering…" : "Preview 4s"}
          </button>
        </div>
      </div>

      {/* Main Neutral Video Stage */}
      <div className="flex-1 min-h-0 flex items-center justify-center p-3 overflow-hidden relative">
        {!selectedFile || !origVideoUrl ? (
          <div className="flex flex-col items-center justify-center text-center max-w-xs px-4">
            <p className="text-[13.5px] font-medium text-[var(--color-preview-text)]">
              Import a video to start enhancing
            </p>
            <p className="text-[12px] text-[var(--color-preview-muted)] mt-1">
              Play original and enhanced clips side by side with synchronized audio.
            </p>
            <button
              type="button"
              className="ce-btn-primary mt-4"
              onClick={() => void importFilesFromDialog()}
            >
              <Plus className="w-3.5 h-3.5" />
              Import Video
            </button>
          </div>
        ) : effectiveMode === "side_by_side" ? (
          <div className="w-full h-full grid grid-cols-2 gap-2 min-h-0 items-center justify-center">
            <div className="relative h-full flex items-center justify-center bg-preview-surface rounded-sm border border-preview-border overflow-hidden">
              <video
                ref={origRef}
                src={origVideoUrl}
                playsInline
                onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 0)}
                onTimeUpdate={(e) => {
                  const t = e.currentTarget.currentTime;
                  setCurrentTime(t);
                  syncEnhTime(t);
                }}
                onEnded={() => setPlaying(false)}
                onClick={togglePlay}
                className="max-w-full max-h-full object-contain cursor-pointer"
              />
              <span className="absolute top-2 left-2 px-1.5 py-0.5 rounded-xs bg-preview-bg text-[10px] font-mono text-[var(--color-preview-text)] opacity-85 pointer-events-none">
                Original
              </span>
            </div>
            <div className="relative h-full flex items-center justify-center bg-preview-surface rounded-sm border border-preview-border overflow-hidden">
              {enhVideoUrl && (
                <video
                  ref={enhRef}
                  src={enhVideoUrl}
                  playsInline
                  onClick={togglePlay}
                  className="max-w-full max-h-full object-contain cursor-pointer"
                />
              )}
              <span className="absolute top-2 left-2 px-1.5 py-0.5 rounded-xs bg-brand text-[10px] font-mono text-cream pointer-events-none">
                {enhClipLabel ?? "Enhanced"}
              </span>
            </div>
          </div>
        ) : (
          <div
            ref={stageRef}
            className="relative max-w-full max-h-full flex items-center justify-center overflow-hidden rounded-sm border border-preview-border bg-preview-bg select-none"
          >
            {/* Original Video Layer */}
            <video
              ref={origRef}
              src={origVideoUrl}
              playsInline
              onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 0)}
              onTimeUpdate={(e) => {
                const t = e.currentTarget.currentTime;
                setCurrentTime(t);
                syncEnhTime(t);
              }}
              onEnded={() => {
                setPlaying(false);
                enhRef.current?.pause();
              }}
              onClick={togglePlay}
              className={`block max-w-full max-h-[calc(100vh-190px)] object-contain cursor-pointer ${
                effectiveMode === "enhanced" ? "opacity-0" : "opacity-100"
              }`}
            />

            {/* Enhanced Synchronized Video Layer */}
            {enhVideoUrl && (effectiveMode === "enhanced" || effectiveMode === "split") && (
              <video
                ref={enhRef}
                src={enhVideoUrl}
                playsInline
                onClick={togglePlay}
                className="absolute inset-0 w-full h-full object-contain cursor-pointer"
                style={
                  effectiveMode === "split"
                    ? { clipPath: `inset(0 0 0 ${splitPosition}%)` }
                    : undefined
                }
              />
            )}

            {/* Interactive Split Divider */}
            {enhVideoUrl && effectiveMode === "split" && (
              <>
                <div
                  role="slider"
                  aria-label="Comparison split divider"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={Math.round(splitPosition)}
                  tabIndex={0}
                  onPointerDown={(e) => {
                    e.preventDefault();
                    draggingSplit.current = true;
                    updateSplitFromClientX(e.clientX);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "ArrowLeft") setSplitPosition(splitPosition - 4);
                    if (e.key === "ArrowRight") setSplitPosition(splitPosition + 4);
                  }}
                  className="absolute top-0 bottom-0 w-4 -ml-2 cursor-ew-resize flex items-center justify-center z-10"
                  style={{ left: `${splitPosition}%` }}
                >
                  <div className="w-[2px] h-full bg-cream opacity-90" />
                  <div className="absolute w-6 h-6 rounded-pill bg-cream text-ink border border-preview-border flex items-center justify-center shadow-sm text-[10px] font-mono">
                    ↔
                  </div>
                </div>
                <span className="absolute top-2 left-2 px-1.5 py-0.5 rounded-xs bg-preview-bg text-[10px] font-mono text-[var(--color-preview-text)] opacity-85 pointer-events-none">
                  Original
                </span>
                <span className="absolute top-2 right-2 px-1.5 py-0.5 rounded-xs bg-brand text-[10px] font-mono text-cream pointer-events-none">
                  {enhClipLabel ?? "Enhanced"}
                </span>
              </>
            )}

            {effectiveMode === "enhanced" && enhClipLabel && (
              <span className="absolute top-2 left-2 px-1.5 py-0.5 rounded-xs bg-brand text-[10px] font-mono text-cream pointer-events-none">
                {enhClipLabel}
              </span>
            )}
          </div>
        )}
      </div>

      {/* Bottom Transport Controls */}
      <div className="px-3 py-2 bg-preview-surface border-t border-preview-border flex flex-col gap-1.5 shrink-0">
        {/* Timeline Scrubber */}
        <div className="flex items-center gap-2.5">
          <span className="font-mono text-[11px] text-[var(--color-preview-text)] w-10 text-right tabular-nums">
            {formatDuration(currentTime)}
          </span>
          <input
            aria-label="Seek timeline"
            type="range"
            min={0}
            max={Math.max(0.1, duration)}
            step={0.033}
            value={Math.min(currentTime, Math.max(0.1, duration))}
            disabled={!origVideoUrl}
            onChange={(e) => seekTo(Number(e.target.value))}
            className="ce-slider flex-1"
          />
          <span className="font-mono text-[11px] text-[var(--color-preview-muted)] w-10 tabular-nums">
            {formatDuration(duration)}
          </span>
        </div>

        {/* Transport Buttons */}
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1">
            <button
              type="button"
              disabled={!origVideoUrl}
              title="Previous frame (←)"
              onClick={() => stepFrame(-1)}
              className="w-7 h-7 rounded-xs flex items-center justify-center text-[var(--color-preview-muted)] hover:text-[var(--color-preview-text)] hover:bg-[var(--color-preview-border)] disabled:opacity-35"
            >
              <ChevronLeft className="w-4 h-4" />
            </button>
            <button
              type="button"
              disabled={!origVideoUrl}
              title="Play / Pause (Space)"
              onClick={togglePlay}
              className="w-8 h-7 rounded-xs bg-[var(--color-preview-border)] hover:bg-brand text-[var(--color-preview-text)] hover:text-cream flex items-center justify-center transition-colors disabled:opacity-35"
            >
              {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5 ml-0.5" />}
            </button>
            <button
              type="button"
              disabled={!origVideoUrl}
              title="Next frame (→)"
              onClick={() => stepFrame(1)}
              className="w-7 h-7 rounded-xs flex items-center justify-center text-[var(--color-preview-muted)] hover:text-[var(--color-preview-text)] hover:bg-[var(--color-preview-border)] disabled:opacity-35"
            >
              <ChevronRight className="w-4 h-4" />
            </button>
            {selectedFile?.width && selectedFile?.height && (
              <span className="ml-2 font-mono text-[10.5px] text-[var(--color-preview-muted)] hidden md:inline">
                {selectedFile.width}×{selectedFile.height} · {(selectedFile.fps ?? 30).toFixed(2)} fps
              </span>
            )}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              title="Mute / Unmute (M)"
              onClick={() => setMuted((m) => !m)}
              className="w-7 h-7 rounded-xs flex items-center justify-center text-[var(--color-preview-muted)] hover:text-[var(--color-preview-text)] hover:bg-[var(--color-preview-border)]"
            >
              {muted || volume === 0 ? <VolumeX className="w-3.5 h-3.5" /> : <Volume2 className="w-3.5 h-3.5" />}
            </button>
            <input
              aria-label="Volume"
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={muted ? 0 : volume}
              onChange={(e) => {
                setMuted(false);
                setVolume(Number(e.target.value));
              }}
              className="ce-slider w-16 hidden sm:block"
            />
            <select
              aria-label="Playback speed"
              value={speed}
              onChange={(e) => setSpeed(Number(e.target.value))}
              className="h-6 px-1 rounded-xs bg-preview-bg border border-preview-border text-[10.5px] font-mono text-[var(--color-preview-text)]"
            >
              <option value={0.5}>0.5×</option>
              <option value={1}>1×</option>
              <option value={1.5}>1.5×</option>
              <option value={2}>2×</option>
            </select>
            <button
              type="button"
              title="Fullscreen (F)"
              onClick={() => void toggleWindowFullscreen()}
              className="w-7 h-7 rounded-xs flex items-center justify-center text-[var(--color-preview-muted)] hover:text-[var(--color-preview-text)] hover:bg-[var(--color-preview-border)]"
            >
              <Maximize2 className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </div>
    </section>
  );
}
