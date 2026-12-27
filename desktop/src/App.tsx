import React, { useEffect, useRef, useState } from "react";
import { MotionConfig } from "framer-motion";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Film,
  Info,
  ListChecks,
  Moon,
  Plus,
  Settings,
  Sun,
  Upload,
  X,
} from "lucide-react";
import { subscribeFileDrop } from "./lib/engine";
import { useAppStore } from "./store/useAppStore";
import { LibraryPanel } from "./components/LibraryPanel";
import { PreviewWorkspace } from "./components/PreviewWorkspace";
import { InspectorPanel } from "./components/InspectorPanel";
import { QueueView } from "./components/QueueView";
import { SettingsView } from "./components/SettingsView";

const DEFAULT_LIB_W = 248;
const DEFAULT_INSP_W = 304;

function NoticeBar() {
  const { notice, clearNotice, initialize, setActiveView } = useAppStore();
  const [expanded, setExpanded] = useState(false);

  useEffect(() => {
    setExpanded(false);
  }, [notice?.title, notice?.message]);

  if (!notice) return null;

  const tone =
    notice.level === "error"
      ? "bg-danger-bg border-danger-border text-danger"
      : notice.level === "warning"
      ? "bg-warning-bg border-hairline-strong text-warning"
      : notice.level === "success"
      ? "bg-success-bg border-hairline-strong text-success"
      : "bg-info-bg border-hairline-strong text-info";

  const Icon =
    notice.level === "error" || notice.level === "warning"
      ? AlertTriangle
      : notice.level === "success"
      ? CheckCircle2
      : Info;

  return (
    <div className={`px-4 py-1.5 border-b text-[12px] shrink-0 ${tone}`}>
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2 min-w-0">
          <Icon className="w-3.5 h-3.5 shrink-0" />
          <span className="font-medium shrink-0">{notice.title}</span>
          <span className="text-ink-soft truncate">{notice.message}</span>
          {notice.raw && (
            <button
              type="button"
              onClick={() => setExpanded((v) => !v)}
              className="inline-flex items-center gap-0.5 text-[11px] underline text-muted hover:text-ink shrink-0 cursor-pointer"
            >
              {expanded ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
              Details
            </button>
          )}
        </div>
        <div className="flex items-center gap-2 shrink-0">
          {notice.action === "reconnect" && (
            <button
              type="button"
              className="ce-btn-secondary h-6 px-2 text-[11px]"
              onClick={() => void initialize()}
            >
              Reconnect
            </button>
          )}
          {notice.action === "settings" && (
            <button
              type="button"
              className="ce-btn-secondary h-6 px-2 text-[11px]"
              onClick={() => setActiveView("settings")}
            >
              Troubleshooting
            </button>
          )}
          <button
            type="button"
            title="Dismiss"
            onClick={clearNotice}
            className="text-muted hover:text-ink p-0.5 cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>
      {expanded && notice.raw && (
        <pre className="mt-1.5 p-2 rounded-xs bg-canvas border border-hairline font-mono text-[10.5px] text-ink-soft max-h-24 overflow-auto whitespace-pre-wrap">
          {notice.raw}
        </pre>
      )}
    </div>
  );
}

export default function App() {
  const {
    activeView,
    setActiveView,
    theme,
    setTheme,
    connected,
    connecting,
    listenerReady,
    processing,
    initialize,
    importFilesFromDialog,
    importPaths,
  } = useAppStore();

  const [libWidth, setLibWidth] = useState(DEFAULT_LIB_W);
  const [inspWidth, setInspWidth] = useState(DEFAULT_INSP_W);
  const [draggingPanel, setDraggingPanel] = useState<"lib" | "insp" | null>(null);
  const [isDraggingFiles, setIsDraggingFiles] = useState(false);
  const dragStartRef = useRef<{ x: number; startW: number }>({ x: 0, startW: 0 });

  useEffect(() => {
    void initialize();
  }, [initialize]);

  // Native drag-and-drop importing
  useEffect(() => {
    let unlisten: (() => void) | null = null;
    void subscribeFileDrop(
      (paths) => {
        if (paths.length > 0) void importPaths(paths);
      },
      (hovering) => setIsDraggingFiles(hovering)
    )
      .then((fn) => {
        unlisten = fn;
      })
      .catch(() => {
        // Ignore if drop listener unavailable in browser preview
      });
    return () => {
      try {
        unlisten?.();
      } catch {
        // ignore
      }
    };
  }, [importPaths]);

  // Ctrl+O shortcut to import videos
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "o") {
        e.preventDefault();
        void importFilesFromDialog();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [importFilesFromDialog]);

  // Resizable panel mouse handling
  useEffect(() => {
    if (!draggingPanel) return;
    const onMove = (e: PointerEvent) => {
      const dx = e.clientX - dragStartRef.current.x;
      if (draggingPanel === "lib") {
        setLibWidth(Math.max(190, Math.min(420, dragStartRef.current.startW + dx)));
      } else {
        setInspWidth(Math.max(250, Math.min(440, dragStartRef.current.startW - dx)));
      }
    };
    const onUp = () => setDraggingPanel(null);
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, [draggingPanel]);

  const statusTooltip = connecting
    ? "Connecting to local engine..."
    : connected
    ? listenerReady
      ? "Engine ready (live progress active)"
      : "Engine ready (progress notifications unavailable)"
    : "Engine offline — click to reconnect";

  return (
    <MotionConfig reducedMotion="user">
      <div className="h-screen w-screen flex flex-col bg-canvas text-ink overflow-hidden relative">
        {/* Compact Professional Desktop Top Bar */}
        <header className="h-[var(--topbar-height)] px-3 border-b border-hairline bg-canvas flex items-center justify-between gap-3 shrink-0 select-none">
          <div className="flex items-center gap-4 min-w-0">
            <div className="flex items-center gap-2 shrink-0">
              <div className="w-2.5 h-2.5 rounded-[2px] bg-brand" aria-hidden="true" />
              <span className="text-[13px] font-medium tracking-tight text-ink">
                Creator Engine
              </span>
            </div>

            <nav aria-label="Workspace" className="ce-seg">
              <button
                type="button"
                data-active={activeView === "editor"}
                onClick={() => setActiveView("editor")}
                className="ce-seg-item inline-flex items-center gap-1.5"
              >
                <Film className="w-3.5 h-3.5" />
                Editor
              </button>
              <button
                type="button"
                data-active={activeView === "queue"}
                onClick={() => setActiveView("queue")}
                className="ce-seg-item inline-flex items-center gap-1.5"
              >
                <ListChecks className="w-3.5 h-3.5" />
                Queue
                {processing && (
                  <span className="w-1.5 h-1.5 rounded-pill bg-brand" aria-hidden="true" />
                )}
              </button>
              <button
                type="button"
                data-active={activeView === "settings"}
                onClick={() => setActiveView("settings")}
                className="ce-seg-item inline-flex items-center gap-1.5"
              >
                <Settings className="w-3.5 h-3.5" />
                Settings
              </button>
            </nav>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              className="ce-btn-secondary h-7 px-2.5"
              title="Import videos (Ctrl+O)"
              onClick={() => void importFilesFromDialog()}
            >
              <Plus className="w-3.5 h-3.5" />
              Import
            </button>

            <button
              type="button"
              title={theme === "light" ? "Switch to dark mode" : "Switch to light mode"}
              onClick={() => setTheme(theme === "light" ? "dark" : "light")}
              className="ce-btn-ghost w-7 h-7 p-0"
            >
              {theme === "light" ? <Moon className="w-3.5 h-3.5" /> : <Sun className="w-3.5 h-3.5" />}
            </button>

            <button
              type="button"
              title={statusTooltip}
              onClick={() => {
                if (!connected) void initialize();
              }}
              className="h-7 px-2 rounded-sm hover:bg-hover inline-flex items-center gap-1.5 text-[11.5px] text-muted cursor-pointer"
            >
              <span
                className={`w-2 h-2 rounded-pill ${
                  connecting
                    ? "bg-warning"
                    : connected
                    ? "bg-success"
                    : "bg-danger"
                }`}
              />
              <span className="hidden md:inline">
                {connecting ? "Connecting" : connected ? "Ready" : "Offline"}
              </span>
            </button>
          </div>
        </header>

        <NoticeBar />

        {/* Main Workspace */}
        <main className="flex-1 min-h-0 overflow-hidden">
          {activeView === "editor" && (
            <div className="flex h-full w-full min-h-0">
              <div
                style={{ width: libWidth }}
                className="shrink-0 h-full min-h-0 overflow-hidden hidden sm:block"
              >
                <LibraryPanel />
              </div>

              <div
                role="separator"
                aria-orientation="vertical"
                aria-label="Resize library panel"
                data-dragging={draggingPanel === "lib"}
                title="Drag to resize · Double-click to reset"
                onDoubleClick={() => setLibWidth(DEFAULT_LIB_W)}
                onPointerDown={(e) => {
                  dragStartRef.current = { x: e.clientX, startW: libWidth };
                  setDraggingPanel("lib");
                }}
                className="ce-splitter hidden sm:block"
              />

              <div className="flex-1 min-w-0 h-full min-h-0 overflow-hidden">
                <PreviewWorkspace />
              </div>

              <div
                role="separator"
                aria-orientation="vertical"
                aria-label="Resize inspector panel"
                data-dragging={draggingPanel === "insp"}
                title="Drag to resize · Double-click to reset"
                onDoubleClick={() => setInspWidth(DEFAULT_INSP_W)}
                onPointerDown={(e) => {
                  dragStartRef.current = { x: e.clientX, startW: inspWidth };
                  setDraggingPanel("insp");
                }}
                className="ce-splitter"
              />

              <div style={{ width: inspWidth }} className="shrink-0 h-full min-h-0 overflow-hidden">
                <InspectorPanel />
              </div>
            </div>
          )}

          {activeView === "queue" && <QueueView />}
          {activeView === "settings" && <SettingsView />}
        </main>

        {/* Native Drag-and-Drop Overlay */}
        {isDraggingFiles && (
          <div className="absolute inset-0 z-50 bg-canvas/90 border-2 border-dashed border-brand m-3 rounded-lg flex flex-col items-center justify-center pointer-events-none">
            <Upload className="w-9 h-9 text-brand mb-2" />
            <p className="text-[15px] font-medium text-ink">Drop videos to import</p>
            <p className="text-[12px] text-muted mt-1">
              Supports MP4, MOV, MKV, AVI, M4V, and WebM
            </p>
          </div>
        )}
      </div>
    </MotionConfig>
  );
}
