import React, { useState } from "react";
import {
  CheckCircle2,
  FolderOpen,
  Play,
  RotateCcw,
  XCircle,
} from "lucide-react";
import { useAppStore } from "../store/useAppStore";
import { revealInExplorer } from "../lib/engine";

const STATUS_BADGE: Record<string, string> = {
  completed: "text-success bg-success-bg",
  running: "text-info bg-info-bg",
  cancelled: "text-warning bg-warning-bg",
  failed: "text-danger bg-danger-bg",
  flagged: "text-warning bg-warning-bg",
};

export function QueueView() {
  const {
    jobs,
    processing,
    progress,
    activeJobId,
    cancelActiveOrJob,
    resumeJob,
    loadEnhancedFile,
    setActiveView,
    refreshJobs,
    exportBatchAll,
    libraryFiles,
  } = useAppStore();

  const [filter, setFilter] = useState("all");
  const filtered = filter === "all" ? jobs : jobs.filter((j) => j.status === filter);

  return (
    <div className="h-full overflow-y-auto p-6 bg-subtle">
      <div className="max-w-4xl mx-auto flex flex-col gap-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-[18px] font-medium text-ink">Export Queue</h1>
            <p className="text-[12px] text-muted mt-0.5">
              Track active renders, cancel safely, or open finished videos.
            </p>
          </div>
          <div className="flex items-center gap-2">
            {libraryFiles.length > 0 && !processing && (
              <button
                type="button"
                className="ce-btn-primary"
                onClick={() => void exportBatchAll(false)}
              >
                Export All ({libraryFiles.length})
              </button>
            )}
            <button type="button" className="ce-btn-secondary" onClick={() => void refreshJobs()}>
              Refresh
            </button>
          </div>
        </div>

        {/* Active Render Banner */}
        {processing && (
          <div className="ce-panel p-4 flex flex-col gap-2 border-brand">
            <div className="flex items-center justify-between gap-3">
              <div className="min-w-0">
                <p className="text-[13px] font-medium text-ink truncate">
                  {progress?.batch_file ? `Processing ${progress.batch_file}` : "Processing video…"}
                </p>
                <p className="mono-meta">
                  {progress?.frames_done !== undefined && progress?.frames_total !== undefined
                    ? `${progress.frames_done}/${progress.frames_total} frames`
                    : progress?.stage ?? "Working"}
                  {progress?.fps !== undefined ? ` · ${progress.fps} fps` : ""}
                  {progress?.eta_s !== undefined ? ` · ${Math.round(progress.eta_s)}s remaining` : ""}
                </p>
              </div>
              <button
                type="button"
                className="ce-btn-secondary text-danger shrink-0"
                onClick={() => void cancelActiveOrJob(activeJobId ?? undefined)}
              >
                <XCircle className="w-3.5 h-3.5" />
                Cancel
              </button>
            </div>
            <div className="h-2 rounded-pill bg-hairline overflow-hidden">
              <div
                className="h-full bg-brand transition-all duration-150"
                style={{
                  width: `${Math.min(100, Math.max(2, progress?.batch_progress ?? progress?.progress ?? 2))}%`,
                }}
              />
            </div>
          </div>
        )}

        {/* Filter Bar */}
        <div className="ce-seg self-start">
          {[
            { id: "all", label: "All" },
            { id: "completed", label: "Completed" },
            { id: "cancelled", label: "Cancelled" },
            { id: "failed", label: "Failed" },
          ].map((f) => (
            <button
              key={f.id}
              type="button"
              data-active={filter === f.id}
              onClick={() => setFilter(f.id)}
              className="ce-seg-item"
            >
              {f.label}
            </button>
          ))}
        </div>

        {/* Job List */}
        {filtered.length === 0 ? (
          <div className="ce-panel p-8 text-center">
            <p className="text-[13px] font-medium text-ink">No jobs in this view</p>
            <p className="text-[12px] text-muted mt-1">
              Export a video from the Editor to see progress and history here.
            </p>
          </div>
        ) : (
          <div className="flex flex-col gap-2">
            {filtered.map((job) => {
              const name = job.source_path.split(/[\\/]/).pop() ?? job.source_path;
              const badge = STATUS_BADGE[job.status] ?? "text-muted bg-subtle";
              return (
                <div key={job.id} className="ce-panel p-3.5 flex flex-col gap-2">
                  <div className="flex items-center justify-between gap-3">
                    <div className="min-w-0 flex items-center gap-2.5">
                      {job.status === "completed" ? (
                        <CheckCircle2 className="w-4 h-4 text-success shrink-0" />
                      ) : job.status === "failed" ? (
                        <XCircle className="w-4 h-4 text-danger shrink-0" />
                      ) : (
                        <span className="w-2.5 h-2.5 rounded-pill bg-muted shrink-0" />
                      )}
                      <div className="min-w-0">
                        <p className="text-[13px] font-medium text-ink truncate">{name}</p>
                        <div className="flex items-center gap-2 mt-0.5">
                          <span className={`px-1.5 py-0.5 rounded-xs text-[10.5px] font-medium capitalize ${badge}`}>
                            {job.status}
                          </span>
                          <span className="mono-meta">{Math.round(job.progress)}%</span>
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center gap-1.5 shrink-0">
                      {job.output_path && job.status === "completed" && (
                        <>
                          <button
                            type="button"
                            className="ce-btn-secondary"
                            onClick={async () => {
                              await loadEnhancedFile(
                                job.output_path!,
                                job.output_path!.split(/[\\/]/).pop() ?? "Enhanced",
                                0,
                                false
                              );
                              setActiveView("editor");
                            }}
                          >
                            <Play className="w-3.5 h-3.5" />
                            Preview
                          </button>
                          <button
                            type="button"
                            title="Show in File Explorer"
                            className="ce-btn-secondary px-2"
                            onClick={() => void revealInExplorer(job.output_path!)}
                          >
                            <FolderOpen className="w-3.5 h-3.5" />
                          </button>
                        </>
                      )}
                      {(job.status === "failed" || job.status === "cancelled" || job.status === "pending") && (
                        <button
                          type="button"
                          className="ce-btn-secondary"
                          onClick={() => void resumeJob(job.id)}
                        >
                          <RotateCcw className="w-3.5 h-3.5" />
                          Retry
                        </button>
                      )}
                      {job.status === "running" && (
                        <button
                          type="button"
                          className="ce-btn-secondary text-danger"
                          onClick={() => void cancelActiveOrJob(job.id)}
                        >
                          <XCircle className="w-3.5 h-3.5" />
                          Cancel
                        </button>
                      )}
                    </div>
                  </div>
                  {job.error_message && (
                    <p className="text-[11.5px] text-danger bg-danger-bg px-2.5 py-1.5 rounded-xs">
                      {job.error_message}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
