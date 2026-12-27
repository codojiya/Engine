import React from "react";
import {
  FileVideo,
  FolderPlus,
  Plus,
  Trash2,
  Volume2,
  VolumeX,
} from "lucide-react";
import { useAppStore } from "../store/useAppStore";
import { formatBytes, formatDuration } from "../lib/labels";

export function LibraryPanel() {
  const {
    libraryFiles,
    selectedFile,
    selectVideo,
    importFilesFromDialog,
    importFolderFromDialog,
    removeLibraryItem,
  } = useAppStore();

  return (
    <aside
      aria-label="Video Library"
      className="flex flex-col h-full min-h-0 bg-canvas select-none"
    >
      <div className="px-3 py-2.5 border-b border-hairline flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-1.5 min-w-0">
          <span className="label-caps">Library</span>
          <span className="mono-meta">({libraryFiles.length})</span>
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            className="ce-btn-ghost px-1.5 h-6"
            title="Import video files (Ctrl+O)"
            onClick={() => void importFilesFromDialog()}
          >
            <Plus className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            className="ce-btn-ghost px-1.5 h-6"
            title="Import all videos from a folder"
            onClick={() => void importFolderFromDialog()}
          >
            <FolderPlus className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-2 flex flex-col gap-1.5">
        {libraryFiles.length === 0 ? (
          <div className="flex-1 flex flex-col items-center justify-center text-center px-3 py-8 border border-dashed border-hairline-strong rounded-md bg-subtle">
            <FileVideo className="w-7 h-7 text-muted mb-2 stroke-[1.5]" />
            <p className="text-[12.5px] font-medium text-ink">No videos yet</p>
            <p className="text-[11.5px] text-muted mt-1 leading-relaxed">
              Drop MP4, MOV, MKV, or WebM files here, or browse your PC.
            </p>
            <div className="flex flex-col gap-1.5 mt-4 w-full max-w-[180px]">
              <button
                type="button"
                className="ce-btn-primary w-full"
                onClick={() => void importFilesFromDialog()}
              >
                <Plus className="w-3.5 h-3.5" />
                Import Videos
              </button>
              <button
                type="button"
                className="ce-btn-secondary w-full"
                onClick={() => void importFolderFromDialog()}
              >
                <FolderPlus className="w-3.5 h-3.5" />
                Import Folder
              </button>
            </div>
          </div>
        ) : (
          <>
            {libraryFiles.map((file) => {
              const isSelected = selectedFile?.path === file.path;
              return (
                <div
                  key={file.path}
                  role="button"
                  tabIndex={0}
                  onClick={() => void selectVideo(file)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      void selectVideo(file);
                    }
                  }}
                  title={file.path}
                  className={`group flex gap-2.5 p-1.5 rounded-sm border transition-colors cursor-pointer ${
                    isSelected
                      ? "bg-brand-soft border-brand"
                      : "bg-canvas border-transparent hover:bg-subtle hover:border-hairline"
                  }`}
                >
                  <div className="w-16 h-11 rounded-xs overflow-hidden bg-preview-bg border border-preview-border shrink-0 relative flex items-center justify-center">
                    {file.thumbnail_url ? (
                      <img
                        src={file.thumbnail_url}
                        alt=""
                        className="w-full h-full object-cover"
                        draggable={false}
                      />
                    ) : (
                      <FileVideo className="w-4 h-4 text-[var(--color-preview-muted)]" />
                    )}
                    {file.duration_s !== undefined && (
                      <span className="absolute bottom-0.5 right-0.5 px-1 rounded-[2px] bg-preview-bg text-[9px] font-mono text-[var(--color-preview-text)] opacity-90">
                        {formatDuration(file.duration_s)}
                      </span>
                    )}
                  </div>

                  <div className="flex-1 min-w-0 flex flex-col justify-between py-0.5">
                    <div className="flex items-start justify-between gap-1">
                      <span className="text-[12px] font-medium text-ink truncate leading-tight">
                        {file.name}
                      </span>
                      <button
                        type="button"
                        title="Remove from library (source file is kept)"
                        onClick={(e) => {
                          e.stopPropagation();
                          removeLibraryItem(file.path);
                        }}
                        className="opacity-0 group-hover:opacity-100 text-muted hover:text-danger p-0.5 -m-0.5 transition-opacity"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    </div>
                    <div className="flex items-center gap-1.5 mono-meta text-[10.5px] truncate">
                      {file.width && file.height ? (
                        <span>
                          {file.width}×{file.height}
                        </span>
                      ) : (
                        <span>{formatBytes(file.size_bytes)}</span>
                      )}
                      {file.has_audio !== undefined &&
                        (file.has_audio ? (
                          <Volume2 className="w-3 h-3 shrink-0" />
                        ) : (
                          <VolumeX className="w-3 h-3 shrink-0 opacity-60" />
                        ))}
                    </div>
                  </div>
                </div>
              );
            })}

            <button
              type="button"
              onClick={() => void importFilesFromDialog()}
              className="mt-1 py-2 px-2 border border-dashed border-hairline-strong rounded-sm text-[11.5px] text-muted hover:text-ink hover:bg-subtle flex items-center justify-center gap-1.5 transition-colors cursor-pointer"
            >
              <Plus className="w-3.5 h-3.5" />
              Drop or add more videos
            </button>
          </>
        )}
      </div>
    </aside>
  );
}
