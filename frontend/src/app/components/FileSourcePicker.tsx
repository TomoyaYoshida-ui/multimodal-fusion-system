import { FC, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  FileText,
  FolderOpen,
  Loader2,
  Search,
  X,
} from "lucide-react";
import {
  DEFAULT_DATABASE_ID,
  FileItem,
  KnowledgePaperItem,
  listFiles,
  listKnowledgePapers,
} from "../api/client";

export type SelectedFileSource = {
  file_id: string;
  filename: string;
};

type FileSourcePickerProps = {
  selected: SelectedFileSource[];
  onChange: (files: SelectedFileSource[]) => void;
};

const SELECTABLE_STATUSES = new Set(["indexed", "completed"]);

const isFileSelectable = (file: FileItem) => SELECTABLE_STATUSES.has(file.status);

const statusHint = (status: string) => {
  switch (status) {
    case "processing":
      return "处理中，暂不可用于问答";
    case "pending":
      return "等待处理，暂不可用于问答";
    case "failed":
      return "处理失败，暂不可用于问答";
    default:
      return "暂不可用于问答";
  }
};

export const FileSourcePicker: FC<FileSourcePickerProps> = ({
  selected,
  onChange,
}) => {
  const [open, setOpen] = useState(false);
  const [files, setFiles] = useState<FileItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [keyword, setKeyword] = useState("");
  const [papers, setPapers] = useState<KnowledgePaperItem[]>([]);
  const [paperFilterKey, setPaperFilterKey] = useState("");
  const [draftIds, setDraftIds] = useState<Set<string>>(() => new Set());
  const containerRef = useRef<HTMLDivElement>(null);

  const loadFiles = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const merged: FileItem[] = [];
      const pageSize = 50;
      const firstPage = await listFiles(DEFAULT_DATABASE_ID, 1, pageSize);
      merged.push(...firstPage.items);
      const totalPages = Math.ceil(firstPage.total / pageSize);
      if (totalPages > 1) {
        const tasks = [];
        for (let page = 2; page <= Math.min(totalPages, 10); page += 1) {
          tasks.push(listFiles(DEFAULT_DATABASE_ID, page, pageSize));
        }
        const rest = await Promise.all(tasks);
        rest.forEach((page) => merged.push(...page.items));
      }
      setFiles(merged);
      try {
        const paperResponse = await listKnowledgePapers(DEFAULT_DATABASE_ID);
        setPapers(paperResponse.papers || []);
      } catch {
        setPapers([]);
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : "文件列表加载失败";
      setError(message);
      setFiles([]);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!open) return;
    setDraftIds(new Set(selected.map((f) => f.file_id)));
    void loadFiles();
  }, [open, loadFiles, selected]);

  useEffect(() => {
    if (!open) return;
    const handleClickOutside = (event: MouseEvent) => {
      if (
        containerRef.current &&
        !containerRef.current.contains(event.target as Node)
      ) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, [open]);

  const fileToPaperKey = useMemo(() => {
    const map = new Map<string, string>();
    for (const paper of papers) {
      for (const fileId of paper.file_ids) {
        map.set(fileId, paper.paper_key);
      }
    }
    return map;
  }, [papers]);

  const filteredFiles = useMemo(() => {
    let list = files;
    if (paperFilterKey) {
      list = list.filter(
        (file) => fileToPaperKey.get(file.file_id) === paperFilterKey
      );
    }
    const normalized = keyword.trim().toLowerCase();
    if (!normalized) return list;
    return list.filter((file) =>
      file.filename.toLowerCase().includes(normalized)
    );
  }, [files, keyword, paperFilterKey, fileToPaperKey]);

  const toggleDraft = (file: FileItem) => {
    if (!isFileSelectable(file)) return;
    setDraftIds((prev) => {
      const next = new Set(prev);
      if (next.has(file.file_id)) {
        next.delete(file.file_id);
      } else {
        next.add(file.file_id);
      }
      return next;
    });
  };

  const handleConfirm = () => {
    const next = files
      .filter((file) => draftIds.has(file.file_id))
      .map((file) => ({ file_id: file.file_id, filename: file.filename }));
    onChange(next);
    setOpen(false);
  };

  const handleClearDraft = () => {
    setDraftIds(new Set());
  };

  return (
    <div className="relative" ref={containerRef}>
      <button
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        className="relative flex items-center gap-1 bg-white/60 dark:bg-zinc-800/60 backdrop-blur-md border border-white/50 dark:border-white/10 px-3 py-1.5 rounded-full text-zinc-600 dark:text-zinc-300 hover:bg-white/80 transition-colors text-xs font-medium shadow-sm"
      >
        <FolderOpen className="w-[14px] h-[14px]" />
        选择资料
        {selected.length > 0 && (
          <span className="ml-1 min-w-[18px] h-[18px] px-1 flex items-center justify-center rounded-full bg-cyan-500 text-white text-[10px] font-bold">
            {selected.length}
          </span>
        )}
      </button>

      {open && (
        <div className="absolute bottom-full left-0 mb-2 w-[360px] max-h-[420px] flex flex-col bg-white/95 dark:bg-zinc-900/95 backdrop-blur-2xl border border-white/60 dark:border-white/10 rounded-2xl shadow-[0_8px_30px_rgb(0,0,0,0.12)] z-50 overflow-hidden">
          <div className="p-3 border-b border-zinc-200/60 dark:border-zinc-700/60">
            <div className="flex items-center justify-between mb-2">
              <h3 className="text-sm font-bold text-zinc-800 dark:text-zinc-100">
                从资源库选择
              </h3>
              <button
                type="button"
                onClick={() => setOpen(false)}
                className="p-1 rounded-full text-zinc-400 hover:text-zinc-600 dark:hover:text-zinc-200 hover:bg-zinc-100 dark:hover:bg-zinc-800"
                aria-label="关闭"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="relative mb-2">
              <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-zinc-400" />
              <input
                type="text"
                value={keyword}
                onChange={(e) => setKeyword(e.target.value)}
                placeholder="搜索文件名..."
                className="w-full bg-white/70 dark:bg-zinc-800/70 border border-zinc-200 dark:border-zinc-700 rounded-lg pl-8 pr-3 py-1.5 text-xs text-zinc-800 dark:text-zinc-200 focus:outline-none focus:border-cyan-400"
              />
            </div>
            <select
              value={paperFilterKey}
              onChange={(e) => setPaperFilterKey(e.target.value)}
              className="w-full bg-white/70 dark:bg-zinc-800/70 border border-zinc-200 dark:border-zinc-700 rounded-lg px-2 py-1.5 text-xs text-zinc-800 dark:text-zinc-200 focus:outline-none focus:border-cyan-400"
            >
              <option value="">全部论文</option>
              {papers.map((paper) => (
                <option key={paper.paper_key} value={paper.paper_key}>
                  {paper.canonical_name}
                </option>
              ))}
            </select>
            {paperFilterKey && (
              <button
                type="button"
                onClick={() => {
                  const paper = papers.find((p) => p.paper_key === paperFilterKey);
                  if (!paper?.file_ids?.length) return;
                  setDraftIds(
                    new Set(
                      files
                        .filter(
                          (f) =>
                            paper.file_ids.includes(f.file_id) &&
                            isFileSelectable(f)
                        )
                        .map((f) => f.file_id)
                    )
                  );
                }}
                className="mt-2 text-[11px] font-medium text-cyan-600 dark:text-cyan-400 hover:underline"
              >
                选用该论文全部文件
              </button>
            )}
          </div>

          <div className="flex-1 overflow-y-auto custom-scrollbar min-h-[180px] max-h-[260px] p-2">
            {loading ? (
              <div className="flex items-center justify-center gap-2 py-10 text-sm text-zinc-500">
                <Loader2 className="w-4 h-4 animate-spin" />
                加载中...
              </div>
            ) : error ? (
              <div className="text-center py-8 text-sm text-red-500">{error}</div>
            ) : filteredFiles.length === 0 ? (
              <div className="text-center py-8 text-sm text-zinc-500">
                暂无可用文件
              </div>
            ) : (
              filteredFiles.map((file) => {
                const selectable = isFileSelectable(file);
                const checked = draftIds.has(file.file_id);
                return (
                  <label
                    key={file.file_id}
                    title={selectable ? file.filename : statusHint(file.status)}
                    className={`flex items-center gap-2.5 px-2.5 py-2 rounded-lg transition-colors ${
                      selectable
                        ? "cursor-pointer hover:bg-cyan-50 dark:hover:bg-zinc-800"
                        : "opacity-50 cursor-not-allowed"
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      disabled={!selectable}
                      onChange={() => toggleDraft(file)}
                      className="rounded border-zinc-300 dark:border-zinc-600 text-cyan-500 focus:ring-cyan-400"
                    />
                    <FileText className="w-4 h-4 text-zinc-400 shrink-0" />
                    <div className="flex-1 min-w-0">
                      <p className="text-xs font-medium text-zinc-800 dark:text-zinc-200 truncate">
                        {file.filename}
                      </p>
                      {!selectable && (
                        <p className="text-[10px] text-zinc-500 mt-0.5">
                          {statusHint(file.status)}
                        </p>
                      )}
                    </div>
                  </label>
                );
              })
            )}
          </div>

          <div className="p-3 border-t border-zinc-200/60 dark:border-zinc-700/60 flex items-center justify-between gap-2 bg-white/50 dark:bg-zinc-900/50">
            <span className="text-xs text-zinc-500">
              已选 {draftIds.size} 个
            </span>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={handleClearDraft}
                className="px-3 py-1.5 text-xs font-medium text-zinc-600 dark:text-zinc-400 hover:bg-zinc-100 dark:hover:bg-zinc-800 rounded-lg transition-colors"
              >
                清空
              </button>
              <button
                type="button"
                onClick={handleConfirm}
                className="px-3 py-1.5 text-xs font-bold text-white bg-gradient-to-r from-cyan-500 to-blue-600 rounded-lg hover:shadow-md transition-all"
              >
                确定
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
