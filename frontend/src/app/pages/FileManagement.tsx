import { FC, useEffect, useMemo, useRef, useState } from "react";
import { motion } from "motion/react";
import { 
  Plus,
  UploadCloud, 
  FileText, 
  FileAudio, 
  FileImage, 
  FileVideo, 
  Search, 
  Filter,
  MoreVertical,
  Trash2,
  Eye,
  CheckCircle2,
  Clock,
  AlertCircle,
  Loader2,
  Database,
  Clapperboard,
  RefreshCw,
  Download
} from "lucide-react";
import {
  DEFAULT_DATABASE_ID,
  deleteFile,
  getFileDownloadUrl,
  getZhuaiStatus,
  getTaskStatus,
  listFiles,
  rebuildKnowledgeGraph,
  reprocessFile,
  cleanupOrphanVectors,
  runZhuaiCrawlImport,
  runVideoCrawlImport,
  uploadFile,
  ZhuaiStatusResponse,
} from "../api/client";

const stripAnsi = (str: string) => {
  if (!str) return '';
  // Remove ANSI escape codes
  return str.replace(/\x1b\[[0-9;]*m/g, '').replace(/\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])/g, '');
};

const getFileIcon = (type: string) => {
  switch(type) {
    case 'pdf': return <FileText className="w-5 h-5 text-red-500" />;
    case 'video': return <FileVideo className="w-5 h-5 text-blue-500" />;
    case 'audio': return <FileAudio className="w-5 h-5 text-purple-500" />;
    case 'image': return <FileImage className="w-5 h-5 text-green-500" />;
    default: return <FileText className="w-5 h-5 text-slate-500" />;
  }
};

const getStatusBadge = (status: string) => {
  switch(status) {
    case 'indexed':
      return <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-[#0066FF]/10 text-[#0066FF] border border-[#0066FF]/20"><CheckCircle2 className="w-3.5 h-3.5" /> 可检索</span>;
    case 'completed': 
      return <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-[#34C759]/10 text-[#34C759] border border-[#34C759]/20"><CheckCircle2 className="w-3.5 h-3.5" /> 处理完成</span>;
    case 'processing': 
      return <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-primary/10 text-primary border border-[#0066FF]/20"><Loader2 className="w-3.5 h-3.5 animate-spin" /> 处理中</span>;
    case 'failed': 
      return <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-[#FF3B30]/10 text-[#FF3B30] border border-[#FF3B30]/20"><AlertCircle className="w-3.5 h-3.5" /> 处理失败</span>;
    default: 
      return <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-slate-100 text-slate-600 border border-slate-200"><Clock className="w-3.5 h-3.5" /> 等待中</span>;
  }
};

const formatFileSize = (size: number) => {
  if (!Number.isFinite(size) || size <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const index = Math.min(Math.floor(Math.log(size) / Math.log(1024)), units.length - 1);
  const value = size / 1024 ** index;
  return `${value.toFixed(value >= 10 ? 0 : 1)} ${units[index]}`;
};

const formatDate = (date: string) =>
  new Date(date).toLocaleString("zh-CN", { hour12: false });

const shortFileId = (fileId: string) =>
  fileId.length > 8 ? fileId.slice(0, 8) : fileId;

const PAPER_SOURCE_OPTIONS = [
  { value: "arxiv", label: "arXiv" },
  { value: "pubmed", label: "PubMed" },
  { value: "crossref", label: "CrossRef" },
  { value: "semanticscholar", label: "Semantic Scholar" },
];

export const FileManagement: FC = () => {
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [keyword, setKeyword] = useState("");
  const [files, setFiles] = useState<
    {
      file_id: string;
      filename: string;
      file_type: string;
      file_size: number;
      status: string;
      uploaded_at: string;
      error_message?: string | null;
    }[]
  >([]);
  const [pendingTasks, setPendingTasks] = useState<Record<string, string>>({});
  const [isLoading, setIsLoading] = useState(false);
  const [isRebuildingKnowledge, setIsRebuildingKnowledge] = useState(false);
  const [isCleaningOrphans, setIsCleaningOrphans] = useState(false);
  const [reprocessingFileId, setReprocessingFileId] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState("");
  const [videoCrawlDatabaseId, setVideoCrawlDatabaseId] = useState(
    DEFAULT_DATABASE_ID
  );
  const [videoKeyword, setVideoKeyword] = useState("");
  const [videoMaxResults, setVideoMaxResults] = useState(5);
  const [isVideoCrawling, setIsVideoCrawling] = useState(false);
  const [videoSummary, setVideoSummary] = useState<{
    keyword: string;
    requested: number;
    imported: number;
    skipped: number;
    failed: number;
  } | null>(null);
  const [videoItemLogs, setVideoItemLogs] = useState<
    { title: string; platform: string; status: string; message?: string | null }[]
  >([]);
  const [zhuaiStatus, setZhuaiStatus] = useState<ZhuaiStatusResponse | null>(null);
  const [zhuaiStatusError, setZhuaiStatusError] = useState("");
  const [paperCrawlDatabaseId, setPaperCrawlDatabaseId] = useState(DEFAULT_DATABASE_ID);
  const [paperKeyword, setPaperKeyword] = useState("");
  const [paperSources, setPaperSources] = useState<string[]>(
    PAPER_SOURCE_OPTIONS.map((item) => item.value)
  );
  const [paperMaxResults, setPaperMaxResults] = useState(5);
  const [isPaperCrawling, setIsPaperCrawling] = useState(false);
  const [paperSummary, setPaperSummary] = useState<{
    keyword: string;
    requested: number;
    imported: number;
    skipped: number;
    failed: number;
  } | null>(null);
  const [paperItemLogs, setPaperItemLogs] = useState<
    {
      title: string;
      source?: string | null;
      status: string;
      message?: string | null;
      taskId?: string | null;
    }[]
  >([]);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadFiles = async (options?: { keepList?: boolean }) => {
    if (!options?.keepList) {
      setIsLoading(true);
    }
    setErrorMessage("");
    try {
      const response = await listFiles(DEFAULT_DATABASE_ID, 1, 50);
      setFiles(response.items);
      setPendingTasks((prev) => {
        const next = { ...prev };
        let changed = false;
        response.items.forEach((file) => {
          if (
            next[file.file_id] &&
            (file.status === "completed" ||
              file.status === "indexed" ||
              file.status === "failed" ||
              Boolean(file.error_message))
          ) {
            delete next[file.file_id];
            changed = true;
          }
        });
        return changed ? next : prev;
      });
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "文件列表加载失败";
      setErrorMessage(message);
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    void loadFiles();
    void (async () => {
      try {
        const status = await getZhuaiStatus();
        setZhuaiStatus(status);
        setZhuaiStatusError("");
      } catch (error) {
        const message = error instanceof Error ? error.message : "Zhuai 状态获取失败";
        setZhuaiStatusError(message);
        setZhuaiStatus(null);
      }
    })();
  }, []);

  useEffect(() => {
    const taskEntries = Object.entries(pendingTasks);
    if (!taskEntries.length) return;
    const timer = window.setInterval(() => {
      const uniqueTaskIds = Array.from(new Set(taskEntries.map(([, taskId]) => taskId)));
      void Promise.all(
        uniqueTaskIds.map(async (taskId) => {
          try {
            const task = await getTaskStatus(taskId);
            return { taskId, task };
          } catch {
            return { taskId, task: null };
          }
        })
      )
        .then((results) => {
          const finishedFileIds = new Set<string>();
          const taskMap = new Map(
            results.map((item) => [item.taskId, item.task])
          );
          setPendingTasks((prev) => {
            const next = { ...prev };
            let changed = false;
            Object.entries(prev).forEach(([fileId, taskId]) => {
              const task = taskMap.get(taskId);
              if (!task) {
                delete next[fileId];
                changed = true;
                return;
              }
              if (
                task.status === "completed" ||
                task.status === "failed" ||
                task.status === "cancelled" ||
                task.progress >= 100
              ) {
                delete next[fileId];
                finishedFileIds.add(fileId);
                changed = true;
              }
            });
            return changed ? next : prev;
          });
          if (finishedFileIds.size) {
            void loadFiles({ keepList: true });
          }
        })
        .catch(() => undefined);
    }, 2500);
    return () => window.clearInterval(timer);
  }, [pendingTasks]);

  const displayStatus = (file: {
    file_id: string;
    status: string;
    error_message?: string | null;
  }) => {
    if (pendingTasks[file.file_id]) {
      return "processing";
    }
    if (file.status === "failed" || file.error_message) {
      return "failed";
    }
    if (file.status === "indexed") {
      return "indexed";
    }
    if (file.status === "completed") {
      return "completed";
    }
    return file.status;
  };

  const virtualFiles = useMemo(() => {
    const vFiles: any[] = [];
    
    paperItemLogs.forEach((log, idx) => {
      if (log.status === 'failed') {
        vFiles.push({
          file_id: `virtual-paper-${idx}-${log.source || 'unknown'}-${(log.title || 'unknown').slice(0, 24)}`,
          filename: log.title || '未知论文',
          file_type: 'pdf',
          file_size: 0,
          status: 'failed',
          uploaded_at: new Date().toISOString(),
          error_message: log.message || '爬取失败',
          isVirtual: true
        });
      }
    });

    videoItemLogs.forEach((log, idx) => {
      if (log.status === 'failed') {
        vFiles.push({
          file_id: `virtual-video-${idx}-${log.platform || 'unknown'}-${(log.title || 'unknown').slice(0, 24)}`,
          filename: log.title || '未知视频',
          file_type: 'video',
          file_size: 0,
          status: 'failed',
          uploaded_at: new Date().toISOString(),
          error_message: log.message || '爬取失败',
          isVirtual: true
        });
      }
    });

    return vFiles;
  }, [paperItemLogs, videoItemLogs]);

  const filteredFiles = useMemo(
    () =>
      [...virtualFiles, ...files].filter((file) =>
        file.filename.toLowerCase().includes(keyword.trim().toLowerCase())
      ),
    [files, virtualFiles, keyword]
  );

  const indexedFileCount = useMemo(
    () => files.filter((file) => file.status === "indexed").length,
    [files]
  );

  const UPLOAD_CONCURRENCY = 3;

  const runWithConcurrency = async <T,>(
    items: T[],
    concurrency: number,
    worker: (item: T) => Promise<void>
  ) => {
    let index = 0;
    const runners = Array.from(
      { length: Math.min(concurrency, items.length) },
      async () => {
        while (index < items.length) {
          const current = index++;
          await worker(items[current]);
        }
      }
    );
    await Promise.all(runners);
  };

  const onSelectFiles = async (selected: FileList | null) => {
    if (!selected?.length) return;
    setIsUploading(true);
    setErrorMessage("");
    const selectedFiles = Array.from(selected);
    const errors: string[] = [];
    try {
      await runWithConcurrency(selectedFiles, UPLOAD_CONCURRENCY, async (file) => {
        try {
          const response = await uploadFile(DEFAULT_DATABASE_ID, file);
          if (response.task_id) {
            setPendingTasks((prev) => ({
              ...prev,
              [response.file_id]: response.task_id!,
            }));
          }
        } catch (error) {
          const message = error instanceof Error ? error.message : "上传失败";
          errors.push(`${file.name}: ${message}`);
        }
      });
      if (errors.length) {
        setErrorMessage(errors.join("; "));
      }
      await loadFiles({ keepList: true });
    } catch (error) {
      const message = error instanceof Error ? error.message : "上传失败";
      setErrorMessage(message);
    } finally {
      setIsUploading(false);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  };

  const handleDelete = async (fileId: string) => {
    try {
      await deleteFile(fileId);
      await loadFiles({ keepList: true });
    } catch (error) {
      const message = error instanceof Error ? error.message : "删除失败";
      setErrorMessage(message);
    }
  };

  const handleReprocessFile = async (fileId: string) => {
    setReprocessingFileId(fileId);
    setErrorMessage("");
    try {
      const result = await reprocessFile(fileId);
      if (result.task_id) {
        setPendingTasks((prev) => ({ ...prev, [fileId]: result.task_id }));
      }
      await loadFiles({ keepList: true });
    } catch (error) {
      const message = error instanceof Error ? error.message : "重新处理失败";
      setErrorMessage(message);
    } finally {
      setReprocessingFileId(null);
    }
  };

  const handleCleanupOrphans = async () => {
    setIsCleaningOrphans(true);
    setErrorMessage("");
    try {
      const result = await cleanupOrphanVectors();
      await loadFiles({ keepList: true });
    } catch (error) {
      const message = error instanceof Error ? error.message : "孤儿向量清理失败";
      setErrorMessage(message);
    } finally {
      setIsCleaningOrphans(false);
    }
  };

  const handleRebuildKnowledge = async () => {
    if (indexedFileCount === 0) {
      setErrorMessage("没有待补全知识图谱的文件（状态需为「可检索」）");
      return;
    }
    setIsRebuildingKnowledge(true);
    setErrorMessage("");
    try {
      const result = await rebuildKnowledgeGraph(DEFAULT_DATABASE_ID, 50);
      if (result.tasks.length === 0) {
        setErrorMessage("没有需要补全知识图谱的文件");
        return;
      }
      setPendingTasks((prev) => {
        const next = { ...prev };
        result.tasks.forEach((task) => {
          next[task.file_id] = task.task_id;
        });
        return next;
      });
      await loadFiles({ keepList: true });
    } catch (error) {
      const message = error instanceof Error ? error.message : "知识图谱补全失败";
      setErrorMessage(message);
    } finally {
      setIsRebuildingKnowledge(false);
    }
  };

  const handleVideoCrawlAndImport = async () => {
    if (!videoKeyword.trim()) {
      setErrorMessage("请输入视频关键词");
      return;
    }
    if (!videoCrawlDatabaseId.trim()) {
      setErrorMessage("请输入目标知识库ID");
      return;
    }

    setIsVideoCrawling(true);
    setErrorMessage("");
    setVideoSummary(null);
    setVideoItemLogs([]);

    try {
      const response = await runVideoCrawlImport({
        databaseId: videoCrawlDatabaseId.trim(),
        keyword: videoKeyword.trim(),
        platform: "bilibili",
        maxResults: videoMaxResults,
      });

      setVideoSummary({
        keyword: response.keyword,
        requested: response.requested,
        imported: response.imported,
        skipped: response.skipped,
        failed: response.failed,
      });

      setVideoItemLogs(
        response.items.map((item) => ({
          title: item.title,
          platform: item.platform,
          status: item.status,
          message: item.message ? stripAnsi(item.message) : item.message,
        }))
      );

      const incomingTasks: Record<string, string> = {};
      response.items.forEach((item) => {
        if (item.status === "imported" && item.file_id && item.task_id) {
          incomingTasks[item.file_id] = item.task_id;
        }
      });
      if (Object.keys(incomingTasks).length) {
        setPendingTasks((prev) => ({ ...prev, ...incomingTasks }));
      }
      await loadFiles({ keepList: true });
    } catch (error) {
      const message = error instanceof Error ? error.message : "视频爬取并入库失败";
      setErrorMessage(message);
    } finally {
      setIsVideoCrawling(false);
    }
  };

  const handlePaperCrawlAndImport = async () => {
    if (!paperKeyword.trim()) {
      setErrorMessage("请输入论文关键词");
      return;
    }
    if (!paperCrawlDatabaseId.trim()) {
      setErrorMessage("请输入目标知识库ID");
      return;
    }

    if (!paperSources.length) {
      setErrorMessage("请至少提供一个论文数据源");
      return;
    }

    setIsPaperCrawling(true);
    setErrorMessage("");
    setPaperSummary(null);
    setPaperItemLogs([]);

    try {
      const response = await runZhuaiCrawlImport({
        databaseId: paperCrawlDatabaseId.trim(),
        keyword: paperKeyword.trim(),
        maxResults: paperMaxResults,
        sources: paperSources,
      });

      setPaperSummary({
        keyword: response.keyword,
        requested: response.requested,
        imported: response.imported,
        skipped: response.skipped,
        failed: response.failed,
      });
      setPaperItemLogs(
        response.items.map((item) => ({
          title: item.title,
          source: item.source,
          status: item.status,
          message: item.message,
          taskId: item.task_id,
        }))
      );

      const incomingTasks: Record<string, string> = {};
      response.items.forEach((item) => {
        if (item.status === "imported" && item.file_id && item.task_id) {
          incomingTasks[item.file_id] = item.task_id;
        }
      });
      if (Object.keys(incomingTasks).length) {
        setPendingTasks((prev) => ({ ...prev, ...incomingTasks }));
      }
      await loadFiles({ keepList: true });
    } catch (error) {
      const message = error instanceof Error ? error.message : "论文爬取并入库失败";
      setErrorMessage(message);
    } finally {
      setIsPaperCrawling(false);
    }
  };

  const togglePaperSource = (source: string) => {
    setPaperSources((prev) =>
      prev.includes(source) ? prev.filter((item) => item !== source) : [...prev, source]
    );
  };

  return (
    <div className="flex-1 p-8 overflow-y-auto space-y-6 relative z-10">
      <div className="flex justify-between items-end mb-4">
        <div>
          <h1 className="text-3xl font-black text-slate-800 dark:text-zinc-100 mb-2">资源库管理</h1>
          <p className="text-sm font-medium text-slate-500 dark:text-zinc-400">上传、分类并追踪语料库的提取状态。</p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Upload Area (col-span-8) */}
        <div
          className={`lg:col-span-8 bg-white/70 dark:bg-zinc-900/70 backdrop-blur-xl rounded-2xl border-2 border-dashed flex flex-col items-center justify-center p-12 transition-all duration-300 cursor-pointer group shadow-[0_8px_30px_rgb(0,0,0,0.04)] dark:shadow-[0_8px_30px_rgb(0,0,0,0.1)] relative overflow-hidden ${isDragging ? 'border-blue-500 bg-blue-50/50 dark:bg-blue-500/10' : 'border-slate-300 dark:border-zinc-700 hover:border-blue-400 dark:hover:border-blue-500 hover:shadow-[0_8px_30px_rgb(0,0,0,0.08)]'}`}
          onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragging(false);
            void onSelectFiles(e.dataTransfer.files);
          }}
          onClick={() => !isUploading && fileInputRef.current?.click()}
        >
          <div className="absolute -right-10 -top-10 w-40 h-40 bg-gradient-to-br from-blue-500/20 to-transparent rounded-full blur-2xl opacity-0 group-hover:opacity-100 transition-opacity duration-500"></div>
          
          <div className="bg-blue-50 dark:bg-blue-500/10 p-4 rounded-2xl mb-4 group-hover:scale-110 transition-transform duration-300 border border-blue-100 dark:border-blue-500/20 shadow-sm">
            <span className="w-8 h-8 flex items-center justify-center">
              {isUploading ? (
                <Loader2 className="w-8 h-8 animate-spin text-blue-500" />
              ) : (
                <UploadCloud className="w-8 h-8 text-blue-500" />
              )}
            </span>
          </div>
          <h3 className="text-xl font-bold text-slate-800 dark:text-zinc-100 mb-2 relative z-10">拖拽文件到此处</h3>
          <p className="text-sm font-medium text-slate-500 dark:text-zinc-400 text-center max-w-md mb-6 relative z-10">支持 PDF, DOCX, TXT, CSV 以及本地视频格式，最大 500MB。</p>
          <input
            ref={fileInputRef}
            className="hidden"
            type="file"
            multiple
            onChange={(event) => {
              void onSelectFiles(event.target.files);
            }}
          />
          <button
            disabled={isUploading}
            className="bg-blue-500 text-white font-bold text-sm px-6 py-2.5 rounded-xl hover:bg-blue-600 transition-all shadow-lg shadow-blue-500/30 hover:shadow-blue-500/50 flex items-center gap-2 disabled:opacity-50 relative z-10 hover:scale-105"
          >
            <Plus className="h-[18px] w-[18px]" aria-hidden="true" />
            浏览本地文件
          </button>
        </div>

        {/* External Import (col-span-4) */}
        <div className="lg:col-span-4 flex flex-col gap-6">
          <h3 className="text-xs font-bold text-slate-500 dark:text-zinc-400 uppercase tracking-wider mb-[-8px] ml-1">外部来源导入</h3>
          
          <div className="bg-white/70 dark:bg-zinc-900/70 backdrop-blur-xl border border-white/50 dark:border-white/5 p-6 rounded-2xl shadow-[0_8px_30px_rgb(0,0,0,0.04)] dark:shadow-[0_8px_30px_rgb(0,0,0,0.1)] transition-all w-full flex flex-col gap-4 group hover:shadow-[0_8px_30px_rgb(0,0,0,0.08)]">
            <div className="flex items-center gap-4 mb-2 relative z-10">
              <div className="bg-purple-50 dark:bg-purple-500/10 p-3 rounded-xl border border-purple-200 dark:border-purple-500/20 text-purple-500 shadow-sm group-hover:scale-110 transition-transform">
                <Database className="h-5 w-5" aria-hidden="true" />
              </div>
              <div className="flex-1">
                <h4 className="text-base font-bold text-slate-800 dark:text-zinc-100">论文自动爬取</h4>
                <p className="text-xs font-medium text-slate-500 dark:text-zinc-400 flex items-center gap-2 mt-0.5">
                  {zhuaiStatus ? `${zhuaiStatus.available ? "Zhuai 引擎已连接" : "不可用"} (上限=${zhuaiStatus.max_results})` : "未连接"}
                  {zhuaiStatus && !zhuaiStatus.available && (
                    <span className="text-[10px] text-red-500 bg-red-50 dark:bg-red-500/10 px-1.5 py-0.5 rounded border border-red-200 dark:border-red-500/20">
                      {zhuaiStatus.message}
                    </span>
                  )}
                  {zhuaiStatusError ? <span className="text-red-500 ml-1">错误</span> : null}
                </p>
              </div>
            </div>
            <div className="flex flex-col gap-3 relative z-10">
              <input
                type="text"
                placeholder="论文关键词 (如: RAG)"
                value={paperKeyword}
                onChange={(event) => setPaperKeyword(event.target.value)}
                className="w-full px-4 py-2.5 bg-slate-50 dark:bg-zinc-800/50 border border-slate-200 dark:border-zinc-700 rounded-xl text-sm font-medium focus:outline-none focus:ring-2 focus:ring-purple-500/30 focus:border-purple-500 transition-all placeholder:text-slate-400"
              />
              <div className="flex gap-3">
                <input
                  type="text"
                  placeholder="目标知识库ID"
                  value={paperCrawlDatabaseId}
                  onChange={(event) => setPaperCrawlDatabaseId(event.target.value)}
                  className="w-2/3 px-4 py-2.5 bg-slate-50 dark:bg-zinc-800/50 border border-slate-200 dark:border-zinc-700 rounded-xl text-sm font-medium focus:outline-none focus:ring-2 focus:ring-purple-500/30 focus:border-purple-500 transition-all placeholder:text-slate-400"
                />
                <input
                  type="number"
                  min={1}
                  max={20}
                  title="爬取数量"
                  value={paperMaxResults}
                  onChange={(event) => setPaperMaxResults(Math.max(1, Number(event.target.value) || 1))}
                  className="w-1/3 px-4 py-2.5 bg-slate-50 dark:bg-zinc-800/50 border border-slate-200 dark:border-zinc-700 rounded-xl text-sm font-medium focus:outline-none focus:ring-2 focus:ring-purple-500/30 focus:border-purple-500 transition-all text-center"
                />
              </div>
              <div className="flex flex-wrap gap-2 mt-1">
                {PAPER_SOURCE_OPTIONS.map((source) => (
                  <label key={source.value} className="flex items-center gap-1.5 cursor-pointer bg-slate-50 dark:bg-zinc-800/50 px-2.5 py-1.5 rounded-lg border border-slate-200 dark:border-zinc-700 hover:border-purple-300 transition-colors">
                    <input
                      type="checkbox"
                      checked={paperSources.includes(source.value)}
                      onChange={() => togglePaperSource(source.value)}
                      className="rounded border-slate-300 text-purple-500 focus:ring-purple-500/30"
                    />
                    <span className="text-[11px] font-bold text-slate-600 dark:text-zinc-300">{source.label}</span>
                  </label>
                ))}
              </div>
              <button
                onClick={() => void handlePaperCrawlAndImport()}
                disabled={isPaperCrawling || (zhuaiStatus ? !zhuaiStatus.available : false)}
                className="w-full bg-gradient-to-r from-purple-500 to-indigo-500 hover:from-purple-600 hover:to-indigo-600 text-white py-2.5 rounded-xl text-sm font-bold shadow-lg shadow-purple-500/30 transition-all flex justify-center items-center gap-2 disabled:opacity-50 mt-2 hover:scale-[1.02]"
              >
                <span className="w-5 h-5 flex items-center justify-center">
                  {isPaperCrawling ? (
                    <Loader2 className="w-5 h-5 animate-spin" />
                  ) : (
                    <RefreshCw className="w-5 h-5" aria-hidden="true" />
                  )}
                </span>
                运行论文导入
              </button>
            </div>
            
            {paperSummary && (
              <div className="text-xs text-slate-700 dark:text-zinc-300 bg-slate-50 dark:bg-zinc-800/50 border border-slate-200 dark:border-zinc-700 rounded-xl p-4 mt-2 flex flex-col gap-1.5 relative z-10">
                <div className="flex justify-between items-center"><strong className="text-slate-500">关键词:</strong> <span className="font-bold">{paperSummary.keyword}</span></div>
                <div className="flex justify-between items-center"><strong className="text-slate-500">请求数:</strong> <span className="font-bold">{paperSummary.requested}</span></div>
                <div className="w-full h-[1px] bg-slate-200 dark:bg-zinc-700 my-1"></div>
                <div className="flex justify-between text-[11px] font-bold">
                  <span className="text-emerald-500">成功: {paperSummary.imported}</span>
                  <span className="text-slate-400">跳过: {paperSummary.skipped}</span>
                  <span className="text-red-500">失败: {paperSummary.failed}</span>
                </div>
                {paperItemLogs.length > 0 && (
                  <div className="mt-3 max-h-32 overflow-y-auto pr-1 space-y-2 custom-scrollbar border-t border-slate-200 dark:border-zinc-700 pt-3">
                    {paperItemLogs.map((log, idx) => (
                      <div key={`${log.source || "paper"}-${idx}-${log.title || "item"}`} className="flex flex-col">
                        <span className="font-bold text-slate-700 dark:text-zinc-200 line-clamp-1">{log.title}</span>
                        <div className="flex justify-between items-center text-[10px] mt-1">
                          <span className="bg-slate-200 dark:bg-zinc-700 px-1.5 py-0.5 rounded text-slate-600 dark:text-zinc-300 font-bold uppercase">{log.source}</span>
                          <span className={`font-bold px-1.5 py-0.5 rounded ${log.status === 'imported' ? 'bg-emerald-50 text-emerald-500' : log.status === 'failed' ? 'bg-red-50 text-red-500' : 'bg-slate-100 text-slate-500'}`}>
                            {log.status === 'imported' ? '成功' : log.status === 'skipped' ? '跳过' : log.status === 'failed' ? '失败' : log.status}
                          </span>
                        </div>
                        {log.message && <span className="text-[10px] text-red-500 mt-1 line-clamp-2 bg-red-50/50 p-1 rounded">{log.message}</span>}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="bg-white/70 dark:bg-zinc-900/70 backdrop-blur-xl border border-white/50 dark:border-white/5 p-6 rounded-2xl shadow-[0_8px_30px_rgb(0,0,0,0.04)] dark:shadow-[0_8px_30px_rgb(0,0,0,0.1)] transition-all w-full flex flex-col gap-4 group hover:shadow-[0_8px_30px_rgb(0,0,0,0.08)]">
            <div className="flex items-center gap-4 mb-2 relative z-10">
              <div className="bg-orange-50 dark:bg-orange-500/10 p-3 rounded-xl border border-orange-200 dark:border-orange-500/20 text-orange-500 shadow-sm group-hover:scale-110 transition-transform">
                <Clapperboard className="h-5 w-5" aria-hidden="true" />
              </div>
              <div className="flex-1">
                <h4 className="text-base font-bold text-slate-800 dark:text-zinc-100">视频自动抓取</h4>
                <p className="text-xs font-medium text-slate-500 dark:text-zinc-400 mt-0.5">基于关键词自动下载 B站视频</p>
              </div>
            </div>
            <div className="flex flex-col gap-3 relative z-10">
              <input
                type="text"
                placeholder="视频关键词 (如: Agent教程)"
                value={videoKeyword}
                onChange={(event) => setVideoKeyword(event.target.value)}
                className="w-full px-4 py-2.5 bg-slate-50 dark:bg-zinc-800/50 border border-slate-200 dark:border-zinc-700 rounded-xl text-sm font-medium focus:outline-none focus:ring-2 focus:ring-orange-500/30 focus:border-orange-500 transition-all placeholder:text-slate-400"
              />
              <div className="flex gap-3">
                <input
                  type="text"
                  placeholder="目标知识库ID"
                  value={videoCrawlDatabaseId}
                  onChange={(event) => setVideoCrawlDatabaseId(event.target.value)}
                  className="w-2/3 px-4 py-2.5 bg-slate-50 dark:bg-zinc-800/50 border border-slate-200 dark:border-zinc-700 rounded-xl text-sm font-medium focus:outline-none focus:ring-2 focus:ring-orange-500/30 focus:border-orange-500 transition-all placeholder:text-slate-400"
                />
                <input
                  type="number"
                  min={1}
                  max={20}
                  title="爬取数量"
                  value={videoMaxResults}
                  onChange={(event) => setVideoMaxResults(Math.max(1, Number(event.target.value) || 1))}
                  className="w-1/3 px-4 py-2.5 bg-slate-50 dark:bg-zinc-800/50 border border-slate-200 dark:border-zinc-700 rounded-xl text-sm font-medium focus:outline-none focus:ring-2 focus:ring-orange-500/30 focus:border-orange-500 transition-all text-center"
                />
              </div>
              <button
                onClick={() => void handleVideoCrawlAndImport()}
                disabled={isVideoCrawling || !videoKeyword.trim()}
                className="w-full bg-gradient-to-r from-orange-400 to-red-500 hover:from-orange-500 hover:to-red-600 text-white py-2.5 rounded-xl text-sm font-bold shadow-lg shadow-orange-500/30 transition-all flex justify-center items-center gap-2 disabled:opacity-50 mt-2 hover:scale-[1.02]"
              >
                <span className="w-5 h-5 flex items-center justify-center">
                  {isVideoCrawling ? (
                    <Loader2 className="w-5 h-5 animate-spin" />
                  ) : (
                    <Download className="w-5 h-5" aria-hidden="true" />
                  )}
                </span>
                运行视频爬取
              </button>
            </div>
            
            {videoSummary && (
              <div className="text-xs text-slate-700 dark:text-zinc-300 bg-slate-50 dark:bg-zinc-800/50 border border-slate-200 dark:border-zinc-700 rounded-xl p-4 mt-2 flex flex-col gap-1.5 relative z-10">
                <div className="flex justify-between items-center"><strong className="text-slate-500">关键词:</strong> <span className="font-bold">{videoSummary.keyword}</span></div>
                <div className="flex justify-between items-center"><strong className="text-slate-500">请求数:</strong> <span className="font-bold">{videoSummary.requested}</span></div>
                <div className="w-full h-[1px] bg-slate-200 dark:bg-zinc-700 my-1"></div>
                <div className="flex justify-between text-[11px] font-bold">
                  <span className="text-emerald-500">成功: {videoSummary.imported}</span>
                  <span className="text-slate-400">跳过: {videoSummary.skipped}</span>
                  <span className="text-red-500">失败: {videoSummary.failed}</span>
                </div>
                {videoItemLogs.length > 0 && (
                  <div className="mt-3 max-h-32 overflow-y-auto pr-1 space-y-2 custom-scrollbar border-t border-slate-200 dark:border-zinc-700 pt-3">
                    {videoItemLogs.map((log, idx) => (
                      <div key={`${log.platform || "video"}-${idx}-${log.title || "item"}`} className="flex flex-col">
                        <span className="font-bold text-slate-700 dark:text-zinc-200 line-clamp-1">{log.title}</span>
                        <div className="flex justify-between items-center text-[10px] mt-1">
                          <span className="bg-slate-200 dark:bg-zinc-700 px-1.5 py-0.5 rounded text-slate-600 dark:text-zinc-300 font-bold uppercase">{log.platform}</span>
                          <span className={`font-bold px-1.5 py-0.5 rounded ${log.status === 'imported' ? 'bg-emerald-50 text-emerald-500' : log.status === 'failed' ? 'bg-red-50 text-red-500' : 'bg-slate-100 text-slate-500'}`}>
                            {log.status === 'imported' ? '成功' : log.status === 'skipped' ? '跳过' : log.status === 'failed' ? '失败' : log.status}
                          </span>
                        </div>
                        {log.message && <span className="text-[10px] text-red-500 mt-1 line-clamp-2 bg-red-50/50 p-1 rounded">{log.message}</span>}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Task Status Panel */}
      <div className="bg-white/70 dark:bg-zinc-900/70 backdrop-blur-xl rounded-2xl p-6 border border-white/50 dark:border-white/5 shadow-[0_8px_30px_rgb(0,0,0,0.04)] dark:shadow-[0_8px_30px_rgb(0,0,0,0.1)] relative overflow-hidden mt-6 transition-all duration-300 hover:shadow-[0_8px_30px_rgb(0,0,0,0.08)] group">
        <div className="absolute top-0 right-0 w-64 h-64 bg-emerald-500/10 rounded-full blur-3xl -mr-20 -mt-20 pointer-events-none group-hover:bg-emerald-500/20 transition-colors duration-500"></div>
        <h3 className="text-lg font-bold text-slate-800 dark:text-zinc-100 mb-6 relative z-10 flex items-center gap-3">
          <div className="p-1.5 bg-emerald-50 dark:bg-emerald-500/10 rounded-lg border border-emerald-200 dark:border-emerald-500/20">
            <RefreshCw className="h-5 w-5 text-emerald-500" aria-hidden="true" />
          </div>
          活动流水线
        </h3>
        
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6 relative z-10">
          <div className="bg-white/50 dark:bg-zinc-800/50 backdrop-blur-md p-5 rounded-xl border border-slate-200/50 dark:border-zinc-700/50 hover:bg-slate-50 dark:hover:bg-zinc-800/80 transition-colors shadow-sm">
            <div className="flex justify-between items-center mb-4">
              <span className="text-xs font-bold text-slate-500 dark:text-zinc-400 uppercase tracking-widest">解析引擎</span>
              <span className="text-[10px] font-black text-emerald-600 dark:text-emerald-400 bg-emerald-50 dark:bg-emerald-500/10 px-2 py-0.5 rounded-md border border-emerald-200/50 dark:border-emerald-500/20">运行中</span>
            </div>
            <div className="w-full bg-slate-100 dark:bg-zinc-700/50 rounded-full h-1.5 mb-3 overflow-hidden">
              <div className="bg-emerald-500 h-1.5 rounded-full relative" style={{ width: '100%' }}>
                <div className="absolute inset-0 bg-white/20 animate-pulse"></div>
              </div>
            </div>
            <p className="text-xs font-medium text-slate-500 dark:text-zinc-400">等待任务中</p>
          </div>
          
          <div className="bg-white/50 dark:bg-zinc-800/50 backdrop-blur-md p-5 rounded-xl border border-slate-200/50 dark:border-zinc-700/50 hover:bg-slate-50 dark:hover:bg-zinc-800/80 transition-colors shadow-sm">
            <div className="flex justify-between items-center mb-4">
              <span className="text-xs font-bold text-slate-500 dark:text-zinc-400 uppercase tracking-widest">向量化</span>
              <span className={`text-[10px] font-black px-2 py-0.5 rounded-md border ${Object.keys(pendingTasks).length > 0 ? 'text-blue-600 dark:text-blue-400 bg-blue-50 dark:bg-blue-500/10 border-blue-200/50 dark:border-blue-500/20' : 'text-slate-500 dark:text-slate-400 bg-slate-100 dark:bg-slate-800/50 border-slate-200 dark:border-slate-700/50'}`}>{Object.keys(pendingTasks).length > 0 ? "活跃" : "空闲"}</span>
            </div>
            <div className="w-full bg-slate-100 dark:bg-zinc-700/50 rounded-full h-1.5 mb-3 overflow-hidden">
              <div className={`bg-blue-500 h-1.5 rounded-full relative ${Object.keys(pendingTasks).length > 0 ? 'animate-pulse' : ''}`} style={{ width: Object.keys(pendingTasks).length > 0 ? '60%' : '0%' }}>
                <div className="absolute inset-0 bg-white/20 w-1/2 animate-[translateX_1s_infinite]"></div>
              </div>
            </div>
            <p className="text-xs font-medium text-slate-500 dark:text-zinc-400">队列中有 <span className="text-slate-800 dark:text-zinc-100 font-bold">{Object.keys(pendingTasks).length}</span> 个任务</p>
          </div>

          <div className="bg-white/50 dark:bg-zinc-800/50 backdrop-blur-md p-5 rounded-xl border border-slate-200/50 dark:border-zinc-700/50 hover:bg-slate-50 dark:hover:bg-zinc-800/80 transition-colors shadow-sm">
            <div className="flex justify-between items-center mb-4">
              <span className="text-xs font-bold text-slate-500 dark:text-zinc-400 uppercase tracking-widest">实体提取</span>
              <span className={`text-[10px] font-black px-2 py-0.5 rounded-md border ${indexedFileCount > 0 || isRebuildingKnowledge ? 'text-amber-600 dark:text-amber-400 bg-amber-50 dark:bg-amber-500/10 border-amber-200/50 dark:border-amber-500/20' : 'text-slate-500 dark:text-slate-400 bg-slate-100 dark:bg-slate-800/50 border-slate-200 dark:border-slate-700/50'}`}>
                {isRebuildingKnowledge ? "运行中" : indexedFileCount > 0 ? "待补全" : "空闲"}
              </span>
            </div>
            <div className="w-full bg-slate-100 dark:bg-zinc-700/50 rounded-full h-1.5 mb-3 overflow-hidden">
              <div className={`bg-amber-500 h-1.5 rounded-full relative ${isRebuildingKnowledge ? 'animate-pulse' : ''}`} style={{ width: indexedFileCount > 0 ? `${Math.min(100, indexedFileCount * 10)}%` : '0%' }}></div>
            </div>
            <p className="text-xs font-medium text-slate-500 dark:text-zinc-400">
              {indexedFileCount > 0 ? (
                <>有 <span className="text-slate-800 dark:text-zinc-100 font-bold">{indexedFileCount}</span> 个文件待补全 KG</>
              ) : (
                "索引完成后可批量补全"
              )}
            </p>
          </div>
        </div>
      </div>

      {errorMessage && (
        <div className="text-sm font-bold text-red-500 bg-red-50 dark:bg-red-500/10 border border-red-200 dark:border-red-500/20 rounded-xl px-4 py-3 mt-4 flex items-center gap-2">
          <AlertCircle className="h-4 w-4" aria-hidden="true" />
          {errorMessage}
        </div>
      )}

      {/* File List Table */}
      <div className="bg-gradient-to-br from-purple-50/50 to-pink-50/50 dark:from-purple-900/10 dark:to-pink-900/10 backdrop-blur-xl rounded-2xl border border-purple-100/50 dark:border-purple-800/30 shadow-[0_8px_30px_rgb(0,0,0,0.04)] dark:shadow-[0_8px_30px_rgb(0,0,0,0.1)] overflow-hidden mt-6 transition-all duration-300">
        <div className="px-6 py-5 border-b border-purple-100/50 dark:border-purple-800/30 flex justify-between items-center bg-white/40 dark:bg-zinc-900/40">
          <h3 className="text-lg font-bold text-slate-800 dark:text-zinc-100 flex items-center gap-2">
            <span className="w-1.5 h-6 bg-purple-500 rounded-full shadow-sm"></span>
            语料库列表
          </h3>
          <div className="flex gap-3">
            <button
              onClick={() => void handleCleanupOrphans()}
              disabled={isCleaningOrphans}
              title="清理向量库中已删除文件的残留数据"
              className="px-4 py-2 bg-slate-500 hover:bg-slate-600 text-white rounded-xl text-sm font-bold transition-all flex items-center gap-2 disabled:opacity-50 shadow-sm"
            >
              {isCleaningOrphans ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <RefreshCw className="w-4 h-4" />
              )}
              清理孤儿向量
            </button>
            {indexedFileCount > 0 && (
              <button
                onClick={() => void handleRebuildKnowledge()}
                disabled={isRebuildingKnowledge}
                className="px-4 py-2 bg-amber-500 hover:bg-amber-600 text-white rounded-xl text-sm font-bold transition-all flex items-center gap-2 disabled:opacity-50 shadow-sm"
              >
                {isRebuildingKnowledge ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : (
                  <Database className="w-4 h-4" />
                )}
                补全知识图谱 ({indexedFileCount})
              </button>
            )}
            <div className="relative">
              <Search className="absolute left-3 top-1/2 h-[18px] w-[18px] -translate-y-1/2 text-purple-400/70" aria-hidden="true" />
              <input
                type="text"
                placeholder="搜索文件..."
                value={keyword}
                onChange={(event) => setKeyword(event.target.value)}
                className="pl-9 pr-4 py-2 bg-white/60 dark:bg-zinc-800/50 border border-purple-200/50 dark:border-purple-700/50 rounded-xl text-sm font-medium focus:outline-none focus:ring-2 focus:ring-purple-500/30 focus:border-purple-500 transition-all placeholder:text-purple-400/70 w-64 shadow-sm"
              />
            </div>
            <button onClick={() => void loadFiles()} className="p-2 text-purple-500 hover:text-purple-600 hover:bg-white/80 dark:hover:bg-purple-500/10 rounded-xl transition-all border border-transparent hover:border-purple-200/50 dark:hover:border-purple-500/20 shadow-sm bg-white/50 dark:bg-transparent">
              <RefreshCw className="h-5 w-5" aria-hidden="true" />
            </button>
          </div>
        </div>
        
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="bg-white/30 dark:bg-zinc-800/20 border-b border-purple-100/50 dark:border-zinc-800/50">
                <th className="text-[11px] font-bold text-purple-500/70 dark:text-purple-400/70 uppercase tracking-widest py-4 px-6">文件名</th>
                <th className="text-[11px] font-bold text-purple-500/70 dark:text-purple-400/70 uppercase tracking-widest py-4 px-6">大小</th>
                <th className="text-[11px] font-bold text-purple-500/70 dark:text-purple-400/70 uppercase tracking-widest py-4 px-6">上传日期</th>
                <th className="text-[11px] font-bold text-purple-500/70 dark:text-purple-400/70 uppercase tracking-widest py-4 px-6">状态</th>
                <th className="text-[11px] font-bold text-purple-500/70 dark:text-purple-400/70 uppercase tracking-widest py-4 px-6 text-right">操作</th>
              </tr>
            </thead>
            <tbody className="text-sm font-medium text-slate-600 dark:text-zinc-300">
              {isLoading && filteredFiles.length === 0 ? (
                <tr>
                  <td className="px-6 py-16 text-center text-purple-400" colSpan={5}>
                    <span className="inline-flex items-center gap-2">
                      <Loader2 className="w-5 h-5 animate-spin text-purple-500" /> 加载文件中...
                    </span>
                  </td>
                </tr>
              ) : filteredFiles.length === 0 ? (
                <tr>
                  <td className="px-6 py-16 text-center text-purple-400" colSpan={5}>
                    在仓库中未找到文件。
                  </td>
                </tr>
              ) : (
                filteredFiles.map((file) => (
                  <tr key={file.file_id} className="border-b border-purple-100/30 dark:border-zinc-800/50 hover:bg-white/50 dark:hover:bg-zinc-800/30 transition-colors group">
                    <td className="py-4 px-6 flex items-center gap-4">
                      <div className="p-2 bg-white/80 dark:bg-zinc-800 rounded-lg shadow-sm border border-purple-100 dark:border-zinc-700 group-hover:scale-110 transition-transform">
                        {getFileIcon(file.file_type)}
                      </div>
                      <div className="flex flex-col min-w-0">
                        <span title={file.filename} className="font-bold text-slate-700 dark:text-zinc-200 truncate max-w-[300px]">
                          {file.filename}
                        </span>
                        <span className="text-[10px] text-slate-400 dark:text-zinc-500 font-mono">
                          ID: {shortFileId(file.file_id)}
                        </span>
                      </div>
                    </td>
                    <td className="py-4 px-6 font-mono text-slate-500 dark:text-zinc-400">{formatFileSize(file.file_size)}</td>
                    <td className="py-4 px-6 text-slate-500 dark:text-zinc-400">{formatDate(file.uploaded_at)}</td>
                    <td className="py-4 px-6">
                      <div className="flex flex-col gap-1.5">
                        {displayStatus(file) === 'completed' ? (
                          <span className="bg-emerald-50 dark:bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border border-emerald-200 dark:border-emerald-500/20 px-2.5 py-1 rounded-md text-[11px] font-bold tracking-widest flex items-center w-max gap-1">
                            <CheckCircle2 className="h-[14px] w-[14px]" aria-hidden="true" /> 完成
                          </span>
                        ) : displayStatus(file) === 'indexed' ? (
                          <span className="bg-blue-50 dark:bg-blue-500/10 text-blue-600 dark:text-blue-400 border border-blue-200 dark:border-blue-500/20 px-2.5 py-1 rounded-md text-[11px] font-bold tracking-widest flex items-center w-max gap-1">
                            <CheckCircle2 className="h-[14px] w-[14px]" aria-hidden="true" /> 可检索
                          </span>
                        ) : displayStatus(file) === 'failed' ? (
                          <span className="bg-red-50 dark:bg-red-500/10 text-red-600 dark:text-red-400 border border-red-200 dark:border-red-500/20 px-2.5 py-1 rounded-md text-[11px] font-bold tracking-widest flex items-center w-max gap-1" title={stripAnsi(file.error_message || "")}>
                            <AlertCircle className="h-[14px] w-[14px]" aria-hidden="true" /> 失败
                          </span>
                        ) : (
                          <span className="bg-blue-50 dark:bg-blue-500/10 text-blue-600 dark:text-blue-400 border border-blue-200 dark:border-blue-500/20 px-2.5 py-1 rounded-md text-[11px] font-bold tracking-widest flex items-center w-max gap-1">
                            <Loader2 className="w-3.5 h-3.5 animate-spin" /> 处理中
                          </span>
                        )}
                        {file.error_message && (
                          <span className="text-[10px] text-red-500 line-clamp-1 max-w-[200px]" title={stripAnsi(file.error_message)}>
                            {stripAnsi(file.error_message)}
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="py-4 px-6 text-right">
                      <div className="flex items-center justify-end gap-1 opacity-0 group-hover:opacity-100 transition-opacity">
                        {!file.isVirtual && (
                          <>
                            <a href={getFileDownloadUrl(file.file_id)} target="_blank" rel="noreferrer" title={`预览 ${file.filename} (${file.file_id})`} className="text-slate-400 hover:text-blue-500 hover:bg-blue-50 dark:hover:bg-blue-500/10 p-2 rounded-lg transition-all">
                              <Eye className="h-[18px] w-[18px]" aria-hidden="true" />
                            </a>
                            {(displayStatus(file) === "completed" ||
                              displayStatus(file) === "indexed" ||
                              displayStatus(file) === "failed") && (
                              <button
                                onClick={() => void handleReprocessFile(file.file_id)}
                                disabled={reprocessingFileId === file.file_id}
                                title="重新解析并向量化"
                                className="text-slate-400 hover:text-amber-500 hover:bg-amber-50 dark:hover:bg-amber-500/10 p-2 rounded-lg transition-all disabled:opacity-50"
                              >
                                {reprocessingFileId === file.file_id ? (
                                  <Loader2 className="h-[18px] w-[18px] animate-spin" aria-hidden="true" />
                                ) : (
                                  <RefreshCw className="h-[18px] w-[18px]" aria-hidden="true" />
                                )}
                              </button>
                            )}
                            <button onClick={() => void handleDelete(file.file_id)} className="text-slate-400 hover:text-red-500 hover:bg-red-50 dark:hover:bg-red-500/10 p-2 rounded-lg transition-all">
                              <Trash2 className="h-[18px] w-[18px]" aria-hidden="true" />
                            </button>
                          </>
                        )}
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
