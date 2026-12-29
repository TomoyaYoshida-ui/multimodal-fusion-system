import { FC, FormEvent, useEffect, useMemo, useState } from "react";
import { motion } from "motion/react";
import { 
  Search as SearchIcon, 
  SlidersHorizontal,
  FileText,
  FileVideo,
  AudioLines,
  ExternalLink,
  ChevronDown,
  Sparkles,
  Loader2,
  X,
  Info,
  AlertCircle,
  Eye,
  SearchX
} from "lucide-react";
import {
  DEFAULT_DATABASE_ID,
  getMemPalaceStatus,
  getFileDownloadUrl,
  getFilePreview,
  KnowledgePaperItem,
  listKnowledgePapers,
  MemPalaceSearchResponse,
  MemPalaceStatusResponse,
  runMemPalaceSearch,
  runSearch,
  SearchResponse,
  SearchResultItem,
} from "../api/client";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

export const SemanticSearch: FC = () => {
  const [query, setQuery] = useState("");
  const [isSearching, setIsSearching] = useState(false);
  const [results, setResults] = useState<SearchResultItem[]>([]);
  const [total, setTotal] = useState(0);
  const [errorMessage, setErrorMessage] = useState("");
  const [costMs, setCostMs] = useState(0);
  const [searchSource, setSearchSource] = useState<"default" | "mempalace">("default");
  const [memStatus, setMemStatus] = useState<MemPalaceStatusResponse | null>(null);
  const [memStatusError, setMemStatusError] = useState("");
  const [searchMeta, setSearchMeta] = useState<{source: string; mode: string; fallbackUsed: boolean} | null>(null);
  const [previewFile, setPreviewFile] = useState<{url: string, name: string, type: string} | null>(null);
  const [previewContent, setPreviewContent] = useState("");
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState("");
  const [papers, setPapers] = useState<KnowledgePaperItem[]>([]);
  const [selectedPaperKey, setSelectedPaperKey] = useState("");

  useEffect(() => {
    const loadPapers = async () => {
      try {
        const response = await listKnowledgePapers(DEFAULT_DATABASE_ID);
        setPapers(response.papers || []);
      } catch {
        setPapers([]);
      }
    };
    void loadPapers();
  }, []);

  const selectedPaperFileIds = useMemo(() => {
    if (!selectedPaperKey) return undefined;
    const paper = papers.find((p) => p.paper_key === selectedPaperKey);
    return paper?.file_ids?.length ? paper.file_ids : undefined;
  }, [papers, selectedPaperKey]);

  const isMemPalaceSearchResponse = (
    response: SearchResponse | MemPalaceSearchResponse
  ): response is MemPalaceSearchResponse =>
    typeof (response as MemPalaceSearchResponse).source === "string" &&
    typeof (response as MemPalaceSearchResponse).mode === "string" &&
    typeof (response as MemPalaceSearchResponse).fallback_used === "boolean";

  useEffect(() => {
    const loadStatus = async () => {
      try {
        const response = await getMemPalaceStatus();
        setMemStatus(response);
        setMemStatusError("");
      } catch (error) {
        const message = error instanceof Error ? error.message : "状态获取失败";
        setMemStatusError(message);
        setMemStatus(null);
      }
    };
    void loadStatus();
  }, []);

  const highlight = (text: string) => {
    const keyword = query.trim();
    if (!keyword) return text;
    const escaped = keyword.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    return text.replace(
      new RegExp(escaped, "gi"),
      (matched) =>
        `<mark style="background:#0066FF26;color:#0066FF;padding:0 4px;border-radius:4px;">${matched}</mark>`
    );
  };

  const normalizedResults = useMemo(
    () =>
      results.map((result) => {
        const fileType = (result.file_metadata?.file_type || "").toLowerCase();
        const modality = (result.modality || "").toLowerCase();
        
        // 判定显示类型
        let displayType: 'video' | 'audio' | 'text' = 'text';
        if (modality === 'video' || ['mp4', 'avi', 'mov', 'mkv', 'webm'].includes(fileType)) {
          displayType = 'video';
        } else if (modality === 'audio' || ['mp3', 'wav', 'm4a', 'flac', 'ogg'].includes(fileType)) {
          displayType = 'audio';
        }

        return {
          id: result.chunk_id,
          fileId: result.file_id,
          title:
            (result.metadata?.paper_title as string | undefined) ||
            result.file_metadata?.filename ||
            result.file_id,
          type: fileType || modality || "doc",
          displayType,
          file: result.file_metadata?.filename || result.file_id,
          paperTitle: result.metadata?.paper_title as string | undefined,
          snippet: highlight(result.content),
          score: Math.round(result.score * 100),
          timestamp: result.formatted_time_range || undefined,
          externalUrl: (result.metadata?.external_url as string | undefined) || undefined,
        };
      }),
    [results, query]
  );

  const handleSearch = async (e: FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setIsSearching(true);
    setErrorMessage("");
    setSearchMeta(null);
    const startedAt = performance.now();
    try {
      const response: SearchResponse | MemPalaceSearchResponse =
        searchSource === "mempalace"
          ? await runMemPalaceSearch(DEFAULT_DATABASE_ID, query, 10)
          : await runSearch(
              DEFAULT_DATABASE_ID,
              query,
              10,
              selectedPaperFileIds
            );
      setResults(response.results);
      setTotal(response.total);
      if (isMemPalaceSearchResponse(response)) {
        setSearchMeta({
          source: response.source,
          mode: response.mode,
          fallbackUsed: response.fallback_used,
        });
      } else {
        setSearchMeta(null);
      }
      setCostMs(Math.round(performance.now() - startedAt));
    } catch (error) {
      const message = error instanceof Error ? error.message : "检索失败";
      setErrorMessage(message);
      setResults([]);
      setTotal(0);
    } finally {
      setIsSearching(false);
    }
  };

  const handleOpenPreview = async (fileId: string, name: string) => {
    const ext = name.split(".").pop()?.toLowerCase() || "";
    const url = getFileDownloadUrl(fileId);
    setPreviewFile({ url, name, type: ext });
    setPreviewError("");
    setPreviewContent("");
    const textPreviewTypes = ["docx", "xlsx", "md", "txt", "csv", "pdf"];
    if (!textPreviewTypes.includes(ext)) {
      setPreviewLoading(false);
      return;
    }
    setPreviewLoading(true);
    try {
      const response = await getFilePreview(fileId);
      setPreviewContent(response.content || "");
    } catch (error) {
      const message = error instanceof Error ? error.message : "预览加载失败";
      setPreviewError(message);
    } finally {
      setPreviewLoading(false);
    }
  };

  return (
    <div className="flex-1 p-8 overflow-y-auto space-y-6 relative z-10">
      {/* Search Header Section */}
      <section className="flex flex-col items-center text-center mt-12 mb-10 w-full gap-8 relative z-10">
        <h2 className="text-4xl font-black text-slate-800 dark:text-zinc-100 tracking-tight">语义知识检索</h2>
        
        {/* Search Input Bar */}
        <form onSubmit={handleSearch} className="w-full max-w-4xl relative group">
          <div className="absolute inset-0 bg-purple-500/20 blur-2xl rounded-full opacity-0 group-focus-within:opacity-100 transition-opacity duration-500"></div>
          <div className="relative flex items-center bg-white/80 dark:bg-zinc-900/80 backdrop-blur-xl border-2 border-white/50 dark:border-white/5 rounded-full shadow-[0_8px_30px_rgb(0,0,0,0.04)] dark:shadow-[0_8px_30px_rgb(0,0,0,0.1)] hover:shadow-[0_8px_30px_rgb(0,0,0,0.08)] transition-all focus-within:border-purple-400 focus-within:shadow-[0_0_20px_rgba(168,85,247,0.3)] p-2 pl-6">
            <Sparkles className="h-6 w-6 text-purple-500" aria-hidden="true" />
            <input 
              className="flex-1 bg-transparent border-none outline-none font-medium text-slate-800 dark:text-zinc-100 placeholder-slate-400 dark:placeholder-zinc-500 focus:ring-0 px-4 h-14 text-lg" 
              placeholder="在您的知识库中搜索概念..." 
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            <button 
              type="submit"
              disabled={isSearching}
              className="bg-gradient-to-r from-purple-500 to-indigo-500 text-white rounded-full px-10 py-3.5 font-bold text-base hover:from-purple-600 hover:to-indigo-600 transition-all shadow-lg shadow-purple-500/30 hover:shadow-purple-500/50 hover:scale-105 disabled:opacity-70 disabled:hover:scale-100 flex items-center gap-2"
            >
              {isSearching ? <Loader2 className="w-5 h-5 animate-spin" /> : null}
              分析
            </button>
          </div>
        </form>

        {/* Mode Toggle */}
        <div className="flex items-center bg-white/50 dark:bg-zinc-900/50 backdrop-blur-md border border-white/50 dark:border-white/5 rounded-full p-1 shadow-sm relative">
          <button 
            type="button"
            onClick={() => setSearchSource("default")}
            className={`relative z-10 px-6 py-2 rounded-full font-bold text-sm transition-all ${searchSource === "default" ? "bg-white dark:bg-zinc-800 text-purple-600 dark:text-purple-400 shadow-md" : "text-slate-500 dark:text-zinc-400 hover:text-slate-700 dark:hover:text-zinc-200"}`}
          >
            默认搜索
          </button>
          <button 
            type="button"
            onClick={() => setSearchSource("mempalace")}
            className={`relative z-10 px-6 py-2 rounded-full font-bold text-sm transition-all ${searchSource === "mempalace" ? "bg-white dark:bg-zinc-800 text-purple-600 dark:text-purple-400 shadow-md" : "text-slate-500 dark:text-zinc-400 hover:text-slate-700 dark:hover:text-zinc-200"}`}
          >
            MemPalace 搜索
          </button>
        </div>

        <p className="text-sm font-medium text-slate-500 dark:text-zinc-400 flex items-center gap-2 bg-white/30 dark:bg-zinc-900/30 px-4 py-1.5 rounded-full border border-white/20 dark:border-white/5">
          MemPalace 状态:
          <span className="font-bold text-slate-700 dark:text-zinc-200">
            {memStatus ? `${memStatus.available ? "可用" : "不可用"} (${memStatus.mode})` : "未连接"}
          </span>
          {memStatus && !memStatus.available && (
            <span className="text-xs font-bold text-red-500 bg-red-50 dark:bg-red-500/10 px-2 py-0.5 rounded-md border border-red-200 dark:border-red-500/20">
              {memStatus.message}
            </span>
          )}
          {memStatusError ? <span className="text-red-500 font-bold">{memStatusError}</span> : null}
        </p>
      </section>

      {/* Filters & Results Layout */}
      <section className="flex-1 w-full max-w-7xl mx-auto flex flex-col gap-6 relative z-10">
        {/* Filter Panel */}
        <div className="flex flex-col gap-4 mb-2">
          <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between border-b border-slate-200/50 dark:border-zinc-800/50 pb-4 gap-4">
            <div className="flex items-center gap-3">
              <label className="text-xs font-bold text-slate-500 dark:text-zinc-400 uppercase tracking-widest">
                按论文过滤
              </label>
              <select
                value={selectedPaperKey}
                onChange={(e) => setSelectedPaperKey(e.target.value)}
                className="text-sm rounded-lg border border-slate-200 dark:border-zinc-700 bg-white/80 dark:bg-zinc-900/80 px-3 py-1.5 min-w-[220px]"
              >
                <option value="">全部论文</option>
                {papers.map((paper) => (
                  <option key={paper.paper_key} value={paper.paper_key}>
                    {paper.canonical_name}
                    {paper.in_library ? "" : "（未入库）"}
                  </option>
                ))}
              </select>
            </div>
            {searchMeta ? (
              <div className="rounded-full border border-purple-200 dark:border-purple-500/20 bg-purple-50 dark:bg-purple-500/10 px-4 py-1.5 text-xs font-bold text-purple-600 dark:text-purple-400 flex items-center gap-2 shadow-sm">
                <Info className="h-[14px] w-[14px]" aria-hidden="true" />
                来源: {searchMeta.source} | 模式: {searchMeta.mode} | 回退: {searchMeta.fallbackUsed ? "是" : "否"}
              </div>
            ) : null}
          </div>

          <div className="flex items-center justify-between">
            <span className="text-sm font-medium text-slate-500 dark:text-zinc-400">
              在多模态集群中找到 <strong className="text-slate-800 dark:text-zinc-100">{total}</strong> 个相关片段。 {costMs > 0 && <span className="text-xs bg-slate-100 dark:bg-zinc-800 px-1.5 py-0.5 rounded ml-1">{costMs}ms</span>}
            </span>
            <div className="flex items-center gap-2">
              <span className="text-xs font-bold text-slate-400 uppercase tracking-widest">排序方式:</span>
              <span className="text-sm font-bold text-purple-500 cursor-pointer border-b-2 border-purple-500 pb-0.5 hover:text-purple-600 transition-colors">相关度得分</span>
            </div>
          </div>
        </div>

        {errorMessage && (
          <div className="mb-4 rounded-xl border border-red-200 dark:border-red-500/20 bg-red-50 dark:bg-red-500/10 px-4 py-3 text-sm font-bold text-red-500 flex items-center gap-2 shadow-sm">
            <AlertCircle className="h-4 w-4" aria-hidden="true" />
            {errorMessage}
          </div>
        )}

        {/* Results Bento Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {normalizedResults.map((result, idx) => (
            <div 
              key={result.id}
              className="bg-white/70 dark:bg-zinc-900/70 backdrop-blur-xl border border-white/50 dark:border-white/5 rounded-2xl p-6 shadow-[0_8px_30px_rgb(0,0,0,0.04)] dark:shadow-[0_8px_30px_rgb(0,0,0,0.1)] flex flex-col gap-5 group hover:shadow-[0_8px_30px_rgb(0,0,0,0.08)] hover:border-purple-200 dark:hover:border-purple-500/30 transition-all relative overflow-hidden"
            >
              <div className="absolute left-0 top-0 w-1.5 h-full bg-gradient-to-b from-purple-400 to-indigo-500 opacity-50 group-hover:opacity-100 transition-opacity"></div>
              
              <div className="flex justify-between items-start">
                <div className="flex items-center gap-4">
                  <div className="w-12 h-12 rounded-xl bg-purple-50 dark:bg-purple-500/10 flex items-center justify-center border border-purple-100 dark:border-purple-500/20 shadow-sm group-hover:scale-110 transition-transform">
                    {result.displayType === 'video' ? (
                      <FileVideo className="h-6 w-6 text-purple-500" aria-hidden="true" />
                    ) : result.displayType === 'audio' ? (
                      <AudioLines className="h-6 w-6 text-purple-500" aria-hidden="true" />
                    ) : (
                      <FileText className="h-6 w-6 text-purple-500" aria-hidden="true" />
                    )}
                  </div>
                  <div className="flex-1 min-w-0 pr-4">
                    <h3 className="text-lg font-bold text-slate-800 dark:text-zinc-100 truncate hover:text-purple-600 dark:hover:text-purple-400 cursor-pointer transition-colors" onClick={() => {
                        if (result.externalUrl) {
                          window.open(result.externalUrl, "_blank", "noopener,noreferrer");
                        } else {
                          void handleOpenPreview(result.fileId, result.title);
                        }
                      }}>
                      {result.title}
                    </h3>
                    <div className="flex items-center gap-2 mt-1.5">
                      <p className="text-[11px] font-bold text-slate-500 dark:text-zinc-400 uppercase tracking-widest truncate bg-slate-100 dark:bg-zinc-800 px-2 py-0.5 rounded-md">
                        {result.type} • {result.file}
                      </p>
                      {result.timestamp && (
                        <span className="font-mono text-[10px] font-bold bg-indigo-50 dark:bg-indigo-500/10 text-indigo-600 dark:text-indigo-400 border border-indigo-200 dark:border-indigo-500/20 px-1.5 py-0.5 rounded">{result.timestamp}</span>
                      )}
                    </div>
                  </div>
                </div>
                {result.externalUrl && (
                  <a href={result.externalUrl} target="_blank" rel="noreferrer" className="p-2 rounded-xl hover:bg-purple-50 dark:hover:bg-purple-500/10 hover:text-purple-500 transition-colors text-slate-400">
                    <ExternalLink className="h-5 w-5" aria-hidden="true" />
                  </a>
                )}
              </div>

              <div className="bg-slate-50/50 dark:bg-zinc-800/30 rounded-xl p-5 border border-slate-100 dark:border-zinc-800/50 relative flex-1 group-hover:bg-purple-50/30 dark:group-hover:bg-purple-500/5 transition-colors">
                <p 
                  className="text-sm font-medium text-slate-600 dark:text-zinc-300 leading-relaxed line-clamp-4 prose-mark:bg-purple-200/50 dark:prose-mark:bg-purple-500/30 prose-mark:text-purple-700 dark:prose-mark:text-purple-300 prose-mark:font-bold prose-mark:px-1.5 prose-mark:py-0.5 prose-mark:rounded-md" 
                  dangerouslySetInnerHTML={{ __html: result.snippet }} 
                />
              </div>

              <div className="mt-auto flex items-center justify-between pt-2">
                <div className="flex items-center gap-4 w-1/2">
                  <div className="flex items-center gap-3 w-full max-w-[200px]">
                    <span className="text-[11px] font-black text-purple-600 dark:text-purple-400 w-10">{result.score}%</span>
                    <div className="h-2 w-full bg-slate-100 dark:bg-zinc-800 rounded-full overflow-hidden shadow-inner">
                      <div className="h-full bg-gradient-to-r from-purple-400 to-indigo-500 shadow-[0_0_10px_rgba(168,85,247,0.5)] rounded-full relative">
                        <div className="absolute inset-0 bg-white/20 w-1/2 animate-[translateX_1s_infinite]"></div>
                      </div>
                    </div>
                  </div>
                </div>
                <button 
                  onClick={() => {
                    if (result.externalUrl) {
                      window.open(result.externalUrl, "_blank", "noopener,noreferrer");
                    } else {
                      void handleOpenPreview(result.fileId, result.title);
                    }
                  }}
                  className="px-5 py-2.5 rounded-xl bg-white dark:bg-zinc-800 border border-slate-200 dark:border-zinc-700 text-xs font-bold text-slate-700 dark:text-zinc-200 hover:border-purple-300 hover:text-purple-600 dark:hover:text-purple-400 hover:shadow-md transition-all flex items-center gap-2"
                >
                  预览 <Eye className="h-[18px] w-[18px]" aria-hidden="true" />
                </button>
              </div>
            </div>
          ))}
          
          {normalizedResults.length === 0 && !isSearching && query && (
            <div className="col-span-full flex flex-col items-center justify-center py-24 text-slate-500 dark:text-zinc-400 gap-4 bg-white/50 dark:bg-zinc-900/50 backdrop-blur-xl rounded-2xl border-2 border-slate-200 dark:border-zinc-800 border-dashed shadow-sm">
              <SearchX className="h-12 w-12 opacity-50" aria-hidden="true" />
              <p className="text-base font-bold">未找到关于 "{query}" 的结果。请尝试调整您的过滤条件或搜索词。</p>
            </div>
          )}
        </div>
      </section>

      {/* Preview Modal Overlay */}
      {previewFile && (
        <div className="fixed inset-0 z-[100] flex items-center justify-center bg-slate-900/40 dark:bg-black/60 backdrop-blur-sm p-6">
          <div className="bg-white/90 dark:bg-zinc-950/90 backdrop-blur-2xl rounded-2xl w-full max-w-5xl h-[90vh] flex flex-col shadow-2xl overflow-hidden border border-white/20 dark:border-white/10">
            <div className="flex items-center justify-between p-5 border-b border-slate-200 dark:border-zinc-800 bg-slate-50/50 dark:bg-zinc-900/50">
              <h3 className="text-lg font-bold text-slate-800 dark:text-zinc-100 flex items-center gap-3">
                <span className="p-2 bg-purple-50 dark:bg-purple-500/10 text-purple-500 rounded-lg">
                  <FileText className="h-5 w-5" aria-hidden="true" />
                </span>
                {previewFile.name}
              </h3>
              <div className="flex items-center gap-3">
                <a 
                  href={previewFile.url} 
                  target="_blank" 
                  rel="noreferrer"
                  className="px-4 py-2 text-xs font-bold bg-white dark:bg-zinc-800 hover:bg-slate-50 dark:hover:bg-zinc-700 border border-slate-200 dark:border-zinc-700 rounded-xl transition-all text-slate-700 dark:text-zinc-200 flex items-center gap-1.5 shadow-sm"
                >
                  <ExternalLink className="h-4 w-4" aria-hidden="true" /> 打开原文件
                </a>
                <button 
                  onClick={() => {
                    setPreviewFile(null);
                    setPreviewContent("");
                    setPreviewError("");
                  }}
                  className="w-9 h-9 flex items-center justify-center text-slate-500 hover:text-red-500 hover:bg-red-50 dark:hover:bg-red-500/10 rounded-xl transition-colors border border-transparent hover:border-red-200 dark:hover:border-red-500/20"
                >
                  <X className="h-5 w-5" aria-hidden="true" />
                </button>
              </div>
            </div>
            
            <div className="flex-1 overflow-auto p-8 bg-slate-50/30 dark:bg-[#0a0a0a]">
              {previewLoading ? (
                <div className="h-full flex items-center justify-center text-slate-500 flex-col gap-4">
                  <Loader2 className="w-10 h-10 animate-spin text-purple-500" />
                  <span className="text-sm font-bold">正在加载预览...</span>
                </div>
              ) : previewError ? (
                <div className="h-full flex flex-col items-center justify-center text-center gap-4">
                  <AlertCircle className="h-12 w-12 text-red-500 opacity-80" aria-hidden="true" />
                  <p className="text-sm font-bold text-red-500">{previewError}</p>
                  <a
                    href={previewFile.url}
                    target="_blank"
                    rel="noreferrer"
                    className="px-6 py-2.5 text-sm font-bold bg-red-500 text-white rounded-xl shadow-lg shadow-red-500/30 hover:bg-red-600 transition-colors mt-2"
                  >
                    下载文件
                  </a>
                </div>
              ) : previewContent ? (
                <article className="prose prose-slate dark:prose-invert max-w-none bg-white dark:bg-zinc-900 border border-slate-200 dark:border-zinc-800 rounded-2xl p-10 prose-headings:text-slate-800 dark:prose-headings:text-zinc-100 prose-p:text-slate-600 dark:prose-p:text-zinc-300 prose-strong:text-purple-600 dark:prose-strong:text-purple-400 font-medium text-sm mx-auto shadow-sm">
                  <ReactMarkdown remarkPlugins={[remarkGfm]}>
                    {previewContent}
                  </ReactMarkdown>
                </article>
              ) : ["jpg", "jpeg", "png", "gif", "webp"].includes(previewFile.type) ? (
                <div className="h-full flex items-center justify-center p-4">
                  <img src={previewFile.url} alt={previewFile.name} className="max-w-full max-h-full object-contain rounded-2xl shadow-lg border border-slate-200 dark:border-zinc-800 bg-white/50 dark:bg-zinc-900/50" />
                </div>
              ) : ["mp4", "webm", "mov", "avi"].includes(previewFile.type) ? (
                <div className="h-full flex items-center justify-center p-4">
                  <video src={previewFile.url} controls className="w-full max-w-4xl rounded-2xl shadow-lg border border-slate-200 dark:border-zinc-800 bg-black" />
                </div>
              ) : ["mp3", "wav", "m4a", "ogg", "flac"].includes(previewFile.type) ? (
                <div className="h-full flex items-center justify-center p-4">
                  <div className="w-full max-w-xl bg-white dark:bg-zinc-900 p-10 rounded-3xl border border-slate-200 dark:border-zinc-800 flex flex-col items-center gap-8 shadow-xl">
                    <div className="w-24 h-24 bg-purple-50 dark:bg-purple-500/10 rounded-full flex items-center justify-center text-purple-500 shadow-inner border border-purple-100 dark:border-purple-500/20">
                      <AudioLines className="h-12 w-12" aria-hidden="true" />
                    </div>
                    <audio src={previewFile.url} controls className="w-full" />
                  </div>
                </div>
              ) : (
                <div className="h-full flex flex-col items-center justify-center text-center gap-4">
                  <FileText className="h-12 w-12 text-slate-400 opacity-50" aria-hidden="true" />
                  <p className="text-sm font-bold text-slate-500">该类型文件不支持在线预览。</p>
                  <a
                    href={previewFile.url}
                    target="_blank"
                    rel="noreferrer"
                    className="px-6 py-2.5 text-sm font-bold bg-gradient-to-r from-purple-500 to-indigo-500 text-white rounded-xl mt-4 shadow-lg shadow-purple-500/30 hover:scale-105 transition-all"
                  >
                    下载文件
                  </a>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
