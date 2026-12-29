const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined) || "http://localhost:8000/api/v1";
export const DEFAULT_DATABASE_ID =
  (import.meta.env.VITE_DATABASE_ID as string | undefined) || "default";

type ApiErrorPayload = {
  message?: string;
  error?: string;
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      ...(init?.headers || {}),
    },
  });

  if (!response.ok) {
    let errorMessage = `请求失败: ${response.status}`;
    try {
      const payload = (await response.json()) as ApiErrorPayload;
      errorMessage = payload.message || payload.error || errorMessage;
    } catch {
      errorMessage = response.statusText || errorMessage;
    }
    throw new Error(errorMessage);
  }

  return (await response.json()) as T;
}

export type FileItem = {
  file_id: string;
  database_id: string;
  filename: string;
  file_type: string;
  file_size: number;
  status: string;
  uploaded_at: string;
  processed_at?: string | null;
  error_message?: string | null;
};

type FileListResponse = {
  items: FileItem[];
  total: number;
  page: number;
  size: number;
};

type FileUploadResponse = {
  file_id: string;
  filename: string;
  status: string;
  task_id?: string | null;
  message: string;
};

export type TaskStatusResponse = {
  task_id: string;
  file_id?: string | null;
  status: string;
  progress: number;
  error_message?: string | null;
  created_at?: string | null;
  started_at?: string | null;
  completed_at?: string | null;
};

type TaskListResponse = {
  items: TaskStatusResponse[];
  total: number;
};

export type SearchResultItem = {
  chunk_id: string;
  file_id: string;
  content: string;
  score: number;
  metadata?: Record<string, unknown>;
  file_metadata?: {
    file_id: string;
    filename: string;
    file_type: string;
  };
  modality?: string;
  formatted_time_range?: string | null;
};

export type SearchResponse = {
  results: SearchResultItem[];
  total: number;
  query: string;
};

export type MemPalaceStatusResponse = {
  enabled: boolean;
  available: boolean;
  mode: string;
  command: string;
  workspace: string;
  message: string;
};

export type MemPalaceSearchResponse = SearchResponse & {
  source: string;
  mode: string;
  fallback_used: boolean;
};

export type ZhuaiStatusResponse = {
  enabled: boolean;
  available: boolean;
  default_sources: string[];
  max_results: number;
  message: string;
};

export type ZhuaiCrawlImportItem = {
  title: string;
  source?: string | null;
  source_url?: string | null;
  pdf_url?: string | null;
  status: "imported" | "skipped" | "failed";
  file_id?: string | null;
  task_id?: string | null;
  message?: string | null;
};

export type ZhuaiCrawlImportResponse = {
  keyword: string;
  requested: number;
  imported: number;
  skipped: number;
  failed: number;
  items: ZhuaiCrawlImportItem[];
};

export type VideoCrawlImportItem = {
  title: string;
  platform: string;
  source_url: string;
  status: "imported" | "skipped" | "failed";
  file_id?: string | null;
  task_id?: string | null;
  message?: string | null;
};

export type VideoCrawlImportResponse = {
  keyword: string;
  platform: string;
  requested: number;
  imported: number;
  skipped: number;
  failed: number;
  items: VideoCrawlImportItem[];
};

type FilePreviewResponse = {
  file_id: string;
  filename: string;
  file_type: string;
  content: string;
};

export type ChatHistoryItem = {
  role: "user" | "assistant" | "system";
  content: string;
};

export type RunChatOptions = {
  useGraph?: boolean;
  useMemPalace?: boolean;
  mempalaceWing?: string;
  mempalaceRoom?: string;
  fileIds?: string[];
};

export type SourceCitation = {
  index: number;
  file_id: string;
  filename: string;
  file_type: string;
  chunk_id: string;
  score: number;
  content_preview: string;
  paper_title?: string | null;
  page_number?: number | null;
  section_title?: string | null;
  chunk_index?: number | null;
  file_available?: boolean;
};

type ChatResponse = {
  answer: string;
  sources: SourceCitation[];
  conversation_id?: string | null;
  agent_trace?: Array<Record<string, unknown>> | null;
  router_topology?: string | null;
};

export type EntityItem = {
  entity_id: string;
  name: string;
  entity_type: string;
  file_id: string;
  file_ids: string[];
  properties: Record<string, unknown>;
};

type EntityListResponse = {
  entities: EntityItem[];
  total: number;
  next_cursor?: string | null;
};

export type SubgraphNode = {
  entity_id: string;
  name: string;
  entity_type: string;
  file_id?: string;
  properties?: Record<string, unknown>;
};

export type SubgraphEdge = {
  source: string;
  target: string;
  relation_type: string;
};

type SubgraphResponse = {
  nodes: SubgraphNode[];
  edges: SubgraphEdge[];
};

export async function listFiles(databaseId: string, page = 1, size = 20) {
  const params = new URLSearchParams({
    database_id: databaseId,
    page: String(page),
    size: String(size),
  });
  return request<FileListResponse>(`/files?${params.toString()}`);
}

export async function uploadFile(databaseId: string, file: File) {
  const body = new FormData();
  body.append("database_id", databaseId);
  body.append("file", file);
  return request<FileUploadResponse>("/files/upload", {
    method: "POST",
    body,
  });
}

export async function deleteFile(fileId: string) {
  return request<{ success: boolean; message: string }>(`/files/${fileId}`, {
    method: "DELETE",
  });
}

export async function getTaskStatus(taskId: string) {
  return request<TaskStatusResponse>(`/tasks/${taskId}`);
}

export async function listTasks(status?: string, limit = 1000) {
  const params = new URLSearchParams();
  params.set("limit", String(limit));
  if (status) {
    params.set("status", status);
  }
  return request<TaskListResponse>(`/tasks?${params.toString()}`);
}

export async function runSearch(
  databaseId: string,
  query: string,
  topK = 10,
  fileIds?: string[]
) {
  return request<SearchResponse>("/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      database_id: databaseId,
      query,
      top_k: topK,
      filters: fileIds?.length ? { file_ids: fileIds } : undefined,
    }),
  });
}

export async function getMemPalaceStatus() {
  return request<MemPalaceStatusResponse>("/mempalace/status");
}

export async function runMemPalaceSearch(
  databaseId: string,
  query: string,
  topK = 10,
  wing?: string,
  room?: string
) {
  return request<MemPalaceSearchResponse>("/mempalace/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      database_id: databaseId,
      query,
      top_k: topK,
      wing,
      room,
    }),
  });
}

export async function getZhuaiStatus() {
  return request<ZhuaiStatusResponse>("/zhuai/status");
}

export async function runZhuaiCrawlImport(input: {
  databaseId: string;
  keyword: string;
  maxResults?: number;
  sources?: string[];
  userId?: string;
  filters?: Record<string, unknown>;
}
) {
  return request<ZhuaiCrawlImportResponse>("/zhuai/crawl/import", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      database_id: input.databaseId,
      keyword: input.keyword,
      max_results: input.maxResults ?? 5,
      sources: input.sources,
      user_id: input.userId,
      filters: input.filters,
    }),
  });
}

export async function runVideoCrawlImport(input: {
  databaseId: string;
  keyword: string;
  platform?: "bilibili";
  maxResults?: number;
  userId?: string;
}) {
  return request<VideoCrawlImportResponse>("/media/video/crawl/import", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      database_id: input.databaseId,
      keyword: input.keyword,
      platform: input.platform ?? "bilibili",
      max_results: input.maxResults ?? 5,
      user_id: input.userId,
    }),
  });
}

export async function runChat(
  databaseId: string,
  question: string,
  history: ChatHistoryItem[],
  conversationId?: string,
  options?: RunChatOptions
) {
  return request<ChatResponse>("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      database_id: databaseId,
      question,
      history,
      conversation_id: conversationId,
      use_graph: options?.useGraph ?? true,
      use_mempalace: options?.useMemPalace ?? false,
      mempalace_wing: options?.mempalaceWing,
      mempalace_room: options?.mempalaceRoom,
      ...(options?.fileIds?.length ? { file_ids: options.fileIds } : {}),
    }),
  });
}

export type ThinkingStep = {
  step_id: string;
  name: string;
  description: string;
  status: "pending" | "running" | "completed" | "error";
  progress: number;
  result?: string;
  error?: string;
};

export type EvidenceFragment = {
  id: string;
  source_id: string;
  filename: string;
  content: string;
  score: number;
  relevance?: string;
};

export type ChatStreamEvent = {
  type: "router" | "step" | "content" | "synthesize" | "end" | "error"
    | "plan_created" | "step_started" | "step_progress" | "step_completed"
    | "reasoning" | "evidence_found";
  topology?: string;
  question?: string;
  step?: number;
  action?: string;
  status?: string;
  arguments?: Record<string, unknown>;
  hits?: number;
  content?: string;
  sources?: SourceCitation[];
  graph_context?: Record<string, unknown>;
  trace?: Array<Record<string, unknown>>;
  router_topology?: string;
  message?: string;
  plan?: ThinkingStep[];
  step_id?: string;
  step_name?: string;
  step_description?: string;
  progress?: number;
  reasoning?: string;
  evidence?: EvidenceFragment;
};

export async function* runChatStream(
  databaseId: string,
  question: string,
  history: ChatHistoryItem[],
  conversationId?: string,
  options?: RunChatOptions,
  signal?: AbortSignal
): AsyncGenerator<ChatStreamEvent, void, unknown> {
  const response = await fetch(`${API_BASE_URL}/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      database_id: databaseId,
      question,
      history,
      conversation_id: conversationId,
      use_graph: options?.useGraph ?? true,
      use_mempalace: options?.useMemPalace ?? false,
      mempalace_wing: options?.mempalaceWing,
      mempalace_room: options?.mempalaceRoom,
      ...(options?.fileIds?.length ? { file_ids: options.fileIds } : {}),
    }),
    signal,
  });

  if (!response.ok) {
    let errorMessage = `请求失败: ${response.status}`;
    try {
      const payload = (await response.json()) as ApiErrorPayload;
      errorMessage = payload.message || payload.error || errorMessage;
    } catch {
      errorMessage = response.statusText || errorMessage;
    }
    throw new Error(errorMessage);
  }

  const reader = response.body?.getReader();
  if (!reader) {
    throw new Error("无法获取响应流");
  }

  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed) continue;

        if (trimmed.startsWith("data:")) {
          const jsonStr = trimmed.slice(5).trim();
          try {
            const event = JSON.parse(jsonStr) as ChatStreamEvent;
            yield event;
          } catch {
            continue;
          }
        }
      }
    }
  } finally {
    reader.releaseLock();
  }
}

export type KnowledgePaperItem = {
  paper_key: string;
  canonical_name: string;
  aliases: string[];
  arxiv_ids: string[];
  in_library: boolean;
  file_ids: string[];
  files: { file_id: string; filename: string }[];
};

export type KnowledgePapersResponse = {
  papers: KnowledgePaperItem[];
  total: number;
};

export async function listKnowledgePapers(databaseId: string) {
  const params = new URLSearchParams({ database_id: databaseId });
  return request<KnowledgePapersResponse>(
    `/knowledge/papers?${params.toString()}`
  );
}

export async function listEntities(
  databaseId: string,
  limit = 120,
  entityType?: string,
  keyword?: string,
  cursor?: string
) {
  const params = new URLSearchParams();
  params.set("database_id", databaseId);
  params.set("limit", String(limit));
  if (entityType) params.set("entity_type", entityType);
  if (keyword) params.set("keyword", keyword);
  if (cursor) params.set("cursor", cursor);
  return request<EntityListResponse>(`/knowledge/entities?${params.toString()}`);
}

export async function querySubgraph(entityIdOrName: string, depth = 2) {
  try {
    const paramsById = new URLSearchParams({
      entity_id: entityIdOrName,
      depth: String(depth),
    });
    return await request<SubgraphResponse>(`/knowledge/subgraph?${paramsById.toString()}`);
  } catch {
    const paramsByName = new URLSearchParams({
      entity_name: entityIdOrName,
      depth: String(depth),
    });
    return request<SubgraphResponse>(`/knowledge/subgraph?${paramsByName.toString()}`);
  }
}

export type GraphViewMode = "citation" | "knowledge" | "full";

export async function queryFullGraph(
  databaseId: string = DEFAULT_DATABASE_ID,
  graphMode: GraphViewMode = "full"
) {
  const params = new URLSearchParams({
    database_id: databaseId,
    graph_mode: graphMode,
  });
  return request<SubgraphResponse>(`/knowledge/graph/all?${params.toString()}`);
}

// ── 社区检测与报告 ──

export type CommunityReport = {
  community_id: string;
  level: number;
  parent_id: string | null;
  member_count: number;
  title: string;
  summary: string;
  rating: number;
  rating_explanation: string;
  findings: { summary: string; explanation: string }[];
};

export type CommunityLevel = {
  level: number;
  communities: {
    community_id: string;
    member_count: number;
    title: string;
  }[];
};

export type CommunityHierarchyResponse = {
  levels: CommunityLevel[];
  total_communities: number;
};

export async function queryCommunityHierarchy(databaseId: string = DEFAULT_DATABASE_ID) {
  const params = new URLSearchParams({ database_id: databaseId });
  return request<CommunityHierarchyResponse>(`/knowledge/communities?${params.toString()}`);
}

export async function queryCommunityReport(communityId: string) {
  return request<CommunityReport>(`/knowledge/communities/${communityId}/report`);
}

export interface KnowledgeRebuildResponse {
  database_id: string;
  files_scheduled: number;
  tasks: { file_id: string; task_id: string }[];
}

export async function rebuildKnowledgeGraph(databaseId: string, limit = 50) {
  const params = new URLSearchParams({
    database_id: databaseId,
    limit: String(limit),
  });
  return request<KnowledgeRebuildResponse>(`/knowledge/rebuild?${params.toString()}`, {
    method: "POST",
  });
}

export function getFileDownloadUrl(fileId: string) {
  return `${API_BASE_URL}/files/${fileId}/download`;
}

export async function reprocessFile(fileId: string) {
  return request<{
    file_id: string;
    filename: string;
    task_id: string;
    message: string;
  }>(`/files/${fileId}/reprocess`, { method: "POST" });
}

export async function cleanupOrphanVectors() {
  return request<{
    chroma_file_ids: number;
    mysql_file_ids: number;
    orphan_file_ids: string[];
    orphan_count: number;
    deleted_count: number;
  }>("/files/maintenance/cleanup-orphan-vectors", { method: "POST" });
}

export async function getFilePreview(fileId: string) {
  return request<FilePreviewResponse>(`/files/${fileId}/preview`);
}

export async function getSystemHealth() {
  const healthUrl = new URL("/health", API_BASE_URL).toString();
  const response = await fetch(healthUrl);
  if (!response.ok) {
    throw new Error(`健康检查失败: ${response.status}`);
  }
  return (await response.json()) as {
    status?: string;
    app?: string;
    version?: string;
  };
}
