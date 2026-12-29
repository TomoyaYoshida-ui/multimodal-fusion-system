"""
API 请求/响应模型定义

使用 Pydantic 进行参数校验和序列化

Requirements: 7.5, 7.6
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

# ==================== 通用响应模型 ====================


class BaseResponse(BaseModel):
    """基础响应模型"""

    success: bool = True
    message: Optional[str] = None


class ErrorResponse(BaseModel):
    """错误响应模型"""

    error: str
    message: str
    detail: Optional[Any] = None


class PaginatedResponse(BaseModel):
    """分页响应模型"""

    items: List[Any]
    total: int
    page: int
    size: int
    pages: int


# ==================== 文件管理模型 ====================


class FileMetadataResponse(BaseModel):
    """文件元数据响应"""

    file_id: str
    database_id: str
    filename: str
    file_type: str
    file_size: int
    content_hash: str
    status: str
    error_message: Optional[str] = None
    uploaded_at: datetime
    processed_at: Optional[datetime] = None
    user_id: Optional[str] = None

    class Config:
        from_attributes = True


class FileUploadResponse(BaseModel):
    """文件上传响应"""

    file_id: str
    filename: str
    status: str
    task_id: Optional[str] = None
    message: str = "File uploaded successfully"


class FileDeleteResponse(BaseModel):
    """文件删除响应"""

    success: bool
    message: str


class FileListResponse(BaseModel):
    """文件列表响应"""

    items: List[FileMetadataResponse]
    total: int
    page: int
    size: int


# ==================== 检索模型 ====================


class SearchRequest(BaseModel):
    """检索请求"""

    query: str = Field(..., min_length=1, description="查询文本")
    database_id: str = Field(..., min_length=1, description="知识库ID")
    top_k: int = Field(default=10, ge=1, le=100, description="返回结果数量")
    filters: Optional[Dict[str, Any]] = Field(default=None, description="过滤条件")

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("查询文本不能为空")
        return v.strip()

    @field_validator("database_id")
    @classmethod
    def validate_database_id(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("知识库ID不能为空")
        return v.strip()


class SearchFilterRequest(BaseModel):
    """检索过滤条件"""

    file_types: Optional[List[str]] = Field(default=None, description="文件类型过滤")
    date_start: Optional[datetime] = Field(default=None, description="开始时间")
    date_end: Optional[datetime] = Field(default=None, description="结束时间")
    file_ids: Optional[List[str]] = Field(default=None, description="文件ID过滤")


class SearchResultItem(BaseModel):
    """检索结果项"""

    chunk_id: str
    file_id: str
    content: str
    score: float
    metadata: Optional[Dict[str, Any]] = None
    file_metadata: Optional[Dict[str, Any]] = None
    # Temporal metadata for audio/video
    modality: Optional[str] = None
    start_time: Optional[float] = None  # seconds
    end_time: Optional[float] = None  # seconds
    formatted_time_range: Optional[str] = None  # formatted as "MM:SS - MM:SS"


class SearchResponse(BaseModel):
    """检索响应"""

    results: List[SearchResultItem]
    total: int
    query: str


class MemPalaceStatusResponse(BaseModel):
    enabled: bool
    available: bool
    mode: str
    command: str
    workspace: str
    message: str


class MemPalaceSearchRequest(SearchRequest):
    wing: Optional[str] = Field(default=None, description="Wing 过滤")
    room: Optional[str] = Field(default=None, description="Room 过滤")


class MemPalaceSearchResponse(SearchResponse):
    source: str
    mode: str
    fallback_used: bool


class ZhuaiStatusResponse(BaseModel):
    enabled: bool
    available: bool
    default_sources: List[str]
    max_results: int
    message: str


class ZhuaiSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="学术检索关键词")
    max_results: int = Field(default=20, ge=1, le=100, description="返回条数")
    sources: Optional[List[str]] = Field(default=None, description="数据源列表")
    filters: Optional[Dict[str, Any]] = Field(
        default=None,
        description="高级过滤参数（author/title/journal/year/quartile等）",
    )
    include_diagnostics: bool = Field(default=False, description="是否返回诊断信息")

    @field_validator("query")
    @classmethod
    def validate_zhuai_query(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("检索关键词不能为空")
        return v.strip()


class ZhuaiSearchResult(BaseModel):
    title: str
    authors: str
    abstract: Optional[str] = None
    publication_date: Optional[str] = None
    journal: Optional[str] = None
    doi: Optional[str] = None
    pmid: Optional[str] = None
    arxiv_id: Optional[str] = None
    pdf_url: Optional[str] = None
    source_url: Optional[str] = None
    citations: int = 0
    source: Optional[str] = None
    year: Optional[int] = None
    can_download: bool = False
    has_html: bool = False


class ZhuaiSearchResponse(BaseModel):
    query: str
    total: int
    papers: List[ZhuaiSearchResult]
    diagnostics: Optional[Dict[str, str]] = None


class ZhuaiCrawlImportRequest(BaseModel):
    database_id: str = Field(..., min_length=1, description="知识库ID")
    keyword: str = Field(..., min_length=1, description="论文关键词")
    max_results: int = Field(default=5, ge=1, le=20, description="最多入库数量")
    sources: Optional[List[str]] = Field(default=None, description="数据源列表")
    filters: Optional[Dict[str, Any]] = Field(default=None, description="高级过滤参数")
    user_id: Optional[str] = Field(default=None, description="用户ID（可选）")

    @field_validator("database_id")
    @classmethod
    def validate_zhuai_database_id(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("知识库ID不能为空")
        return v.strip()

    @field_validator("keyword")
    @classmethod
    def validate_zhuai_keyword(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("关键词不能为空")
        return v.strip()


class ZhuaiCrawlImportItem(BaseModel):
    title: str
    source: Optional[str] = None
    source_url: Optional[str] = None
    pdf_url: Optional[str] = None
    status: str
    file_id: Optional[str] = None
    task_id: Optional[str] = None
    message: Optional[str] = None


class ZhuaiCrawlImportResponse(BaseModel):
    keyword: str
    requested: int
    imported: int
    skipped: int
    failed: int
    items: List[ZhuaiCrawlImportItem]


class VideoCrawlImportRequest(BaseModel):
    database_id: str = Field(..., min_length=1, description="知识库ID")
    keyword: str = Field(..., min_length=1, description="搜索关键词")
    platform: str = Field(
        default="bilibili",
        description="搜索平台：bilibili",
    )
    max_results: int = Field(default=5, ge=1, le=20, description="搜索并尝试入库的数量")
    user_id: Optional[str] = Field(default=None, description="用户ID（可选）")

    @field_validator("database_id")
    @classmethod
    def validate_video_database_id(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("知识库ID不能为空")
        return v.strip()

    @field_validator("keyword")
    @classmethod
    def validate_keyword(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("关键词不能为空")
        return v.strip()

    @field_validator("platform")
    @classmethod
    def validate_video_platform(cls, v: str) -> str:
        normalized = (v or "").strip().lower()
        allowed = {"bilibili"}
        if normalized not in allowed:
            raise ValueError(
                f"不支持的平台: {v}，支持值为: {', '.join(sorted(allowed))}"
            )
        return normalized


class VideoCrawlImportItem(BaseModel):
    title: str
    platform: str
    source_url: str
    status: str
    file_id: Optional[str] = None
    task_id: Optional[str] = None
    message: Optional[str] = None


class VideoCrawlImportResponse(BaseModel):
    keyword: str
    platform: str
    requested: int
    imported: int
    skipped: int
    failed: int
    items: List[VideoCrawlImportItem]


# ==================== 问答模型 ====================


class ChatMessage(BaseModel):
    """对话消息"""

    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str


class ChatRequest(BaseModel):
    """问答请求"""

    question: str = Field(..., min_length=1, description="用户问题")
    database_id: str = Field(..., min_length=1, description="知识库ID")
    history: Optional[List[ChatMessage]] = Field(default=None, description="对话历史")
    use_graph: bool = Field(default=False, description="是否使用知识图谱增强")
    use_mempalace: bool = Field(default=False, description="是否启用 MemPalace 记忆增强")
    mempalace_wing: Optional[str] = Field(default=None, description="MemPalace Wing 过滤（预留）")
    mempalace_room: Optional[str] = Field(default=None, description="MemPalace Room 过滤（预留）")
    conversation_id: Optional[str] = Field(
        default=None, description="对话ID（用于多轮对话）"
    )
    file_ids: Optional[List[str]] = Field(
        default=None, description="限定检索的文件ID列表"
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("问题不能为空")
        return v.strip()

    @field_validator("database_id")
    @classmethod
    def validate_database_id(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("知识库ID不能为空")
        return v.strip()


class SourceCitation(BaseModel):
    """来源引用"""

    index: int
    file_id: str
    filename: str
    file_type: str
    chunk_id: str
    score: float
    content_preview: str
    paper_title: Optional[str] = Field(default=None, description="注册表论文标题")
    page_number: Optional[int] = Field(default=None, description="片段所在页码")
    section_title: Optional[str] = Field(default=None, description="片段所在章节标题")
    chunk_index: Optional[int] = Field(default=None, description="文件内分块序号")
    file_available: bool = Field(
        default=True, description="源文件在资源库中是否仍可下载"
    )


class ChatResponse(BaseModel):
    """问答响应"""

    answer: str
    sources: List[SourceCitation]
    graph_context: Optional[Dict[str, Any]] = None
    conversation_id: Optional[str] = None
    agent_trace: Optional[List[Dict[str, Any]]] = Field(
        default=None, description="Agent 工具调用轨迹"
    )
    router_topology: Optional[str] = Field(
        default=None, description="查询路由通道 vector/graph/complex"
    )
    validation_warnings: List[str] = Field(
        default_factory=list, description="引用验证警告列表"
    )


# ==================== 知识图谱模型 ====================


class EntityResponse(BaseModel):
    """实体响应"""

    entity_id: str
    name: str
    entity_type: str
    file_id: str
    properties: Dict[str, Any] = {}
    file_ids: List[str] = Field(default_factory=list)


class EntityListRequest(BaseModel):
    """实体列表请求"""

    database_id: Optional[str] = None
    entity_type: Optional[str] = None
    keyword: Optional[str] = None
    limit: int = Field(default=100, ge=1, le=1000)


class EntityListResponse(BaseModel):
    """实体列表响应"""

    entities: List[EntityResponse]
    total: int


class SubgraphRequest(BaseModel):
    """子图查询请求"""

    entity_id: Optional[str] = None
    entity_name: Optional[str] = None
    depth: int = Field(default=2, ge=1, le=5)


class GraphNode(BaseModel):
    """图节点"""

    entity_id: str
    name: str
    entity_type: str
    file_id: str = ""
    properties: Dict[str, Any] = {}


class GraphEdge(BaseModel):
    """图边"""

    source: str
    target: str
    relation_type: str
    properties: Dict[str, Any] = {}


class SubgraphResponse(BaseModel):
    """子图响应"""

    nodes: List[GraphNode]
    edges: List[GraphEdge]


# ==================== 任务状态模型 ====================


class TaskStatusResponse(BaseModel):
    """任务状态响应"""

    task_id: str
    file_id: Optional[str] = None
    status: str
    progress: int
    error_message: Optional[str] = None
    created_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class TaskListResponse(BaseModel):
    """任务列表响应"""

    items: List[TaskStatusResponse]
    total: int
