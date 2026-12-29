# config/settings.py
"""
多模态融合分析系统配置管理
支持生产环境和本地开发环境
"""
from functools import lru_cache
from typing import List, Optional

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """系统配置类"""

    # 应用配置
    APP_NAME: str = "Multimodal Fusion System"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # 环境配置
    ENVIRONMENT: str = "development"  # development, production
    USE_LOCAL_STORAGE: bool = True  # 开发环境使用本地文件系统
    USE_SQLITE: bool = True  # 开发环境使用 SQLite
    USE_MEMORY_GRAPH: bool = False  # 开发环境使用内存图

    MODEL_OFFLINE: bool = False

    # 本地存储配置（开发环境）
    LOCAL_STORAGE_PATH: str = "./uploads"
    SQLITE_PATH: str = "./data/multimodal.db"

    # MinIO 配置（生产环境）
    MINIO_ENDPOINT: str = ""
    MINIO_ACCESS_KEY: str = ""
    MINIO_SECRET_KEY: str = ""
    MINIO_BUCKET: str = ""
    MINIO_SECURE: bool = False

    # MySQL 配置（生产环境）
    MYSQL_HOST: str = ""
    MYSQL_PORT: int = 3306
    MYSQL_USER: str = ""
    MYSQL_PASSWORD: str = ""
    MYSQL_DATABASE: str = ""

    # ChromaDB 配置
    CHROMA_PERSIST_DIR: str = "./data/chroma"
    CHROMA_COLLECTION_NAME: str = "document_chunks"

    # Neo4j 配置（生产环境）
    NEO4J_URI: str = ""
    NEO4J_USER: str = ""
    NEO4J_PASSWORD: str = ""

    # Embedding 模型配置
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    EMBEDDING_MODEL_PATH: Optional[str] = None
    EMBEDDING_DIMENSION: int = 1024
    EMBEDDING_API_URL: Optional[str] = None  # 使用 API 时配置

    # Reranker 模型配置
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"
    RERANKER_MODEL_PATH: Optional[str] = None

    # LLM 配置
    LLM_PROVIDER: str = "deepseek"  # deepseek, qwen, openai
    LLM_API_KEY: str = ""
    LLM_API_URL: str = "https://api.deepseek.com/v1"
    LLM_MODEL: str = "deepseek-chat"
    LLM_MAX_TOKENS: int = 4096
    LLM_TEMPERATURE: float = 0.7

    # 文档处理配置
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    ENABLE_DYNAMIC_CHUNKING: bool = True
    DOCUMENT_CHUNK_SIZE: int = 700
    DOCUMENT_CHUNK_OVERLAP: int = 100
    TRANSCRIPT_CHUNK_SIZE: int = 360
    TRANSCRIPT_CHUNK_OVERLAP: int = 100
    MAX_FILE_SIZE: int = 100 * 1024 * 1024  # 100MB
    SUPPORTED_FILE_TYPES: List[str] = [
        "pdf",
        "png",
        "jpg",
        "jpeg",
        "docx",
        "xlsx",
        "md",
    ]

    # 批量入库优化（Index-First 快速模式）
    BATCH_SKIP_KNOWLEDGE: bool = False
    FILE_PROCESS_CONCURRENCY: int = 3
    EMBEDDING_BATCH_SIZE: int = 64

    PADDLEOCR_VL_API_URL: Optional[str] = None
    PADDLEOCR_VL_API_TOKEN: Optional[str] = None
    PADDLEOCR_VL_API_TIMEOUT_SECONDS: int = 120
    PDF_PARSER_BACKEND: str = "paddleocr-vl"

    # ========== 多模态配置 ==========

    # 音频处理配置
    QWEN_AUDIO_API_KEY: str = ""
    QWEN_AUDIO_API_URL: str = "https://dashscope.aliyuncs.com/api/v1/services/audio/asr"

    # 视频处理配置
    QWEN_VL_API_KEY: str = ""
    QWEN_VL_API_URL: str = (
        "https://dashscope.aliyuncs.com/api/v1/services/vision/multimodal-generation"
    )
    GLM4V_API_KEY: str = ""
    GLM4V_API_URL: str = "https://open.bigmodel.cn/api/paas/v4/"

    # 说话人分离配置
    TINGWU_API_KEY: str = ""
    TINGWU_API_URL: str = "https://tingwu.aliyuncs.com/api/v1/"

    # 多模态处理配置
    AUDIO_CHUNK_DURATION: int = 30  # 音频分段时长（秒）
    VIDEO_FRAME_INTERVAL: float = 1.0  # 视频帧提取间隔（秒）
    MAX_AUDIO_DURATION: int = 7200  # 最大音频时长（2小时）
    MAX_VIDEO_DURATION: int = 3600  # 最大视频时长（1小时）
    ENABLE_SPEAKER_DIARIZATION: bool = True  # 启用说话人分离
    ENABLE_SUBTITLE_EXTRACTION: bool = True  # 启用字幕提取

    # 语气词过滤配置
    FILTER_FILLER_WORDS: bool = True
    MIN_SEGMENT_LENGTH: int = 3
    FILLER_WORDS: List[str] = [
        # Chinese filler words
        "嗯", "啊", "吧", "呢", "哦", "哒", "额", "呃", "哎", "呀", "嘿", "那个", "这个", "然后",
        # English filler words
        "uh", "um", "well", "so", "like", "you know", "i mean", "actually", "basically", "right"
    ]

    # API 提供商选择
    ASR_PROVIDER: str = "qwen"  # 只支持 qwen
    VISION_PROVIDER: str = "qwen"  # qwen, glm4v

    # 支持的音频格式
    SUPPORTED_AUDIO_FORMATS: List[str] = ["mp3", "wav", "m4a", "flac", "ogg", "aac"]

    # 支持的视频格式
    SUPPORTED_VIDEO_FORMATS: List[str] = ["mp4", "avi", "mov", "mkv", "webm", "flv"]

    # 检索配置
    DEFAULT_TOP_K: int = 10
    RERANK_TOP_K: int = 5
    QA_TOP_K: int = 15
    QA_RERANK_TOP_K: int = 8
    QA_SINGLE_FILE_INITIAL_TOP_K: int = 30
    QA_SINGLE_FILE_RERANK_TOP_K: int = 10
    QA_CONTENT_PREVIEW_LENGTH: int = 500
    QA_USE_AGENT: bool = True
    QA_LEGACY_MODE: bool = False
    QA_EXTERNAL_SEARCH_ENABLED: bool = True
    QA_EXTERNAL_SEARCH_TOP_K: int = 3
    QA_EXTERNAL_SEARCH_MIN_LOCAL_HITS: int = 2
    QA_VALIDATION_ENABLED: bool = True
    QA_VALIDATION_MODE: str = "lenient"  # strict: 严格模式，验证失败抛异常; lenient: 宽松模式，使用降级策略
    QA_REASONING_CHAIN_ENABLED: bool = True
    QA_MAX_SUB_QUESTIONS: int = 5
    AGENT_MAX_STEPS: int = 4
    MEMPALACE_SYNC_ON_INGEST: bool = False
    QA_COMPLEXITY_THRESHOLD: float = 0.7  # 复杂度阈值，低于此值使用直连RAG
    QA_COMPLEXITY_ENABLED: bool = True  # 是否启用复杂度评估

    # 缓存配置
    CACHE_DIR: str = "./data/cache"
    CACHE_TTL: int = 86400  # 24小时
    QA_CACHE_TTL_SECONDS: int = 86400  # 问题级缓存TTL（默认24小时）
    VECTOR_CACHE_TTL_SECONDS: int = 86400  # 向量缓存TTL（默认24小时）
    CACHE_CLEANUP_INTERVAL: int = 3600  # 缓存清理间隔（默认1小时）
    REDIS_URL: Optional[str] = None  # Redis连接URL，例如: redis://localhost:6379/0
    ENABLE_REDIS_CACHE: bool = False  # 是否启用Redis缓存
    ENABLE_VECTOR_CACHE: bool = True  # 是否启用向量缓存（基于Redis或本地diskcache）

    # API 配置
    API_PREFIX: str = "/api/v1"
    API_KEY: Optional[str] = None  # 可选的 API Key 认证
    ALLOWED_ORIGINS: str = ""  # 生产环境逗号分隔的域名列表
    MEMPALACE_ENABLED: bool = False
    MEMPALACE_COMMAND: str = "mempalace"
    MEMPALACE_WORKSPACE: str = "./data/mempalace"
    MEMPALACE_MODE: str = "proxy"
    ZHUAI_ENABLED: bool = True
    ZHUAI_PROJECT_PATH: Optional[str] = "Zhuai"
    ZHUAI_DEFAULT_SOURCES: List[str] = ["arxiv", "pubmed", "crossref", "semanticscholar"]
    ZHUAI_MAX_RESULTS: int = 50
    ZHUAI_DOWNLOAD_TIMEOUT_SECONDS: int = 30
    ZHUAI_IMPORT_MAX_PAPERS: int = 10

    # 记忆检索配置
    MEMORY_ENABLED: bool = True
    MEMORY_SHORT_TERM_WEIGHT: float = 0.3
    MEMORY_DOCUMENT_WEIGHT: float = 0.4
    MEMORY_LONG_TERM_WEIGHT: float = 0.2
    MEMORY_EXTERNAL_WEIGHT: float = 0.1
    MEMORY_SEMANTIC_WEIGHT: float = 0.5
    MEMORY_IMPORTANCE_WEIGHT: float = 0.3
    MEMORY_RECENCY_WEIGHT: float = 0.2
    MEMORY_DEDUPLICATION_THRESHOLD: float = 0.85
    MEMORY_LONG_TERM_IMPORTANCE_THRESHOLD: float = 0.7
    MEMORY_TIME_DECAY_HALF_LIFE_DAYS: float = 7.0
    MEMORY_AUTO_SAVE_CONVERSATION: bool = True
    MEMORY_PRUNE_INTERVAL_HOURS: int = 24

    # 评估指标配置
    EVALUATION_ENABLED: bool = True
    EVALUATION_METHOD: str = "heuristic"  # heuristic: 关键词匹配; semantic: 语义相似度
    EVALUATION_CACHE_SIZE: int = 1000
    EVALUATION_CITATION_PATTERN: str = r"[（(]?文档(\d+)[）)]?"
    EVALUATION_MIN_KEYWORD_LENGTH: int = 2
    EVALUATION_COMPLETENESS_KEYWORD_RATIO: float = 0.7
    EVALUATION_USE_SEMANTIC_SIMILARITY: bool = False
    EVALUATION_SEMANTIC_THRESHOLD: float = 0.7

    class Config:
        # 支持从项目根目录和 backend 目录加载 .env
        env_file = ("../.env", ".env")
        env_file_encoding = "utf-8"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    """获取配置单例"""
    return Settings()


# 全局配置实例
settings = get_settings()
