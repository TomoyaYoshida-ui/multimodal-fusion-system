"""
多模态融合分析系统 - FastAPI 主入口

提供 RESTful API 服务，包括：
- 文件管理 API
- 语义检索 API
- 智能问答 API
- 知识图谱 API
- 任务状态查询 API

Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7
"""

import logging
import os
import sys
from contextlib import asynccontextmanager

logger = logging.getLogger(__name__)


def _sanitize_sys_path() -> None:
    cv2_paths = [p for p in sys.path if p and os.path.basename(p).lower() == "cv2"]
    for p in cv2_paths:
        while p in sys.path:
            sys.path.remove(p)


_sanitize_sys_path()

from config.settings import settings

if settings.MODEL_OFFLINE:
    os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
logging.getLogger("transformers").setLevel(logging.ERROR)
try:
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
except Exception:
    pass

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_redoc_html, get_swagger_ui_html
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse

from api.exceptions import (
    APIException,
    FileUploadError,
    NotFoundError,
    QAError,
    SearchError,
    ValidationError,
)
from api.routes import api_router
from models.database import close_db, init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动时初始化
    await init_db()
    
    # 初始化Prometheus监控
    try:
        from services.monitoring import setup_prometheus_metrics
        metrics_collector = setup_prometheus_metrics()
        if metrics_collector.is_enabled():
            logger.info("Prometheus metrics collector initialized")
            # 定期更新缓存指标
            from services.monitoring import update_cache_metrics
            from services.qa.qa_service import get_qa_service
            
            # 启动时更新一次缓存指标
            qa_service = get_qa_service()
            cache_stats = qa_service.get_cache_stats()
            update_cache_metrics(cache_stats)
    except Exception as e:
        logger.warning(f"Failed to initialize Prometheus metrics: {e}")
    
    # 启动缓存统计日志任务
    try:
        from services.background_tasks import cache_stats_logging_task
        import asyncio
        
        # 启动后台任务（每5分钟输出一次）
        task = asyncio.create_task(cache_stats_logging_task(interval_seconds=300))
        logger.info("Cache stats logging background task started")
    except Exception as e:
        logger.warning(f"Failed to start cache stats logging task: {e}")
    
    # 启动问题级缓存清理任务
    try:
        from services.qa.cache import cache_cleanup_task
        import asyncio
        
        # 启动后台任务（每小时清理一次）
        task = asyncio.create_task(cache_cleanup_task(interval_seconds=settings.CACHE_CLEANUP_INTERVAL))
        logger.info("QA cache cleanup background task started")
    except Exception as e:
        logger.warning(f"Failed to start QA cache cleanup task: {e}")
    
    # 启动向量缓存清理任务
    try:
        from services.qa.vector_cache import vector_cache_cleanup_task
        import asyncio
        
        # 启动后台任务（每小时清理一次）
        task = asyncio.create_task(vector_cache_cleanup_task(interval_seconds=settings.CACHE_CLEANUP_INTERVAL))
        logger.info("Vector cache cleanup background task started")
    except Exception as e:
        logger.warning(f"Failed to start vector cache cleanup task: {e}")
    
    # 生产环境安全警告
    if settings.ENVIRONMENT == "production" and not settings.API_KEY:
        logger.warning("=" * 80)
        logger.warning("WARNING: API_KEY is not set in production environment!")
        logger.warning("All API endpoints are accessible without authentication.")
        logger.warning("Please set API_KEY in your environment configuration.")
        logger.warning("=" * 80)
    
    try:
        from services.knowledge.paper_citation_utils import seed_builtin_paper_registry

        seed_builtin_paper_registry()
    except Exception:
        pass
    try:
        from sqlalchemy import select

        from models.database import AsyncSessionLocal
        from models.schemas import KnowledgeDatabase
        from services.knowledge.paper_catalog_service import get_paper_catalog_service

        catalog = get_paper_catalog_service()
        async with AsyncSessionLocal() as session:
            db_ids = (
                await session.execute(select(KnowledgeDatabase.id))
            ).scalars().all()
        for database_id in db_ids:
            await catalog.load_merged_registry(database_id)
    except Exception:
        pass
    try:
        from services.embedding.embedding_service import get_embedding_service

        get_embedding_service().embed_batch(["warmup"])
    except Exception:
        pass
    yield
    # 关闭时清理
    await close_db()


# 创建 FastAPI 应用
app = FastAPI(
    title=settings.APP_NAME,
    description="基于资源库的多模态融合分析系统 API",
    version=settings.APP_VERSION,
    docs_url=None,  # 禁用默认文档，使用自定义
    redoc_url=None,
    openapi_url=f"{settings.API_PREFIX}/openapi.json",
    lifespan=lifespan,
)


# ==================== CORS 配置 ====================

# 根据环境动态设置 CORS
if settings.ENVIRONMENT == "production" and settings.ALLOWED_ORIGINS:
    allow_origins = [origin.strip() for origin in settings.ALLOWED_ORIGINS.split(",") if origin.strip()]
else:
    allow_origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=settings.ENVIRONMENT == "production",
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


# ==================== API Key 认证中间件 ====================

from api.middleware.auth import api_key_middleware

app.middleware("http")(api_key_middleware)


# ==================== 全局异常处理 ====================


@app.exception_handler(APIException)
async def api_exception_handler(request: Request, exc: APIException):
    """处理自定义 API 异常"""
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.error_code, "message": exc.message, "detail": exc.detail},
    )


@app.exception_handler(ValidationError)
async def validation_error_handler(request: Request, exc: ValidationError):
    """处理参数校验错误"""
    return JSONResponse(
        status_code=400,
        content={
            "error": "validation_error",
            "message": exc.message,
            "detail": exc.detail,
        },
    )


@app.exception_handler(NotFoundError)
async def not_found_error_handler(request: Request, exc: NotFoundError):
    """处理资源不存在错误"""
    return JSONResponse(
        status_code=404,
        content={"error": "not_found", "message": exc.message, "detail": exc.detail},
    )


@app.exception_handler(FileUploadError)
async def file_upload_error_handler(request: Request, exc: FileUploadError):
    """处理文件上传错误"""
    return JSONResponse(
        status_code=400,
        content={"error": "upload_error", "message": str(exc), "detail": None},
    )


@app.exception_handler(SearchError)
async def search_error_handler(request: Request, exc: SearchError):
    """处理检索错误"""
    return JSONResponse(
        status_code=500,
        content={"error": "search_error", "message": str(exc), "detail": None},
    )


@app.exception_handler(QAError)
async def qa_error_handler(request: Request, exc: QAError):
    """处理问答错误"""
    return JSONResponse(
        status_code=500,
        content={"error": "qa_error", "message": str(exc), "detail": None},
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """处理未捕获的异常"""
    # 记录异常日志
    logger.error(f"Unhandled exception at {request.url.path}: {exc}", exc_info=True)
    
    # 生产环境不返回异常详情
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_error",
            "message": "Internal server error",
            "detail": str(exc) if settings.DEBUG and settings.ENVIRONMENT == "development" else None,
        },
    )


# ==================== API 文档 ====================


@app.get(f"{settings.API_PREFIX}/docs", include_in_schema=False)
async def custom_swagger_ui_html():
    """自定义 Swagger UI"""
    return get_swagger_ui_html(
        openapi_url=f"{settings.API_PREFIX}/openapi.json",
        title=f"{settings.APP_NAME} - API 文档",
    )


@app.get(f"{settings.API_PREFIX}/redoc", include_in_schema=False)
async def redoc_html():
    """ReDoc 文档"""
    return get_redoc_html(
        openapi_url=f"{settings.API_PREFIX}/openapi.json",
        title=f"{settings.APP_NAME} - API 文档",
    )


# ==================== 注册路由 ====================

app.include_router(api_router, prefix=settings.API_PREFIX)


# ==================== 健康检查 ====================


@app.get("/health")
async def health_check():
    """健康检查端点"""
    return {
        "status": "healthy",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
    }


@app.get("/metrics")
async def prometheus_metrics():
    """Prometheus指标导出端点"""
    from fastapi.responses import Response

    try:
        from services.monitoring import get_prometheus_exporter

        exporter = get_prometheus_exporter()

        try:
            from services.monitoring import update_cache_metrics
            from services.qa.qa_service import get_qa_service

            qa_service = get_qa_service()
            cache_stats = qa_service.get_cache_stats()
            update_cache_metrics(cache_stats)
        except Exception as e:
            logger.warning(f"Failed to update cache metrics for Prometheus: {e}")

        try:
            from services.monitoring import get_metrics_collector

            collector = get_metrics_collector()
            summary = collector.get_metrics_summary()
            exporter.update_from_metrics_summary(summary)
        except Exception as e:
            logger.warning(f"Failed to update gauge metrics from summary: {e}")

        metrics_data = exporter.generate_metrics()
        return Response(
            content=metrics_data,
            media_type=exporter.get_content_type(),
            headers={"Cache-Control": "no-cache"},
        )
    except Exception as e:
        logger.error(f"Error generating Prometheus metrics: {e}")
        return Response(
            content=f"# Error generating metrics: {str(e)}\n",
            media_type="text/plain",
        )


@app.get("/")
async def root():
    """根路径"""
    return {
        "message": f"Welcome to {settings.APP_NAME}",
        "version": settings.APP_VERSION,
        "docs": f"{settings.API_PREFIX}/docs",
        "mindmap_ui": f"{settings.API_PREFIX}/visualization/mindmap/page",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
