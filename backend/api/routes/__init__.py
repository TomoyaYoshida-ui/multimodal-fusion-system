"""
API 路由注册

汇总所有 API 路由模块

Requirements: 7.1, 7.2, 7.3, 7.4, 7.7
"""

from fastapi import APIRouter

from .ab_test import router as ab_test_router
from .chat import router as chat_router
from .feedback import router as feedback_router
from .files import router as files_router
from .knowledge import router as knowledge_router
from .media import router as media_router
from .mempalace import router as mempalace_router
from .search import router as search_router
from .tasks import router as tasks_router
from .visualization import router as visualization_router
from .zhuai import router as zhuai_router

# 创建主路由
api_router = APIRouter()

# 注册子路由
api_router.include_router(files_router, prefix="/files", tags=["文件管理"])
api_router.include_router(search_router, prefix="/search", tags=["语义检索"])
api_router.include_router(mempalace_router, prefix="/mempalace", tags=["MemPalace"])
api_router.include_router(zhuai_router, prefix="/zhuai", tags=["Zhuai学术检索"])
api_router.include_router(chat_router, prefix="/chat", tags=["智能问答"])
api_router.include_router(knowledge_router, prefix="/knowledge", tags=["知识图谱"])
api_router.include_router(tasks_router, prefix="/tasks", tags=["任务管理"])
api_router.include_router(media_router, prefix="/media", tags=["多模态媒体"])
api_router.include_router(visualization_router, prefix="/visualization", tags=["可视化"])
api_router.include_router(feedback_router, prefix="/feedback", tags=["用户反馈"])
api_router.include_router(ab_test_router, prefix="/ab-test", tags=["A/B测试"])

__all__ = ["api_router"]
