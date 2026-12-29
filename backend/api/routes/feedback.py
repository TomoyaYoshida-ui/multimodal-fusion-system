"""
用户反馈 API 路由

实现用户反馈收集和管理接口。
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator

from api.exceptions import ValidationError, NotFoundError
from services.evaluation.feedback_service import FeedbackService, get_feedback_service

logger = logging.getLogger(__name__)

router = APIRouter()


class FeedbackSubmitRequest(BaseModel):
    """提交反馈请求"""

    question: str = Field(..., min_length=1, description="用户问题")
    answer: str = Field(..., min_length=1, description="系统回答")
    rating: int = Field(..., ge=1, le=5, description="评分（1-5）")
    comment: Optional[str] = Field(default=None, description="评论内容")
    session_id: Optional[str] = Field(default=None, description="会话ID")
    sources: Optional[List[Dict[str, Any]]] = Field(default=None, description="来源列表")

    @field_validator("question")
    @classmethod
    def validate_question(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("问题不能为空")
        return v.strip()

    @field_validator("answer")
    @classmethod
    def validate_answer(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("回答不能为空")
        return v.strip()

    @field_validator("rating")
    @classmethod
    def validate_rating(cls, v: int) -> int:
        if v < 1 or v > 5:
            raise ValueError("评分必须在1到5之间")
        return v


class FeedbackResponse(BaseModel):
    """反馈响应"""

    id: str
    question: str
    answer: str
    rating: int
    comment: Optional[str] = None
    session_id: Optional[str] = None
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    user_id: Optional[str] = None
    is_resolved: bool = False
    resolved_at: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class FeedbackStatsResponse(BaseModel):
    """反馈统计响应"""

    total_feedback: int
    average_rating: float
    rating_distribution: Dict[str, int]
    resolved_count: int
    resolved_rate: float


class FeedbackListResponse(BaseModel):
    """反馈列表响应"""

    items: List[FeedbackResponse]
    total: int


def get_feedback_service_dep() -> FeedbackService:
    """获取反馈服务实例"""
    return get_feedback_service()


@router.post(
    "/submit",
    response_model=FeedbackResponse,
    summary="提交用户反馈",
    description="提交用户对问答质量的反馈",
)
async def submit_feedback(
    request: FeedbackSubmitRequest,
    feedback_service: FeedbackService = Depends(get_feedback_service_dep),
):
    """
    提交用户反馈

    - question: 用户问题
    - answer: 系统回答
    - rating: 评分（1-5）
    - comment: 评论内容（可选）
    - session_id: 会话ID（可选）
    - sources: 来源列表（可选）
    """
    try:
        feedback_data = {
            "question": request.question,
            "answer": request.answer,
            "rating": request.rating,
            "comment": request.comment,
            "session_id": request.session_id,
            "sources": request.sources or [],
        }
        result = await feedback_service.submit_feedback(feedback_data)
        return FeedbackResponse(**result)
    except ValueError as e:
        logger.warning(f"Feedback validation error: {e}")
        raise ValidationError(str(e))
    except Exception as e:
        logger.error(f"Failed to submit feedback: {e}", exc_info=True)
        raise


@router.get(
    "/{session_id}",
    response_model=FeedbackListResponse,
    summary="获取会话反馈列表",
    description="获取指定会话的所有反馈",
)
async def get_session_feedback(
    session_id: str,
    feedback_service: FeedbackService = Depends(get_feedback_service_dep),
):
    """
    获取会话的反馈列表

    - session_id: 会话ID
    """
    try:
        feedback_list = await feedback_service.get_feedback_by_session(session_id)
        items = [FeedbackResponse(**fb) for fb in feedback_list]
        return FeedbackListResponse(
            items=items,
            total=len(items),
        )
    except Exception as e:
        logger.error(f"Failed to get session feedback: {e}", exc_info=True)
        raise


@router.get(
    "/stats",
    response_model=FeedbackStatsResponse,
    summary="获取反馈统计信息",
    description="获取所有反馈的统计信息",
)
async def get_feedback_stats(
    feedback_service: FeedbackService = Depends(get_feedback_service_dep),
):
    """
    获取反馈统计信息

    返回：
    - 总反馈数
    - 平均评分
    - 各评分分布
    - 已解决数量
    - 已解决率
    """
    try:
        stats = await feedback_service.get_feedback_stats()
        return FeedbackStatsResponse(**stats)
    except Exception as e:
        logger.error(f"Failed to get feedback stats: {e}", exc_info=True)
        raise


@router.put(
    "/{feedback_id}/resolve",
    response_model=FeedbackResponse,
    summary="标记反馈已解决",
    description="将指定反馈标记为已解决状态",
)
async def resolve_feedback(
    feedback_id: str,
    feedback_service: FeedbackService = Depends(get_feedback_service_dep),
):
    """
    标记反馈已解决

    - feedback_id: 反馈ID
    """
    try:
        result = await feedback_service.resolve_feedback(feedback_id)
        if not result:
            raise NotFoundError(f"Feedback not found: {feedback_id}")
        return FeedbackResponse(**result)
    except NotFoundError:
        raise
    except Exception as e:
        logger.error(f"Failed to resolve feedback: {e}", exc_info=True)
        raise
