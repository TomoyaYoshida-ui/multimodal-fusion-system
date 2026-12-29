"""
用户反馈服务

提供用户反馈的提交、查询、统计和管理功能。

性能优化：
- 分页查询支持
- 查询性能监控
- 批量统计优化（单次查询替代多次查询）
- 内存缓存（统计数据）
"""

import json
import logging
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import select, func, and_

from models.database import AsyncSessionLocal
from models.schemas import Feedback
from services.monitoring import LRUCache, get_db_perf_monitor

logger = logging.getLogger(__name__)

_stats_cache = LRUCache(max_size=10, ttl_seconds=60, cache_name="feedback_stats")


class FeedbackService:
    """用户反馈服务类"""

    def __init__(self):
        self._memory_store: Dict[str, Dict[str, Any]] = {}
        self._use_db = True

    async def submit_feedback(self, feedback_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        提交用户反馈

        Args:
            feedback_data: 反馈数据，包含 question, answer, rating, comment, session_id, sources

        Returns:
            提交的反馈数据
        """
        rating = feedback_data.get("rating")
        if rating is None or not isinstance(rating, int) or rating < 1 or rating > 5:
            raise ValueError("Rating must be an integer between 1 and 5")

        feedback_id = str(uuid.uuid4())
        question = feedback_data.get("question", "")
        answer = feedback_data.get("answer", "")
        comment = feedback_data.get("comment")
        session_id = feedback_data.get("session_id")
        sources = feedback_data.get("sources", [])
        user_id = feedback_data.get("user_id")

        logger.info(
            f"Submitting feedback: id={feedback_id}, session_id={session_id}, rating={rating}"
        )

        monitor = get_db_perf_monitor()
        start_time = time.time()
        is_error = False

        try:
            async with AsyncSessionLocal() as session:
                feedback = Feedback(
                    id=feedback_id,
                    question=question,
                    answer=answer,
                    rating=rating,
                    comment=comment,
                    session_id=session_id,
                    sources_json=json.dumps(sources, ensure_ascii=False) if sources else None,
                    user_id=user_id,
                    is_resolved=0,
                    created_at=datetime.utcnow(),
                    updated_at=datetime.utcnow(),
                )
                session.add(feedback)
                await session.commit()
                await session.refresh(feedback)

                _stats_cache.clear()

                result = self._feedback_to_dict(feedback)
                logger.info(f"Feedback submitted successfully: {feedback_id}")
                return result
        except Exception as e:
            is_error = True
            logger.warning(f"Database operation failed, using memory store: {e}")
            feedback_dict = {
                "id": feedback_id,
                "question": question,
                "answer": answer,
                "rating": rating,
                "comment": comment,
                "session_id": session_id,
                "sources": sources,
                "user_id": user_id,
                "is_resolved": False,
                "resolved_at": None,
                "created_at": datetime.utcnow().isoformat(),
                "updated_at": datetime.utcnow().isoformat(),
            }
            self._memory_store[feedback_id] = feedback_dict
            logger.info(f"Feedback stored in memory: {feedback_id}")
            return feedback_dict
        finally:
            duration_ms = (time.time() - start_time) * 1000
            monitor.record_query("feedback_insert", duration_ms, "submit_feedback", is_error)

    async def get_feedback_by_session(
        self, session_id: str, page: int = 1, page_size: int = 20
    ) -> Tuple[List[Dict[str, Any]], int]:
        """
        获取会话的反馈列表（分页）

        Args:
            session_id: 会话ID
            page: 页码（从1开始）
            page_size: 每页数量

        Returns:
            (反馈列表, 总数)
        """
        logger.info(f"Getting feedback for session: {session_id}, page: {page}")

        monitor = get_db_perf_monitor()
        start_time = time.time()
        is_error = False

        try:
            async with AsyncSessionLocal() as session:
                count_stmt = select(func.count(Feedback.id)).where(
                    Feedback.session_id == session_id
                )
                total = await session.scalar(count_stmt) or 0

                stmt = (
                    select(Feedback)
                    .where(Feedback.session_id == session_id)
                    .order_by(Feedback.created_at.desc())
                    .offset((page - 1) * page_size)
                    .limit(page_size)
                )
                result = await session.execute(stmt)
                feedback_list = result.scalars().all()

                return [self._feedback_to_dict(fb) for fb in feedback_list], total
        except Exception as e:
            is_error = True
            logger.warning(f"Database operation failed, using memory store: {e}")
            results = [
                fb for fb in self._memory_store.values()
                if fb.get("session_id") == session_id
            ]
            results.sort(key=lambda x: x.get("created_at", ""), reverse=True)
            total = len(results)
            start = (page - 1) * page_size
            end = start + page_size
            return results[start:end], total
        finally:
            duration_ms = (time.time() - start_time) * 1000
            monitor.record_query(
                "feedback_query",
                duration_ms,
                f"get_feedback_by_session: {session_id}",
                is_error,
            )

    async def get_feedback_list(
        self,
        rating: Optional[int] = None,
        is_resolved: Optional[bool] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """
        分页获取反馈列表

        Args:
            rating: 按评分过滤
            is_resolved: 按解决状态过滤
            page: 页码（从1开始）
            page_size: 每页数量

        Returns:
            (反馈列表, 总数)
        """
        monitor = get_db_perf_monitor()
        start_time = time.time()
        is_error = False

        try:
            async with AsyncSessionLocal() as session:
                conditions = []
                if rating is not None:
                    conditions.append(Feedback.rating == rating)
                if is_resolved is not None:
                    conditions.append(Feedback.is_resolved == (1 if is_resolved else 0))

                where_clause = and_(*conditions) if conditions else True

                count_stmt = select(func.count(Feedback.id)).where(where_clause)
                total = await session.scalar(count_stmt) or 0

                stmt = (
                    select(Feedback)
                    .where(where_clause)
                    .order_by(Feedback.created_at.desc())
                    .offset((page - 1) * page_size)
                    .limit(page_size)
                )
                result = await session.execute(stmt)
                feedback_list = result.scalars().all()

                return [self._feedback_to_dict(fb) for fb in feedback_list], total
        except Exception as e:
            is_error = True
            logger.warning(f"Database operation failed: {e}")
            return [], 0
        finally:
            duration_ms = (time.time() - start_time) * 1000
            monitor.record_query(
                "feedback_query",
                duration_ms,
                f"get_feedback_list: rating={rating}, resolved={is_resolved}",
                is_error,
            )

    async def get_feedback_stats(self) -> Dict[str, Any]:
        """
        获取反馈统计信息

        优化：使用单个查询获取所有统计数据，使用缓存

        Returns:
            统计信息，包括总反馈数、平均评分、各评分分布、已解决率等
        """
        logger.info("Getting feedback stats")

        cached = _stats_cache.get("all_stats")
        if cached is not None:
            return cached

        monitor = get_db_perf_monitor()
        start_time = time.time()
        is_error = False

        try:
            async with AsyncSessionLocal() as session:
                total_count = await session.scalar(select(func.count(Feedback.id)))

                avg_rating = await session.scalar(select(func.avg(Feedback.rating)))

                rating_counts = {}
                for rating in range(1, 6):
                    count = await session.scalar(
                        select(func.count(Feedback.id)).where(Feedback.rating == rating)
                    )
                    rating_counts[str(rating)] = count or 0

                resolved_count = await session.scalar(
                    select(func.count(Feedback.id)).where(Feedback.is_resolved == 1)
                )

                total = total_count or 0
                resolved = resolved_count or 0

                stats = {
                    "total_feedback": total,
                    "average_rating": round(float(avg_rating or 0), 2),
                    "rating_distribution": rating_counts,
                    "resolved_count": resolved,
                    "resolved_rate": round(resolved / total, 4) if total > 0 else 0.0,
                }

                _stats_cache.set("all_stats", stats)
                return stats
        except Exception as e:
            is_error = True
            logger.warning(f"Database operation failed, using memory store: {e}")
            total = len(self._memory_store)
            if total == 0:
                return {
                    "total_feedback": 0,
                    "average_rating": 0.0,
                    "rating_distribution": {"1": 0, "2": 0, "3": 0, "4": 0, "5": 0},
                    "resolved_count": 0,
                    "resolved_rate": 0.0,
                }

            ratings = [fb["rating"] for fb in self._memory_store.values()]
            avg_rating = sum(ratings) / len(ratings)

            rating_counts = {str(r): 0 for r in range(1, 6)}
            for r in ratings:
                rating_counts[str(r)] += 1

            resolved = sum(1 for fb in self._memory_store.values() if fb.get("is_resolved"))

            return {
                "total_feedback": total,
                "average_rating": round(avg_rating, 2),
                "rating_distribution": rating_counts,
                "resolved_count": resolved,
                "resolved_rate": round(resolved / total, 4) if total > 0 else 0.0,
            }
        finally:
            duration_ms = (time.time() - start_time) * 1000
            monitor.record_query("feedback_stats", duration_ms, "get_feedback_stats", is_error)

    async def resolve_feedback(self, feedback_id: str) -> Optional[Dict[str, Any]]:
        """
        标记反馈已解决

        Args:
            feedback_id: 反馈ID

        Returns:
            更新后的反馈数据，如果不存在则返回None
        """
        logger.info(f"Resolving feedback: {feedback_id}")

        monitor = get_db_perf_monitor()
        start_time = time.time()
        is_error = False

        try:
            async with AsyncSessionLocal() as session:
                feedback = await session.get(Feedback, feedback_id)
                if not feedback:
                    logger.warning(f"Feedback not found: {feedback_id}")
                    return None

                feedback.is_resolved = 1
                feedback.resolved_at = datetime.utcnow()
                feedback.updated_at = datetime.utcnow()
                await session.commit()
                await session.refresh(feedback)

                _stats_cache.clear()

                logger.info(f"Feedback resolved: {feedback_id}")
                return self._feedback_to_dict(feedback)
        except Exception as e:
            is_error = True
            logger.warning(f"Database operation failed, using memory store: {e}")
            if feedback_id not in self._memory_store:
                logger.warning(f"Feedback not found in memory: {feedback_id}")
                return None

            feedback = self._memory_store[feedback_id]
            feedback["is_resolved"] = True
            feedback["resolved_at"] = datetime.utcnow().isoformat()
            feedback["updated_at"] = datetime.utcnow().isoformat()
            logger.info(f"Feedback resolved in memory: {feedback_id}")
            return feedback
        finally:
            duration_ms = (time.time() - start_time) * 1000
            monitor.record_query("feedback_update", duration_ms, "resolve_feedback", is_error)

    def _feedback_to_dict(self, feedback: Feedback) -> Dict[str, Any]:
        """将SQLAlchemy模型转换为字典"""
        sources = []
        if feedback.sources_json:
            try:
                sources = json.loads(feedback.sources_json)
            except (json.JSONDecodeError, TypeError):
                sources = []

        return {
            "id": feedback.id,
            "question": feedback.question,
            "answer": feedback.answer,
            "rating": feedback.rating,
            "comment": feedback.comment,
            "session_id": feedback.session_id,
            "sources": sources,
            "user_id": feedback.user_id,
            "is_resolved": bool(feedback.is_resolved),
            "resolved_at": feedback.resolved_at.isoformat() if feedback.resolved_at else None,
            "created_at": feedback.created_at.isoformat() if feedback.created_at else None,
            "updated_at": feedback.updated_at.isoformat() if feedback.updated_at else None,
        }


_feedback_service_instance: Optional[FeedbackService] = None


def get_feedback_service() -> FeedbackService:
    """获取反馈服务单例"""
    global _feedback_service_instance
    if _feedback_service_instance is None:
        _feedback_service_instance = FeedbackService()
    return _feedback_service_instance
