"""
Bad Case 自动收集服务

实现 Bad Case 的自动检测、创建、查询、更新和统计功能。

性能优化：
- 数据库持久化
- 分页查询支持
- 查询性能监控
- 统计数据缓存
"""

import json
import logging
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import select, func, and_

from models.database import AsyncSessionLocal
from models.schemas import BadCase as BadCaseDB
from .models import (
    BadCase,
    BadCaseStatus,
    IssueType,
    SeverityLevel,
    QAMetrics,
)
from services.monitoring import LRUCache, get_db_perf_monitor

logger = logging.getLogger(__name__)

_stats_cache = LRUCache(max_size=10, ttl_seconds=60, cache_name="bad_case_stats")


class BadCaseService:
    """Bad Case 服务类"""

    HALLUCINATION_KEYWORDS = [
        "编造",
        "虚构",
        "不存在",
        "没有依据",
        "毫无根据",
        "与事实不符",
        "错误信息",
        "误导",
        "幻觉",
        "hallucination",
        "fabricated",
        "fictional",
    ]

    def __init__(self):
        self._bad_cases: Dict[str, BadCase] = {}
        self._use_db = True

    def detect_bad_case(
        self,
        qa_result: Dict[str, Any],
        metrics: Optional[QAMetrics] = None,
        user_rating: Optional[int] = None,
    ) -> Optional[BadCase]:
        """
        自动检测 Bad Case

        Args:
            qa_result: 问答结果字典，包含 question, answer, sources 等
            metrics: 评估指标
            user_rating: 用户评分（1-5分）

        Returns:
            如果检测到 Bad Case，返回 BadCase 对象；否则返回 None
        """
        question = qa_result.get("question", "")
        answer = qa_result.get("answer", "")
        sources = qa_result.get("sources", [])

        issue_types: List[IssueType] = []
        severity = SeverityLevel.MEDIUM
        detection_reasons: List[str] = []

        if user_rating is not None and user_rating < 3:
            issue_types.append(IssueType.ANSWER_INCORRECT)
            detection_reasons.append(f"用户评分为 {user_rating}（<3分）")
            if user_rating <= 1:
                severity = SeverityLevel.CRITICAL
            elif user_rating == 2:
                severity = SeverityLevel.HIGH

        if metrics is not None:
            if metrics.citation_accuracy < 0.5:
                issue_types.append(IssueType.MISSING_CITATION)
                detection_reasons.append(
                    f"引用准确率 {metrics.citation_accuracy:.2f}（<0.5）"
                )
                if severity.value < SeverityLevel.HIGH.value:
                    severity = SeverityLevel.HIGH

            if metrics.faithfulness < 0.6:
                issue_types.append(IssueType.HALLUCINATION)
                detection_reasons.append(
                    f"忠实度 {metrics.faithfulness:.2f}（<0.6）"
                )
                if severity.value < SeverityLevel.HIGH.value:
                    severity = SeverityLevel.HIGH

            if metrics.answer_relevance < 0.5:
                issue_types.append(IssueType.IRRELEVANT)
                detection_reasons.append(
                    f"答案相关性 {metrics.answer_relevance:.2f}（<0.5）"
                )
                if severity.value < SeverityLevel.MEDIUM.value:
                    severity = SeverityLevel.MEDIUM

        if self._detect_hallucination_by_keywords(answer, question):
            if IssueType.HALLUCINATION not in issue_types:
                issue_types.append(IssueType.HALLUCINATION)
            detection_reasons.append("检测到幻觉关键词")
            if severity.value < SeverityLevel.HIGH.value:
                severity = SeverityLevel.HIGH

        if self._detect_format_error(answer):
            issue_types.append(IssueType.FORMAT_ERROR)
            detection_reasons.append("检测到格式错误")

        if not issue_types:
            return None

        primary_issue_type = issue_types[0]
        notes = "检测原因：" + "；".join(detection_reasons)
        if len(issue_types) > 1:
            notes += f"\n其他问题类型：{', '.join([it.value for it in issue_types[1:]])}"

        return BadCase(
            question=question,
            answer=answer,
            issue_type=primary_issue_type,
            severity=severity,
            status=BadCaseStatus.NEW,
            notes=notes,
        )

    def _detect_hallucination_by_keywords(self, answer: str, question: str) -> bool:
        """
        通过关键词匹配检测幻觉

        Args:
            answer: 答案文本
            question: 问题文本

        Returns:
            是否检测到幻觉
        """
        text = f"{question} {answer}".lower()
        for keyword in self.HALLUCINATION_KEYWORDS:
            if keyword.lower() in text:
                return True
        return False

    def _detect_format_error(self, answer: str) -> bool:
        """
        检测格式错误

        Args:
            answer: 答案文本

        Returns:
            是否检测到格式错误
        """
        if not answer or not answer.strip():
            return True

        if len(answer.strip()) < 10:
            return True

        return False

    async def create_bad_case(self, data: Dict[str, Any]) -> BadCase:
        """
        创建 Bad Case 记录

        Args:
            data: Bad Case 数据字典

        Returns:
            创建的 BadCase 对象
        """
        bad_case = BadCase.from_dict(data)
        self._bad_cases[bad_case.case_id] = bad_case

        monitor = get_db_perf_monitor()
        start_time = time.time()
        is_error = False

        try:
            async with AsyncSessionLocal() as session:
                db_bad_case = BadCaseDB(
                    case_id=bad_case.case_id,
                    question=bad_case.question,
                    answer=bad_case.answer,
                    issue_type=bad_case.issue_type.value,
                    severity=bad_case.severity.value,
                    status=bad_case.status.value,
                    assigned_to=bad_case.assigned_to,
                    notes=bad_case.notes,
                    metrics_json=data.get("metrics_json"),
                    sources_json=json.dumps(data.get("sources", []), ensure_ascii=False) if data.get("sources") else None,
                    session_id=data.get("session_id"),
                    user_id=data.get("user_id"),
                    created_at=bad_case.created_at,
                    updated_at=datetime.utcnow(),
                )
                session.add(db_bad_case)
                await session.commit()

                _stats_cache.clear()

                logger.info(f"Bad Case created: {bad_case.case_id} - {bad_case.issue_type.value}")
                return bad_case
        except Exception as e:
            is_error = True
            logger.warning(f"Database operation failed, using memory store: {e}")
            logger.info(f"Bad Case created in memory: {bad_case.case_id}")
            return bad_case
        finally:
            duration_ms = (time.time() - start_time) * 1000
            monitor.record_query("bad_case_insert", duration_ms, "create_bad_case", is_error)

    async def get_bad_cases(
        self,
        status: Optional[BadCaseStatus] = None,
        severity: Optional[SeverityLevel] = None,
        issue_type: Optional[IssueType] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[BadCase], int]:
        """
        分页查询 Bad Case

        Args:
            status: 按状态过滤
            severity: 按严重程度过滤
            issue_type: 按问题类型过滤
            page: 页码（从1开始）
            page_size: 每页数量

        Returns:
            (Bad Case 列表, 总数)
        """
        monitor = get_db_perf_monitor()
        start_time = time.time()
        is_error = False

        try:
            async with AsyncSessionLocal() as session:
                conditions = []
                if status is not None:
                    conditions.append(BadCaseDB.status == status.value)
                if severity is not None:
                    conditions.append(BadCaseDB.severity == severity.value)
                if issue_type is not None:
                    conditions.append(BadCaseDB.issue_type == issue_type.value)

                where_clause = and_(*conditions) if conditions else True

                count_stmt = select(func.count(BadCaseDB.case_id)).where(where_clause)
                total = await session.scalar(count_stmt) or 0

                stmt = (
                    select(BadCaseDB)
                    .where(where_clause)
                    .order_by(BadCaseDB.created_at.desc())
                    .offset((page - 1) * page_size)
                    .limit(page_size)
                )
                result = await session.execute(stmt)
                db_cases = result.scalars().all()

                bad_cases = [self._db_to_model(case) for case in db_cases]
                return bad_cases, total
        except Exception as e:
            is_error = True
            logger.warning(f"Database operation failed, using memory store: {e}")
            cases = list(self._bad_cases.values())

            if status is not None:
                cases = [c for c in cases if c.status == status]

            if severity is not None:
                cases = [c for c in cases if c.severity == severity]

            if issue_type is not None:
                cases = [c for c in cases if c.issue_type == issue_type]

            cases.sort(key=lambda x: x.created_at, reverse=True)

            total = len(cases)
            start = (page - 1) * page_size
            end = start + page_size
            paginated_cases = cases[start:end]

            return paginated_cases, total
        finally:
            duration_ms = (time.time() - start_time) * 1000
            monitor.record_query(
                "bad_case_query",
                duration_ms,
                f"get_bad_cases: status={status}, severity={severity}",
                is_error,
            )

    async def update_bad_case_status(
        self,
        case_id: str,
        status: BadCaseStatus,
        assigned_to: Optional[str] = None,
    ) -> Optional[BadCase]:
        """
        更新 Bad Case 状态

        Args:
            case_id: Bad Case ID
            status: 新状态
            assigned_to: 分配给（可选）

        Returns:
            更新后的 BadCase 对象，如果不存在则返回 None
        """
        monitor = get_db_perf_monitor()
        start_time = time.time()
        is_error = False

        try:
            async with AsyncSessionLocal() as session:
                db_case = await session.get(BadCaseDB, case_id)
                if not db_case:
                    logger.warning(f"Bad Case not found: {case_id}")
                    return None

                db_case.status = status.value
                if assigned_to is not None:
                    db_case.assigned_to = assigned_to

                if status == BadCaseStatus.RESOLVED or status == BadCaseStatus.CLOSED:
                    db_case.resolved_at = datetime.utcnow()

                db_case.updated_at = datetime.utcnow()
                await session.commit()
                await session.refresh(db_case)

                _stats_cache.clear()

                bad_case = self._db_to_model(db_case)
                self._bad_cases[case_id] = bad_case

                logger.info(
                    f"Bad Case updated: {case_id} -> {status.value}"
                    + (f" (assigned to {assigned_to})" if assigned_to else "")
                )
                return bad_case
        except Exception as e:
            is_error = True
            logger.warning(f"Database operation failed, using memory store: {e}")
            bad_case = self._bad_cases.get(case_id)
            if not bad_case:
                logger.warning(f"Bad Case not found in memory: {case_id}")
                return None

            bad_case.status = status
            if assigned_to is not None:
                bad_case.assigned_to = assigned_to

            if status == BadCaseStatus.RESOLVED or status == BadCaseStatus.CLOSED:
                bad_case.resolved_at = datetime.utcnow()

            logger.info(
                f"Bad Case updated in memory: {case_id} -> {status.value}"
                + (f" (assigned to {assigned_to})" if assigned_to else "")
            )
            return bad_case
        finally:
            duration_ms = (time.time() - start_time) * 1000
            monitor.record_query("bad_case_update", duration_ms, "update_bad_case_status", is_error)

    async def get_bad_case_stats(self) -> Dict[str, Any]:
        """
        获取 Bad Case 统计信息

        Returns:
            统计信息字典
        """
        cached = _stats_cache.get("all_stats")
        if cached is not None:
            return cached

        monitor = get_db_perf_monitor()
        start_time = time.time()
        is_error = False

        try:
            async with AsyncSessionLocal() as session:
                total = await session.scalar(select(func.count(BadCaseDB.case_id))) or 0

                status_counts: Dict[str, int] = {}
                for status in BadCaseStatus:
                    count = await session.scalar(
                        select(func.count(BadCaseDB.case_id)).where(
                            BadCaseDB.status == status.value
                        )
                    )
                    status_counts[status.value] = count or 0

                severity_counts: Dict[str, int] = {}
                for sev in SeverityLevel:
                    count = await session.scalar(
                        select(func.count(BadCaseDB.case_id)).where(
                            BadCaseDB.severity == sev.value
                        )
                    )
                    severity_counts[sev.value] = count or 0

                issue_type_counts: Dict[str, int] = {}
                for it in IssueType:
                    count = await session.scalar(
                        select(func.count(BadCaseDB.case_id)).where(
                            BadCaseDB.issue_type == it.value
                        )
                    )
                    issue_type_counts[it.value] = count or 0

                new_count = status_counts.get(BadCaseStatus.NEW.value, 0)
                in_progress_count = status_counts.get(BadCaseStatus.IN_PROGRESS.value, 0)
                resolved_count = (
                    status_counts.get(BadCaseStatus.RESOLVED.value, 0)
                    + status_counts.get(BadCaseStatus.CLOSED.value, 0)
                )

                stats = {
                    "total": total,
                    "new_count": new_count,
                    "in_progress_count": in_progress_count,
                    "resolved_count": resolved_count,
                    "status_distribution": status_counts,
                    "severity_distribution": severity_counts,
                    "issue_type_distribution": issue_type_counts,
                }

                _stats_cache.set("all_stats", stats)
                return stats
        except Exception as e:
            is_error = True
            logger.warning(f"Database operation failed, using memory store: {e}")
            cases = list(self._bad_cases.values())
            total = len(cases)

            status_counts: Dict[str, int] = {}
            for status in BadCaseStatus:
                status_counts[status.value] = 0

            severity_counts: Dict[str, int] = {}
            for severity in SeverityLevel:
                severity_counts[severity.value] = 0

            issue_type_counts: Dict[str, int] = {}
            for issue_type in IssueType:
                issue_type_counts[issue_type.value] = 0

            for case in cases:
                status_counts[case.status.value] += 1
                severity_counts[case.severity.value] += 1
                issue_type_counts[case.issue_type.value] += 1

            new_cases = [c for c in cases if c.status == BadCaseStatus.NEW]
            in_progress_cases = [c for c in cases if c.status == BadCaseStatus.IN_PROGRESS]
            resolved_cases = [
                c
                for c in cases
                if c.status in [BadCaseStatus.RESOLVED, BadCaseStatus.CLOSED]
            ]

            return {
                "total": total,
                "new_count": len(new_cases),
                "in_progress_count": len(in_progress_cases),
                "resolved_count": len(resolved_cases),
                "status_distribution": status_counts,
                "severity_distribution": severity_counts,
                "issue_type_distribution": issue_type_counts,
            }
        finally:
            duration_ms = (time.time() - start_time) * 1000
            monitor.record_query("bad_case_stats", duration_ms, "get_bad_case_stats", is_error)

    async def get_bad_case_by_id(self, case_id: str) -> Optional[BadCase]:
        """
        根据 ID 获取 Bad Case

        Args:
            case_id: Bad Case ID

        Returns:
            BadCase 对象，如果不存在则返回 None
        """
        monitor = get_db_perf_monitor()
        start_time = time.time()
        is_error = False

        try:
            async with AsyncSessionLocal() as session:
                db_case = await session.get(BadCaseDB, case_id)
                if db_case:
                    return self._db_to_model(db_case)
                return self._bad_cases.get(case_id)
        except Exception as e:
            is_error = True
            logger.warning(f"Database operation failed, using memory store: {e}")
            return self._bad_cases.get(case_id)
        finally:
            duration_ms = (time.time() - start_time) * 1000
            monitor.record_query("bad_case_query", duration_ms, f"get_bad_case_by_id: {case_id}", is_error)

    def _db_to_model(self, db_case: BadCaseDB) -> BadCase:
        """将数据库模型转换为业务模型"""
        return BadCase(
            case_id=db_case.case_id,
            question=db_case.question,
            answer=db_case.answer,
            issue_type=IssueType(db_case.issue_type),
            severity=SeverityLevel(db_case.severity),
            status=BadCaseStatus(db_case.status),
            assigned_to=db_case.assigned_to,
            notes=db_case.notes,
            created_at=db_case.created_at,
            resolved_at=db_case.resolved_at,
        )


_default_bad_case_service: Optional[BadCaseService] = None


def get_bad_case_service() -> BadCaseService:
    """获取 Bad Case 服务单例"""
    global _default_bad_case_service
    if _default_bad_case_service is None:
        _default_bad_case_service = BadCaseService()
    return _default_bad_case_service
