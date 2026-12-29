"""
评估报告生成器

提供评估报告生成和可视化数据功能，包括：
- 每日/每周评估报告
- Bad Case 报告
- 用户反馈报告
- 趋势数据
- 可视化图表数据
"""

import logging
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from .bad_case_service import BadCaseService, get_bad_case_service
from .feedback_service import FeedbackService, get_feedback_service
from .models import BadCaseStatus, IssueType, SeverityLevel

logger = logging.getLogger(__name__)


class ReportData:
    """报告数据结构"""

    def __init__(
        self,
        total_requests: int = 0,
        average_rating: float = 0.0,
        metrics_avg: Optional[Dict[str, float]] = None,
        bad_case_count: int = 0,
        feedback_count: int = 0,
        rating_distribution: Optional[Dict[str, int]] = None,
        bad_case_type_distribution: Optional[Dict[str, int]] = None,
        bad_case_severity_distribution: Optional[Dict[str, int]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ):
        self.total_requests = total_requests
        self.average_rating = average_rating
        self.metrics_avg = metrics_avg or {
            "citation_accuracy": 0.0,
            "faithfulness": 0.0,
            "answer_relevance": 0.0,
            "completeness": 0.0,
            "overall_score": 0.0,
        }
        self.bad_case_count = bad_case_count
        self.feedback_count = feedback_count
        self.rating_distribution = rating_distribution or {
            "1": 0, "2": 0, "3": 0, "4": 0, "5": 0
        }
        self.bad_case_type_distribution = bad_case_type_distribution or {}
        self.bad_case_severity_distribution = bad_case_severity_distribution or {}
        self.extra = extra or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "average_rating": self.average_rating,
            "metrics_avg": self.metrics_avg,
            "bad_case_count": self.bad_case_count,
            "feedback_count": self.feedback_count,
            "rating_distribution": self.rating_distribution,
            "bad_case_type_distribution": self.bad_case_type_distribution,
            "bad_case_severity_distribution": self.bad_case_severity_distribution,
            "extra": self.extra,
        }


class TrendData:
    """趋势数据结构（按天统计的时间序列数据）"""

    def __init__(
        self,
        dates: Optional[List[str]] = None,
        total_requests: Optional[List[int]] = None,
        average_ratings: Optional[List[float]] = None,
        bad_case_counts: Optional[List[int]] = None,
        feedback_counts: Optional[List[int]] = None,
        metrics_trend: Optional[Dict[str, List[float]]] = None,
    ):
        self.dates = dates or []
        self.total_requests = total_requests or []
        self.average_ratings = average_ratings or []
        self.bad_case_counts = bad_case_counts or []
        self.feedback_counts = feedback_counts or []
        self.metrics_trend = metrics_trend or {
            "citation_accuracy": [],
            "faithfulness": [],
            "answer_relevance": [],
            "completeness": [],
            "overall_score": [],
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dates": self.dates,
            "total_requests": self.total_requests,
            "average_ratings": self.average_ratings,
            "bad_case_counts": self.bad_case_counts,
            "feedback_counts": self.feedback_counts,
            "metrics_trend": self.metrics_trend,
        }


class PieChartData:
    """饼图数据结构"""

    def __init__(self, labels: Optional[List[str]] = None, values: Optional[List[int]] = None):
        self.labels = labels or []
        self.values = values or []

    def to_dict(self) -> Dict[str, Any]:
        return {"labels": self.labels, "values": self.values}


class LineChartData:
    """折线图数据结构"""

    def __init__(
        self,
        x_labels: Optional[List[str]] = None,
        series: Optional[Dict[str, List[float]]] = None,
    ):
        self.x_labels = x_labels or []
        self.series = series or {}

    def to_dict(self) -> Dict[str, Any]:
        return {"x_labels": self.x_labels, "series": self.series}


class BarChartData:
    """柱状图数据结构"""

    def __init__(
        self,
        x_labels: Optional[List[str]] = None,
        values: Optional[List[int]] = None,
    ):
        self.x_labels = x_labels or []
        self.values = values or []

    def to_dict(self) -> Dict[str, Any]:
        return {"x_labels": self.x_labels, "values": self.values}


class EvaluationReportGenerator:
    """评估报告生成器类"""

    def __init__(
        self,
        feedback_service: Optional[FeedbackService] = None,
        bad_case_service: Optional[BadCaseService] = None,
    ):
        self._feedback_service = feedback_service or get_feedback_service()
        self._bad_case_service = bad_case_service or get_bad_case_service()
        self._evaluation_records: List[Dict[str, Any]] = []

    def add_evaluation_record(self, record: Dict[str, Any]) -> None:
        """
        添加评估记录

        Args:
            record: 评估记录字典
        """
        self._evaluation_records.append(record)

    def generate_daily_report(self, date: Optional[datetime] = None) -> ReportData:
        """
        生成每日评估报告

        Args:
            date: 报告日期，默认为今天

        Returns:
            ReportData 对象
        """
        if date is None:
            date = datetime.utcnow()

        date_str = date.strftime("%Y-%m-%d")
        logger.info(f"Generating daily report for {date_str}")

        feedback_list = self._get_feedback_by_date(date)
        bad_cases = self._get_bad_cases_by_date(date)

        total_requests = len(feedback_list)
        feedback_count = len(feedback_list)
        bad_case_count = len(bad_cases)

        average_rating = self._calculate_average_rating(feedback_list)
        rating_distribution = self._calculate_rating_distribution(feedback_list)
        bad_case_type_dist = self._calculate_bad_case_type_distribution(bad_cases)
        bad_case_severity_dist = self._calculate_bad_case_severity_distribution(bad_cases)
        metrics_avg = self._calculate_metrics_avg(feedback_list)

        return ReportData(
            total_requests=total_requests,
            average_rating=average_rating,
            metrics_avg=metrics_avg,
            bad_case_count=bad_case_count,
            feedback_count=feedback_count,
            rating_distribution=rating_distribution,
            bad_case_type_distribution=bad_case_type_dist,
            bad_case_severity_distribution=bad_case_severity_dist,
            extra={"date": date_str, "report_type": "daily"},
        )

    def generate_weekly_report(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> ReportData:
        """
        生成每周评估报告

        Args:
            start_date: 开始日期，默认为7天前
            end_date: 结束日期，默认为今天

        Returns:
            ReportData 对象
        """
        if end_date is None:
            end_date = datetime.utcnow()
        if start_date is None:
            start_date = end_date - timedelta(days=7)

        start_str = start_date.strftime("%Y-%m-%d")
        end_str = end_date.strftime("%Y-%m-%d")
        logger.info(f"Generating weekly report from {start_str} to {end_str}")

        feedback_list = self._get_feedback_by_date_range(start_date, end_date)
        bad_cases = self._get_bad_cases_by_date_range(start_date, end_date)

        total_requests = len(feedback_list)
        feedback_count = len(feedback_list)
        bad_case_count = len(bad_cases)

        average_rating = self._calculate_average_rating(feedback_list)
        rating_distribution = self._calculate_rating_distribution(feedback_list)
        bad_case_type_dist = self._calculate_bad_case_type_distribution(bad_cases)
        bad_case_severity_dist = self._calculate_bad_case_severity_distribution(bad_cases)
        metrics_avg = self._calculate_metrics_avg(feedback_list)

        return ReportData(
            total_requests=total_requests,
            average_rating=average_rating,
            metrics_avg=metrics_avg,
            bad_case_count=bad_case_count,
            feedback_count=feedback_count,
            rating_distribution=rating_distribution,
            bad_case_type_distribution=bad_case_type_dist,
            bad_case_severity_distribution=bad_case_severity_dist,
            extra={
                "start_date": start_str,
                "end_date": end_str,
                "report_type": "weekly",
            },
        )

    def generate_bad_case_report(
        self,
        status: Optional[BadCaseStatus] = None,
        severity: Optional[SeverityLevel] = None,
    ) -> ReportData:
        """
        生成 Bad Case 报告

        Args:
            status: 按状态过滤
            severity: 按严重程度过滤

        Returns:
            ReportData 对象
        """
        logger.info(f"Generating bad case report: status={status}, severity={severity}")

        cases, total = self._bad_case_service.get_bad_cases(
            status=status, severity=severity, page=1, page_size=10000
        )

        bad_case_type_dist = {}
        bad_case_severity_dist = {}
        status_dist = {}

        for case in cases:
            issue_type = case.issue_type.value
            bad_case_type_dist[issue_type] = bad_case_type_dist.get(issue_type, 0) + 1

            sev = case.severity.value
            bad_case_severity_dist[sev] = bad_case_severity_dist.get(sev, 0) + 1

            st = case.status.value
            status_dist[st] = status_dist.get(st, 0) + 1

        return ReportData(
            total_requests=0,
            average_rating=0.0,
            bad_case_count=total,
            feedback_count=0,
            bad_case_type_distribution=bad_case_type_dist,
            bad_case_severity_distribution=bad_case_severity_dist,
            extra={
                "report_type": "bad_case",
                "status_filter": status.value if status else None,
                "severity_filter": severity.value if severity else None,
                "status_distribution": status_dist,
            },
        )

    def generate_feedback_report(self) -> ReportData:
        """
        生成用户反馈报告

        Returns:
            ReportData 对象
        """
        logger.info("Generating feedback report")

        try:
            import asyncio
            stats = asyncio.run(self._feedback_service.get_feedback_stats())
        except Exception:
            stats = {
                "total_feedback": 0,
                "average_rating": 0.0,
                "rating_distribution": {"1": 0, "2": 0, "3": 0, "4": 0, "5": 0},
                "resolved_count": 0,
                "resolved_rate": 0.0,
            }

        return ReportData(
            total_requests=stats["total_feedback"],
            average_rating=stats["average_rating"],
            bad_case_count=0,
            feedback_count=stats["total_feedback"],
            rating_distribution=stats["rating_distribution"],
            extra={
                "report_type": "feedback",
                "resolved_count": stats.get("resolved_count", 0),
                "resolved_rate": stats.get("resolved_rate", 0.0),
            },
        )

    def get_trend_data(self, days: int = 7) -> TrendData:
        """
        获取趋势数据（按天统计）

        Args:
            days: 天数，默认为7天

        Returns:
            TrendData 对象
        """
        logger.info(f"Getting trend data for last {days} days")

        end_date = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
        start_date = end_date - timedelta(days=days - 1)

        dates: List[str] = []
        total_requests_list: List[int] = []
        average_ratings_list: List[float] = []
        bad_case_counts_list: List[int] = []
        feedback_counts_list: List[int] = []

        for i in range(days):
            current_date = start_date + timedelta(days=i)
            date_str = current_date.strftime("%Y-%m-%d")
            dates.append(date_str)

            feedback_list = self._get_feedback_by_date(current_date)
            bad_cases = self._get_bad_cases_by_date(current_date)

            total_requests_list.append(len(feedback_list))
            feedback_counts_list.append(len(feedback_list))
            bad_case_counts_list.append(len(bad_cases))
            average_ratings_list.append(self._calculate_average_rating(feedback_list))

        return TrendData(
            dates=dates,
            total_requests=total_requests_list,
            average_ratings=average_ratings_list,
            bad_case_counts=bad_case_counts_list,
            feedback_counts=feedback_counts_list,
        )

    def get_rating_distribution_chart(self) -> PieChartData:
        """
        获取评分分布饼图数据

        Returns:
            PieChartData 对象
        """
        try:
            import asyncio
            stats = asyncio.run(self._feedback_service.get_feedback_stats())
            rating_dist = stats.get("rating_distribution", {})
        except Exception:
            rating_dist = {"1": 0, "2": 0, "3": 0, "4": 0, "5": 0}

        labels = [f"{r}星" for r in ["1", "2", "3", "4", "5"]]
        values = [rating_dist.get(str(r), 0) for r in range(1, 6)]

        return PieChartData(labels=labels, values=values)

    def get_metrics_trend_chart(self, days: int = 7) -> LineChartData:
        """
        获取指标趋势折线图数据

        Args:
            days: 天数

        Returns:
            LineChartData 对象
        """
        end_date = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
        start_date = end_date - timedelta(days=days - 1)

        x_labels: List[str] = []
        citation_accuracy_list: List[float] = []
        faithfulness_list: List[float] = []
        answer_relevance_list: List[float] = []
        completeness_list: List[float] = []
        overall_score_list: List[float] = []

        for i in range(days):
            current_date = start_date + timedelta(days=i)
            date_str = current_date.strftime("%m-%d")
            x_labels.append(date_str)

            feedback_list = self._get_feedback_by_date(current_date)
            metrics_avg = self._calculate_metrics_avg(feedback_list)

            citation_accuracy_list.append(metrics_avg["citation_accuracy"])
            faithfulness_list.append(metrics_avg["faithfulness"])
            answer_relevance_list.append(metrics_avg["answer_relevance"])
            completeness_list.append(metrics_avg["completeness"])
            overall_score_list.append(metrics_avg["overall_score"])

        return LineChartData(
            x_labels=x_labels,
            series={
                "引用准确率": citation_accuracy_list,
                "忠实度": faithfulness_list,
                "答案相关性": answer_relevance_list,
                "完整性": completeness_list,
                "综合评分": overall_score_list,
            },
        )

    def get_bad_case_type_chart(self) -> BarChartData:
        """
        获取 Bad Case 类型分布柱状图数据

        Returns:
            BarChartData 对象
        """
        stats = self._bad_case_service.get_bad_case_stats()
        type_dist = stats.get("issue_type_distribution", {})

        type_labels = {
            "answer_incorrect": "答案错误",
            "missing_citation": "缺少引用",
            "hallucination": "幻觉",
            "irrelevant": "不相关",
            "format_error": "格式错误",
            "other": "其他",
        }

        x_labels: List[str] = []
        values: List[int] = []

        for issue_type in IssueType:
            key = issue_type.value
            x_labels.append(type_labels.get(key, key))
            values.append(type_dist.get(key, 0))

        return BarChartData(x_labels=x_labels, values=values)

    def get_feedback_trend_chart(self, days: int = 7) -> LineChartData:
        """
        获取反馈趋势折线图数据

        Args:
            days: 天数

        Returns:
            LineChartData 对象
        """
        trend_data = self.get_trend_data(days=days)

        x_labels = [d[5:] for d in trend_data.dates]

        return LineChartData(
            x_labels=x_labels,
            series={
                "反馈数量": [float(x) for x in trend_data.feedback_counts],
                "Bad Case数量": [float(x) for x in trend_data.bad_case_counts],
            },
        )

    def _get_feedback_by_date(self, date: datetime) -> List[Dict[str, Any]]:
        """
        获取指定日期的反馈列表（从内存存储或模拟数据）

        Args:
            date: 日期

        Returns:
            反馈列表
        """
        date_str = date.strftime("%Y-%m-%d")
        results = []

        if hasattr(self._feedback_service, "_memory_store"):
            for fb in self._feedback_service._memory_store.values():
                created_at = fb.get("created_at")
                if created_at:
                    if isinstance(created_at, str):
                        fb_date = created_at[:10]
                    else:
                        fb_date = created_at.strftime("%Y-%m-%d")
                    if fb_date == date_str:
                        results.append(fb)

        return results

    def _get_feedback_by_date_range(
        self, start_date: datetime, end_date: datetime
    ) -> List[Dict[str, Any]]:
        """
        获取指定日期范围的反馈列表

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            反馈列表
        """
        start_str = start_date.strftime("%Y-%m-%d")
        end_str = end_date.strftime("%Y-%m-%d")
        results = []

        if hasattr(self._feedback_service, "_memory_store"):
            for fb in self._feedback_service._memory_store.values():
                created_at = fb.get("created_at")
                if created_at:
                    if isinstance(created_at, str):
                        fb_date = created_at[:10]
                    else:
                        fb_date = created_at.strftime("%Y-%m-%d")
                    if start_str <= fb_date <= end_str:
                        results.append(fb)

        return results

    def _get_bad_cases_by_date(self, date: datetime) -> List[Any]:
        """
        获取指定日期的 Bad Case 列表

        Args:
            date: 日期

        Returns:
            Bad Case 列表
        """
        date_str = date.strftime("%Y-%m-%d")
        results = []

        if hasattr(self._bad_case_service, "_bad_cases"):
            for case in self._bad_case_service._bad_cases.values():
                if case.created_at:
                    case_date = case.created_at.strftime("%Y-%m-%d")
                    if case_date == date_str:
                        results.append(case)

        return results

    def _get_bad_cases_by_date_range(
        self, start_date: datetime, end_date: datetime
    ) -> List[Any]:
        """
        获取指定日期范围的 Bad Case 列表

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            Bad Case 列表
        """
        start_str = start_date.strftime("%Y-%m-%d")
        end_str = end_date.strftime("%Y-%m-%d")
        results = []

        if hasattr(self._bad_case_service, "_bad_cases"):
            for case in self._bad_case_service._bad_cases.values():
                if case.created_at:
                    case_date = case.created_at.strftime("%Y-%m-%d")
                    if start_str <= case_date <= end_str:
                        results.append(case)

        return results

    def _calculate_average_rating(self, feedback_list: List[Dict[str, Any]]) -> float:
        """
        计算平均评分

        Args:
            feedback_list: 反馈列表

        Returns:
            平均评分
        """
        if not feedback_list:
            return 0.0

        total = sum(fb.get("rating", 0) for fb in feedback_list)
        return round(total / len(feedback_list), 2)

    def _calculate_rating_distribution(
        self, feedback_list: List[Dict[str, Any]]
    ) -> Dict[str, int]:
        """
        计算评分分布

        Args:
            feedback_list: 反馈列表

        Returns:
            评分分布字典
        """
        dist = {str(r): 0 for r in range(1, 6)}
        for fb in feedback_list:
            rating = fb.get("rating", 0)
            if 1 <= rating <= 5:
                dist[str(rating)] += 1
        return dist

    def _calculate_bad_case_type_distribution(
        self, bad_cases: List[Any]
    ) -> Dict[str, int]:
        """
        计算 Bad Case 类型分布

        Args:
            bad_cases: Bad Case 列表

        Returns:
            类型分布字典
        """
        dist: Dict[str, int] = {}
        for case in bad_cases:
            issue_type = case.issue_type.value
            dist[issue_type] = dist.get(issue_type, 0) + 1
        return dist

    def _calculate_bad_case_severity_distribution(
        self, bad_cases: List[Any]
    ) -> Dict[str, int]:
        """
        计算 Bad Case 严重程度分布

        Args:
            bad_cases: Bad Case 列表

        Returns:
            严重程度分布字典
        """
        dist: Dict[str, int] = {}
        for case in bad_cases:
            severity = case.severity.value
            dist[severity] = dist.get(severity, 0) + 1
        return dist

    def _calculate_metrics_avg(
        self, feedback_list: List[Dict[str, Any]]
    ) -> Dict[str, float]:
        """
        计算各指标平均值

        Args:
            feedback_list: 反馈列表

        Returns:
            指标平均分数字典
        """
        metrics_list = []
        for fb in feedback_list:
            if "metrics" in fb and fb["metrics"]:
                metrics_list.append(fb["metrics"])

        if not metrics_list:
            return {
                "citation_accuracy": 0.0,
                "faithfulness": 0.0,
                "answer_relevance": 0.0,
                "completeness": 0.0,
                "overall_score": 0.0,
            }

        def avg(key: str) -> float:
            values = [m.get(key, 0.0) for m in metrics_list if m.get(key) is not None]
            return round(sum(values) / len(values), 4) if values else 0.0

        return {
            "citation_accuracy": avg("citation_accuracy"),
            "faithfulness": avg("faithfulness"),
            "answer_relevance": avg("answer_relevance"),
            "completeness": avg("completeness"),
            "overall_score": avg("overall_score"),
        }


_default_report_generator: Optional[EvaluationReportGenerator] = None


def get_report_generator() -> EvaluationReportGenerator:
    """获取评估报告生成器单例"""
    global _default_report_generator
    if _default_report_generator is None:
        _default_report_generator = EvaluationReportGenerator()
    return _default_report_generator
