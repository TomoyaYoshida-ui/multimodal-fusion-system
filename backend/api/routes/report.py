"""
评估报告 API 路由

提供评估报告生成和可视化数据接口。
"""

import logging
from datetime import datetime
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Query

from services.evaluation.bad_case_service import BadCaseService, get_bad_case_service
from services.evaluation.feedback_service import FeedbackService, get_feedback_service
from services.evaluation.models import BadCaseStatus, SeverityLevel
from services.evaluation.report_generator import (
    BarChartData,
    EvaluationReportGenerator,
    LineChartData,
    PieChartData,
    ReportData,
    TrendData,
    get_report_generator,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def get_report_generator_dep() -> EvaluationReportGenerator:
    """获取报告生成器实例"""
    return get_report_generator()


def get_feedback_service_dep() -> FeedbackService:
    """获取反馈服务实例"""
    return get_feedback_service()


def get_bad_case_service_dep() -> BadCaseService:
    """获取Bad Case服务实例"""
    return get_bad_case_service()


@router.get(
    "/report/daily",
    summary="每日评估报告",
    description="生成指定日期的评估报告",
)
async def get_daily_report(
    date: Optional[str] = Query(
        default=None,
        description="报告日期，格式：YYYY-MM-DD，默认为今天",
    ),
    report_generator: EvaluationReportGenerator = Depends(get_report_generator_dep),
):
    """
    获取每日评估报告

    - date: 报告日期（YYYY-MM-DD），默认为今天
    """
    try:
        if date:
            report_date = datetime.strptime(date, "%Y-%m-%d")
        else:
            report_date = datetime.utcnow()

        report = report_generator.generate_daily_report(report_date)
        return report.to_dict()
    except ValueError as e:
        from api.exceptions import ValidationError

        raise ValidationError(f"Invalid date format: {e}")
    except Exception as e:
        logger.error(f"Failed to generate daily report: {e}", exc_info=True)
        raise


@router.get(
    "/report/weekly",
    summary="每周评估报告",
    description="生成指定日期范围的周评估报告",
)
async def get_weekly_report(
    start_date: Optional[str] = Query(
        default=None,
        description="开始日期，格式：YYYY-MM-DD，默认为7天前",
    ),
    end_date: Optional[str] = Query(
        default=None,
        description="结束日期，格式：YYYY-MM-DD，默认为今天",
    ),
    report_generator: EvaluationReportGenerator = Depends(get_report_generator_dep),
):
    """
    获取每周评估报告

    - start_date: 开始日期（YYYY-MM-DD），默认为7天前
    - end_date: 结束日期（YYYY-MM-DD），默认为今天
    """
    try:
        end = datetime.strptime(end_date, "%Y-%m-%d") if end_date else datetime.utcnow()
        start = (
            datetime.strptime(start_date, "%Y-%m-%d")
            if start_date
            else end - __import__("datetime").timedelta(days=7)
        )

        report = report_generator.generate_weekly_report(start, end)
        return report.to_dict()
    except ValueError as e:
        from api.exceptions import ValidationError

        raise ValidationError(f"Invalid date format: {e}")
    except Exception as e:
        logger.error(f"Failed to generate weekly report: {e}", exc_info=True)
        raise


@router.get(
    "/report/bad-case",
    summary="Bad Case 报告",
    description="生成 Bad Case 统计报告",
)
async def get_bad_case_report(
    status: Optional[str] = Query(
        default=None,
        description="按状态过滤：new, triaged, in_progress, resolved, closed",
    ),
    severity: Optional[str] = Query(
        default=None,
        description="按严重程度过滤：low, medium, high, critical",
    ),
    report_generator: EvaluationReportGenerator = Depends(get_report_generator_dep),
):
    """
    获取 Bad Case 报告

    - status: 状态过滤（可选）
    - severity: 严重程度过滤（可选）
    """
    try:
        status_enum = BadCaseStatus(status) if status else None
        severity_enum = SeverityLevel(severity) if severity else None

        report = report_generator.generate_bad_case_report(status_enum, severity_enum)
        return report.to_dict()
    except ValueError as e:
        from api.exceptions import ValidationError

        raise ValidationError(f"Invalid parameter: {e}")
    except Exception as e:
        logger.error(f"Failed to generate bad case report: {e}", exc_info=True)
        raise


@router.get(
    "/report/feedback",
    summary="用户反馈报告",
    description="生成用户反馈统计报告",
)
async def get_feedback_report(
    report_generator: EvaluationReportGenerator = Depends(get_report_generator_dep),
):
    """
    获取用户反馈报告
    """
    try:
        report = report_generator.generate_feedback_report()
        return report.to_dict()
    except Exception as e:
        logger.error(f"Failed to generate feedback report: {e}", exc_info=True)
        raise


@router.get(
    "/trend",
    summary="趋势数据",
    description="获取按天统计的趋势数据，用于绘制趋势图",
)
async def get_trend(
    days: int = Query(
        default=7,
        ge=1,
        le=90,
        description="天数（1-90），默认为7天",
    ),
    report_generator: EvaluationReportGenerator = Depends(get_report_generator_dep),
):
    """
    获取趋势数据

    - days: 统计天数（1-90），默认为7天
    """
    try:
        trend_data = report_generator.get_trend_data(days=days)
        return trend_data.to_dict()
    except Exception as e:
        logger.error(f"Failed to get trend data: {e}", exc_info=True)
        raise


@router.get(
    "/chart/rating-distribution",
    summary="评分分布饼图",
    description="获取评分分布的饼图数据",
)
async def get_rating_distribution_chart(
    report_generator: EvaluationReportGenerator = Depends(get_report_generator_dep),
):
    """
    获取评分分布饼图数据
    """
    try:
        chart_data = report_generator.get_rating_distribution_chart()
        return chart_data.to_dict()
    except Exception as e:
        logger.error(f"Failed to get rating distribution chart: {e}", exc_info=True)
        raise


@router.get(
    "/chart/metrics-trend",
    summary="指标趋势折线图",
    description="获取评估指标的趋势折线图数据",
)
async def get_metrics_trend_chart(
    days: int = Query(
        default=7,
        ge=1,
        le=90,
        description="天数（1-90），默认为7天",
    ),
    report_generator: EvaluationReportGenerator = Depends(get_report_generator_dep),
):
    """
    获取指标趋势折线图数据

    - days: 统计天数（1-90），默认为7天
    """
    try:
        chart_data = report_generator.get_metrics_trend_chart(days=days)
        return chart_data.to_dict()
    except Exception as e:
        logger.error(f"Failed to get metrics trend chart: {e}", exc_info=True)
        raise


@router.get(
    "/chart/bad-case-type",
    summary="Bad Case 类型柱状图",
    description="获取 Bad Case 类型分布的柱状图数据",
)
async def get_bad_case_type_chart(
    report_generator: EvaluationReportGenerator = Depends(get_report_generator_dep),
):
    """
    获取 Bad Case 类型分布柱状图数据
    """
    try:
        chart_data = report_generator.get_bad_case_type_chart()
        return chart_data.to_dict()
    except Exception as e:
        logger.error(f"Failed to get bad case type chart: {e}", exc_info=True)
        raise


@router.get(
    "/chart/feedback-trend",
    summary="反馈趋势折线图",
    description="获取用户反馈和Bad Case的趋势折线图数据",
)
async def get_feedback_trend_chart(
    days: int = Query(
        default=7,
        ge=1,
        le=90,
        description="天数（1-90），默认为7天",
    ),
    report_generator: EvaluationReportGenerator = Depends(get_report_generator_dep),
):
    """
    获取反馈趋势折线图数据

    - days: 统计天数（1-90），默认为7天
    """
    try:
        chart_data = report_generator.get_feedback_trend_chart(days=days)
        return chart_data.to_dict()
    except Exception as e:
        logger.error(f"Failed to get feedback trend chart: {e}", exc_info=True)
        raise
