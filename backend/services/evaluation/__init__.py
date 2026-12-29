"""
MLOps 评估流水线服务

提供评估数据模型、用户反馈收集、Bad Case管理、评估指标计算等功能。
"""

from .models import (
    QAFeedback,
    QAMetrics,
    EvaluationRecord,
    BadCase,
    EvaluationDataset,
    IssueType,
    SeverityLevel,
    BadCaseStatus,
)
from .bad_case_service import BadCaseService, get_bad_case_service
from .metrics import QAMetricsCalculator, get_metrics_calculator
from .report_generator import (
    EvaluationReportGenerator,
    ReportData,
    TrendData,
    PieChartData,
    LineChartData,
    BarChartData,
    get_report_generator,
)

__all__ = [
    "QAFeedback",
    "QAMetrics",
    "EvaluationRecord",
    "BadCase",
    "EvaluationDataset",
    "IssueType",
    "SeverityLevel",
    "BadCaseStatus",
    "BadCaseService",
    "get_bad_case_service",
    "QAMetricsCalculator",
    "get_metrics_calculator",
    "EvaluationReportGenerator",
    "ReportData",
    "TrendData",
    "PieChartData",
    "LineChartData",
    "BarChartData",
    "get_report_generator",
]
