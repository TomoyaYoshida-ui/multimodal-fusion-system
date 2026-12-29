"""
评估报告生成器单元测试

测试报告生成、趋势数据和可视化图表数据功能
"""

import os
import sys

_backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

import types
_services_module = types.ModuleType("services")
_services_module.__path__ = [os.path.join(_backend_dir, "services")]
sys.modules["services"] = _services_module

import pytest
from datetime import datetime, timedelta
from unittest.mock import patch, MagicMock

from services.evaluation.report_generator import (
    BarChartData,
    EvaluationReportGenerator,
    LineChartData,
    PieChartData,
    ReportData,
    TrendData,
)
from services.evaluation.bad_case_service import BadCaseService
from services.evaluation.feedback_service import FeedbackService
from services.evaluation.models import (
    BadCase,
    BadCaseStatus,
    IssueType,
    SeverityLevel,
)


@pytest.fixture
def feedback_service():
    """创建反馈服务实例"""
    service = FeedbackService()
    service._use_db = False
    service._memory_store = {}
    return service


@pytest.fixture
def bad_case_service():
    """创建Bad Case服务实例"""
    return BadCaseService()


@pytest.fixture
def report_generator(feedback_service, bad_case_service):
    """创建报告生成器实例"""
    return EvaluationReportGenerator(
        feedback_service=feedback_service,
        bad_case_service=bad_case_service,
    )


@pytest.fixture
def sample_feedbacks(feedback_service):
    """添加示例反馈数据"""
    import asyncio

    today = datetime.utcnow()
    yesterday = today - timedelta(days=1)
    two_days_ago = today - timedelta(days=2)

    async def add_data():
        feedbacks = [
            {
                "question": "问题1",
                "answer": "回答1",
                "rating": 5,
                "comment": "很好",
                "session_id": "s1",
                "created_at": today.isoformat(),
            },
            {
                "question": "问题2",
                "answer": "回答2",
                "rating": 4,
                "session_id": "s2",
                "created_at": today.isoformat(),
            },
            {
                "question": "问题3",
                "answer": "回答3",
                "rating": 3,
                "session_id": "s3",
                "created_at": yesterday.isoformat(),
            },
            {
                "question": "问题4",
                "answer": "回答4",
                "rating": 2,
                "session_id": "s4",
                "created_at": yesterday.isoformat(),
            },
            {
                "question": "问题5",
                "answer": "回答5",
                "rating": 1,
                "session_id": "s5",
                "created_at": two_days_ago.isoformat(),
            },
        ]

        results = []
        for fb_data in feedbacks:
            result = await feedback_service.submit_feedback(fb_data)
            results.append(result)
        return results

    return asyncio.run(add_data())


@pytest.fixture
def sample_bad_cases(bad_case_service):
    """添加示例Bad Case数据"""
    today = datetime.utcnow()
    yesterday = today - timedelta(days=1)

    cases = [
        BadCase(
            question="问题1",
            answer="错误回答1",
            issue_type=IssueType.ANSWER_INCORRECT,
            severity=SeverityLevel.HIGH,
            status=BadCaseStatus.NEW,
            created_at=today,
        ),
        BadCase(
            question="问题2",
            answer="幻觉回答",
            issue_type=IssueType.HALLUCINATION,
            severity=SeverityLevel.CRITICAL,
            status=BadCaseStatus.IN_PROGRESS,
            created_at=today,
        ),
        BadCase(
            question="问题3",
            answer="缺少引用",
            issue_type=IssueType.MISSING_CITATION,
            severity=SeverityLevel.MEDIUM,
            status=BadCaseStatus.TRIAGED,
            created_at=yesterday,
        ),
        BadCase(
            question="问题4",
            answer="不相关回答",
            issue_type=IssueType.IRRELEVANT,
            severity=SeverityLevel.LOW,
            status=BadCaseStatus.RESOLVED,
            created_at=yesterday,
        ),
    ]

    for case in cases:
        bad_case_service._bad_cases[case.case_id] = case

    return cases


class TestReportData:
    """测试ReportData数据结构"""

    def test_report_data_defaults(self):
        """测试默认值"""
        report = ReportData()
        assert report.total_requests == 0
        assert report.average_rating == 0.0
        assert report.bad_case_count == 0
        assert report.feedback_count == 0
        assert "citation_accuracy" in report.metrics_avg
        assert report.rating_distribution["1"] == 0

    def test_report_data_to_dict(self):
        """测试to_dict方法"""
        report = ReportData(
            total_requests=100,
            average_rating=4.5,
            feedback_count=100,
            bad_case_count=10,
        )
        d = report.to_dict()
        assert d["total_requests"] == 100
        assert d["average_rating"] == 4.5
        assert d["feedback_count"] == 100
        assert d["bad_case_count"] == 10


class TestTrendData:
    """测试TrendData数据结构"""

    def test_trend_data_defaults(self):
        """测试默认值"""
        trend = TrendData()
        assert trend.dates == []
        assert trend.total_requests == []
        assert trend.average_ratings == []
        assert trend.bad_case_counts == []
        assert "citation_accuracy" in trend.metrics_trend

    def test_trend_data_to_dict(self):
        """测试to_dict方法"""
        trend = TrendData(
            dates=["2024-01-01", "2024-01-02"],
            total_requests=[10, 20],
            average_ratings=[4.0, 4.5],
        )
        d = trend.to_dict()
        assert len(d["dates"]) == 2
        assert d["total_requests"] == [10, 20]


class TestPieChartData:
    """测试PieChartData数据结构"""

    def test_pie_chart_data(self):
        """测试饼图数据"""
        pie = PieChartData(labels=["A", "B"], values=[10, 20])
        d = pie.to_dict()
        assert d["labels"] == ["A", "B"]
        assert d["values"] == [10, 20]


class TestLineChartData:
    """测试LineChartData数据结构"""

    def test_line_chart_data(self):
        """测试折线图数据"""
        line = LineChartData(
            x_labels=["1月", "2月"],
            series={"指标1": [1.0, 2.0], "指标2": [3.0, 4.0]},
        )
        d = line.to_dict()
        assert len(d["x_labels"]) == 2
        assert "指标1" in d["series"]
        assert "指标2" in d["series"]


class TestBarChartData:
    """测试BarChartData数据结构"""

    def test_bar_chart_data(self):
        """测试柱状图数据"""
        bar = BarChartData(x_labels=["A", "B", "C"], values=[10, 20, 30])
        d = bar.to_dict()
        assert d["x_labels"] == ["A", "B", "C"]
        assert d["values"] == [10, 20, 30]


class TestEvaluationReportGeneratorDailyReport:
    """测试每日报告生成"""

    def test_generate_daily_report_empty(self, report_generator):
        """测试空数据的每日报告"""
        report = report_generator.generate_daily_report()
        assert isinstance(report, ReportData)
        assert report.total_requests == 0
        assert report.average_rating == 0.0
        assert report.feedback_count == 0
        assert report.bad_case_count == 0
        assert report.extra["report_type"] == "daily"

    def test_generate_daily_report_with_data(
        self, report_generator, sample_feedbacks, sample_bad_cases
    ):
        """测试有数据的每日报告"""
        today = datetime.utcnow()
        report = report_generator.generate_daily_report(today)

        assert report.total_requests >= 2
        assert report.feedback_count >= 2
        assert report.bad_case_count >= 2
        assert report.average_rating > 0
        assert report.rating_distribution["5"] >= 1
        assert report.rating_distribution["4"] >= 1

    def test_generate_daily_report_specific_date(self, report_generator):
        """测试指定日期的报告"""
        specific_date = datetime(2024, 1, 15)
        report = report_generator.generate_daily_report(specific_date)
        assert report.extra["date"] == "2024-01-15"
        assert report.total_requests == 0


class TestEvaluationReportGeneratorWeeklyReport:
    """测试每周报告生成"""

    def test_generate_weekly_report_empty(self, report_generator):
        """测试空数据的周报告"""
        report = report_generator.generate_weekly_report()
        assert isinstance(report, ReportData)
        assert report.extra["report_type"] == "weekly"
        assert "start_date" in report.extra
        assert "end_date" in report.extra

    def test_generate_weekly_report_with_data(
        self, report_generator, sample_feedbacks, sample_bad_cases
    ):
        """测试有数据的周报告"""
        report = report_generator.generate_weekly_report()

        assert report.total_requests >= 5
        assert report.feedback_count >= 5
        assert report.bad_case_count >= 4
        assert report.average_rating > 0

    def test_generate_weekly_report_date_range(self, report_generator):
        """测试指定日期范围的周报告"""
        start = datetime(2024, 1, 1)
        end = datetime(2024, 1, 7)
        report = report_generator.generate_weekly_report(start, end)

        assert report.extra["start_date"] == "2024-01-01"
        assert report.extra["end_date"] == "2024-01-07"


class TestEvaluationReportGeneratorBadCaseReport:
    """测试Bad Case报告生成"""

    def test_generate_bad_case_report_empty(self, report_generator):
        """测试空数据的Bad Case报告"""
        report = report_generator.generate_bad_case_report()
        assert isinstance(report, ReportData)
        assert report.bad_case_count == 0
        assert report.extra["report_type"] == "bad_case"

    def test_generate_bad_case_report_with_data(
        self, report_generator, sample_bad_cases
    ):
        """测试有数据的Bad Case报告"""
        report = report_generator.generate_bad_case_report()

        assert report.bad_case_count == 4
        assert "answer_incorrect" in report.bad_case_type_distribution
        assert "hallucination" in report.bad_case_type_distribution
        assert "high" in report.bad_case_severity_distribution
        assert "critical" in report.bad_case_severity_distribution

    def test_generate_bad_case_report_by_status(
        self, report_generator, sample_bad_cases
    ):
        """测试按状态过滤的Bad Case报告"""
        report = report_generator.generate_bad_case_report(
            status=BadCaseStatus.NEW
        )
        assert report.bad_case_count == 1
        assert report.extra["status_filter"] == "new"

    def test_generate_bad_case_report_by_severity(
        self, report_generator, sample_bad_cases
    ):
        """测试按严重程度过滤的Bad Case报告"""
        report = report_generator.generate_bad_case_report(
            severity=SeverityLevel.HIGH
        )
        assert report.bad_case_count >= 1
        assert report.extra["severity_filter"] == "high"


class TestEvaluationReportGeneratorFeedbackReport:
    """测试用户反馈报告生成"""

    def test_generate_feedback_report_empty(self, report_generator):
        """测试空数据的反馈报告"""
        report = report_generator.generate_feedback_report()
        assert isinstance(report, ReportData)
        assert report.extra["report_type"] == "feedback"

    def test_generate_feedback_report_with_data(
        self, report_generator, sample_feedbacks
    ):
        """测试有数据的反馈报告"""
        report = report_generator.generate_feedback_report()

        assert report.feedback_count >= 5
        assert report.total_requests >= 5
        assert report.average_rating > 0
        assert "resolved_count" in report.extra
        assert "resolved_rate" in report.extra


class TestEvaluationReportGeneratorTrendData:
    """测试趋势数据"""

    def test_get_trend_data_default_days(self, report_generator):
        """测试默认7天趋势数据"""
        trend = report_generator.get_trend_data()
        assert isinstance(trend, TrendData)
        assert len(trend.dates) == 7
        assert len(trend.total_requests) == 7
        assert len(trend.average_ratings) == 7
        assert len(trend.bad_case_counts) == 7
        assert len(trend.feedback_counts) == 7

    def test_get_trend_data_custom_days(self, report_generator):
        """测试自定义天数的趋势数据"""
        trend = report_generator.get_trend_data(days=14)
        assert len(trend.dates) == 14
        assert len(trend.total_requests) == 14

    def test_get_trend_data_with_data(
        self, report_generator, sample_feedbacks, sample_bad_cases
    ):
        """测试有数据的趋势数据"""
        trend = report_generator.get_trend_data(days=7)

        assert sum(trend.total_requests) >= 5
        assert sum(trend.feedback_counts) >= 5
        assert sum(trend.bad_case_counts) >= 4


class TestEvaluationReportGeneratorCharts:
    """测试可视化图表数据"""

    def test_get_rating_distribution_chart_empty(self, report_generator):
        """测试空数据评分分布饼图"""
        chart = report_generator.get_rating_distribution_chart()
        assert isinstance(chart, PieChartData)
        assert len(chart.labels) == 5
        assert sum(chart.values) == 0

    def test_get_rating_distribution_chart_with_data(
        self, report_generator, sample_feedbacks
    ):
        """测试有数据的评分分布饼图"""
        chart = report_generator.get_rating_distribution_chart()
        assert sum(chart.values) >= 5

    def test_get_metrics_trend_chart(self, report_generator):
        """测试指标趋势折线图"""
        chart = report_generator.get_metrics_trend_chart(days=7)
        assert isinstance(chart, LineChartData)
        assert len(chart.x_labels) == 7
        assert "引用准确率" in chart.series
        assert "忠实度" in chart.series
        assert "答案相关性" in chart.series
        assert "完整性" in chart.series
        assert "综合评分" in chart.series

    def test_get_bad_case_type_chart_empty(self, report_generator):
        """测试空数据Bad Case类型柱状图"""
        chart = report_generator.get_bad_case_type_chart()
        assert isinstance(chart, BarChartData)
        assert len(chart.x_labels) > 0

    def test_get_bad_case_type_chart_with_data(
        self, report_generator, sample_bad_cases
    ):
        """测试有数据的Bad Case类型柱状图"""
        chart = report_generator.get_bad_case_type_chart()
        assert sum(chart.values) == 4

    def test_get_feedback_trend_chart(self, report_generator):
        """测试反馈趋势折线图"""
        chart = report_generator.get_feedback_trend_chart(days=7)
        assert isinstance(chart, LineChartData)
        assert len(chart.x_labels) == 7
        assert "反馈数量" in chart.series
        assert "Bad Case数量" in chart.series


class TestEvaluationReportGeneratorIntegration:
    """集成测试：完整报告流程"""

    def test_full_report_workflow(
        self, report_generator, sample_feedbacks, sample_bad_cases
    ):
        """测试完整的报告生成流程"""
        daily_report = report_generator.generate_daily_report()
        assert daily_report.total_requests > 0

        weekly_report = report_generator.generate_weekly_report()
        assert weekly_report.total_requests > 0

        bad_case_report = report_generator.generate_bad_case_report()
        assert bad_case_report.bad_case_count > 0

        feedback_report = report_generator.generate_feedback_report()
        assert feedback_report.feedback_count > 0

        trend_data = report_generator.get_trend_data(days=7)
        assert len(trend_data.dates) == 7

        rating_chart = report_generator.get_rating_distribution_chart()
        assert len(rating_chart.labels) == 5

        metrics_chart = report_generator.get_metrics_trend_chart(days=7)
        assert len(metrics_chart.x_labels) == 7

        bad_case_chart = report_generator.get_bad_case_type_chart()
        assert len(bad_case_chart.x_labels) > 0

        feedback_chart = report_generator.get_feedback_trend_chart(days=7)
        assert len(feedback_chart.x_labels) == 7

    def test_add_evaluation_record(self, report_generator):
        """测试添加评估记录"""
        record = {
            "question": "测试问题",
            "answer": "测试回答",
            "metrics": {
                "citation_accuracy": 0.9,
                "faithfulness": 0.85,
                "answer_relevance": 0.8,
                "completeness": 0.75,
                "overall_score": 0.825,
            },
        }
        report_generator.add_evaluation_record(record)
        assert len(report_generator._evaluation_records) == 1


class TestGetReportGenerator:
    """测试单例获取函数"""

    def test_get_report_generator(self):
        """测试获取报告生成器单例"""
        from services.evaluation.report_generator import get_report_generator

        gen1 = get_report_generator()
        gen2 = get_report_generator()
        assert gen1 is gen2
