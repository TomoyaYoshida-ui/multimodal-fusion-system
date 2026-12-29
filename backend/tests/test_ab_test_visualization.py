"""
A/B测试可视化单元测试

测试 ABTestVisualization 的图表生成功能，包括：
- 总览图表
- 指标对比图
- 趋势图
- 置信区间图
- 分布图
- 转化漏斗图
- CSV导出
- JSON报表导出
- 显著性标记
"""

import os
import sys
import random
import math
import csv
import json

_backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

_ab_testing_dir = os.path.join(_backend_dir, "services", "ab_testing")
if _ab_testing_dir not in sys.path:
    sys.path.insert(0, _ab_testing_dir)

from analytics import ABTestAnalytics, InMemoryMetricStore
from visualization import ABTestVisualization


class TestABTestVisualization:
    """A/B测试可视化测试类"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.store = InMemoryMetricStore()
        self.analytics = ABTestAnalytics(store=self.store)
        self.visualization = ABTestVisualization(analytics=self.analytics)
        self.test_id = "test-viz-123"
        self.control_variant = "control"
        self.experiment_variant = "experiment"

    def _generate_test_data(self, n_samples=100, significant=True):
        """生成测试数据"""
        random.seed(42)
        for i in range(n_samples):
            self.analytics.collect_metric(
                test_id=self.test_id,
                variant_id=self.control_variant,
                metric_name="score",
                value=random.gauss(50, 10),
            )
            self.analytics.collect_metric(
                test_id=self.test_id,
                variant_id=self.control_variant,
                metric_name="response_time",
                value=random.gauss(200, 30),
            )
            exp_mean = 70 if significant else 52
            self.analytics.collect_metric(
                test_id=self.test_id,
                variant_id=self.experiment_variant,
                metric_name="score",
                value=random.gauss(exp_mean, 10),
            )
            exp_rt = 150 if significant else 195
            self.analytics.collect_metric(
                test_id=self.test_id,
                variant_id=self.experiment_variant,
                metric_name="response_time",
                value=random.gauss(exp_rt, 30),
            )


class TestOverviewChart(TestABTestVisualization):
    """总览图表测试类"""

    def test_get_overview_chart_basic(self):
        """测试基本的总览图表生成"""
        self._generate_test_data()
        chart = self.visualization.get_overview_chart(self.test_id)

        assert "title" in chart
        assert "tooltip" in chart
        assert "legend" in chart
        assert "xAxis" in chart
        assert "yAxis" in chart
        assert "series" in chart
        assert "summary" in chart

        assert chart["title"]["text"] == "A/B测试总览"
        assert chart["summary"]["test_id"] == self.test_id
        assert chart["summary"]["total_variants"] == 2
        assert chart["summary"]["total_metrics"] >= 1

    def test_get_overview_chart_series(self):
        """测试总览图表的系列数据"""
        self._generate_test_data()
        chart = self.visualization.get_overview_chart(self.test_id)

        series = chart["series"]
        assert len(series) == 2
        assert series[0]["name"] == self.control_variant
        assert series[1]["name"] == self.experiment_variant
        assert series[0]["type"] == "bar"
        assert len(series[0]["data"]) == len(chart["xAxis"]["data"])

    def test_get_overview_chart_significance_marks(self):
        """测试总览图表的显著性标记"""
        self._generate_test_data(significant=True)
        chart = self.visualization.get_overview_chart(self.test_id)

        assert "significance_marks" in chart["summary"]
        assert len(chart["summary"]["significance_marks"]) > 0

        for mark in chart["summary"]["significance_marks"]:
            assert "metric" in mark
            assert "variant_a" in mark
            assert "variant_b" in mark
            assert mark["significant"] is True
            assert "p_value" in mark

    def test_get_overview_chart_no_data(self):
        """测试无数据时的总览图表"""
        chart = self.visualization.get_overview_chart("nonexistent-test")

        assert "title" in chart
        assert "summary" in chart
        assert chart["summary"]["total_variants"] == 0
        assert chart["summary"]["total_metrics"] == 0

    def test_get_overview_chart_winner(self):
        """测试总览图表的胜出变体"""
        self._generate_test_data(significant=True)
        chart = self.visualization.get_overview_chart(self.test_id)

        assert "overall_winner" in chart["summary"]
        assert chart["summary"]["overall_winner"] is not None


class TestMetricComparisonChart(TestABTestVisualization):
    """指标对比图测试类"""

    def test_get_metric_comparison_chart_basic(self):
        """测试基本的指标对比图生成"""
        self._generate_test_data()
        chart = self.visualization.get_metric_comparison_chart(
            self.test_id, "score"
        )

        assert "title" in chart
        assert "score" in chart["title"]["text"]
        assert "series" in chart
        assert "statistical_info" in chart

    def test_get_metric_comparison_chart_variant_data(self):
        """测试指标对比图的变体数据"""
        self._generate_test_data()
        chart = self.visualization.get_metric_comparison_chart(
            self.test_id, "score"
        )

        info = chart["statistical_info"]
        assert info["metric_name"] == "score"
        assert info["test_id"] == self.test_id
        assert len(info["variant_data"]) == 2

        for vd in info["variant_data"]:
            assert "variant_id" in vd
            assert "mean" in vd
            assert "std_dev" in vd
            assert "sample_size" in vd
            assert "confidence_interval" in vd
            assert vd["sample_size"] == 100

    def test_get_metric_comparison_chart_significance(self):
        """测试指标对比图的显著性检验信息"""
        self._generate_test_data(significant=True)
        chart = self.visualization.get_metric_comparison_chart(
            self.test_id, "score"
        )

        info = chart["statistical_info"]
        assert len(info["significance_tests"]) > 0

        for st in info["significance_tests"]:
            assert "variant_a" in st
            assert "variant_b" in st
            assert "mean_diff" in st
            assert "p_value" in st
            assert "is_significant" in st
            assert "cohens_d" in st
            assert "significance_mark" in st
            assert st["significance_mark"] == "*"

    def test_get_metric_comparison_chart_no_significance(self):
        """测试无显著性的指标对比图"""
        self._generate_test_data(n_samples=20, significant=False)
        chart = self.visualization.get_metric_comparison_chart(
            self.test_id, "score"
        )

        info = chart["statistical_info"]
        for st in info["significance_tests"]:
            assert "significance_mark" in st

    def test_get_metric_comparison_chart_bar_data(self):
        """测试指标对比图的柱状图数据"""
        self._generate_test_data()
        chart = self.visualization.get_metric_comparison_chart(
            self.test_id, "score"
        )

        series = chart["series"]
        assert len(series) >= 1
        assert series[0]["type"] == "bar"
        assert len(series[0]["data"]) == 2


class TestTrendChart(TestABTestVisualization):
    """趋势图测试类"""

    def test_get_trend_chart_basic(self):
        """测试基本的趋势图生成"""
        self._generate_test_data()
        chart = self.visualization.get_trend_chart(
            self.test_id, "score", days=7
        )

        assert "title" in chart
        assert "score" in chart["title"]["text"]
        assert "趋势图" in chart["title"]["text"]
        assert "series" in chart
        assert "trend_info" in chart

    def test_get_trend_chart_dates(self):
        """测试趋势图的日期数据"""
        self._generate_test_data()
        chart = self.visualization.get_trend_chart(
            self.test_id, "score", days=7
        )

        x_data = chart["xAxis"]["data"]
        assert len(x_data) == 8

    def test_get_trend_chart_series(self):
        """测试趋势图的系列数据"""
        self._generate_test_data()
        chart = self.visualization.get_trend_chart(
            self.test_id, "score", days=7
        )

        series = chart["series"]
        assert len(series) == 2
        assert series[0]["type"] == "line"
        assert series[0]["name"] == self.control_variant
        assert len(series[0]["data"]) == len(chart["xAxis"]["data"])

    def test_get_trend_chart_info(self):
        """测试趋势图的信息"""
        self._generate_test_data()
        days = 14
        chart = self.visualization.get_trend_chart(
            self.test_id, "score", days=days
        )

        info = chart["trend_info"]
        assert info["test_id"] == self.test_id
        assert info["metric_name"] == "score"
        assert info["days"] == days
        assert len(info["date_range"]) == 2

    def test_get_trend_chart_no_data(self):
        """测试无数据时的趋势图"""
        chart = self.visualization.get_trend_chart(
            "nonexistent", "score", days=7
        )

        assert "series" in chart
        assert len(chart["series"]) == 0


class TestConfidenceIntervalChart(TestABTestVisualization):
    """置信区间图测试类"""

    def test_get_confidence_interval_chart_basic(self):
        """测试基本的置信区间图生成"""
        self._generate_test_data()
        chart = self.visualization.get_confidence_interval_chart(
            self.test_id, "score"
        )

        assert "title" in chart
        assert "置信区间" in chart["title"]["text"]
        assert "series" in chart
        assert "confidence_interval_info" in chart

    def test_get_confidence_interval_chart_variant_cis(self):
        """测试置信区间图的变体CI数据"""
        self._generate_test_data()
        chart = self.visualization.get_confidence_interval_chart(
            self.test_id, "score"
        )

        info = chart["confidence_interval_info"]
        assert len(info["variant_cis"]) == 2

        for vc in info["variant_cis"]:
            assert "variant_id" in vc
            assert "mean" in vc
            assert "ci_lower" in vc
            assert "ci_upper" in vc
            assert "ci_width" in vc
            assert vc["ci_lower"] < vc["mean"] < vc["ci_upper"]
            assert vc["ci_width"] > 0

    def test_get_confidence_interval_chart_difference_cis(self):
        """测试置信区间图的均值差CI数据"""
        self._generate_test_data(significant=True)
        chart = self.visualization.get_confidence_interval_chart(
            self.test_id, "score"
        )

        info = chart["confidence_interval_info"]
        assert len(info["difference_cis"]) > 0

        for dc in info["difference_cis"]:
            assert "comparison" in dc
            assert "mean_diff" in dc
            assert "ci_lower" in dc
            assert "ci_upper" in dc
            assert "p_value" in dc
            assert "is_significant" in dc
            assert "includes_zero" in dc

            if dc["is_significant"]:
                assert dc["includes_zero"] is False

    def test_get_confidence_interval_chart_series(self):
        """测试置信区间图的系列数据"""
        self._generate_test_data()
        chart = self.visualization.get_confidence_interval_chart(
            self.test_id, "score"
        )

        series = chart["series"]
        assert len(series) == 2
        types = [s["type"] for s in series]
        assert "scatter" in types


class TestDistributionChart(TestABTestVisualization):
    """分布图测试类"""

    def test_get_distribution_chart_basic(self):
        """测试基本的分布图生成"""
        self._generate_test_data()
        chart = self.visualization.get_distribution_chart(
            self.test_id, "score", bins=20
        )

        assert "title" in chart
        assert "分布图" in chart["title"]["text"]
        assert "series" in chart
        assert "distribution_info" in chart

    def test_get_distribution_chart_bins(self):
        """测试分布图的分箱数"""
        self._generate_test_data()
        bins = 15
        chart = self.visualization.get_distribution_chart(
            self.test_id, "score", bins=bins
        )

        info = chart["distribution_info"]
        assert info["bins"] == bins
        assert "bin_width" in info
        assert "value_range" in info
        assert len(info["value_range"]) == 2

    def test_get_distribution_chart_variant_distributions(self):
        """测试分布图的变体分布数据"""
        self._generate_test_data()
        chart = self.visualization.get_distribution_chart(
            self.test_id, "score"
        )

        info = chart["distribution_info"]
        assert len(info["variant_distributions"]) == 2

        for vd in info["variant_distributions"]:
            assert "variant_id" in vd
            assert "sample_size" in vd
            assert "mean" in vd
            assert "std_dev" in vd
            assert "min" in vd
            assert "max" in vd
            assert "median" in vd
            assert vd["sample_size"] == 100
            assert vd["min"] <= vd["median"] <= vd["max"]

    def test_get_distribution_chart_series(self):
        """测试分布图的系列数据"""
        self._generate_test_data()
        bins = 10
        chart = self.visualization.get_distribution_chart(
            self.test_id, "score", bins=bins
        )

        series = chart["series"]
        assert len(series) == 2
        assert series[0]["type"] == "bar"
        assert len(series[0]["data"]) == bins

    def test_get_distribution_chart_no_data(self):
        """测试无数据时的分布图"""
        chart = self.visualization.get_distribution_chart(
            "nonexistent", "score"
        )

        assert "distribution_info" in chart
        assert len(chart["distribution_info"]["variant_distributions"]) == 0
        assert len(chart["series"]) == 0


class TestConversionFunnelChart(TestABTestVisualization):
    """转化漏斗图测试类"""

    def test_get_conversion_funnel_chart_basic(self):
        """测试基本的转化漏斗图生成"""
        self._generate_test_data()
        chart = self.visualization.get_conversion_funnel_chart(self.test_id)

        assert "title" in chart
        assert "漏斗" in chart["title"]["text"]
        assert "series" in chart
        assert "funnel_info" in chart

    def test_get_conversion_funnel_chart_variants(self):
        """测试转化漏斗图的变体数据"""
        self._generate_test_data()
        chart = self.visualization.get_conversion_funnel_chart(self.test_id)

        info = chart["funnel_info"]
        assert info["test_id"] == self.test_id
        assert len(info["variants"]) == 2

        for v in info["variants"]:
            assert "variant_id" in v
            assert "funnel_steps" in v
            assert len(v["funnel_steps"]) >= 1
            for step in v["funnel_steps"]:
                assert "name" in step
                assert "value" in step
                assert "sample_size" in step

    def test_get_conversion_funnel_chart_series(self):
        """测试转化漏斗图的系列数据"""
        self._generate_test_data()
        chart = self.visualization.get_conversion_funnel_chart(self.test_id)

        series = chart["series"]
        assert len(series) == 2
        assert all(s["type"] == "funnel" for s in series)

    def test_get_conversion_funnel_chart_no_data(self):
        """测试无数据时的转化漏斗图"""
        chart = self.visualization.get_conversion_funnel_chart("nonexistent")

        assert "funnel_info" in chart
        assert len(chart["funnel_info"]["variants"]) == 0
        assert len(chart["series"]) == 0


class TestExportCSV(TestABTestVisualization):
    """CSV导出测试类"""

    def test_export_csv_basic(self):
        """测试基本的CSV导出"""
        self._generate_test_data()
        csv_data = self.visualization.export_csv(self.test_id)

        assert isinstance(csv_data, str)
        assert len(csv_data) > 0

    def test_export_csv_headers(self):
        """测试CSV的表头"""
        self._generate_test_data()
        csv_data = self.visualization.export_csv(self.test_id)

        lines = csv_data.strip().split("\n")
        assert len(lines) > 0

        header_line = lines[0]
        headers = next(csv.reader([header_line]))
        expected_headers = [
            "test_id", "variant_id", "metric_name", "sample_size",
            "mean", "std_dev", "std_error", "ci_lower", "ci_upper",
            "min_value", "max_value",
        ]
        assert headers == expected_headers

    def test_export_csv_data_rows(self):
        """测试CSV的数据行"""
        self._generate_test_data()
        csv_data = self.visualization.export_csv(self.test_id)

        lines = csv_data.strip().split("\n")
        reader = csv.reader(lines)
        rows = list(reader)

        assert len(rows) > 2

        data_rows = []
        in_stats = True
        for row in rows[1:]:
            if row and row[0].startswith("==="):
                in_stats = False
                continue
            if not in_stats:
                break
            if row:
                data_rows.append(row)

        assert len(data_rows) == 4

    def test_export_csv_statistical_results(self):
        """测试CSV的统计结果部分"""
        self._generate_test_data()
        csv_data = self.visualization.export_csv(self.test_id)

        lines = csv_data.strip().split("\n")
        found_stats_header = False
        for line in lines:
            if "Statistical Test Results" in line:
                found_stats_header = True
                break

        assert found_stats_header

    def test_export_csv_no_data(self):
        """测试无数据时的CSV导出"""
        csv_data = self.visualization.export_csv("nonexistent")

        assert isinstance(csv_data, str)
        lines = csv_data.strip().split("\n")
        assert len(lines) >= 2


class TestExportJSONReport(TestABTestVisualization):
    """JSON报表导出测试类"""

    def test_export_json_report_basic(self):
        """测试基本的JSON报表导出"""
        self._generate_test_data()
        report = self.visualization.export_json_report(self.test_id)

        assert isinstance(report, dict)
        assert "report_version" in report
        assert "generated_at" in report
        assert "test_id" in report
        assert "summary" in report
        assert "variants" in report
        assert "statistical_tests" in report

    def test_export_json_report_summary(self):
        """测试JSON报表的摘要部分"""
        self._generate_test_data(significant=True)
        report = self.visualization.export_json_report(self.test_id)

        summary = report["summary"]
        assert "overall_winner" in summary
        assert "is_conclusive" in summary
        assert "total_variants" in summary
        assert "total_metrics" in summary
        assert "sample_size_warnings" in summary
        assert summary["total_variants"] == 2
        assert summary["total_metrics"] == 2

    def test_export_json_report_variants(self):
        """测试JSON报表的变体数据"""
        self._generate_test_data()
        report = self.visualization.export_json_report(self.test_id)

        variants = report["variants"]
        assert self.control_variant in variants
        assert self.experiment_variant in variants

        control = variants[self.control_variant]
        assert "metrics" in control
        assert "score" in control["metrics"]
        assert "response_time" in control["metrics"]

        score_metric = control["metrics"]["score"]
        assert "sample_size" in score_metric
        assert "mean" in score_metric
        assert "std_dev" in score_metric
        assert "confidence_interval" in score_metric
        assert len(score_metric["confidence_interval"]) == 2

    def test_export_json_report_statistical_tests(self):
        """测试JSON报表的统计检验数据"""
        self._generate_test_data(significant=True)
        report = self.visualization.export_json_report(self.test_id)

        tests = report["statistical_tests"]
        assert "score" in tests
        assert "response_time" in tests
        assert len(tests["score"]) >= 1

        test_result = tests["score"][0]
        assert "variant_a" in test_result
        assert "variant_b" in test_result
        assert "mean_a" in test_result
        assert "mean_b" in test_result
        assert "p_value" in test_result
        assert "cohens_d" in test_result
        assert "is_statistically_significant" in test_result
        assert "is_practically_significant" in test_result
        assert "significance_mark" in test_result
        assert "effect_size_interpretation" in test_result
        assert test_result["significance_mark"] == "*"

    def test_export_json_report_effect_size_interpretation(self):
        """测试JSON报表的效应量解释"""
        self._generate_test_data(significant=True)
        report = self.visualization.export_json_report(self.test_id)

        test_result = report["statistical_tests"]["score"][0]
        interpretation = test_result["effect_size_interpretation"]
        assert interpretation in ["微小效应", "小效应", "中等效应", "大效应"]

    def test_export_json_report_no_data(self):
        """测试无数据时的JSON报表"""
        report = self.visualization.export_json_report("nonexistent")

        assert isinstance(report, dict)
        assert report["summary"]["total_variants"] == 0
        assert report["summary"]["total_metrics"] == 0


class TestHelperMethods(TestABTestVisualization):
    """辅助方法测试类"""

    def test_median_odd_length(self):
        """测试奇数长度数据的中位数"""
        values = [1.0, 3.0, 2.0, 5.0, 4.0]
        median = ABTestVisualization._median(values)
        assert median == 3.0

    def test_median_even_length(self):
        """测试偶数长度数据的中位数"""
        values = [1.0, 2.0, 3.0, 4.0]
        median = ABTestVisualization._median(values)
        assert median == 2.5

    def test_median_empty(self):
        """测试空数据的中位数"""
        median = ABTestVisualization._median([])
        assert median == 0.0

    def test_median_single_value(self):
        """测试单个值的中位数"""
        median = ABTestVisualization._median([42.0])
        assert median == 42.0

    def test_interpret_cohens_d_tiny(self):
        """测试微小效应解释"""
        assert ABTestVisualization._interpret_cohens_d(0.1) == "微小效应"
        assert ABTestVisualization._interpret_cohens_d(-0.1) == "微小效应"

    def test_interpret_cohens_d_small(self):
        """测试小效应解释"""
        assert ABTestVisualization._interpret_cohens_d(0.3) == "小效应"
        assert ABTestVisualization._interpret_cohens_d(-0.3) == "小效应"

    def test_interpret_cohens_d_medium(self):
        """测试中等效应解释"""
        assert ABTestVisualization._interpret_cohens_d(0.6) == "中等效应"
        assert ABTestVisualization._interpret_cohens_d(-0.6) == "中等效应"

    def test_interpret_cohens_d_large(self):
        """测试大效应解释"""
        assert ABTestVisualization._interpret_cohens_d(1.0) == "大效应"
        assert ABTestVisualization._interpret_cohens_d(-1.0) == "大效应"


class TestSignificanceMarks(TestABTestVisualization):
    """显著性标记测试类"""

    def test_generate_significance_markpoints_significant(self):
        """测试生成显著性标记点（显著）"""
        variant_data = [
            {"variant_id": "control", "mean": 50.0},
            {"variant_id": "experiment", "mean": 70.0},
        ]
        significance_info = [
            {
                "variant_a": "control",
                "variant_b": "experiment",
                "is_significant": True,
            }
        ]

        markpoints = ABTestVisualization._generate_significance_markpoints(
            variant_data, significance_info
        )

        assert len(markpoints) == 1
        assert markpoints[0]["name"] == "显著"
        assert markpoints[0]["value"] == "*"
        assert markpoints[0]["coord"][0] == 1

    def test_generate_significance_markpoints_not_significant(self):
        """测试生成显著性标记点（不显著）"""
        variant_data = [
            {"variant_id": "control", "mean": 50.0},
            {"variant_id": "experiment", "mean": 52.0},
        ]
        significance_info = [
            {
                "variant_a": "control",
                "variant_b": "experiment",
                "is_significant": False,
            }
        ]

        markpoints = ABTestVisualization._generate_significance_markpoints(
            variant_data, significance_info
        )

        assert len(markpoints) == 0

    def test_significance_mark_in_metric_comparison(self):
        """测试指标对比图中的显著性标记"""
        self._generate_test_data(significant=True)
        chart = self.visualization.get_metric_comparison_chart(
            self.test_id, "score"
        )

        info = chart["statistical_info"]
        for st in info["significance_tests"]:
            if st["is_significant"]:
                assert st["significance_mark"] == "*"
            else:
                assert st["significance_mark"] == ""

    def test_significance_mark_in_json_report(self):
        """测试JSON报表中的显著性标记"""
        self._generate_test_data(significant=True)
        report = self.visualization.export_json_report(self.test_id)

        for metric_name, tests in report["statistical_tests"].items():
            for test in tests:
                if test["is_statistically_significant"]:
                    assert test["significance_mark"] == "*"
                else:
                    assert test["significance_mark"] == ""


class TestSingleton(TestABTestVisualization):
    """单例模式测试类"""

    def test_get_ab_test_visualization_singleton(self):
        """测试单例模式获取A/B测试可视化"""
        from visualization import get_ab_test_visualization

        viz1 = get_ab_test_visualization()
        viz2 = get_ab_test_visualization()
        assert viz1 is viz2
