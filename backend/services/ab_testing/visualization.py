"""
A/B测试结果可视化模块

提供各种图表数据生成功能，包括：
- 总览图表
- 指标对比图（柱状图）
- 趋势图（折线图）
- 置信区间图
- 分布图
- 转化漏斗图
- 报表导出（CSV、JSON）
"""

import csv
import io
import json
import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

try:
    from .analytics import ABTestAnalytics, StatisticalTestResult, get_ab_test_analytics
except ImportError:
    from analytics import ABTestAnalytics, StatisticalTestResult, get_ab_test_analytics


class ABTestVisualization:
    """
    A/B测试可视化类

    生成各种图表数据，兼容ECharts、Chart.js等前端图表库。
    """

    COLORS = [
        "#5470c6",
        "#91cc75",
        "#fac858",
        "#ee6666",
        "#73c0de",
        "#3ba272",
        "#fc8452",
        "#9a60b4",
        "#ea7ccc",
    ]

    def __init__(self, analytics: Optional[ABTestAnalytics] = None):
        """
        初始化可视化类

        Args:
            analytics: A/B测试分析器实例
        """
        self._analytics = analytics or get_ab_test_analytics()

    @property
    def analytics(self) -> ABTestAnalytics:
        """获取分析器实例"""
        return self._analytics

    def get_overview_chart(self, test_id: str) -> Dict[str, Any]:
        """
        生成总览图表数据

        Args:
            test_id: 测试ID

        Returns:
            总览图表数据（ECharts兼容格式）
        """
        comparison = self._analytics.compare_variants(test_id)
        variant_ids = self._analytics.store.get_variant_ids(test_id)

        metric_names = sorted(comparison.metrics.keys()) if comparison.metrics else []

        series_data = []
        for idx, variant_id in enumerate(variant_ids):
            variant_metrics = self._analytics.get_variant_metrics(test_id, variant_id)
            data = []
            for metric_name in metric_names:
                if metric_name in variant_metrics:
                    data.append(round(variant_metrics[metric_name].mean, 4))
                else:
                    data.append(0)
            series_data.append({
                "name": variant_id,
                "type": "bar",
                "data": data,
                "itemStyle": {"color": self.COLORS[idx % len(self.COLORS)]},
            })

        significance_marks = []
        for metric_idx, metric_name in enumerate(metric_names):
            test_results = comparison.metrics.get(metric_name, [])
            for tr in test_results:
                if tr.is_statistically_significant:
                    significance_marks.append({
                        "metric": metric_name,
                        "metric_index": metric_idx,
                        "variant_a": tr.variant_a_id,
                        "variant_b": tr.variant_b_id,
                        "significant": True,
                        "p_value": round(tr.p_value, 6),
                    })

        return {
            "title": {
                "text": "A/B测试总览",
                "subtext": f"测试ID: {test_id}",
                "left": "center",
            },
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {"type": "shadow"},
            },
            "legend": {
                "data": variant_ids,
                "bottom": 0,
            },
            "grid": {
                "left": "3%",
                "right": "4%",
                "bottom": "15%",
                "containLabel": True,
            },
            "xAxis": {
                "type": "category",
                "data": metric_names,
                "axisLabel": {"rotate": 30},
            },
            "yAxis": {
                "type": "value",
                "name": "均值",
            },
            "series": series_data,
            "summary": {
                "test_id": test_id,
                "overall_winner": comparison.overall_winner,
                "is_conclusive": comparison.is_conclusive,
                "total_variants": len(variant_ids),
                "total_metrics": len(metric_names),
                "significant_metrics_count": len(significance_marks),
                "significance_marks": significance_marks,
                "warnings": comparison.sample_size_warnings,
                "generated_at": time.time(),
            },
        }

    def get_metric_comparison_chart(
        self, test_id: str, metric_name: str
    ) -> Dict[str, Any]:
        """
        生成指标对比图（柱状图）

        Args:
            test_id: 测试ID
            metric_name: 指标名称

        Returns:
            指标对比图表数据（ECharts兼容格式）
        """
        variant_ids = self._analytics.store.get_variant_ids(test_id)
        comparison = self._analytics.compare_variants(test_id)

        variant_data = []
        for idx, variant_id in enumerate(variant_ids):
            variant_metrics = self._analytics.get_variant_metrics(test_id, variant_id)
            stats = variant_metrics.get(metric_name)
            if stats:
                variant_data.append({
                    "variant_id": variant_id,
                    "mean": round(stats.mean, 4),
                    "std_dev": round(stats.std_dev, 4),
                    "std_error": round(stats.std_error, 4),
                    "sample_size": stats.sample_size,
                    "confidence_interval": [
                        round(stats.confidence_interval[0], 4),
                        round(stats.confidence_interval[1], 4),
                    ],
                    "color": self.COLORS[idx % len(self.COLORS)],
                })

        test_results = comparison.metrics.get(metric_name, [])
        significance_info = []
        for tr in test_results:
            significance_info.append({
                "variant_a": tr.variant_a_id,
                "variant_b": tr.variant_b_id,
                "mean_diff": round(tr.mean_diff, 4),
                "relative_change": round(tr.relative_change, 2),
                "p_value": round(tr.p_value, 6),
                "is_significant": tr.is_statistically_significant,
                "cohens_d": round(tr.cohens_d, 4),
                "winner": tr.winner,
                "significance_mark": "*" if tr.is_statistically_significant else "",
            })

        bar_data = [v["mean"] for v in variant_data]
        error_data = [
            [v["mean"] - v["confidence_interval"][0], v["confidence_interval"][1] - v["mean"]]
            for v in variant_data
        ]

        return {
            "title": {
                "text": f"{metric_name} - 指标对比",
                "subtext": "误差棒表示95%置信区间",
                "left": "center",
            },
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {"type": "shadow"},
                "formatter": self._metric_comparison_tooltip_formatter,
            },
            "legend": {
                "data": ["均值", "置信区间"],
                "bottom": 0,
            },
            "grid": {
                "left": "3%",
                "right": "4%",
                "bottom": "15%",
                "containLabel": True,
            },
            "xAxis": {
                "type": "category",
                "data": [v["variant_id"] for v in variant_data],
            },
            "yAxis": {
                "type": "value",
                "name": metric_name,
            },
            "series": [
                {
                    "name": "均值",
                    "type": "bar",
                    "data": bar_data,
                    "itemStyle": {
                        "color": {
                            "type": "linear",
                            "x": 0, "y": 0, "x2": 0, "y2": 1,
                            "colorStops": [
                                {"offset": 0, "color": "#5470c6"},
                                {"offset": 1, "color": "#91c7fd"},
                            ],
                        },
                    },
                    "markPoint": {
                        "data": self._generate_significance_markpoints(variant_data, significance_info),
                    },
                },
                {
                    "name": "置信区间",
                    "type": "custom",
                    "data": error_data,
                    "renderItem": "errorBar",
                },
            ],
            "statistical_info": {
                "variant_data": variant_data,
                "significance_tests": significance_info,
                "metric_name": metric_name,
                "test_id": test_id,
            },
        }

    def get_trend_chart(
        self, test_id: str, metric_name: str, days: int = 7
    ) -> Dict[str, Any]:
        """
        生成趋势图（折线图）

        Args:
            test_id: 测试ID
            metric_name: 指标名称
            days: 天数，默认7天

        Returns:
            趋势图表数据（ECharts兼容格式）
        """
        variant_ids = self._analytics.store.get_variant_ids(test_id)
        now = time.time()
        day_seconds = 24 * 60 * 60
        start_time = now - days * day_seconds

        series_list = []
        for idx, variant_id in enumerate(variant_ids):
            data_points = self._analytics.store.get_by_metric(
                test_id, variant_id, metric_name
            )

            daily_data: Dict[str, List[float]] = defaultdict(list)
            for dp in data_points:
                if dp.timestamp >= start_time:
                    day_str = time.strftime(
                        "%Y-%m-%d", time.localtime(dp.timestamp)
                    )
                    daily_data[day_str].append(dp.value)

            date_list = []
            current = start_time
            while current <= now:
                date_list.append(time.strftime("%Y-%m-%d", time.localtime(current)))
                current += day_seconds

            mean_values = []
            for date_str in date_list:
                values = daily_data.get(date_str, [])
                if values:
                    mean_values.append(round(sum(values) / len(values), 4))
                else:
                    mean_values.append(None)

            series_list.append({
                "name": variant_id,
                "type": "line",
                "data": mean_values,
                "smooth": True,
                "itemStyle": {"color": self.COLORS[idx % len(self.COLORS)]},
                "areaStyle": {
                    "opacity": 0.1,
                    "color": self.COLORS[idx % len(self.COLORS)],
                },
            })

        return {
            "title": {
                "text": f"{metric_name} - 趋势图",
                "subtext": f"最近{days}天",
                "left": "center",
            },
            "tooltip": {
                "trigger": "axis",
            },
            "legend": {
                "data": variant_ids,
                "bottom": 0,
            },
            "grid": {
                "left": "3%",
                "right": "4%",
                "bottom": "15%",
                "containLabel": True,
            },
            "xAxis": {
                "type": "category",
                "boundaryGap": False,
                "data": date_list,
                "axisLabel": {"rotate": 45},
            },
            "yAxis": {
                "type": "value",
                "name": metric_name,
            },
            "series": series_list,
            "trend_info": {
                "test_id": test_id,
                "metric_name": metric_name,
                "days": days,
                "date_range": [date_list[0], date_list[-1]] if date_list else [],
            },
        }

    def get_confidence_interval_chart(
        self, test_id: str, metric_name: str
    ) -> Dict[str, Any]:
        """
        生成置信区间图

        Args:
            test_id: 测试ID
            metric_name: 指标名称

        Returns:
            置信区间图表数据（ECharts兼容格式）
        """
        variant_ids = self._analytics.store.get_variant_ids(test_id)
        comparison = self._analytics.compare_variants(test_id)

        categories = []
        ci_data = []
        mean_data = []
        color_data = []

        for idx, variant_id in enumerate(variant_ids):
            variant_metrics = self._analytics.get_variant_metrics(test_id, variant_id)
            stats = variant_metrics.get(metric_name)
            if stats:
                categories.append(variant_id)
                ci_data.append([
                    round(stats.confidence_interval[0], 4),
                    round(stats.confidence_interval[1], 4),
                ])
                mean_data.append(round(stats.mean, 4))
                color_data.append(self.COLORS[idx % len(self.COLORS)])

        test_results = comparison.metrics.get(metric_name, [])
        diff_ci_data = []
        for tr in test_results:
            diff_ci_data.append({
                "comparison": f"{tr.variant_b_id} - {tr.variant_a_id}",
                "mean_diff": round(tr.mean_diff, 4),
                "ci_lower": round(tr.confidence_interval_diff[0], 4),
                "ci_upper": round(tr.confidence_interval_diff[1], 4),
                "p_value": round(tr.p_value, 6),
                "is_significant": tr.is_statistically_significant,
                "includes_zero": tr.confidence_interval_diff[0] <= 0 <= tr.confidence_interval_diff[1],
            })

        return {
            "title": {
                "text": f"{metric_name} - 置信区间图",
                "subtext": "95%置信区间",
                "left": "center",
            },
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {"type": "shadow"},
            },
            "legend": {
                "data": ["均值", "置信区间"],
                "bottom": 0,
            },
            "grid": {
                "left": "3%",
                "right": "4%",
                "bottom": "15%",
                "containLabel": True,
            },
            "xAxis": {
                "type": "category",
                "data": categories,
            },
            "yAxis": {
                "type": "value",
                "name": metric_name,
            },
            "series": [
                {
                    "name": "置信区间",
                    "type": "custom",
                    "data": ci_data,
                    "renderItem": "errorBar",
                    "itemStyle": {"color": "#ee6666"},
                },
                {
                    "name": "均值",
                    "type": "scatter",
                    "data": mean_data,
                    "symbolSize": 15,
                    "itemStyle": {"color": "#5470c6"},
                },
            ],
            "confidence_interval_info": {
                "variant_cis": [
                    {
                        "variant_id": cat,
                        "mean": mean,
                        "ci_lower": ci[0],
                        "ci_upper": ci[1],
                        "ci_width": round(ci[1] - ci[0], 4),
                    }
                    for cat, mean, ci in zip(categories, mean_data, ci_data)
                ],
                "difference_cis": diff_ci_data,
                "metric_name": metric_name,
                "test_id": test_id,
            },
        }

    def get_distribution_chart(
        self, test_id: str, metric_name: str, bins: int = 20
    ) -> Dict[str, Any]:
        """
        生成分布图（直方图）

        Args:
            test_id: 测试ID
            metric_name: 指标名称
            bins: 分箱数，默认20

        Returns:
            分布图表数据（ECharts兼容格式）
        """
        variant_ids = self._analytics.store.get_variant_ids(test_id)

        all_values = []
        variant_values = {}
        for variant_id in variant_ids:
            data_points = self._analytics.store.get_by_metric(
                test_id, variant_id, metric_name
            )
            values = [dp.value for dp in data_points]
            variant_values[variant_id] = values
            all_values.extend(values)

        if not all_values:
            return {
                "title": {"text": f"{metric_name} - 分布图", "left": "center"},
                "xAxis": {"type": "value"},
                "yAxis": {"type": "value"},
                "series": [],
                "distribution_info": {
                    "test_id": test_id,
                    "metric_name": metric_name,
                    "bins": bins,
                    "variant_distributions": [],
                },
            }

        min_val = min(all_values)
        max_val = max(all_values)
        bin_width = (max_val - min_val) / bins if max_val > min_val else 1.0

        series_list = []
        variant_distributions = []
        for idx, variant_id in enumerate(variant_ids):
            values = variant_values.get(variant_id, [])
            hist_data = [0] * bins
            for v in values:
                bin_idx = int((v - min_val) / bin_width)
                bin_idx = min(bin_idx, bins - 1)
                bin_idx = max(bin_idx, 0)
                hist_data[bin_idx] += 1

            bin_centers = [
                round(min_val + (i + 0.5) * bin_width, 4) for i in range(bins)
            ]

            series_list.append({
                "name": variant_id,
                "type": "bar",
                "data": [
                    [bin_centers[i], hist_data[i]] for i in range(bins)
                ],
                "barWidth": f"{90 / len(variant_ids)}%",
                "itemStyle": {
                    "color": self.COLORS[idx % len(self.COLORS)],
                    "opacity": 0.6,
                },
            })

            n = len(values)
            mean = sum(values) / n if n > 0 else 0
            variance = sum((x - mean) ** 2 for x in values) / (n - 1) if n > 1 else 0
            std_dev = math.sqrt(variance)

            variant_distributions.append({
                "variant_id": variant_id,
                "sample_size": n,
                "mean": round(mean, 4),
                "std_dev": round(std_dev, 4),
                "min": round(min(values), 4) if values else 0,
                "max": round(max(values), 4) if values else 0,
                "median": round(self._median(values), 4) if values else 0,
            })

        return {
            "title": {
                "text": f"{metric_name} - 分布图",
                "subtext": f"分箱数: {bins}",
                "left": "center",
            },
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {"type": "shadow"},
            },
            "legend": {
                "data": variant_ids,
                "bottom": 0,
            },
            "grid": {
                "left": "3%",
                "right": "4%",
                "bottom": "15%",
                "containLabel": True,
            },
            "xAxis": {
                "type": "value",
                "name": metric_name,
            },
            "yAxis": {
                "type": "value",
                "name": "频数",
            },
            "series": series_list,
            "distribution_info": {
                "test_id": test_id,
                "metric_name": metric_name,
                "bins": bins,
                "bin_width": round(bin_width, 4),
                "value_range": [round(min_val, 4), round(max_val, 4)],
                "variant_distributions": variant_distributions,
            },
        }

    def get_conversion_funnel_chart(self, test_id: str) -> Dict[str, Any]:
        """
        生成转化漏斗图

        Args:
            test_id: 测试ID

        Returns:
            漏斗图表数据（ECharts兼容格式）
        """
        variant_ids = self._analytics.store.get_variant_ids(test_id)
        comparison = self._analytics.compare_variants(test_id)

        metric_names = sorted(comparison.metrics.keys()) if comparison.metrics else []

        if not metric_names:
            return {
                "title": {"text": "转化漏斗图", "left": "center"},
                "series": [],
                "funnel_info": {"test_id": test_id, "variants": []},
            }

        funnel_data_per_variant = {}
        for variant_id in variant_ids:
            variant_metrics = self._analytics.get_variant_metrics(test_id, variant_id)
            funnel_data = []
            for metric_name in metric_names:
                stats = variant_metrics.get(metric_name)
                if stats:
                    funnel_data.append({
                        "name": metric_name,
                        "value": round(stats.mean, 4),
                        "sample_size": stats.sample_size,
                    })
            funnel_data_per_variant[variant_id] = funnel_data

        series_list = []
        for idx, variant_id in enumerate(variant_ids):
            series_list.append({
                "name": variant_id,
                "type": "funnel",
                "left": f"{idx * (100 / len(variant_ids))}%",
                "width": f"{80 / len(variant_ids)}%",
                "min": 0,
                "max": max(
                    (d["value"] for d in funnel_data_per_variant.get(variant_id, [])),
                    default=100,
                ),
                "gap": 2,
                "label": {
                    "show": True,
                    "position": "inside",
                },
                "itemStyle": {
                    "borderColor": "#fff",
                    "borderWidth": 1,
                    "color": self.COLORS[idx % len(self.COLORS)],
                },
                "emphasis": {
                    "label": {
                        "fontSize": 16,
                    },
                },
                "data": funnel_data_per_variant.get(variant_id, []),
            })

        return {
            "title": {
                "text": "转化漏斗图",
                "subtext": f"测试ID: {test_id}",
                "left": "center",
            },
            "tooltip": {
                "trigger": "item",
                "formatter": "{a} <br/>{b} : {c}",
            },
            "legend": {
                "data": metric_names,
                "bottom": 0,
            },
            "series": series_list,
            "funnel_info": {
                "test_id": test_id,
                "variants": [
                    {
                        "variant_id": vid,
                        "funnel_steps": funnel_data_per_variant.get(vid, []),
                    }
                    for vid in variant_ids
                ],
            },
        }

    def export_csv(self, test_id: str) -> str:
        """
        导出CSV格式数据

        Args:
            test_id: 测试ID

        Returns:
            CSV格式字符串
        """
        variant_ids = self._analytics.store.get_variant_ids(test_id)

        output = io.StringIO()
        writer = csv.writer(output)

        writer.writerow([
            "test_id", "variant_id", "metric_name", "sample_size",
            "mean", "std_dev", "std_error", "ci_lower", "ci_upper",
            "min_value", "max_value",
        ])

        for variant_id in variant_ids:
            variant_metrics = self._analytics.get_variant_metrics(test_id, variant_id)
            for metric_name, stats in sorted(variant_metrics.items()):
                writer.writerow([
                    test_id,
                    variant_id,
                    metric_name,
                    stats.sample_size,
                    round(stats.mean, 6),
                    round(stats.std_dev, 6),
                    round(stats.std_error, 6),
                    round(stats.confidence_interval[0], 6),
                    round(stats.confidence_interval[1], 6),
                    round(stats.min_value, 6),
                    round(stats.max_value, 6),
                ])

        writer.writerow([])
        writer.writerow([
            "=== Statistical Test Results ===",
        ])
        writer.writerow([
            "metric_name", "variant_a", "variant_b",
            "mean_a", "mean_b", "mean_diff", "relative_change_pct",
            "p_value", "t_statistic", "cohens_d",
            "is_statistically_significant", "is_practically_significant",
            "ci_diff_lower", "ci_diff_upper", "winner",
        ])

        comparison = self._analytics.compare_variants(test_id)
        for metric_name, test_results in sorted(comparison.metrics.items()):
            for tr in test_results:
                writer.writerow([
                    metric_name,
                    tr.variant_a_id,
                    tr.variant_b_id,
                    round(tr.mean_a, 6),
                    round(tr.mean_b, 6),
                    round(tr.mean_diff, 6),
                    round(tr.relative_change, 4),
                    round(tr.p_value, 10),
                    round(tr.t_statistic, 6),
                    round(tr.cohens_d, 6),
                    tr.is_statistically_significant,
                    tr.is_practically_significant,
                    round(tr.confidence_interval_diff[0], 6),
                    round(tr.confidence_interval_diff[1], 6),
                    tr.winner or "",
                ])

        return output.getvalue()

    def export_json_report(self, test_id: str) -> Dict[str, Any]:
        """
        导出JSON格式报表

        Args:
            test_id: 测试ID

        Returns:
            JSON格式报表字典
        """
        comparison = self._analytics.compare_variants(test_id)
        variant_ids = self._analytics.store.get_variant_ids(test_id)

        variants_detail = {}
        for variant_id in variant_ids:
            variant_metrics = self._analytics.get_variant_metrics(test_id, variant_id)
            variants_detail[variant_id] = {
                "metrics": {
                    metric_name: {
                        "sample_size": stats.sample_size,
                        "mean": round(stats.mean, 6),
                        "std_dev": round(stats.std_dev, 6),
                        "std_error": round(stats.std_error, 6),
                        "confidence_interval": [
                            round(stats.confidence_interval[0], 6),
                            round(stats.confidence_interval[1], 6),
                        ],
                        "min_value": round(stats.min_value, 6),
                        "max_value": round(stats.max_value, 6),
                    }
                    for metric_name, stats in sorted(variant_metrics.items())
                },
            }

        statistical_tests = {}
        for metric_name, test_results in sorted(comparison.metrics.items()):
            statistical_tests[metric_name] = [
                {
                    "variant_a": tr.variant_a_id,
                    "variant_b": tr.variant_b_id,
                    "mean_a": round(tr.mean_a, 6),
                    "mean_b": round(tr.mean_b, 6),
                    "mean_diff": round(tr.mean_diff, 6),
                    "relative_change_percent": round(tr.relative_change, 4),
                    "t_statistic": round(tr.t_statistic, 6),
                    "p_value": round(tr.p_value, 10),
                    "degrees_of_freedom": round(tr.degrees_of_freedom, 4),
                    "cohens_d": round(tr.cohens_d, 6),
                    "is_statistically_significant": tr.is_statistically_significant,
                    "is_practically_significant": tr.is_practically_significant,
                    "confidence_level": tr.confidence_level,
                    "confidence_interval_diff": [
                        round(tr.confidence_interval_diff[0], 6),
                        round(tr.confidence_interval_diff[1], 6),
                    ],
                    "winner": tr.winner,
                    "warnings": tr.warnings,
                    "significance_mark": "*" if tr.is_statistically_significant else "",
                    "effect_size_interpretation": self._interpret_cohens_d(tr.cohens_d),
                }
                for tr in test_results
            ]

        return {
            "report_version": "1.0",
            "generated_at": time.time(),
            "test_id": test_id,
            "summary": {
                "overall_winner": comparison.overall_winner,
                "is_conclusive": comparison.is_conclusive,
                "total_variants": len(variant_ids),
                "total_metrics": len(comparison.metrics),
                "sample_size_warnings": comparison.sample_size_warnings,
            },
            "variants": variants_detail,
            "statistical_tests": statistical_tests,
        }

    @staticmethod
    def _median(values: List[float]) -> float:
        """计算中位数"""
        sorted_vals = sorted(values)
        n = len(sorted_vals)
        if n == 0:
            return 0.0
        if n % 2 == 0:
            return (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2
        return sorted_vals[n // 2]

    @staticmethod
    def _interpret_cohens_d(d: float) -> str:
        """解释Cohen's d效应量"""
        abs_d = abs(d)
        if abs_d < 0.2:
            return "微小效应"
        elif abs_d < 0.5:
            return "小效应"
        elif abs_d < 0.8:
            return "中等效应"
        else:
            return "大效应"

    @staticmethod
    def _metric_comparison_tooltip_formatter(params: List[Any]) -> str:
        """指标对比图tooltip格式化"""
        if not params:
            return ""
        variant = params[0]["name"]
        lines = [f"<strong>{variant}</strong>"]
        for p in params:
            if p["seriesName"] == "均值":
                lines.append(f"均值: {p['value']}")
        return "<br/>".join(lines)

    @staticmethod
    def _generate_significance_markpoints(
        variant_data: List[Dict[str, Any]],
        significance_info: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """生成显著性标记点"""
        markpoints = []
        for info in significance_info:
            if info["is_significant"]:
                variant_b_idx = None
                for idx, v in enumerate(variant_data):
                    if v["variant_id"] == info["variant_b"]:
                        variant_b_idx = idx
                        break
                if variant_b_idx is not None:
                    markpoints.append({
                        "name": "显著",
                        "coord": [variant_b_idx, variant_data[variant_b_idx]["mean"]],
                        "value": "*",
                        "symbol": "pin",
                        "symbolSize": 30,
                        "itemStyle": {"color": "#ee6666"},
                        "label": {
                            "show": True,
                            "formatter": "*",
                            "color": "#fff",
                            "fontWeight": "bold",
                        },
                    })
        return markpoints


_visualization_instance: Optional[ABTestVisualization] = None


def get_ab_test_visualization() -> ABTestVisualization:
    """
    获取A/B测试可视化单例

    Returns:
        ABTestVisualization实例
    """
    global _visualization_instance
    if _visualization_instance is None:
        _visualization_instance = ABTestVisualization()
    return _visualization_instance
