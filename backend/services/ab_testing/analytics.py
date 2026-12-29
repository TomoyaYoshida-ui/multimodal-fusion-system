"""
A/B测试效果对比分析模块

提供统计分析功能，包括：
- 指标数据收集
- 均值、标准差、标准误计算
- t检验（独立样本t检验）
- 置信区间计算
- 效应量计算（Cohen's d）
- 统计显著性判断
- 胜出变体判定
"""

import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class MetricDataPoint:
    """单个指标数据点"""
    value: float
    timestamp: float
    variant_id: str
    test_id: str
    metric_name: str
    id: str = field(default_factory=lambda: str(uuid.uuid4()))


@dataclass
class VariantMetricStats:
    """变体指标统计结果"""
    test_id: str
    variant_id: str
    metric_name: str
    sample_size: int
    mean: float
    std_dev: float
    std_error: float
    confidence_interval: Tuple[float, float]
    min_value: float
    max_value: float


@dataclass
class StatisticalTestResult:
    """统计检验结果"""
    metric_name: str
    variant_a_id: str
    variant_b_id: str
    mean_a: float
    mean_b: float
    mean_diff: float
    relative_change: float
    std_dev_a: float
    std_dev_b: float
    sample_size_a: int
    sample_size_b: int
    t_statistic: float
    p_value: float
    degrees_of_freedom: float
    cohens_d: float
    is_statistically_significant: bool
    is_practically_significant: bool
    confidence_level: float
    confidence_interval_diff: Tuple[float, float]
    winner: Optional[str]
    warnings: List[str]


@dataclass
class ABTestComparisonResult:
    """A/B测试对比结果"""
    test_id: str
    metrics: Dict[str, List[StatisticalTestResult]]
    overall_winner: Optional[str]
    is_conclusive: bool
    sample_size_warnings: List[str]
    generated_at: float


class InMemoryMetricStore:
    """
    内存指标数据存储

    用于存储和查询指标数据点，支持按测试ID、变体ID、指标名称查询。
    生产环境可替换为数据库实现。
    """

    def __init__(self):
        self._data_points: List[MetricDataPoint] = []
        self._by_test: Dict[str, List[str]] = {}
        self._by_variant: Dict[str, List[str]] = {}
        self._by_metric: Dict[str, List[str]] = {}
        self._index: Dict[str, MetricDataPoint] = {}

    def add(self, data_point: MetricDataPoint) -> None:
        """
        添加数据点

        Args:
            data_point: 指标数据点
        """
        self._data_points.append(data_point)
        self._index[data_point.id] = data_point

        test_key = data_point.test_id
        if test_key not in self._by_test:
            self._by_test[test_key] = []
        self._by_test[test_key].append(data_point.id)

        variant_key = f"{data_point.test_id}:{data_point.variant_id}"
        if variant_key not in self._by_variant:
            self._by_variant[variant_key] = []
        self._by_variant[variant_key].append(data_point.id)

        metric_key = f"{data_point.test_id}:{data_point.variant_id}:{data_point.metric_name}"
        if metric_key not in self._by_metric:
            self._by_metric[metric_key] = []
        self._by_metric[metric_key].append(data_point.id)

    def get_by_test(self, test_id: str) -> List[MetricDataPoint]:
        """
        获取测试的所有数据点

        Args:
            test_id: 测试ID

        Returns:
            数据点列表
        """
        ids = self._by_test.get(test_id, [])
        return [self._index[id] for id in ids]

    def get_by_variant(self, test_id: str, variant_id: str) -> List[MetricDataPoint]:
        """
        获取变体的所有数据点

        Args:
            test_id: 测试ID
            variant_id: 变体ID

        Returns:
            数据点列表
        """
        key = f"{test_id}:{variant_id}"
        ids = self._by_variant.get(key, [])
        return [self._index[id] for id in ids]

    def get_by_metric(
        self, test_id: str, variant_id: str, metric_name: str
    ) -> List[MetricDataPoint]:
        """
        获取变体指定指标的所有数据点

        Args:
            test_id: 测试ID
            variant_id: 变体ID
            metric_name: 指标名称

        Returns:
            数据点列表
        """
        key = f"{test_id}:{variant_id}:{metric_name}"
        ids = self._by_metric.get(key, [])
        return [self._index[id] for id in ids]

    def get_variant_ids(self, test_id: str) -> List[str]:
        """
        获取测试中的所有变体ID

        Args:
            test_id: 测试ID

        Returns:
            变体ID列表（按ID排序）
        """
        variant_ids = set()
        for dp in self.get_by_test(test_id):
            variant_ids.add(dp.variant_id)
        return sorted(list(variant_ids))

    def get_metric_names(self, test_id: str, variant_id: str) -> List[str]:
        """
        获取变体的所有指标名称

        Args:
            test_id: 测试ID
            variant_id: 变体ID

        Returns:
            指标名称列表（按名称排序）
        """
        metric_names = set()
        for dp in self.get_by_variant(test_id, variant_id):
            metric_names.add(dp.metric_name)
        return sorted(list(metric_names))

    def clear(self, test_id: Optional[str] = None) -> None:
        """
        清除数据

        Args:
            test_id: 如果指定，只清除该测试的数据；否则清除全部
        """
        if test_id is None:
            self._data_points.clear()
            self._by_test.clear()
            self._by_variant.clear()
            self._by_metric.clear()
            self._index.clear()
        else:
            ids_to_remove = set(self._by_test.get(test_id, []))
            self._data_points = [
                dp for dp in self._data_points if dp.id not in ids_to_remove
            ]
            for id in ids_to_remove:
                self._index.pop(id, None)
            self._by_test.pop(test_id, None)
            self._by_variant = {
                k: v
                for k, v in self._by_variant.items()
                if not k.startswith(f"{test_id}:")
            }
            self._by_metric = {
                k: v
                for k, v in self._by_metric.items()
                if not k.startswith(f"{test_id}:")
            }

    def size(self) -> int:
        """获取数据点总数"""
        return len(self._data_points)


class ABTestAnalytics:
    """
    A/B测试统计分析类

    提供完整的A/B测试统计分析功能，包括：
    - 指标数据收集
    - 描述性统计计算
    - 假设检验（t检验）
    - 置信区间计算
    - 效应量计算
    - 结果判定
    """

    MIN_SAMPLE_SIZE = 30
    SIGNIFICANCE_LEVEL = 0.05
    PRACTICAL_SIGNIFICANCE_THRESHOLD = 0.2

    def __init__(self, store: Optional[InMemoryMetricStore] = None):
        """
        初始化分析器

        Args:
            store: 指标数据存储，不传则使用内存存储
        """
        self._store = store or InMemoryMetricStore()

    @property
    def store(self) -> InMemoryMetricStore:
        """获取数据存储"""
        return self._store

    def collect_metric(
        self, test_id: str, variant_id: str, metric_name: str, value: float
    ) -> MetricDataPoint:
        """
        收集指标数据

        Args:
            test_id: 测试ID
            variant_id: 变体ID
            metric_name: 指标名称
            value: 指标值

        Returns:
            创建的数据点
        """
        data_point = MetricDataPoint(
            value=float(value),
            timestamp=time.time(),
            variant_id=variant_id,
            test_id=test_id,
            metric_name=metric_name,
        )
        self._store.add(data_point)
        return data_point

    def get_variant_metrics(
        self, test_id: str, variant_id: str
    ) -> Dict[str, VariantMetricStats]:
        """
        获取变体的指标统计

        Args:
            test_id: 测试ID
            variant_id: 变体ID

        Returns:
            各指标的统计结果字典
        """
        metric_names = self._store.get_metric_names(test_id, variant_id)
        results = {}

        for metric_name in metric_names:
            data_points = self._store.get_by_metric(test_id, variant_id, metric_name)
            values = [dp.value for dp in data_points]

            if not values:
                continue

            stats = self._calculate_stats(
                test_id=test_id,
                variant_id=variant_id,
                metric_name=metric_name,
                values=values,
            )
            results[metric_name] = stats

        return results

    def compare_variants(self, test_id: str) -> ABTestComparisonResult:
        """
        对比所有变体的效果

        Args:
            test_id: 测试ID

        Returns:
            对比分析结果
        """
        variant_ids = self._store.get_variant_ids(test_id)

        if len(variant_ids) < 2:
            return ABTestComparisonResult(
                test_id=test_id,
                metrics={},
                overall_winner=None,
                is_conclusive=False,
                sample_size_warnings=["至少需要2个变体才能进行对比分析"],
                generated_at=time.time(),
            )

        metric_names = set()
        for variant_id in variant_ids:
            for mn in self._store.get_metric_names(test_id, variant_id):
                metric_names.add(mn)

        all_test_results: Dict[str, List[StatisticalTestResult]] = {}
        all_warnings: List[str] = []
        winner_counts: Dict[str, int] = {vid: 0 for vid in variant_ids}
        total_metrics_with_winner = 0

        control_variant = variant_ids[0]
        experiment_variants = variant_ids[1:]

        for metric_name in sorted(metric_names):
            metric_results = []

            control_data = self._store.get_by_metric(
                test_id, control_variant, metric_name
            )
            control_values = [dp.value for dp in control_data]

            if len(control_values) < self.MIN_SAMPLE_SIZE:
                all_warnings.append(
                    f"指标 {metric_name}: 对照组样本量不足 "
                    f"({len(control_values)}/{self.MIN_SAMPLE_SIZE})"
                )

            for exp_variant in experiment_variants:
                exp_data = self._store.get_by_metric(
                    test_id, exp_variant, metric_name
                )
                exp_values = [dp.value for dp in exp_data]

                if len(exp_values) < self.MIN_SAMPLE_SIZE:
                    all_warnings.append(
                        f"指标 {metric_name}: 变体 {exp_variant} 样本量不足 "
                        f"({len(exp_values)}/{self.MIN_SAMPLE_SIZE})"
                    )

                test_result = self._compare_two_variants(
                    test_id=test_id,
                    variant_a_id=control_variant,
                    variant_b_id=exp_variant,
                    metric_name=metric_name,
                    values_a=control_values,
                    values_b=exp_values,
                )
                metric_results.append(test_result)

                if test_result.winner:
                    winner_counts[test_result.winner] += 1
                    total_metrics_with_winner += 1

            all_test_results[metric_name] = metric_results

        overall_winner = None
        if total_metrics_with_winner > 0:
            max_wins = max(winner_counts.values())
            if max_wins > 0:
                winners = [vid for vid, wins in winner_counts.items() if wins == max_wins]
                if len(winners) == 1:
                    overall_winner = winners[0]

        is_conclusive = (
            overall_winner is not None
            and total_metrics_with_winner == len(metric_names)
            and not any(
                "样本量不足" in w for w in all_warnings
            )
        )

        return ABTestComparisonResult(
            test_id=test_id,
            metrics=all_test_results,
            overall_winner=overall_winner,
            is_conclusive=is_conclusive,
            sample_size_warnings=all_warnings,
            generated_at=time.time(),
        )

    def calculate_statistical_significance(
        self,
        metric_a: List[float],
        metric_b: List[float],
    ) -> Tuple[float, float]:
        """
        计算统计显著性（p值）

        使用独立样本t检验（Welch's t-test，不假设方差齐性）。

        Args:
            metric_a: 组A的指标数据
            metric_b: 组B的指标数据

        Returns:
            (t统计量, p值) 元组
        """
        if len(metric_a) < 2 or len(metric_b) < 2:
            return (0.0, 1.0)

        mean_a = self._mean(metric_a)
        mean_b = self._mean(metric_b)
        var_a = self._variance(metric_a)
        var_b = self._variance(metric_b)
        n_a = len(metric_a)
        n_b = len(metric_b)

        se = math.sqrt(var_a / n_a + var_b / n_b)

        if se == 0:
            return (0.0, 1.0)

        t_stat = (mean_b - mean_a) / se

        df = self._welch_satterthwaite_df(var_a, var_b, n_a, n_b)
        p_value = self._two_tailed_p_value(t_stat, df)

        return (t_stat, p_value)

    def calculate_confidence_interval(
        self,
        data: List[float],
        confidence: float = 0.95,
    ) -> Tuple[float, float]:
        """
        计算置信区间

        Args:
            data: 数据列表
            confidence: 置信水平，默认0.95

        Returns:
            (下限, 上限) 元组
        """
        if len(data) < 2:
            if len(data) == 1:
                return (data[0], data[0])
            return (0.0, 0.0)

        mean = self._mean(data)
        se = self._standard_error(data)
        df = len(data) - 1

        t_critical = self._t_critical_value(confidence, df)
        margin = t_critical * se

        return (mean - margin, mean + margin)

    def calculate_cohens_d(self, group_a: List[float], group_b: List[float]) -> float:
        """
        计算Cohen's d效应量

        使用合并标准差（pooled standard deviation）。

        Args:
            group_a: 组A数据
            group_b: 组B数据

        Returns:
            Cohen's d值
        """
        if len(group_a) < 2 or len(group_b) < 2:
            return 0.0

        mean_a = self._mean(group_a)
        mean_b = self._mean(group_b)
        var_a = self._variance(group_a)
        var_b = self._variance(group_b)
        n_a = len(group_a)
        n_b = len(group_b)

        pooled_std = math.sqrt(
            ((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2)
        )

        if pooled_std == 0:
            return 0.0

        return (mean_b - mean_a) / pooled_std

    def _calculate_stats(
        self,
        test_id: str,
        variant_id: str,
        metric_name: str,
        values: List[float],
    ) -> VariantMetricStats:
        """
        计算描述性统计量

        Args:
            test_id: 测试ID
            variant_id: 变体ID
            metric_name: 指标名称
            values: 数据值列表

        Returns:
            统计结果
        """
        n = len(values)
        mean = self._mean(values)
        std_dev = self._std_dev(values)
        std_error = self._standard_error(values)
        ci = self.calculate_confidence_interval(values)
        min_val = min(values) if values else 0.0
        max_val = max(values) if values else 0.0

        return VariantMetricStats(
            test_id=test_id,
            variant_id=variant_id,
            metric_name=metric_name,
            sample_size=n,
            mean=mean,
            std_dev=std_dev,
            std_error=std_error,
            confidence_interval=ci,
            min_value=min_val,
            max_value=max_val,
        )

    def _compare_two_variants(
        self,
        test_id: str,
        variant_a_id: str,
        variant_b_id: str,
        metric_name: str,
        values_a: List[float],
        values_b: List[float],
    ) -> StatisticalTestResult:
        """
        对比两个变体

        Args:
            test_id: 测试ID
            variant_a_id: 变体A ID
            variant_b_id: 变体B ID
            metric_name: 指标名称
            values_a: 变体A数据
            values_b: 变体B数据

        Returns:
            统计检验结果
        """
        n_a = len(values_a)
        n_b = len(values_b)

        mean_a = self._mean(values_a) if values_a else 0.0
        mean_b = self._mean(values_b) if values_b else 0.0
        std_dev_a = self._std_dev(values_a) if len(values_a) >= 2 else 0.0
        std_dev_b = self._std_dev(values_b) if len(values_b) >= 2 else 0.0

        mean_diff = mean_b - mean_a
        relative_change = (mean_diff / mean_a * 100) if mean_a != 0 else 0.0

        t_stat, p_value = self.calculate_statistical_significance(values_a, values_b)

        df = self._welch_satterthwaite_df(
            self._variance(values_a) if len(values_a) >= 2 else 0.0,
            self._variance(values_b) if len(values_b) >= 2 else 0.0,
            n_a,
            n_b,
        )

        cohens_d = self.calculate_cohens_d(values_a, values_b)

        is_significant = p_value < self.SIGNIFICANCE_LEVEL
        is_practical = abs(cohens_d) >= self.PRACTICAL_SIGNIFICANCE_THRESHOLD

        ci_diff = self._diff_confidence_interval(values_a, values_b)

        warnings: List[str] = []
        if n_a < self.MIN_SAMPLE_SIZE:
            warnings.append(f"变体 {variant_a_id} 样本量不足 ({n_a}/{self.MIN_SAMPLE_SIZE})")
        if n_b < self.MIN_SAMPLE_SIZE:
            warnings.append(f"变体 {variant_b_id} 样本量不足 ({n_b}/{self.MIN_SAMPLE_SIZE})")

        winner = None
        if is_significant and is_practical:
            if mean_b > mean_a:
                winner = variant_b_id
            elif mean_a > mean_b:
                winner = variant_a_id

        return StatisticalTestResult(
            metric_name=metric_name,
            variant_a_id=variant_a_id,
            variant_b_id=variant_b_id,
            mean_a=mean_a,
            mean_b=mean_b,
            mean_diff=mean_diff,
            relative_change=relative_change,
            std_dev_a=std_dev_a,
            std_dev_b=std_dev_b,
            sample_size_a=n_a,
            sample_size_b=n_b,
            t_statistic=t_stat,
            p_value=p_value,
            degrees_of_freedom=df,
            cohens_d=cohens_d,
            is_statistically_significant=is_significant,
            is_practically_significant=is_practical,
            confidence_level=0.95,
            confidence_interval_diff=ci_diff,
            winner=winner,
            warnings=warnings,
        )

    @staticmethod
    def _mean(data: List[float]) -> float:
        """计算均值"""
        if not data:
            return 0.0
        return sum(data) / len(data)

    @staticmethod
    def _variance(data: List[float]) -> float:
        """计算样本方差"""
        if len(data) < 2:
            return 0.0
        mean = sum(data) / len(data)
        return sum((x - mean) ** 2 for x in data) / (len(data) - 1)

    @classmethod
    def _std_dev(cls, data: List[float]) -> float:
        """计算样本标准差"""
        return math.sqrt(cls._variance(data))

    @classmethod
    def _standard_error(cls, data: List[float]) -> float:
        """计算标准误"""
        if len(data) < 2:
            return 0.0
        return cls._std_dev(data) / math.sqrt(len(data))

    @staticmethod
    def _welch_satterthwaite_df(
        var_a: float, var_b: float, n_a: int, n_b: int
    ) -> float:
        """
        计算Welch-Satterthwaite自由度

        用于Welch's t-test的自由度校正。
        """
        if n_a < 2 or n_b < 2:
            return 1.0

        se_a_sq = var_a / n_a
        se_b_sq = var_b / n_b
        numerator = (se_a_sq + se_b_sq) ** 2

        denom_a = (se_a_sq ** 2) / (n_a - 1) if n_a > 1 else 0
        denom_b = (se_b_sq ** 2) / (n_b - 1) if n_b > 1 else 0
        denominator = denom_a + denom_b

        if denominator == 0:
            return 1.0

        return numerator / denominator

    @classmethod
    def _t_critical_value(cls, confidence: float, df: float) -> float:
        """
        计算t分布临界值

        使用近似方法计算，适用于大多数情况。
        """
        if df <= 0:
            return float("inf")

        alpha = 1 - confidence
        alpha_over_2 = alpha / 2

        return cls._inverse_t_distribution(1 - alpha_over_2, df)

    @staticmethod
    def _inverse_t_distribution(p: float, df: float) -> float:
        """
        计算t分布的逆函数（分位数）

        使用Abramowitz和Stegun的近似方法。
        """
        if p <= 0.0:
            return float("-inf")
        if p >= 1.0:
            return float("inf")
        if df <= 0:
            return float("nan")

        if p == 0.5:
            return 0.0

        if df == 1:
            return math.tan(math.pi * (p - 0.5))

        if df == 2:
            return math.sqrt(2 / (p * (2 - p)) - 2) * (1 if p > 0.5 else -1)

        z = _normal_ppf(p)

        if df > 30:
            return z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df * df)

        x = z
        for _ in range(10):
            t_val = x
            p_val = _t_cdf(t_val, df)
            pdf_val = _t_pdf(t_val, df)
            if pdf_val == 0:
                break
            x = x - (p_val - p) / pdf_val

        return x

    @classmethod
    def _two_tailed_p_value(cls, t_stat: float, df: float) -> float:
        """
        计算双侧p值

        Args:
            t_stat: t统计量
            df: 自由度

        Returns:
            p值
        """
        if df <= 0:
            return 1.0

        t_abs = abs(t_stat)
        p_one_tail = cls._t_cdf_one_tail(t_abs, df)
        return 2 * min(p_one_tail, 1 - p_one_tail)

    @staticmethod
    def _t_cdf_one_tail(t: float, df: float) -> float:
        """
        计算t分布的单侧累积概率 P(T <= t)

        使用正则化不完全Beta函数近似。
        """
        if t < 0:
            return 1 - _t_cdf_one_tail(-t, df)

        if df <= 0:
            return 0.5

        x = df / (df + t * t)
        half_df = df / 2.0

        if half_df - int(half_df) == 0 and half_df <= 10:
            return _t_cdf_integer_df(t, int(df))

        ibeta_val = _regularized_incomplete_beta(half_df, 0.5, x)
        return 1 - 0.5 * ibeta_val

    def _diff_confidence_interval(
        self, group_a: List[float], group_b: List[float], confidence: float = 0.95
    ) -> Tuple[float, float]:
        """
        计算均值差的置信区间

        Args:
            group_a: 组A数据
            group_b: 组B数据
            confidence: 置信水平

        Returns:
            (下限, 上限) 元组
        """
        if len(group_a) < 2 or len(group_b) < 2:
            mean_a = self._mean(group_a) if group_a else 0.0
            mean_b = self._mean(group_b) if group_b else 0.0
            diff = mean_b - mean_a
            return (diff, diff)

        mean_a = self._mean(group_a)
        mean_b = self._mean(group_b)
        var_a = self._variance(group_a)
        var_b = self._variance(group_b)
        n_a = len(group_a)
        n_b = len(group_b)

        se_diff = math.sqrt(var_a / n_a + var_b / n_b)
        df = self._welch_satterthwaite_df(var_a, var_b, n_a, n_b)
        t_crit = self._t_critical_value(confidence, df)
        margin = t_crit * se_diff

        diff = mean_b - mean_a
        return (diff - margin, diff + margin)


def _t_pdf(t: float, df: float) -> float:
    """t分布概率密度函数"""
    if df <= 0:
        return 0.0
    log_numerator = math.lgamma((df + 1) / 2)
    log_denominator = math.log(math.sqrt(df * math.pi)) + math.lgamma(df / 2)
    log_base = -(df + 1) / 2 * math.log(1 + (t * t) / df)
    return math.exp(log_numerator - log_denominator + log_base)


def _t_cdf(t: float, df: float) -> float:
    """t分布累积分布函数"""
    return _t_cdf_one_tail(t, df)


def _t_cdf_one_tail(t: float, df: float) -> float:
    """t分布单侧累积概率"""
    if t < 0:
        return 1 - _t_cdf_one_tail(-t, df)

    if df <= 0:
        return 0.5

    x = df / (df + t * t)
    half_df = df / 2.0

    ibeta_val = _regularized_incomplete_beta(half_df, 0.5, x)
    return 1 - 0.5 * ibeta_val


def _t_cdf_integer_df(t: float, df: int) -> float:
    """整数自由度的t分布CDF精确计算"""
    if t < 0:
        return 1 - _t_cdf_integer_df(-t, df)

    if df == 1:
        return 0.5 + math.atan(t) / math.pi

    if df == 2:
        return 0.5 + t / (2 * math.sqrt(2 + t * t))

    result = 0.5
    term = t / math.sqrt(df * (1 + t * t / df))
    result += term / 2

    for k in range(2, df + 1, 2):
        if k == df:
            break
        coef = 1.0
        for i in range(1, k // 2 + 1):
            coef *= (k - (2 * i - 1)) / (k - (2 * i - 2))
        term = (t / math.sqrt(df * (1 + t * t / df))) ** k
        result += coef * term / k

    return result


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """
    正则化不完全Beta函数 I_x(a, b)

    使用连分数近似计算，使用对数形式避免数值溢出。
    """
    if x < 0.0 or x > 1.0:
        return float("nan")
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0

    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1 - x)
    )
    bt = math.exp(log_bt)

    if x < (a + 1) / (a + b + 2):
        return bt * _beta_cf(a, b, x) / a
    else:
        return 1 - bt * _beta_cf(b, a, 1 - x) / b


def _beta_cf(a: float, b: float, x: float) -> float:
    """
    Beta函数连分数展开（Lentz方法）
    """
    max_iterations = 200
    epsilon = 1e-10

    fpmin = 1e-30
    qab = a + b
    qap = a + 1
    qam = a - 1
    c = 1.0
    d = 1.0 - qab * x / qap

    if abs(d) < fpmin:
        d = fpmin

    d = 1.0 / d
    h = d

    for m in range(1, max_iterations + 1):
        m2 = 2 * m

        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta

        if abs(delta - 1.0) < epsilon:
            break

    return h


def _normal_ppf(p: float) -> float:
    """
    标准正态分布的逆函数（分位数函数）

    使用Beasley-Springer-Moro近似。
    """
    if p <= 0.0:
        return float("-inf")
    if p >= 1.0:
        return float("inf")
    if p == 0.5:
        return 0.0

    a = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ]
    b = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ]
    d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ]

    p_low = 0.02425
    p_high = 1 - p_low

    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        return (
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
        )
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
        )


_analytics_instance: Optional[ABTestAnalytics] = None


def get_ab_test_analytics() -> ABTestAnalytics:
    """
    获取A/B测试分析器单例

    Returns:
        ABTestAnalytics实例
    """
    global _analytics_instance
    if _analytics_instance is None:
        _analytics_instance = ABTestAnalytics()
    return _analytics_instance
