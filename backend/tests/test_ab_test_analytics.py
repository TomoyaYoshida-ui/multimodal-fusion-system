"""
A/B测试统计分析单元测试

测试 ABTestAnalytics 的统计计算功能，包括：
- 描述性统计（均值、标准差、标准误）
- t检验（独立样本t检验）
- 置信区间计算
- 效应量计算（Cohen's d）
- 统计显著性判断
- 实际显著性判断
- 胜出变体判定
- 样本量不足警告
- 数据存储功能
"""

import os
import sys
import math
import random

_backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

_ab_testing_dir = os.path.join(_backend_dir, "services", "ab_testing")
if _ab_testing_dir not in sys.path:
    sys.path.insert(0, _ab_testing_dir)

from analytics import (
    ABTestAnalytics,
    InMemoryMetricStore,
    MetricDataPoint,
    _normal_ppf,
)


class TestInMemoryMetricStore:
    """内存指标存储测试类"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.store = InMemoryMetricStore()

    def test_add_and_get_by_test(self):
        """测试添加数据点和按测试查询"""
        dp1 = MetricDataPoint(
            value=1.0,
            timestamp=1000.0,
            variant_id="v1",
            test_id="t1",
            metric_name="m1",
        )
        dp2 = MetricDataPoint(
            value=2.0,
            timestamp=1001.0,
            variant_id="v2",
            test_id="t1",
            metric_name="m1",
        )

        self.store.add(dp1)
        self.store.add(dp2)

        results = self.store.get_by_test("t1")
        assert len(results) == 2

    def test_get_by_variant(self):
        """测试按变体查询"""
        dp1 = MetricDataPoint(
            value=1.0, timestamp=1000.0, variant_id="v1", test_id="t1", metric_name="m1"
        )
        dp2 = MetricDataPoint(
            value=2.0, timestamp=1001.0, variant_id="v2", test_id="t1", metric_name="m1"
        )
        dp3 = MetricDataPoint(
            value=3.0, timestamp=1002.0, variant_id="v1", test_id="t1", metric_name="m1"
        )

        self.store.add(dp1)
        self.store.add(dp2)
        self.store.add(dp3)

        results = self.store.get_by_variant("t1", "v1")
        assert len(results) == 2
        assert all(dp.variant_id == "v1" for dp in results)

    def test_get_by_metric(self):
        """测试按指标查询"""
        dp1 = MetricDataPoint(
            value=1.0, timestamp=1000.0, variant_id="v1", test_id="t1", metric_name="m1"
        )
        dp2 = MetricDataPoint(
            value=2.0, timestamp=1001.0, variant_id="v1", test_id="t1", metric_name="m2"
        )

        self.store.add(dp1)
        self.store.add(dp2)

        results = self.store.get_by_metric("t1", "v1", "m1")
        assert len(results) == 1
        assert results[0].metric_name == "m1"

    def test_get_variant_ids(self):
        """测试获取变体ID列表"""
        self.store.add(
            MetricDataPoint(
                value=1.0, timestamp=1000.0, variant_id="v1", test_id="t1", metric_name="m1"
            )
        )
        self.store.add(
            MetricDataPoint(
                value=2.0, timestamp=1001.0, variant_id="v2", test_id="t1", metric_name="m1"
            )
        )
        self.store.add(
            MetricDataPoint(
                value=3.0, timestamp=1002.0, variant_id="v1", test_id="t2", metric_name="m1"
            )
        )

        variant_ids = self.store.get_variant_ids("t1")
        assert set(variant_ids) == {"v1", "v2"}

    def test_get_metric_names(self):
        """测试获取指标名称列表"""
        self.store.add(
            MetricDataPoint(
                value=1.0, timestamp=1000.0, variant_id="v1", test_id="t1", metric_name="m1"
            )
        )
        self.store.add(
            MetricDataPoint(
                value=2.0, timestamp=1001.0, variant_id="v1", test_id="t1", metric_name="m2"
            )
        )

        metric_names = self.store.get_metric_names("t1", "v1")
        assert set(metric_names) == {"m1", "m2"}

    def test_clear_all(self):
        """测试清空所有数据"""
        self.store.add(
            MetricDataPoint(
                value=1.0, timestamp=1000.0, variant_id="v1", test_id="t1", metric_name="m1"
            )
        )
        self.store.add(
            MetricDataPoint(
                value=2.0, timestamp=1001.0, variant_id="v2", test_id="t2", metric_name="m1"
            )
        )

        assert self.store.size() == 2
        self.store.clear()
        assert self.store.size() == 0

    def test_clear_by_test(self):
        """测试按测试清除数据"""
        self.store.add(
            MetricDataPoint(
                value=1.0, timestamp=1000.0, variant_id="v1", test_id="t1", metric_name="m1"
            )
        )
        self.store.add(
            MetricDataPoint(
                value=2.0, timestamp=1001.0, variant_id="v2", test_id="t2", metric_name="m1"
            )
        )

        assert self.store.size() == 2
        self.store.clear("t1")
        assert self.store.size() == 1
        assert len(self.store.get_by_test("t1")) == 0
        assert len(self.store.get_by_test("t2")) == 1

    def test_size(self):
        """测试获取数据点总数"""
        assert self.store.size() == 0
        self.store.add(
            MetricDataPoint(
                value=1.0, timestamp=1000.0, variant_id="v1", test_id="t1", metric_name="m1"
            )
        )
        assert self.store.size() == 1


class TestDescriptiveStatistics:
    """描述性统计测试类"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.analytics = ABTestAnalytics()

    def test_mean(self):
        """测试均值计算"""
        data = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert abs(self.analytics._mean(data) - 3.0) < 1e-10

    def test_mean_empty(self):
        """测试空数据的均值"""
        assert self.analytics._mean([]) == 0.0

    def test_variance(self):
        """测试样本方差计算（除以n-1的无偏估计）"""
        data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
        expected_variance = 32 / 7
        assert abs(self.analytics._variance(data) - expected_variance) < 1e-10

    def test_variance_single_value(self):
        """测试单个数据点的方差"""
        assert self.analytics._variance([5.0]) == 0.0

    def test_std_dev(self):
        """测试标准差计算"""
        data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
        expected_std = math.sqrt(32 / 7)
        assert abs(self.analytics._std_dev(data) - expected_std) < 1e-10

    def test_standard_error(self):
        """测试标准误计算"""
        data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
        std_dev = self.analytics._std_dev(data)
        expected_se = std_dev / math.sqrt(len(data))
        assert abs(self.analytics._standard_error(data) - expected_se) < 1e-10

    def test_standard_error_single_value(self):
        """测试单个数据点的标准误"""
        assert self.analytics._standard_error([5.0]) == 0.0


class TestConfidenceInterval:
    """置信区间测试类"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.analytics = ABTestAnalytics()

    def test_confidence_interval_basic(self):
        """测试基本置信区间计算"""
        random.seed(42)
        data = [random.gauss(50, 10) for _ in range(100)]
        ci = self.analytics.calculate_confidence_interval(data, confidence=0.95)

        assert ci[0] < ci[1]

        mean = self.analytics._mean(data)
        assert ci[0] < mean < ci[1]

    def test_confidence_interval_95_vs_99(self):
        """测试95%和99%置信区间的关系"""
        random.seed(42)
        data = [random.gauss(50, 10) for _ in range(50)]

        ci_95 = self.analytics.calculate_confidence_interval(data, confidence=0.95)
        ci_99 = self.analytics.calculate_confidence_interval(data, confidence=0.99)

        width_95 = ci_95[1] - ci_95[0]
        width_99 = ci_99[1] - ci_99[0]

        assert width_99 > width_95

    def test_confidence_interval_single_value(self):
        """测试单个数据点的置信区间"""
        data = [5.0]
        ci = self.analytics.calculate_confidence_interval(data)
        assert ci == (5.0, 5.0)

    def test_confidence_interval_empty(self):
        """测试空数据的置信区间"""
        ci = self.analytics.calculate_confidence_interval([])
        assert ci == (0.0, 0.0)


class TestTTest:
    """t检验测试类"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.analytics = ABTestAnalytics()

    def test_t_test_no_difference(self):
        """测试无显著差异的情况"""
        random.seed(42)
        group_a = [random.gauss(50, 10) for _ in range(50)]
        group_b = [random.gauss(50, 10) for _ in range(50)]

        t_stat, p_value = self.analytics.calculate_statistical_significance(
            group_a, group_b
        )

        assert p_value > 0.05

    def test_t_test_significant_difference(self):
        """测试有显著差异的情况"""
        random.seed(42)
        group_a = [random.gauss(50, 10) for _ in range(100)]
        group_b = [random.gauss(70, 10) for _ in range(100)]

        t_stat, p_value = self.analytics.calculate_statistical_significance(
            group_a, group_b
        )

        assert p_value < 0.001
        assert t_stat > 0

    def test_t_test_small_sample(self):
        """测试小样本情况"""
        group_a = [1.0, 2.0]
        group_b = [3.0, 4.0]

        t_stat, p_value = self.analytics.calculate_statistical_significance(
            group_a, group_b
        )

        assert isinstance(t_stat, float)
        assert isinstance(p_value, float)
        assert 0.0 <= p_value <= 1.0

    def test_t_test_single_value(self):
        """测试单样本情况"""
        t_stat, p_value = self.analytics.calculate_statistical_significance(
            [1.0], [2.0]
        )
        assert t_stat == 0.0
        assert p_value == 1.0

    def test_t_test_empty(self):
        """测试空数据情况"""
        t_stat, p_value = self.analytics.calculate_statistical_significance([], [])
        assert t_stat == 0.0
        assert p_value == 1.0

    def test_welch_satterthwaite_df(self):
        """测试Welch-Satterthwaite自由度计算"""
        var_a = 10.0
        var_b = 15.0
        n_a = 30
        n_b = 40

        df = self.analytics._welch_satterthwaite_df(var_a, var_b, n_a, n_b)
        assert df > 0
        assert df < n_a + n_b - 2


class TestCohensD:
    """Cohen's d效应量测试类"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.analytics = ABTestAnalytics()

    def test_cohens_d_no_effect(self):
        """测试无效应的情况"""
        random.seed(42)
        group_a = [random.gauss(50, 10) for _ in range(100)]
        group_b = [random.gauss(50, 10) for _ in range(100)]

        d = self.analytics.calculate_cohens_d(group_a, group_b)
        assert abs(d) < 0.3

    def test_cohens_d_large_effect(self):
        """测试大效应的情况"""
        random.seed(42)
        group_a = [random.gauss(50, 10) for _ in range(100)]
        group_b = [random.gauss(80, 10) for _ in range(100)]

        d = self.analytics.calculate_cohens_d(group_a, group_b)
        assert d > 0.8

    def test_cohens_d_small_sample(self):
        """测试小样本效应量"""
        group_a = [1.0, 2.0, 3.0]
        group_b = [4.0, 5.0, 6.0]

        d = self.analytics.calculate_cohens_d(group_a, group_b)
        assert d > 0

    def test_cohens_d_single_value(self):
        """测试单样本效应量"""
        d = self.analytics.calculate_cohens_d([1.0], [2.0])
        assert d == 0.0

    def test_cohens_d_empty(self):
        """测试空数据效应量"""
        d = self.analytics.calculate_cohens_d([], [])
        assert d == 0.0


class TestABTestAnalytics:
    """A/B测试分析器综合测试类"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.analytics = ABTestAnalytics()
        self.test_id = "test-123"
        self.control_variant = "control"
        self.experiment_variant = "experiment"

    def test_collect_metric(self):
        """测试收集指标数据"""
        dp = self.analytics.collect_metric(
            test_id=self.test_id,
            variant_id=self.control_variant,
            metric_name="response_time",
            value=100.0,
        )

        assert dp.test_id == self.test_id
        assert dp.variant_id == self.control_variant
        assert dp.metric_name == "response_time"
        assert dp.value == 100.0

    def test_get_variant_metrics(self):
        """测试获取变体指标统计"""
        random.seed(42)
        for i in range(50):
            self.analytics.collect_metric(
                test_id=self.test_id,
                variant_id=self.control_variant,
                metric_name="response_time",
                value=random.gauss(100, 20),
            )

        metrics = self.analytics.get_variant_metrics(
            self.test_id, self.control_variant
        )

        assert "response_time" in metrics
        stats = metrics["response_time"]
        assert stats.sample_size == 50
        assert stats.test_id == self.test_id
        assert stats.variant_id == self.control_variant
        assert stats.metric_name == "response_time"
        assert stats.min_value <= stats.mean <= stats.max_value

    def test_compare_variants_significant(self):
        """测试显著差异的变体对比"""
        random.seed(42)

        for i in range(100):
            self.analytics.collect_metric(
                test_id=self.test_id,
                variant_id=self.control_variant,
                metric_name="score",
                value=random.gauss(50, 10),
            )
            self.analytics.collect_metric(
                test_id=self.test_id,
                variant_id=self.experiment_variant,
                metric_name="score",
                value=random.gauss(70, 10),
            )

        result = self.analytics.compare_variants(self.test_id)

        assert result.test_id == self.test_id
        assert "score" in result.metrics
        assert len(result.metrics["score"]) == 1

        test_result = result.metrics["score"][0]
        assert test_result.variant_a_id == self.control_variant
        assert test_result.variant_b_id == self.experiment_variant
        assert test_result.is_statistically_significant
        assert test_result.winner == self.experiment_variant
        assert test_result.mean_b > test_result.mean_a

    def test_compare_variants_no_significant(self):
        """测试无显著差异的变体对比"""
        random.seed(42)

        for i in range(50):
            self.analytics.collect_metric(
                test_id=self.test_id,
                variant_id=self.control_variant,
                metric_name="score",
                value=random.gauss(50, 10),
            )
            self.analytics.collect_metric(
                test_id=self.test_id,
                variant_id=self.experiment_variant,
                metric_name="score",
                value=random.gauss(52, 10),
            )

        result = self.analytics.compare_variants(self.test_id)

        assert result.test_id == self.test_id

    def test_compare_variants_insufficient_sample(self):
        """测试样本量不足的情况"""
        for i in range(10):
            self.analytics.collect_metric(
                test_id=self.test_id,
                variant_id=self.control_variant,
                metric_name="score",
                value=50.0 + i,
            )
            self.analytics.collect_metric(
                test_id=self.test_id,
                variant_id=self.experiment_variant,
                metric_name="score",
                value=55.0 + i,
            )

        result = self.analytics.compare_variants(self.test_id)

        assert len(result.sample_size_warnings) > 0
        assert any("样本量不足" in w for w in result.sample_size_warnings)

    def test_compare_single_variant(self):
        """测试单个变体的情况"""
        for i in range(50):
            self.analytics.collect_metric(
                test_id=self.test_id,
                variant_id=self.control_variant,
                metric_name="score",
                value=50.0,
            )

        result = self.analytics.compare_variants(self.test_id)

        assert len(result.sample_size_warnings) > 0
        assert "至少需要2个变体" in result.sample_size_warnings[0]
        assert result.overall_winner is None
        assert not result.is_conclusive

    def test_compare_no_data(self):
        """测试无数据的情况"""
        result = self.analytics.compare_variants("nonexistent-test")

        assert len(result.sample_size_warnings) > 0
        assert result.overall_winner is None

    def test_overall_winner(self):
        """测试总体胜出变体判定"""
        random.seed(42)

        for i in range(200):
            self.analytics.collect_metric(
                test_id=self.test_id,
                variant_id=self.control_variant,
                metric_name="metric1",
                value=random.gauss(50, 10),
            )
            self.analytics.collect_metric(
                test_id=self.test_id,
                variant_id=self.experiment_variant,
                metric_name="metric1",
                value=random.gauss(70, 10),
            )
            self.analytics.collect_metric(
                test_id=self.test_id,
                variant_id=self.control_variant,
                metric_name="metric2",
                value=random.gauss(30, 5),
            )
            self.analytics.collect_metric(
                test_id=self.test_id,
                variant_id=self.experiment_variant,
                metric_name="metric2",
                value=random.gauss(50, 5),
            )

        result = self.analytics.compare_variants(self.test_id)

        assert result.overall_winner == self.experiment_variant

    def test_multiple_metrics(self):
        """测试多指标对比"""
        random.seed(42)

        metrics = ["response_time", "accuracy", "satisfaction"]
        for i in range(100):
            for metric in metrics:
                self.analytics.collect_metric(
                    test_id=self.test_id,
                    variant_id=self.control_variant,
                    metric_name=metric,
                    value=random.gauss(50, 10),
                )
                self.analytics.collect_metric(
                    test_id=self.test_id,
                    variant_id=self.experiment_variant,
                    metric_name=metric,
                    value=random.gauss(60, 10),
                )

        result = self.analytics.compare_variants(self.test_id)

        assert len(result.metrics) == 3
        for metric in metrics:
            assert metric in result.metrics

    def test_relative_change(self):
        """测试相对变化率计算"""
        random.seed(42)

        for i in range(100):
            self.analytics.collect_metric(
                test_id=self.test_id,
                variant_id=self.control_variant,
                metric_name="score",
                value=random.gauss(100, 10),
            )
            self.analytics.collect_metric(
                test_id=self.test_id,
                variant_id=self.experiment_variant,
                metric_name="score",
                value=random.gauss(120, 10),
            )

        result = self.analytics.compare_variants(self.test_id)
        test_result = result.metrics["score"][0]

        assert test_result.relative_change > 15
        assert test_result.relative_change < 25

    def test_confidence_interval_diff(self):
        """测试均值差的置信区间"""
        random.seed(42)

        for i in range(100):
            self.analytics.collect_metric(
                test_id=self.test_id,
                variant_id=self.control_variant,
                metric_name="score",
                value=random.gauss(50, 10),
            )
            self.analytics.collect_metric(
                test_id=self.test_id,
                variant_id=self.experiment_variant,
                metric_name="score",
                value=random.gauss(70, 10),
            )

        result = self.analytics.compare_variants(self.test_id)
        test_result = result.metrics["score"][0]

        ci = test_result.confidence_interval_diff
        assert ci[0] < ci[1]
        assert ci[0] > 0


class TestStatisticalSignificanceJudgement:
    """统计显著性判断测试类"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.analytics = ABTestAnalytics()

    def test_statistical_significance_p_less_than_05(self):
        """测试p值小于0.05的情况"""
        random.seed(42)
        group_a = [random.gauss(50, 10) for _ in range(100)]
        group_b = [random.gauss(70, 10) for _ in range(100)]

        _, p_value = self.analytics.calculate_statistical_significance(
            group_a, group_b
        )

        assert p_value < 0.05

    def test_practical_significance_large_effect(self):
        """测试大效应量的实际显著性"""
        random.seed(42)
        group_a = [random.gauss(50, 10) for _ in range(100)]
        group_b = [random.gauss(80, 10) for _ in range(100)]

        cohens_d = self.analytics.calculate_cohens_d(group_a, group_b)

        assert abs(cohens_d) >= self.analytics.PRACTICAL_SIGNIFICANCE_THRESHOLD

    def test_practical_significance_small_effect(self):
        """测试小效应量的实际显著性"""
        random.seed(42)
        group_a = [random.gauss(50, 10) for _ in range(200)]
        group_b = [random.gauss(51, 10) for _ in range(200)]

        cohens_d = self.analytics.calculate_cohens_d(group_a, group_b)

        assert abs(cohens_d) < self.analytics.PRACTICAL_SIGNIFICANCE_THRESHOLD

    def test_winner_determination(self):
        """测试胜出变体判定逻辑"""
        test_id = "test-winner"
        control = "control"
        exp = "experiment"

        random.seed(42)
        for i in range(200):
            self.analytics.collect_metric(test_id, control, "score", random.gauss(50, 10))
            self.analytics.collect_metric(test_id, exp, "score", random.gauss(70, 10))

        result = self.analytics.compare_variants(test_id)
        test_result = result.metrics["score"][0]

        assert test_result.is_statistically_significant
        assert test_result.is_practically_significant
        assert test_result.winner == exp

    def test_no_winner_when_not_significant(self):
        """测试不显著时没有胜出变体"""
        test_id = "test-no-winner"
        control = "control"
        exp = "experiment"

        random.seed(42)
        for i in range(20):
            self.analytics.collect_metric(test_id, control, "score", random.gauss(50, 10))
            self.analytics.collect_metric(test_id, exp, "score", random.gauss(52, 10))

        result = self.analytics.compare_variants(test_id)
        test_result = result.metrics["score"][0]

        if not test_result.is_statistically_significant or not test_result.is_practically_significant:
            assert test_result.winner is None


class TestNormalDistribution:
    """正态分布函数测试类"""

    def test_normal_ppf_05(self):
        """测试标准正态分布0.5分位数"""
        assert abs(_normal_ppf(0.5)) < 1e-10

    def test_normal_ppf_0975(self):
        """测试标准正态分布0.975分位数（约1.96）"""
        z = _normal_ppf(0.975)
        assert abs(z - 1.96) < 0.01

    def test_normal_ppf_0025(self):
        """测试标准正态分布0.025分位数（约-1.96）"""
        z = _normal_ppf(0.025)
        assert abs(z + 1.96) < 0.01

    def test_normal_ppf_symmetry(self):
        """测试正态分布分位数的对称性"""
        assert abs(_normal_ppf(0.1) + _normal_ppf(0.9)) < 1e-10


class TestSingleton:
    """单例模式测试类"""

    def test_get_ab_test_analytics_singleton(self):
        """测试单例模式获取A/B测试分析器"""
        from analytics import get_ab_test_analytics

        analytics1 = get_ab_test_analytics()
        analytics2 = get_ab_test_analytics()
        assert analytics1 is analytics2
