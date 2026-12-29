"""
监控指标收集单元测试

测试 MetricsCollector 的各项功能，包括：
- 业务指标（请求数、延迟、错误率、缓存命中率）
- 检索指标（检索时间、结果数量、降级次数）
- 路由指标（路由时间、拓扑分布）
- Agent指标（步骤数、耗时、降级次数）
- 缓存指标（命中、未命中、条目数、向量缓存命中率）
- 质量指标（答案质量评分、Bad Case、用户评分）
- 指标摘要导出
- 指标重置
"""

import os
import sys

_backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from services.monitoring.metrics import MetricsCollector, get_metrics_collector, reset_global_metrics


class TestMetricsCollectorBusiness:
    """业务指标测试类"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.collector = MetricsCollector()

    def test_record_request_basic(self):
        """测试基本请求记录"""
        self.collector.record_request(latency=0.5, success=True, route="rag", cache_hit=False)
        summary = self.collector.get_metrics_summary()

        assert summary["business"]["qa_requests_total"] == 1
        assert summary["business"]["qa_latency_avg_seconds"] == 0.5
        assert summary["business"]["qa_error_total"] == 0
        assert summary["business"]["qa_cache_misses"] == 1
        assert summary["business"]["qa_cache_hits"] == 0

    def test_record_request_cache_hit(self):
        """测试缓存命中请求记录"""
        self.collector.record_request(latency=0.1, success=True, route="rag", cache_hit=True)
        summary = self.collector.get_metrics_summary()

        assert summary["business"]["qa_requests_total"] == 1
        assert summary["business"]["qa_cache_hits"] == 1
        assert summary["business"]["qa_cache_misses"] == 0
        assert summary["business"]["qa_cache_hit_rate"] == 1.0

    def test_record_request_failed(self):
        """测试失败请求记录"""
        self.collector.record_request(latency=1.0, success=False, route="agent", cache_hit=False)
        summary = self.collector.get_metrics_summary()

        assert summary["business"]["qa_requests_total"] == 1
        assert summary["business"]["qa_error_total"] == 1
        assert summary["business"]["qa_error_rate"] == 1.0

    def test_record_error(self):
        """测试错误记录"""
        self.collector.record_error("timeout")
        self.collector.record_error("timeout")
        self.collector.record_error("llm_error")

        summary = self.collector.get_metrics_summary()
        assert summary["business"]["error_types"]["timeout"] == 2
        assert summary["business"]["error_types"]["llm_error"] == 1
        assert summary["business"]["qa_error_total"] == 3

    def test_multiple_requests_avg_latency(self):
        """测试多个请求的平均延迟计算"""
        self.collector.record_request(latency=0.2, success=True, route="rag", cache_hit=False)
        self.collector.record_request(latency=0.4, success=True, route="rag", cache_hit=False)
        self.collector.record_request(latency=0.6, success=True, route="agent", cache_hit=False)

        summary = self.collector.get_metrics_summary()
        assert summary["business"]["qa_requests_total"] == 3
        assert abs(summary["business"]["qa_latency_avg_seconds"] - 0.4) < 0.001

    def test_cache_hit_rate_calculation(self):
        """测试缓存命中率计算"""
        for i in range(6):
            self.collector.record_request(latency=0.1, success=True, route="rag", cache_hit=True)
        for i in range(4):
            self.collector.record_request(latency=0.5, success=True, route="rag", cache_hit=False)

        summary = self.collector.get_metrics_summary()
        assert abs(summary["business"]["qa_cache_hit_rate"] - 0.6) < 0.001


class TestMetricsCollectorRetrieval:
    """检索指标测试类"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.collector = MetricsCollector()

    def test_record_retrieval(self):
        """测试检索记录"""
        self.collector.record_retrieval(time_seconds=0.3, result_count=10)
        summary = self.collector.get_metrics_summary()

        assert summary["retrieval"]["retrieval_time_count"] == 1
        assert summary["retrieval"]["retrieval_time_avg_seconds"] == 0.3
        assert summary["retrieval"]["retrieval_result_count_avg"] == 10

    def test_multiple_retrievals(self):
        """测试多次检索的平均值计算"""
        self.collector.record_retrieval(time_seconds=0.1, result_count=5)
        self.collector.record_retrieval(time_seconds=0.3, result_count=15)
        self.collector.record_retrieval(time_seconds=0.5, result_count=10)

        summary = self.collector.get_metrics_summary()
        assert summary["retrieval"]["retrieval_time_count"] == 3
        assert abs(summary["retrieval"]["retrieval_time_avg_seconds"] - 0.3) < 0.001
        assert abs(summary["retrieval"]["retrieval_result_count_avg"] - 10.0) < 0.001

    def test_record_retrieval_fallback(self):
        """测试检索降级记录"""
        self.collector.record_retrieval_fallback()
        self.collector.record_retrieval_fallback()
        summary = self.collector.get_metrics_summary()

        assert summary["retrieval"]["retrieval_fallback_count"] == 2


class TestMetricsCollectorRouting:
    """路由指标测试类"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.collector = MetricsCollector()

    def test_record_routing(self):
        """测试路由记录"""
        self.collector.record_routing(time_seconds=0.05, topology="simple_rag")
        summary = self.collector.get_metrics_summary()

        assert summary["routing"]["routing_time_count"] == 1
        assert summary["routing"]["routing_time_avg_seconds"] == 0.05
        assert summary["routing"]["routing_topology_count"]["simple_rag"] == 1

    def test_routing_topology_distribution(self):
        """测试路由拓扑分布统计"""
        for i in range(5):
            self.collector.record_routing(time_seconds=0.02, topology="simple_rag")
        for i in range(3):
            self.collector.record_routing(time_seconds=0.1, topology="agent")
        for i in range(2):
            self.collector.record_routing(time_seconds=0.05, topology="graph_qa")

        summary = self.collector.get_metrics_summary()
        assert summary["routing"]["routing_time_count"] == 10
        assert summary["routing"]["routing_topology_count"]["simple_rag"] == 5
        assert summary["routing"]["routing_topology_count"]["agent"] == 3
        assert summary["routing"]["routing_topology_count"]["graph_qa"] == 2


class TestMetricsCollectorAgent:
    """Agent指标测试类"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.collector = MetricsCollector()

    def test_record_agent_execution(self):
        """测试Agent执行记录"""
        self.collector.record_agent_execution(steps=5, time_seconds=10.0)
        summary = self.collector.get_metrics_summary()

        assert summary["agent"]["agent_steps_count"] == 1
        assert summary["agent"]["agent_steps_avg"] == 5
        assert summary["agent"]["agent_time_avg_seconds"] == 10.0

    def test_multiple_agent_executions(self):
        """测试多次Agent执行的平均值计算"""
        self.collector.record_agent_execution(steps=3, time_seconds=5.0)
        self.collector.record_agent_execution(steps=7, time_seconds=15.0)

        summary = self.collector.get_metrics_summary()
        assert summary["agent"]["agent_steps_count"] == 2
        assert summary["agent"]["agent_steps_avg"] == 5
        assert summary["agent"]["agent_time_avg_seconds"] == 10.0

    def test_record_agent_fallback(self):
        """测试Agent降级记录"""
        self.collector.record_agent_fallback()
        self.collector.record_agent_fallback()
        self.collector.record_agent_fallback()

        summary = self.collector.get_metrics_summary()
        assert summary["agent"]["agent_fallback_count"] == 3


class TestMetricsCollectorCache:
    """缓存指标测试类"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.collector = MetricsCollector()

    def test_record_cache_hit(self):
        """测试缓存命中记录"""
        self.collector.record_cache_hit(cache_type="qa")
        self.collector.record_cache_hit(cache_type="qa")

        summary = self.collector.get_metrics_summary()
        assert summary["cache"]["cache_hits_total"]["qa"] == 2
        assert "qa" not in summary["cache"]["cache_misses_total"] or summary["cache"]["cache_misses_total"].get("qa", 0) == 0

    def test_record_cache_miss(self):
        """测试缓存未命中记录"""
        self.collector.record_cache_miss(cache_type="qa")

        summary = self.collector.get_metrics_summary()
        assert summary["cache"]["cache_misses_total"]["qa"] == 1

    def test_vector_cache_hit_rate(self):
        """测试向量缓存命中率计算"""
        for i in range(7):
            self.collector.record_cache_hit(cache_type="vector")
        for i in range(3):
            self.collector.record_cache_miss(cache_type="vector")

        summary = self.collector.get_metrics_summary()
        assert abs(summary["cache"]["vector_cache_hit_rate"] - 0.7) < 0.001

    def test_set_cache_entries(self):
        """测试设置缓存条目数"""
        self.collector.set_cache_entries(100)
        summary = self.collector.get_metrics_summary()

        assert summary["cache"]["cache_entries_total"] == 100

        self.collector.set_cache_entries(250)
        summary = self.collector.get_metrics_summary()
        assert summary["cache"]["cache_entries_total"] == 250

    def test_multiple_cache_types(self):
        """测试多种缓存类型统计"""
        self.collector.record_cache_hit(cache_type="qa")
        self.collector.record_cache_hit(cache_type="qa")
        self.collector.record_cache_miss(cache_type="qa")
        self.collector.record_cache_hit(cache_type="vector")
        self.collector.record_cache_miss(cache_type="vector")
        self.collector.record_cache_miss(cache_type="vector")

        summary = self.collector.get_metrics_summary()
        assert summary["cache"]["cache_hits_total"]["qa"] == 2
        assert summary["cache"]["cache_misses_total"]["qa"] == 1
        assert summary["cache"]["cache_hits_total"]["vector"] == 1
        assert summary["cache"]["cache_misses_total"]["vector"] == 2


class TestMetricsCollectorQuality:
    """质量指标测试类"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.collector = MetricsCollector()

    def test_record_answer_quality(self):
        """测试答案质量评分记录"""
        self.collector.record_answer_quality(0.8)
        self.collector.record_answer_quality(0.6)

        summary = self.collector.get_metrics_summary()
        assert summary["quality"]["answer_quality_score_count"] == 2
        assert abs(summary["quality"]["answer_quality_score_avg"] - 0.7) < 0.001

    def test_record_bad_case(self):
        """测试Bad Case记录"""
        self.collector.record_bad_case()
        self.collector.record_bad_case()
        self.collector.record_bad_case()

        summary = self.collector.get_metrics_summary()
        assert summary["quality"]["bad_case_count"] == 3

    def test_record_user_rating(self):
        """测试用户评分记录"""
        self.collector.record_user_rating(5.0)
        self.collector.record_user_rating(4.0)
        self.collector.record_user_rating(3.0)

        summary = self.collector.get_metrics_summary()
        assert summary["quality"]["user_rating_count"] == 3
        assert abs(summary["quality"]["user_rating_avg"] - 4.0) < 0.001

    def test_quality_metrics_empty(self):
        """测试空质量指标"""
        summary = self.collector.get_metrics_summary()
        assert summary["quality"]["answer_quality_score_avg"] == 0.0
        assert summary["quality"]["answer_quality_score_count"] == 0
        assert summary["quality"]["bad_case_count"] == 0
        assert summary["quality"]["user_rating_avg"] == 0.0
        assert summary["quality"]["user_rating_count"] == 0


class TestMetricsSummary:
    """指标摘要测试类"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.collector = MetricsCollector()

    def test_summary_structure(self):
        """测试摘要结构完整性"""
        summary = self.collector.get_metrics_summary()

        assert "business" in summary
        assert "retrieval" in summary
        assert "routing" in summary
        assert "agent" in summary
        assert "cache" in summary
        assert "quality" in summary

    def test_business_summary_fields(self):
        """测试业务摘要字段"""
        self.collector.record_request(latency=0.5, success=True, route="rag", cache_hit=True)
        self.collector.record_error("timeout")

        summary = self.collector.get_metrics_summary()
        business = summary["business"]

        assert "qa_requests_total" in business
        assert "qa_latency_avg_seconds" in business
        assert "qa_error_total" in business
        assert "qa_error_rate" in business
        assert "qa_cache_hit_rate" in business
        assert "qa_cache_hits" in business
        assert "qa_cache_misses" in business
        assert "error_types" in business

    def test_retrieval_summary_fields(self):
        """测试检索摘要字段"""
        self.collector.record_retrieval(time_seconds=0.3, result_count=10)
        self.collector.record_retrieval_fallback()

        summary = self.collector.get_metrics_summary()
        retrieval = summary["retrieval"]

        assert "retrieval_time_avg_seconds" in retrieval
        assert "retrieval_time_count" in retrieval
        assert "retrieval_result_count_avg" in retrieval
        assert "retrieval_fallback_count" in retrieval

    def test_empty_summary(self):
        """测试空摘要"""
        summary = self.collector.get_metrics_summary()

        assert summary["business"]["qa_requests_total"] == 0
        assert summary["business"]["qa_latency_avg_seconds"] == 0.0
        assert summary["business"]["qa_error_rate"] == 0.0
        assert summary["business"]["qa_cache_hit_rate"] == 0.0
        assert summary["retrieval"]["retrieval_time_count"] == 0
        assert summary["routing"]["routing_time_count"] == 0
        assert summary["agent"]["agent_steps_count"] == 0
        assert summary["cache"]["cache_entries_total"] == 0


class TestMetricsReset:
    """指标重置测试类"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.collector = MetricsCollector()

    def test_reset_metrics(self):
        """测试重置所有指标"""
        self.collector.record_request(latency=0.5, success=True, route="rag", cache_hit=True)
        self.collector.record_retrieval(time_seconds=0.3, result_count=10)
        self.collector.record_routing(time_seconds=0.05, topology="simple_rag")
        self.collector.record_agent_execution(steps=5, time_seconds=10.0)
        self.collector.record_cache_hit(cache_type="qa")
        self.collector.record_answer_quality(0.8)
        self.collector.record_bad_case()
        self.collector.record_user_rating(4.0)

        self.collector.reset_metrics()
        summary = self.collector.get_metrics_summary()

        assert summary["business"]["qa_requests_total"] == 0
        assert summary["business"]["qa_latency_avg_seconds"] == 0.0
        assert summary["business"]["qa_error_total"] == 0
        assert summary["business"]["qa_cache_hit_rate"] == 0.0
        assert summary["retrieval"]["retrieval_time_count"] == 0
        assert summary["retrieval"]["retrieval_fallback_count"] == 0
        assert summary["routing"]["routing_time_count"] == 0
        assert len(summary["routing"]["routing_topology_count"]) == 0
        assert summary["agent"]["agent_steps_count"] == 0
        assert summary["agent"]["agent_fallback_count"] == 0
        assert len(summary["cache"]["cache_hits_total"]) == 0
        assert len(summary["cache"]["cache_misses_total"]) == 0
        assert summary["cache"]["cache_entries_total"] == 0
        assert summary["quality"]["answer_quality_score_count"] == 0
        assert summary["quality"]["bad_case_count"] == 0
        assert summary["quality"]["user_rating_count"] == 0

    def test_reset_and_record_again(self):
        """测试重置后再次记录"""
        self.collector.record_request(latency=1.0, success=True, route="rag", cache_hit=False)
        self.collector.reset_metrics()
        self.collector.record_request(latency=0.5, success=True, route="rag", cache_hit=True)

        summary = self.collector.get_metrics_summary()
        assert summary["business"]["qa_requests_total"] == 1
        assert summary["business"]["qa_latency_avg_seconds"] == 0.5
        assert summary["business"]["qa_cache_hit_rate"] == 1.0


class TestMetricsCollectorSingleton:
    """单例模式测试类"""

    def setup_method(self):
        """每个测试方法前重置全局实例"""
        reset_global_metrics()

    def teardown_method(self):
        """每个测试方法后重置全局实例"""
        reset_global_metrics()

    def test_get_metrics_collector_singleton(self):
        """测试单例模式获取指标收集器"""
        collector1 = get_metrics_collector()
        collector2 = get_metrics_collector()
        assert collector1 is collector2

    def test_singleton_state_persistence(self):
        """测试单例状态持久化"""
        collector1 = get_metrics_collector()
        collector1.record_request(latency=0.5, success=True, route="rag", cache_hit=True)

        collector2 = get_metrics_collector()
        summary = collector2.get_metrics_summary()
        assert summary["business"]["qa_requests_total"] == 1

    def test_reset_global_metrics(self):
        """测试重置全局指标收集器"""
        collector1 = get_metrics_collector()
        collector1.record_request(latency=0.5, success=True, route="rag", cache_hit=True)

        reset_global_metrics()

        collector2 = get_metrics_collector()
        summary = collector2.get_metrics_summary()
        assert summary["business"]["qa_requests_total"] == 0


class TestPrometheusAvailability:
    """Prometheus可用性测试类"""

    def test_prometheus_flag(self):
        """测试Prometheus启用标志"""
        collector = MetricsCollector()
        assert isinstance(collector.is_prometheus_enabled(), bool)

    def test_metrics_work_without_prometheus(self):
        """测试在没有Prometheus的情况下指标仍然工作"""
        collector = MetricsCollector()
        collector.record_request(latency=0.5, success=True, route="rag", cache_hit=True)
        collector.record_retrieval(time_seconds=0.3, result_count=10)
        collector.record_routing(time_seconds=0.05, topology="simple_rag")
        collector.record_agent_execution(steps=5, time_seconds=10.0)
        collector.record_cache_hit(cache_type="qa")
        collector.record_error("timeout")
        collector.record_answer_quality(0.8)
        collector.record_bad_case()
        collector.record_user_rating(4.0)

        summary = collector.get_metrics_summary()
        assert summary["business"]["qa_requests_total"] == 1
        assert summary["retrieval"]["retrieval_time_count"] == 1
        assert summary["routing"]["routing_time_count"] == 1
        assert summary["agent"]["agent_steps_count"] == 1
        assert summary["quality"]["answer_quality_score_count"] == 1


class TestEdgeCases:
    """边界情况测试类"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.collector = MetricsCollector()

    def test_zero_latency(self):
        """测试零延迟"""
        self.collector.record_request(latency=0.0, success=True, route="rag", cache_hit=False)
        summary = self.collector.get_metrics_summary()
        assert summary["business"]["qa_latency_avg_seconds"] == 0.0

    def test_zero_result_count(self):
        """测试零结果数量"""
        self.collector.record_retrieval(time_seconds=0.1, result_count=0)
        summary = self.collector.get_metrics_summary()
        assert summary["retrieval"]["retrieval_result_count_avg"] == 0.0

    def test_zero_steps(self):
        """测试零步骤数"""
        self.collector.record_agent_execution(steps=0, time_seconds=0.5)
        summary = self.collector.get_metrics_summary()
        assert summary["agent"]["agent_steps_avg"] == 0.0

    def test_very_high_latency(self):
        """测试非常高的延迟"""
        self.collector.record_request(latency=120.0, success=True, route="agent", cache_hit=False)
        summary = self.collector.get_metrics_summary()
        assert summary["business"]["qa_latency_avg_seconds"] == 120.0

    def test_zero_quality_score(self):
        """测试零质量评分"""
        self.collector.record_answer_quality(0.0)
        summary = self.collector.get_metrics_summary()
        assert summary["quality"]["answer_quality_score_avg"] == 0.0

    def test_perfect_quality_score(self):
        """测试满分质量评分"""
        self.collector.record_answer_quality(1.0)
        summary = self.collector.get_metrics_summary()
        assert summary["quality"]["answer_quality_score_avg"] == 1.0
