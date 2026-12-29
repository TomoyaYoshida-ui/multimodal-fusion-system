"""
Prometheus指标导出模块

提供完整的Prometheus指标导出功能，包含六大类指标：
- 业务指标（请求量、响应时间、错误率、缓存命中率）
- 检索指标（检索时间、结果数、降级次数）
- 路由指标（路由时间、拓扑分布）
- Agent指标（步骤数、耗时、降级率）
- 缓存指标（命中率、条目数、向量缓存命中率）
- 质量指标（评分、Bad Case数、用户评分）

支持Counter、Gauge、Histogram三种指标类型，
指标命名遵循Prometheus规范（snake_case，带前缀）。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from prometheus_client import CollectorRegistry

try:
    from prometheus_client import (
        Counter,
        Gauge,
        Histogram,
        generate_latest,
        CONTENT_TYPE_LATEST,
    )
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False
    logging.warning("prometheus_client not installed. Metrics will not be exported.")

logger = logging.getLogger(__name__)

METRIC_PREFIX = "qa_system_"


class PrometheusExporter:
    """
    Prometheus指标导出器

    管理所有Prometheus指标的注册、更新和导出。
    所有指标名称统一使用 qa_system_ 前缀。
    """

    def __init__(self, registry: Optional[CollectorRegistry] = None):
        """
        初始化Prometheus导出器

        Args:
            registry: 可选的自定义CollectorRegistry
        """
        self.enabled = PROMETHEUS_AVAILABLE

        if not self.enabled:
            logger.info("Prometheus metrics disabled - prometheus_client not available")
            return

        if registry is not None:
            self.registry = registry
        else:
            from prometheus_client import REGISTRY
            self.registry = REGISTRY

        self._init_metrics()
        logger.info("Prometheus exporter initialized successfully")

    def _init_metrics(self):
        """初始化所有Prometheus指标"""

        # ==================== 业务指标 ====================

        self.qa_requests_total = Counter(
            f"{METRIC_PREFIX}requests_total",
            "Total number of QA requests",
            ["route", "status"],
            registry=self.registry,
        )

        self.qa_latency_seconds = Histogram(
            f"{METRIC_PREFIX}latency_seconds",
            "QA response latency in seconds",
            ["route"],
            buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0],
            registry=self.registry,
        )

        self.qa_errors_total = Counter(
            f"{METRIC_PREFIX}errors_total",
            "Total number of QA errors",
            ["error_type"],
            registry=self.registry,
        )

        self.qa_cache_hit_ratio = Gauge(
            f"{METRIC_PREFIX}cache_hit_ratio",
            "QA cache hit ratio (0.0 - 1.0)",
            [],
            registry=self.registry,
        )

        # ==================== 检索指标 ====================

        self.retrieval_time_seconds = Histogram(
            f"{METRIC_PREFIX}retrieval_time_seconds",
            "Retrieval execution time in seconds",
            ["retrieval_type"],
            buckets=[0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0],
            registry=self.registry,
        )

        self.retrieval_result_count = Gauge(
            f"{METRIC_PREFIX}retrieval_result_count_avg",
            "Average number of retrieval results",
            [],
            registry=self.registry,
        )

        self.retrieval_fallback_total = Counter(
            f"{METRIC_PREFIX}retrieval_fallback_total",
            "Total number of retrieval fallback events",
            [],
            registry=self.registry,
        )

        # ==================== 路由指标 ====================

        self.routing_time_seconds = Histogram(
            f"{METRIC_PREFIX}routing_time_seconds",
            "Query routing decision time in seconds",
            [],
            buckets=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
            registry=self.registry,
        )

        self.routing_topology_total = Counter(
            f"{METRIC_PREFIX}routing_topology_total",
            "Total count per routing topology",
            ["topology"],
            registry=self.registry,
        )

        # ==================== Agent指标 ====================

        self.agent_steps_count = Histogram(
            f"{METRIC_PREFIX}agent_steps_count",
            "Number of steps per agent execution",
            ["agent_type"],
            buckets=[1, 2, 3, 5, 8, 12, 20, 30, 50],
            registry=self.registry,
        )

        self.agent_time_seconds = Histogram(
            f"{METRIC_PREFIX}agent_time_seconds",
            "Total agent execution time in seconds",
            ["agent_type"],
            buckets=[1.0, 3.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0],
            registry=self.registry,
        )

        self.agent_fallback_total = Counter(
            f"{METRIC_PREFIX}agent_fallback_total",
            "Total number of agent fallback events",
            [],
            registry=self.registry,
        )

        self.agent_fallback_ratio = Gauge(
            f"{METRIC_PREFIX}agent_fallback_ratio",
            "Agent fallback ratio (0.0 - 1.0)",
            [],
            registry=self.registry,
        )

        # ==================== 缓存指标 ====================

        self.cache_hits_total = Counter(
            f"{METRIC_PREFIX}cache_hits_total",
            "Total number of cache hits",
            ["cache_type"],
            registry=self.registry,
        )

        self.cache_misses_total = Counter(
            f"{METRIC_PREFIX}cache_misses_total",
            "Total number of cache misses",
            ["cache_type"],
            registry=self.registry,
        )

        self.cache_entries_total = Gauge(
            f"{METRIC_PREFIX}cache_entries_total",
            "Total number of entries in cache",
            ["cache_type"],
            registry=self.registry,
        )

        self.cache_hit_ratio = Gauge(
            f"{METRIC_PREFIX}cache_hit_ratio_by_type",
            "Cache hit ratio by cache type (0.0 - 1.0)",
            ["cache_type"],
            registry=self.registry,
        )

        self.cache_hot_questions = Gauge(
            f"{METRIC_PREFIX}cache_hot_questions_count",
            "Number of hot questions in cache",
            [],
            registry=self.registry,
        )

        self.vector_cache_hit_ratio = Gauge(
            f"{METRIC_PREFIX}vector_cache_hit_ratio",
            "Vector cache hit ratio (0.0 - 1.0)",
            [],
            registry=self.registry,
        )

        # ==================== 质量指标 ====================

        self.answer_quality_score_avg = Gauge(
            f"{METRIC_PREFIX}answer_quality_score_avg",
            "Average answer quality score (0.0 - 1.0)",
            [],
            registry=self.registry,
        )

        self.bad_case_total = Counter(
            f"{METRIC_PREFIX}bad_case_total",
            "Total number of bad cases identified",
            ["reason"],
            registry=self.registry,
        )

        self.user_rating_avg = Gauge(
            f"{METRIC_PREFIX}user_rating_avg",
            "Average user rating",
            [],
            registry=self.registry,
        )

        self.user_rating_total = Counter(
            f"{METRIC_PREFIX}user_rating_total",
            "Total number of user ratings received",
            ["rating"],
            registry=self.registry,
        )

        logger.debug("All Prometheus metrics initialized")

    # ==================== 业务指标记录方法 ====================

    def record_request(self, latency: float, success: bool = True,
                       route: str = "default"):
        """
        记录QA请求

        Args:
            latency: 请求延迟（秒）
            success: 是否成功
            route: 路由类型
        """
        if not self.enabled:
            return

        status = "success" if success else "error"
        self.qa_requests_total.labels(route=route, status=status).inc()
        self.qa_latency_seconds.labels(route=route).observe(latency)

    def record_error(self, error_type: str):
        """
        记录错误

        Args:
            error_type: 错误类型
        """
        if not self.enabled:
            return

        self.qa_errors_total.labels(error_type=error_type).inc()

    def set_cache_hit_ratio(self, ratio: float):
        """
        设置QA缓存命中率

        Args:
            ratio: 命中率 (0.0 - 1.0)
        """
        if not self.enabled:
            return

        self.qa_cache_hit_ratio.set(max(0.0, min(1.0, ratio)))

    # ==================== 检索指标记录方法 ====================

    def record_retrieval(self, time_seconds: float, result_count: int,
                         retrieval_type: str = "hybrid"):
        """
        记录检索操作

        Args:
            time_seconds: 检索时间（秒）
            result_count: 检索结果数量
            retrieval_type: 检索类型 (vector/graph/hybrid)
        """
        if not self.enabled:
            return

        self.retrieval_time_seconds.labels(retrieval_type=retrieval_type).observe(time_seconds)
        self.retrieval_result_count.set(result_count)

    def record_retrieval_fallback(self):
        """记录检索降级"""
        if not self.enabled:
            return

        self.retrieval_fallback_total.inc()

    # ==================== 路由指标记录方法 ====================

    def record_routing(self, time_seconds: float, topology: str = "default"):
        """
        记录路由操作

        Args:
            time_seconds: 路由时间（秒）
            topology: 路由拓扑类型
        """
        if not self.enabled:
            return

        self.routing_time_seconds.observe(time_seconds)
        self.routing_topology_total.labels(topology=topology).inc()

    # ==================== Agent指标记录方法 ====================

    def record_agent_execution(self, steps: int, time_seconds: float,
                               agent_type: str = "default"):
        """
        记录Agent执行

        Args:
            steps: 执行步骤数
            time_seconds: 总耗时（秒）
            agent_type: Agent类型
        """
        if not self.enabled:
            return

        self.agent_steps_count.labels(agent_type=agent_type).observe(steps)
        self.agent_time_seconds.labels(agent_type=agent_type).observe(time_seconds)

    def record_agent_fallback(self):
        """记录Agent降级"""
        if not self.enabled:
            return

        self.agent_fallback_total.inc()

    def set_agent_fallback_ratio(self, ratio: float):
        """
        设置Agent降级率

        Args:
            ratio: 降级率 (0.0 - 1.0)
        """
        if not self.enabled:
            return

        self.agent_fallback_ratio.set(max(0.0, min(1.0, ratio)))

    # ==================== 缓存指标记录方法 ====================

    def record_cache_hit(self, cache_type: str = "qa"):
        """
        记录缓存命中

        Args:
            cache_type: 缓存类型 (qa/vector/embedding)
        """
        if not self.enabled:
            return

        self.cache_hits_total.labels(cache_type=cache_type).inc()

    def record_cache_miss(self, cache_type: str = "qa"):
        """
        记录缓存未命中

        Args:
            cache_type: 缓存类型 (qa/vector/embedding)
        """
        if not self.enabled:
            return

        self.cache_misses_total.labels(cache_type=cache_type).inc()

    def set_cache_entries(self, count: int, cache_type: str = "qa"):
        """
        设置缓存条目总数

        Args:
            count: 缓存条目数
            cache_type: 缓存类型
        """
        if not self.enabled:
            return

        self.cache_entries_total.labels(cache_type=cache_type).set(count)

    def set_cache_hit_ratio(self, ratio: float, cache_type: str = "qa"):
        """
        设置缓存命中率

        Args:
            ratio: 命中率 (0.0 - 1.0)
            cache_type: 缓存类型
        """
        if not self.enabled:
            return

        self.cache_hit_ratio.labels(cache_type=cache_type).set(max(0.0, min(1.0, ratio)))

    def set_hot_questions_count(self, count: int):
        """
        设置热点问题数量

        Args:
            count: 热点问题数
        """
        if not self.enabled:
            return

        self.cache_hot_questions.set(count)

    def set_vector_cache_hit_ratio(self, ratio: float):
        """
        设置向量缓存命中率

        Args:
            ratio: 命中率 (0.0 - 1.0)
        """
        if not self.enabled:
            return

        self.vector_cache_hit_ratio.set(max(0.0, min(1.0, ratio)))

    # ==================== 质量指标记录方法 ====================

    def record_answer_quality(self, score: float):
        """
        记录答案质量评分

        Args:
            score: 质量评分 (0.0 - 1.0)
        """
        if not self.enabled:
            return

        self.answer_quality_score_avg.set(max(0.0, min(1.0, score)))

    def record_bad_case(self, reason: str = "unknown"):
        """
        记录Bad Case

        Args:
            reason: Bad Case原因
        """
        if not self.enabled:
            return

        self.bad_case_total.labels(reason=reason).inc()

    def record_user_rating(self, rating: float):
        """
        记录用户评分

        Args:
            rating: 用户评分
        """
        if not self.enabled:
            return

        self.user_rating_avg.set(rating)
        self.user_rating_total.labels(rating=str(int(rating))).inc()

    # ==================== 导出方法 ====================

    def generate_metrics(self) -> bytes:
        """
        生成Prometheus格式的指标数据

        Returns:
            Prometheus文本格式的指标数据
        """
        if not self.enabled:
            return b"# Prometheus client not available\n"

        return generate_latest(self.registry)

    def get_content_type(self) -> str:
        """
        获取Prometheus指标的Content-Type

        Returns:
            Content-Type字符串
        """
        if not self.enabled:
            return "text/plain"

        return CONTENT_TYPE_LATEST

    def is_enabled(self) -> bool:
        """检查Prometheus是否启用"""
        return self.enabled

    def update_from_metrics_summary(self, summary: Dict[str, Any]):
        """
        从指标摘要字典批量更新Gauge指标

        Args:
            summary: get_metrics_summary() 返回的摘要字典
        """
        if not self.enabled:
            return

        try:
            business = summary.get("business", {})
            if "qa_cache_hit_rate" in business:
                self.set_cache_hit_ratio(business["qa_cache_hit_rate"])

            retrieval = summary.get("retrieval", {})
            if "retrieval_result_count_avg" in retrieval:
                self.retrieval_result_count.set(retrieval["retrieval_result_count_avg"])

            agent = summary.get("agent", {})
            if "agent_fallback_count" in agent and "agent_steps_count" in agent:
                total = agent.get("agent_steps_count", 0)
                fallback = agent.get("agent_fallback_count", 0)
                if total > 0:
                    self.set_agent_fallback_ratio(fallback / total)

            cache = summary.get("cache", {})
            if "cache_entries_total" in cache:
                self.set_cache_entries(cache["cache_entries_total"], "qa")
            if "qa_cache_hit_rate" in cache:
                self.set_cache_hit_ratio(cache["qa_cache_hit_rate"], "qa")
            if "vector_cache_hit_rate" in cache:
                self.set_vector_cache_hit_ratio(cache["vector_cache_hit_rate"])

            quality = summary.get("quality", {})
            if "answer_quality_score_avg" in quality:
                self.record_answer_quality(quality["answer_quality_score_avg"])
            if "user_rating_avg" in quality:
                self.user_rating_avg.set(quality["user_rating_avg"])

            logger.debug("Updated Prometheus gauges from metrics summary")
        except Exception as e:
            logger.error(f"Error updating metrics from summary: {e}")


# ==================== 全局实例 ====================

_exporter: Optional[PrometheusExporter] = None


def get_prometheus_exporter() -> PrometheusExporter:
    """
    获取全局Prometheus导出器单例

    Returns:
        PrometheusExporter实例
    """
    global _exporter
    if _exporter is None:
        _exporter = PrometheusExporter()
    return _exporter


def reset_prometheus_exporter():
    """重置全局Prometheus导出器（主要用于测试）"""
    global _exporter
    _exporter = None
