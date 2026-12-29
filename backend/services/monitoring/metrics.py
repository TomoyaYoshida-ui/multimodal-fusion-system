"""
监控指标收集模块

提供完整的系统监控指标体系，包括：
- 业务指标（请求数、延迟、错误率、缓存命中率）
- 检索指标（检索时间、结果数量、降级次数）
- 路由指标（路由时间、拓扑分布）
- Agent指标（步骤数、耗时、降级次数）
- 缓存指标（命中、未命中、条目数、向量缓存命中率）
- 质量指标（答案质量评分、Bad Case、用户评分）

支持Prometheus指标导出（如果prometheus_client可用）。
"""

import logging
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

try:
    from prometheus_client import Counter, Gauge, Histogram, REGISTRY
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False

logger = logging.getLogger(__name__)


class MetricsCollector:
    """
    监控指标收集器

    管理所有系统监控指标，支持内存统计和Prometheus导出。
    """

    def __init__(self):
        """初始化指标收集器"""
        self.prometheus_enabled = PROMETHEUS_AVAILABLE

        # ==================== 内存统计指标 ====================

        # 业务指标
        self._qa_requests_total = 0
        self._qa_latency_sum = 0.0
        self._qa_latency_count = 0
        self._qa_latency_buckets: Dict[float, int] = defaultdict(int)
        self._qa_error_total: Dict[str, int] = defaultdict(int)
        self._qa_cache_hits = 0
        self._qa_cache_misses = 0

        # 检索指标
        self._retrieval_time_sum = 0.0
        self._retrieval_time_count = 0
        self._retrieval_result_count_sum = 0
        self._retrieval_result_count_count = 0
        self._retrieval_fallback_count = 0

        # 路由指标
        self._routing_time_sum = 0.0
        self._routing_time_count = 0
        self._routing_topology_count: Dict[str, int] = defaultdict(int)

        # Agent指标
        self._agent_steps_count_sum = 0
        self._agent_steps_count_count = 0
        self._agent_time_sum = 0.0
        self._agent_time_count = 0
        self._agent_fallback_count = 0

        # 缓存指标
        self._cache_hits_total: Dict[str, int] = defaultdict(int)
        self._cache_misses_total: Dict[str, int] = defaultdict(int)
        self._cache_entries_total = 0
        self._vector_cache_hits = 0
        self._vector_cache_misses = 0

        # 质量指标
        self._answer_quality_score_sum = 0.0
        self._answer_quality_score_count = 0
        self._bad_case_count = 0
        self._user_rating_sum = 0.0
        self._user_rating_count = 0

        # 直方图桶定义
        self._latency_buckets = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, float('inf')]
        self._retrieval_buckets = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, float('inf')]
        self._routing_buckets = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, float('inf')]

        # ==================== Prometheus指标 ====================

        if self.prometheus_enabled:
            self._init_prometheus_metrics()
        else:
            logger.info("Prometheus metrics disabled - prometheus_client not available")

    def _init_prometheus_metrics(self):
        """初始化Prometheus指标"""
        # 业务指标
        self._prom_qa_requests_total = Counter(
            'qa_requests_total',
            'Total number of QA requests',
            ['route', 'status']
        )

        self._prom_qa_latency_seconds = Histogram(
            'qa_latency_seconds',
            'QA response time in seconds',
            ['route'],
            buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0]
        )

        self._prom_qa_error_total = Counter(
            'qa_error_total',
            'Total number of QA errors',
            ['error_type']
        )

        self._prom_qa_cache_hit_rate = Gauge(
            'qa_cache_hit_rate',
            'QA cache hit rate',
            []
        )

        # 检索指标
        self._prom_retrieval_time_seconds = Histogram(
            'retrieval_time_seconds',
            'Retrieval time in seconds',
            buckets=[0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
        )

        self._prom_retrieval_result_count = Gauge(
            'retrieval_result_count',
            'Average number of retrieval results',
            []
        )

        self._prom_retrieval_fallback_count = Counter(
            'retrieval_fallback_count',
            'Total number of retrieval fallbacks',
            []
        )

        # 路由指标
        self._prom_routing_time_seconds = Histogram(
            'routing_time_seconds',
            'Query routing time in seconds',
            buckets=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
        )

        self._prom_routing_topology_count = Counter(
            'routing_topology_count',
            'Count of each routing topology',
            ['topology']
        )

        # Agent指标
        self._prom_agent_steps_count = Histogram(
            'agent_steps_count',
            'Number of steps per agent execution',
            buckets=[1, 3, 5, 10, 20, 50]
        )

        self._prom_agent_time_seconds = Histogram(
            'agent_time_seconds',
            'Total agent execution time in seconds',
            buckets=[1.0, 5.0, 10.0, 30.0, 60.0, 120.0]
        )

        self._prom_agent_fallback_count = Counter(
            'agent_fallback_count',
            'Total number of agent fallbacks',
            []
        )

        # 缓存指标
        self._prom_cache_hits_total = Counter(
            'cache_hits_total',
            'Total number of cache hits',
            ['cache_type']
        )

        self._prom_cache_misses_total = Counter(
            'cache_misses_total',
            'Total number of cache misses',
            ['cache_type']
        )

        self._prom_cache_entries_total = Gauge(
            'cache_entries_total',
            'Total number of cache entries',
            []
        )

        self._prom_vector_cache_hit_rate = Gauge(
            'vector_cache_hit_rate',
            'Vector cache hit rate',
            []
        )

        # 质量指标
        self._prom_answer_quality_score_avg = Gauge(
            'answer_quality_score_avg',
            'Average answer quality score',
            []
        )

        self._prom_bad_case_count = Counter(
            'bad_case_count',
            'Total number of bad cases',
            []
        )

        self._prom_user_rating_avg = Gauge(
            'user_rating_avg',
            'Average user rating',
            []
        )

        logger.info("Prometheus metrics initialized successfully")

    # ==================== 业务指标记录方法 ====================

    def record_request(self, latency: float, success: bool = True,
                       route: str = "default", cache_hit: bool = False):
        """
        记录QA请求

        Args:
            latency: 请求延迟（秒）
            success: 是否成功
            route: 路由类型
            cache_hit: 是否缓存命中
        """
        self._qa_requests_total += 1
        self._qa_latency_sum += latency
        self._qa_latency_count += 1

        for bucket in self._latency_buckets:
            if latency <= bucket:
                self._qa_latency_buckets[bucket] += 1
                break

        if not success:
            self._qa_error_total["unknown"] += 1

        if cache_hit:
            self._qa_cache_hits += 1
        else:
            self._qa_cache_misses += 1

        if self.prometheus_enabled:
            status = "success" if success else "error"
            self._prom_qa_requests_total.labels(route=route, status=status).inc()
            self._prom_qa_latency_seconds.labels(route=route).observe(latency)
            self._update_prometheus_cache_rate()

    def record_error(self, error_type: str):
        """
        记录错误

        Args:
            error_type: 错误类型
        """
        self._qa_error_total[error_type] += 1

        if self.prometheus_enabled:
            self._prom_qa_error_total.labels(error_type=error_type).inc()

    # ==================== 检索指标记录方法 ====================

    def record_retrieval(self, time_seconds: float, result_count: int):
        """
        记录检索操作

        Args:
            time_seconds: 检索时间（秒）
            result_count: 检索结果数量
        """
        self._retrieval_time_sum += time_seconds
        self._retrieval_time_count += 1
        self._retrieval_result_count_sum += result_count
        self._retrieval_result_count_count += 1

        if self.prometheus_enabled:
            self._prom_retrieval_time_seconds.observe(time_seconds)

    def record_retrieval_fallback(self):
        """记录检索降级"""
        self._retrieval_fallback_count += 1

        if self.prometheus_enabled:
            self._prom_retrieval_fallback_count.inc()

    # ==================== 路由指标记录方法 ====================

    def record_routing(self, time_seconds: float, topology: str = "default"):
        """
        记录路由操作

        Args:
            time_seconds: 路由时间（秒）
            topology: 路由拓扑类型
        """
        self._routing_time_sum += time_seconds
        self._routing_time_count += 1
        self._routing_topology_count[topology] += 1

        if self.prometheus_enabled:
            self._prom_routing_time_seconds.observe(time_seconds)
            self._prom_routing_topology_count.labels(topology=topology).inc()

    # ==================== Agent指标记录方法 ====================

    def record_agent_execution(self, steps: int, time_seconds: float):
        """
        记录Agent执行

        Args:
            steps: 执行步骤数
            time_seconds: 总耗时（秒）
        """
        self._agent_steps_count_sum += steps
        self._agent_steps_count_count += 1
        self._agent_time_sum += time_seconds
        self._agent_time_count += 1

        if self.prometheus_enabled:
            self._prom_agent_steps_count.observe(steps)
            self._prom_agent_time_seconds.observe(time_seconds)

    def record_agent_fallback(self):
        """记录Agent降级"""
        self._agent_fallback_count += 1

        if self.prometheus_enabled:
            self._prom_agent_fallback_count.inc()

    # ==================== 缓存指标记录方法 ====================

    def record_cache_hit(self, cache_type: str = "qa"):
        """
        记录缓存命中

        Args:
            cache_type: 缓存类型
        """
        self._cache_hits_total[cache_type] += 1
        if cache_type == "vector":
            self._vector_cache_hits += 1

        if self.prometheus_enabled:
            self._prom_cache_hits_total.labels(cache_type=cache_type).inc()
            self._update_prometheus_cache_rates()

    def record_cache_miss(self, cache_type: str = "qa"):
        """
        记录缓存未命中

        Args:
            cache_type: 缓存类型
        """
        self._cache_misses_total[cache_type] += 1
        if cache_type == "vector":
            self._vector_cache_misses += 1

        if self.prometheus_enabled:
            self._prom_cache_misses_total.labels(cache_type=cache_type).inc()
            self._update_prometheus_cache_rates()

    def set_cache_entries(self, count: int):
        """
        设置缓存条目总数

        Args:
            count: 缓存条目数
        """
        self._cache_entries_total = count

        if self.prometheus_enabled:
            self._prom_cache_entries_total.set(count)

    def _update_prometheus_cache_rate(self):
        """更新Prometheus QA缓存命中率"""
        total = self._qa_cache_hits + self._qa_cache_misses
        hit_rate = self._qa_cache_hits / total if total > 0 else 0.0
        self._prom_qa_cache_hit_rate.set(hit_rate)

    def _update_prometheus_cache_rates(self):
        """更新Prometheus缓存命中率指标"""
        total = self._qa_cache_hits + self._qa_cache_misses
        hit_rate = self._qa_cache_hits / total if total > 0 else 0.0
        self._prom_qa_cache_hit_rate.set(hit_rate)

        vec_total = self._vector_cache_hits + self._vector_cache_misses
        vec_hit_rate = self._vector_cache_hits / vec_total if vec_total > 0 else 0.0
        self._prom_vector_cache_hit_rate.set(vec_hit_rate)

    # ==================== 质量指标记录方法 ====================

    def record_answer_quality(self, score: float):
        """
        记录答案质量评分

        Args:
            score: 质量评分 (0.0 - 1.0)
        """
        self._answer_quality_score_sum += score
        self._answer_quality_score_count += 1

        if self.prometheus_enabled:
            avg = self._answer_quality_score_sum / self._answer_quality_score_count
            self._prom_answer_quality_score_avg.set(avg)

    def record_bad_case(self):
        """记录Bad Case"""
        self._bad_case_count += 1

        if self.prometheus_enabled:
            self._prom_bad_case_count.inc()

    def record_user_rating(self, rating: float):
        """
        记录用户评分

        Args:
            rating: 用户评分
        """
        self._user_rating_sum += rating
        self._user_rating_count += 1

        if self.prometheus_enabled:
            avg = self._user_rating_sum / self._user_rating_count
            self._prom_user_rating_avg.set(avg)

    # ==================== 指标导出方法 ====================

    def get_metrics_summary(self) -> Dict[str, Any]:
        """
        获取指标摘要

        Returns:
            包含所有指标摘要的字典
        """
        total_requests = self._qa_requests_total
        total_errors = sum(self._qa_error_total.values())
        error_rate = total_errors / total_requests if total_requests > 0 else 0.0

        avg_latency = (
            self._qa_latency_sum / self._qa_latency_count
            if self._qa_latency_count > 0
            else 0.0
        )

        cache_total = self._qa_cache_hits + self._qa_cache_misses
        cache_hit_rate = (
            self._qa_cache_hits / cache_total if cache_total > 0 else 0.0
        )

        avg_retrieval_time = (
            self._retrieval_time_sum / self._retrieval_time_count
            if self._retrieval_time_count > 0
            else 0.0
        )

        avg_retrieval_results = (
            self._retrieval_result_count_sum / self._retrieval_result_count_count
            if self._retrieval_result_count_count > 0
            else 0.0
        )

        avg_routing_time = (
            self._routing_time_sum / self._routing_time_count
            if self._routing_time_count > 0
            else 0.0
        )

        avg_agent_steps = (
            self._agent_steps_count_sum / self._agent_steps_count_count
            if self._agent_steps_count_count > 0
            else 0.0
        )

        avg_agent_time = (
            self._agent_time_sum / self._agent_time_count
            if self._agent_time_count > 0
            else 0.0
        )

        avg_quality_score = (
            self._answer_quality_score_sum / self._answer_quality_score_count
            if self._answer_quality_score_count > 0
            else 0.0
        )

        avg_user_rating = (
            self._user_rating_sum / self._user_rating_count
            if self._user_rating_count > 0
            else 0.0
        )

        vector_cache_total = self._vector_cache_hits + self._vector_cache_misses
        vector_cache_hit_rate = (
            self._vector_cache_hits / vector_cache_total
            if vector_cache_total > 0
            else 0.0
        )

        return {
            "business": {
                "qa_requests_total": total_requests,
                "qa_latency_avg_seconds": avg_latency,
                "qa_error_total": total_errors,
                "qa_error_rate": error_rate,
                "qa_cache_hit_rate": cache_hit_rate,
                "qa_cache_hits": self._qa_cache_hits,
                "qa_cache_misses": self._qa_cache_misses,
                "error_types": dict(self._qa_error_total),
            },
            "retrieval": {
                "retrieval_time_avg_seconds": avg_retrieval_time,
                "retrieval_time_count": self._retrieval_time_count,
                "retrieval_result_count_avg": avg_retrieval_results,
                "retrieval_fallback_count": self._retrieval_fallback_count,
            },
            "routing": {
                "routing_time_avg_seconds": avg_routing_time,
                "routing_time_count": self._routing_time_count,
                "routing_topology_count": dict(self._routing_topology_count),
            },
            "agent": {
                "agent_steps_avg": avg_agent_steps,
                "agent_steps_count": self._agent_steps_count_count,
                "agent_time_avg_seconds": avg_agent_time,
                "agent_fallback_count": self._agent_fallback_count,
            },
            "cache": {
                "cache_hits_total": dict(self._cache_hits_total),
                "cache_misses_total": dict(self._cache_misses_total),
                "cache_entries_total": self._cache_entries_total,
                "vector_cache_hit_rate": vector_cache_hit_rate,
                "qa_cache_hit_rate": cache_hit_rate,
            },
            "quality": {
                "answer_quality_score_avg": avg_quality_score,
                "answer_quality_score_count": self._answer_quality_score_count,
                "bad_case_count": self._bad_case_count,
                "user_rating_avg": avg_user_rating,
                "user_rating_count": self._user_rating_count,
            },
        }

    def reset_metrics(self):
        """重置所有指标"""
        # 业务指标
        self._qa_requests_total = 0
        self._qa_latency_sum = 0.0
        self._qa_latency_count = 0
        self._qa_latency_buckets = defaultdict(int)
        self._qa_error_total = defaultdict(int)
        self._qa_cache_hits = 0
        self._qa_cache_misses = 0

        # 检索指标
        self._retrieval_time_sum = 0.0
        self._retrieval_time_count = 0
        self._retrieval_result_count_sum = 0
        self._retrieval_result_count_count = 0
        self._retrieval_fallback_count = 0

        # 路由指标
        self._routing_time_sum = 0.0
        self._routing_time_count = 0
        self._routing_topology_count = defaultdict(int)

        # Agent指标
        self._agent_steps_count_sum = 0
        self._agent_steps_count_count = 0
        self._agent_time_sum = 0.0
        self._agent_time_count = 0
        self._agent_fallback_count = 0

        # 缓存指标
        self._cache_hits_total = defaultdict(int)
        self._cache_misses_total = defaultdict(int)
        self._cache_entries_total = 0
        self._vector_cache_hits = 0
        self._vector_cache_misses = 0

        # 质量指标
        self._answer_quality_score_sum = 0.0
        self._answer_quality_score_count = 0
        self._bad_case_count = 0
        self._user_rating_sum = 0.0
        self._user_rating_count = 0

        logger.info("All metrics have been reset")

    def is_prometheus_enabled(self) -> bool:
        """检查Prometheus是否启用"""
        return self.prometheus_enabled


# ==================== 全局实例 ====================

_metrics_collector: Optional[MetricsCollector] = None


def get_metrics_collector() -> MetricsCollector:
    """
    获取全局指标收集器单例

    Returns:
        MetricsCollector实例
    """
    global _metrics_collector
    if _metrics_collector is None:
        _metrics_collector = MetricsCollector()
    return _metrics_collector


def reset_global_metrics():
    """重置全局指标收集器（主要用于测试）"""
    global _metrics_collector
    _metrics_collector = None
