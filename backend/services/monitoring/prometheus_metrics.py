"""
Prometheus指标导出模块
用于监控缓存命中率和其他系统指标
"""

import logging
from typing import Optional

try:
    from prometheus_client import Counter, Gauge, Histogram, REGISTRY
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False
    logging.warning("prometheus_client not installed. Metrics will not be exported.")

logger = logging.getLogger(__name__)


class MetricsCollector:
    """
    Prometheus指标收集器
    
    管理所有系统监控指标，包括：
    - 缓存命中率
    - QA请求计数
    - 检索性能
    - 系统状态
    """
    
    def __init__(self):
        """初始化指标收集器"""
        self.enabled = PROMETHEUS_AVAILABLE
        
        if not self.enabled:
            logger.info("Prometheus metrics disabled - prometheus_client not available")
            return
        
        # 缓存相关指标
        self._cache_hits_total = Counter(
            'qa_cache_hits_total',
            'Total number of cache hits',
            ['cache_type']
        )
        
        self._cache_misses_total = Counter(
            'qa_cache_misses_total',
            'Total number of cache misses',
            ['cache_type']
        )
        
        self._cache_hit_rate = Gauge(
            'qa_cache_hit_rate',
            'Cache hit rate (percentage)',
            ['cache_type']
        )
        
        self._cache_entries = Gauge(
            'qa_cache_entries_total',
            'Total number of cache entries',
            []
        )
        
        self._cache_hot_questions = Gauge(
            'qa_cache_hot_questions_count',
            'Number of hot questions in cache',
            []
        )
        
        # QA请求指标
        self._qa_requests_total = Counter(
            'qa_requests_total',
            'Total number of QA requests',
            ['query_type', 'database_id']
        )
        
        self._qa_response_time = Histogram(
            'qa_response_time_seconds',
            'QA response time in seconds',
            ['query_type'],
            buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0]
        )
        
        # 检索性能指标
        self._retrieval_requests_total = Counter(
            'qa_retrieval_requests_total',
            'Total number of retrieval requests',
            ['retrieval_type']
        )
        
        self._retrieval_time = Histogram(
            'qa_retrieval_time_seconds',
            'Retrieval time in seconds',
            ['retrieval_type'],
            buckets=[0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
        )
        
        # 路由性能指标
        self._routing_time = Histogram(
            'qa_routing_time_seconds',
            'Query routing time in seconds',
            [],
            buckets=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
        )
        
        logger.info("Prometheus metrics collector initialized successfully")
    
    def update_cache_metrics(self, cache_stats: dict) -> None:
        """
        更新缓存相关指标
        
        Args:
            cache_stats: 缓存统计信息字典
        """
        if not self.enabled:
            return
        
        try:
            # 更新命中率计数器
            hits = cache_stats.get('total_hits', 0)
            misses = cache_stats.get('total_misses', 0)
            
            self._cache_hits_total.labels(cache_type='redis').inc(hits)
            self._cache_misses_total.labels(cache_type='redis').inc(misses)
            
            # 更新命中率百分比
            hit_rate = cache_stats.get('overall_hit_rate', 0.0)
            self._cache_hit_rate.labels(cache_type='redis').set(hit_rate)
            
            # 更新缓存条目数
            entries = cache_stats.get('total_entries', 0)
            self._cache_entries.set(entries)
            
            # 更新热点问题数
            hot_count = len(cache_stats.get('hot_questions', []))
            self._cache_hot_questions.set(hot_count)
            
            logger.debug(f"Updated cache metrics: hits={hits}, misses={misses}, rate={hit_rate}%")
            
        except Exception as e:
            logger.error(f"Error updating cache metrics: {e}")
    
    def record_qa_request(self, query_type: str, database_id: str) -> None:
        """
        记录QA请求
        
        Args:
            query_type: 查询类型 (chat/graph_qa)
            database_id: 知识库ID
        """
        if not self.enabled:
            return
        
        try:
            self._qa_requests_total.labels(
                query_type=query_type,
                database_id=database_id
            ).inc()
        except Exception as e:
            logger.error(f"Error recording QA request: {e}")
    
    def record_qa_response_time(self, query_type: str, duration: float) -> None:
        """
        记录QA响应时间
        
        Args:
            query_type: 查询类型
            duration: 响应时间（秒）
        """
        if not self.enabled:
            return
        
        try:
            self._qa_response_time.labels(query_type=query_type).observe(duration)
        except Exception as e:
            logger.error(f"Error recording QA response time: {e}")
    
    def record_retrieval_request(self, retrieval_type: str) -> None:
        """
        记录检索请求
        
        Args:
            retrieval_type: 检索类型 (vector/graph/hybrid)
        """
        if not self.enabled:
            return
        
        try:
            self._retrieval_requests_total.labels(retrieval_type=retrieval_type).inc()
        except Exception as e:
            logger.error(f"Error recording retrieval request: {e}")
    
    def record_retrieval_time(self, retrieval_type: str, duration: float) -> None:
        """
        记录检索时间
        
        Args:
            retrieval_type: 检索类型
            duration: 检索时间（秒）
        """
        if not self.enabled:
            return
        
        try:
            self._retrieval_time.labels(retrieval_type=retrieval_type).observe(duration)
        except Exception as e:
            logger.error(f"Error recording retrieval time: {e}")
    
    def record_routing_time(self, duration: float) -> None:
        """
        记录路由时间
        
        Args:
            duration: 路由时间（秒）
        """
        if not self.enabled:
            return
        
        try:
            self._routing_time.observe(duration)
        except Exception as e:
            logger.error(f"Error recording routing time: {e}")
    
    def is_enabled(self) -> bool:
        """检查Prometheus是否启用"""
        return self.enabled


# ==================== 全局实例 ====================

_metrics_collector: Optional[MetricsCollector] = None


def setup_prometheus_metrics() -> MetricsCollector:
    """
    初始化并返回全局指标收集器
    
    Returns:
        MetricsCollector实例
    """
    global _metrics_collector
    if _metrics_collector is None:
        _metrics_collector = MetricsCollector()
    return _metrics_collector


def get_metrics_collector() -> MetricsCollector:
    """
    获取全局指标收集器
    
    Returns:
        MetricsCollector实例
    """
    return setup_prometheus_metrics()


def update_cache_metrics(cache_stats: dict) -> None:
    """
    更新缓存指标（便捷函数）
    
    Args:
        cache_stats: 缓存统计信息
    """
    collector = get_metrics_collector()
    collector.update_cache_metrics(cache_stats)