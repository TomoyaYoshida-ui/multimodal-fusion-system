"""
数据库查询性能测试

验证数据库查询性能优化效果：
- 文件元数据查询缓存
- 分页查询
- 查询性能监控
- LRU缓存功能
"""

import asyncio
import time
import pytest
import uuid
from typing import List, Set

from services.monitoring.db_performance import (
    DBPerformanceMonitor,
    LRUCache,
    TimedContext,
    get_db_perf_monitor,
    SLOW_QUERY_THRESHOLD_MS,
)
from services.search.result_enrichment import (
    load_file_map,
    invalidate_file_metadata_cache,
    get_file_metadata_cache_stats,
)
from services.evaluation.feedback_service import FeedbackService, get_feedback_service
from services.evaluation.bad_case_service import BadCaseService, get_bad_case_service
from services.evaluation.models import BadCaseStatus, IssueType, SeverityLevel


class TestDBPerformanceMonitor:
    """数据库性能监控器测试"""

    def test_monitor_singleton(self):
        """测试单例模式"""
        monitor1 = get_db_perf_monitor()
        monitor2 = get_db_perf_monitor()
        assert monitor1 is monitor2

    def test_record_query(self):
        """测试记录查询"""
        monitor = DBPerformanceMonitor()
        monitor.record_query("test_type", 50.0, "test query")

        summary = monitor.get_metrics_summary()
        assert summary["overall"]["total_queries"] == 1
        assert summary["overall"]["slow_query_count"] == 0
        assert summary["by_query_type"]["test_type"]["total_count"] == 1

    def test_slow_query_detection(self):
        """测试慢查询检测"""
        monitor = DBPerformanceMonitor()
        slow_duration = SLOW_QUERY_THRESHOLD_MS + 10
        monitor.record_query("test_slow", slow_duration, "slow query")

        summary = monitor.get_metrics_summary()
        assert summary["overall"]["slow_query_count"] == 1
        assert summary["by_query_type"]["test_slow"]["slow_count"] == 1

        slow_queries = monitor.get_slow_queries()
        assert len(slow_queries) == 1
        assert slow_queries[0]["query_type"] == "test_slow"

    def test_error_recording(self):
        """测试错误记录"""
        monitor = DBPerformanceMonitor()
        monitor.record_query("test_error", 10.0, "error query", is_error=True)

        summary = monitor.get_metrics_summary()
        assert summary["overall"]["error_count"] == 1
        assert summary["by_query_type"]["test_error"]["error_count"] == 1

    def test_cache_hit_miss_tracking(self):
        """测试缓存命中/未命中追踪"""
        monitor = DBPerformanceMonitor()
        monitor.record_cache_hit("test_cache")
        monitor.record_cache_hit("test_cache")
        monitor.record_cache_miss("test_cache")

        assert monitor.get_cache_hit_rate("test_cache") == pytest.approx(2 / 3, rel=1e-6)

        summary = monitor.get_metrics_summary()
        assert summary["cache_stats"]["test_cache"]["hits"] == 2
        assert summary["cache_stats"]["test_cache"]["misses"] == 1

    def test_reset_metrics(self):
        """测试重置指标"""
        monitor = DBPerformanceMonitor()
        monitor.record_query("test", 10.0, "test")
        monitor.record_cache_hit("test")

        monitor.reset_metrics()

        summary = monitor.get_metrics_summary()
        assert summary["overall"]["total_queries"] == 0
        assert summary["cache_stats"] == {}


class TestLRUCache:
    """LRU缓存测试"""

    def test_basic_set_get(self):
        """测试基本的设置和获取"""
        cache = LRUCache(max_size=100, ttl_seconds=60, cache_name="test")
        cache.set("key1", "value1")
        assert cache.get("key1") == "value1"

    def test_cache_miss(self):
        """测试缓存未命中"""
        cache = LRUCache(max_size=100, ttl_seconds=60, cache_name="test")
        assert cache.get("nonexistent") is None

    def test_max_size_eviction(self):
        """测试最大容量淘汰"""
        cache = LRUCache(max_size=3, ttl_seconds=60, cache_name="test")
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        cache.set("key3", "value3")
        cache.set("key4", "value4")

        assert cache.size() == 3
        assert cache.get("key1") is None
        assert cache.get("key4") == "value4"

    def test_ttl_expiration(self):
        """测试TTL过期"""
        cache = LRUCache(max_size=100, ttl_seconds=0.01, cache_name="test")
        cache.set("key1", "value1")
        assert cache.get("key1") == "value1"

        time.sleep(0.02)
        assert cache.get("key1") is None

    def test_invalidate(self):
        """测试使缓存失效"""
        cache = LRUCache(max_size=100, ttl_seconds=60, cache_name="test")
        cache.set("key1", "value1")
        cache.invalidate("key1")
        assert cache.get("key1") is None

    def test_clear(self):
        """测试清空缓存"""
        cache = LRUCache(max_size=100, ttl_seconds=60, cache_name="test")
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        cache.clear()
        assert cache.size() == 0

    def test_cache_stats(self):
        """测试缓存统计"""
        cache = LRUCache(max_size=100, ttl_seconds=60, cache_name="test_stats")
        cache.set("key1", "value1")
        cache.get("key1")
        cache.get("nonexistent")

        stats = cache.get_stats()
        assert stats["size"] == 1
        assert stats["max_size"] == 100
        assert 0 <= stats["hit_rate"] <= 1


class TestTimedContext:
    """计时上下文管理器测试"""

    def test_timed_context(self):
        """测试计时上下文"""
        monitor = DBPerformanceMonitor()

        with TimedContext("test_context", "test query") as timer:
            time.sleep(0.01)
            timer.set_result_count(10)

        summary = monitor.get_metrics_summary()
        assert summary["overall"]["total_queries"] >= 1

    def test_timed_context_with_error(self):
        """测试发生错误时的计时上下文"""
        monitor = DBPerformanceMonitor()

        try:
            with TimedContext("test_error_context", "error test"):
                raise ValueError("test error")
        except ValueError:
            pass

        summary = monitor.get_metrics_summary()
        assert summary["overall"]["error_count"] >= 1


class TestFileMetadataCache:
    """文件元数据缓存测试"""

    @pytest.mark.asyncio
    async def test_load_file_map_empty(self):
        """测试空文件ID集合"""
        invalidate_file_metadata_cache()
        result = await load_file_map(set())
        assert result == {}

    @pytest.mark.asyncio
    async def test_cache_stats(self):
        """测试缓存统计"""
        invalidate_file_metadata_cache()
        stats = get_file_metadata_cache_stats()
        assert "size" in stats
        assert "max_size" in stats
        assert "hit_rate" in stats


class TestFeedbackServicePerformance:
    """反馈服务性能测试"""

    @pytest.mark.asyncio
    async def test_get_feedback_by_session_pagination(self):
        """测试会话反馈的分页查询"""
        service = get_feedback_service()

        feedback_list, total = await service.get_feedback_by_session(
            session_id=str(uuid.uuid4()),
            page=1,
            page_size=10,
        )
        assert isinstance(feedback_list, list)
        assert isinstance(total, int)
        assert len(feedback_list) <= 10

    @pytest.mark.asyncio
    async def test_get_feedback_list_pagination(self):
        """测试反馈列表的分页查询"""
        service = get_feedback_service()

        feedback_list, total = await service.get_feedback_list(
            page=1,
            page_size=20,
        )
        assert isinstance(feedback_list, list)
        assert isinstance(total, int)
        assert len(feedback_list) <= 20

    @pytest.mark.asyncio
    async def test_get_feedback_list_with_filters(self):
        """测试带过滤条件的反馈列表查询"""
        service = get_feedback_service()

        feedback_list, total = await service.get_feedback_list(
            rating=5,
            is_resolved=False,
            page=1,
            page_size=10,
        )
        assert isinstance(feedback_list, list)
        assert isinstance(total, int)

    @pytest.mark.asyncio
    async def test_feedback_stats_caching(self):
        """测试反馈统计缓存"""
        service = get_feedback_service()

        stats1 = await service.get_feedback_stats()
        stats2 = await service.get_feedback_stats()

        assert "total_feedback" in stats1
        assert "average_rating" in stats1
        assert "rating_distribution" in stats1
        assert stats1["total_feedback"] == stats2["total_feedback"]


class TestBadCaseServicePerformance:
    """Bad Case服务性能测试"""

    @pytest.mark.asyncio
    async def test_get_bad_cases_pagination(self):
        """测试Bad Case分页查询"""
        service = get_bad_case_service()

        bad_cases, total = await service.get_bad_cases(
            page=1,
            page_size=20,
        )
        assert isinstance(bad_cases, list)
        assert isinstance(total, int)
        assert len(bad_cases) <= 20

    @pytest.mark.asyncio
    async def test_get_bad_cases_with_filters(self):
        """测试带过滤条件的Bad Case查询"""
        service = get_bad_case_service()

        bad_cases, total = await service.get_bad_cases(
            status=BadCaseStatus.NEW,
            severity=SeverityLevel.HIGH,
            issue_type=IssueType.HALLUCINATION,
            page=1,
            page_size=10,
        )
        assert isinstance(bad_cases, list)
        assert isinstance(total, int)

    @pytest.mark.asyncio
    async def test_bad_case_stats_caching(self):
        """测试Bad Case统计缓存"""
        service = get_bad_case_service()

        stats1 = await service.get_bad_case_stats()
        stats2 = await service.get_bad_case_stats()

        assert "total" in stats1
        assert "new_count" in stats1
        assert "status_distribution" in stats1
        assert stats1["total"] == stats2["total"]


class TestPerformanceBenchmark:
    """性能基准测试"""

    @pytest.mark.asyncio
    async def test_lru_cache_vs_no_cache(self):
        """对比有缓存和无缓存的性能差异"""
        cache = LRUCache(max_size=1000, ttl_seconds=60, cache_name="benchmark")

        for i in range(100):
            cache.set(f"key_{i}", f"value_{i}")

        n_iterations = 1000

        start = time.time()
        for i in range(n_iterations):
            cache.get(f"key_{i % 100}")
        cached_time = time.time() - start

        start = time.time()
        for i in range(n_iterations):
            pass
        overhead_time = time.time() - start

        assert cached_time > 0
        logger = __import__("logging").getLogger(__name__)
        logger.info(f"LRU cache lookup: {cached_time * 1000:.2f}ms for {n_iterations} iterations")

    def test_monitor_overhead(self):
        """测试监控器的性能开销"""
        monitor = DBPerformanceMonitor()
        n_iterations = 1000

        start = time.time()
        for i in range(n_iterations):
            monitor.record_query("benchmark", 1.0, f"query_{i}")
        total_time = time.time() - start

        avg_time_ms = (total_time / n_iterations) * 1000
        logger = __import__("logging").getLogger(__name__)
        logger.info(f"Monitor overhead: {avg_time_ms:.4f}ms per record (avg)")

        assert avg_time_ms < 1.0
