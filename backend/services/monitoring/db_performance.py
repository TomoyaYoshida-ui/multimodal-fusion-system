"""
数据库查询性能监控模块

提供数据库查询性能监控功能：
- 慢查询记录（>100ms）
- 查询次数和平均耗时统计
- 按查询类型分类统计
- 内存缓存命中率统计
"""

import time
import logging
import threading
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional
from functools import wraps

logger = logging.getLogger(__name__)

SLOW_QUERY_THRESHOLD_MS = 100


class QueryMetrics:
    """查询指标统计"""

    def __init__(self):
        self.total_count = 0
        self.total_time_ms = 0.0
        self.slow_count = 0
        self.error_count = 0
        self.min_time_ms = float('inf')
        self.max_time_ms = 0.0

    def record(self, duration_ms: float, is_error: bool = False):
        self.total_count += 1
        self.total_time_ms += duration_ms
        if is_error:
            self.error_count += 1
        if duration_ms > SLOW_QUERY_THRESHOLD_MS:
            self.slow_count += 1
        if duration_ms < self.min_time_ms:
            self.min_time_ms = duration_ms
        if duration_ms > self.max_time_ms:
            self.max_time_ms = duration_ms

    @property
    def avg_time_ms(self) -> float:
        if self.total_count == 0:
            return 0.0
        return self.total_time_ms / self.total_count

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_count": self.total_count,
            "total_time_ms": round(self.total_time_ms, 2),
            "avg_time_ms": round(self.avg_time_ms, 2),
            "slow_count": self.slow_count,
            "error_count": self.error_count,
            "min_time_ms": round(self.min_time_ms, 2) if self.min_time_ms != float('inf') else 0,
            "max_time_ms": round(self.max_time_ms, 2),
        }


class SlowQueryRecord:
    """慢查询记录"""

    def __init__(
        self,
        query_type: str,
        query_desc: str,
        duration_ms: float,
        timestamp: float,
    ):
        self.query_type = query_type
        self.query_desc = query_desc
        self.duration_ms = duration_ms
        self.timestamp = timestamp

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_type": self.query_type,
            "query_desc": self.query_desc,
            "duration_ms": round(self.duration_ms, 2),
            "timestamp": self.timestamp,
        }


class DBPerformanceMonitor:
    """数据库性能监控器"""

    def __init__(self, max_slow_queries: int = 100):
        self._lock = threading.Lock()
        self._query_metrics: Dict[str, QueryMetrics] = defaultdict(QueryMetrics)
        self._slow_queries: List[SlowQueryRecord] = []
        self._max_slow_queries = max_slow_queries
        self._cache_hits: Dict[str, int] = defaultdict(int)
        self._cache_misses: Dict[str, int] = defaultdict(int)

    def record_query(
        self,
        query_type: str,
        duration_ms: float,
        query_desc: str = "",
        is_error: bool = False,
    ):
        """
        记录查询性能

        Args:
            query_type: 查询类型（如 "file_metadata", "feedback", "bad_case"）
            duration_ms: 耗时（毫秒）
            query_desc: 查询描述
            is_error: 是否出错
        """
        with self._lock:
            self._query_metrics[query_type].record(duration_ms, is_error)

            if duration_ms > SLOW_QUERY_THRESHOLD_MS:
                slow_record = SlowQueryRecord(
                    query_type=query_type,
                    query_desc=query_desc,
                    duration_ms=duration_ms,
                    timestamp=time.time(),
                )
                self._slow_queries.append(slow_record)
                if len(self._slow_queries) > self._max_slow_queries:
                    self._slow_queries = self._slow_queries[-self._max_slow_queries:]

                logger.warning(
                    f"Slow query detected: {query_type} - {duration_ms:.2f}ms - {query_desc[:100]}"
                )

    def record_cache_hit(self, cache_name: str):
        """记录缓存命中"""
        with self._lock:
            self._cache_hits[cache_name] += 1

    def record_cache_miss(self, cache_name: str):
        """记录缓存未命中"""
        with self._lock:
            self._cache_misses[cache_name] += 1

    def get_cache_hit_rate(self, cache_name: str) -> float:
        """获取缓存命中率"""
        with self._lock:
            hits = self._cache_hits.get(cache_name, 0)
            misses = self._cache_misses.get(cache_name, 0)
            total = hits + misses
            return hits / total if total > 0 else 0.0

    def get_metrics_summary(self) -> Dict[str, Any]:
        """获取所有指标摘要"""
        with self._lock:
            query_types = {}
            total_queries = 0
            total_time = 0.0
            total_slow = 0
            total_errors = 0

            for qtype, metrics in self._query_metrics.items():
                query_types[qtype] = metrics.to_dict()
                total_queries += metrics.total_count
                total_time += metrics.total_time_ms
                total_slow += metrics.slow_count
                total_errors += metrics.error_count

            cache_stats = {}
            all_cache_keys = set(list(self._cache_hits.keys()) + list(self._cache_misses.keys()))
            for cache_name in all_cache_keys:
                hits = self._cache_hits.get(cache_name, 0)
                misses = self._cache_misses.get(cache_name, 0)
                total = hits + misses
                cache_stats[cache_name] = {
                    "hits": hits,
                    "misses": misses,
                    "hit_rate": hits / total if total > 0 else 0.0,
                }

            return {
                "overall": {
                    "total_queries": total_queries,
                    "total_time_ms": round(total_time, 2),
                    "avg_time_ms": round(total_time / total_queries, 2) if total_queries > 0 else 0,
                    "slow_query_count": total_slow,
                    "error_count": total_errors,
                },
                "by_query_type": query_types,
                "slow_queries": [sq.to_dict() for sq in self._slow_queries[-20:]],
                "cache_stats": cache_stats,
            }

    def get_slow_queries(self, limit: int = 20) -> List[Dict[str, Any]]:
        """获取最近的慢查询"""
        with self._lock:
            return [sq.to_dict() for sq in self._slow_queries[-limit:]]

    def reset_metrics(self):
        """重置所有指标"""
        with self._lock:
            self._query_metrics.clear()
            self._slow_queries.clear()
            self._cache_hits.clear()
            self._cache_misses.clear()


_db_perf_monitor: Optional[DBPerformanceMonitor] = None


def get_db_perf_monitor() -> DBPerformanceMonitor:
    """获取数据库性能监控器单例"""
    global _db_perf_monitor
    if _db_perf_monitor is None:
        _db_perf_monitor = DBPerformanceMonitor()
    return _db_perf_monitor


def monitor_query(query_type: str, query_desc: str = ""):
    """
    查询监控装饰器

    用于异步函数的性能监控

    Args:
        query_type: 查询类型
        query_desc: 查询描述模板（可包含函数参数占位符）
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            monitor = get_db_perf_monitor()
            start_time = time.time()
            is_error = False
            try:
                result = await func(*args, **kwargs)
                return result
            except Exception:
                is_error = True
                raise
            finally:
                duration_ms = (time.time() - start_time) * 1000
                desc = query_desc.format(*args, **kwargs) if query_desc else func.__name__
                monitor.record_query(query_type, duration_ms, desc, is_error)

        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            monitor = get_db_perf_monitor()
            start_time = time.time()
            is_error = False
            try:
                result = func(*args, **kwargs)
                return result
            except Exception:
                is_error = True
                raise
            finally:
                duration_ms = (time.time() - start_time) * 1000
                desc = query_desc.format(*args, **kwargs) if query_desc else func.__name__
                monitor.record_query(query_type, duration_ms, desc, is_error)

        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper

    return decorator


class TimedContext:
    """
    查询计时上下文管理器

    Usage:
        with TimedContext("file_metadata", "load_file_map") as timer:
            result = await do_query()
            timer.set_result_count(len(result))
    """

    def __init__(self, query_type: str, query_desc: str = ""):
        self.query_type = query_type
        self.query_desc = query_desc
        self.start_time = 0.0
        self._monitor = get_db_perf_monitor()
        self.result_count = 0

    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        duration_ms = (time.time() - self.start_time) * 1000
        is_error = exc_type is not None
        desc = f"{self.query_desc} (results: {self.result_count})" if self.result_count else self.query_desc
        self._monitor.record_query(self.query_type, duration_ms, desc, is_error)
        return False

    def set_result_count(self, count: int):
        self.result_count = count


class LRUCache:
    """
    简单的 LRU 内存缓存

    带有性能监控集成
    """

    def __init__(self, max_size: int = 1000, ttl_seconds: int = 300, cache_name: str = "default"):
        self._cache: Dict[str, tuple] = {}
        self._max_size = max_size
        self._ttl_seconds = ttl_seconds
        self._cache_name = cache_name
        self._lock = threading.Lock()
        self._monitor = get_db_perf_monitor()

    def get(self, key: str) -> Optional[Any]:
        """获取缓存值"""
        with self._lock:
            if key in self._cache:
                value, timestamp = self._cache[key]
                if time.time() - timestamp < self._ttl_seconds:
                    self._monitor.record_cache_hit(self._cache_name)
                    return value
                else:
                    del self._cache[key]
                    self._monitor.record_cache_miss(self._cache_name)
                    return None
            self._monitor.record_cache_miss(self._cache_name)
            return None

    def set(self, key: str, value: Any):
        """设置缓存值"""
        with self._lock:
            if len(self._cache) >= self._max_size:
                oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][1])
                del self._cache[oldest_key]
            self._cache[key] = (value, time.time())

    def invalidate(self, key: str):
        """使缓存失效"""
        with self._lock:
            if key in self._cache:
                del self._cache[key]

    def clear(self):
        """清空缓存"""
        with self._lock:
            self._cache.clear()

    def size(self) -> int:
        """获取缓存大小"""
        with self._lock:
            return len(self._cache)

    def get_stats(self) -> Dict[str, Any]:
        """获取缓存统计"""
        with self._lock:
            return {
                "size": len(self._cache),
                "max_size": self._max_size,
                "ttl_seconds": self._ttl_seconds,
                "hit_rate": self._monitor.get_cache_hit_rate(self._cache_name),
            }
