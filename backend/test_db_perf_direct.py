"""
直接测试数据库性能模块
不通过services包导入，避免循环导入
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

module_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "services", "monitoring")
sys.path.insert(0, module_dir)

from db_performance import (
    DBPerformanceMonitor,
    LRUCache,
    TimedContext,
    get_db_perf_monitor,
    SLOW_QUERY_THRESHOLD_MS,
)


def test_db_performance_monitor():
    """测试数据库性能监控器"""
    print("\n" + "="*60)
    print("测试数据库性能监控器")
    print("="*60)

    monitor = DBPerformanceMonitor()

    print("\n1. 测试基本查询记录...")
    for i in range(10):
        monitor.record_query("test_type", 5.0 + i, f"query_{i}")

    summary = monitor.get_metrics_summary()
    assert summary["overall"]["total_queries"] == 10
    print(f"   ✓ 总查询数: {summary['overall']['total_queries']}")
    print(f"   ✓ 平均耗时: {summary['overall']['avg_time_ms']:.2f}ms")

    print("\n2. 测试慢查询检测...")
    slow_duration = SLOW_QUERY_THRESHOLD_MS + 10
    monitor.record_query("test_slow", slow_duration, "slow query test")

    summary = monitor.get_metrics_summary()
    assert summary["overall"]["slow_query_count"] >= 1
    print(f"   ✓ 慢查询数量: {summary['overall']['slow_query_count']}")

    slow_queries = monitor.get_slow_queries(limit=5)
    print(f"   ✓ 慢查询记录数: {len(slow_queries)}")

    print("\n3. 测试错误记录...")
    monitor.record_query("test_error", 10.0, "error query", is_error=True)

    summary = monitor.get_metrics_summary()
    assert summary["overall"]["error_count"] >= 1
    print(f"   ✓ 错误数量: {summary['overall']['error_count']}")

    print("\n4. 测试缓存命中/未命中追踪...")
    monitor.record_cache_hit("test_cache")
    monitor.record_cache_hit("test_cache")
    monitor.record_cache_miss("test_cache")

    hit_rate = monitor.get_cache_hit_rate("test_cache")
    assert abs(hit_rate - 2/3) < 0.01
    print(f"   ✓ 缓存命中率: {hit_rate:.2%}")

    summary = monitor.get_metrics_summary()
    print(f"   ✓ 缓存统计: {summary['cache_stats']}")

    print("\n5. 测试按查询类型分类统计...")
    for qtype, count in summary["by_query_type"].items():
        print(f"   - {qtype}: {count['total_count']} 次, 平均 {count['avg_time_ms']:.2f}ms")

    print("\n6. 测试重置指标...")
    monitor.reset_metrics()
    summary = monitor.get_metrics_summary()
    assert summary["overall"]["total_queries"] == 0
    print("   ✓ 指标已重置")

    print("\n✅ 数据库性能监控器测试通过")


def test_lru_cache():
    """测试LRU缓存"""
    print("\n" + "="*60)
    print("测试LRU缓存")
    print("="*60)

    cache = LRUCache(max_size=100, ttl_seconds=60, cache_name="test_cache")

    print("\n1. 测试基本设置和获取...")
    cache.set("key1", "value1")
    assert cache.get("key1") == "value1"
    print("   ✓ 基本设置/获取正常")

    print("\n2. 测试缓存未命中...")
    assert cache.get("nonexistent") is None
    print("   ✓ 未命中返回None")

    print("\n3. 测试最大容量淘汰...")
    small_cache = LRUCache(max_size=3, ttl_seconds=60, cache_name="small_test")
    small_cache.set("key1", "value1")
    small_cache.set("key2", "value2")
    small_cache.set("key3", "value3")
    small_cache.set("key4", "value4")

    assert small_cache.size() == 3
    assert small_cache.get("key1") is None
    assert small_cache.get("key4") == "value4"
    print(f"   ✓ 容量限制正常，当前大小: {small_cache.size()}")

    print("\n4. 测试TTL过期...")
    ttl_cache = LRUCache(max_size=100, ttl_seconds=0.05, cache_name="ttl_test")
    ttl_cache.set("key1", "value1")
    assert ttl_cache.get("key1") == "value1"

    time.sleep(0.1)
    assert ttl_cache.get("key1") is None
    print("   ✓ TTL过期正常")

    print("\n5. 测试缓存失效...")
    cache.set("invalid_key", "value")
    cache.invalidate("invalid_key")
    assert cache.get("invalid_key") is None
    print("   ✓ 单个键失效正常")

    print("\n6. 测试清空缓存...")
    cache.set("k1", "v1")
    cache.set("k2", "v2")
    cache.clear()
    assert cache.size() == 0
    print("   ✓ 清空缓存正常")

    print("\n7. 测试缓存统计...")
    stats_cache = LRUCache(max_size=100, ttl_seconds=60, cache_name="stats_test")
    stats_cache.set("key1", "value1")
    stats_cache.get("key1")
    stats_cache.get("nonexistent")

    stats = stats_cache.get_stats()
    print(f"   ✓ 缓存大小: {stats['size']}")
    print(f"   ✓ 最大容量: {stats['max_size']}")
    print(f"   ✓ 命中率: {stats['hit_rate']:.2%}")

    print("\n8. 性能基准测试...")
    bench_cache = LRUCache(max_size=1000, ttl_seconds=60, cache_name="benchmark")
    for i in range(100):
        bench_cache.set(f"key_{i}", f"value_{i}")

    n_iterations = 10000
    start = time.time()
    for i in range(n_iterations):
        bench_cache.get(f"key_{i % 100}")
    total_time = time.time() - start

    ops_per_sec = n_iterations / total_time
    print(f"   ✓ {n_iterations} 次查询耗时: {total_time*1000:.2f}ms")
    print(f"   ✓ 吞吐量: {ops_per_sec:,.0f} ops/sec")

    print("\n✅ LRU缓存测试通过")


def test_timed_context():
    """测试计时上下文管理器"""
    print("\n" + "="*60)
    print("测试计时上下文管理器")
    print("="*60)

    monitor = get_db_perf_monitor()
    monitor.reset_metrics()

    print("\n1. 测试基本计时...")
    with TimedContext("test_context", "test query") as timer:
        time.sleep(0.01)
        timer.set_result_count(10)

    summary = monitor.get_metrics_summary()
    assert summary["overall"]["total_queries"] >= 1
    print(f"   ✓ 记录了查询，总查询数: {summary['overall']['total_queries']}")

    print("\n2. 测试错误时的计时...")
    try:
        with TimedContext("test_error_context", "error test"):
            raise ValueError("test error")
    except ValueError:
        pass

    summary = monitor.get_metrics_summary()
    assert summary["overall"]["error_count"] >= 1
    print(f"   ✓ 记录了错误，错误数: {summary['overall']['error_count']}")

    print("\n✅ 计时上下文管理器测试通过")


def test_performance_overhead():
    """测试性能开销"""
    print("\n" + "="*60)
    print("性能开销测试")
    print("="*60)

    print("\n1. 监控器记录开销...")
    monitor = DBPerformanceMonitor()
    n_iterations = 10000

    start = time.time()
    for i in range(n_iterations):
        monitor.record_query("benchmark", 1.0, f"query_{i}")
    total_time = time.time() - start

    avg_time_ms = (total_time / n_iterations) * 1000
    print(f"   {n_iterations} 次记录耗时: {total_time*1000:.2f}ms")
    print(f"   平均每次: {avg_time_ms:.4f}ms")
    print(f"   吞吐量: {n_iterations/total_time:,.0f} ops/sec")
    assert avg_time_ms < 0.1  # 每次记录小于0.1ms

    print("\n2. LRU缓存查询开销...")
    cache = LRUCache(max_size=1000, ttl_seconds=60, cache_name="perf_test")
    for i in range(100):
        cache.set(f"key_{i}", f"value_{i}")

    start = time.time()
    for i in range(n_iterations):
        cache.get(f"key_{i % 100}")
    total_time = time.time() - start

    avg_time_ms = (total_time / n_iterations) * 1000
    print(f"   {n_iterations} 次查询耗时: {total_time*1000:.2f}ms")
    print(f"   平均每次: {avg_time_ms:.4f}ms")
    print(f"   吞吐量: {n_iterations/total_time:,.0f} ops/sec")
    assert avg_time_ms < 0.01  # 每次查询小于0.01ms

    print("\n✅ 性能开销测试通过")


def main():
    """主测试函数"""
    print("\n" + "="*60)
    print("数据库查询性能优化测试")
    print("="*60)

    try:
        test_db_performance_monitor()
        test_lru_cache()
        test_timed_context()
        test_performance_overhead()

        print("\n" + "="*60)
        print("✅ 所有测试通过！")
        print("="*60)

        print("\n性能监控器汇总:")
        monitor = get_db_perf_monitor()
        summary = monitor.get_metrics_summary()
        print(f"  总查询数: {summary['overall']['total_queries']}")
        print(f"  慢查询数: {summary['overall']['slow_query_count']}")
        print(f"  错误数: {summary['overall']['error_count']}")

        return 0
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
