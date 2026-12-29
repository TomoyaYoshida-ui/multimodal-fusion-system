"""
TrafficRouter 单元测试

验证流量分配的公平性、稳定性、白名单功能等。
"""

import uuid
import pytest

from services.ab_testing.models import (
    ABTest,
    ABTestStatus,
    TrafficSplitStrategy,
    Variant,
)
from services.ab_testing.traffic_router import (
    AssignmentCache,
    TrafficRouter,
)


def create_test_ab_test(
    strategy: TrafficSplitStrategy = TrafficSplitStrategy.USER_ID_HASH,
    num_variants: int = 2,
    status: ABTestStatus = ABTestStatus.RUNNING,
) -> tuple[ABTest, list[Variant]]:
    """
    创建测试用的A/B测试

    Args:
        strategy: 流量分配策略
        num_variants: 变体数量
        status: 测试状态

    Returns:
        (测试对象, 变体列表)
    """
    test_id = str(uuid.uuid4())
    variants = []

    for i in range(num_variants):
        variant_id = str(uuid.uuid4())
        traffic_pct = 100.0 / num_variants
        variant = Variant(
            id=variant_id,
            test_id=test_id,
            name=f"variant_{i}",
            config={"index": i},
            weight=100 // num_variants,
            traffic_percentage=traffic_pct,
        )
        variants.append(variant)

    ab_test = ABTest(
        id=test_id,
        name="test_ab_test",
        status=status,
        traffic_split_strategy=strategy,
    )
    ab_test.variants = variants

    return ab_test, variants


class TestAssignmentCache:
    """分配缓存测试"""

    def test_set_and_get(self):
        """测试设置和获取分配记录"""
        cache = AssignmentCache()
        cache.set("test_1", "user_id", "user_1", "variant_1")

        record = cache.get("test_1", "user_id", "user_1")
        assert record is not None
        assert record.variant_id == "variant_1"
        assert record.test_id == "test_1"

    def test_get_nonexistent(self):
        """测试获取不存在的记录"""
        cache = AssignmentCache()
        record = cache.get("test_1", "user_id", "nonexistent")
        assert record is None

    def test_clear_all(self):
        """测试清除所有缓存"""
        cache = AssignmentCache()
        cache.set("test_1", "user_id", "user_1", "variant_1")
        cache.set("test_2", "user_id", "user_2", "variant_2")

        assert cache.size() == 2

        cache.clear()

        assert cache.size() == 0
        assert cache.get("test_1", "user_id", "user_1") is None
        assert cache.get("test_2", "user_id", "user_2") is None

    def test_clear_by_test_id(self):
        """测试按测试ID清除缓存"""
        cache = AssignmentCache()
        cache.set("test_1", "user_id", "user_1", "variant_1")
        cache.set("test_2", "user_id", "user_2", "variant_2")

        cache.clear("test_1")

        assert cache.size() == 1
        assert cache.get("test_1", "user_id", "user_1") is None
        assert cache.get("test_2", "user_id", "user_2") is not None

    def test_ttl_expiration(self):
        """测试缓存过期"""
        import time

        cache = AssignmentCache(ttl=1)
        cache.set("test_1", "user_id", "user_1", "variant_1")

        assert cache.get("test_1", "user_id", "user_1") is not None

        time.sleep(1.1)

        assert cache.get("test_1", "user_id", "user_1") is None


class TestTrafficRouter:
    """流量路由器测试"""

    def test_assign_variant_not_running(self):
        """测试测试未运行时返回None"""
        ab_test, _ = create_test_ab_test(status=ABTestStatus.DRAFT)
        router = TrafficRouter()

        result = router.assign_variant(ab_test, user_id="user_1")
        assert result is None

    def test_assign_variant_no_variants(self):
        """测试没有变体时返回None"""
        test_id = str(uuid.uuid4())
        ab_test = ABTest(
            id=test_id,
            name="empty_test",
            status=ABTestStatus.RUNNING,
        )
        router = TrafficRouter()

        result = router.assign_variant(ab_test, user_id="user_1")
        assert result is None

    def test_user_id_hash_stability(self):
        """测试用户ID哈希分配的稳定性"""
        ab_test, variants = create_test_ab_test(
            strategy=TrafficSplitStrategy.USER_ID_HASH
        )
        router = TrafficRouter()

        results = []
        for _ in range(10):
            variant = router.assign_variant(ab_test, user_id="test_user")
            results.append(variant)

        assert all(v.id == results[0].id for v in results)

    def test_user_id_hash_consistency(self):
        """测试不同用户ID分配的一致性"""
        ab_test, variants = create_test_ab_test(
            strategy=TrafficSplitStrategy.USER_ID_HASH, num_variants=2
        )
        router = TrafficRouter()

        user_variants = {}
        for i in range(100):
            user_id = f"user_{i}"
            variant = router.assign_variant(ab_test, user_id=user_id)
            user_variants[user_id] = variant.id

        for user_id, variant_id in user_variants.items():
            variant2 = router.assign_variant(ab_test, user_id=user_id)
            assert variant2.id == variant_id

    def test_session_id_hash_stability(self):
        """测试会话ID哈希分配的稳定性"""
        ab_test, variants = create_test_ab_test(
            strategy=TrafficSplitStrategy.SESSION_ID_HASH
        )
        router = TrafficRouter()

        results = []
        for _ in range(10):
            variant = router.assign_variant(ab_test, session_id="test_session")
            results.append(variant)

        assert all(v.id == results[0].id for v in results)

    def test_user_id_hash_no_user_id(self):
        """测试用户ID哈希策略下未提供用户ID返回None"""
        ab_test, _ = create_test_ab_test(
            strategy=TrafficSplitStrategy.USER_ID_HASH
        )
        router = TrafficRouter()

        result = router.assign_variant(ab_test, session_id="session_1")
        assert result is None

    def test_session_id_hash_no_session_id(self):
        """测试会话ID哈希策略下未提供会话ID返回None"""
        ab_test, _ = create_test_ab_test(
            strategy=TrafficSplitStrategy.SESSION_ID_HASH
        )
        router = TrafficRouter()

        result = router.assign_variant(ab_test, user_id="user_1")
        assert result is None

    def test_ratio_distribution(self):
        """测试比例分配的分布合理性"""
        ab_test, variants = create_test_ab_test(
            strategy=TrafficSplitStrategy.RATIO, num_variants=2
        )
        router = TrafficRouter()

        counts = {v.id: 0 for v in variants}
        total = 10000

        for i in range(total):
            variant = router.assign_variant(ab_test)
            if variant:
                counts[variant.id] += 1

        for variant_id, count in counts.items():
            ratio = count / total
            assert 0.4 < ratio < 0.6, f"Variant {variant_id} ratio {ratio} out of expected range"

    def test_whitelist(self):
        """测试白名单功能"""
        ab_test, variants = create_test_ab_test(
            strategy=TrafficSplitStrategy.USER_ID_HASH
        )
        router = TrafficRouter()

        target_variant = variants[0]
        router.set_whitelist(ab_test.id, "whitelist_user", target_variant.id)

        variant = router.assign_variant(ab_test, user_id="whitelist_user")
        assert variant is not None
        assert variant.id == target_variant.id

    def test_whitelist_remove(self):
        """测试移除白名单"""
        ab_test, variants = create_test_ab_test(
            strategy=TrafficSplitStrategy.USER_ID_HASH
        )
        router = TrafficRouter()

        target_variant = variants[0]
        router.set_whitelist(ab_test.id, "test_user", target_variant.id)

        router.remove_whitelist(ab_test.id, "test_user")

        assert router.get_whitelist_variant(ab_test.id, "test_user") is None

    def test_assignment_caching(self):
        """测试分配结果缓存"""
        ab_test, variants = create_test_ab_test(
            strategy=TrafficSplitStrategy.USER_ID_HASH
        )
        router = TrafficRouter()

        variant1 = router.assign_variant(ab_test, user_id="test_user")
        assert variant1 is not None

        stats = router.get_assignment_stats(ab_test)
        assert stats.get(variant1.id, 0) >= 1

    def test_clear_assignments(self):
        """测试清除分配记录"""
        ab_test, variants = create_test_ab_test(
            strategy=TrafficSplitStrategy.USER_ID_HASH
        )
        router = TrafficRouter()

        for i in range(10):
            router.assign_variant(ab_test, user_id=f"user_{i}")

        assert router.assignment_cache.size() >= 10

        router.clear_assignments(ab_test.id)

        assert router.assignment_cache.size() == 0

    def test_three_variant_distribution(self):
        """测试三个变体的分配分布"""
        ab_test, variants = create_test_ab_test(
            strategy=TrafficSplitStrategy.USER_ID_HASH, num_variants=3
        )
        router = TrafficRouter()

        counts = {v.id: 0 for v in variants}
        total = 3000

        for i in range(total):
            user_id = f"user_{i}"
            variant = router.assign_variant(ab_test, user_id=user_id)
            if variant:
                counts[variant.id] += 1

        for variant_id, count in counts.items():
            ratio = count / total
            assert 0.25 < ratio < 0.45, f"Variant {variant_id} ratio {ratio} out of expected range"

    def test_whitelist_overrides_hash(self):
        """测试白名单优先于哈希分配"""
        ab_test, variants = create_test_ab_test(
            strategy=TrafficSplitStrategy.USER_ID_HASH
        )
        router = TrafficRouter()

        user_id = "test_user"
        normal_variant = router.assign_variant(ab_test, user_id=user_id)

        other_variant = variants[1] if variants[0].id == normal_variant.id else variants[0]

        router.set_whitelist(ab_test.id, user_id, other_variant.id)

        whitelist_variant = router.assign_variant(ab_test, user_id=user_id)
        assert whitelist_variant.id == other_variant.id

    def test_invalid_traffic_split(self):
        """测试无效的流量分配返回None"""
        test_id = str(uuid.uuid4())
        variant = Variant(
            id=str(uuid.uuid4()),
            test_id=test_id,
            name="only_variant",
            traffic_percentage=50.0,
            weight=50,
        )
        ab_test = ABTest(
            id=test_id,
            name="invalid_test",
            status=ABTestStatus.RUNNING,
            traffic_split_strategy=TrafficSplitStrategy.USER_ID_HASH,
        )
        ab_test.variants = [variant]

        router = TrafficRouter()
        result = router.assign_variant(ab_test, user_id="user_1")
        assert result is None

    def test_multiple_tests_isolation(self):
        """测试多个测试之间的隔离性"""
        test1, variants1 = create_test_ab_test(
            strategy=TrafficSplitStrategy.USER_ID_HASH
        )
        test2, variants2 = create_test_ab_test(
            strategy=TrafficSplitStrategy.USER_ID_HASH
        )
        router = TrafficRouter()

        v1 = router.assign_variant(test1, user_id="user_1")
        v2 = router.assign_variant(test2, user_id="user_1")

        stats1 = router.get_assignment_stats(test1)
        stats2 = router.get_assignment_stats(test2)

        total1 = sum(stats1.values())
        total2 = sum(stats2.values())

        assert total1 == 1
        assert total2 == 1
