"""
A/B测试模型使用示例

展示如何创建A/B测试、分配流量、记录结果等操作。
"""

import uuid
from datetime import datetime, timedelta

from .models import (
    ABTest,
    ABTestMetricType,
    ABTestResult,
    ABTestStatus,
    TrafficSplitStrategy,
    Variant,
    get_metric_description,
)


def example_create_ab_test():
    """示例：创建A/B测试"""

    test_id = str(uuid.uuid4())
    control_variant_id = str(uuid.uuid4())
    experiment_variant_id = str(uuid.uuid4())

    ab_test = ABTest(
        id=test_id,
        name="缓存策略优化测试",
        description="测试新的缓存策略对缓存命中率和响应时间的影响",
        status=ABTestStatus.DRAFT,
        traffic_split_strategy=TrafficSplitStrategy.USER_ID_HASH,
        start_time=datetime.utcnow(),
        end_time=datetime.utcnow() + timedelta(days=7),
        created_by="admin-user-id",
    )

    control_variant = Variant(
        id=control_variant_id,
        test_id=test_id,
        name="对照组",
        description="使用当前缓存策略",
        config={
            "cache_enabled": True,
            "cache_ttl": 3600,
            "similarity_threshold": 0.95,
        },
        weight=50,
        traffic_percentage=50.0,
    )

    experiment_variant = Variant(
        id=experiment_variant_id,
        test_id=test_id,
        name="实验组",
        description="使用新的多级缓存策略",
        config={
            "cache_enabled": True,
            "cache_ttl": 7200,
            "similarity_threshold": 0.90,
            "multi_level_cache": True,
            "vector_cache_enabled": True,
        },
        weight=50,
        traffic_percentage=50.0,
    )

    ab_test.variants = [control_variant, experiment_variant]

    ab_test.add_metric(ABTestMetricType.CACHE_HIT_RATE)
    ab_test.add_metric(ABTestMetricType.RESPONSE_TIME)

    print(f"创建A/B测试: {ab_test.name}")
    print(f"测试ID: {ab_test.id}")
    print(f"状态: {ab_test.status}")
    print(f"流量分配策略: {ab_test.traffic_split_strategy}")
    print(f"变体数量: {len(ab_test.variants)}")
    print(f"监控指标: {ab_test.metrics}")
    print(f"流量分配验证: {ab_test.validate_traffic_split()}")

    return ab_test


def example_assign_variant_by_user_id(ab_test: ABTest):
    """示例：按用户ID哈希分配变体"""

    print("\n=== 按用户ID哈希分配变体 ===")

    user_ids = [f"user-{i}" for i in range(10)]

    for user_id in user_ids:
        variant = ab_test.assign_variant(user_id=user_id)
        if variant:
            print(f"用户 {user_id} 分配到变体: {variant.name}")
        else:
            print(f"用户 {user_id} 未分配变体")


def example_assign_variant_by_session_id(ab_test: ABTest):
    """示例：按会话ID哈希分配变体"""

    print("\n=== 按会话ID哈希分配变体 ===")

    original_strategy = ab_test.traffic_split_strategy
    ab_test.traffic_split_strategy = TrafficSplitStrategy.SESSION_ID_HASH

    session_ids = [f"session-{i}" for i in range(10)]

    for session_id in session_ids:
        variant = ab_test.assign_variant(session_id=session_id)
        if variant:
            print(f"会话 {session_id} 分配到变体: {variant.name}")
        else:
            print(f"会话 {session_id} 未分配变体")

    ab_test.traffic_split_strategy = original_strategy


def example_assign_variant_by_ratio(ab_test: ABTest):
    """示例：按比例随机分配变体"""

    print("\n=== 按比例随机分配变体 ===")

    original_strategy = ab_test.traffic_split_strategy
    ab_test.traffic_split_strategy = TrafficSplitStrategy.RATIO

    distribution = {}
    for _ in range(1000):
        variant = ab_test.assign_variant()
        if variant:
            distribution[variant.name] = distribution.get(variant.name, 0) + 1

    print("1000次分配结果:")
    for variant_name, count in distribution.items():
        print(f"  {variant_name}: {count}次 ({count/10:.1f}%)")

    ab_test.traffic_split_strategy = original_strategy


def example_record_result():
    """示例：记录测试结果"""

    print("\n=== 记录测试结果 ===")

    result = ABTestResult(
        id=str(uuid.uuid4()),
        test_id="test-id-123",
        variant_id="variant-id-456",
        metric_name=ABTestMetricType.CACHE_HIT_RATE.value,
        value=45.2,
        sample_size=1000,
        confidence_interval_lower=42.1,
        confidence_interval_upper=48.3,
        p_value=0.03,
        is_significant=1,
    )

    print(f"指标: {result.metric_name}")
    print(f"数值: {result.value}")
    print(f"样本量: {result.sample_size}")
    print(f"置信区间: {result.confidence_interval}")
    print(f"P值: {result.p_value}")
    print(f"是否显著: {bool(result.is_significant)}")


def example_metric_descriptions():
    """示例：查看指标描述"""

    print("\n=== 指标描述 ===")

    for metric_type in ABTestMetricType:
        desc = get_metric_description(metric_type)
        print(f"\n{metric_type.value}:")
        print(f"  名称: {desc.get('name')}")
        print(f"  描述: {desc.get('description')}")
        print(f"  单位: {desc.get('unit')}")
        print(f"  越高越好: {desc.get('higher_is_better')}")


def example_test_lifecycle():
    """示例：测试生命周期管理"""

    print("\n=== 测试生命周期 ===")

    ab_test = ABTest(
        id=str(uuid.uuid4()),
        name="响应时间优化测试",
        status=ABTestStatus.DRAFT,
    )

    print(f"初始状态: {ab_test.status}")

    ab_test.status = ABTestStatus.RUNNING
    print(f"启动测试: {ab_test.status}")

    ab_test.status = ABTestStatus.PAUSED
    print(f"暂停测试: {ab_test.status}")

    ab_test.status = ABTestStatus.RUNNING
    print(f"恢复测试: {ab_test.status}")

    ab_test.status = ABTestStatus.COMPLETED
    print(f"完成测试: {ab_test.status}")

    ab_test.status = ABTestStatus.ARCHIVED
    print(f"归档测试: {ab_test.status}")


def example_multi_variant_test():
    """示例：多变量测试（3个变体）"""

    print("\n=== 多变量测试 ===")

    test_id = str(uuid.uuid4())

    ab_test = ABTest(
        id=test_id,
        name="检索准确率多变量测试",
        description="测试不同检索策略的准确率",
        status=ABTestStatus.RUNNING,
        traffic_split_strategy=TrafficSplitStrategy.USER_ID_HASH,
    )

    variants = [
        Variant(
            id=str(uuid.uuid4()),
            test_id=test_id,
            name="策略A - 纯向量检索",
            config={"strategy": "vector_only", "top_k": 10},
            weight=33,
            traffic_percentage=33.33,
        ),
        Variant(
            id=str(uuid.uuid4()),
            test_id=test_id,
            name="策略B - 混合检索",
            config={"strategy": "hybrid", "top_k": 10, "fusion_weight": 0.5},
            weight=33,
            traffic_percentage=33.33,
        ),
        Variant(
            id=str(uuid.uuid4()),
            test_id=test_id,
            name="策略C - 重排序",
            config={"strategy": "rerank", "top_k": 10, "reranker": "cross-encoder"},
            weight=34,
            traffic_percentage=33.34,
        ),
    ]

    ab_test.variants = variants
    ab_test.add_metric(ABTestMetricType.RETRIEVAL_ACCURACY)
    ab_test.add_metric(ABTestMetricType.RESPONSE_TIME)

    print(f"测试名称: {ab_test.name}")
    print(f"变体数量: {len(ab_test.variants)}")
    print(f"流量分配验证: {ab_test.validate_traffic_split()}")

    print("\n各变体流量分配:")
    for variant in ab_test.variants:
        print(f"  {variant.name}: {variant.traffic_percentage}%")

    user_ids = [f"user-{i}" for i in range(30)]
    distribution = {}
    for user_id in user_ids:
        variant = ab_test.assign_variant(user_id=user_id)
        if variant:
            distribution[variant.name] = distribution.get(variant.name, 0) + 1

    print("\n30个用户分配结果:")
    for variant_name, count in distribution.items():
        print(f"  {variant_name}: {count}人")


if __name__ == "__main__":
    ab_test = example_create_ab_test()
    example_assign_variant_by_user_id(ab_test)
    example_assign_variant_by_session_id(ab_test)
    example_assign_variant_by_ratio(ab_test)
    example_record_result()
    example_metric_descriptions()
    example_test_lifecycle()
    example_multi_variant_test()
