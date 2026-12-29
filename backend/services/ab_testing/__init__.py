"""
A/B测试服务模块

提供A/B测试的配置管理、流量分配、结果统计等功能。
"""

from .analytics import (
    ABTestAnalytics,
    ABTestComparisonResult,
    InMemoryMetricStore,
    MetricDataPoint,
    StatisticalTestResult,
    VariantMetricStats,
    get_ab_test_analytics,
)
from .models import (
    ABTest,
    ABTestMetricType,
    ABTestResult,
    ABTestStatus,
    TrafficSplitStrategy,
    Variant,
)
from .rollout import (
    RolloutCheckResult,
    RolloutManager,
    RolloutPhase,
    RolloutPlan,
    RolloutStatus,
    get_rollout_manager,
)
from .traffic_router import (
    AssignmentCache,
    AssignmentRecord,
    TrafficRouter,
)

__all__ = [
    "ABTest",
    "ABTestStatus",
    "ABTestMetricType",
    "TrafficSplitStrategy",
    "Variant",
    "ABTestResult",
    "TrafficRouter",
    "AssignmentCache",
    "AssignmentRecord",
    "ABTestAnalytics",
    "InMemoryMetricStore",
    "MetricDataPoint",
    "VariantMetricStats",
    "StatisticalTestResult",
    "ABTestComparisonResult",
    "get_ab_test_analytics",
    "RolloutStatus",
    "RolloutPhase",
    "RolloutPlan",
    "RolloutCheckResult",
    "RolloutManager",
    "get_rollout_manager",
]
