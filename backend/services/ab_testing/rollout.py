"""
灰度发布管理模块

提供A/B测试的灰度发布功能，包括：
- 灰度发布计划创建和管理
- 分阶段流量放量（10% → 30% → 50% → 100%）
- 自动放量条件检查（错误率、性能、质量指标）
- 自动/手动回滚机制
- 灰度发布状态追踪
"""

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

try:
    from .analytics import ABTestAnalytics
except ImportError:
    from analytics import ABTestAnalytics


class RolloutStatus(str, Enum):
    """灰度发布状态枚举"""

    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    PAUSED = "paused"
    COMPLETED = "completed"
    ROLLED_BACK = "rolled_back"


class RolloutPhase(str, Enum):
    """灰度发布阶段枚举"""

    PHASE_10 = "phase_10"
    PHASE_30 = "phase_30"
    PHASE_50 = "phase_50"
    PHASE_100 = "phase_100"


ROLLOUT_PHASES = [
    RolloutPhase.PHASE_10,
    RolloutPhase.PHASE_30,
    RolloutPhase.PHASE_50,
    RolloutPhase.PHASE_100,
]

PHASE_TRAFFIC_PERCENT = {
    RolloutPhase.PHASE_10: 10.0,
    RolloutPhase.PHASE_30: 30.0,
    RolloutPhase.PHASE_50: 50.0,
    RolloutPhase.PHASE_100: 100.0,
}

PHASE_OBSERVATION_PERIOD = {
    RolloutPhase.PHASE_10: 3600,
    RolloutPhase.PHASE_30: 7200,
    RolloutPhase.PHASE_50: 14400,
    RolloutPhase.PHASE_100: 0,
}


@dataclass
class RolloutCheckResult:
    """放量检查结果"""

    passed: bool
    reason: str
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RolloutPlan:
    """灰度发布计划"""

    id: str
    test_id: str
    variant_id: str
    status: RolloutStatus
    current_traffic_percent: float
    current_phase: Optional[RolloutPhase]
    phase_start_time: Optional[float]
    created_at: float
    started_at: Optional[float]
    completed_at: Optional[float]
    rolled_back_at: Optional[float]
    pause_reason: Optional[str]
    rollback_reason: Optional[str]
    error_rate_threshold: float = 0.05
    response_time_degradation_threshold: float = 0.2
    quality_score_drop_threshold: float = 0.1
    min_sample_size: int = 100
    history: List[Dict[str, Any]] = field(default_factory=list)

    def add_history(self, action: str, details: Optional[Dict[str, Any]] = None) -> None:
        """添加历史记录"""
        self.history.append({
            "action": action,
            "timestamp": time.time(),
            "details": details or {},
        })


class RolloutManager:
    """
    灰度发布管理器

    负责管理A/B测试的灰度发布流程，包括：
    - 创建灰度发布计划
    - 分阶段流量控制
    - 自动放量条件检查
    - 自动/手动回滚
    """

    def __init__(self, analytics: Optional[ABTestAnalytics] = None):
        """
        初始化灰度发布管理器

        Args:
            analytics: A/B测试分析器实例
        """
        self._rollouts: Dict[str, RolloutPlan] = {}
        self._by_test: Dict[str, str] = {}
        self._analytics = analytics

    def set_analytics(self, analytics: ABTestAnalytics) -> None:
        """设置分析器实例"""
        self._analytics = analytics

    def create_rollout(
        self,
        test_id: str,
        variant_id: str,
        initial_traffic: float = 0.1,
        error_rate_threshold: float = 0.05,
        response_time_degradation_threshold: float = 0.2,
        quality_score_drop_threshold: float = 0.1,
        min_sample_size: int = 100,
    ) -> RolloutPlan:
        """
        创建灰度发布计划

        Args:
            test_id: 测试ID
            variant_id: 变体ID
            initial_traffic: 初始流量比例（0-1之间）
            error_rate_threshold: 错误率阈值
            response_time_degradation_threshold: 响应时间劣化阈值
            quality_score_drop_threshold: 质量分下降阈值
            min_sample_size: 最小样本量

        Returns:
            灰度发布计划
        """
        if test_id in self._by_test:
            raise ValueError(f"Rollout already exists for test {test_id}")

        rollout_id = str(uuid.uuid4())
        initial_percent = initial_traffic * 100.0

        current_phase = self._get_phase_for_traffic(initial_percent)

        plan = RolloutPlan(
            id=rollout_id,
            test_id=test_id,
            variant_id=variant_id,
            status=RolloutStatus.NOT_STARTED,
            current_traffic_percent=initial_percent,
            current_phase=current_phase,
            phase_start_time=None,
            created_at=time.time(),
            started_at=None,
            completed_at=None,
            rolled_back_at=None,
            pause_reason=None,
            rollback_reason=None,
            error_rate_threshold=error_rate_threshold,
            response_time_degradation_threshold=response_time_degradation_threshold,
            quality_score_drop_threshold=quality_score_drop_threshold,
            min_sample_size=min_sample_size,
        )

        plan.add_history("created", {
            "initial_traffic": initial_traffic,
            "variant_id": variant_id,
        })

        self._rollouts[rollout_id] = plan
        self._by_test[test_id] = rollout_id

        return plan

    def start_rollout(self, rollout_id: str) -> RolloutPlan:
        """
        开始灰度发布

        Args:
            rollout_id: 灰度发布ID

        Returns:
            更新后的灰度发布计划
        """
        plan = self._get_rollout(rollout_id)

        if plan.status != RolloutStatus.NOT_STARTED:
            raise ValueError(f"Cannot start rollout in status {plan.status}")

        plan.status = RolloutStatus.IN_PROGRESS
        plan.started_at = time.time()
        plan.phase_start_time = time.time()

        plan.add_history("started", {
            "initial_phase": plan.current_phase.value if plan.current_phase else None,
            "traffic_percent": plan.current_traffic_percent,
        })

        return plan

    def increase_traffic(self, rollout_id: str, new_traffic_percent: float) -> RolloutPlan:
        """
        增加流量比例

        Args:
            rollout_id: 灰度发布ID
            new_traffic_percent: 新的流量百分比（0-100）

        Returns:
            更新后的灰度发布计划
        """
        plan = self._get_rollout(rollout_id)

        if plan.status not in (RolloutStatus.IN_PROGRESS, RolloutStatus.PAUSED):
            raise ValueError(f"Cannot increase traffic in status {plan.status}")

        if new_traffic_percent <= plan.current_traffic_percent:
            raise ValueError(
                f"New traffic {new_traffic_percent}% must be greater than "
                f"current {plan.current_traffic_percent}%"
            )

        if new_traffic_percent > 100.0:
            raise ValueError("Traffic percent cannot exceed 100%")

        old_percent = plan.current_traffic_percent
        old_phase = plan.current_phase

        plan.current_traffic_percent = new_traffic_percent
        plan.current_phase = self._get_phase_for_traffic(new_traffic_percent)
        plan.phase_start_time = time.time()
        plan.status = RolloutStatus.IN_PROGRESS
        plan.pause_reason = None

        if new_traffic_percent >= 100.0:
            plan.status = RolloutStatus.COMPLETED
            plan.completed_at = time.time()

        plan.add_history("traffic_increased", {
            "old_percent": old_percent,
            "new_percent": new_traffic_percent,
            "old_phase": old_phase.value if old_phase else None,
            "new_phase": plan.current_phase.value if plan.current_phase else None,
        })

        return plan

    def pause_rollout(self, rollout_id: str, reason: Optional[str] = None) -> RolloutPlan:
        """
        暂停灰度发布

        Args:
            rollout_id: 灰度发布ID
            reason: 暂停原因

        Returns:
            更新后的灰度发布计划
        """
        plan = self._get_rollout(rollout_id)

        if plan.status != RolloutStatus.IN_PROGRESS:
            raise ValueError(f"Cannot pause rollout in status {plan.status}")

        plan.status = RolloutStatus.PAUSED
        plan.pause_reason = reason

        plan.add_history("paused", {"reason": reason})

        return plan

    def resume_rollout(self, rollout_id: str) -> RolloutPlan:
        """
        恢复灰度发布

        Args:
            rollout_id: 灰度发布ID

        Returns:
            更新后的灰度发布计划
        """
        plan = self._get_rollout(rollout_id)

        if plan.status != RolloutStatus.PAUSED:
            raise ValueError(f"Cannot resume rollout in status {plan.status}")

        plan.status = RolloutStatus.IN_PROGRESS
        plan.pause_reason = None

        plan.add_history("resumed")

        return plan

    def rollout_full(self, rollout_id: str) -> RolloutPlan:
        """
        全量发布

        Args:
            rollout_id: 灰度发布ID

        Returns:
            更新后的灰度发布计划
        """
        plan = self._get_rollout(rollout_id)

        if plan.status not in (RolloutStatus.IN_PROGRESS, RolloutStatus.PAUSED):
            raise ValueError(f"Cannot full rollout in status {plan.status}")

        plan.current_traffic_percent = 100.0
        plan.current_phase = RolloutPhase.PHASE_100
        plan.status = RolloutStatus.COMPLETED
        plan.completed_at = time.time()
        plan.pause_reason = None

        plan.add_history("full_rollout")

        return plan

    def rollback(self, rollout_id: str, reason: Optional[str] = None) -> RolloutPlan:
        """
        回滚

        Args:
            rollout_id: 灰度发布ID
            reason: 回滚原因

        Returns:
            更新后的灰度发布计划
        """
        plan = self._get_rollout(rollout_id)

        if plan.status in (RolloutStatus.ROLLED_BACK, RolloutStatus.NOT_STARTED):
            raise ValueError(f"Cannot rollback rollout in status {plan.status}")

        plan.status = RolloutStatus.ROLLED_BACK
        plan.rolled_back_at = time.time()
        plan.rollback_reason = reason
        plan.current_traffic_percent = 0.0

        plan.add_history("rolled_back", {"reason": reason})

        return plan

    def get_rollout_status(self, rollout_id: str) -> RolloutPlan:
        """
        获取灰度发布状态

        Args:
            rollout_id: 灰度发布ID

        Returns:
            灰度发布计划
        """
        return self._get_rollout(rollout_id)

    def get_rollout_by_test(self, test_id: str) -> Optional[RolloutPlan]:
        """
        根据测试ID获取灰度发布计划

        Args:
            test_id: 测试ID

        Returns:
            灰度发布计划，如果不存在则返回None
        """
        rollout_id = self._by_test.get(test_id)
        if rollout_id is None:
            return None
        return self._rollouts.get(rollout_id)

    def get_next_phase(self, current_phase: Optional[RolloutPhase]) -> Optional[RolloutPhase]:
        """
        获取下一个阶段

        Args:
            current_phase: 当前阶段

        Returns:
            下一个阶段，如果已经是最后阶段则返回None
        """
        if current_phase is None:
            return RolloutPhase.PHASE_10

        current_idx = ROLLOUT_PHASES.index(current_phase)
        if current_idx >= len(ROLLOUT_PHASES) - 1:
            return None

        return ROLLOUT_PHASES[current_idx + 1]

    def can_advance_phase(self, rollout_id: str) -> RolloutCheckResult:
        """
        检查是否可以进入下一阶段

        Args:
            rollout_id: 灰度发布ID

        Returns:
            检查结果
        """
        plan = self._get_rollout(rollout_id)

        if plan.status != RolloutStatus.IN_PROGRESS:
            return RolloutCheckResult(
                passed=False,
                reason=f"Rollout is not in progress (status: {plan.status})",
            )

        next_phase = self.get_next_phase(plan.current_phase)
        if next_phase is None:
            return RolloutCheckResult(
                passed=False,
                reason="Already in final phase",
            )

        if plan.phase_start_time is None:
            return RolloutCheckResult(
                passed=False,
                reason="Phase start time is not set",
            )

        observation_period = PHASE_OBSERVATION_PERIOD.get(plan.current_phase, 3600)
        elapsed = time.time() - plan.phase_start_time

        if elapsed < observation_period:
            remaining = observation_period - elapsed
            return RolloutCheckResult(
                passed=False,
                reason=f"Observation period not met. Remaining: {remaining:.0f}s",
                metrics={"elapsed": elapsed, "observation_period": observation_period},
            )

        if self._analytics is None:
            return RolloutCheckResult(
                passed=True,
                reason="No analytics configured, skipping metric checks",
            )

        error_check = self._check_error_rate(plan)
        if not error_check.passed:
            return error_check

        perf_check = self._check_response_time(plan)
        if not perf_check.passed:
            return perf_check

        quality_check = self._check_quality_score(plan)
        if not quality_check.passed:
            return quality_check

        return RolloutCheckResult(
            passed=True,
            reason="All checks passed",
            metrics={
                "observation_period_met": True,
                "error_rate_ok": True,
                "response_time_ok": True,
                "quality_score_ok": True,
            },
        )

    def advance_phase(self, rollout_id: str) -> RolloutPlan:
        """
        进入下一阶段

        Args:
            rollout_id: 灰度发布ID

        Returns:
            更新后的灰度发布计划
        """
        check_result = self.can_advance_phase(rollout_id)
        if not check_result.passed:
            raise ValueError(f"Cannot advance phase: {check_result.reason}")

        plan = self._get_rollout(rollout_id)
        next_phase = self.get_next_phase(plan.current_phase)

        if next_phase is None:
            raise ValueError("Already in final phase")

        next_traffic = PHASE_TRAFFIC_PERCENT[next_phase]

        return self.increase_traffic(rollout_id, next_traffic)

    def check_and_maybe_auto_rollback(self, rollout_id: str) -> Tuple[bool, Optional[str]]:
        """
        检查并可能自动回滚

        Args:
            rollout_id: 灰度发布ID

        Returns:
            (是否触发了回滚, 回滚原因)
        """
        plan = self._get_rollout(rollout_id)

        if plan.status != RolloutStatus.IN_PROGRESS:
            return False, None

        if self._analytics is None:
            return False, None

        error_check = self._check_error_rate(plan)
        if not error_check.passed:
            self.rollback(rollout_id, reason=f"Error rate exceeded threshold: {error_check.reason}")
            return True, error_check.reason

        return False, None

    def _check_error_rate(self, plan: RolloutPlan) -> RolloutCheckResult:
        """
        检查错误率

        Args:
            plan: 灰度发布计划

        Returns:
            检查结果
        """
        if self._analytics is None:
            return RolloutCheckResult(passed=True, reason="No analytics configured")

        try:
            variant_metrics = self._analytics.get_variant_metrics(
                plan.test_id, plan.variant_id
            )

            error_metric = variant_metrics.get("error_rate")
            if error_metric is None:
                return RolloutCheckResult(
                    passed=True,
                    reason="No error rate data available",
                    metrics={"error_rate": None},
                )

            if error_metric.sample_size < plan.min_sample_size:
                return RolloutCheckResult(
                    passed=False,
                    reason=f"Sample size too small: {error_metric.sample_size} < {plan.min_sample_size}",
                    metrics={"sample_size": error_metric.sample_size},
                )

            if error_metric.mean > plan.error_rate_threshold:
                return RolloutCheckResult(
                    passed=False,
                    reason=f"Error rate {error_metric.mean:.4f} exceeds threshold {plan.error_rate_threshold:.4f}",
                    metrics={
                        "error_rate": error_metric.mean,
                        "threshold": plan.error_rate_threshold,
                    },
                )

            return RolloutCheckResult(
                passed=True,
                reason="Error rate within threshold",
                metrics={"error_rate": error_metric.mean},
            )

        except Exception as e:
            return RolloutCheckResult(
                passed=True,
                reason=f"Error checking error rate: {e}",
            )

    def _check_response_time(self, plan: RolloutPlan) -> RolloutCheckResult:
        """
        检查响应时间

        Args:
            plan: 灰度发布计划

        Returns:
            检查结果
        """
        if self._analytics is None:
            return RolloutCheckResult(passed=True, reason="No analytics configured")

        try:
            comparison = self._analytics.compare_variants(plan.test_id)

            response_time_results = comparison.metrics.get("response_time", [])
            if not response_time_results:
                return RolloutCheckResult(
                    passed=True,
                    reason="No response time data available",
                )

            for result in response_time_results:
                if result.variant_b_id == plan.variant_id:
                    if result.mean_b > result.mean_a * (1 + plan.response_time_degradation_threshold):
                        return RolloutCheckResult(
                            passed=False,
                            reason=(
                                f"Response time degraded: {result.mean_b:.2f}ms vs "
                                f"{result.mean_a:.2f}ms (threshold: {plan.response_time_degradation_threshold*100:.0f}%)"
                            ),
                            metrics={
                                "variant_a_time": result.mean_a,
                                "variant_b_time": result.mean_b,
                                "degradation_ratio": result.mean_b / result.mean_a - 1,
                                "threshold": plan.response_time_degradation_threshold,
                            },
                        )

            return RolloutCheckResult(
                passed=True,
                reason="Response time within threshold",
            )

        except Exception as e:
            return RolloutCheckResult(
                passed=True,
                reason=f"Error checking response time: {e}",
            )

    def _check_quality_score(self, plan: RolloutPlan) -> RolloutCheckResult:
        """
        检查质量评分

        Args:
            plan: 灰度发布计划

        Returns:
            检查结果
        """
        if self._analytics is None:
            return RolloutCheckResult(passed=True, reason="No analytics configured")

        try:
            comparison = self._analytics.compare_variants(plan.test_id)

            quality_results = comparison.metrics.get("answer_quality_score", [])
            if not quality_results:
                return RolloutCheckResult(
                    passed=True,
                    reason="No quality score data available",
                )

            for result in quality_results:
                if result.variant_b_id == plan.variant_id:
                    if result.mean_b < result.mean_a * (1 - plan.quality_score_drop_threshold):
                        return RolloutCheckResult(
                            passed=False,
                            reason=(
                                f"Quality score dropped: {result.mean_b:.2f} vs "
                                f"{result.mean_a:.2f} (threshold: {plan.quality_score_drop_threshold*100:.0f}%)"
                            ),
                            metrics={
                                "variant_a_score": result.mean_a,
                                "variant_b_score": result.mean_b,
                                "drop_ratio": 1 - result.mean_b / result.mean_a,
                                "threshold": plan.quality_score_drop_threshold,
                            },
                        )

            return RolloutCheckResult(
                passed=True,
                reason="Quality score within threshold",
            )

        except Exception as e:
            return RolloutCheckResult(
                passed=True,
                reason=f"Error checking quality score: {e}",
            )

    def _get_phase_for_traffic(self, traffic_percent: float) -> Optional[RolloutPhase]:
        """
        根据流量百分比获取阶段

        Args:
            traffic_percent: 流量百分比

        Returns:
            对应的阶段
        """
        if traffic_percent >= 100.0:
            return RolloutPhase.PHASE_100
        elif traffic_percent >= 50.0:
            return RolloutPhase.PHASE_50
        elif traffic_percent >= 30.0:
            return RolloutPhase.PHASE_30
        elif traffic_percent > 0:
            return RolloutPhase.PHASE_10
        else:
            return None

    def _get_rollout(self, rollout_id: str) -> RolloutPlan:
        """
        获取灰度发布计划

        Args:
            rollout_id: 灰度发布ID

        Returns:
            灰度发布计划

        Raises:
            KeyError: 如果灰度发布计划不存在
        """
        if rollout_id not in self._rollouts:
            raise KeyError(f"Rollout {rollout_id} not found")
        return self._rollouts[rollout_id]

    def list_rollouts(self, status: Optional[RolloutStatus] = None) -> List[RolloutPlan]:
        """
        列出灰度发布计划

        Args:
            status: 可选的状态过滤

        Returns:
            灰度发布计划列表
        """
        rollouts = list(self._rollouts.values())
        if status:
            rollouts = [r for r in rollouts if r.status == status]
        return rollouts


_default_manager: Optional[RolloutManager] = None


def get_rollout_manager() -> RolloutManager:
    """获取默认的灰度发布管理器实例"""
    global _default_manager
    if _default_manager is None:
        _default_manager = RolloutManager()
    return _default_manager
