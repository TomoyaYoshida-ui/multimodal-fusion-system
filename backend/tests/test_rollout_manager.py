"""
灰度发布单元测试

测试 RolloutManager 的灰度发布功能，包括：
- 灰度发布计划创建
- 开始/暂停/恢复/全量/回滚
- 分阶段流量管理
- 自动放量条件检查
- 自动回滚机制
- 状态枚举
"""

import os
import sys
import time

_backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

_ab_testing_dir = os.path.join(_backend_dir, "services", "ab_testing")
if _ab_testing_dir not in sys.path:
    sys.path.insert(0, _ab_testing_dir)

import importlib.util
_analytics_spec = importlib.util.spec_from_file_location(
    "analytics", os.path.join(_ab_testing_dir, "analytics.py")
)
_analytics_module = importlib.util.module_from_spec(_analytics_spec)
sys.modules["analytics"] = _analytics_module
_analytics_spec.loader.exec_module(_analytics_module)

_rollout_spec = importlib.util.spec_from_file_location(
    "rollout", os.path.join(_ab_testing_dir, "rollout.py")
)
_rollout_module = importlib.util.module_from_spec(_rollout_spec)
sys.modules["rollout"] = _rollout_module
_rollout_spec.loader.exec_module(_rollout_module)

PHASE_OBSERVATION_PERIOD = _rollout_module.PHASE_OBSERVATION_PERIOD
PHASE_TRAFFIC_PERCENT = _rollout_module.PHASE_TRAFFIC_PERCENT
ROLLOUT_PHASES = _rollout_module.ROLLOUT_PHASES
RolloutCheckResult = _rollout_module.RolloutCheckResult
RolloutManager = _rollout_module.RolloutManager
RolloutPhase = _rollout_module.RolloutPhase
RolloutPlan = _rollout_module.RolloutPlan
RolloutStatus = _rollout_module.RolloutStatus


class TestRolloutStatus:
    """灰度发布状态枚举测试"""

    def test_status_values(self):
        """测试状态枚举值"""
        assert RolloutStatus.NOT_STARTED == "not_started"
        assert RolloutStatus.IN_PROGRESS == "in_progress"
        assert RolloutStatus.PAUSED == "paused"
        assert RolloutStatus.COMPLETED == "completed"
        assert RolloutStatus.ROLLED_BACK == "rolled_back"

    def test_status_is_string_enum(self):
        """测试状态是字符串枚举"""
        assert isinstance(RolloutStatus.NOT_STARTED, str)
        assert str(RolloutStatus.IN_PROGRESS) == "in_progress"


class TestRolloutPhase:
    """灰度发布阶段枚举测试"""

    def test_phase_values(self):
        """测试阶段枚举值"""
        assert RolloutPhase.PHASE_10 == "phase_10"
        assert RolloutPhase.PHASE_30 == "phase_30"
        assert RolloutPhase.PHASE_50 == "phase_50"
        assert RolloutPhase.PHASE_100 == "phase_100"

    def test_rollout_phases_order(self):
        """测试阶段顺序"""
        assert ROLLOUT_PHASES == [
            RolloutPhase.PHASE_10,
            RolloutPhase.PHASE_30,
            RolloutPhase.PHASE_50,
            RolloutPhase.PHASE_100,
        ]

    def test_phase_traffic_percent(self):
        """测试阶段对应的流量百分比"""
        assert PHASE_TRAFFIC_PERCENT[RolloutPhase.PHASE_10] == 10.0
        assert PHASE_TRAFFIC_PERCENT[RolloutPhase.PHASE_30] == 30.0
        assert PHASE_TRAFFIC_PERCENT[RolloutPhase.PHASE_50] == 50.0
        assert PHASE_TRAFFIC_PERCENT[RolloutPhase.PHASE_100] == 100.0

    def test_phase_observation_period(self):
        """测试阶段观察期"""
        assert PHASE_OBSERVATION_PERIOD[RolloutPhase.PHASE_10] > 0
        assert PHASE_OBSERVATION_PERIOD[RolloutPhase.PHASE_30] > 0
        assert PHASE_OBSERVATION_PERIOD[RolloutPhase.PHASE_50] > 0
        assert PHASE_OBSERVATION_PERIOD[RolloutPhase.PHASE_100] == 0


class TestRolloutManagerCreation:
    """灰度发布创建测试"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.manager = RolloutManager()

    def test_create_rollout(self):
        """测试创建灰度发布计划"""
        plan = self.manager.create_rollout(
            test_id="test-1",
            variant_id="variant-b",
            initial_traffic=0.1,
        )

        assert plan.id is not None
        assert plan.test_id == "test-1"
        assert plan.variant_id == "variant-b"
        assert plan.status == RolloutStatus.NOT_STARTED
        assert plan.current_traffic_percent == 10.0
        assert plan.current_phase == RolloutPhase.PHASE_10
        assert plan.created_at > 0
        assert plan.started_at is None
        assert len(plan.history) == 1
        assert plan.history[0]["action"] == "created"

    def test_create_rollout_with_custom_thresholds(self):
        """测试使用自定义阈值创建"""
        plan = self.manager.create_rollout(
            test_id="test-1",
            variant_id="variant-b",
            initial_traffic=0.2,
            error_rate_threshold=0.03,
            response_time_degradation_threshold=0.15,
            quality_score_drop_threshold=0.05,
            min_sample_size=200,
        )

        assert plan.error_rate_threshold == 0.03
        assert plan.response_time_degradation_threshold == 0.15
        assert plan.quality_score_drop_threshold == 0.05
        assert plan.min_sample_size == 200
        assert plan.current_traffic_percent == 20.0
        assert plan.current_phase == RolloutPhase.PHASE_30

    def test_create_duplicate_rollout_raises(self):
        """测试为同一测试创建重复灰度发布"""
        self.manager.create_rollout(test_id="test-1", variant_id="v1")

        try:
            self.manager.create_rollout(test_id="test-1", variant_id="v2")
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "already exists" in str(e)

    def test_get_rollout_by_test(self):
        """测试通过测试ID获取灰度发布"""
        plan = self.manager.create_rollout(test_id="test-1", variant_id="v1")

        found = self.manager.get_rollout_by_test("test-1")
        assert found is not None
        assert found.id == plan.id

        not_found = self.manager.get_rollout_by_test("nonexistent")
        assert not_found is None

    def test_get_rollout_status(self):
        """测试获取灰度发布状态"""
        plan = self.manager.create_rollout(test_id="test-1", variant_id="v1")

        status = self.manager.get_rollout_status(plan.id)
        assert status.id == plan.id
        assert status.test_id == "test-1"

    def test_get_nonexistent_rollout_raises(self):
        """测试获取不存在的灰度发布"""
        try:
            self.manager.get_rollout_status("nonexistent")
            assert False, "Should have raised KeyError"
        except KeyError as e:
            assert "not found" in str(e)


class TestRolloutLifecycle:
    """灰度发布生命周期测试"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.manager = RolloutManager()
        self.plan = self.manager.create_rollout(
            test_id="test-1",
            variant_id="variant-b",
            initial_traffic=0.1,
        )

    def test_start_rollout(self):
        """测试开始灰度发布"""
        plan = self.manager.start_rollout(self.plan.id)

        assert plan.status == RolloutStatus.IN_PROGRESS
        assert plan.started_at is not None
        assert plan.phase_start_time is not None
        assert len(plan.history) == 2
        assert plan.history[1]["action"] == "started"

    def test_start_already_started_raises(self):
        """测试重复开始"""
        self.manager.start_rollout(self.plan.id)

        try:
            self.manager.start_rollout(self.plan.id)
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "Cannot start" in str(e)

    def test_pause_rollout(self):
        """测试暂停灰度发布"""
        self.manager.start_rollout(self.plan.id)
        plan = self.manager.pause_rollout(self.plan.id, reason="testing pause")

        assert plan.status == RolloutStatus.PAUSED
        assert plan.pause_reason == "testing pause"
        assert any(h["action"] == "paused" for h in plan.history)

    def test_pause_not_started_raises(self):
        """测试暂停未开始的发布"""
        try:
            self.manager.pause_rollout(self.plan.id)
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "Cannot pause" in str(e)

    def test_resume_rollout(self):
        """测试恢复灰度发布"""
        self.manager.start_rollout(self.plan.id)
        self.manager.pause_rollout(self.plan.id, reason="pause")
        plan = self.manager.resume_rollout(self.plan.id)

        assert plan.status == RolloutStatus.IN_PROGRESS
        assert plan.pause_reason is None
        assert any(h["action"] == "resumed" for h in plan.history)

    def test_resume_not_paused_raises(self):
        """测试恢复未暂停的发布"""
        self.manager.start_rollout(self.plan.id)

        try:
            self.manager.resume_rollout(self.plan.id)
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "Cannot resume" in str(e)

    def test_increase_traffic(self):
        """测试增加流量"""
        self.manager.start_rollout(self.plan.id)
        plan = self.manager.increase_traffic(self.plan.id, 30.0)

        assert plan.current_traffic_percent == 30.0
        assert plan.current_phase == RolloutPhase.PHASE_30
        assert plan.status == RolloutStatus.IN_PROGRESS
        assert any(h["action"] == "traffic_increased" for h in plan.history)

    def test_increase_traffic_to_100_completes(self):
        """测试增加到100%自动标记为完成"""
        self.manager.start_rollout(self.plan.id)
        plan = self.manager.increase_traffic(self.plan.id, 100.0)

        assert plan.current_traffic_percent == 100.0
        assert plan.current_phase == RolloutPhase.PHASE_100
        assert plan.status == RolloutStatus.COMPLETED
        assert plan.completed_at is not None

    def test_increase_traffic_lower_raises(self):
        """测试流量降低抛出异常"""
        self.manager.start_rollout(self.plan.id)

        try:
            self.manager.increase_traffic(self.plan.id, 5.0)
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "must be greater than" in str(e)

    def test_increase_traffic_over_100_raises(self):
        """测试流量超过100%抛出异常"""
        self.manager.start_rollout(self.plan.id)

        try:
            self.manager.increase_traffic(self.plan.id, 150.0)
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "cannot exceed 100%" in str(e)

    def test_increase_traffic_from_paused(self):
        """测试从暂停状态增加流量"""
        self.manager.start_rollout(self.plan.id)
        self.manager.pause_rollout(self.plan.id)
        plan = self.manager.increase_traffic(self.plan.id, 30.0)

        assert plan.status == RolloutStatus.IN_PROGRESS
        assert plan.current_traffic_percent == 30.0

    def test_rollout_full(self):
        """测试全量发布"""
        self.manager.start_rollout(self.plan.id)
        plan = self.manager.rollout_full(self.plan.id)

        assert plan.current_traffic_percent == 100.0
        assert plan.current_phase == RolloutPhase.PHASE_100
        assert plan.status == RolloutStatus.COMPLETED
        assert plan.completed_at is not None
        assert any(h["action"] == "full_rollout" for h in plan.history)

    def test_rollback(self):
        """测试回滚"""
        self.manager.start_rollout(self.plan.id)
        plan = self.manager.rollback(self.plan.id, reason="found bug")

        assert plan.status == RolloutStatus.ROLLED_BACK
        assert plan.rolled_back_at is not None
        assert plan.rollback_reason == "found bug"
        assert plan.current_traffic_percent == 0.0
        assert any(h["action"] == "rolled_back" for h in plan.history)

    def test_rollback_not_started_raises(self):
        """测试回滚未开始的发布"""
        try:
            self.manager.rollback(self.plan.id)
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "Cannot rollback" in str(e)

    def test_rollback_already_rolled_back_raises(self):
        """测试重复回滚"""
        self.manager.start_rollout(self.plan.id)
        self.manager.rollback(self.plan.id)

        try:
            self.manager.rollback(self.plan.id)
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "Cannot rollback" in str(e)


class TestPhaseManagement:
    """阶段管理测试"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.manager = RolloutManager()

    def test_get_next_phase(self):
        """测试获取下一个阶段"""
        assert self.manager.get_next_phase(None) == RolloutPhase.PHASE_10
        assert self.manager.get_next_phase(RolloutPhase.PHASE_10) == RolloutPhase.PHASE_30
        assert self.manager.get_next_phase(RolloutPhase.PHASE_30) == RolloutPhase.PHASE_50
        assert self.manager.get_next_phase(RolloutPhase.PHASE_50) == RolloutPhase.PHASE_100
        assert self.manager.get_next_phase(RolloutPhase.PHASE_100) is None

    def test_get_phase_for_traffic(self):
        """测试根据流量获取阶段"""
        assert self.manager._get_phase_for_traffic(0.0) is None
        assert self.manager._get_phase_for_traffic(5.0) == RolloutPhase.PHASE_10
        assert self.manager._get_phase_for_traffic(10.0) == RolloutPhase.PHASE_10
        assert self.manager._get_phase_for_traffic(25.0) == RolloutPhase.PHASE_30
        assert self.manager._get_phase_for_traffic(30.0) == RolloutPhase.PHASE_30
        assert self.manager._get_phase_for_traffic(45.0) == RolloutPhase.PHASE_50
        assert self.manager._get_phase_for_traffic(50.0) == RolloutPhase.PHASE_50
        assert self.manager._get_phase_for_traffic(99.0) == RolloutPhase.PHASE_100
        assert self.manager._get_phase_for_traffic(100.0) == RolloutPhase.PHASE_100

    def test_can_advance_phase_not_in_progress(self):
        """测试非进行中的发布不能推进阶段"""
        plan = self.manager.create_rollout(test_id="test-1", variant_id="v1")
        result = self.manager.can_advance_phase(plan.id)

        assert result.passed is False
        assert "not in progress" in result.reason

    def test_can_advance_phase_observation_period_not_met(self):
        """测试观察期未满足不能推进阶段"""
        plan = self.manager.create_rollout(test_id="test-1", variant_id="v1", initial_traffic=0.1)
        self.manager.start_rollout(plan.id)

        result = self.manager.can_advance_phase(plan.id)

        assert result.passed is False
        assert "Observation period not met" in result.reason
        assert "elapsed" in result.metrics
        assert "observation_period" in result.metrics

    def test_can_advance_phase_final_phase(self):
        """测试最后阶段不能再推进"""
        plan = self.manager.create_rollout(test_id="test-1", variant_id="v1", initial_traffic=1.0)
        self.manager.start_rollout(plan.id)

        result = self.manager.can_advance_phase(plan.id)

        assert result.passed is False
        assert "final phase" in result.reason

    def test_can_advance_phase_no_analytics(self):
        """测试没有分析器时的检查（应跳过指标检查）"""
        plan = self.manager.create_rollout(test_id="test-1", variant_id="v1", initial_traffic=0.1)
        self.manager.start_rollout(plan.id)
        plan.phase_start_time = time.time() - 7200

        result = self.manager.can_advance_phase(plan.id)

        assert result.passed is True
        assert "No analytics configured" in result.reason

    def test_advance_phase_success(self):
        """测试成功推进阶段"""
        plan = self.manager.create_rollout(test_id="test-1", variant_id="v1", initial_traffic=0.1)
        self.manager.start_rollout(plan.id)
        plan.phase_start_time = time.time() - 7200

        updated = self.manager.advance_phase(plan.id)

        assert updated.current_phase == RolloutPhase.PHASE_30
        assert updated.current_traffic_percent == 30.0

    def test_advance_phase_full_cycle(self):
        """测试完整的阶段推进周期"""
        plan = self.manager.create_rollout(test_id="test-1", variant_id="v1", initial_traffic=0.1)
        self.manager.start_rollout(plan.id)

        plan.phase_start_time = time.time() - 7200
        plan = self.manager.advance_phase(plan.id)
        assert plan.current_phase == RolloutPhase.PHASE_30

        plan.phase_start_time = time.time() - 10000
        plan = self.manager.advance_phase(plan.id)
        assert plan.current_phase == RolloutPhase.PHASE_50

        plan.phase_start_time = time.time() - 20000
        plan = self.manager.advance_phase(plan.id)
        assert plan.current_phase == RolloutPhase.PHASE_100
        assert plan.status == RolloutStatus.COMPLETED


class TestRollbackMechanism:
    """回滚机制测试"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.manager = RolloutManager()

    def test_manual_rollback_from_in_progress(self):
        """测试从进行中手动回滚"""
        plan = self.manager.create_rollout(test_id="test-1", variant_id="v1")
        self.manager.start_rollout(plan.id)

        rolled_back = self.manager.rollback(plan.id, reason="manual rollback")
        assert rolled_back.status == RolloutStatus.ROLLED_BACK
        assert rolled_back.rollback_reason == "manual rollback"
        assert rolled_back.current_traffic_percent == 0.0

    def test_manual_rollback_from_paused(self):
        """测试从暂停状态手动回滚"""
        plan = self.manager.create_rollout(test_id="test-1", variant_id="v1")
        self.manager.start_rollout(plan.id)
        self.manager.pause_rollout(plan.id)

        rolled_back = self.manager.rollback(plan.id)
        assert rolled_back.status == RolloutStatus.ROLLED_BACK

    def test_manual_rollback_from_completed(self):
        """测试从完成状态手动回滚"""
        plan = self.manager.create_rollout(test_id="test-1", variant_id="v1")
        self.manager.start_rollout(plan.id)
        self.manager.rollout_full(plan.id)

        rolled_back = self.manager.rollback(plan.id, reason="found issue after full rollout")
        assert rolled_back.status == RolloutStatus.ROLLED_BACK
        assert rolled_back.rollback_reason == "found issue after full rollout"

    def test_auto_rollback_no_analytics(self):
        """测试没有分析器时自动回滚检查"""
        plan = self.manager.create_rollout(test_id="test-1", variant_id="v1")
        self.manager.start_rollout(plan.id)

        rolled_back, reason = self.manager.check_and_maybe_auto_rollback(plan.id)
        assert rolled_back is False
        assert reason is None

    def test_auto_rollback_not_in_progress(self):
        """测试非进行中状态不触发自动回滚"""
        plan = self.manager.create_rollout(test_id="test-1", variant_id="v1")

        rolled_back, reason = self.manager.check_and_maybe_auto_rollback(plan.id)
        assert rolled_back is False
        assert reason is None


class TestListRollouts:
    """列出灰度发布测试"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.manager = RolloutManager()

    def test_list_all_rollouts(self):
        """测试列出所有灰度发布"""
        self.manager.create_rollout(test_id="test-1", variant_id="v1")
        self.manager.create_rollout(test_id="test-2", variant_id="v2")

        rollouts = self.manager.list_rollouts()
        assert len(rollouts) == 2

    def test_list_rollouts_by_status(self):
        """测试按状态过滤"""
        p1 = self.manager.create_rollout(test_id="test-1", variant_id="v1")
        p2 = self.manager.create_rollout(test_id="test-2", variant_id="v2")
        self.manager.start_rollout(p2.id)

        not_started = self.manager.list_rollouts(status=RolloutStatus.NOT_STARTED)
        assert len(not_started) == 1
        assert not_started[0].id == p1.id

        in_progress = self.manager.list_rollouts(status=RolloutStatus.IN_PROGRESS)
        assert len(in_progress) == 1
        assert in_progress[0].id == p2.id

    def test_list_rollouts_empty(self):
        """测试空列表"""
        rollouts = self.manager.list_rollouts()
        assert len(rollouts) == 0


class TestRolloutPlanHistory:
    """灰度发布历史记录测试"""

    def setup_method(self):
        """每个测试方法前的初始化"""
        self.manager = RolloutManager()

    def test_history_tracks_all_actions(self):
        """测试历史记录追踪所有操作"""
        plan = self.manager.create_rollout(test_id="test-1", variant_id="v1")
        self.manager.start_rollout(plan.id)
        self.manager.pause_rollout(plan.id, reason="test")
        self.manager.resume_rollout(plan.id)
        self.manager.rollback(plan.id, reason="done")

        actions = [h["action"] for h in plan.history]
        assert actions == [
            "created",
            "started",
            "paused",
            "resumed",
            "rolled_back",
        ]

    def test_history_has_timestamps(self):
        """测试历史记录有时间戳"""
        plan = self.manager.create_rollout(test_id="test-1", variant_id="v1")

        assert len(plan.history) == 1
        assert "timestamp" in plan.history[0]
        assert plan.history[0]["timestamp"] > 0

    def test_history_has_details(self):
        """测试历史记录有详情"""
        plan = self.manager.create_rollout(
            test_id="test-1",
            variant_id="v1",
            initial_traffic=0.2,
        )

        assert plan.history[0]["details"]["initial_traffic"] == 0.2
        assert plan.history[0]["details"]["variant_id"] == "v1"


class TestDefaultManager:
    """默认管理器单例测试"""

    def test_get_rollout_manager_returns_singleton(self):
        """测试获取默认管理器返回单例"""
        get_rollout_manager = _rollout_module.get_rollout_manager
        original = _rollout_module._default_manager
        _rollout_module._default_manager = None

        try:
            m1 = get_rollout_manager()
            m2 = get_rollout_manager()
            assert m1 is m2
        finally:
            _rollout_module._default_manager = original

    def test_set_analytics(self):
        """测试设置分析器"""
        manager = RolloutManager()

        class MockAnalytics:
            pass

        analytics = MockAnalytics()
        manager.set_analytics(analytics)
        assert manager._analytics is analytics
