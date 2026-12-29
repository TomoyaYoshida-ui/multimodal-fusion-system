"""
快速测试脚本 - 验证灰度发布功能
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

RolloutStatus = _rollout_module.RolloutStatus
RolloutPhase = _rollout_module.RolloutPhase
RolloutManager = _rollout_module.RolloutManager


def run_tests():
    tests_passed = 0
    tests_failed = 0

    def test(name, func):
        nonlocal tests_passed, tests_failed
        try:
            func()
            print(f"  ✓ {name}")
            tests_passed += 1
        except Exception as e:
            print(f"  ✗ {name}: {e}")
            tests_failed += 1

    print("Testing RolloutStatus...")
    def test_status():
        assert RolloutStatus.NOT_STARTED == "not_started"
        assert RolloutStatus.IN_PROGRESS == "in_progress"
        assert RolloutStatus.PAUSED == "paused"
        assert RolloutStatus.COMPLETED == "completed"
        assert RolloutStatus.ROLLED_BACK == "rolled_back"
    test("status values", test_status)

    print("\nTesting RolloutPhase...")
    def test_phase():
        assert RolloutPhase.PHASE_10 == "phase_10"
        assert RolloutPhase.PHASE_30 == "phase_30"
        assert RolloutPhase.PHASE_50 == "phase_50"
        assert RolloutPhase.PHASE_100 == "phase_100"
    test("phase values", test_phase)

    print("\nTesting RolloutManager creation...")
    manager = RolloutManager()
    def test_create():
        plan = manager.create_rollout(test_id="test-1", variant_id="v1", initial_traffic=0.1)
        assert plan.test_id == "test-1"
        assert plan.variant_id == "v1"
        assert plan.status == RolloutStatus.NOT_STARTED
        assert plan.current_traffic_percent == 10.0
        assert plan.current_phase == RolloutPhase.PHASE_10
        return plan
    plan = test_create()
    test("create rollout", lambda: None)

    print("\nTesting start_rollout...")
    def test_start():
        nonlocal plan
        plan = manager.start_rollout(plan.id)
        assert plan.status == RolloutStatus.IN_PROGRESS
        assert plan.started_at is not None
        assert plan.phase_start_time is not None
    test("start rollout", test_start)

    print("\nTesting pause_rollout...")
    def test_pause():
        nonlocal plan
        plan = manager.pause_rollout(plan.id, reason="test pause")
        assert plan.status == RolloutStatus.PAUSED
        assert plan.pause_reason == "test pause"
    test("pause rollout", test_pause)

    print("\nTesting resume_rollout...")
    def test_resume():
        nonlocal plan
        plan = manager.resume_rollout(plan.id)
        assert plan.status == RolloutStatus.IN_PROGRESS
        assert plan.pause_reason is None
    test("resume rollout", test_resume)

    print("\nTesting increase_traffic...")
    def test_increase():
        nonlocal plan
        plan = manager.increase_traffic(plan.id, 30.0)
        assert plan.current_traffic_percent == 30.0
        assert plan.current_phase == RolloutPhase.PHASE_30
    test("increase traffic", test_increase)

    print("\nTesting rollout_full...")
    def test_full():
        nonlocal plan
        plan = manager.rollout_full(plan.id)
        assert plan.current_traffic_percent == 100.0
        assert plan.status == RolloutStatus.COMPLETED
        assert plan.completed_at is not None
    test("full rollout", test_full)

    print("\nTesting rollback...")
    manager2 = RolloutManager()
    plan2 = manager2.create_rollout(test_id="test-2", variant_id="v2", initial_traffic=0.1)
    manager2.start_rollout(plan2.id)
    def test_rollback():
        nonlocal plan2
        plan2 = manager2.rollback(plan2.id, reason="test rollback")
        assert plan2.status == RolloutStatus.ROLLED_BACK
        assert plan2.rollback_reason == "test rollback"
        assert plan2.current_traffic_percent == 0.0
    test("rollback", test_rollback)

    print("\nTesting get_rollout_by_test...")
    def test_get_by_test():
        found = manager.get_rollout_by_test("test-1")
        assert found is not None
        assert found.id == plan.id
        not_found = manager.get_rollout_by_test("nonexistent")
        assert not_found is None
    test("get by test", test_get_by_test)

    print("\nTesting get_next_phase...")
    def test_next_phase():
        assert manager.get_next_phase(None) == RolloutPhase.PHASE_10
        assert manager.get_next_phase(RolloutPhase.PHASE_10) == RolloutPhase.PHASE_30
        assert manager.get_next_phase(RolloutPhase.PHASE_30) == RolloutPhase.PHASE_50
        assert manager.get_next_phase(RolloutPhase.PHASE_50) == RolloutPhase.PHASE_100
        assert manager.get_next_phase(RolloutPhase.PHASE_100) is None
    test("get next phase", test_next_phase)

    print("\nTesting list_rollouts...")
    def test_list():
        all_rollouts = manager.list_rollouts()
        assert len(all_rollouts) == 1
        completed = manager.list_rollouts(status=RolloutStatus.COMPLETED)
        assert len(completed) == 1
    test("list rollouts", test_list)

    print("\nTesting history...")
    def test_history():
        assert len(plan.history) >= 5
        actions = [h["action"] for h in plan.history]
        assert "created" in actions
        assert "started" in actions
        assert "paused" in actions
        assert "resumed" in actions
        assert "traffic_increased" in actions
        assert "full_rollout" in actions
    test("history tracking", test_history)

    print("\nTesting can_advance_phase...")
    manager3 = RolloutManager()
    plan3 = manager3.create_rollout(test_id="test-3", variant_id="v3", initial_traffic=0.1)
    manager3.start_rollout(plan3.id)
    def test_can_advance():
        result = manager3.can_advance_phase(plan3.id)
        assert result.passed is False
        assert "Observation period not met" in result.reason
    test("can advance (observation period not met)", test_can_advance)

    def test_can_advance_after_period():
        plan3.phase_start_time = time.time() - 7200
        result = manager3.can_advance_phase(plan3.id)
        assert result.passed is True
    test("can advance (after observation period)", test_can_advance_after_period)

    print("\nTesting advance_phase...")
    def test_advance_phase():
        nonlocal plan3
        plan3 = manager3.advance_phase(plan3.id)
        assert plan3.current_phase == RolloutPhase.PHASE_30
        assert plan3.current_traffic_percent == 30.0
    test("advance phase", test_advance_phase)

    print("\n" + "=" * 60)
    print(f"Tests passed: {tests_passed}")
    print(f"Tests failed: {tests_failed}")
    if tests_failed == 0:
        print("ALL TESTS PASSED!")
    else:
        print("SOME TESTS FAILED!")
    print("=" * 60)

    return tests_failed == 0


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
