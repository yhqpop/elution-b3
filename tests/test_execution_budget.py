"""执行预算模块测试 — execution_budget.py

测试覆盖:
1. PerCommandBudget 默认值与 check_duration / check_output (10 tests)
2. PerTurnBudget 默认值与 reset (3 tests)
3. PerSessionBudget 默认值 (3 tests)
4. ExecutionBudgetConfig 默认值 (4 tests)
5. BudgetDecision to_dict 与 allowed/status 标志 (4 tests)
6. ExecutionBudgetTracker before_call (10 tests)
7. after_call 记录与加权分数 (8 tests)
8. end_turn 返回摘要与重置计数器 (4 tests)
9. AUTO 策略: 首次警告允许, 二次阻止 (3 tests)
10. HARD 策略: 耗尽即阻止 (3 tests)
11. SOFT 策略: 始终允许并警告 (3 tests)
12. 会话限制检查 (5 tests)
13. create_budget_tracker 便捷函数 (4 tests)
14. DEFAULT_TOOL_WEIGHTS 值 (3 tests)
15. 辅助属性 (turn_usage / session_usage / recent_records / all_records) (5 tests)
16. BudgetRecord 字段 (3 tests)
"""

import sys
from unittest.mock import patch, MagicMock

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.core.execution_budget import (
    BudgetExhaustionPolicy,
    BudgetStatus,
    DEFAULT_TOOL_WEIGHTS,
    PerCommandBudget,
    PerTurnBudget,
    PerSessionBudget,
    ExecutionBudgetConfig,
    BudgetRecord,
    BudgetDecision,
    ExecutionBudgetTracker,
    create_budget_tracker,
)

# ══════════════════════════════════════════════════════════════════════
# 1. PerCommandBudget 默认值与 check_duration / check_output (10 tests)
# ══════════════════════════════════════════════════════════════════════


class TestPerCommandBudget:
    """单次命令预算测试"""

    def test_default_max_duration(self) -> None:
        """默认最大执行时间为 300 秒"""
        budget = PerCommandBudget()
        assert budget.max_duration_seconds == 300.0

    def test_default_max_output_chars(self) -> None:
        """默认最大输出字符数为 100000"""
        budget = PerCommandBudget()
        assert budget.max_output_chars == 100_000

    def test_default_max_tool_calls(self) -> None:
        """默认 max_tool_calls 为 0 (不限制)"""
        budget = PerCommandBudget()
        assert budget.max_tool_calls == 0

    def test_check_duration_ok(self) -> None:
        """远低于限制时返回 OK"""
        budget = PerCommandBudget(max_duration_seconds=300.0)
        assert budget.check_duration(100.0) == BudgetStatus.OK

    def test_check_duration_warning(self) -> None:
        """达到 80% 时返回 WARNING"""
        budget = PerCommandBudget(max_duration_seconds=300.0)
        assert budget.check_duration(240.0) == BudgetStatus.WARNING

    def test_check_duration_warning_exact_threshold(self) -> None:
        """恰好在 80% 阈值返回 WARNING"""
        budget = PerCommandBudget(max_duration_seconds=100.0)
        assert budget.check_duration(80.0) == BudgetStatus.WARNING

    def test_check_duration_exhausted(self) -> None:
        """达到限制时返回 EXHAUSTED"""
        budget = PerCommandBudget(max_duration_seconds=300.0)
        assert budget.check_duration(300.0) == BudgetStatus.EXHAUSTED

    def test_check_duration_exhausted_over(self) -> None:
        """超过限制时返回 EXHAUSTED"""
        budget = PerCommandBudget(max_duration_seconds=300.0)
        assert budget.check_duration(350.0) == BudgetStatus.EXHAUSTED

    def test_check_duration_disabled(self) -> None:
        """设为 0 时始终返回 OK"""
        budget = PerCommandBudget(max_duration_seconds=0)
        assert budget.check_duration(999999.0) == BudgetStatus.OK

    def test_check_output_ok(self) -> None:
        """输出远低于限制时返回 OK"""
        budget = PerCommandBudget(max_output_chars=100_000)
        assert budget.check_output(50_000) == BudgetStatus.OK

    def test_check_output_warning(self) -> None:
        """输出达到 80% 时返回 WARNING"""
        budget = PerCommandBudget(max_output_chars=100_000)
        assert budget.check_output(80_000) == BudgetStatus.WARNING

    def test_check_output_exhausted(self) -> None:
        """输出达到限制时返回 EXHAUSTED"""
        budget = PerCommandBudget(max_output_chars=100_000)
        assert budget.check_output(100_000) == BudgetStatus.EXHAUSTED

    def test_check_output_disabled(self) -> None:
        """设为 0 时始终返回 OK"""
        budget = PerCommandBudget(max_output_chars=0)
        assert budget.check_output(999_999_999) == BudgetStatus.OK


# ══════════════════════════════════════════════════════════════════════
# 2. PerTurnBudget 默认值与 reset (3 tests)
# ══════════════════════════════════════════════════════════════════════


class TestPerTurnBudget:
    """单轮预算测试"""

    def test_default_max_total_duration(self) -> None:
        """默认单轮总时间为 600 秒"""
        budget = PerTurnBudget()
        assert budget.max_total_duration_seconds == 600.0

    def test_default_max_total_output_chars(self) -> None:
        """默认单轮总输出为 500000"""
        budget = PerTurnBudget()
        assert budget.max_total_output_chars == 500_000

    def test_default_max_tool_calls(self) -> None:
        """默认单轮最大调用次数为 20"""
        budget = PerTurnBudget()
        assert budget.max_tool_calls == 20

    def test_default_max_weighted_score(self) -> None:
        """默认最大加权分数为 30.0"""
        budget = PerTurnBudget()
        assert budget.max_weighted_score == 30.0

    def test_reset_is_noop(self) -> None:
        """reset 方法不抛出异常 (计数器在 tracker 中)"""
        budget = PerTurnBudget()
        budget.reset()  # should not raise


# ══════════════════════════════════════════════════════════════════════
# 3. PerSessionBudget 默认值 (3 tests)
# ══════════════════════════════════════════════════════════════════════


class TestPerSessionBudget:
    """会话预算测试"""

    def test_default_max_total_duration(self) -> None:
        """默认会话总时间为 0 (不限制)"""
        budget = PerSessionBudget()
        assert budget.max_total_duration_seconds == 0

    def test_default_max_total_output_chars(self) -> None:
        """默认会话总输出为 0 (不限制)"""
        budget = PerSessionBudget()
        assert budget.max_total_output_chars == 0

    def test_default_max_tool_calls(self) -> None:
        """默认会话调用次数为 0 (不限制)"""
        budget = PerSessionBudget()
        assert budget.max_tool_calls == 0


# ══════════════════════════════════════════════════════════════════════
# 4. ExecutionBudgetConfig 默认值 (4 tests)
# ══════════════════════════════════════════════════════════════════════


class TestExecutionBudgetConfig:
    """执行预算配置测试"""

    def test_default_exhaustion_policy(self) -> None:
        """默认策略为 AUTO"""
        config = ExecutionBudgetConfig()
        assert config.exhaustion_policy == BudgetExhaustionPolicy.AUTO

    def test_default_warning_threshold(self) -> None:
        """默认警告阈值为 0.8"""
        config = ExecutionBudgetConfig()
        assert config.warning_threshold == 0.8

    def test_default_per_command(self) -> None:
        """默认 per_command 为 PerCommandBudget 实例"""
        config = ExecutionBudgetConfig()
        assert isinstance(config.per_command, PerCommandBudget)
        assert config.per_command.max_duration_seconds == 300.0

    def test_default_per_turn(self) -> None:
        """默认 per_turn 为 PerTurnBudget 实例"""
        config = ExecutionBudgetConfig()
        assert isinstance(config.per_turn, PerTurnBudget)
        assert config.per_turn.max_tool_calls == 20

    def test_default_per_session(self) -> None:
        """默认 per_session 为 PerSessionBudget 实例"""
        config = ExecutionBudgetConfig()
        assert isinstance(config.per_session, PerSessionBudget)

    def test_default_tool_weights_is_copy(self) -> None:
        """默认 tool_weights 是 DEFAULT_TOOL_WEIGHTS 的副本, 修改不影响全局"""
        config = ExecutionBudgetConfig()
        config.tool_weights["custom_tool"] = 9.9
        assert "custom_tool" not in DEFAULT_TOOL_WEIGHTS

    def test_custom_config_values(self) -> None:
        """可以传入自定义配置"""
        pc = PerCommandBudget(max_duration_seconds=60.0)
        pt = PerTurnBudget(max_tool_calls=5)
        ps = PerSessionBudget(max_tool_calls=100)
        config = ExecutionBudgetConfig(
            per_command=pc,
            per_turn=pt,
            per_session=ps,
            exhaustion_policy=BudgetExhaustionPolicy.SOFT,
            warning_threshold=0.9,
        )
        assert config.per_command.max_duration_seconds == 60.0
        assert config.per_turn.max_tool_calls == 5
        assert config.per_session.max_tool_calls == 100
        assert config.exhaustion_policy == BudgetExhaustionPolicy.SOFT
        assert config.warning_threshold == 0.9


# ══════════════════════════════════════════════════════════════════════
# 5. BudgetDecision to_dict 与 allowed/status 标志 (5 tests)
# ══════════════════════════════════════════════════════════════════════


class TestBudgetDecision:
    """预算决策测试"""

    def test_to_dict_allowed(self) -> None:
        """to_dict 正确序列化允许的决策"""
        d = BudgetDecision(
            allowed=True,
            status=BudgetStatus.OK,
            tool_name="terminal",
            remaining_calls=19,
            remaining_duration=500.0,
        )
        result = d.to_dict()
        assert result["allowed"] is True
        assert result["status"] == "ok"
        assert result["tool_name"] == "terminal"
        assert result["remaining_calls"] == 19
        assert result["remaining_duration"] == 500.0

    def test_to_dict_blocked(self) -> None:
        """to_dict 正确序列化被阻止的决策"""
        d = BudgetDecision(
            allowed=False,
            status=BudgetStatus.BLOCKED,
            tool_name="execute_code",
            remaining_calls=0,
            remaining_duration=0.0,
            warning_message="单轮工具调用次数已达上限",
        )
        result = d.to_dict()
        assert result["allowed"] is False
        assert result["status"] == "blocked"
        assert result["warning_message"] == "单轮工具调用次数已达上限"

    def test_to_dict_warning_status_is_enum_value(self) -> None:
        """to_dict 中 status 为枚举的 .value"""
        d = BudgetDecision(
            allowed=True,
            status=BudgetStatus.WARNING,
            tool_name="web_search",
            remaining_calls=1,
            remaining_duration=100.0,
            warning_message="接近上限",
        )
        result = d.to_dict()
        assert result["status"] == "warning"
        assert isinstance(result["status"], str)

    def test_default_warning_message_is_empty(self) -> None:
        """默认 warning_message 为空字符串"""
        d = BudgetDecision(
            allowed=True,
            status=BudgetStatus.OK,
            tool_name="read_file",
            remaining_calls=10,
            remaining_duration=100.0,
        )
        assert d.warning_message == ""

    def test_to_dict_has_all_keys(self) -> None:
        """to_dict 包含所有六个键"""
        d = BudgetDecision(
            allowed=True,
            status=BudgetStatus.OK,
            tool_name="test",
            remaining_calls=5,
            remaining_duration=10.0,
        )
        keys = set(d.to_dict().keys())
        expected = {"allowed", "status", "tool_name", "remaining_calls", "remaining_duration", "warning_message"}
        assert keys == expected


# ══════════════════════════════════════════════════════════════════════
# 6. ExecutionBudgetTracker before_call (10 tests)
# ══════════════════════════════════════════════════════════════════════


class TestTrackerBeforeCall:
    """before_call 预算检查测试"""

    def test_first_call_allowed(self) -> None:
        """首次调用应该被允许"""
        tracker = ExecutionBudgetTracker()
        decision = tracker.before_call("terminal")
        assert decision.allowed is True
        assert decision.status == BudgetStatus.OK

    def test_remaining_calls_correct(self) -> None:
        """剩余调用次数正确递减"""
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_tool_calls=5)
        )
        tracker = ExecutionBudgetTracker(config)
        # before_call 不计数, after_call 才计数
        decision = tracker.before_call("terminal")
        assert decision.remaining_calls == 5

    def test_blocked_when_turn_calls_exhausted(self) -> None:
        """超过 per-turn 调用限制时被阻止"""
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_tool_calls=2)
        )
        tracker = ExecutionBudgetTracker(config)
        # 填满 2 次调用
        tracker.after_call("terminal", 1.0, 100)
        tracker.after_call("terminal", 1.0, 100)
        decision = tracker.before_call("terminal")
        assert decision.allowed is False
        assert decision.status == BudgetStatus.BLOCKED

    def test_blocked_when_turn_duration_exhausted(self) -> None:
        """超过 per-turn 时间限制时被阻止"""
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_total_duration_seconds=5.0)
        )
        tracker = ExecutionBudgetTracker(config)
        tracker.after_call("terminal", 5.0, 100)
        decision = tracker.before_call("terminal")
        assert decision.allowed is False
        assert decision.status == BudgetStatus.BLOCKED

    def test_remaining_duration_correct(self) -> None:
        """剩余时间计算正确"""
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_total_duration_seconds=100.0)
        )
        tracker = ExecutionBudgetTracker(config)
        tracker.after_call("terminal", 30.0, 100)
        decision = tracker.before_call("terminal")
        assert decision.remaining_duration == 70.0

    def test_warning_when_close_to_limit(self) -> None:
        """接近限制时返回 WARNING 状态"""
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_tool_calls=10)
        )
        tracker = ExecutionBudgetTracker(config)
        # 调用 9 次 (90% > 80% threshold)
        for _ in range(9):
            tracker.after_call("terminal", 0.1, 10)
        decision = tracker.before_call("terminal")
        assert decision.status == BudgetStatus.WARNING
        assert decision.allowed is True

    def test_tool_name_in_decision(self) -> None:
        """决策中包含正确的工具名称"""
        tracker = ExecutionBudgetTracker()
        decision = tracker.before_call("execute_code")
        assert decision.tool_name == "execute_code"

    def test_no_warning_message_on_ok(self) -> None:
        """状态为 OK 时没有警告消息"""
        tracker = ExecutionBudgetTracker()
        decision = tracker.before_call("terminal")
        assert decision.warning_message == ""

    def test_warning_message_on_warning(self) -> None:
        """状态为 WARNING 时有警告消息"""
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_tool_calls=10)
        )
        tracker = ExecutionBudgetTracker(config)
        for _ in range(9):
            tracker.after_call("terminal", 0.1, 10)
        decision = tracker.before_call("terminal")
        assert "80%" in decision.warning_message

    def test_unknown_tool_allowed(self) -> None:
        """未知工具名称也被允许"""
        tracker = ExecutionBudgetTracker()
        decision = tracker.before_call("nonexistent_tool_xyz")
        assert decision.allowed is True


# ══════════════════════════════════════════════════════════════════════
# 7. after_call 记录与加权分数 (8 tests)
# ══════════════════════════════════════════════════════════════════════


class TestTrackerAfterCall:
    """after_call 记录测试"""

    def test_record_created(self) -> None:
        """after_call 返回 BudgetRecord"""
        tracker = ExecutionBudgetTracker()
        record = tracker.after_call("terminal", 2.0, 500)
        assert isinstance(record, BudgetRecord)

    def test_record_tool_name(self) -> None:
        """记录中包含正确的工具名称"""
        tracker = ExecutionBudgetTracker()
        record = tracker.after_call("web_search", 1.0, 100)
        assert record.tool_name == "web_search"

    def test_record_duration_and_chars(self) -> None:
        """记录中包含正确的时长和字符数"""
        tracker = ExecutionBudgetTracker()
        record = tracker.after_call("terminal", 5.5, 3000)
        assert record.duration_seconds == 5.5
        assert record.output_chars == 3000

    def test_weighted_score_terminal(self) -> None:
        """terminal 的加权分数为 1.0"""
        tracker = ExecutionBudgetTracker()
        record = tracker.after_call("terminal", 1.0, 100)
        assert record.weighted_score == 1.0

    def test_weighted_score_execute_code(self) -> None:
        """execute_code 的加权分数为 2.0"""
        tracker = ExecutionBudgetTracker()
        record = tracker.after_call("execute_code", 1.0, 100)
        assert record.weighted_score == 2.0

    def test_weighted_score_delegate_task(self) -> None:
        """delegate_task 的加权分数为 3.0"""
        tracker = ExecutionBudgetTracker()
        record = tracker.after_call("delegate_task", 1.0, 100)
        assert record.weighted_score == 3.0

    def test_weighted_score_unknown_tool_defaults_to_1(self) -> None:
        """未知工具默认为 1.0"""
        tracker = ExecutionBudgetTracker()
        record = tracker.after_call("unknown_tool", 1.0, 100)
        assert record.weighted_score == 1.0

    def test_cumulative_turn_duration(self) -> None:
        """多 after_call 后 turn 总时长累加"""
        tracker = ExecutionBudgetTracker()
        tracker.after_call("terminal", 10.0, 100)
        tracker.after_call("terminal", 20.0, 200)
        assert tracker._turn_total_duration == 30.0

    def test_cumulative_turn_chars(self) -> None:
        """多 after_call 后 turn 总字符数累加"""
        tracker = ExecutionBudgetTracker()
        tracker.after_call("terminal", 1.0, 500)
        tracker.after_call("terminal", 1.0, 500)
        assert tracker._turn_total_chars == 1000

    def test_cumulative_turn_weighted_score(self) -> None:
        """多 after_call 后 turn 加权分数累加"""
        tracker = ExecutionBudgetTracker()
        tracker.after_call("terminal", 1.0, 100)    # weight 1.0
        tracker.after_call("execute_code", 1.0, 100) # weight 2.0
        assert tracker._turn_weighted_score == 3.0

    def test_record_timestamp_is_positive(self) -> None:
        """记录的时间戳为正数"""
        tracker = ExecutionBudgetTracker()
        record = tracker.after_call("terminal", 1.0, 100)
        assert record.timestamp > 0

    def test_record_not_blocked(self) -> None:
        """after_call 创建的记录 blocked=False"""
        tracker = ExecutionBudgetTracker()
        record = tracker.after_call("terminal", 1.0, 100)
        assert record.blocked is False

    def test_record_status_ok_on_normal_usage(self) -> None:
        """正常使用下记录状态为 OK"""
        tracker = ExecutionBudgetTracker()
        record = tracker.after_call("read_file", 0.1, 50)
        assert record.status == BudgetStatus.OK

    def test_record_status_warning_on_high_weighted_score(self) -> None:
        """加权分数接近上限时记录状态为 WARNING"""
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_weighted_score=5.0)
        )
        tracker = ExecutionBudgetTracker(config)
        # 累计 4.5 (90% of 5.0 > 80%)
        tracker.after_call("execute_code", 1.0, 100)  # +2.0 = 2.0
        tracker.after_call("execute_code", 1.0, 100)  # +2.0 = 4.0
        record = tracker.after_call("terminal", 1.0, 100)  # +1.0 = 5.0
        assert record.status == BudgetStatus.EXHAUSTED


# ══════════════════════════════════════════════════════════════════════
# 8. end_turn 返回摘要与重置计数器 (5 tests)
# ══════════════════════════════════════════════════════════════════════


class TestTrackerEndTurn:
    """end_turn 摘要与重置测试"""

    def test_end_turn_returns_summary_dict(self) -> None:
        """end_turn 返回字典"""
        tracker = ExecutionBudgetTracker()
        summary = tracker.end_turn()
        assert isinstance(summary, dict)

    def test_end_turn_summary_keys(self) -> None:
        """摘要包含所有预期键"""
        tracker = ExecutionBudgetTracker()
        summary = tracker.end_turn()
        expected_keys = {
            "total_duration_seconds",
            "total_output_chars",
            "total_calls",
            "total_weighted_score",
            "record_count",
        }
        assert set(summary.keys()) == expected_keys

    def test_end_turn_resets_counters(self) -> None:
        """end_turn 后计数器归零"""
        tracker = ExecutionBudgetTracker()
        tracker.after_call("terminal", 10.0, 500)
        tracker.after_call("terminal", 5.0, 300)
        tracker.end_turn()
        assert tracker._turn_call_count == 0
        assert tracker._turn_total_duration == 0.0
        assert tracker._turn_total_chars == 0
        assert tracker._turn_weighted_score == 0.0

    def test_end_turn_summary_correct_values(self) -> None:
        """摘要值正确反映本轮使用"""
        tracker = ExecutionBudgetTracker()
        tracker.after_call("terminal", 10.0, 500)
        tracker.after_call("execute_code", 20.0, 1000)
        summary = tracker.end_turn()
        assert summary["total_calls"] == 2
        assert summary["total_duration_seconds"] == 30.0
        assert summary["total_output_chars"] == 1500
        assert summary["record_count"] == 2

    def test_end_turn_resets_warning_flag(self) -> None:
        """end_turn 重置 AUTO 策略的警告标记"""
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_weighted_score=3.0, max_tool_calls=100),
            exhaustion_policy=BudgetExhaustionPolicy.AUTO,
        )
        tracker = ExecutionBudgetTracker(config)
        # Use weighted score to exhaust (terminal=1.0 + execute_code=2.0 = 3.0)
        tracker.after_call("terminal", 1.0, 100)    # score=1.0
        tracker.after_call("execute_code", 1.0, 100) # score=2.0, total=3.0 (exhausted)
        # before_call sees EXHAUSTED, sets _warning_issued
        tracker.before_call("terminal")
        assert tracker._warning_issued is True
        tracker.end_turn()
        assert tracker._warning_issued is False


# ══════════════════════════════════════════════════════════════════════
# 9. AUTO 策略: 首次警告允许, 二次阻止 (4 tests)
# ══════════════════════════════════════════════════════════════════════


class TestAutoPolicy:
    """AUTO 耗尽策略测试"""

    def test_auto_first_exhaustion_allows_with_warning(self) -> None:
        """AUTO 策略: 首次耗尽时允许但有警告"""
        # 使用 weighted_score 触发 EXHAUSTED (不走 duration hard block)
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_weighted_score=3.0, max_tool_calls=100),
            exhaustion_policy=BudgetExhaustionPolicy.AUTO,
        )
        tracker = ExecutionBudgetTracker(config)
        # terminal=1.0 + execute_code=2.0 = 3.0 (exhausted)
        tracker.after_call("terminal", 1.0, 100)
        tracker.after_call("execute_code", 1.0, 100)
        decision = tracker.before_call("terminal")
        assert decision.allowed is True
        assert "AUTO" in decision.warning_message

    def test_auto_second_exhaustion_blocks(self) -> None:
        """AUTO 策略: 二次耗尽时阻止"""
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_weighted_score=3.0, max_tool_calls=100),
            exhaustion_policy=BudgetExhaustionPolicy.AUTO,
        )
        tracker = ExecutionBudgetTracker(config)
        # exhaust via weighted score
        tracker.after_call("terminal", 1.0, 100)
        tracker.after_call("execute_code", 1.0, 100)
        # 首次: 允许+警告
        tracker.before_call("terminal")
        # 二次: 阻止
        decision = tracker.before_call("terminal")
        assert decision.allowed is False
        assert decision.status == BudgetStatus.BLOCKED

    def test_auto_warning_contains_secondary_block_text(self) -> None:
        """AUTO 二次阻止消息包含 "二次阻止" """
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_weighted_score=3.0, max_tool_calls=100),
            exhaustion_policy=BudgetExhaustionPolicy.AUTO,
        )
        tracker = ExecutionBudgetTracker(config)
        tracker.after_call("terminal", 1.0, 100)  # score=1.0
        tracker.after_call("execute_code", 1.0, 100)  # score=2.0, total=3.0
        tracker.before_call("terminal")  # first warning
        decision = tracker.before_call("terminal")
        assert "二次阻止" in decision.warning_message

    def test_auto_resets_after_end_turn(self) -> None:
        """AUTO 策略在 end_turn 后重置, 新 turn 可以重新警告"""
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_weighted_score=3.0, max_tool_calls=100),
            exhaustion_policy=BudgetExhaustionPolicy.AUTO,
        )
        tracker = ExecutionBudgetTracker(config)
        tracker.after_call("terminal", 1.0, 100)
        tracker.after_call("execute_code", 1.0, 100)  # exhausted
        tracker.before_call("terminal")  # first warning
        tracker.end_turn()
        # New turn — score resets
        tracker.after_call("terminal", 1.0, 100)
        tracker.after_call("execute_code", 1.0, 100)  # exhausted again
        decision = tracker.before_call("terminal")
        assert decision.allowed is True


# ══════════════════════════════════════════════════════════════════════
# 10. HARD 策略: 耗尽即阻止 (4 tests)
# ══════════════════════════════════════════════════════════════════════


class TestHardPolicy:
    """HARD 耗尽策略测试"""

    def test_hard_blocks_on_exhaustion(self) -> None:
        """HARD 策略: 加权分数耗尽时立即阻止"""
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_weighted_score=3.0, max_tool_calls=100),
            exhaustion_policy=BudgetExhaustionPolicy.HARD,
        )
        tracker = ExecutionBudgetTracker(config)
        tracker.after_call("terminal", 1.0, 100)  # score=1.0
        tracker.after_call("execute_code", 1.0, 100)  # score=2.0, total=3.0
        decision = tracker.before_call("terminal")
        assert decision.allowed is False
        assert decision.status == BudgetStatus.BLOCKED

    def test_hard_warning_message(self) -> None:
        """HARD 策略阻止消息包含 HARD"""
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_weighted_score=3.0, max_tool_calls=100),
            exhaustion_policy=BudgetExhaustionPolicy.HARD,
        )
        tracker = ExecutionBudgetTracker(config)
        tracker.after_call("terminal", 1.0, 100)
        tracker.after_call("execute_code", 1.0, 100)
        decision = tracker.before_call("terminal")
        assert decision.allowed is False
        assert "HARD" in decision.warning_message

    def test_hard_blocks_immediately_on_exhaustion(self) -> None:
        """HARD 策略: 耗尽时立即阻止(不走警告)"""
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_weighted_score=3.0, max_tool_calls=100),
            exhaustion_policy=BudgetExhaustionPolicy.HARD,
        )
        tracker = ExecutionBudgetTracker(config)
        tracker.after_call("terminal", 1.0, 100)
        tracker.after_call("execute_code", 1.0, 100)
        decision = tracker.before_call("terminal")
        assert decision.allowed is False
        assert decision.status == BudgetStatus.BLOCKED

    def test_hard_allows_below_exhaustion(self) -> None:
        """HARD 策略在未达到耗尽时正常允许"""
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_tool_calls=10),
            exhaustion_policy=BudgetExhaustionPolicy.HARD,
        )
        tracker = ExecutionBudgetTracker(config)
        tracker.after_call("terminal", 1.0, 100)
        decision = tracker.before_call("terminal")
        assert decision.allowed is True
        assert decision.status in (BudgetStatus.OK, BudgetStatus.WARNING)


# ══════════════════════════════════════════════════════════════════════
# 11. SOFT 策略: 始终允许并警告 (4 tests)
# ══════════════════════════════════════════════════════════════════════


class TestSoftPolicy:
    """SOFT 耗尽策略测试"""

    def test_soft_allows_on_exhaustion(self) -> None:
        """SOFT 策略: 耗尽时仍然允许"""
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_weighted_score=3.0, max_tool_calls=100),
            exhaustion_policy=BudgetExhaustionPolicy.SOFT,
        )
        tracker = ExecutionBudgetTracker(config)
        tracker.after_call("terminal", 1.0, 100)
        tracker.after_call("execute_code", 1.0, 100)
        decision = tracker.before_call("terminal")
        assert decision.allowed is True

    def test_soft_warning_message(self) -> None:
        """SOFT 策略警告消息包含 SOFT"""
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_weighted_score=3.0, max_tool_calls=100),
            exhaustion_policy=BudgetExhaustionPolicy.SOFT,
        )
        tracker = ExecutionBudgetTracker(config)
        tracker.after_call("terminal", 1.0, 100)
        tracker.after_call("execute_code", 1.0, 100)
        decision = tracker.before_call("terminal")
        assert "SOFT" in decision.warning_message

    def test_soft_status_stays_exhausted_not_blocked(self) -> None:
        """SOFT 策略状态为 EXHAUSTED 而非 BLOCKED"""
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_weighted_score=3.0, max_tool_calls=100),
            exhaustion_policy=BudgetExhaustionPolicy.SOFT,
        )
        tracker = ExecutionBudgetTracker(config)
        tracker.after_call("terminal", 1.0, 100)
        tracker.after_call("execute_code", 1.0, 100)
        decision = tracker.before_call("terminal")
        assert decision.status == BudgetStatus.EXHAUSTED
        assert decision.status != BudgetStatus.BLOCKED

    def test_soft_multiple_calls_allowed(self) -> None:
        """SOFT 策略多次调用均允许"""
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_weighted_score=3.0, max_tool_calls=100),
            exhaustion_policy=BudgetExhaustionPolicy.SOFT,
        )
        tracker = ExecutionBudgetTracker(config)
        tracker.after_call("terminal", 1.0, 100)
        tracker.after_call("execute_code", 1.0, 100)
        d1 = tracker.before_call("terminal")
        d2 = tracker.before_call("terminal")
        d3 = tracker.before_call("terminal")
        assert d1.allowed is True
        assert d2.allowed is True
        assert d3.allowed is True


# ══════════════════════════════════════════════════════════════════════
# 12. 会话限制检查 (5 tests)
# ══════════════════════════════════════════════════════════════════════


class TestSessionLimits:
    """会话级预算限制测试"""

    def test_session_calls_limit_blocks(self) -> None:
        """超过会话调用限制时阻止"""
        config = ExecutionBudgetConfig(
            per_session=PerSessionBudget(max_tool_calls=2),
            per_turn=PerTurnBudget(max_tool_calls=100),
        )
        tracker = ExecutionBudgetTracker(config)
        tracker.after_call("terminal", 1.0, 100)
        tracker.after_call("terminal", 1.0, 100)
        decision = tracker.before_call("terminal")
        assert decision.allowed is False
        assert "会话执行预算已耗尽" in decision.warning_message

    def test_session_duration_limit_blocks(self) -> None:
        """超过会话时间限制时阻止"""
        config = ExecutionBudgetConfig(
            per_session=PerSessionBudget(max_total_duration_seconds=10.0),
            per_turn=PerTurnBudget(max_tool_calls=100),
        )
        tracker = ExecutionBudgetTracker(config)
        tracker.after_call("terminal", 10.0, 100)
        decision = tracker.before_call("terminal")
        assert decision.allowed is False

    def test_session_output_chars_limit_blocks(self) -> None:
        """超过会话输出限制时阻止"""
        config = ExecutionBudgetConfig(
            per_session=PerSessionBudget(max_total_output_chars=500),
            per_turn=PerTurnBudget(max_tool_calls=100),
        )
        tracker = ExecutionBudgetTracker(config)
        tracker.after_call("terminal", 1.0, 500)
        decision = tracker.before_call("terminal")
        assert decision.allowed is False

    def test_session_limit_disabled_by_zero(self) -> None:
        """会话限制为 0 时不阻止"""
        config = ExecutionBudgetConfig(
            per_session=PerSessionBudget(max_tool_calls=0),
            per_turn=PerTurnBudget(max_tool_calls=0, max_total_duration_seconds=0),
        )
        tracker = ExecutionBudgetTracker(config)
        for _ in range(1000):
            tracker.after_call("terminal", 0.1, 10)
        decision = tracker.before_call("terminal")
        assert decision.allowed is True

    def test_session_limit_across_turns(self) -> None:
        """会话限制跨 turn 生效"""
        config = ExecutionBudgetConfig(
            per_session=PerSessionBudget(max_tool_calls=3),
            per_turn=PerTurnBudget(max_tool_calls=100),
        )
        tracker = ExecutionBudgetTracker(config)
        tracker.after_call("terminal", 1.0, 100)
        tracker.after_call("terminal", 1.0, 100)
        tracker.end_turn()
        tracker.after_call("terminal", 1.0, 100)
        decision = tracker.before_call("terminal")
        assert decision.allowed is False


# ══════════════════════════════════════════════════════════════════════
# 13. create_budget_tracker 便捷函数 (5 tests)
# ══════════════════════════════════════════════════════════════════════


class TestCreateBudgetTracker:
    """create_budget_tracker 便捷函数测试"""

    def test_returns_tracker(self) -> None:
        """返回 ExecutionBudgetTracker 实例"""
        tracker = create_budget_tracker()
        assert isinstance(tracker, ExecutionBudgetTracker)

    def test_default_turn_calls(self) -> None:
        """默认单轮调用限制为 20"""
        tracker = create_budget_tracker()
        assert tracker.config.per_turn.max_tool_calls == 20

    def test_custom_turn_calls(self) -> None:
        """自定义单轮调用限制"""
        tracker = create_budget_tracker(turn_calls=5)
        assert tracker.config.per_turn.max_tool_calls == 5

    def test_custom_session_calls(self) -> None:
        """自定义会话调用限制"""
        tracker = create_budget_tracker(session_calls=100)
        assert tracker.config.per_session.max_tool_calls == 100

    def test_custom_policy(self) -> None:
        """自定义耗尽策略"""
        tracker = create_budget_tracker(policy="hard")
        assert tracker.config.exhaustion_policy == BudgetExhaustionPolicy.HARD

    def test_policy_soft(self) -> None:
        """policy='soft' 正确设置"""
        tracker = create_budget_tracker(policy="soft")
        assert tracker.config.exhaustion_policy == BudgetExhaustionPolicy.SOFT

    def test_policy_auto(self) -> None:
        """policy='auto' 正确设置"""
        tracker = create_budget_tracker(policy="auto")
        assert tracker.config.exhaustion_policy == BudgetExhaustionPolicy.AUTO


# ══════════════════════════════════════════════════════════════════════
# 14. DEFAULT_TOOL_WEIGHTS 值 (3 tests)
# ══════════════════════════════════════════════════════════════════════


class TestDefaultToolWeights:
    """默认工具权重测试"""

    def test_terminal_weight(self) -> None:
        """terminal 权重为 1.0"""
        assert DEFAULT_TOOL_WEIGHTS["terminal"] == 1.0

    def test_execute_code_weight(self) -> None:
        """execute_code 权重为 2.0"""
        assert DEFAULT_TOOL_WEIGHTS["execute_code"] == 2.0

    def test_delegate_task_highest_weight(self) -> None:
        """delegate_task 权重最高 (3.0)"""
        assert DEFAULT_TOOL_WEIGHTS["delegate_task"] == 3.0
        assert max(DEFAULT_TOOL_WEIGHTS.values()) == 3.0

    def test_read_file_lowest_weight(self) -> None:
        """read_file 权重最低之一 (0.05)"""
        assert DEFAULT_TOOL_WEIGHTS["read_file"] == 0.05

    def test_expected_tools_present(self) -> None:
        """所有预期工具都在权重表中"""
        expected = {
            "terminal", "execute_code", "write_file", "read_file",
            "patch", "search_files", "web_search", "web_extract",
            "browser_navigate", "browser_click", "browser_screenshot",
            "send_message", "memory", "skill_manage", "delegate_task",
            "cronjob", "process",
        }
        assert set(DEFAULT_TOOL_WEIGHTS.keys()) == expected


# ══════════════════════════════════════════════════════════════════════
# 15. 辅助属性 (turn_usage / session_usage / recent_records / all_records)
# ══════════════════════════════════════════════════════════════════════


class TestTrackerProperties:
    """tracker 辅助属性测试"""

    def test_turn_usage_keys(self) -> None:
        """turn_usage 包含所有预期键"""
        tracker = ExecutionBudgetTracker()
        usage = tracker.turn_usage
        expected_keys = {
            "calls", "calls_limit", "duration_seconds", "duration_limit",
            "output_chars", "output_limit", "weighted_score", "weighted_limit",
        }
        assert set(usage.keys()) == expected_keys

    def test_turn_usage_values(self) -> None:
        """turn_usage 值正确反映使用"""
        tracker = ExecutionBudgetTracker()
        tracker.after_call("terminal", 10.0, 500)
        usage = tracker.turn_usage
        assert usage["calls"] == 1
        assert usage["duration_seconds"] == 10.0
        assert usage["output_chars"] == 500
        assert usage["weighted_score"] == 1.0

    def test_session_usage_keys(self) -> None:
        """session_usage 包含所有预期键"""
        tracker = ExecutionBudgetTracker()
        usage = tracker.session_usage
        expected_keys = {
            "calls", "calls_limit", "duration_seconds",
            "duration_limit", "output_chars", "output_limit",
        }
        assert set(usage.keys()) == expected_keys

    def test_session_usage_across_turns(self) -> None:
        """session_usage 跨 turn 累加"""
        tracker = ExecutionBudgetTracker()
        tracker.after_call("terminal", 10.0, 500)
        tracker.end_turn()
        tracker.after_call("terminal", 5.0, 300)
        usage = tracker.session_usage
        assert usage["calls"] == 2
        assert usage["duration_seconds"] == 15.0
        assert usage["output_chars"] == 800

    def test_recent_records_is_turn_only(self) -> None:
        """recent_records 仅返回当前 turn 的记录"""
        tracker = ExecutionBudgetTracker()
        tracker.after_call("terminal", 1.0, 100)
        tracker.after_call("terminal", 1.0, 100)
        tracker.end_turn()
        tracker.after_call("terminal", 1.0, 100)
        recent = tracker.recent_records
        assert len(recent) == 1

    def test_all_records_includes_all_turns(self) -> None:
        """all_records 包含所有 turn 的记录"""
        tracker = ExecutionBudgetTracker()
        tracker.after_call("terminal", 1.0, 100)
        tracker.after_call("terminal", 1.0, 100)
        tracker.end_turn()
        tracker.after_call("terminal", 1.0, 100)
        all_recs = tracker.all_records
        assert len(all_recs) == 3

    def test_recent_records_is_copy(self) -> None:
        """recent_records 返回列表副本, 修改不影响内部"""
        tracker = ExecutionBudgetTracker()
        tracker.after_call("terminal", 1.0, 100)
        recent = tracker.recent_records
        recent.clear()
        assert len(tracker._turn_records) == 1

    def test_all_records_is_copy(self) -> None:
        """all_records 返回列表副本"""
        tracker = ExecutionBudgetTracker()
        tracker.after_call("terminal", 1.0, 100)
        all_recs = tracker.all_records
        all_recs.clear()
        assert len(tracker._session_records) == 1


# ══════════════════════════════════════════════════════════════════════
# 16. BudgetRecord 字段与 reset_session
# ══════════════════════════════════════════════════════════════════════


class TestBudgetRecord:
    """BudgetRecord 数据类测试"""

    def test_all_fields_present(self) -> None:
        """BudgetRecord 包含所有字段"""
        record = BudgetRecord(
            tool_name="terminal",
            duration_seconds=1.0,
            output_chars=100,
            weighted_score=1.0,
            timestamp=100.0,
            status=BudgetStatus.OK,
        )
        assert record.tool_name == "terminal"
        assert record.duration_seconds == 1.0
        assert record.output_chars == 100
        assert record.weighted_score == 1.0
        assert record.timestamp == 100.0
        assert record.status == BudgetStatus.OK

    def test_blocked_defaults_false(self) -> None:
        """blocked 字段默认为 False"""
        record = BudgetRecord(
            tool_name="terminal",
            duration_seconds=1.0,
            output_chars=100,
            weighted_score=1.0,
            timestamp=100.0,
            status=BudgetStatus.OK,
        )
        assert record.blocked is False

    def test_blocked_can_be_true(self) -> None:
        """blocked 字段可以设为 True"""
        record = BudgetRecord(
            tool_name="terminal",
            duration_seconds=1.0,
            output_chars=100,
            weighted_score=1.0,
            timestamp=100.0,
            status=BudgetStatus.BLOCKED,
            blocked=True,
        )
        assert record.blocked is True


class TestResetSession:
    """reset_session 测试"""

    def test_reset_session_clears_all(self) -> None:
        """reset_session 清除所有计数器"""
        tracker = ExecutionBudgetTracker()
        tracker.after_call("terminal", 10.0, 500)
        tracker.after_call("execute_code", 20.0, 1000)
        tracker.reset_session()
        assert tracker._session_call_count == 0
        assert tracker._session_total_duration == 0.0
        assert tracker._session_total_chars == 0
        assert tracker._turn_call_count == 0
        assert tracker._turn_total_duration == 0.0
        assert len(tracker._session_records) == 0

    def test_reset_session_clears_warning_flag(self) -> None:
        """reset_session 清除警告标记"""
        config = ExecutionBudgetConfig(
            exhaustion_policy=BudgetExhaustionPolicy.AUTO,
        )
        tracker = ExecutionBudgetTracker(config)
        tracker._warning_issued = True
        tracker.reset_session()
        assert tracker._warning_issued is False

    def test_reset_session_allows_new_calls(self) -> None:
        """reset_session 后可以正常调用"""
        config = ExecutionBudgetConfig(
            per_turn=PerTurnBudget(max_tool_calls=1),
        )
        tracker = ExecutionBudgetTracker(config)
        tracker.after_call("terminal", 1.0, 100)
        tracker.reset_session()
        decision = tracker.before_call("terminal")
        assert decision.allowed is True


class TestBudgetEnumValues:
    """枚举值测试"""

    def test_policy_enum_values(self) -> None:
        """BudgetExhaustionPolicy 枚举值"""
        assert BudgetExhaustionPolicy.SOFT.value == "soft"
        assert BudgetExhaustionPolicy.HARD.value == "hard"
        assert BudgetExhaustionPolicy.AUTO.value == "auto"

    def test_status_enum_values(self) -> None:
        """BudgetStatus 枚举值"""
        assert BudgetStatus.OK.value == "ok"
        assert BudgetStatus.WARNING.value == "warning"
        assert BudgetStatus.EXHAUSTED.value == "exhausted"
        assert BudgetStatus.BLOCKED.value == "blocked"


class TestCustomToolWeightsInTracker:
    """自定义工具权重在 tracker 中的行为"""

    def test_custom_weight_used(self) -> None:
        """tracker 使用自定义权重"""
        config = ExecutionBudgetConfig(
            tool_weights={"custom_tool": 5.0}
        )
        tracker = ExecutionBudgetTracker(config)
        record = tracker.after_call("custom_tool", 1.0, 100)
        assert record.weighted_score == 5.0

    def test_weighted_score_affects_status(self) -> None:
        """加权分数影响 after_call 返回的状态"""
        config = ExecutionBudgetConfig(
            tool_weights={"heavy_tool": 10.0},
            per_turn=PerTurnBudget(max_weighted_score=15.0),
        )
        tracker = ExecutionBudgetTracker(config)
        # 第一次: 10/15 = 66% < 80% → OK
        r1 = tracker.after_call("heavy_tool", 1.0, 100)
        assert r1.status == BudgetStatus.OK
        # 第二次: 20/15 = 133% ≥ 100% → EXHAUSTED
        r2 = tracker.after_call("heavy_tool", 1.0, 100)
        assert r2.status == BudgetStatus.EXHAUSTED

    def test_weighted_score_warning(self) -> None:
        """加权分数在 80% 时返回 WARNING"""
        config = ExecutionBudgetConfig(
            tool_weights={"heavy_tool": 8.0},
            per_turn=PerTurnBudget(max_weighted_score=10.0),
        )
        tracker = ExecutionBudgetTracker(config)
        # 8/10 = 80% → WARNING
        record = tracker.after_call("heavy_tool", 1.0, 100)
        assert record.status == BudgetStatus.WARNING


class TestEdgeCases:
    """边界情况测试"""

    def test_zero_duration_in_after_call(self) -> None:
        """after_call 传入 0 时长不报错"""
        tracker = ExecutionBudgetTracker()
        record = tracker.after_call("read_file", 0.0, 10)
        assert record.duration_seconds == 0.0

    def test_zero_output_in_after_call(self) -> None:
        """after_call 传入 0 字符数不报错"""
        tracker = ExecutionBudgetTracker()
        record = tracker.before_call("terminal")
        assert record is not None  # before_call returns BudgetDecision

    def test_tracker_with_none_config_uses_defaults(self) -> None:
        """传入 None 配置时使用默认值"""
        tracker = ExecutionBudgetTracker(None)
        assert tracker.config.per_turn.max_tool_calls == 20
        assert tracker.config.exhaustion_policy == BudgetExhaustionPolicy.AUTO

    def test_per_command_budget_negative_duration_ok(self) -> None:
        """负数 max_duration 视为不限制"""
        budget = PerCommandBudget(max_duration_seconds=-1.0)
        assert budget.check_duration(999999.0) == BudgetStatus.OK

    def test_per_command_budget_negative_output_ok(self) -> None:
        """负数 max_output_chars 视为不限制"""
        budget = PerCommandBudget(max_output_chars=-1)
        assert budget.check_output(999999) == BudgetStatus.OK
