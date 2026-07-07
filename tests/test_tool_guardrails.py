"""Elution 工具安全护栏测试套件 — test_tool_guardrails.py

覆盖:
1. ToolCallGuardrailConfig 默认值与 from_mapping
2. ToolCallSignature 生成与一致性
3. ToolGuardrailDecision 属性与 to_metadata
4. before_call 在 hard_stop_enabled=False/True 下的行为
5. after_call 精确失败计数与 warn/block
6. after_call 同工具失败计数与 warn/halt
7. after_call 幂等工具无进展检测与 warn/block
8. 成功调用清除失败计数
9. classify_tool_failure 各种场景
10. toolguard_synthetic_result / append_toolguard_guidance
11. reset_for_turn 清除所有状态
"""

import json
import sys
from typing import Any, Mapping

import pytest

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.tools.guardrails import (
    ToolCallGuardrailConfig,
    ToolCallSignature,
    ToolGuardrailDecision,
    ToolCallGuardrailController,
    canonical_tool_args,
    classify_tool_failure,
    toolguard_synthetic_result,
    append_toolguard_guidance,
    _coerce_args,
    _result_hash,
    _sha256,
    _as_bool,
    _positive_int,
    IDEMPOTENT_TOOL_NAMES,
    MUTATING_TOOL_NAMES,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def default_config() -> ToolCallGuardrailConfig:
    return ToolCallGuardrailConfig()


@pytest.fixture
def strict_config() -> ToolCallGuardrailConfig:
    """启用硬性阻断的严格配置."""
    return ToolCallGuardrailConfig(
        warnings_enabled=True,
        hard_stop_enabled=True,
        exact_failure_warn_after=2,
        exact_failure_block_after=5,
        same_tool_failure_warn_after=3,
        same_tool_failure_halt_after=8,
        no_progress_warn_after=2,
        no_progress_block_after=5,
    )


@pytest.fixture
def controller(default_config: ToolCallGuardrailConfig) -> ToolCallGuardrailController:
    return ToolCallGuardrailController(default_config)


@pytest.fixture
def strict_controller(strict_config: ToolCallGuardrailConfig) -> ToolCallGuardrailController:
    return ToolCallGuardrailController(strict_config)


# ============================================================================
# 1. ToolCallGuardrailConfig 默认值与 from_mapping
# ============================================================================

class TestToolCallGuardrailConfig:
    """ToolCallGuardrailConfig 测试."""

    def test_default_values(self, default_config: ToolCallGuardrailConfig) -> None:
        assert default_config.warnings_enabled is True
        assert default_config.hard_stop_enabled is False
        assert default_config.exact_failure_warn_after == 2
        assert default_config.exact_failure_block_after == 5
        assert default_config.same_tool_failure_warn_after == 3
        assert default_config.same_tool_failure_halt_after == 8
        assert default_config.no_progress_warn_after == 2
        assert default_config.no_progress_block_after == 5
        assert default_config.idempotent_tools == IDEMPOTENT_TOOL_NAMES
        assert default_config.mutating_tools == MUTATING_TOOL_NAMES

    def test_custom_values(self) -> None:
        cfg = ToolCallGuardrailConfig(
            warnings_enabled=False,
            hard_stop_enabled=True,
            exact_failure_warn_after=3,
            exact_failure_block_after=10,
            same_tool_failure_warn_after=5,
            same_tool_failure_halt_after=20,
            no_progress_warn_after=4,
            no_progress_block_after=8,
        )
        assert cfg.warnings_enabled is False
        assert cfg.hard_stop_enabled is True
        assert cfg.exact_failure_warn_after == 3
        assert cfg.exact_failure_block_after == 10
        assert cfg.same_tool_failure_warn_after == 5
        assert cfg.same_tool_failure_halt_after == 20
        assert cfg.no_progress_warn_after == 4
        assert cfg.no_progress_block_after == 8

    def test_from_mapping_none(self) -> None:
        cfg = ToolCallGuardrailConfig.from_mapping(None)
        assert cfg.warnings_enabled is True
        assert cfg.hard_stop_enabled is False

    def test_from_mapping_empty(self) -> None:
        cfg = ToolCallGuardrailConfig.from_mapping({})
        assert cfg.warnings_enabled is True
        assert cfg.hard_stop_enabled is False

    def test_from_mapping_flat_keys(self) -> None:
        data = {
            "warnings_enabled": False,
            "hard_stop_enabled": True,
            "exact_failure_warn_after": 4,
            "same_tool_failure_warn_after": 6,
            "no_progress_warn_after": 3,
            "exact_failure_block_after": 7,
            "same_tool_failure_halt_after": 15,
            "no_progress_block_after": 10,
        }
        cfg = ToolCallGuardrailConfig.from_mapping(data)
        assert cfg.warnings_enabled is False
        assert cfg.hard_stop_enabled is True
        assert cfg.exact_failure_warn_after == 4
        assert cfg.same_tool_failure_warn_after == 6
        assert cfg.no_progress_warn_after == 3
        assert cfg.exact_failure_block_after == 7
        assert cfg.same_tool_failure_halt_after == 15
        assert cfg.no_progress_block_after == 10

    def test_from_mapping_nested(self) -> None:
        data = {
            "warn_after": {
                "exact_failure": 1,
                "same_tool_failure": 2,
                "idempotent_no_progress": 3,
            },
            "hard_stop_after": {
                "exact_failure": 4,
                "same_tool_failure": 5,
                "idempotent_no_progress": 6,
            },
        }
        cfg = ToolCallGuardrailConfig.from_mapping(data)
        assert cfg.exact_failure_warn_after == 1
        assert cfg.same_tool_failure_warn_after == 2
        assert cfg.no_progress_warn_after == 3
        assert cfg.exact_failure_block_after == 4
        assert cfg.same_tool_failure_halt_after == 5
        assert cfg.no_progress_block_after == 6

    def test_from_mapping_string_bools(self) -> None:
        data = {"warnings_enabled": "yes", "hard_stop_enabled": "off"}
        cfg = ToolCallGuardrailConfig.from_mapping(data)
        assert cfg.warnings_enabled is True
        assert cfg.hard_stop_enabled is False

    def test_from_mapping_invalid_int_uses_default(self) -> None:
        data = {"exact_failure_warn_after": "abc"}
        cfg = ToolCallGuardrailConfig.from_mapping(data)
        assert cfg.exact_failure_warn_after == 2  # 默认值

    def test_frozen_dataclass(self) -> None:
        cfg = ToolCallGuardrailConfig()
        with pytest.raises(Exception):  # FrozenInstanceError
            cfg.warnings_enabled = False  # type: ignore


# ============================================================================
# 2. ToolCallSignature 生成与一致性
# ============================================================================

class TestToolCallSignature:
    """ToolCallSignature 测试."""

    def test_from_call_basic(self) -> None:
        sig = ToolCallSignature.from_call("read_file", {"path": "/tmp/x.txt"})
        assert sig.tool_name == "read_file"
        assert len(sig.args_hash) == 64  # SHA256 hex

    def test_from_call_empty_args(self) -> None:
        sig = ToolCallSignature.from_call("search_files", {})
        assert sig.tool_name == "search_files"
        assert len(sig.args_hash) == 64

    def test_from_call_none_args(self) -> None:
        sig = ToolCallSignature.from_call("echo", None)
        assert sig.tool_name == "echo"
        assert len(sig.args_hash) == 64

    def test_same_args_same_hash(self) -> None:
        args = {"b": 2, "a": 1}
        sig1 = ToolCallSignature.from_call("add", args)
        sig2 = ToolCallSignature.from_call("add", {"a": 1, "b": 2})
        assert sig1.args_hash == sig2.args_hash  # sort_keys=True

    def test_different_args_different_hash(self) -> None:
        sig1 = ToolCallSignature.from_call("read_file", {"path": "/a"})
        sig2 = ToolCallSignature.from_call("read_file", {"path": "/b"})
        assert sig1.args_hash != sig2.args_hash

    def test_different_tool_different_signature(self) -> None:
        sig1 = ToolCallSignature.from_call("read_file", {"path": "/a"})
        sig2 = ToolCallSignature.from_call("write_file", {"path": "/a"})
        assert sig1.tool_name != sig2.tool_name

    def test_to_metadata(self) -> None:
        sig = ToolCallSignature.from_call("read_file", {"path": "/tmp"})
        meta = sig.to_metadata()
        assert meta["tool_name"] == "read_file"
        assert "args_hash" in meta
        assert len(meta["args_hash"]) == 64

    def test_frozen_signature(self) -> None:
        sig = ToolCallSignature.from_call("x", {})
        with pytest.raises(Exception):
            sig.tool_name = "y"  # type: ignore

    def test_canonical_tool_args_type_check(self) -> None:
        with pytest.raises(TypeError, match="映射类型"):
            canonical_tool_args("not a mapping")  # type: ignore

    def test_canonical_tool_args_sorts_keys(self) -> None:
        result = canonical_tool_args({"z": 1, "a": 2})
        assert result == '{"a":2,"z":1}'

    def test_canonical_tool_args_compact(self) -> None:
        result = canonical_tool_args({"a": [1, 2]})
        assert " " not in result
        assert result == '{"a":[1,2]}'


# ============================================================================
# 3. ToolGuardrailDecision 属性与 to_metadata
# ============================================================================

class TestToolGuardrailDecision:
    """ToolGuardrailDecision 测试."""

    def test_default_decision(self) -> None:
        d = ToolGuardrailDecision()
        assert d.action == "allow"
        assert d.code == "allow"
        assert d.message == ""
        assert d.tool_name == ""
        assert d.count == 0
        assert d.signature is None

    def test_allows_execution_allow(self) -> None:
        assert ToolGuardrailDecision(action="allow").allows_execution is True

    def test_allows_execution_warn(self) -> None:
        assert ToolGuardrailDecision(action="warn").allows_execution is True

    def test_allows_execution_block(self) -> None:
        assert ToolGuardrailDecision(action="block").allows_execution is False

    def test_allows_execution_halt(self) -> None:
        assert ToolGuardrailDecision(action="halt").allows_execution is False

    def test_should_halt_allow(self) -> None:
        assert ToolGuardrailDecision(action="allow").should_halt is False

    def test_should_halt_warn(self) -> None:
        assert ToolGuardrailDecision(action="warn").should_halt is False

    def test_should_halt_block(self) -> None:
        assert ToolGuardrailDecision(action="block").should_halt is True

    def test_should_halt_halt(self) -> None:
        assert ToolGuardrailDecision(action="halt").should_halt is True

    def test_to_metadata_without_signature(self) -> None:
        d = ToolGuardrailDecision(action="warn", code="test", message="msg", tool_name="x", count=3)
        meta = d.to_metadata()
        assert meta["action"] == "warn"
        assert meta["code"] == "test"
        assert meta["message"] == "msg"
        assert meta["tool_name"] == "x"
        assert meta["count"] == 3
        assert "signature" not in meta

    def test_to_metadata_with_signature(self) -> None:
        sig = ToolCallSignature.from_call("read_file", {})
        d = ToolGuardrailDecision(action="block", signature=sig)
        meta = d.to_metadata()
        assert "signature" in meta
        assert meta["signature"]["tool_name"] == "read_file"

    def test_frozen_decision(self) -> None:
        d = ToolGuardrailDecision()
        with pytest.raises(Exception):
            d.action = "block"  # type: ignore


# ============================================================================
# 4. before_call 行为
# ============================================================================

class TestBeforeCall:
    """before_call 测试."""

    def test_hard_stop_disabled_returns_allow(self, controller: ToolCallGuardrailController) -> None:
        d = controller.before_call("read_file", {"path": "/tmp"})
        assert d.action == "allow"
        assert d.allows_execution is True

    def test_hard_stop_disabled_with_signature(self, controller: ToolCallGuardrailController) -> None:
        d = controller.before_call("read_file", {"path": "/tmp"})
        assert d.signature is not None
        assert d.signature.tool_name == "read_file"

    def test_hard_stop_enabled_no_failures_returns_allow(self, strict_controller: ToolCallGuardrailController) -> None:
        d = strict_controller.before_call("read_file", {"path": "/tmp"})
        assert d.action == "allow"

    def test_hard_stop_enabled_exact_failure_blocks(self, strict_controller: ToolCallGuardrailController) -> None:
        # 手动注入精确失败计数
        sig = ToolCallSignature.from_call("read_file", {"path": "/tmp"})
        strict_controller._exact_failure_counts[sig] = 5  # 达到 block 阈值

        d = strict_controller.before_call("read_file", {"path": "/tmp"})
        assert d.action == "block"
        assert d.should_halt is True
        assert "阻止" in d.message or "Blocked" in d.message

    def test_hard_stop_enabled_no_progress_blocks(self, strict_controller: ToolCallGuardrailController) -> None:
        # 手动注入无进展记录
        sig = ToolCallSignature.from_call("read_file", {"path": "/tmp"})
        rh = _result_hash("same content")
        strict_controller._no_progress[sig] = (rh, 5)  # 达到 block 阈值

        d = strict_controller.before_call("read_file", {"path": "/tmp"})
        assert d.action == "block"
        assert d.code == "idempotent_no_progress_block"

    def test_hard_stop_enabled_mutating_tool_not_blocked_for_no_progress(self, strict_controller: ToolCallGuardrailController) -> None:
        # terminal 是 mutating 工具,不应触发 no_progress block
        sig = ToolCallSignature.from_call("terminal", {"command": "ls"})
        rh = _result_hash("same")
        strict_controller._no_progress[sig] = (rh, 10)

        d = strict_controller.before_call("terminal", {"command": "ls"})
        # mutating 工具不在 idempotent 列表中,不会触发 no_progress block
        assert d.action == "allow"

    def test_before_call_sets_halt_decision(self, strict_controller: ToolCallGuardrailController) -> None:
        sig = ToolCallSignature.from_call("read_file", {"path": "/tmp"})
        strict_controller._exact_failure_counts[sig] = 5

        d = strict_controller.before_call("read_file", {"path": "/tmp"})
        assert strict_controller.halt_decision is not None
        assert strict_controller.halt_decision.action == "block"

    def test_before_call_none_args(self, controller: ToolCallGuardrailController) -> None:
        d = controller.before_call("echo", None)
        assert d.action == "allow"
        assert d.signature is not None


# ============================================================================
# 5. after_call 精确失败计数与 warn/block
# ============================================================================

class TestAfterCallExactFailure:
    """after_call 精确失败测试."""

    def test_first_failure_no_warning(self, controller: ToolCallGuardrailController) -> None:
        d = controller.after_call("read_file", {"path": "/a"}, "Error: not found", failed=True)
        assert d.action == "allow"  # 第一次失败,不警告
        assert d.count == 1

    def test_exact_failure_warns_after_threshold(self, controller: ToolCallGuardrailController) -> None:
        # 精确失败警告阈值 = 2
        for i in range(2):
            d = controller.after_call("read_file", {"path": "/a"}, "Error", failed=True)
        assert d.action == "warn"
        assert d.code == "repeated_exact_failure_warning"
        assert d.count == 2

    def test_exact_failure_warn_threshold_respected(self, controller: ToolCallGuardrailController) -> None:
        # 第一次失败
        d1 = controller.after_call("read_file", {"path": "/a"}, "Error", failed=True)
        assert d1.action == "allow"
        # 第二次失败 → warn
        d2 = controller.after_call("read_file", {"path": "/a"}, "Error", failed=True)
        assert d2.action == "warn"

    def test_different_args_different_signature(self, controller: ToolCallGuardrailController) -> None:
        # /a 失败 1 次 (same_tool=1, 未达阈值)
        controller.after_call("read_file", {"path": "/a"}, "Error", failed=True)
        # /b 是新的精确签名,精确计数为 1 (不应触发精确警告)
        # same_tool=2 也未达 same_tool_warn_after=3
        d = controller.after_call("read_file", {"path": "/b"}, "Error", failed=True)
        assert d.action == "allow"
        assert d.count == 1  # 精确计数(新签名)=1

    def test_warnings_disabled_no_warning(self) -> None:
        cfg = ToolCallGuardrailConfig(warnings_enabled=False)
        ctrl = ToolCallGuardrailController(cfg)
        for _ in range(5):
            d = ctrl.after_call("read_file", {"path": "/a"}, "Error", failed=True)
        assert d.action == "allow"  # 警告已禁用

    def test_hard_stop_disabled_no_block(self) -> None:
        cfg = ToolCallGuardrailConfig(
            warnings_enabled=True, hard_stop_enabled=False,
            exact_failure_block_after=3,
        )
        ctrl = ToolCallGuardrailController(cfg)
        for _ in range(5):
            d = ctrl.after_call("read_file", {"path": "/a"}, "Error", failed=True)
        # hard_stop 关闭时 after_call 不会 block
        assert d.action in {"allow", "warn"}


# ============================================================================
# 6. after_call 同工具失败计数与 warn/halt
# ============================================================================

class TestAfterCallSameToolFailure:
    """after_call 同工具失败测试."""

    def test_same_tool_different_args_warns(self, controller: ToolCallGuardrailController) -> None:
        # 同工具不同参数,每参数各失败 1 次,但同工具累计 3 次 → 警告
        controller.after_call("terminal", {"command": "ls"}, "Error", failed=True)
        controller.after_call("terminal", {"command": "pwd"}, "Error", failed=True)
        d = controller.after_call("terminal", {"command": "cat x"}, "Error", failed=True)
        assert d.action == "warn"
        assert d.code == "same_tool_failure_warning"
        assert d.count == 3

    def test_same_tool_halt_threshold(self) -> None:
        cfg = ToolCallGuardrailConfig(
            warnings_enabled=True,
            hard_stop_enabled=True,
            same_tool_failure_halt_after=5,
        )
        ctrl = ToolCallGuardrailController(cfg)
        for i in range(5):
            d = ctrl.after_call("terminal", {"command": f"cmd_{i}"}, "Error", failed=True)
        assert d.action == "halt"
        assert d.code == "same_tool_failure_halt"
        assert d.count == 5

    def test_halt_sets_halt_decision(self) -> None:
        cfg = ToolCallGuardrailConfig(
            warnings_enabled=True,
            hard_stop_enabled=True,
            same_tool_failure_halt_after=3,
        )
        ctrl = ToolCallGuardrailController(cfg)
        for i in range(3):
            ctrl.after_call("terminal", {"command": f"c{i}"}, "Error", failed=True)
        assert ctrl.halt_decision is not None
        assert ctrl.halt_decision.action == "halt"

    def test_hard_stop_disabled_no_halt(self) -> None:
        cfg = ToolCallGuardrailConfig(
            warnings_enabled=True, hard_stop_enabled=False,
            same_tool_failure_halt_after=2,
        )
        ctrl = ToolCallGuardrailController(cfg)
        for i in range(5):
            d = ctrl.after_call("terminal", {"command": f"c{i}"}, "Error", failed=True)
        assert d.action != "halt"  # hard_stop 关闭时不应 halt

    def test_exact_warning_takes_priority_over_same_tool(self, controller: ToolCallGuardrailController) -> None:
        # 精确失败阈值(2)低于同工具阈值(3),精确警告应先触发
        d = controller.after_call("read_file", {"path": "/a"}, "Error", failed=True)
        assert d.action == "allow"  # count=1
        d = controller.after_call("read_file", {"path": "/a"}, "Error", failed=True)
        # exact=2 达到警告阈值,同时 same_tool=2 未达到
        assert d.action == "warn"
        assert d.code == "repeated_exact_failure_warning"


# ============================================================================
# 7. after_call 幂等工具无进展检测
# ============================================================================

class TestAfterCallNoProgress:
    """after_call 幂等工具无进展测试."""

    def test_first_success_no_progress_count(self, controller: ToolCallGuardrailController) -> None:
        d = controller.after_call("read_file", {"path": "/a"}, '{"content": "hello"}', failed=False)
        assert d.action == "allow"
        assert d.count == 1

    def test_same_result_warns_after_threshold(self, controller: ToolCallGuardrailController) -> None:
        # no_progress_warn_after = 2
        result = '{"data": "same"}'
        for _ in range(2):
            d = controller.after_call("read_file", {"path": "/a"}, result, failed=False)
        assert d.action == "warn"
        assert d.code == "idempotent_no_progress_warning"
        assert d.count == 2

    def test_different_result_resets_no_progress(self, controller: ToolCallGuardrailController) -> None:
        # 第一次: count=1
        d = controller.after_call("read_file", {"path": "/a"}, '{"v": 1}', failed=False)
        assert d.count == 1
        # 第二次不同结果: count 重置为 1
        d = controller.after_call("read_file", {"path": "/a"}, '{"v": 2}', failed=False)
        assert d.count == 1
        assert d.action == "allow"

    def test_json_equivalent_results_same_hash(self, controller: ToolCallGuardrailController) -> None:
        # JSON 等价但键顺序不同 → 相同哈希
        result1 = '{"b": 1, "a": 2}'
        result2 = '{"a": 2, "b": 1}'
        controller.after_call("read_file", {"path": "/a"}, result1, failed=False)
        d = controller.after_call("read_file", {"path": "/a"}, result2, failed=False)
        # 第二次应被视为相同结果 (count=2)
        assert d.count == 2
        assert d.action == "warn"  # 达到 no_progress_warn_after=2

    def test_mutating_tool_no_no_progress_tracking(self, controller: ToolCallGuardrailController) -> None:
        # terminal 是 mutating 工具,不应追踪无进展
        for _ in range(5):
            d = controller.after_call("terminal", {"command": "echo hi"}, "output", failed=False)
        assert d.action == "allow"  # mutating 工具不参与 no_progress 检测

    def test_no_progress_before_call_blocks(self) -> None:
        cfg = ToolCallGuardrailConfig(
            warnings_enabled=True,
            hard_stop_enabled=True,
            no_progress_block_after=3,
        )
        ctrl = ToolCallGuardrailController(cfg)
        result = '{"same": true}'
        for _ in range(3):
            ctrl.after_call("read_file", {"path": "/a"}, result, failed=False)
        # 下次 before_call 应阻止
        d = ctrl.before_call("read_file", {"path": "/a"})
        assert d.action == "block"
        assert d.code == "idempotent_no_progress_block"

    def test_no_progress_warnings_disabled(self) -> None:
        cfg = ToolCallGuardrailConfig(warnings_enabled=False)
        ctrl = ToolCallGuardrailController(cfg)
        for _ in range(5):
            d = ctrl.after_call("read_file", {"path": "/a"}, '{"same": true}', failed=False)
        assert d.action == "allow"  # 警告禁用


# ============================================================================
# 8. 成功调用清除失败计数
# ============================================================================

class TestSuccessfulCallClearsFailure:
    """成功调用清除失败计数测试."""

    def test_success_clears_exact_failure(self, controller: ToolCallGuardrailController) -> None:
        # 累积精确失败
        controller.after_call("read_file", {"path": "/a"}, "Error", failed=True)
        controller.after_call("read_file", {"path": "/a"}, "Error", failed=True)
        # 成功调用清除计数
        controller.after_call("read_file", {"path": "/a"}, "content", failed=False)
        # 再次失败,应该是第一次(计数已清除)
        d = controller.after_call("read_file", {"path": "/a"}, "Error", failed=True)
        assert d.count == 1
        assert d.action == "allow"

    def test_success_clears_same_tool_failure(self, controller: ToolCallGuardrailController) -> None:
        # 累积同工具失败
        controller.after_call("terminal", {"command": "ls"}, "Error", failed=True)
        controller.after_call("terminal", {"command": "pwd"}, "Error", failed=True)
        controller.after_call("terminal", {"command": "cat"}, "Error", failed=True)
        # 成功调用清除
        controller.after_call("terminal", {"command": "echo ok"}, "output", failed=False)
        # 再次失败,同工具计数已清除
        d = controller.after_call("terminal", {"command": "whoami"}, "Error", failed=True)
        assert d.count == 1  # 精确计数(新签名)
        assert d.action == "allow"

    def test_success_only_clears_matching_signature(self, controller: ToolCallGuardrailController) -> None:
        # /a 失败 2 次
        controller.after_call("read_file", {"path": "/a"}, "Error", failed=True)
        controller.after_call("read_file", {"path": "/a"}, "Error", failed=True)
        # /b 成功,不应清除 /a 的精确计数
        controller.after_call("read_file", {"path": "/b"}, "content", failed=False)
        # /a 再次失败,应该达到 warn 阈值
        d = controller.after_call("read_file", {"path": "/a"}, "Error", failed=True)
        assert d.action == "warn"
        assert d.count == 3

    def test_success_clears_no_progress(self, controller: ToolCallGuardrailController) -> None:
        # 累积无进展
        controller.after_call("read_file", {"path": "/a"}, '{"v": 1}', failed=False)
        controller.after_call("read_file", {"path": "/a"}, '{"v": 1}', failed=False)
        # 失败调用清除无进展记录
        controller.after_call("read_file", {"path": "/a"}, "Error", failed=True)
        # 再次成功,无进展计数重置
        d = controller.after_call("read_file", {"path": "/a"}, '{"v": 2}', failed=False)
        assert d.count == 1
        assert d.action == "allow"


# ============================================================================
# 9. classify_tool_failure 各种场景
# ============================================================================

class TestClassifyToolFailure:
    """classify_tool_failure 测试."""

    def test_none_result_not_failed(self) -> None:
        failed, tag = classify_tool_failure("echo", None)
        assert failed is False
        assert tag == ""

    def test_terminal_nonzero_exit(self) -> None:
        result = '{"exit_code": 1, "output": "ls: no such file"}'
        failed, tag = classify_tool_failure("terminal", result)
        assert failed is True
        assert "[exit 1]" in tag

    def test_terminal_zero_exit(self) -> None:
        result = '{"exit_code": 0, "output": "ok"}'
        failed, tag = classify_tool_failure("terminal", result)
        assert failed is False

    def test_terminal_no_exit_code(self) -> None:
        result = '{"output": "some output"}'
        failed, tag = classify_tool_failure("terminal", result)
        assert failed is False

    def test_memory_full(self) -> None:
        result = '{"success": false, "error": "cannot exceed the limit"}'
        failed, tag = classify_tool_failure("memory", result)
        assert failed is True
        assert tag == " [full]"

    def test_memory_not_full(self) -> None:
        result = '{"success": true, "message": "saved"}'
        failed, tag = classify_tool_failure("memory", result)
        assert failed is False

    def test_generic_error_string(self) -> None:
        failed, tag = classify_tool_failure("read_file", '{"error": "file not found"}')
        assert failed is True
        assert tag == " [error]"

    def test_generic_failed_string(self) -> None:
        failed, tag = classify_tool_failure("search", '{"failed": true}')
        assert failed is True
        assert tag == " [error]"

    def test_error_prefix(self) -> None:
        failed, tag = classify_tool_failure("any", "Error: something went wrong")
        assert failed is True

    def test_normal_result_not_failed(self) -> None:
        failed, tag = classify_tool_failure("read_file", "file content here")
        assert failed is False

    def test_empty_string_not_failed(self) -> None:
        failed, tag = classify_tool_failure("read_file", "")
        assert failed is False


# ============================================================================
# 10. toolguard_synthetic_result / append_toolguard_guidance
# ============================================================================

class TestHelperFunctions:
    """辅助函数测试."""

    def test_synthetic_result_contains_error_and_guardrail(self) -> None:
        d = ToolGuardrailDecision(
            action="block", message="阻止原因", code="test_block",
            tool_name="read_file", count=5,
        )
        result = toolguard_synthetic_result(d)
        parsed = json.loads(result)
        assert "error" in parsed
        assert "guardrail" in parsed
        assert parsed["guardrail"]["action"] == "block"

    def test_synthetic_result_valid_json(self) -> None:
        d = ToolGuardrailDecision(action="block", message="test")
        result = toolguard_synthetic_result(d)
        parsed = json.loads(result)
        assert isinstance(parsed, dict)

    def test_append_guidance_warn(self) -> None:
        d = ToolGuardrailDecision(
            action="warn", code="test_warn", message="警告信息", count=2,
        )
        result = append_toolguard_guidance("原始结果", d)
        assert "原始结果" in result
        assert "工具循环警告" in result
        assert "test_warn" in result
        assert "count=2" in result

    def test_append_guidance_halt(self) -> None:
        d = ToolGuardrailDecision(
            action="halt", code="test_halt", message="停止信息", count=5,
        )
        result = append_toolguard_guidance("原始结果", d)
        assert "工具循环硬性阻断" in result

    def test_append_guidance_allow_noop(self) -> None:
        d = ToolGuardrailDecision(action="allow")
        result = append_toolguard_guidance("原始结果", d)
        assert result == "原始结果"

    def test_append_guidance_empty_message_noop(self) -> None:
        d = ToolGuardrailDecision(action="warn", message="")
        result = append_toolguard_guidance("原始结果", d)
        assert result == "原始结果"

    def test_append_guidance_none_result(self) -> None:
        d = ToolGuardrailDecision(
            action="warn", code="test", message="msg", count=1,
        )
        result = append_toolguard_guidance(None, d)
        assert "工具循环警告" in result

    def test_coerce_args_none(self) -> None:
        assert _coerce_args(None) == {}

    def test_coerce_args_dict(self) -> None:
        assert _coerce_args({"a": 1}) == {"a": 1}

    def test_sha256_consistent(self) -> None:
        h1 = _sha256("test")
        h2 = _sha256("test")
        assert h1 == h2
        assert len(h1) == 64

    def test_result_hash_json_equivalent(self) -> None:
        h1 = _result_hash('{"a": 1, "b": 2}')
        h2 = _result_hash('{"b": 2, "a": 1}')
        assert h1 == h2

    def test_result_hash_different(self) -> None:
        h1 = _result_hash('{"a": 1}')
        h2 = _result_hash('{"a": 2}')
        assert h1 != h2

    def test_as_bool_variants(self) -> None:
        assert _as_bool(None, True) is True
        assert _as_bool(True, False) is True
        assert _as_bool(False, True) is False
        assert _as_bool("yes", False) is True
        assert _as_bool("no", True) is False
        assert _as_bool(1, False) is True
        assert _as_bool(0, True) is False

    def test_positive_int_variants(self) -> None:
        assert _positive_int(None, 5) == 5
        assert _positive_int(3, 5) == 3
        assert _positive_int("abc", 5) == 5
        assert _positive_int(0, 5) == 5  # 0 不是正整数,用默认值
        assert _positive_int(-1, 5) == 5

    def test_tool_failure_recovery_hint_terminal(self) -> None:
        from src.tools.guardrails import _tool_failure_recovery_hint
        hint = _tool_failure_recovery_hint("terminal", 3)
        assert "terminal" in hint
        assert "3" in hint
        assert "诊断" in hint or "diagnostic" in hint.lower() or "pwd" in hint

    def test_tool_failure_recovery_hint_generic(self) -> None:
        from src.tools.guardrails import _tool_failure_recovery_hint
        hint = _tool_failure_recovery_hint("read_file", 2)
        assert "read_file" in hint
        assert "2" in hint


# ============================================================================
# 11. reset_for_turn 清除所有状态
# ============================================================================

class TestResetForTurn:
    """reset_for_turn 测试."""

    def test_resets_exact_failure_counts(self, controller: ToolCallGuardrailController) -> None:
        controller.after_call("read_file", {"path": "/a"}, "Error", failed=True)
        controller.after_call("read_file", {"path": "/a"}, "Error", failed=True)
        controller.reset_for_turn()
        # 重置后再次失败,应该是第一次
        d = controller.after_call("read_file", {"path": "/a"}, "Error", failed=True)
        assert d.action == "allow"
        assert d.count == 1

    def test_resets_same_tool_failure_counts(self, controller: ToolCallGuardrailController) -> None:
        for i in range(3):
            controller.after_call("terminal", {"command": f"c{i}"}, "Error", failed=True)
        controller.reset_for_turn()
        d = controller.after_call("terminal", {"command": "new"}, "Error", failed=True)
        assert d.action == "allow"

    def test_resets_no_progress(self, controller: ToolCallGuardrailController) -> None:
        controller.after_call("read_file", {"path": "/a"}, '{"v": 1}', failed=False)
        controller.after_call("read_file", {"path": "/a"}, '{"v": 1}', failed=False)
        controller.reset_for_turn()
        d = controller.after_call("read_file", {"path": "/a"}, '{"v": 1}', failed=False)
        assert d.count == 1
        assert d.action == "allow"

    def test_resets_halt_decision(self) -> None:
        cfg = ToolCallGuardrailConfig(
            warnings_enabled=True, hard_stop_enabled=True,
            same_tool_failure_halt_after=2,
        )
        ctrl = ToolCallGuardrailController(cfg)
        ctrl.after_call("terminal", {"command": "c1"}, "Error", failed=True)
        ctrl.after_call("terminal", {"command": "c2"}, "Error", failed=True)
        assert ctrl.halt_decision is not None
        ctrl.reset_for_turn()
        assert ctrl.halt_decision is None

    def test_halt_decision_none_after_init(self, controller: ToolCallGuardrailController) -> None:
        assert controller.halt_decision is None


# ============================================================================
# 12. IDEMPOTENT / MUTATING 工具分类
# ============================================================================

class TestToolClassification:
    """工具分类测试."""

    def test_read_file_is_idempotent(self) -> None:
        assert "read_file" in IDEMPOTENT_TOOL_NAMES

    def test_terminal_is_mutating(self) -> None:
        assert "terminal" in MUTATING_TOOL_NAMES

    def test_write_file_is_mutating(self) -> None:
        assert "write_file" in MUTATING_TOOL_NAMES

    def test_search_files_is_idempotent(self) -> None:
        assert "search_files" in IDEMPOTENT_TOOL_NAMES

    def test_patch_is_mutating(self) -> None:
        assert "patch" in MUTATING_TOOL_NAMES

    def test_controller_mutating_override(self) -> None:
        """mutating_tools 覆盖 idempotent_tools 分类."""
        cfg = ToolCallGuardrailConfig(
            idempotent_tools=frozenset({"x_tool"}),
            mutating_tools=frozenset({"x_tool"}),
        )
        ctrl = ToolCallGuardrailController(cfg)
        # mutating 优先,不应被视为幂等
        assert ctrl._is_idempotent("x_tool") is False

    def test_unknown_tool_not_idempotent(self) -> None:
        cfg = ToolCallGuardrailConfig()
        ctrl = ToolCallGuardrailController(cfg)
        assert ctrl._is_idempotent("unknown_tool_xyz") is False


# ============================================================================
# 13. 端到端综合场景
# ============================================================================

class TestEndToEndScenarios:
    """端到端综合场景测试."""

    def test_full_lifecycle_allow_warn_block(self) -> None:
        """完整生命周期: allow → warn → block."""
        cfg = ToolCallGuardrailConfig(
            warnings_enabled=True,
            hard_stop_enabled=True,
            exact_failure_warn_after=2,
            exact_failure_block_after=3,
        )
        ctrl = ToolCallGuardrailController(cfg)

        # 第一次: allow
        d1 = ctrl.before_call("read_file", {"path": "/a"})
        assert d1.action == "allow"
        ctrl.after_call("read_file", {"path": "/a"}, "Error", failed=True)

        # 第二次: allow (before), warn (after, exact=2)
        d2 = ctrl.before_call("read_file", {"path": "/a"})
        assert d2.action == "allow"  # exact=1 < block=3
        ctrl.after_call("read_file", {"path": "/a"}, "Error", failed=True)

        # 第三次: allow (before), warn (after, exact=2)
        d3 = ctrl.before_call("read_file", {"path": "/a"})
        assert d3.action == "allow"  # exact=2 < block=3
        d3_after = ctrl.after_call("read_file", {"path": "/a"}, "Error", failed=True)
        assert d3_after.action == "warn"

        # 第四次: block (before, exact=3 >= block=3)
        d4 = ctrl.before_call("read_file", {"path": "/a"})
        assert d4.action == "block"

    def test_recovery_after_reset(self) -> None:
        """reset_for_turn 后完全恢复."""
        cfg = ToolCallGuardrailConfig(
            warnings_enabled=True, hard_stop_enabled=True,
            exact_failure_block_after=2,
        )
        ctrl = ToolCallGuardrailController(cfg)

        # 累积失败达到 block
        ctrl.after_call("read_file", {"path": "/a"}, "Error", failed=True)
        ctrl.after_call("read_file", {"path": "/a"}, "Error", failed=True)

        d = ctrl.before_call("read_file", {"path": "/a"})
        assert d.action == "block"

        # 重置
        ctrl.reset_for_turn()

        # 恢复允许
        d = ctrl.before_call("read_file", {"path": "/a"})
        assert d.action == "allow"

    def test_auto_classify_failure(self, controller: ToolCallGuardrailController) -> None:
        """自动分类失败(failed=None)."""
        result = '{"error": "file not found"}'
        d = controller.after_call("read_file", {"path": "/a"}, result, failed=None)
        # classify_tool_failure 应检测到 "error" 关键字
        assert d.count >= 1  # 计数已增加

    def test_mixed_success_failure(self, controller: ToolCallGuardrailController) -> None:
        """成功与失败交替,计数正确清除."""
        # 失败 → 成功 → 失败,计数应重置
        controller.after_call("terminal", {"command": "bad"}, "Error", failed=True)
        controller.after_call("terminal", {"command": "bad"}, "Error", failed=True)
        # 成功清除
        controller.after_call("terminal", {"command": "bad"}, "ok", failed=False)
        # 再次失败,从 1 开始
        d = controller.after_call("terminal", {"command": "bad"}, "Error", failed=True)
        assert d.count == 1
