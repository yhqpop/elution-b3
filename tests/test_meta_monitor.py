"""元监控器测试 — 覆盖 MetaMonitor 全部核心功能。

测试策略：
1. MetaMonitorInit — 初始化与默认值
2. MetaMonitorSafetyNet — 安全网模块阻断
3. MetaMonitorFrequency — 频率控制
4. MetaMonitorHealth — 健康趋势阻断
5. MetaMonitorOscillation — 文件振荡检测
6. MetaMonitorPreValidate — 修改内容预验证
7. MetaMonitorRecord — 记录与状态查询
8. EvolutionEngineWithMonitor — 与 EvolutionEngine 的集成
9. FeedbackToEvolution — 反馈数据到进化决策的链路
"""

import os
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.core.meta_monitor import MetaMonitor


# ═══════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════

@pytest.fixture
def temp_root():
    """临时项目根目录。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        yield root


@pytest.fixture
def monitor(temp_root):
    """默认元监控器实例。"""
    return MetaMonitor(
        elution_root=str(temp_root),
        window_seconds=60,  # 小窗口方便测试
        max_evolutions=3,
        max_self_modifies=2,
    )


# ═══════════════════════════════════════════════════════════════════════
# 1. 初始化
# ═══════════════════════════════════════════════════════════════════════

class TestMetaMonitorInit:
    """元监控器初始化测试。"""

    def test_default_init(self):
        """使用默认参数初始化。"""
        monitor = MetaMonitor()
        assert monitor.window_seconds == 600
        assert monitor.max_evolutions == 5
        assert monitor.max_self_modifies == 2
        assert monitor.get_health_score() == 1.0

    def test_custom_init(self):
        """使用自定义参数初始化。"""
        monitor = MetaMonitor(
            elution_root="/tmp/test",
            window_seconds=120,
            max_evolutions=10,
            max_self_modifies=5,
        )
        assert monitor.window_seconds == 120
        assert monitor.max_evolutions == 10
        assert monitor.max_self_modifies == 5

    def test_initial_status(self, monitor):
        """初始状态查询。"""
        status = monitor.status()
        assert status["health_score"] == 1.0
        assert status["evolution_count_in_window"] == 0
        assert status["self_modify_count_in_window"] == 0
        assert status["health_ok"] is True
        assert status["evolution_ok"] is True
        assert status["self_modify_ok"] is True


# ═══════════════════════════════════════════════════════════════════════
# 2. 安全网检查
# ═══════════════════════════════════════════════════════════════════════

class TestMetaMonitorSafetyNet:
    """安全网模块阻断测试。"""

    def test_block_safety_net_direct(self, monitor):
        """直接阻止修改安全网模块。"""
        for module in ["meta_monitor", "security_override", "evolution_engine",
                       "self_code_modifier", "autonomous_evolution"]:
            allowed, reason = monitor.should_allow(
                event_type="self_modify",
                target_file=f"src/core/{module}.py",
            )
            assert not allowed, f"Should block {module}"
            assert "safety-net" in reason.lower(), f"Reason should mention safety-net: {reason}"

    def test_allow_normal_file(self, monitor):
        """允许修改非安全网文件。"""
        allowed, reason = monitor.should_allow(
            event_type="self_modify",
            target_file="src/core/agent_loop.py",
        )
        assert allowed, f"Should allow normal file: {reason}"


# ═══════════════════════════════════════════════════════════════════════
# 3. 频率控制
# ═══════════════════════════════════════════════════════════════════════

class TestMetaMonitorFrequency:
    """频率控制测试。"""

    def test_evolution_rate_limit(self, monitor):
        """超出总进化频率限制。"""
        # 快速触发 max_evolutions 次进化
        for i in range(monitor.max_evolutions):
            allowed, _ = monitor.should_allow(event_type="full_evolution")
            assert allowed, f"Evolution {i} should be allowed"
            monitor.record_evolution(success=True, event_type="full_evolution")

        # 下一次应被阻断
        allowed, reason = monitor.should_allow(event_type="full_evolution")
        assert not allowed, "Should block evolution over rate limit"
        assert "rate limit" in reason.lower(), f"Reason: {reason}"

    def test_self_modify_rate_limit(self, monitor):
        """超出 self_modify 频率限制。"""
        # 快速触发 max_self_modifies 次
        for i in range(monitor.max_self_modifies):
            allowed, _ = monitor.should_allow(
                event_type="self_modify",
                target_file="src/core/test.py",
            )
            assert allowed, f"Self-modify {i} should be allowed"
            monitor.record_evolution(
                success=True, event_type="self_modify",
                target_file="src/core/test.py",
            )

        # 下一次应被阻断
        allowed, reason = monitor.should_allow(
            event_type="self_modify",
            target_file="src/core/test2.py",
        )
        assert not allowed, "Should block self_modify over rate limit"
        assert "rate limit" in reason.lower(), f"Reason: {reason}"


# ═══════════════════════════════════════════════════════════════════════
# 4. 健康趋势阻断
# ═══════════════════════════════════════════════════════════════════════

class TestMetaMonitorHealth:
    """健康趋势阻断测试。"""

    def test_health_critical_blocks(self, monitor):
        """健康度低于阈值时阻断。"""
        # 模拟连续失败
        for _ in range(10):
            monitor.record_evolution(success=False, event_type="self_modify")

        # 健康度应低于阈值
        assert monitor.get_health_score() < 0.3

        # 进化应被阻断
        allowed, reason = monitor.should_allow(event_type="full_evolution")
        assert not allowed
        assert "health" in reason.lower()

    def test_health_recovery(self, monitor):
        """健康度恢复后允许进化。"""
        # 先制造一些失败
        for _ in range(8):
            monitor.record_evolution(success=False, event_type="self_modify")

        # 再制造一些成功（恢复健康度）
        for _ in range(20):
            monitor.record_evolution(success=True, event_type="self_modify")

        # 健康度应恢复
        allowed, reason = monitor.should_allow(event_type="full_evolution")
        assert allowed, f"Should allow after recovery: {reason}"


# ═══════════════════════════════════════════════════════════════════════
# 5. 文件振荡检测
# ═══════════════════════════════════════════════════════════════════════

class TestMetaMonitorOscillation:
    """文件振荡检测测试。"""

    def test_oscillation_detected(self, monitor):
        """同一文件被反复修改。"""
        # 多次修改同一文件
        for _ in range(8):
            allowed, _ = monitor.should_allow(
                event_type="self_modify",
                target_file="src/core/test.py",
                modification="# test\n",
            )
            monitor.record_evolution(
                success=True, event_type="self_modify",
                target_file="src/core/test.py",
            )

        # 应检测到振荡
        allowed, reason = monitor.should_allow(
            event_type="self_modify",
            target_file="src/core/test.py",
        )
        assert not allowed, "Should detect oscillation"
        assert "oscillation" in reason.lower(), f"Reason: {reason}"

    def test_no_oscillation_different_files(self, monitor):
        """不同文件不该触发振荡。"""
        files = [f"src/core/file{i}.py" for i in range(10)]
        for f in files:
            allowed, _ = monitor.should_allow(
                event_type="self_modify",
                target_file=f,
            )
            monitor.record_evolution(
                success=True, event_type="self_modify",
                target_file=f,
            )

        # 不应检测到振荡
        allowed, _ = monitor.should_allow(
            event_type="self_modify",
            target_file="src/core/new_file.py",
        )
        assert allowed


# ═══════════════════════════════════════════════════════════════════════
# 6. 预验证
# ═══════════════════════════════════════════════════════════════════════

class TestMetaMonitorPreValidate:
    """修改内容预验证测试。"""

    def test_syntax_error_detected(self, monitor, temp_root):
        """检测语法错误。"""
        test_file = temp_root / "test_syntax.py"
        test_file.write_text("x = 1\n", encoding="utf-8")

        # 无效的 Python 语法
        allowed, reason = monitor.should_allow(
            event_type="self_modify",
            target_file=str(test_file),
            modification="def broken((:",
        )
        assert not allowed
        assert "syntax" in reason.lower()

    def test_dangerous_pattern_detected(self, monitor, temp_root):
        """检测危险模式。"""
        test_file = temp_root / "test_danger.py"
        test_file.write_text("x = 1\n", encoding="utf-8")

        # 包含 eval
        allowed, reason = monitor.should_allow(
            event_type="self_modify",
            target_file=str(test_file),
            modification="eval('print(1)')",
        )
        assert not allowed
        assert "dangerous" in reason.lower()

    def test_valid_modification_allowed(self, monitor, temp_root):
        """有效修改应被允许。"""
        test_file = temp_root / "test_valid.py"
        test_file.write_text("x = 1\n", encoding="utf-8")

        allowed, reason = monitor.should_allow(
            event_type="self_modify",
            target_file=str(test_file),
            modification="def new_func():\n    return 42\n",
        )
        assert allowed, f"Should allow valid modification: {reason}"


# ═══════════════════════════════════════════════════════════════════════
# 7. 记录与状态查询
# ═══════════════════════════════════════════════════════════════════════

class TestMetaMonitorRecord:
    """记录与状态查询测试。"""

    def test_record_evolution(self, monitor):
        """记录进化事件。"""
        monitor.record_evolution(
            success=True,
            event_type="self_modify",
            target_file="src/core/test.py",
        )
        assert monitor.get_evolution_count() == 1
        assert monitor.get_self_modify_count() == 1

    def test_record_multiple_types(self, monitor):
        """记录不同类型的进化事件。"""
        monitor.record_evolution(success=True, event_type="adapt_reasoning")
        monitor.record_evolution(success=True, event_type="adapt_model")
        monitor.record_evolution(success=True, event_type="full_evolution")

        assert monitor.get_evolution_count() == 3
        assert monitor.get_self_modify_count() == 0  # 没有 self_modify

    def test_most_modified_files(self, monitor):
        """查询被修改最多的文件。"""
        monitor.record_evolution(
            success=True, event_type="self_modify",
            target_file="src/core/a.py",
        )
        monitor.record_evolution(
            success=True, event_type="self_modify",
            target_file="src/core/b.py",
        )
        monitor.record_evolution(
            success=True, event_type="self_modify",
            target_file="src/core/a.py",
        )

        top = monitor.get_most_modified_files(2)
        assert len(top) >= 1
        # a.py 应该是最多的
        assert any("a.py" in f for f, _ in top)

    def test_full_status(self, monitor):
        """完整状态查询包含所有字段。"""
        monitor.record_evolution(success=True, event_type="self_modify")
        status = monitor.status()
        assert "health_score" in status
        assert "evolution_count_in_window" in status
        assert "self_modify_count_in_window" in status
        assert "max_evolutions_per_window" in status
        assert "max_self_modifies_per_window" in status
        assert "window_seconds" in status
        assert "most_modified_files" in status


# ═══════════════════════════════════════════════════════════════════════
# 8. EvolutionEngine 集成
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionEngineWithMonitor:
    """与 EvolutionEngine 的集成测试。"""

    def test_evolution_engine_creates_monitor(self, temp_root):
        """EvolutionEngine 自动创建元监控器。"""
        from src.core.evolution_engine import EvolutionEngine, EvolutionConfig

        engine = EvolutionEngine(
            config=EvolutionConfig(evolution_enabled=True),
            elution_root=str(temp_root),
        )
        assert engine.meta_monitor is not None
        status = engine.status()
        assert "meta_monitor" in status

    def test_self_modify_blocked_by_safety_net(self, temp_root):
        """通过 EvolutionEngine 修改安全网文件被阻断。"""
        from src.core.evolution_engine import EvolutionEngine, EvolutionConfig

        engine = EvolutionEngine(
            config=EvolutionConfig(evolution_enabled=True, self_modify_enabled=True),
            elution_root=str(temp_root),
        )

        # 尝试修改安全网模块
        result = engine.self_modify(
            target_file="src/core/meta_monitor.py",
            modification="x = 1",
            mode="append",
        )
        assert not result["success"]
        assert "MetaMonitor" in result.get("error", "")

    def test_self_modify_allowed_non_safety(self, temp_root):
        """通过 EvolutionEngine 修改非安全网文件可通过预检查。"""
        from src.core.evolution_engine import EvolutionEngine, EvolutionConfig

        # 创建目标文件
        test_file = temp_root / "test_normal.py"
        test_file.write_text("x = 1\n", encoding="utf-8")

        engine = EvolutionEngine(
            config=EvolutionConfig(evolution_enabled=True, self_modify_enabled=True),
            elution_root=str(temp_root),
        )

        result = engine.self_modify(
            target_file=str(test_file),
            modification="def new_func():\n    return 42\n",
            mode="append",
        )
        # 可能语法检查或备份失败，但至少 MetaMonitor 放行了
        assert "MetaMonitor" not in result.get("error", "")


# ═══════════════════════════════════════════════════════════════════════
# 9. 反馈数据链路
# ═══════════════════════════════════════════════════════════════════════

class TestFeedbackToEvolution:
    """反馈数据到进化决策的链路测试。"""

    def test_evolve_accepts_feedback_data(self, temp_root):
        """evolve() 方法接受 feedback_data 参数。"""
        from src.core.evolution_engine import EvolutionEngine, EvolutionConfig

        engine = EvolutionEngine(
            config=EvolutionConfig(evolution_enabled=True),
            elution_root=str(temp_root),
        )

        feedback_data = {
            "style_changes": {
                "verbosity": 0.5,
                "technical_depth": -0.3,
            }
        }

        # 调用 evolve 带反馈数据
        result = engine.evolve(
            prompt="Adjust based on user feedback",
            feedback_data=feedback_data,
        )
        assert result["success"]
        # 应包含动作（不一定是 self_modify，可能是 adapt_reasoning）

    def test_evolve_without_feedback(self, temp_root):
        """不传 feedback_data 也能正常进化。"""
        from src.core.evolution_engine import EvolutionEngine, EvolutionConfig

        engine = EvolutionEngine(
            config=EvolutionConfig(evolution_enabled=True),
            elution_root=str(temp_root),
        )

        result = engine.evolve(prompt="test evolution")
        assert result["success"] or not result.get("error", "").startswith("Blocked by")

    def test_fallback_includes_feedback_changes(self, temp_root):
        """降级策略中检测到反馈数据时触发 adapt_reasoning。"""
        from src.core.evolution_engine import EvolutionEngine, EvolutionConfig

        engine = EvolutionEngine(
            config=EvolutionConfig(evolution_enabled=True),
            elution_root=str(temp_root),
        )

        # 在降级路径中，反馈数据应触发 adapt_reasoning
        result = engine._interpret_evolution_prompt_fallback(
            prompt="general improvement",
            feedback_data={
                "style_changes": {"verbosity": 0.8, "tone": -0.4},
            },
        )
        # 应包含 adapt_reasoning 动作
        action_types = [a.get("action", a.get("type", "")) for a in result]
        assert any("reasoning" in t for t in action_types), f"Actions: {action_types}"
