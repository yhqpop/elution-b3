"""
后台进化模块测试矩阵
====================
覆盖 BackgroundEvolutionState、BackgroundEvolutionConfig、BackgroundEvolution 类
及其所有公共方法。

测试范围：
  1. BackgroundEvolutionState 枚举值完整性
  2. BackgroundEvolutionConfig 默认值与自定义值
  3. BackgroundEvolution 初始化（默认参数、自定义参数、依赖注入）
  4. start() —— 成功/失败/重复启动/线程创建/返回值字段
  5. stop() —— 成功/失败/状态变更/返回值字段
  6. pause() / resume() —— 暂停恢复循环、事件行为
  7. update_prompt() —— 分别更新 prompt / constraints / goals / 三者
  8. status() —— 返回字典键、初始统计值
  9. filter 属性 —— 默认 None、设置、获取
 10. 其他属性 —— is_running、cycle_count、state
"""

import sys
import threading
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.core.background_evolution import (
    BackgroundEvolution,
    BackgroundEvolutionConfig,
    BackgroundEvolutionState,
)

# ============================================================
# 1. BackgroundEvolutionState 枚举测试
# ============================================================

class TestBackgroundEvolutionState:
    """测试 BackgroundEvolutionState 枚举的五个状态值。"""

    def test_state_idle(self):
        """IDLE 状态值正确。"""
        assert BackgroundEvolutionState.IDLE.value == "idle"

    def test_state_running(self):
        """RUNNING 状态值正确。"""
        assert BackgroundEvolutionState.RUNNING.value == "running"

    def test_state_paused(self):
        """PAUSED 状态值正确。"""
        assert BackgroundEvolutionState.PAUSED.value == "paused"

    def test_state_stopped(self):
        """STOPPED 状态值正确。"""
        assert BackgroundEvolutionState.STOPPED.value == "stopped"

    def test_state_error(self):
        """ERROR 状态值正确。"""
        assert BackgroundEvolutionState.ERROR.value == "error"

# ============================================================
# 2. BackgroundEvolutionConfig 配置测试
# ============================================================

class TestBackgroundEvolutionConfig:
    """测试 BackgroundEvolutionConfig 的默认值和自定义值。"""

    def test_default_values(self):
        """所有字段默认值正确。"""
        cfg = BackgroundEvolutionConfig()
        assert cfg.evolution_interval == 3600
        assert cfg.max_evolution_cycles == 10000
        assert cfg.auto_reflect is True
        assert cfg.reflect_frequency == 10
        assert cfg.health_check_interval == 60
        assert cfg.pause_on_error is True
        assert cfg.max_consecutive_errors == 3
        assert cfg.auto_resume is True
        assert cfg.resume_after_seconds == 300
        assert cfg.use_separate_llm is True

    def test_custom_values(self):
        """自定义字段值正确。"""
        cfg = BackgroundEvolutionConfig(
            evolution_interval=1800,
            max_evolution_cycles=500,
            auto_reflect=False,
            reflect_frequency=5,
            health_check_interval=30,
            pause_on_error=False,
            max_consecutive_errors=5,
            auto_resume=False,
            resume_after_seconds=120,
            use_separate_llm=False,
        )
        assert cfg.evolution_interval == 1800
        assert cfg.max_evolution_cycles == 500
        assert cfg.auto_reflect is False
        assert cfg.reflect_frequency == 5
        assert cfg.health_check_interval == 30
        assert cfg.pause_on_error is False
        assert cfg.max_consecutive_errors == 5
        assert cfg.auto_resume is False
        assert cfg.resume_after_seconds == 120
        assert cfg.use_separate_llm is False

    def test_partial_custom_values(self):
        """部分字段自定义，其余使用默认值。"""
        cfg = BackgroundEvolutionConfig(evolution_interval=60, max_evolution_cycles=100)
        assert cfg.evolution_interval == 60
        assert cfg.max_evolution_cycles == 100
        # 其余字段仍为默认
        assert cfg.auto_reflect is True
        assert cfg.auto_resume is True

    def test_config_equality(self):
        """两个相同默认值的配置实例应相等。"""
        cfg1 = BackgroundEvolutionConfig()
        cfg2 = BackgroundEvolutionConfig()
        assert cfg1 == cfg2

    def test_config_inequality(self):
        """不同配置实例应不相等。"""
        cfg1 = BackgroundEvolutionConfig(evolution_interval=60)
        cfg2 = BackgroundEvolutionConfig(evolution_interval=3600)
        assert cfg1 != cfg2

# ============================================================
# 3. BackgroundEvolution 初始化测试
# ============================================================

class TestBackgroundEvolutionInit:
    """测试 BackgroundEvolution 的初始化行为。"""

    def test_basic_init(self):
        """基础初始化成功，engine 为 None。"""
        bg = BackgroundEvolution()
        assert bg.engine is None

    def test_init_state_is_idle(self):
        """初始状态为 IDLE。"""
        bg = BackgroundEvolution()
        assert bg.state == BackgroundEvolutionState.IDLE

    def test_init_default_config(self):
        """未传入 config 时使用默认配置。"""
        bg = BackgroundEvolution()
        assert bg.config.evolution_interval == 3600
        assert bg.config.max_evolution_cycles == 10000

    def test_init_custom_config(self):
        """传入自定义 config 后生效。"""
        cfg = BackgroundEvolutionConfig(evolution_interval=60)
        bg = BackgroundEvolution(config=cfg)
        assert bg.config.evolution_interval == 60

    def test_init_with_llm_client(self):
        """传入 llm_client 后正确赋值。"""
        mock_llm = MagicMock()
        bg = BackgroundEvolution(llm_client=mock_llm)
        assert bg.llm_client is mock_llm

    def test_init_with_insight_queue(self):
        """传入 insight_queue 后正确赋值。"""
        mock_queue = MagicMock()
        bg = BackgroundEvolution(insight_queue=mock_queue)
        assert bg.insight_queue is mock_queue

    def test_init_evolve_defaults(self):
        """进化参数默认值正确。"""
        bg = BackgroundEvolution()
        assert bg.evolve_prompt == "Silently evolve and improve the Elution system."
        assert bg.evolve_constraints == []
        assert bg.evolve_goals == []

# ============================================================
# 4. start() 启动测试
# ============================================================

class TestBackgroundEvolutionStart:
    """测试 start() 方法的各种场景。"""

    def test_start_returns_success(self):
        """启动成功返回 success=True。"""
        mock_engine = MagicMock()
        bg = BackgroundEvolution(evolution_engine=mock_engine)
        with patch("threading.Thread") as MockThread:
            mock_instance = MagicMock()
            MockThread.return_value = mock_instance
            mock_instance.name = "bg-evolution"
            result = bg.start()
            assert result["success"] is True

    def test_start_without_engine_fails(self):
        """未提供 engine 时启动失败。"""
        bg = BackgroundEvolution()
        result = bg.start()
        assert result["success"] is False
        assert result["error"] == "No evolution engine provided"

    def test_start_when_already_running_fails(self):
        """已在运行时再次启动失败。"""
        mock_engine = MagicMock()
        bg = BackgroundEvolution(evolution_engine=mock_engine)
        bg._state = BackgroundEvolutionState.RUNNING
        result = bg.start()
        assert result["success"] is False
        assert result["error"] == "Already running"

    def test_start_state_becomes_running(self):
        """启动后状态变为 RUNNING。"""
        mock_engine = MagicMock()
        bg = BackgroundEvolution(evolution_engine=mock_engine)
        with patch("threading.Thread") as MockThread:
            mock_instance = MagicMock()
            MockThread.return_value = mock_instance
            mock_instance.name = "bg-evolution"
            bg.start()
            assert bg.state == BackgroundEvolutionState.RUNNING

    def test_start_creates_thread(self):
        """启动后创建了后台线程。"""
        mock_engine = MagicMock()
        bg = BackgroundEvolution(evolution_engine=mock_engine)
        with patch("threading.Thread") as MockThread:
            mock_instance = MagicMock()
            MockThread.return_value = mock_instance
            mock_instance.name = "bg-evolution"
            bg.start()
            MockThread.assert_called_once()
            assert bg._thread is mock_instance

    def test_start_result_fields(self):
        """启动结果包含正确字段。"""
        mock_engine = MagicMock()
        bg = BackgroundEvolution(evolution_engine=mock_engine)
        with patch("threading.Thread") as MockThread:
            mock_instance = MagicMock()
            MockThread.return_value = mock_instance
            mock_instance.name = "bg-evolution"
            result = bg.start()
            assert "success" in result
            assert "state" in result
            assert "thread" in result
            assert "interval" in result
            assert result["state"] == "running"
            assert result["thread"] == "bg-evolution"
            assert result["interval"] == 3600

# ============================================================
# 5. stop() 停止测试
# ============================================================

class TestBackgroundEvolutionStop:
    """测试 stop() 方法的各种场景。"""

    def test_stop_returns_success(self):
        """停止成功返回 success=True。"""
        mock_engine = MagicMock()
        bg = BackgroundEvolution(evolution_engine=mock_engine)
        bg._state = BackgroundEvolutionState.RUNNING
        bg._thread = MagicMock()
        bg._thread.is_alive.return_value = False
        result = bg.stop()
        assert result["success"] is True

    def test_stop_when_not_running_fails(self):
        """未运行时停止失败。"""
        bg = BackgroundEvolution()
        result = bg.stop()
        assert result["success"] is False
        assert result["error"] == "Not running"

    def test_stop_state_becomes_stopped(self):
        """停止后状态变为 STOPPED。"""
        mock_engine = MagicMock()
        bg = BackgroundEvolution(evolution_engine=mock_engine)
        bg._state = BackgroundEvolutionState.RUNNING
        bg._thread = MagicMock()
        bg._thread.is_alive.return_value = False
        bg.stop()
        assert bg.state == BackgroundEvolutionState.STOPPED

    def test_stop_result_fields(self):
        """停止结果包含正确字段。"""
        mock_engine = MagicMock()
        bg = BackgroundEvolution(evolution_engine=mock_engine)
        bg._state = BackgroundEvolutionState.RUNNING
        bg._thread = MagicMock()
        bg._thread.is_alive.return_value = False
        result = bg.stop()
        assert "success" in result
        assert "state" in result
        assert "total_cycles" in result
        assert "total_successes" in result
        assert "total_errors" in result
        assert result["state"] == "stopped"

# ============================================================
# 6. pause() / resume() 暂停恢复测试
# ============================================================

class TestBackgroundEvolutionPauseResume:
    """测试 pause() 和 resume() 方法的行为。"""

    def test_pause_returns_success_and_state_paused(self):
        """暂停成功返回 success=True 且状态为 PAUSED。"""
        bg = BackgroundEvolution()
        result = bg.pause()
        assert result["success"] is True
        assert bg.state == BackgroundEvolutionState.PAUSED

    def test_resume_returns_success_and_state_running(self):
        """恢复成功返回 success=True 且状态为 RUNNING。"""
        bg = BackgroundEvolution()
        result = bg.resume()
        assert result["success"] is True
        assert bg.state == BackgroundEvolutionState.RUNNING

    def test_pause_resume_cycle(self):
        """暂停后恢复再暂停的状态变更正确。"""
        bg = BackgroundEvolution()
        bg.pause()
        assert bg.state == BackgroundEvolutionState.PAUSED
        bg.resume()
        assert bg.state == BackgroundEvolutionState.RUNNING
        bg.pause()
        assert bg.state == BackgroundEvolutionState.PAUSED

    def test_pause_event_behavior(self):
        """暂停后 _pause_event 未设置，恢复后已设置。"""
        bg = BackgroundEvolution()
        assert bg._pause_event.is_set()  # 初始未暂停
        bg.pause()
        assert not bg._pause_event.is_set()
        bg.resume()
        assert bg._pause_event.is_set()

# ============================================================
# 7. update_prompt() 更新提示测试
# ============================================================

class TestBackgroundEvolutionUpdatePrompt:
    """测试 update_prompt() 方法的字段更新行为。"""

    def test_update_prompt_only(self):
        """仅更新 prompt。"""
        bg = BackgroundEvolution()
        bg.update_prompt(prompt="New evolution prompt")
        assert bg.evolve_prompt == "New evolution prompt"
        assert bg.evolve_constraints == []
        assert bg.evolve_goals == []

    def test_update_constraints_only(self):
        """仅更新 constraints。"""
        bg = BackgroundEvolution()
        bg.update_prompt(constraints=["no side effects"])
        assert bg.evolve_constraints == ["no side effects"]
        assert bg.evolve_prompt == "Silently evolve and improve the Elution system."
        assert bg.evolve_goals == []

    def test_update_goals_only(self):
        """仅更新 goals。"""
        bg = BackgroundEvolution()
        bg.update_prompt(goals=["improve efficiency"])
        assert bg.evolve_goals == ["improve efficiency"]
        assert bg.evolve_prompt == "Silently evolve and improve the Elution system."
        assert bg.evolve_constraints == []

    def test_update_all_three(self):
        """同时更新 prompt、constraints、goals。"""
        bg = BackgroundEvolution()
        bg.update_prompt(
            prompt="New prompt",
            constraints=["c1", "c2"],
            goals=["g1"],
        )
        assert bg.evolve_prompt == "New prompt"
        assert bg.evolve_constraints == ["c1", "c2"]
        assert bg.evolve_goals == ["g1"]

# ============================================================
# 8. status() 状态查询测试
# ============================================================

class TestBackgroundEvolutionStatus:
    """测试 status() 方法返回的字典内容。"""

    def test_status_dict_keys(self):
        """status() 返回字典包含所有必要键。"""
        bg = BackgroundEvolution()
        status = bg.status()
        expected_keys = {
            "state", "cycle_count", "success_count", "error_count",
            "last_cycle_time", "last_error", "thread_alive", "paused",
        }
        assert expected_keys.issubset(status.keys())

    def test_status_cycle_count_zero(self):
        """初始 cycle_count 为 0。"""
        bg = BackgroundEvolution()
        status = bg.status()
        assert status["cycle_count"] == 0

    def test_status_thread_alive_false_initial(self):
        """初始 thread_alive 为 False（未创建线程）。"""
        bg = BackgroundEvolution()
        status = bg.status()
        assert status["thread_alive"] is False

    def test_status_paused_false_initial(self):
        """初始 paused 为 False（_pause_event 已设置）。"""
        bg = BackgroundEvolution()
        status = bg.status()
        assert status["paused"] is False

# ============================================================
# 9. filter 属性测试
# ============================================================

class TestBackgroundEvolutionFilterProperty:
    """测试 filter 属性的 getter 和 setter。"""

    def test_filter_default_none(self):
        """默认 filter 为 None。"""
        bg = BackgroundEvolution()
        assert bg.filter is None

    def test_set_filter(self):
        """设置 filter 后生效。"""
        bg = BackgroundEvolution()
        mock_filter = MagicMock()
        bg.filter = mock_filter
        assert bg.filter is mock_filter

    def test_get_filter(self):
        """获取 filter 返回已设置的实例。"""
        bg = BackgroundEvolution()
        mock_filter = MagicMock()
        bg.filter = mock_filter
        result = bg.filter
        assert result is mock_filter

# ============================================================
# 10. 其他属性测试
# ============================================================

class TestBackgroundEvolutionProperties:
    """测试 BackgroundEvolution 的 is_running、cycle_count、state 属性。"""

    def test_is_running_false_initial(self):
        """初始 is_running 为 False。"""
        bg = BackgroundEvolution()
        assert bg.is_running is False

    def test_cycle_count_zero_initial(self):
        """初始 cycle_count 为 0。"""
        bg = BackgroundEvolution()
        assert bg.cycle_count == 0

    def test_state_idle_initial(self):
        """初始 state 为 IDLE。"""
        bg = BackgroundEvolution()
        assert bg.state == BackgroundEvolutionState.IDLE
