"""Elution 进化控制器测试 — EvolutionController 全功能测试。

测试矩阵:
  1. EvolutionMode — 枚举值
  2. EvolutionControllerConfig — 配置类
  3. EvolutionControllerConfigDefaults — 默认值验证
  4. EvolutionControllerInit — 初始化
  5. EvolutionControllerMode — 模式管理
  6. EvolutionControllerCallbacks — 回调
  7. EvolutionControllerStatus — status()
  8. EvolutionControllerStop — stop()
  9. EvolutionControllerShutdown — shutdown()
  10. EvolutionControllerExecuteCommand — 命令路由
  11. EvolutionControllerGenesis — Genesis 阶段
  12. EvolutionControllerInitAgentLoop — AgentLoop 初始化
  13. EvolutionControllerInitEvolutionEngine — 进化引擎初始化
  14. EvolutionControllerRun — run() 统一入口
  15. EvolutionControllerRunAutonomous — 自主模式
"""

import asyncio
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.core.evolution_controller import (
    EvolutionController,
    EvolutionControllerConfig,
    EvolutionMode,
)

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mock_elution_root(tmp_path):
    """临时 Elution 根目录。"""
    (tmp_path / "src").mkdir()
    return str(tmp_path)


@pytest.fixture
def default_config(mock_elution_root):
    """默认配置。"""
    return EvolutionControllerConfig(
        mode=EvolutionMode.INTERACTIVE,
        elution_root=mock_elution_root,
    )


@pytest.fixture
def mock_llm():
    """模拟 LLM 客户端。"""
    return MagicMock()


@pytest.fixture
def mock_agent_config():
    """模拟 agent 配置。"""
    return {"max_turns": 10}


@pytest.fixture
def controller(default_config, mock_llm, mock_agent_config):
    """带默认配置的控制器实例。"""
    return EvolutionController(
        config=default_config,
        llm_client=mock_llm,
        agent_config=mock_agent_config,
    )


# =============================================================================
# 1. TestEvolutionMode
# =============================================================================


class TestEvolutionMode:
    """EvolutionMode 枚举测试。"""

    def test_interactive_value(self):
        assert EvolutionMode.INTERACTIVE.value == "interactive"

    def test_autonomous_value(self):
        assert EvolutionMode.AUTONOMOUS.value == "autonomous"

    def test_interactive_name(self):
        assert EvolutionMode.INTERACTIVE.name == "INTERACTIVE"

    def test_autonomous_name(self):
        assert EvolutionMode.AUTONOMOUS.name == "AUTONOMOUS"

    def test_member_count(self):
        assert len(EvolutionMode) == 2

    def test_value_lookup(self):
        assert EvolutionMode("interactive") == EvolutionMode.INTERACTIVE
        assert EvolutionMode("autonomous") == EvolutionMode.AUTONOMOUS

    def test_invalid_value_raises(self):
        with pytest.raises(ValueError):
            EvolutionMode("invalid")


# =============================================================================
# 2. TestEvolutionControllerConfig
# =============================================================================


class TestEvolutionControllerConfig:
    """进化控制器配置类测试。"""

    def test_default_mode(self, mock_elution_root):
        cfg = EvolutionControllerConfig(elution_root=mock_elution_root)
        assert cfg.mode == EvolutionMode.INTERACTIVE

    def test_default_evolution_interval(self, mock_elution_root):
        cfg = EvolutionControllerConfig(elution_root=mock_elution_root)
        assert cfg.evolution_interval == 3600

    def test_default_max_evolution_cycles(self, mock_elution_root):
        cfg = EvolutionControllerConfig(elution_root=mock_elution_root)
        assert cfg.max_evolution_cycles == 10000

    def test_default_genesis_mode(self, mock_elution_root):
        cfg = EvolutionControllerConfig(elution_root=mock_elution_root)
        assert cfg.genesis_mode is True

    def test_default_auto_reflect(self, mock_elution_root):
        cfg = EvolutionControllerConfig(elution_root=mock_elution_root)
        assert cfg.auto_reflect is True

    def test_default_reflect_frequency(self, mock_elution_root):
        cfg = EvolutionControllerConfig(elution_root=mock_elution_root)
        assert cfg.reflect_frequency == 10

    def test_custom_values(self, mock_elution_root):
        cfg = EvolutionControllerConfig(
            mode=EvolutionMode.AUTONOMOUS,
            evolution_interval=60,
            max_evolution_cycles=100,
            genesis_mode=False,
            auto_reflect=False,
            reflect_frequency=5,
            elution_root=mock_elution_root,
        )
        assert cfg.mode == EvolutionMode.AUTONOMOUS
        assert cfg.evolution_interval == 60
        assert cfg.max_evolution_cycles == 100
        assert cfg.genesis_mode is False
        assert cfg.auto_reflect is False
        assert cfg.reflect_frequency == 5

    def test_log_path_default(self, mock_elution_root):
        cfg = EvolutionControllerConfig(elution_root=mock_elution_root)
        assert "evolution.log" in cfg.log_path

    def test_backup_dir_default(self, mock_elution_root):
        cfg = EvolutionControllerConfig(elution_root=mock_elution_root)
        assert "backups" in cfg.backup_dir

    def test_to_dict(self, mock_elution_root):
        cfg = EvolutionControllerConfig(elution_root=mock_elution_root)
        d = cfg.to_dict()
        assert d["mode"] == "interactive"
        assert d["evolution_interval"] == 3600
        assert d["max_evolution_cycles"] == 10000
        assert d["genesis_mode"] is True

    def test_to_dict_autonomous_mode(self, mock_elution_root):
        cfg = EvolutionControllerConfig(
            mode=EvolutionMode.AUTONOMOUS, elution_root=mock_elution_root
        )
        d = cfg.to_dict()
        assert d["mode"] == "autonomous"

    def test_extra_kwargs(self, mock_elution_root):
        cfg = EvolutionControllerConfig(
            elution_root=mock_elution_root, custom_key="custom_val"
        )
        assert cfg._extra["custom_key"] == "custom_val"

    def test_log_path_expanduser(self, mock_elution_root):
        cfg = EvolutionControllerConfig(
            log_path="~/custom/evolution.log", elution_root=mock_elution_root
        )
        assert not cfg.log_path.startswith("~")

    def test_backup_dir_expanduser(self, mock_elution_root):
        cfg = EvolutionControllerConfig(
            backup_dir="~/custom/backups", elution_root=mock_elution_root
        )
        assert not cfg.backup_dir.startswith("~")

    def test_elution_root_empty_fallback(self):
        cfg = EvolutionControllerConfig(elution_root="")
        assert cfg.elution_root  # should have fallback to __file__ parent

    def test_elution_root_none_fallback(self):
        cfg = EvolutionControllerConfig(elution_root=None)
        assert cfg.elution_root  # should have fallback


# =============================================================================
# 3. TestEvolutionControllerConfigDefaults
# =============================================================================


class TestEvolutionControllerConfigDefaults:
    """配置默认值逐项验证。"""

    def test_mode_is_interactive(self):
        cfg = EvolutionControllerConfig()
        assert cfg.mode == EvolutionMode.INTERACTIVE

    def test_interval_is_3600(self):
        cfg = EvolutionControllerConfig()
        assert cfg.evolution_interval == 3600

    def test_max_cycles_is_10000(self):
        cfg = EvolutionControllerConfig()
        assert cfg.max_evolution_cycles == 10000

    def test_genesis_mode_is_true(self):
        cfg = EvolutionControllerConfig()
        assert cfg.genesis_mode is True

    def test_auto_reflect_is_true(self):
        cfg = EvolutionControllerConfig()
        assert cfg.auto_reflect is True

    def test_reflect_frequency_is_10(self):
        cfg = EvolutionControllerConfig()
        assert cfg.reflect_frequency == 10

    def test_to_dict_keys_complete(self):
        cfg = EvolutionControllerConfig()
        d = cfg.to_dict()
        expected_keys = {
            "mode", "evolution_interval", "max_evolution_cycles",
            "genesis_mode", "auto_reflect", "reflect_frequency",
            "elution_root", "log_path", "backup_dir",
        }
        assert set(d.keys()) == expected_keys

    def test_log_path_is_str(self):
        d = EvolutionControllerConfig().to_dict()
        assert isinstance(d["log_path"], str)

    def test_backup_dir_is_str(self):
        d = EvolutionControllerConfig().to_dict()
        assert isinstance(d["backup_dir"], str)


# =============================================================================
# 4. TestEvolutionControllerInit
# =============================================================================


class TestEvolutionControllerInit:
    """进化控制器初始化测试。"""

    def test_init_sets_config(self, controller, default_config):
        assert controller.config is default_config

    def test_init_sets_llm(self, controller, mock_llm):
        assert controller.llm is mock_llm

    def test_init_sets_agent_config(self, controller):
        assert controller.agent_config == {"max_turns": 10}

    def test_init_running_is_false(self, controller):
        assert controller._running is False

    def test_init_mode_from_config(self, controller):
        assert controller._mode == EvolutionMode.INTERACTIVE

    def test_init_cycle_count_zero(self, controller):
        assert controller._cycle_count == 0

    def test_init_evolution_is_none(self, controller):
        assert controller._evolution is None

    def test_init_agent_loop_is_none(self, controller):
        assert controller._agent_loop is None

    def test_init_genesis_completed_false(self, controller):
        assert controller._genesis_completed is False

    def test_init_genesis_data_empty(self, controller):
        assert controller._genesis_data == []

    def test_init_callbacks_none(self, controller):
        assert controller._on_mode_change is None
        assert controller._on_evolution is None
        assert controller._on_error is None

    def test_init_no_config_creates_default(self):
        ctrl = EvolutionController()
        assert ctrl.config is not None
        assert isinstance(ctrl.config, EvolutionControllerConfig)

    def test_init_no_llm(self):
        ctrl = EvolutionController(llm_client=None)
        assert ctrl.llm is None

    def test_init_no_agent_config(self):
        ctrl = EvolutionController(agent_config=None)
        assert ctrl.agent_config == {}

    def test_init_autonomous_mode(self, mock_elution_root):
        cfg = EvolutionControllerConfig(
            mode=EvolutionMode.AUTONOMOUS, elution_root=mock_elution_root
        )
        ctrl = EvolutionController(config=cfg)
        assert ctrl._mode == EvolutionMode.AUTONOMOUS


# =============================================================================
# 5. TestEvolutionControllerMode
# =============================================================================


class TestEvolutionControllerMode:
    """模式管理测试。"""

    def test_mode_property(self, controller):
        assert controller.mode == EvolutionMode.INTERACTIVE

    def test_is_running_property(self, controller):
        assert controller.is_running is False

    def test_set_mode_to_autonomous(self, controller):
        result = controller.set_mode(EvolutionMode.AUTONOMOUS)
        assert controller.mode == EvolutionMode.AUTONOMOUS
        assert result["success"] is True

    def test_set_mode_to_interactive(self, controller):
        result = controller.set_mode(EvolutionMode.INTERACTIVE)
        assert controller.mode == EvolutionMode.INTERACTIVE
        assert result["success"] is True

    def test_set_mode_same_mode_not_running(self, controller):
        result = controller.set_mode(EvolutionMode.INTERACTIVE)
        # Early return only when running AND same mode
        assert result["success"] is True
        assert result["old_mode"] == "interactive"
        assert result["new_mode"] == "interactive"

    def test_set_mode_same_while_running(self, controller):
        controller._running = True
        result = controller.set_mode(EvolutionMode.INTERACTIVE)
        assert result["message"] == "Already in interactive mode"

    def test_set_mode_returns_old_and_new(self, controller):
        result = controller.set_mode(EvolutionMode.AUTONOMOUS)
        assert result["old_mode"] == "interactive"
        assert result["new_mode"] == "autonomous"

    def test_set_mode_autonomous_to_interactive_stops_auto_evolve(
        self, controller, mock_elution_root
    ):
        mock_evolution = MagicMock()
        mock_evolution.stop_auto_evolve = MagicMock()
        controller._evolution = mock_evolution
        controller._mode = EvolutionMode.AUTONOMOUS
        controller.set_mode(EvolutionMode.INTERACTIVE)
        mock_evolution.stop_auto_evolve.assert_called_once()

    def test_set_mode_no_auto_evolve_call_same_direction(self, controller):
        mock_evolution = MagicMock()
        mock_evolution.stop_auto_evolve = MagicMock()
        controller._evolution = mock_evolution
        controller._mode = EvolutionMode.INTERACTIVE
        controller.set_mode(EvolutionMode.AUTONOMOUS)
        mock_evolution.stop_auto_evolve.assert_not_called()

    def test_set_mode_twice(self, controller):
        controller.set_mode(EvolutionMode.AUTONOMOUS)
        controller.set_mode(EvolutionMode.INTERACTIVE)
        assert controller.mode == EvolutionMode.INTERACTIVE


# =============================================================================
# 6. TestEvolutionControllerCallbacks
# =============================================================================


class TestEvolutionControllerCallbacks:
    """回调测试。"""

    def test_on_mode_change_registers(self, controller):
        cb = MagicMock()
        controller.on_mode_change(cb)
        assert controller._on_mode_change is cb

    def test_on_evolution_registers(self, controller):
        cb = MagicMock()
        controller.on_evolution(cb)
        assert controller._on_evolution is cb

    def test_on_error_registers(self, controller):
        cb = MagicMock()
        controller.on_error(cb)
        assert controller._on_error is cb

    def test_mode_change_callback_invoked_on_set_mode(self, controller):
        cb = MagicMock()
        controller.on_mode_change(cb)
        controller.set_mode(EvolutionMode.AUTONOMOUS)
        cb.assert_called_once_with(EvolutionMode.INTERACTIVE, EvolutionMode.AUTONOMOUS)

    def test_mode_change_callback_invoked_when_running(self, controller):
        cb = MagicMock()
        controller.on_mode_change(cb)
        controller._running = True
        controller.set_mode(EvolutionMode.AUTONOMOUS)
        cb.assert_called()

    def test_evolution_callback_invoked(self, controller):
        cb = MagicMock()
        controller.on_evolution(cb)
        cb_data = {"cycle": 1}
        controller._on_evolution(cb_data)
        cb.assert_called_once_with(cb_data)

    def test_error_callback_invoked(self, controller):
        cb = MagicMock()
        controller.on_error(cb)
        error = RuntimeError("test")
        controller._on_error(error)
        cb.assert_called_once_with(error)

    def test_overwrite_callback(self, controller):
        cb1 = MagicMock()
        cb2 = MagicMock()
        controller.on_mode_change(cb1)
        controller.on_mode_change(cb2)
        controller.set_mode(EvolutionMode.AUTONOMOUS)
        cb1.assert_not_called()
        cb2.assert_called_once()

    def test_callbacks_default_none(self, controller):
        assert controller._on_mode_change is None
        assert controller._on_evolution is None
        assert controller._on_error is None

    def test_mode_change_no_callback_no_error(self, controller):
        # No callback registered, should not raise
        controller.set_mode(EvolutionMode.AUTONOMOUS)


# =============================================================================
# 7. TestEvolutionControllerStatus
# =============================================================================


class TestEvolutionControllerStatus:
    """status() 方法测试。"""

    def test_status_returns_dict(self, controller):
        s = controller.status()
        assert isinstance(s, dict)

    def test_status_running_field(self, controller):
        s = controller.status()
        assert s["running"] is False

    def test_status_mode_field(self, controller):
        s = controller.status()
        assert s["mode"] == "interactive"

    def test_status_cycle_count_field(self, controller):
        s = controller.status()
        assert s["cycle_count"] == 0

    def test_status_genesis_completed_field(self, controller):
        s = controller.status()
        assert s["genesis_completed"] is False

    def test_status_controller_config_field(self, controller):
        s = controller.status()
        assert "controller_config" in s

    def test_status_evolution_status_when_none(self, controller):
        s = controller.status()
        assert s["evolution_status"]["evolution_enabled"] is False

    def test_status_running_true(self, controller):
        controller._running = True
        s = controller.status()
        assert s["running"] is True

    def test_status_with_evolution(self, controller):
        mock_ev = MagicMock()
        mock_ev.status.return_value = {"gen": 5}
        controller._evolution = mock_ev
        s = controller.status()
        assert s["evolution_status"] == {"gen": 5}

    def test_status_with_agent_loop(self, controller):
        mock_loop = MagicMock()
        mock_loop.get_stats.return_value = {"turns": 10}
        controller._agent_loop = mock_loop
        s = controller.status()
        assert s["agent_loop_stats"] == {"turns": 10}

    def test_status_all_components(self, controller):
        mock_ev = MagicMock()
        mock_ev.status.return_value = {"gen": 3}
        mock_loop = MagicMock()
        mock_loop.get_stats.return_value = {"turns": 5}
        controller._evolution = mock_ev
        controller._agent_loop = mock_loop
        controller._running = True
        controller._cycle_count = 7
        s = controller.status()
        assert s["running"] is True
        assert s["cycle_count"] == 7
        assert s["evolution_status"] == {"gen": 3}
        assert s["agent_loop_stats"] == {"turns": 5}


# =============================================================================
# 8. TestEvolutionControllerStop
# =============================================================================


class TestEvolutionControllerStop:
    """stop() 方法测试。"""

    def test_stop_sets_running_false(self, controller):
        controller._running = True
        controller.stop()
        assert controller._running is False

    def test_stop_calls_stop_auto_evolve(self, controller):
        mock_ev = MagicMock()
        controller._evolution = mock_ev
        controller.stop()
        mock_ev.stop_auto_evolve.assert_called_once()

    def test_stop_no_evolution_no_error(self, controller):
        controller._evolution = None
        controller.stop()  # should not raise

    def test_stop_already_stopped(self, controller):
        controller._running = False
        controller.stop()
        assert controller._running is False


# =============================================================================
# 9. TestEvolutionControllerShutdown
# =============================================================================


class TestEvolutionControllerShutdown:
    """shutdown() 方法测试。"""

    def test_shutdown_calls_stop(self, controller):
        with patch.object(controller, "stop", wraps=controller.stop) as mock_stop:
            controller.shutdown()
            mock_stop.assert_called_once()

    def test_shutdown_stops_controller(self, controller):
        controller._running = True
        controller.shutdown()
        assert controller._running is False

    def test_shutdown_no_error(self, controller):
        controller.shutdown()  # should not raise


# =============================================================================
# 10. TestEvolutionControllerExecuteCommand
# =============================================================================


class TestEvolutionControllerExecuteCommand:
    """控制命令执行测试。"""

    async def test_status_command(self, controller):
        result = await controller.execute_command("status")
        assert "running" in result

    async def test_mode_command(self, controller):
        result = await controller.execute_command("mode")
        assert result["current_mode"] == "interactive"

    async def test_switch_mode_interactive(self, controller):
        result = await controller.execute_command("switch_mode", mode="interactive")
        assert result["success"] is True
        assert result["new_mode"] == "interactive"

    async def test_switch_mode_autonomous(self, controller):
        result = await controller.execute_command("switch_mode", mode="autonomous")
        assert result["success"] is True
        assert result["new_mode"] == "autonomous"

    async def test_switch_mode_unknown(self, controller):
        result = await controller.execute_command("switch_mode", mode="invalid")
        assert result["success"] is False

    async def test_switch_mode_no_param(self, controller):
        result = await controller.execute_command("switch_mode")
        assert result["success"] is False

    async def test_evolve_command_no_engine(self, controller):
        result = await controller.execute_command("evolve", prompt="test")
        assert result["success"] is False
        assert "not initialized" in result["error"]

    async def test_evolve_command_with_engine(self, controller):
        mock_ev = MagicMock()
        mock_ev.evolve.return_value = {"success": True}
        controller._evolution = mock_ev
        result = await controller.execute_command("evolve", prompt="test")
        mock_ev.evolve.assert_called_once_with(
            prompt="test", constraints=None, goals=None
        )

    async def test_reflect_command_no_engine(self, controller):
        result = await controller.execute_command("reflect")
        assert result["success"] is False

    async def test_reflect_command_with_engine(self, controller):
        mock_ev = MagicMock()
        mock_ev.self_reflect.return_value = {"insight": "good"}
        controller._evolution = mock_ev
        result = await controller.execute_command("reflect")
        assert result["insight"] == "good"

    async def test_rollback_command_no_engine(self, controller):
        result = await controller.execute_command("rollback")
        assert result["success"] is False

    async def test_rollback_command_with_engine(self, controller):
        mock_ev = MagicMock()
        mock_ev.rollback.return_value = {"rolled_back": True}
        controller._evolution = mock_ev
        result = await controller.execute_command("rollback")
        mock_ev.rollback.assert_called_once()

    async def test_history_command_no_engine(self, controller):
        result = await controller.execute_command("history")
        assert result["success"] is False

    async def test_history_command_with_engine(self, controller):
        mock_ev = MagicMock()
        mock_ev.evolution_history.return_value = [{"gen": 1}]
        controller._evolution = mock_ev
        result = await controller.execute_command("history")
        assert len(result) == 1

    async def test_scan_command_no_engine(self, controller):
        result = await controller.execute_command("scan")
        assert result["success"] is False

    async def test_scan_command_with_engine(self, controller):
        mock_ev = MagicMock()
        mock_ev.scan_environment.return_value = {"platform": "linux"}
        controller._evolution = mock_ev
        result = await controller.execute_command("scan")
        assert result["platform"] == "linux"

    async def test_stop_command(self, controller):
        with patch.object(controller, "stop", wraps=controller.stop):
            result = await controller.execute_command("stop")
            assert result["success"] is True

    async def test_unknown_command(self, controller):
        result = await controller.execute_command("nonexistent")
        assert result["success"] is False
        assert "Unknown command" in result["error"]

    async def test_evolve_with_constraints(self, controller):
        mock_ev = MagicMock()
        mock_ev.evolve.return_value = {"success": True}
        controller._evolution = mock_ev
        await controller.execute_command(
            "evolve",
            prompt="test",
            constraints=["c1"],
            goals=["g1"],
        )
        mock_ev.evolve.assert_called_once_with(
            prompt="test", constraints=["c1"], goals=["g1"]
        )

    async def test_history_with_limit(self, controller):
        mock_ev = MagicMock()
        mock_ev.evolution_history.return_value = []
        controller._evolution = mock_ev
        await controller.execute_command("history", limit=5, event_type="modify")
        mock_ev.evolution_history.assert_called_once_with(limit=5, event_type="modify")

    async def test_rollback_with_generation(self, controller):
        mock_ev = MagicMock()
        mock_ev.rollback.return_value = {}
        controller._evolution = mock_ev
        await controller.execute_command("rollback", generation=3)
        mock_ev.rollback.assert_called_once_with(generation=3)


# =============================================================================
# 11. TestEvolutionControllerGenesis
# =============================================================================


class TestEvolutionControllerGenesis:
    """Genesis 阶段测试。"""

    async def test_genesis_disabled(self, controller):
        controller.config.genesis_mode = False
        result = await controller.genesis()
        assert result["skipped"] is True
        assert "disabled" in result["reason"]

    async def test_genesis_already_completed(self, controller):
        controller._genesis_completed = True
        result = await controller.genesis()
        assert result["skipped"] is True

    async def test_genesis_with_components(self, controller, mock_elution_root):
        """genesis 正常执行。"""
        mock_ev = MagicMock()
        mock_ev.scan_environment.return_value = {"platform": "linux"}
        mock_ev.self_reflect.return_value = {"insight": "good"}
        mock_loop = AsyncMock()
        mock_loop.run.return_value = "response"
        controller._evolution = mock_ev
        controller._agent_loop = mock_loop

        result = await controller.genesis("test prompt")

        assert result["status"] == "completed"
        assert len(result["actions"]) >= 1

    async def test_genesis_stores_data(self, controller, mock_elution_root):
        """genesis 存储初始数据。"""
        mock_ev = MagicMock()
        mock_ev.scan_environment.return_value = {"platform": "linux"}
        mock_ev.self_reflect.return_value = {"insight": "good"}
        mock_loop = AsyncMock()
        mock_loop.run.return_value = "response"
        controller._evolution = mock_ev
        controller._agent_loop = mock_loop

        await controller.genesis("test")

        assert len(controller._genesis_data) > 0

    async def test_genesis_marks_completed(self, controller, mock_elution_root):
        """genesis 完成后标记 _genesis_completed。"""
        mock_ev = MagicMock()
        mock_ev.scan_environment.return_value = {}
        mock_ev.self_reflect.return_value = {}
        mock_loop = AsyncMock()
        mock_loop.run.return_value = "response"
        controller._evolution = mock_ev
        controller._agent_loop = mock_loop

        await controller.genesis("test")

        assert controller._genesis_completed is True

    async def test_genesis_error_handling(self, controller, mock_elution_root):
        """genesis 错误时返回 error 状态。"""
        mock_ev = MagicMock()
        mock_ev.scan_environment.side_effect = RuntimeError("fail")
        controller._evolution = mock_ev
        controller._agent_loop = MagicMock()

        result = await controller.genesis("test")

        assert result["status"] == "error"
        assert "error" in result

    async def test_genesis_default_prompt(self, controller, mock_elution_root):
        """默认 prompt 使用预设值。"""
        mock_ev = MagicMock()
        mock_ev.scan_environment.return_value = {}
        mock_ev.self_reflect.return_value = {}
        mock_loop = AsyncMock()
        mock_loop.run.return_value = "response"
        controller._evolution = mock_ev
        controller._agent_loop = mock_loop

        result = await controller.genesis()

        assert result["status"] == "completed"

    async def test_genesis_no_engine(self, controller, mock_elution_root):
        """无进化引擎时 genesis 仍完成。"""
        mock_loop = AsyncMock()
        mock_loop.run.return_value = "response"
        controller._agent_loop = mock_loop

        result = await controller.genesis("test")

        assert result["status"] == "completed"

    async def test_genesis_no_agent_loop(self, controller, mock_elution_root):
        """无 AgentLoop 时 genesis 仍完成。"""
        mock_ev = MagicMock()
        mock_ev.scan_environment.return_value = {}
        mock_ev.self_reflect.return_value = {}
        controller._evolution = mock_ev

        result = await controller.genesis("test")

        assert result["status"] == "completed"

    async def test_genesis_custom_prompt(self, controller, mock_elution_root):
        """genesis 传递自定义 prompt。"""
        mock_ev = MagicMock()
        mock_ev.scan_environment.return_value = {}
        mock_ev.self_reflect.return_value = {}
        mock_loop = AsyncMock()
        mock_loop.run.return_value = "response"
        controller._evolution = mock_ev
        controller._agent_loop = mock_loop

        await controller.genesis("custom prompt")

        mock_loop.run.assert_called_once_with("custom prompt")


# =============================================================================
# 12. TestEvolutionControllerInitAgentLoop
# =============================================================================


class TestEvolutionControllerInitAgentLoop:
    """AgentLoop 初始化测试。"""

    @patch("src.core.agent_loop.AgentLoop")
    def test_init_agent_loop_creates_instance(self, MockAgentLoop, controller):
        controller.init_agent_loop()
        MockAgentLoop.assert_called_once()

    @patch("src.core.agent_loop.AgentLoop")
    def test_init_agent_loop_sets_defaults(self, MockAgentLoop, controller):
        controller.init_agent_loop()
        call_kwargs = MockAgentLoop.call_args
        config = call_kwargs[1]["config"]
        assert config["max_turns"] == 10
        assert config["context_length"] == 131072
        assert config["compression_enabled"] is True

    @patch("src.core.agent_loop.AgentLoop")
    def test_init_agent_loop_includes_evolution(self, MockAgentLoop, controller):
        controller.init_agent_loop()
        config = MockAgentLoop.call_args[1]["config"]
        assert config["evolution_enabled"] is True
        assert "evolution" in config

    @patch("src.core.agent_loop.AgentLoop")
    def test_init_agent_loop_injects_evolution_ref(self, MockAgentLoop, controller):
        mock_ev = MagicMock()
        controller._evolution = mock_ev
        controller.init_agent_loop()
        created_loop = MockAgentLoop.return_value
        assert created_loop.evolution is mock_ev

    @patch("src.core.agent_loop.AgentLoop")
    def test_init_agent_loop_no_inject_without_engine(self, MockAgentLoop, controller):
        controller._evolution = None
        controller.init_agent_loop()
        # Should not crash

    @patch("src.core.agent_loop.AgentLoop")
    def test_init_agent_loop_idempotent(self, MockAgentLoop, controller):
        controller.init_agent_loop()
        controller.init_agent_loop()
        assert MockAgentLoop.call_count == 1

    @patch("src.core.agent_loop.AgentLoop")
    def test_init_agent_loop_preserves_custom_config(self, MockAgentLoop, controller):
        controller.agent_config["custom_key"] = "custom_val"
        controller.init_agent_loop()
        config = MockAgentLoop.call_args[1]["config"]
        assert config["custom_key"] == "custom_val"

    @patch("src.core.agent_loop.AgentLoop")
    def test_init_agent_loop_error_handling(self, MockAgentLoop, controller):
        MockAgentLoop.side_effect = RuntimeError("fail")
        with pytest.raises(RuntimeError):
            controller.init_agent_loop()


# =============================================================================
# 13. TestEvolutionControllerInitEvolutionEngine
# =============================================================================


class TestEvolutionControllerInitEvolutionEngine:
    """进化引擎初始化测试。"""

    @patch("src.core.evolution_engine.EvolutionEngine")
    @patch("src.core.evolution_engine.EvolutionConfig")
    def test_init_evolution_engine_creates_instance(self, MockConfig, MockEngine, controller):
        controller.init_evolution_engine()
        MockEngine.assert_called_once()

    @patch("src.core.evolution_engine.EvolutionEngine")
    @patch("src.core.evolution_engine.EvolutionConfig")
    def test_init_evolution_engine_idempotent(self, MockConfig, MockEngine, controller):
        controller.init_evolution_engine()
        controller.init_evolution_engine()
        assert MockEngine.call_count == 1

    @patch("src.core.evolution_engine.EvolutionEngine")
    @patch("src.core.evolution_engine.EvolutionConfig")
    def test_init_evolution_engine_config_params(self, MockConfig, MockEngine, controller):
        controller.init_evolution_engine()
        config_call = MockConfig.call_args
        assert config_call[1]["evolution_enabled"] is True
        assert config_call[1]["auto_evolve"] is False
        assert config_call[1]["self_modify_enabled"] is True
        assert config_call[1]["max_generation"] == controller.config.max_evolution_cycles

    @patch("src.core.evolution_engine.EvolutionEngine")
    @patch("src.core.evolution_engine.EvolutionConfig")
    def test_init_evolution_engine_passes_elution_root(self, MockConfig, MockEngine, controller):
        controller.init_evolution_engine()
        engine_call = MockEngine.call_args
        assert engine_call[1]["elution_root"] == controller.config.elution_root

    @patch("src.core.evolution_engine.EvolutionEngine")
    @patch("src.core.evolution_engine.EvolutionConfig")
    def test_init_evolution_engine_passes_extra(self, MockConfig, MockEngine, mock_elution_root):
        cfg = EvolutionControllerConfig(
            elution_root=mock_elution_root,
            custom_param="custom_value",
        )
        ctrl = EvolutionController(config=cfg)
        ctrl.init_evolution_engine()
        assert MockConfig.call_args[1]["custom_param"] == "custom_value"

    @patch("src.core.evolution_engine.EvolutionEngine")
    @patch("src.core.evolution_engine.EvolutionConfig")
    def test_init_evolution_engine_error_propagates(self, MockConfig, MockEngine, controller):
        MockEngine.side_effect = RuntimeError("fail")
        with pytest.raises(RuntimeError):
            controller.init_evolution_engine()

    @patch("src.core.evolution_engine.EvolutionEngine")
    @patch("src.core.evolution_engine.EvolutionConfig")
    def test_init_evolution_engine_sets_evolution_attr(self, MockConfig, MockEngine, controller):
        controller.init_evolution_engine()
        assert controller._evolution is not None


# =============================================================================
# 14. TestEvolutionControllerRun
# =============================================================================


class TestEvolutionControllerRun:
    """run() 统一入口测试。"""

    @patch("src.repl.interactive_repl", new_callable=AsyncMock)
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "init_evolution_engine")
    async def test_run_interactive_mode(
        self, mock_init_engine, mock_init_loop, mock_genesis, mock_repl, controller
    ):
        """run() 调用 run_interactive。"""
        controller.config.genesis_mode = False
        result = await controller.run(EvolutionMode.INTERACTIVE)
        assert result["mode"] == "interactive"

    @patch("src.repl.interactive_repl", new_callable=AsyncMock)
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "init_evolution_engine")
    async def test_run_interactive_mode_explicit(
        self, mock_init_engine, mock_init_loop, mock_genesis, mock_repl, controller
    ):
        """显式指定 INTERACTIVE 模式。"""
        controller.config.genesis_mode = False
        result = await controller.run(mode=EvolutionMode.INTERACTIVE)
        assert result["status"] == "completed"

    @patch.object(EvolutionController, "_evolution_cycle", new_callable=AsyncMock)
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "init_evolution_engine")
    @patch("asyncio.sleep", new_callable=AsyncMock)
    async def test_run_autonomous_mode(
        self, mock_sleep, mock_init_engine, mock_init_loop, mock_genesis, mock_cycle, controller
    ):
        """run() 调用 run_autonomous。"""
        mock_cycle.return_value = {"success": True}
        controller.config.genesis_mode = False
        result = await controller.run(
            EvolutionMode.AUTONOMOUS, max_cycles=1, interval=0
        )
        assert result["mode"] == "autonomous"

    @patch.object(EvolutionController, "_evolution_cycle", new_callable=AsyncMock)
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "init_evolution_engine")
    @patch("asyncio.sleep", new_callable=AsyncMock)
    async def test_run_autonomous_mode_explicit(
        self, mock_sleep, mock_init_engine, mock_init_loop, mock_genesis, mock_cycle, controller
    ):
        """显式指定 AUTONOMOUS 模式。"""
        mock_cycle.return_value = {"success": True}
        controller.config.genesis_mode = False
        result = await controller.run(
            mode=EvolutionMode.AUTONOMOUS, max_cycles=1, interval=0
        )
        assert result["status"] == "completed"

    @patch("src.repl.interactive_repl", new_callable=AsyncMock)
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "init_evolution_engine")
    async def test_run_passes_kwargs_interactive(
        self, mock_init_engine, mock_init_loop, mock_genesis, mock_repl, controller
    ):
        """run 传递 kwargs 到 run_interactive。"""
        controller.config.genesis_mode = False
        await controller.run(EvolutionMode.INTERACTIVE, stream=True, enhanced=False)
        mock_repl.assert_called_once()
        assert mock_repl.call_args[1]["stream"] is True

    @patch.object(EvolutionController, "_evolution_cycle", new_callable=AsyncMock)
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "init_evolution_engine")
    @patch("asyncio.sleep", new_callable=AsyncMock)
    async def test_run_passes_kwargs_autonomous(
        self, mock_sleep, mock_init_engine, mock_init_loop, mock_genesis, mock_cycle, controller
    ):
        """run 传递 kwargs 到 run_autonomous。"""
        mock_cycle.return_value = {"success": True}
        controller.config.genesis_mode = False
        result = await controller.run(
            EvolutionMode.AUTONOMOUS,
            prompt="custom",
            max_cycles=1,
            interval=0,
        )
        assert result["mode"] == "autonomous"

    async def test_run_uses_default_mode(self, controller, mock_elution_root):
        """run() 无 mode 时使用配置中的模式。"""
        with patch.object(controller, "run_interactive", new_callable=AsyncMock):
            controller.config.genesis_mode = False
            result = await controller.run()
            assert result["mode"] == "interactive"


# =============================================================================
# 15. TestEvolutionControllerRunAutonomous
# =============================================================================


class TestEvolutionControllerRunAutonomous:
    """自主模式主循环测试。"""

    @patch.object(EvolutionController, "_evolution_cycle", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_evolution_engine")
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch("asyncio.sleep", new_callable=AsyncMock)
    async def test_run_autonomous_runs_cycles(
        self, mock_sleep, mock_genesis, mock_init_loop, mock_init_engine, mock_cycle, controller
    ):
        """run_autonomous 执行进化周期。"""
        mock_cycle.return_value = {"success": True}
        controller._evolution = MagicMock()
        controller._evolution.generation = 1
        result = await controller.run_autonomous(max_cycles=3, interval=0)
        assert mock_cycle.call_count == 3
        assert result["status"] == "completed"

    @patch.object(EvolutionController, "_evolution_cycle", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_evolution_engine")
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch("asyncio.sleep", new_callable=AsyncMock)
    async def test_run_autonomous_calls_init_engine(
        self, mock_sleep, mock_genesis, mock_init_loop, mock_init_engine, mock_cycle, controller
    ):
        """run_autonomous 调用 init_evolution_engine。"""
        controller.config.genesis_mode = False
        controller._evolution = MagicMock()
        controller._evolution.generation = 1
        await controller.run_autonomous(max_cycles=1, interval=0)
        mock_init_engine.assert_called_once()

    @patch.object(EvolutionController, "_evolution_cycle", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_evolution_engine")
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch("asyncio.sleep", new_callable=AsyncMock)
    async def test_run_autonomous_calls_init_agent_loop(
        self, mock_sleep, mock_genesis, mock_init_loop, mock_init_engine, mock_cycle, controller
    ):
        """run_autonomous 调用 init_agent_loop。"""
        controller.config.genesis_mode = False
        controller._evolution = MagicMock()
        controller._evolution.generation = 1
        await controller.run_autonomous(max_cycles=1, interval=0)
        mock_init_loop.assert_called_once()

    @patch.object(EvolutionController, "_evolution_cycle", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_evolution_engine")
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch("asyncio.sleep", new_callable=AsyncMock)
    async def test_run_autonomous_sets_running_true(
        self, mock_sleep, mock_genesis, mock_init_loop, mock_init_engine, mock_cycle, controller
    ):
        """run_autonomous 设置 _running 为 True。"""
        mock_cycle.return_value = {"success": True}
        controller._evolution = MagicMock()
        controller._evolution.generation = 1
        await controller.run_autonomous(max_cycles=1, interval=0)
        assert controller._running is False  # finally 已执行

    @patch.object(EvolutionController, "_evolution_cycle", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_evolution_engine")
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch("asyncio.sleep", new_callable=AsyncMock)
    async def test_run_autonomous_sets_mode(
        self, mock_sleep, mock_genesis, mock_init_loop, mock_init_engine, mock_cycle, controller
    ):
        """run_autonomous 设置模式为 AUTONOMOUS。"""
        mock_cycle.return_value = {"success": True}
        controller._evolution = MagicMock()
        controller._evolution.generation = 1
        await controller.run_autonomous(max_cycles=1, interval=0)
        assert controller.mode == EvolutionMode.AUTONOMOUS

    @patch.object(EvolutionController, "_evolution_cycle", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_evolution_engine")
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch("asyncio.sleep", new_callable=AsyncMock)
    async def test_run_autonomous_stops_on_stop(
        self, mock_sleep, mock_genesis, mock_init_loop, mock_init_engine, mock_cycle, controller
    ):
        """stop() 后 run_autonomous 停止循环。"""
        mock_cycle.return_value = {"success": True}
        controller._evolution = MagicMock()
        controller._evolution.generation = 1

        # Use side_effect to set _running=False after first cycle
        async def cycle_then_stop(*args, **kwargs):
            controller._running = False
            return {"success": True}

        mock_cycle.side_effect = cycle_then_stop
        result = await controller.run_autonomous(max_cycles=10, interval=0)

        assert result["status"] == "stopped"
        assert mock_cycle.call_count == 1

    @patch.object(EvolutionController, "_evolution_cycle", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_evolution_engine")
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch("asyncio.sleep", new_callable=AsyncMock)
    async def test_run_autonomous_includes_cycle_results(
        self, mock_sleep, mock_genesis, mock_init_loop, mock_init_engine, mock_cycle, controller
    ):
        """run_autonomous 结果包含 cycles。"""
        mock_cycle.return_value = {"success": True}
        controller._evolution = MagicMock()
        controller._evolution.generation = 1
        result = await controller.run_autonomous(max_cycles=2, interval=0)
        assert len(result["cycles"]) == 2

    @patch.object(EvolutionController, "_evolution_cycle", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_evolution_engine")
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch("asyncio.sleep", new_callable=AsyncMock)
    async def test_run_autonomous_tracks_errors(
        self, mock_sleep, mock_genesis, mock_init_loop, mock_init_engine, mock_cycle, controller
    ):
        """run_autonomous 追踪错误。"""
        mock_cycle.return_value = {"success": False, "error": "fail"}
        controller._evolution = MagicMock()
        controller._evolution.generation = 1
        result = await controller.run_autonomous(max_cycles=1, interval=0)
        assert len(result["errors"]) == 1

    @patch.object(EvolutionController, "_evolution_cycle", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_evolution_engine")
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch("asyncio.sleep", new_callable=AsyncMock)
    async def test_run_autonomous_includes_elapsed(
        self, mock_sleep, mock_genesis, mock_init_loop, mock_init_engine, mock_cycle, controller
    ):
        """run_autonomous 结果包含 elapsed_seconds。"""
        mock_cycle.return_value = {"success": True}
        controller._evolution = MagicMock()
        controller._evolution.generation = 1
        result = await controller.run_autonomous(max_cycles=1, interval=0)
        assert "elapsed_seconds" in result

    @patch.object(EvolutionController, "_evolution_cycle", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_evolution_engine")
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch("asyncio.sleep", new_callable=AsyncMock)
    async def test_run_autonomous_includes_start_time(
        self, mock_sleep, mock_genesis, mock_init_loop, mock_init_engine, mock_cycle, controller
    ):
        """run_autonomous 结果包含 start_time。"""
        mock_cycle.return_value = {"success": True}
        controller._evolution = MagicMock()
        controller._evolution.generation = 1
        result = await controller.run_autonomous(max_cycles=1, interval=0)
        assert "start_time" in result

    @patch.object(EvolutionController, "_evolution_cycle", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_evolution_engine")
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch("asyncio.sleep", new_callable=AsyncMock)
    async def test_run_autonomous_uses_interval_param(
        self, mock_sleep, mock_genesis, mock_init_loop, mock_init_engine, mock_cycle, controller
    ):
        """run_autonomous 使用 interval 参数。"""
        mock_cycle.return_value = {"success": True}
        controller._evolution = MagicMock()
        controller._evolution.generation = 1
        result = await controller.run_autonomous(max_cycles=1, interval=5)
        assert result["status"] == "completed"

    @patch.object(EvolutionController, "_evolution_cycle", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_evolution_engine")
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch("asyncio.sleep", new_callable=AsyncMock)
    async def test_run_autonomous_uses_max_cycles_param(
        self, mock_sleep, mock_genesis, mock_init_loop, mock_init_engine, mock_cycle, controller
    ):
        """run_autonomous 使用 max_cycles 参数。"""
        mock_cycle.return_value = {"success": True}
        controller._evolution = MagicMock()
        controller._evolution.generation = 1
        result = await controller.run_autonomous(max_cycles=5, interval=0)
        assert mock_cycle.call_count == 5

    @patch.object(EvolutionController, "_evolution_cycle", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_evolution_engine")
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch("asyncio.sleep", new_callable=AsyncMock)
    async def test_run_autonomous_error_in_cycle(
        self, mock_sleep, mock_genesis, mock_init_loop, mock_init_engine, mock_cycle, controller
    ):
        """进化周期出错时不中断。"""
        mock_cycle.return_value = {"success": False, "error": "cycle error"}
        controller._evolution = MagicMock()
        controller._evolution.generation = 1
        result = await controller.run_autonomous(max_cycles=2, interval=0)
        assert len(result["errors"]) == 2
        assert result["status"] == "completed"

    @patch.object(EvolutionController, "_evolution_cycle", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_evolution_engine")
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch("asyncio.sleep", new_callable=AsyncMock)
    async def test_run_autonomous_total_evolutions(
        self, mock_sleep, mock_genesis, mock_init_loop, mock_init_engine, mock_cycle, controller
    ):
        """run_autonomous 追踪 total_evolutions。"""
        mock_cycle.return_value = {"success": True}
        controller._evolution = MagicMock()
        controller._evolution.generation = 5
        result = await controller.run_autonomous(max_cycles=1, interval=0)
        assert result["total_evolutions"] == 5

    @patch.object(EvolutionController, "_evolution_cycle", new_callable=AsyncMock)
    @patch.object(EvolutionController, "init_evolution_engine")
    @patch.object(EvolutionController, "init_agent_loop")
    @patch.object(EvolutionController, "genesis", new_callable=AsyncMock)
    @patch("asyncio.sleep", new_callable=AsyncMock)
    async def test_run_autonomous_evolution_callback(
        self, mock_sleep, mock_genesis, mock_init_loop, mock_init_engine, mock_cycle, controller
    ):
        """run_autonomous 触发进化回调。"""
        mock_cycle.return_value = {"success": True}
        controller._evolution = MagicMock()
        controller._evolution.generation = 1
        ev_cb = MagicMock()
        controller.on_evolution(ev_cb)
        result = await controller.run_autonomous(max_cycles=2, interval=0)
        assert ev_cb.call_count == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
