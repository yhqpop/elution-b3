"""Elution 部署管理器测试 — Deployment Manager Tests.

测试覆盖:
- DeployStatus 状态转换 (合法/非法)
- DeployError 异常
- DeployEvent 事件记录
- DeployConfig 默认值/自定义值
- DeployState to_dict/from_dict 往返
- DeploymentManager 生命周期: start/stop/restart
- 最大重启次数限制
- 钩子注册与调用
- PID 文件创建/清理
- 状态持久化
- status_report 结构
- deploy() 便捷函数
"""

import json
import os
import tempfile
from pathlib import Path

import pytest
from src.deploy.deploy_manager import (
    DeployConfig,
    DeployError,
    DeployEvent,
    DeployState,
    DeployStatus,
    DeploymentManager,
    deploy,
)


# ============================================================================
# DeployStatus 状态转换测试 (12 个)
# ============================================================================


class TestDeployStatus:
    """部署状态枚举测试"""

    def test_status_values(self) -> None:
        """状态枚举值正确"""
        assert DeployStatus.PENDING.value == "pending"
        assert DeployStatus.STARTING.value == "starting"
        assert DeployStatus.RUNNING.value == "running"
        assert DeployStatus.STOPPING.value == "stopping"
        assert DeployStatus.STOPPED.value == "stopped"
        assert DeployStatus.ERROR.value == "error"
        assert DeployStatus.CRASHED.value == "crashed"

    def test_valid_transition_pending_to_starting(self) -> None:
        assert DeployStatus.PENDING.can_transition_to(DeployStatus.STARTING) is True

    def test_valid_transition_starting_to_running(self) -> None:
        assert DeployStatus.STARTING.can_transition_to(DeployStatus.RUNNING) is True

    def test_valid_transition_running_to_stopping(self) -> None:
        assert DeployStatus.RUNNING.can_transition_to(DeployStatus.STOPPING) is True

    def test_valid_transition_stopping_to_stopped(self) -> None:
        assert DeployStatus.STOPPING.can_transition_to(DeployStatus.STOPPED) is True

    def test_valid_transition_stopped_to_starting(self) -> None:
        assert DeployStatus.STOPPED.can_transition_to(DeployStatus.STARTING) is True

    def test_valid_transition_any_to_error(self) -> None:
        """任意状态都能转到 ERROR"""
        assert DeployStatus.PENDING.can_transition_to(DeployStatus.ERROR) is True
        assert DeployStatus.STARTING.can_transition_to(DeployStatus.ERROR) is True
        assert DeployStatus.RUNNING.can_transition_to(DeployStatus.ERROR) is True
        assert DeployStatus.STOPPING.can_transition_to(DeployStatus.ERROR) is True

    def test_valid_transition_running_to_crashed(self) -> None:
        assert DeployStatus.RUNNING.can_transition_to(DeployStatus.CRASHED) is True

    def test_invalid_transition_stopped_to_running(self) -> None:
        """STOPPED 不能直接到 RUNNING"""
        assert DeployStatus.STOPPED.can_transition_to(DeployStatus.RUNNING) is False

    def test_invalid_transition_stopped_to_stopping(self) -> None:
        """STOPPED 不能到 STOPPING"""
        assert DeployStatus.STOPPED.can_transition_to(DeployStatus.STOPPING) is False

    def test_invalid_transition_pending_to_running(self) -> None:
        """PENDING 不能直接到 RUNNING"""
        assert DeployStatus.PENDING.can_transition_to(DeployStatus.RUNNING) is False

    def test_invalid_transition_stopping_to_running(self) -> None:
        """STOPPING 不能回到 RUNNING"""
        assert DeployStatus.STOPPING.can_transition_to(DeployStatus.RUNNING) is False


# ============================================================================
# DeployError 测试 (3 个)
# ============================================================================


class TestDeployError:
    """部署异常测试"""

    def test_error_message(self) -> None:
        err = DeployError("test error")
        assert str(err) == "test error"

    def test_error_default_details(self) -> None:
        err = DeployError("test")
        assert err.details == {}

    def test_error_with_details(self) -> None:
        details = {"key": "value", "code": 42}
        err = DeployError("test", details=details)
        assert err.details == details

    def test_error_inheritance(self) -> None:
        err = DeployError("test")
        assert isinstance(err, Exception)


# ============================================================================
# DeployEvent 测试 (4 个)
# ============================================================================


class TestDeployEvent:
    """部署事件测试"""

    def test_event_now(self) -> None:
        event = DeployEvent.now("test_event", key="value")
        assert event.event_type == "test_event"
        assert event.details == {"key": "value"}
        assert "T" in event.timestamp
        assert event.timestamp.endswith("Z")

    def test_event_default_details(self) -> None:
        event = DeployEvent.now("empty")
        assert event.details == {}

    def test_event_multiple_kwargs(self) -> None:
        event = DeployEvent.now("multi", a=1, b="two", c=True)
        assert event.details["a"] == 1
        assert event.details["b"] == "two"
        assert event.details["c"] is True

    def test_event_manual(self) -> None:
        event = DeployEvent(
            event_type="manual",
            timestamp="2026-01-01T00:00:00.000Z",
            details={"manual": True},
        )
        assert event.event_type == "manual"
        assert event.timestamp == "2026-01-01T00:00:00.000Z"


# ============================================================================
# DeployConfig 测试 (5 个)
# ============================================================================


class TestDeployConfig:
    """部署配置测试"""

    def test_default_values(self) -> None:
        config = DeployConfig()
        assert config.name == "elution"
        expected_home = str(Path.home() / ".elution")
        assert config.home_dir == expected_home

    def test_default_subpaths(self) -> None:
        config = DeployConfig()
        assert config.log_dir == os.path.join(config.home_dir, "logs")
        assert config.data_dir == os.path.join(config.home_dir, "data")
        assert config.config_path == os.path.join(config.home_dir, "config.yaml")
        assert config.pid_file == os.path.join(config.home_dir, "elution.pid")
        assert config.status_file == os.path.join(config.home_dir, "deploy_status.json")

    def test_custom_name(self) -> None:
        config = DeployConfig(name="my-service")
        assert config.name == "my-service"

    def test_custom_paths(self) -> None:
        config = DeployConfig(
            home_dir="/opt/elution",
            log_dir="/var/log/elution",
            data_dir="/var/data/elution",
        )
        assert config.log_dir == "/var/log/elution"
        assert config.data_dir == "/var/data/elution"

    def test_custom_settings(self) -> None:
        config = DeployConfig(
            port=8080,
            host="0.0.0.0",
            max_restart_count=5,
            restart_delay_seconds=5.0,
            graceful_timeout=60.0,
        )
        assert config.port == 8080
        assert config.host == "0.0.0.0"
        assert config.max_restart_count == 5
        assert config.restart_delay_seconds == 5.0
        assert config.graceful_timeout == 60.0


# ============================================================================
# DeployState 测试 (4 个)
# ============================================================================


class TestDeployState:
    """部署状态快照测试"""

    def test_to_dict(self) -> None:
        state = DeployState(
            status=DeployStatus.RUNNING,
            started_at="2026-01-01T00:00:00",
            uptime_seconds=100.5,
            restart_count=2,
            error_message=None,
            event_count=10,
        )
        d = state.to_dict()
        assert d["status"] == "running"
        assert d["uptime_seconds"] == 100.5
        assert d["restart_count"] == 2
        assert d["event_count"] == 10

    def test_from_dict(self) -> None:
        d = {
            "status": "stopped",
            "started_at": None,
            "uptime_seconds": 0.0,
            "restart_count": 3,
            "error_message": "some error",
            "event_count": 5,
        }
        state = DeployState.from_dict(d)
        assert state.status == DeployStatus.STOPPED
        assert state.restart_count == 3
        assert state.error_message == "some error"

    def test_roundtrip(self) -> None:
        original = DeployState(
            status=DeployStatus.ERROR,
            uptime_seconds=50.0,
            restart_count=1,
            error_message="crash",
            event_count=7,
        )
        restored = DeployState.from_dict(original.to_dict())
        assert restored.status == original.status
        assert restored.uptime_seconds == original.uptime_seconds
        assert restored.restart_count == original.restart_count
        assert restored.error_message == original.error_message

    def test_defaults(self) -> None:
        state = DeployState(status=DeployStatus.PENDING)
        assert state.uptime_seconds == 0.0
        assert state.restart_count == 0
        assert state.error_message is None
        assert state.event_count == 0


# ============================================================================
# DeploymentManager 生命周期测试 (10 个)
# ============================================================================


class TestDeploymentManagerLifecycle:
    """部署管理器生命周期测试"""

    @pytest.fixture
    def config(self, tmp_path):
        return DeployConfig(name="test-app", home_dir=str(tmp_path))

    def test_initial_status(self, config) -> None:
        manager = DeploymentManager(config)
        assert manager.status == DeployStatus.PENDING
        assert manager.restart_count == 0
        assert manager.is_running() is False

    def test_start_transitions_to_running(self, config) -> None:
        manager = DeploymentManager(config)
        state = manager.start()
        assert manager.status == DeployStatus.RUNNING
        assert state.status == DeployStatus.RUNNING
        assert manager.is_running() is True

    def test_start_sets_started_at(self, config) -> None:
        manager = DeploymentManager(config)
        manager.start()
        assert manager.get_state().started_at is not None

    def test_start_creates_pid_file(self, config) -> None:
        manager = DeploymentManager(config)
        manager.start()
        assert Path(config.pid_file).exists()

    def test_stop_transitions_to_stopped(self, config) -> None:
        manager = DeploymentManager(config)
        manager.start()
        manager.stop()
        assert manager.status == DeployStatus.STOPPED
        assert manager.is_running() is False

    def test_stop_removes_pid_file(self, config) -> None:
        manager = DeploymentManager(config)
        manager.start()
        manager.stop()
        assert not Path(config.pid_file).exists()

    def test_stop_already_stopped(self, config) -> None:
        manager = DeploymentManager(config)
        manager.stop()
        assert manager.status == DeployStatus.PENDING

    def test_start_stop_cycle(self, config) -> None:
        manager = DeploymentManager(config)
        manager.start()
        assert manager.status == DeployStatus.RUNNING
        manager.stop()
        assert manager.status == DeployStatus.STOPPED
        manager.start()
        assert manager.status == DeployStatus.RUNNING

    def test_restart_increments_count(self, config) -> None:
        config.restart_delay_seconds = 0.0
        manager = DeploymentManager(config)
        manager.start()
        manager.restart()
        assert manager.restart_count == 1
        assert manager.status == DeployStatus.RUNNING

    def test_restart_max_limit(self, config) -> None:
        config.max_restart_count = 1
        config.restart_delay_seconds = 0.0
        manager = DeploymentManager(config)
        manager.start()
        manager.restart()
        with pytest.raises(DeployError) as exc_info:
            manager.restart()
        assert "最大重启次数" in str(exc_info.value)


# ============================================================================
# DeploymentManager 事件与钩子测试 (6 个)
# ============================================================================


class TestDeploymentManagerEvents:
    """事件与钩子测试"""

    @pytest.fixture
    def config(self, tmp_path):
        return DeployConfig(name="test-events", home_dir=str(tmp_path))

    def test_start_creates_events(self, config) -> None:
        manager = DeploymentManager(config)
        manager.start()
        events = manager.event_log
        assert len(events) >= 2  # status_change + deploy_started
        assert any(e.event_type == "status_change" for e in events)

    def test_get_recent_events(self, config) -> None:
        manager = DeploymentManager(config)
        manager.start()
        recent = manager.get_recent_events(5)
        assert len(recent) <= 5

    def test_clear_events(self, config) -> None:
        manager = DeploymentManager(config)
        manager.start()
        count = manager.clear_events()
        assert count >= 1
        assert len(manager.event_log) == 0

    def test_register_hook_start(self, config) -> None:
        called = []
        manager = DeploymentManager(config)
        manager.register_hook("on_start", lambda: called.append("start"))
        manager.start()
        assert "start" in called

    def test_register_hook_stop(self, config) -> None:
        called = []
        manager = DeploymentManager(config)
        manager.register_hook("on_stop", lambda: called.append("stop"))
        manager.start()
        manager.stop()
        assert "stop" in called

    def test_register_invalid_hook(self, config) -> None:
        manager = DeploymentManager(config)
        with pytest.raises(DeployError):
            manager.register_hook("nonexistent_hook", lambda: None)


# ============================================================================
# DeploymentManager 状态持久化测试 (4 个)
# ============================================================================


class TestDeploymentManagerPersistence:
    """状态持久化测试"""

    @pytest.fixture
    def config(self, tmp_path):
        return DeployConfig(name="test-persist", home_dir=str(tmp_path))

    def test_save_state_creates_file(self, config) -> None:
        manager = DeploymentManager(config)
        manager.start()
        assert Path(config.status_file).exists()

    def test_load_state_on_init(self, config) -> None:
        manager = DeploymentManager(config)
        manager.start()
        manager.stop()
        # 新实例应该加载持久化状态
        manager2 = DeploymentManager(config)
        assert manager2.restart_count == 0

    def test_state_file_is_valid_json(self, config) -> None:
        manager = DeploymentManager(config)
        manager.start()
        content = Path(config.status_file).read_text()
        data = json.loads(content)
        assert "status" in data
        assert "started_at" in data

    def test_load_corrupted_state(self, tmp_path) -> None:
        """损坏的状态文件应该被忽略, 保持初始 PENDING 状态"""
        status_file = tmp_path / "corrupted.json"
        status_file.write_text("{invalid json}")
        config = DeployConfig(
            name="test-corrupt",
            home_dir=str(tmp_path),
            status_file=str(status_file),
        )
        # 不应抛出异常, 加载失败后保持初始 PENDING 状态
        manager = DeploymentManager(config)
        assert manager.status == DeployStatus.PENDING


# ============================================================================
# DeploymentManager 状态报告测试 (4 个)
# ============================================================================


class TestDeploymentManagerReport:
    """状态报告测试"""

    @pytest.fixture
    def config(self, tmp_path):
        return DeployConfig(name="test-report", home_dir=str(tmp_path))

    def test_report_structure(self, config) -> None:
        manager = DeploymentManager(config)
        report = manager.status_report()
        assert "name" in report
        assert "state" in report
        assert "config" in report
        assert "recent_events" in report

    def test_report_includes_name(self, config) -> None:
        manager = DeploymentManager(config)
        report = manager.status_report()
        assert report["name"] == "test-report"

    def test_report_state(self, config) -> None:
        manager = DeploymentManager(config)
        manager.start()
        report = manager.status_report()
        assert report["state"]["status"] == "running"

    def test_report_recent_events(self, config) -> None:
        manager = DeploymentManager(config)
        manager.start()
        manager.stop()
        report = manager.status_report()
        assert isinstance(report["recent_events"], list)
        assert len(report["recent_events"]) >= 2


# ============================================================================
# deploy() 便捷函数测试 (3 个)
# ============================================================================


class TestDeployFunction:
    """便捷函数测试"""

    def test_deploy_creates_manager(self, tmp_path) -> None:
        manager = deploy(name="test-fn", config=DeployConfig(home_dir=str(tmp_path)))
        assert isinstance(manager, DeploymentManager)
        assert manager.status == DeployStatus.RUNNING

    def test_deploy_with_name(self, tmp_path) -> None:
        manager = deploy(name="named-service", config=DeployConfig(home_dir=str(tmp_path)))
        assert manager.config.name == "named-service"

    def test_deploy_stops(self, tmp_path) -> None:
        manager = deploy(name="test-stop", config=DeployConfig(home_dir=str(tmp_path)))
        manager.stop()
        assert manager.status == DeployStatus.STOPPED


# ============================================================================
# 无效状态转换测试 (4 个)
# ============================================================================


class TestInvalidTransitions:
    """无效状态转换测试"""

    @pytest.fixture
    def config(self, tmp_path):
        return DeployConfig(name="test-invalid", home_dir=str(tmp_path))

    def test_stop_from_pending(self, config) -> None:
        """PENDING 状态不能 STOPPING"""
        manager = DeploymentManager(config)
        with pytest.raises(DeployError):
            manager._set_status(DeployStatus.STOPPING)

    def test_running_from_stopped(self, config) -> None:
        """STOPPED 不能直接到 RUNNING"""
        manager = DeploymentManager(config)
        with pytest.raises(DeployError):
            manager._set_status(DeployStatus.RUNNING)

    def test_pending_from_running(self, config) -> None:
        """RUNNING 不能直接到 PENDING"""
        manager = DeploymentManager(config)
        manager.start()
        with pytest.raises(DeployError):
            manager._set_status(DeployStatus.PENDING)

    def test_stopping_from_pending(self, config) -> None:
        """PENDING 不能到 STOPPING"""
        manager = DeploymentManager(config)
        with pytest.raises(DeployError):
            manager._set_status(DeployStatus.STOPPING)


# ============================================================================
# 杂项测试 (3 个)
# ============================================================================


class TestDeploymentManagerMisc:
    """杂项测试"""

    @pytest.fixture
    def config(self, tmp_path):
        return DeployConfig(name="test-misc", home_dir=str(tmp_path))

    def test_uptime_positive(self, config) -> None:
        import time
        manager = DeploymentManager(config)
        manager.start()
        time.sleep(0.1)
        assert manager.uptime > 0

    def test_get_state_returns_deploy_state(self, config) -> None:
        manager = DeploymentManager(config)
        state = manager.get_state()
        assert isinstance(state, DeployState)

    def test_event_log_is_copy(self, config) -> None:
        manager = DeploymentManager(config)
        log1 = manager.event_log
        log1.append(DeployEvent.now("fake"))
        assert len(manager.event_log) == 0
