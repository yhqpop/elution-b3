"""Elution 部署管理器 — Deployment Manager.

参考 Hermes gateway/restart.py 和 gateway/status.py 的部署与状态管理模式,提供:
1. 部署生命周期管理 (启动/停止/重启)
2. 部署配置与状态持久化
3. 优雅关闭与信号处理
4. 部署状态查询与报告

架构:
- DeployStatus: 部署状态枚举
- DeployConfig: 部署配置数据类
- DeploymentManager: 部署管理器主类
- DeployError: 自定义异常
- deploy(): 便捷入口函数
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, List, Optional


# ============================================================================
# 部署状态枚举
# ============================================================================


class DeployStatus(str, Enum):
    """部署状态枚举.

    状态转换:
    PENDING -> STARTING -> RUNNING -> STOPPING -> STOPPED
                            |-> ERROR
                            |-> CRASHED
    """

    PENDING = "pending"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"
    CRASHED = "crashed"

    def can_transition_to(self, target: "DeployStatus") -> bool:
        """检查状态转换是否合法.

        Args:
            target: 目标状态

        Returns:
            转换是否合法
        """
        valid_transitions: ClassVar[Dict[str, List[str]]] = {
            "pending": ["starting", "error", "stopped"],
            "starting": ["running", "error", "crashed", "stopped"],
            "running": ["stopping", "error", "crashed"],
            "stopping": ["stopped", "error"],
            "stopped": ["starting", "stopped"],
            "error": ["starting", "stopped"],
            "crashed": ["starting", "stopped"],
        }
        return target.value in valid_transitions.get(self.value, [])


# ============================================================================
# 部署异常
# ============================================================================


class DeployError(Exception):
    """部署异常."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        self.details = details or {}
        super().__init__(message)


# ============================================================================
# 部署事件
# ============================================================================


@dataclass
class DeployEvent:
    """部署事件记录.

    Attributes:
        event_type: 事件类型 (status_change, log, error, metric)
        timestamp: 事件时间戳
        details: 事件详情
    """

    event_type: str
    timestamp: str
    details: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def now(event_type: str, **kwargs: Any) -> "DeployEvent":
        """创建当前时间的事件.

        Args:
            event_type: 事件类型
            **kwargs: 事件详情

        Returns:
            新事件实例
        """
        return DeployEvent(
            event_type=event_type,
            timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
            details=kwargs,
        )


# ============================================================================
# 部署配置
# ============================================================================


@dataclass
class DeployConfig:
    """部署配置数据类.

    Attributes:
        name: 部署名称
        home_dir: Elution 主目录
        log_dir: 日志目录
        data_dir: 数据目录
        pid_file: PID 文件路径
        status_file: 状态文件路径
        config_path: 配置文件路径
        port: 服务端口 (0 = 不监听)
        host: 监听地址
        max_restart_count: 最大自动重启次数
        restart_delay_seconds: 重启延迟 (秒)
        graceful_timeout: 优雅关闭超时 (秒)
    """

    name: str = "elution"
    home_dir: str = field(default_factory=lambda: str(Path.home() / ".elution"))
    log_dir: str = ""
    data_dir: str = ""
    pid_file: str = ""
    status_file: str = ""
    config_path: str = ""
    port: int = 0
    host: str = "127.0.0.1"
    max_restart_count: int = 3
    restart_delay_seconds: float = 1.0
    graceful_timeout: float = 30.0

    def __post_init__(self) -> None:
        """初始化后处理: 设置默认路径."""
        home = Path(self.home_dir)
        if not self.log_dir:
            self.log_dir = str(home / "logs")
        if not self.data_dir:
            self.data_dir = str(home / "data")
        if not self.pid_file:
            self.pid_file = str(home / "elution.pid")
        if not self.status_file:
            self.status_file = str(home / "deploy_status.json")
        if not self.config_path:
            self.config_path = str(home / "config.yaml")


# ============================================================================
# 部署状态快照
# ============================================================================


@dataclass
class DeployState:
    """部署状态快照.

    Attributes:
        status: 当前部署状态
        started_at: 启动时间 (ISO 格式)
        uptime_seconds: 运行时间 (秒)
        restart_count: 重启次数
        error_message: 最后错误消息
        event_count: 事件总数
    """

    status: DeployStatus
    started_at: Optional[str] = None
    uptime_seconds: float = 0.0
    restart_count: int = 0
    error_message: Optional[str] = None
    event_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典.

        Returns:
            状态字典
        """
        return {
            "status": self.status.value,
            "started_at": self.started_at,
            "uptime_seconds": round(self.uptime_seconds, 2),
            "restart_count": self.restart_count,
            "error_message": self.error_message,
            "event_count": self.event_count,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DeployState":
        """从字典恢复状态.

        Args:
            data: 状态字典

        Returns:
            DeployState 实例
        """
        return cls(
            status=DeployStatus(data.get("status", "stopped")),
            started_at=data.get("started_at"),
            uptime_seconds=data.get("uptime_seconds", 0.0),
            restart_count=data.get("restart_count", 0),
            error_message=data.get("error_message"),
            event_count=data.get("event_count", 0),
        )


# ============================================================================
# 部署管理器
# ============================================================================


class DeploymentManager:
    """部署管理器.

    负责 Elution 服务的完整生命周期管理:
    - 启动/停止/重启
    - 状态持久化
    - 事件记录
    - 自动重启
    - 优雅关闭

    使用示例:
        config = DeployConfig(name="my-elution")
        manager = DeploymentManager(config)
        manager.start()
        # ...
        manager.stop()
    """

    def __init__(self, config: Optional[DeployConfig] = None) -> None:
        """初始化部署管理器.

        Args:
            config: 部署配置 (默认使用 DeployConfig 默认值)
        """
        self.config = config or DeployConfig()
        self._current_status = DeployStatus.PENDING
        self._events: List[DeployEvent] = []
        self._hooks: Dict[str, List[Callable]] = {
            "on_start": [],
            "on_stop": [],
            "on_restart": [],
            "on_error": [],
        }
        self._started_at: Optional[datetime] = None
        self._process: Optional[asyncio.subprocess.Process] = None
        self._running = False
        self._restart_count = 0

        # 加载持久化状态
        self._load_state()

    @property
    def status(self) -> DeployStatus:
        """当前部署状态."""
        return self._current_status

    @property
    def restart_count(self) -> int:
        """当前重启次数."""
        return self._restart_count

    @property
    def uptime(self) -> float:
        """运行时间 (秒)."""
        if self._started_at is None:
            return 0.0
        return (datetime.now(timezone.utc) - self._started_at).total_seconds()

    @property
    def event_log(self) -> List[DeployEvent]:
        """事件日志副本."""
        return list(self._events)

    def _set_status(self, new_status: DeployStatus) -> None:
        """设置部署状态 (含转换检查).

        Args:
            new_status: 新状态

        Raises:
            DeployError: 状态转换不合法时抛出
        """
        if not self._current_status.can_transition_to(new_status):
            raise DeployError(
                f"无效状态转换: {self._current_status.value} -> {new_status.value}"
            )
        old_status = self._current_status
        self._current_status = new_status
        self._add_event("status_change", from_status=old_status.value, to_status=new_status.value)
        self._save_state()

    def _add_event(self, event_type: str, **kwargs: Any) -> DeployEvent:
        """添加事件记录.

        Args:
            event_type: 事件类型
            **kwargs: 事件详情

        Returns:
            新事件实例
        """
        event = DeployEvent.now(event_type, **kwargs)
        self._events.append(event)
        return event

    def _save_state(self) -> None:
        """持久化部署状态."""
        state_file = Path(self.config.status_file)
        try:
            state_file.parent.mkdir(parents=True, exist_ok=True)
            state = self.get_state()
            state_file.write_text(json.dumps(state.to_dict(), indent=2), encoding="utf-8")
        except OSError:
            pass  # 静默失败,不影响主流程

    def _load_state(self) -> None:
        """加载持久化部署状态."""
        state_file = Path(self.config.status_file)
        if state_file.exists():
            try:
                data = json.loads(state_file.read_text(encoding="utf-8"))
                saved = DeployState.from_dict(data)
                self._restart_count = saved.restart_count
                # 恢复为 STOPPED 状态 (进程不存活)
                self._current_status = DeployStatus.STOPPED
            except (json.JSONDecodeError, OSError, ValueError):
                pass

    def register_hook(self, hook_name: str, callback: Callable) -> None:
        """注册生命周期钩子.

        Args:
            hook_name: 钩子名称 (on_start, on_stop, on_restart, on_error)
            callback: 回调函数
        """
        if hook_name not in self._hooks:
            raise DeployError(f"未知的钩子名称: {hook_name}")
        self._hooks[hook_name].append(callback)

    def _call_hooks(self, hook_name: str, **kwargs: Any) -> None:
        """调用指定钩子的所有回调.

        Args:
            hook_name: 钩子名称
            **kwargs: 传递给回调的参数
        """
        for callback in self._hooks.get(hook_name, []):
            try:
                result = callback(**kwargs)
                # 如果是协程,不 await (同步上下文)
            except Exception as e:
                self._add_event("hook_error", hook=hook_name, error=str(e))

    def start(self) -> DeployState:
        """启动部署.

        Returns:
            当前部署状态快照

        Raises:
            DeployError: 启动失败时抛出
        """
        try:
            self._set_status(DeployStatus.STARTING)
            self._started_at = datetime.now(timezone.utc)

            # 写入 PID 文件
            self._write_pid()

            # 调用 on_start 钩子
            self._call_hooks("on_start")

            self._set_status(DeployStatus.RUNNING)
            self._running = True

            self._add_event("deploy_started", name=self.config.name)
            return self.get_state()

        except DeployError:
            raise
        except Exception as e:
            self._set_status(DeployStatus.ERROR)
            self._add_event("deploy_failed", error=str(e))
            raise DeployError(f"部署启动失败: {e}")

    def stop(self) -> DeployState:
        """停止部署.

        Returns:
            当前部署状态快照

        Raises:
            DeployError: 停止失败时抛出
        """
        if self._current_status in (DeployStatus.STOPPED, DeployStatus.PENDING):
            return self.get_state()

        try:
            self._set_status(DeployStatus.STOPPING)

            # 调用 on_stop 钩子
            self._call_hooks("on_stop")

            self._running = False
            self._set_status(DeployStatus.STOPPED)

            # 清理 PID 文件
            self._cleanup_pid()

            self._add_event("deploy_stopped", name=self.config.name)
            return self.get_state()

        except DeployError:
            raise
        except Exception as e:
            self._add_event("stop_failed", error=str(e))
            self._current_status = DeployStatus.ERROR
            raise DeployError(f"部署停止失败: {e}")

    def restart(self) -> DeployState:
        """重启部署.

        Returns:
            当前部署状态快照

        Raises:
            DeployError: 重启失败时抛出
        """
        if self._restart_count >= self.config.max_restart_count:
            self._set_status(DeployStatus.ERROR)
            raise DeployError(
                f"已达到最大重启次数: {self.config.max_restart_count}",
                details={"restart_count": self._restart_count},
            )

        self.stop()
        self._restart_count += 1

        # 调用 on_restart 钩子
        self._call_hooks("on_restart", restart_count=self._restart_count)

        # 重启延迟
        if self.config.restart_delay_seconds > 0:
            time.sleep(self.config.restart_delay_seconds)

        self._add_event("deploy_restarting", restart_count=self._restart_count)
        return self.start()

    def get_state(self) -> DeployState:
        """获取当前部署状态快照.

        Returns:
            DeployState 实例
        """
        return DeployState(
            status=self._current_status,
            started_at=self._started_at.isoformat() if self._started_at else None,
            uptime_seconds=self.uptime,
            restart_count=self._restart_count,
            error_message=self._events[-1].details.get("error") if self._events else None,
            event_count=len(self._events),
        )

    def _write_pid(self) -> None:
        """写入 PID 文件."""
        try:
            pid_file = Path(self.config.pid_file)
            pid_file.parent.mkdir(parents=True, exist_ok=True)
            pid_file.write_text(str(os.getpid()))
        except OSError:
            pass

    def _cleanup_pid(self) -> None:
        """清理 PID 文件."""
        try:
            pid_file = Path(self.config.pid_file)
            if pid_file.exists():
                pid_file.unlink()
        except OSError:
            pass

    def is_running(self) -> bool:
        """检查部署是否正在运行.

        Returns:
            是否运行中
        """
        return self._current_status == DeployStatus.RUNNING and self._running

    def get_recent_events(self, count: int = 20) -> List[DeployEvent]:
        """获取最近 N 条事件.

        Args:
            count: 事件数量 (默认 20)

        Returns:
            最近事件列表
        """
        return list(self._events[-count:])

    def clear_events(self) -> int:
        """清空事件日志.

        Returns:
            清空的事件数量
        """
        count = len(self._events)
        self._events.clear()
        return count

    def status_report(self) -> Dict[str, Any]:
        """生成部署状态报告.

        Returns:
            状态报告字典
        """
        state = self.get_state()
        return {
            "name": self.config.name,
            "state": state.to_dict(),
            "config": {
                "home_dir": self.config.home_dir,
                "host": self.config.host,
                "port": self.config.port,
                "max_restart_count": self.config.max_restart_count,
            },
            "recent_events": [
                {
                    "type": e.event_type,
                    "timestamp": e.timestamp,
                    "details": e.details,
                }
                for e in self.get_recent_events(10)
            ],
        }


# ============================================================================
# 便捷入口函数
# ============================================================================


def deploy(name: str = "elution", config: Optional[DeployConfig] = None) -> DeploymentManager:
    """便捷部署入口函数.

    创建并启动部署管理器.

    Args:
        name: 部署名称
        config: 部署配置 (可选)

    Returns:
        已启动的 DeploymentManager 实例
    """
    if config is None:
        config = DeployConfig(name=name)
    elif config.name == "elution":
        config.name = name

    manager = DeploymentManager(config)
    manager.start()
    return manager
