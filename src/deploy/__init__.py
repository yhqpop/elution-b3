"""Elution 部署模块 — Deployment Module.

Phase 9: 真实部署集成
- logging_config: 结构化日志系统
- health_check: 健康检查系统
- bootstrap: 启动引导与环境验证
"""

from .logging_config import (
    LoggingConfig,
    JsonFormatter,
    ColoredConsoleFormatter,
    setup_logging,
    get_logger,
    log_to_temp,
)
from .health_check import (
    HealthStatus,
    ComponentCheck,
    HealthChecker,
    DiskUsageCheck,
    MemoryUsageCheck,
    PortCheck,
    FilePermissionCheck,
    ProcessHealthMonitor,
    health_report,
)
from .bootstrap import (
    BootstrapConfig,
    Bootstrap,
    BootstrapError,
    bootstrap,
)

__all__ = [
    # 结构化日志
    "LoggingConfig",
    "JsonFormatter",
    "ColoredConsoleFormatter",
    "setup_logging",
    "get_logger",
    "log_to_temp",
    # 健康检查
    "HealthStatus",
    "ComponentCheck",
    "HealthChecker",
    "DiskUsageCheck",
    "MemoryUsageCheck",
    "PortCheck",
    "FilePermissionCheck",
    "ProcessHealthMonitor",
    "health_report",
    # 启动引导
    "BootstrapConfig",
    "Bootstrap",
    "BootstrapError",
    "bootstrap",
]
