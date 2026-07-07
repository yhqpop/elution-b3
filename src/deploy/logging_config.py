"""Elution 结构化日志系统 — Structured Logging System.

参考 Hermes gateway 的日志配置模式,提供:
1. JSON 结构化日志输出 (便于日志采集和分析)
2. 控制台彩色格式化 (便于本地调试)
3. 自动轮转文件 Handler (防止日志无限增长)
4. 临时内存日志捕获 (用于测试)

架构:
- LoggingConfig: 日志配置数据类
- JsonFormatter: JSON 格式日志输出
- ColoredConsoleFormatter: 彩色控制台输出
- setup_logging(): 全局日志初始化
- get_logger(): 获取命名 logger
- log_to_temp(): 临时内存日志捕获 context manager
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional


# ============================================================================
# 配置数据类
# ============================================================================


@dataclass
class LoggingConfig:
    """日志配置数据类.

    Attributes:
        level: 日志级别 (默认 INFO)
        log_dir: 日志目录 (默认 ~/.elution/logs/)
        max_file_size_mb: 日志文件最大大小 (默认 100MB)
        backup_count: 保留的备份文件数 (默认 5)
        format: 日志格式 (默认 "json", 可选 "plain")
        enable_console: 是否启用控制台输出 (默认 True)
        enable_file: 是否启用文件输出 (默认 True)
        console_level: 控制台日志级别 (默认 None, 同 level)
    """

    level: str = "INFO"
    log_dir: str = field(default_factory=lambda: str(Path.home() / ".elution" / "logs"))
    max_file_size_mb: int = 100
    backup_count: int = 5
    format: str = "json"
    enable_console: bool = True
    enable_file: bool = True
    console_level: Optional[str] = None

    def __post_init__(self) -> None:
        """初始化后处理: 规范化级别名称."""
        self.level = self.level.upper()
        if self.console_level is not None:
            self.console_level = self.console_level.upper()


# ============================================================================
# JSON 日志格式化器
# ============================================================================


class JsonFormatter(logging.Formatter):
    """JSON 结构化日志格式化器.

    输出格式:
    {
        "timestamp": "2024-01-01T00:00:00.000Z",
        "level": "INFO",
        "logger": "elution.module",
        "message": "log message",
        "extra": {"key": "value"}
    }

    线程安全,支持额外 key-value 字段.
    """

    def __init__(self, indent: Optional[int] = None) -> None:
        """初始化 JSON 格式化器.

        Args:
            indent: JSON 缩进 (默认 None = 单行紧凑格式)
        """
        super().__init__()
        self._indent = indent
        self._lock = threading.Lock()

    def format(self, record: logging.LogRecord) -> str:
        """格式化日志记录为 JSON 字符串.

        Args:
            record: 日志记录对象

        Returns:
            JSON 格式的日志字符串
        """
        with self._lock:
            # 构建基础字段
            log_entry: Dict[str, Any] = {
                "timestamp": self._format_timestamp(record),
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage(),
            }

            # 添加额外字段 (从 record 中提取非标准属性)
            extra = self._extract_extra(record)
            if extra:
                log_entry["extra"] = extra

            # 添加异常信息
            if record.exc_info and record.exc_info[0] is not None:
                log_entry["exception"] = self.formatException(record.exc_info)

            # 添加堆栈信息
            if record.stack_info:
                log_entry["stack"] = self.formatStack(record.stack_info)

            # 添加调用位置信息
            log_entry["location"] = {
                "file": record.filename,
                "line": record.lineno,
                "function": record.funcName,
            }

            return json.dumps(log_entry, ensure_ascii=False, indent=self._indent, default=str)

    def _format_timestamp(self, record: logging.LogRecord) -> str:
        """格式化时间戳为 ISO 8601.

        Args:
            record: 日志记录对象

        Returns:
            ISO 8601 格式的时间戳字符串
        """
        dt = datetime.fromtimestamp(record.created)
        return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

    def _extract_extra(self, record: logging.LogRecord) -> Dict[str, Any]:
        """从记录中提取额外字段.

        排除 logging.LogRecord 的标准属性,保留用户自定义的额外字段.

        Args:
            record: 日志记录对象

        Returns:
            额外字段字典
        """
        # logging.LogRecord 的标准属性
        standard_attrs = {
            "args", "exc_info", "exc_text", "stack_info",
            "message", "msg", "name", "levelno", "levelname",
            "created", "filename", "funcName", "lineno",
            "module", "msecs", "pathname", "process", "processName",
            "relativeCreated", "thread", "threadName", "taskName",
            "getMessage", "exc_text",
        }
        extra: Dict[str, Any] = {}
        for key, value in record.__dict__.items():
            if key not in standard_attrs and not key.startswith("_"):
                extra[key] = value
        return extra


# ============================================================================
# 彩色控制台格式化器
# ============================================================================


class ColoredConsoleFormatter(logging.Formatter):
    """彩色控制台日志格式化器.

    颜色映射:
    - DEBUG: 白色 (37)
    - INFO:  绿色 (32)
    - WARNING: 黄色 (33)
    - ERROR: 红色 (31)
    - CRITICAL: 红色加粗 (1;31)

    输出格式: [时间] [级别] logger: 消息
    """

    # ANSI 颜色代码映射
    COLORS = {
        "DEBUG": "\033[37m",      # 白色
        "INFO": "\033[32m",       # 绿色
        "WARNING": "\033[33m",    # 黄色
        "ERROR": "\033[31m",      # 红色
        "CRITICAL": "\033[1;31m", # 红色加粗
    }
    RESET = "\033[0m"

    def __init__(self, show_location: bool = False) -> None:
        """初始化彩色控制台格式化器.

        Args:
            show_location: 是否显示调用位置 (默认 False)
        """
        super().__init__()
        self._show_location = show_location

    def format(self, record: logging.LogRecord) -> str:
        """格式化日志记录为彩色字符串.

        Args:
            record: 日志记录对象

        Returns:
            带 ANSI 颜色代码的彩色日志字符串
        """
        # 获取颜色代码
        color = self.COLORS.get(record.levelname, self.RESET)

        # 格式化时间
        dt = datetime.fromtimestamp(record.created)
        timestamp = dt.strftime("%Y-%m-%d %H:%M:%S")

        # 构建消息部分
        message = record.getMessage()

        # 添加异常信息
        if record.exc_text:
            message += "\n" + record.exc_text

        # 添加堆栈信息
        if record.stack_info:
            message += "\n" + record.stack_info

        # 构建位置信息
        location = ""
        if self._show_location:
            location = f" ({record.filename}:{record.lineno})"

        # 组装最终输出
        return f"{color}[{timestamp}] [{record.levelname:<8}] {record.name}{location}: {message}{self.RESET}"


# ============================================================================
# 全局状态管理
# ============================================================================

# 全局 logger 缓存,避免重复创建
_logger_cache: Dict[str, logging.Logger] = {}
_logger_cache_lock = threading.Lock()

# 已初始化的标记
_initialized = False
_initialized_lock = threading.Lock()


def get_logger(name: str) -> logging.Logger:
    """获取命名 logger.

    从全局缓存中获取或创建 logger,保证同名 logger 只创建一次.

    Args:
        name: logger 名称 (通常使用 __name__)

    Returns:
        配置好的 logger 实例
    """
    with _logger_cache_lock:
        if name not in _logger_cache:
            _logger_cache[name] = logging.getLogger(name)
        return _logger_cache[name]


def _clear_logger_cache() -> None:
    """清除 logger 缓存 (仅测试用)."""
    global _initialized
    with _logger_cache_lock:
        _logger_cache.clear()
    with _initialized_lock:
        _initialized = False


# ============================================================================
# 日志初始化
# ============================================================================


def setup_logging(config: Optional[LoggingConfig] = None) -> None:
    """配置全局日志系统.

    初始化 root logger,添加文件和控制台 Handler.
    可重复调用,但只会配置一次 (幂等).

    Args:
        config: 日志配置 (默认使用 LoggingConfig 默认值)
    """
    global _initialized

    # 幂等检查
    with _initialized_lock:
        if _initialized:
            return
        _initialized = True

    # 使用默认配置
    if config is None:
        config = LoggingConfig()

    # 获取 root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, config.level, logging.INFO))

    # 清除已有 handler,避免重复添加
    root_logger.handlers.clear()

    # 创建日志目录
    if config.enable_file:
        log_dir = Path(config.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)

    # 添加文件 Handler
    if config.enable_file:
        _add_file_handler(root_logger, config)

    # 添加控制台 Handler
    if config.enable_console:
        _add_console_handler(root_logger, config)


def _add_file_handler(logger: logging.Logger, config: LoggingConfig) -> None:
    """添加文件日志 Handler.

    Args:
        logger: 目标 logger
        config: 日志配置
    """
    from logging.handlers import RotatingFileHandler

    log_file = Path(config.log_dir) / "elution.log"

    handler = RotatingFileHandler(
        filename=str(log_file),
        maxBytes=config.max_file_size_mb * 1024 * 1024,
        backupCount=config.backup_count,
        encoding="utf-8",
    )

    # 根据配置选择格式化器
    if config.format == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))

    logger.addHandler(handler)


def _add_console_handler(logger: logging.Logger, config: LoggingConfig) -> None:
    """添加控制台日志 Handler.

    Args:
        logger: 目标 logger
        config: 日志配置
    """
    handler = logging.StreamHandler(sys.stdout)

    # 控制台始终使用彩色格式化器,与文件格式无关
    handler.setFormatter(ColoredConsoleFormatter())

    # 设置控制台级别
    console_level = config.console_level or config.level
    handler.setLevel(getattr(logging, console_level, logging.INFO))

    logger.addHandler(handler)


# ============================================================================
# 临时内存日志捕获
# ============================================================================


class _StringHandler(logging.Handler):
    """内部字符串日志 Handler,将日志捕获到内存.

    用于 log_to_temp() context manager,测试时捕获日志输出.
    """

    def __init__(self) -> None:
        super().__init__()
        self.stream = StringIO()
        self._records: List[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        """发送日志记录到内存.

        Args:
            record: 日志记录对象
        """
        try:
            msg = self.format(record)
            self.stream.write(msg + "\n")
            self._records.append(record)
        except Exception:
            self.handleError(record)

    def get_value(self) -> str:
        """获取捕获的日志内容."""
        return self.stream.getvalue()

    def get_records(self) -> List[logging.LogRecord]:
        """获取捕获的日志记录列表."""
        return list(self._records)

    def reset(self) -> None:
        """重置捕获内容."""
        self.stream = StringIO()
        self._records.clear()


@contextmanager
def log_to_temp(level: int = logging.DEBUG, formatter: Optional[logging.Formatter] = None):
    """临时捕获日志到内存的 context manager.

    在上下文中,所有日志被捕获到内存中而非输出到文件/控制台.
    退出上下文后自动恢复原有 Handler.

    Args:
        level: 捕获的最低日志级别 (默认 DEBUG)
        formatter: 自定义格式化器 (默认使用 plain 格式)

    Yields:
        _StringHandler 实例,可通过 get_value() 获取日志内容,
        通过 get_records() 获取原始记录列表

    使用示例:
        with log_to_temp() as handler:
            logger.info("测试消息")
            output = handler.get_value()
            records = handler.get_records()
    """
    # 使用默认 plain 格式化器
    if formatter is None:
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    temp_handler = _StringHandler()
    temp_handler.setLevel(level)
    temp_handler.setFormatter(formatter)

    # 获取 root logger
    root_logger = logging.getLogger()

    # 保存原有 handlers
    original_handlers = list(root_logger.handlers)
    original_level = root_logger.level

    try:
        # 清空原有 handlers,添加临时 handler
        root_logger.handlers.clear()
        root_logger.setLevel(level)
        root_logger.addHandler(temp_handler)
        yield temp_handler
    finally:
        # 恢复原有 handlers
        root_logger.handlers.clear()
        root_logger.setLevel(original_level)
        for handler in original_handlers:
            root_logger.addHandler(handler)


# ============================================================================
# 便捷工具函数
# ============================================================================


def create_logger(name: str, level: str = "INFO") -> logging.Logger:
    """创建并返回指定级别的 logger.

    Args:
        name: logger 名称
        level: 日志级别 (默认 INFO)

    Returns:
        配置好的 logger 实例
    """
    logger = get_logger(name)
    logger.setLevel(getattr(logging, level, logging.INFO))
    return logger


def log_structured(logger: logging.Logger, level: str, message: str, **kwargs: Any) -> None:
    """发送结构化日志消息.

    将额外 key-value 字段附加到日志记录中,JsonFormatter 会自动序列化.

    Args:
        logger: 目标 logger
        level: 日志级别
        message: 日志消息
        **kwargs: 额外结构化字段
    """
    # 构建记录
    log_method = getattr(logger, level.lower(), logger.info)

    # 直接调用 log 方法,通过 extra 传递额外字段
    logger.log(
        getattr(logging, level.upper(), logging.INFO),
        message,
        extra=kwargs,
    )
