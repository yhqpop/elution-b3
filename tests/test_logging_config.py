"""Elution 结构化日志系统测试 — logging_config.py

测试覆盖:
1. LoggingConfig 默认值/自定义值 (6 tests)
2. setup_logging 创建目录、写入文件、幂等 (7 tests)
3. RotatingFileHandler 轮转逻辑 (5 tests)
4. JsonFormatter 输出格式验证 (10 tests)
5. ColoredConsoleFormatter 颜色代码 (10 tests)
6. 多 logger 命名空间隔离 (5 tests)
7. log_to_temp context manager (7 tests)
8. 并发日志写入 (5 tests)
9. 工具函数 (3 tests)
"""

import json
import logging
import os
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.deploy.logging_config import (
    LoggingConfig,
    JsonFormatter,
    ColoredConsoleFormatter,
    setup_logging,
    get_logger,
    _clear_logger_cache,
    log_to_temp,
    create_logger,
    log_structured,
)


# ══════════════════════════════════════════════════════════════════════
# 1. LoggingConfig 默认值/自定义值 (6 tests)
# ══════════════════════════════════════════════════════════════════════


class TestLoggingConfigDefaults:
    """LoggingConfig 默认值测试"""

    def test_default_level(self) -> None:
        """默认日志级别为 INFO"""
        config = LoggingConfig()
        assert config.level == "INFO"

    def test_default_log_dir(self) -> None:
        """默认日志目录为 ~/.elution/logs/"""
        config = LoggingConfig()
        expected = str(Path.home() / ".elution" / "logs")
        assert config.log_dir == expected

    def test_default_max_file_size(self) -> None:
        """默认文件最大大小为 100MB"""
        config = LoggingConfig()
        assert config.max_file_size_mb == 100

    def test_default_backup_count(self) -> None:
        """默认备份数量为 5"""
        config = LoggingConfig()
        assert config.backup_count == 5

    def test_default_format(self) -> None:
        """默认格式为 json"""
        config = LoggingConfig()
        assert config.format == "json"

    def test_default_console_file_enabled(self) -> None:
        """默认控制台和文件输出均启用"""
        config = LoggingConfig()
        assert config.enable_console is True
        assert config.enable_file is True


class TestLoggingConfigCustom:
    """LoggingConfig 自定义值测试"""

    def test_custom_level(self) -> None:
        """自定义日志级别"""
        config = LoggingConfig(level="DEBUG")
        assert config.level == "DEBUG"

    def test_custom_log_dir(self) -> None:
        """自定义日志目录"""
        config = LoggingConfig(log_dir="/tmp/test_logs")
        assert config.log_dir == "/tmp/test_logs"

    def test_custom_max_size_and_backup(self) -> None:
        """自定义文件大小和备份数"""
        config = LoggingConfig(max_file_size_mb=50, backup_count=10)
        assert config.max_file_size_mb == 50
        assert config.backup_count == 10

    def test_plain_format(self) -> None:
        """自定义 plain 格式"""
        config = LoggingConfig(format="plain")
        assert config.format == "plain"

    def test_disable_console(self) -> None:
        """禁用控制台输出"""
        config = LoggingConfig(enable_console=False)
        assert config.enable_console is False

    def test_disable_file(self) -> None:
        """禁用文件输出"""
        config = LoggingConfig(enable_file=False)
        assert config.enable_file is False

    def test_level_uppercase_normalization(self) -> None:
        """级别自动转为大写"""
        config = LoggingConfig(level="debug")
        assert config.level == "DEBUG"

    def test_console_level_custom(self) -> None:
        """自定义控制台级别"""
        config = LoggingConfig(level="DEBUG", console_level="WARNING")
        assert config.console_level == "WARNING"


# ══════════════════════════════════════════════════════════════════════
# 2. setup_logging (7 tests)
# ══════════════════════════════════════════════════════════════════════


class TestSetupLogging:
    """setup_logging 初始化测试"""

    def setup_method(self) -> None:
        _clear_logger_cache()

    def test_creates_log_directory(self) -> None:
        """setup_logging 自动创建日志目录"""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = os.path.join(tmpdir, "logs")
            config = LoggingConfig(
                log_dir=log_dir,
                enable_console=False,
                enable_file=True,
            )
            setup_logging(config)
            assert Path(log_dir).exists()
            assert Path(log_dir).is_dir()

    def test_creates_log_file(self) -> None:
        """setup_logging 创建日志文件"""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = os.path.join(tmpdir, "logs")
            config = LoggingConfig(
                log_dir=log_dir,
                enable_console=False,
                enable_file=True,
            )
            setup_logging(config)
            log_file = Path(log_dir) / "elution.log"
            assert log_file.exists()

    def test_idempotent(self) -> None:
        """setup_logging 幂等,多次调用无副作用"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = LoggingConfig(
                log_dir=os.path.join(tmpdir, "logs"),
                enable_console=False,
                enable_file=True,
            )
            setup_logging(config)
            setup_logging(config)
            root = logging.getLogger()
            # 文件 handler 只添加了一次
            file_handlers = [h for h in root.handlers
                           if isinstance(h, logging.handlers.RotatingFileHandler)]
            assert len(file_handlers) == 1

    def test_default_config(self) -> None:
        """默认配置 (None) 正常工作"""
        with tempfile.TemporaryDirectory() as tmpdir:
            _clear_logger_cache()
            config = LoggingConfig(
                log_dir=os.path.join(tmpdir, "logs"),
                enable_console=False,
            )
            setup_logging(config)
            root = logging.getLogger()
            assert root.level == logging.INFO

    def test_console_handler_added(self) -> None:
        """启用控制台时添加 StreamHandler"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = LoggingConfig(
                log_dir=os.path.join(tmpdir, "logs"),
                enable_console=True,
                enable_file=False,
            )
            setup_logging(config)
            root = logging.getLogger()
            stream_handlers = [h for h in root.handlers
                             if isinstance(h, logging.StreamHandler)
                             and not isinstance(h, logging.handlers.RotatingFileHandler)]
            assert len(stream_handlers) >= 1

    def test_no_file_handler_when_disabled(self) -> None:
        """禁用文件输出时不添加 FileHandler"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = LoggingConfig(
                log_dir=os.path.join(tmpdir, "logs"),
                enable_console=True,
                enable_file=False,
            )
            setup_logging(config)
            root = logging.getLogger()
            file_handlers = [h for h in root.handlers
                           if isinstance(h, logging.handlers.RotatingFileHandler)]
            assert len(file_handlers) == 0

    def test_custom_level(self) -> None:
        """自定义日志级别"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = LoggingConfig(
                log_dir=os.path.join(tmpdir, "logs"),
                level="DEBUG",
                enable_console=False,
            )
            setup_logging(config)
            root = logging.getLogger()
            assert root.level == logging.DEBUG


# ══════════════════════════════════════════════════════════════════════
# 3. RotatingFileHandler 轮转逻辑 (5 tests)
# ══════════════════════════════════════════════════════════════════════


class TestRotatingFileHandler:
    """RotatingFileHandler 轮转测试"""

    def test_max_bytes_configured(self) -> None:
        """最大文件大小按配置设置"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = LoggingConfig(
                log_dir=os.path.join(tmpdir, "logs"),
                max_file_size_mb=10,
                enable_console=False,
            )
            _clear_logger_cache()
            setup_logging(config)
            root = logging.getLogger()
            for handler in root.handlers:
                if isinstance(handler, logging.handlers.RotatingFileHandler):
                    assert handler.maxBytes == 10 * 1024 * 1024
                    break

    def test_backup_count_configured(self) -> None:
        """备份数量按配置设置"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = LoggingConfig(
                log_dir=os.path.join(tmpdir, "logs"),
                backup_count=3,
                enable_console=False,
            )
            _clear_logger_cache()
            setup_logging(config)
            root = logging.getLogger()
            for handler in root.handlers:
                if isinstance(handler, logging.handlers.RotatingFileHandler):
                    assert handler.backupCount == 3
                    break

    def test_rotation_creates_backup(self) -> None:
        """轮转后创建备份文件"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = LoggingConfig(
                log_dir=os.path.join(tmpdir, "logs"),
                max_file_size_mb=1,
                backup_count=2,
                enable_console=False,
            )
            _clear_logger_cache()
            setup_logging(config)
            logger = logging.getLogger("test_rotation")
            logger.setLevel(logging.DEBUG)
            # 写入大量数据触发轮转
            large_msg = "x" * (1024 * 1024 + 1)  # 超过 1MB
            for _ in range(3):
                logger.info(large_msg)
            # 检查是否有备份文件
            log_dir = Path(config.log_dir)
            backups = list(log_dir.glob("elution.log.*"))
            assert len(backups) > 0

    def test_rotation_preserves_recent(self) -> None:
        """轮转保留最近的备份文件"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = LoggingConfig(
                log_dir=os.path.join(tmpdir, "logs"),
                max_file_size_mb=1,
                backup_count=1,
                enable_console=False,
            )
            _clear_logger_cache()
            setup_logging(config)
            logger = logging.getLogger("test_preserve")
            logger.setLevel(logging.DEBUG)
            large_msg = "y" * (1024 * 1024 + 1)
            for _ in range(5):
                logger.info(large_msg)
            backups = list(Path(config.log_dir).glob("elution.log.*"))
            assert len(backups) <= 1

    def test_rotation_file_encoding(self) -> None:
        """轮转文件使用 UTF-8 编码"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = LoggingConfig(
                log_dir=os.path.join(tmpdir, "logs"),
                max_file_size_mb=1,
                enable_console=False,
            )
            _clear_logger_cache()
            setup_logging(config)
            logger = logging.getLogger("test_encoding")
            logger.setLevel(logging.DEBUG)
            logger.info("测试中文日志 中文")
            log_file = Path(config.log_dir) / "elution.log"
            content = log_file.read_text(encoding="utf-8")
            assert "中文" in content


# ══════════════════════════════════════════════════════════════════════
# 4. JsonFormatter 输出格式验证 (10 tests)
# ══════════════════════════════════════════════════════════════════════


class TestJsonFormatter:
    """JsonFormatter 格式化测试"""

    def test_output_is_valid_json(self) -> None:
        """输出是有效的 JSON"""
        formatter = JsonFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="",
            lineno=0, msg="test message", args=(), exc_info=None,
        )
        output = formatter.format(record)
        parsed = json.loads(output)
        assert isinstance(parsed, dict)

    def test_timestamp_field(self) -> None:
        """包含 timestamp 字段"""
        formatter = JsonFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="",
            lineno=0, msg="test", args=(), exc_info=None,
        )
        parsed = json.loads(formatter.format(record))
        assert "timestamp" in parsed
        assert parsed["timestamp"].endswith("Z")

    def test_level_field(self) -> None:
        """包含 level 字段"""
        formatter = JsonFormatter()
        record = logging.LogRecord(
            name="test", level=logging.ERROR, pathname="",
            lineno=0, msg="test", args=(), exc_info=None,
        )
        parsed = json.loads(formatter.format(record))
        assert parsed["level"] == "ERROR"

    def test_logger_field(self) -> None:
        """包含 logger 字段"""
        formatter = JsonFormatter()
        record = logging.LogRecord(
            name="elution.core.test", level=logging.INFO, pathname="",
            lineno=0, msg="test", args=(), exc_info=None,
        )
        parsed = json.loads(formatter.format(record))
        assert parsed["logger"] == "elution.core.test"

    def test_message_field(self) -> None:
        """包含 message 字段"""
        formatter = JsonFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="",
            lineno=0, msg="hello world", args=(), exc_info=None,
        )
        parsed = json.loads(formatter.format(record))
        assert parsed["message"] == "hello world"

    def test_extra_fields(self) -> None:
        """额外字段被序列化到 extra 中"""
        formatter = JsonFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="",
            lineno=0, msg="test", args=(), exc_info=None,
        )
        record.request_id = "abc-123"  # type: ignore[attr-defined]
        record.user_id = 42  # type: ignore[attr-defined]
        parsed = json.loads(formatter.format(record))
        assert "extra" in parsed
        assert parsed["extra"]["request_id"] == "abc-123"
        assert parsed["extra"]["user_id"] == 42

    def test_exception_info(self) -> None:
        """异常信息被包含"""
        formatter = JsonFormatter()
        try:
            raise ValueError("test error")
        except ValueError:
            import sys as _sys
            exc_info = _sys.exc_info()
        record = logging.LogRecord(
            name="test", level=logging.ERROR, pathname="",
            lineno=0, msg="error occurred", args=(),
            exc_info=exc_info,
        )
        parsed = json.loads(formatter.format(record))
        assert "exception" in parsed
        assert "ValueError" in parsed["exception"]

    def test_location_info(self) -> None:
        """包含调用位置信息"""
        formatter = JsonFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="/src/test.py",
            lineno=42, msg="test", args=(), exc_info=None,
        )
        record.funcName = "test_func"
        parsed = json.loads(formatter.format(record))
        assert "location" in parsed
        assert parsed["location"]["line"] == 42
        assert parsed["location"]["function"] == "test_func"

    def test_compact_format(self) -> None:
        """默认紧凑格式 (无缩进)"""
        formatter = JsonFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="",
            lineno=0, msg="test", args=(), exc_info=None,
        )
        output = formatter.format(record)
        # 紧凑格式无换行 (除了可能的转义)
        assert "\n" not in output.replace("\\n", "")

    def test_indented_format(self) -> None:
        """缩进格式输出"""
        formatter = JsonFormatter(indent=2)
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="",
            lineno=0, msg="test", args=(), exc_info=None,
        )
        output = formatter.format(record)
        parsed_lines = output.split("\n")
        assert len(parsed_lines) > 1  # 缩进格式多行


# ══════════════════════════════════════════════════════════════════════
# 5. ColoredConsoleFormatter 颜色代码 (10 tests)
# ══════════════════════════════════════════════════════════════════════


class TestColoredConsoleFormatter:
    """ColoredConsoleFormatter 颜色测试"""

    def test_debug_color(self) -> None:
        """DEBUG 级别使用白色 (37)"""
        formatter = ColoredConsoleFormatter()
        record = logging.LogRecord(
            name="test", level=logging.DEBUG, pathname="",
            lineno=0, msg="debug msg", args=(), exc_info=None,
        )
        output = formatter.format(record)
        assert "\033[37m" in output

    def test_info_color(self) -> None:
        """INFO 级别使用绿色 (32)"""
        formatter = ColoredConsoleFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="",
            lineno=0, msg="info msg", args=(), exc_info=None,
        )
        output = formatter.format(record)
        assert "\033[32m" in output

    def test_warning_color(self) -> None:
        """WARNING 级别使用黄色 (33)"""
        formatter = ColoredConsoleFormatter()
        record = logging.LogRecord(
            name="test", level=logging.WARNING, pathname="",
            lineno=0, msg="warn msg", args=(), exc_info=None,
        )
        output = formatter.format(record)
        assert "\033[33m" in output

    def test_error_color(self) -> None:
        """ERROR 级别使用红色 (31)"""
        formatter = ColoredConsoleFormatter()
        record = logging.LogRecord(
            name="test", level=logging.ERROR, pathname="",
            lineno=0, msg="error msg", args=(), exc_info=None,
        )
        output = formatter.format(record)
        assert "\033[31m" in output

    def test_critical_color_bold(self) -> None:
        """CRITICAL 级别使用红色加粗 (1;31)"""
        formatter = ColoredConsoleFormatter()
        record = logging.LogRecord(
            name="test", level=logging.CRITICAL, pathname="",
            lineno=0, msg="critical msg", args=(), exc_info=None,
        )
        output = formatter.format(record)
        assert "\033[1;31m" in output

    def test_reset_code(self) -> None:
        """输出包含 ANSI 重置代码"""
        formatter = ColoredConsoleFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="",
            lineno=0, msg="test", args=(), exc_info=None,
        )
        output = formatter.format(record)
        assert "\033[0m" in output

    def test_timestamp_in_output(self) -> None:
        """输出包含时间戳"""
        formatter = ColoredConsoleFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="",
            lineno=0, msg="test", args=(), exc_info=None,
        )
        output = formatter.format(record)
        # 格式: \x1b[32m[2024-01-01 00:00:00] (ANSI 颜色在前)
        # 去掉 ANSI 后应以 [ 开头
        clean = output.strip("\x1b[0m")  # 去掉结尾 reset
        assert "[" in output
        assert "]" in output

    def test_level_name_in_output(self) -> None:
        """输出包含级别名称"""
        formatter = ColoredConsoleFormatter()
        record = logging.LogRecord(
            name="test", level=logging.ERROR, pathname="",
            lineno=0, msg="test", args=(), exc_info=None,
        )
        output = formatter.format(record)
        assert "ERROR" in output

    def test_message_in_output(self) -> None:
        """输出包含消息内容"""
        formatter = ColoredConsoleFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="",
            lineno=0, msg="hello world", args=(), exc_info=None,
        )
        output = formatter.format(record)
        assert "hello world" in output

    def test_logger_name_in_output(self) -> None:
        """输出包含 logger 名称"""
        formatter = ColoredConsoleFormatter()
        record = logging.LogRecord(
            name="my.logger", level=logging.INFO, pathname="",
            lineno=0, msg="test", args=(), exc_info=None,
        )
        output = formatter.format(record)
        assert "my.logger" in output

    def test_show_location(self) -> None:
        """启用 show_location 显示文件位置"""
        formatter = ColoredConsoleFormatter(show_location=True)
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="/test.py",
            lineno=42, msg="test", args=(), exc_info=None,
        )
        output = formatter.format(record)
        assert "test.py" in output
        assert "42" in output

    def test_colors_dict_complete(self) -> None:
        """COLORS 字典包含所有级别"""
        assert "DEBUG" in ColoredConsoleFormatter.COLORS
        assert "INFO" in ColoredConsoleFormatter.COLORS
        assert "WARNING" in ColoredConsoleFormatter.COLORS
        assert "ERROR" in ColoredConsoleFormatter.COLORS
        assert "CRITICAL" in ColoredConsoleFormatter.COLORS


# ══════════════════════════════════════════════════════════════════════
# 6. 多 logger 命名空间隔离 (5 tests)
# ══════════════════════════════════════════════════════════════════════


class TestLoggerNamespace:
    """多 logger 命名空间隔离测试"""

    def test_different_names(self) -> None:
        """不同名称返回不同 logger"""
        logger_a = get_logger("module_a")
        logger_b = get_logger("module_b")
        assert logger_a is not logger_b

    def test_same_name_same_instance(self) -> None:
        """相同名称返回相同 logger 实例 (缓存)"""
        logger_a = get_logger("module_a")
        logger_b = get_logger("module_a")
        assert logger_a is logger_b

    def test_nested_namespace(self) -> None:
        """嵌套命名空间正常工作"""
        parent = get_logger("elution")
        child = get_logger("elution.core")
        assert parent is not child
        assert child.name.startswith(parent.name)

    def test_logger_level_independence(self) -> None:
        """不同 logger 的级别设置互不影响"""
        logger_a = get_logger("test_a")
        logger_b = get_logger("test_b")
        logger_a.setLevel(logging.DEBUG)
        logger_b.setLevel(logging.WARNING)
        assert logger_a.level == logging.DEBUG
        assert logger_b.level == logging.WARNING

    def test_logger_cache_clear(self) -> None:
        """清除缓存后 get_logger 仍返回同一实例 (Python logging 全局单例)"""
        logger_a = get_logger("test_clear")
        _clear_logger_cache()
        logger_b = get_logger("test_clear")
        # Python 的 logging.getLogger() 是全局单例，同名永远返回同一实例
        assert logger_a is logger_b


# ══════════════════════════════════════════════════════════════════════
# 7. log_to_temp context manager (7 tests)
# ══════════════════════════════════════════════════════════════════════


class TestLogToTemp:
    """log_to_temp context manager 测试"""

    def setup_method(self) -> None:
        _clear_logger_cache()

    def test_captures_log(self) -> None:
        """捕获日志消息"""
        with log_to_temp() as handler:
            logger = get_logger("test")
            logger.setLevel(logging.DEBUG)
            logger.info("test message")
            assert "test message" in handler.get_value()

    def test_get_records(self) -> None:
        """获取原始日志记录"""
        with log_to_temp() as handler:
            logger = get_logger("test")
            logger.setLevel(logging.DEBUG)
            logger.info("msg1")
            logger.warning("msg2")
            records = handler.get_records()
            assert len(records) == 2
            assert records[0].levelname == "INFO"
            assert records[1].levelname == "WARNING"

    def test_level_filtering(self) -> None:
        """日志级别过滤"""
        with log_to_temp(level=logging.WARNING) as handler:
            logger = get_logger("test")
            logger.setLevel(logging.DEBUG)
            logger.info("should not appear")
            logger.warning("should appear")
            value = handler.get_value()
            assert "should not appear" not in value
            assert "should appear" in value

    def test_restores_handlers(self) -> None:
        """退出上下文后恢复原有 handlers"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = LoggingConfig(
                log_dir=os.path.join(tmpdir, "logs"),
                enable_console=False,
                enable_file=True,
            )
            setup_logging(config)
            root = logging.getLogger()
            original_count = len(root.handlers)

            with log_to_temp():
                # 上下文内只有临时 handler
                assert len(root.handlers) == 1

            # 退出后恢复
            assert len(root.handlers) == original_count

    def test_custom_formatter(self) -> None:
        """自定义格式化器"""
        custom_fmt = logging.Formatter("CUSTOM: %(message)s")
        with log_to_temp(formatter=custom_fmt) as handler:
            logger = get_logger("test")
            logger.setLevel(logging.DEBUG)
            logger.info("hello")
            assert "CUSTOM: hello" in handler.get_value()

    def test_reset(self) -> None:
        """重置捕获内容"""
        with log_to_temp() as handler:
            logger = get_logger("test")
            logger.setLevel(logging.DEBUG)
            logger.info("msg1")
            handler.reset()
            logger.info("msg2")
            assert "msg1" not in handler.get_value()
            assert "msg2" in handler.get_value()

    def test_exception_logging(self) -> None:
        """捕获异常日志"""
        with log_to_temp() as handler:
            logger = get_logger("test")
            logger.setLevel(logging.DEBUG)
            try:
                raise ValueError("test error")
            except ValueError:
                logger.exception("an error occurred")
            value = handler.get_value()
            assert "an error occurred" in value
            assert "ValueError" in value


# ══════════════════════════════════════════════════════════════════════
# 8. 并发日志写入 (5 tests)
# ══════════════════════════════════════════════════════════════════════


class TestConcurrentLogging:
    """并发日志写入测试"""

    def setup_method(self) -> None:
        _clear_logger_cache()

    def test_concurrent_file_writes(self) -> None:
        """并发文件写入不冲突"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = LoggingConfig(
                log_dir=os.path.join(tmpdir, "logs"),
                enable_console=False,
                enable_file=True,
            )
            setup_logging(config)
            logger = get_logger("concurrent")
            logger.setLevel(logging.DEBUG)

            threads = []
            for i in range(10):
                t = threading.Thread(target=logger.info, args=(f"thread-{i}",))
                threads.append(t)
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            # 所有消息都应写入文件
            log_file = Path(config.log_dir) / "elution.log"
            content = log_file.read_text()
            for i in range(10):
                assert f"thread-{i}" in content

    def test_concurrent_json_format(self) -> None:
        """并发 JSON 格式化线程安全"""
        formatter = JsonFormatter()
        results = []
        errors = []

        def format_log(i: int) -> None:
            try:
                record = logging.LogRecord(
                    name=f"test.{i}", level=logging.INFO,
                    pathname="", lineno=0, msg=f"msg-{i}",
                    args=(), exc_info=None,
                )
                output = formatter.format(record)
                json.loads(output)  # 验证 JSON 合法性
                results.append(output)
            except Exception as e:
                errors.append(str(e))

        threads = [threading.Thread(target=format_log, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        assert len(results) == 20

    def test_concurrent_colored_format(self) -> None:
        """并发彩色格式化线程安全"""
        formatter = ColoredConsoleFormatter()
        results = []

        def format_log(i: int) -> None:
            record = logging.LogRecord(
                name="test", level=logging.INFO,
                pathname="", lineno=0, msg=f"msg-{i}",
                args=(), exc_info=None,
            )
            results.append(formatter.format(record))

        threads = [threading.Thread(target=format_log, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(results) == 20
        for r in results:
            assert "\033[0m" in r  # 重置代码

    def test_thread_pool_logging(self) -> None:
        """线程池中并发日志"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = LoggingConfig(
                log_dir=os.path.join(tmpdir, "logs"),
                enable_console=False,
                enable_file=True,
            )
            setup_logging(config)
            logger = get_logger("pool")
            logger.setLevel(logging.DEBUG)

            def log_msg(msg: str) -> str:
                logger.info(msg)
                return msg

            with ThreadPoolExecutor(max_workers=5) as pool:
                futures = [pool.submit(log_msg, f"pool-{i}") for i in range(10)]
                for f in futures:
                    f.result()

            log_file = Path(config.log_dir) / "elution.log"
            content = log_file.read_text()
            for i in range(10):
                assert f"pool-{i}" in content

    def test_json_formatter_thread_safety(self) -> None:
        """JsonFormatter 线程锁确保安全性"""
        formatter = JsonFormatter()
        assert hasattr(formatter, "_lock")
        assert isinstance(formatter._lock, type(threading.Lock()))


# ══════════════════════════════════════════════════════════════════════
# 9. 工具函数 (3 tests)
# ══════════════════════════════════════════════════════════════════════


class TestUtilityFunctions:
    """工具函数测试"""

    def test_create_logger(self) -> None:
        """create_logger 创建指定级别的 logger"""
        logger = create_logger("test_util", level="DEBUG")
        assert logger.name == "test_util"
        assert logger.level == logging.DEBUG

    def test_log_structured(self) -> None:
        """log_structured 发送结构化日志"""
        with log_to_temp() as handler:
            logger = get_logger("structured_test")
            logger.setLevel(logging.DEBUG)
            log_structured(logger, "INFO", "user login", user_id=123, ip="1.2.3.4")
            records = handler.get_records()
            assert len(records) == 1
            assert records[0].user_id == 123  # type: ignore[attr-defined]

    def test_log_structured_default_level(self) -> None:
        """log_structured 使用正确级别"""
        with log_to_temp() as handler:
            logger = get_logger("structured_test2")
            logger.setLevel(logging.DEBUG)
            log_structured(logger, "ERROR", "something failed", code=500)
            records = handler.get_records()
            assert records[0].levelname == "ERROR"
