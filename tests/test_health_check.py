"""Elution 健康检查系统测试 — Health Check System Tests.

测试覆盖:
- HealthStatus 枚举与聚合逻辑
- ComponentCheck 创建/执行/结果规范化
- HealthChecker 注册/执行/聚合
- DiskUsageCheck 正常/超限
- MemoryUsageCheck
- PortCheck 可用/占用
- FilePermissionCheck 可读/可写/不可访问
- ProcessHealthMonitor PID 文件管理/进程检测
- health_report 生成
- 超时/异步检查/critical 检查短路
"""

import asyncio
import os
import socket
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import pytest
from src.deploy.health_check import (
    CheckResult,
    ComponentCheck,
    DiskUsageCheck,
    FilePermissionCheck,
    HealthChecker,
    HealthStatus,
    MemoryUsageCheck,
    PortCheck,
    ProcessHealthMonitor,
    health_report,
)


# ============================================================================
# HealthStatus 测试 (8 个)
# ============================================================================


class TestHealthStatus:
    """健康状态枚举测试"""

    def test_healthy_value(self) -> None:
        assert HealthStatus.HEALTHY.value == "healthy"

    def test_degraded_value(self) -> None:
        assert HealthStatus.DEGRADED.value == "degraded"

    def test_unhealthy_value(self) -> None:
        assert HealthStatus.UNHEALTHY.value == "unhealthy"

    def test_unknown_value(self) -> None:
        assert HealthStatus.UNKNOWN.value == "unknown"

    def test_aggregate_empty(self) -> None:
        assert HealthStatus.aggregate([]) == HealthStatus.UNKNOWN

    def test_aggregate_all_healthy(self) -> None:
        statuses: List[HealthStatus] = [
            HealthStatus.HEALTHY,
            HealthStatus.HEALTHY,
        ]
        assert HealthStatus.aggregate(statuses) == HealthStatus.HEALTHY

    def test_aggregate_degraded_wins(self) -> None:
        statuses = [HealthStatus.HEALTHY, HealthStatus.DEGRADED]
        assert HealthStatus.aggregate(statuses) == HealthStatus.DEGRADED

    def test_aggregate_unhealthy_wins(self) -> None:
        statuses = [
            HealthStatus.HEALTHY,
            HealthStatus.DEGRADED,
            HealthStatus.UNHEALTHY,
        ]
        assert HealthStatus.aggregate(statuses) == HealthStatus.UNHEALTHY


# ============================================================================
# CheckResult 测试 (5 个)
# ============================================================================


class TestCheckResult:
    """检查结果数据类测试"""

    def test_create_minimal(self) -> None:
        r = CheckResult(name="test", status=HealthStatus.HEALTHY, message="ok")
        assert r.name == "test"
        assert r.status == HealthStatus.HEALTHY
        assert r.message == "ok"
        assert r.details == {}
        assert r.duration == 0.0
        assert r.error is None

    def test_create_with_details(self) -> None:
        r = CheckResult(
            name="test",
            status=HealthStatus.HEALTHY,
            message="ok",
            details={"key": "value"},
            duration=1.5,
            error="some error",
        )
        assert r.details == {"key": "value"}
        assert r.duration == 1.5
        assert r.error == "some error"


# ============================================================================
# ComponentCheck 测试 (10 个)
# ============================================================================


class TestComponentCheck:
    """组件检查定义测试"""

    def test_create_defaults(self) -> None:
        check = ComponentCheck(name="test", check_fn=lambda: True)
        assert check.name == "test"
        assert check.timeout == 30.0
        assert check.critical is False

    def test_create_custom_timeout(self) -> None:
        check = ComponentCheck(name="test", check_fn=lambda: True, timeout=5.0)
        assert check.timeout == 5.0

    def test_create_critical(self) -> None:
        check = ComponentCheck(
            name="test", check_fn=lambda: True, critical=True
        )
        assert check.critical is True

    @pytest.mark.asyncio
    async def test_execute_bool_true(self) -> None:
        check = ComponentCheck(name="test", check_fn=lambda: True)
        result = await check.execute()
        assert result.status == HealthStatus.HEALTHY

    @pytest.mark.asyncio
    async def test_execute_bool_false(self) -> None:
        check = ComponentCheck(name="test", check_fn=lambda: False)
        result = await check.execute()
        assert result.status == HealthStatus.UNHEALTHY

    @pytest.mark.asyncio
    async def test_execute_string_empty(self) -> None:
        check = ComponentCheck(name="test", check_fn=lambda: "")
        result = await check.execute()
        assert result.status == HealthStatus.HEALTHY

    @pytest.mark.asyncio
    async def test_execute_string_warning(self) -> None:
        check = ComponentCheck(name="test", check_fn=lambda: "warning msg")
        result = await check.execute()
        assert result.status == HealthStatus.DEGRADED
        assert result.message == "warning msg"

    @pytest.mark.asyncio
    async def test_execute_none(self) -> None:
        check = ComponentCheck(name="test", check_fn=lambda: None)
        result = await check.execute()
        assert result.status == HealthStatus.HEALTHY

    @pytest.mark.asyncio
    async def test_execute_checkresult(self) -> None:
        check = ComponentCheck(
            name="test",
            check_fn=lambda: CheckResult(
                name="test", status=HealthStatus.HEALTHY, message="custom"
            ),
        )
        result = await check.execute()
        assert result.status == HealthStatus.HEALTHY
        assert result.message == "custom"

    @pytest.mark.asyncio
    async def test_execute_async_fn(self) -> None:
        async def async_check() -> bool:
            return True

        check = ComponentCheck(name="test", check_fn=async_check)
        result = await check.execute()
        assert result.status == HealthStatus.HEALTHY


# ============================================================================
# ComponentCheck 超时测试 (3 个)
# ============================================================================


class TestComponentCheckTimeout:
    """超时测试"""

    @pytest.mark.asyncio
    async def test_sync_timeout(self) -> None:
        def slow_check() -> bool:
            import time

            time.sleep(10)
            return True

        check = ComponentCheck(name="slow", check_fn=slow_check, timeout=0.1)
        result = await check.execute()
        assert result.status == HealthStatus.UNHEALTHY
        assert "超时" in result.message or "Timeout" in (result.error or "")
        assert result.error is not None

    @pytest.mark.asyncio
    async def test_async_timeout(self) -> None:
        async def slow_async() -> bool:
            await asyncio.sleep(10)
            return True

        check = ComponentCheck(
            name="slow_async", check_fn=slow_async, timeout=0.1
        )
        result = await check.execute()
        assert result.status == HealthStatus.UNHEALTHY

    @pytest.mark.asyncio
    async def test_exception_handling(self) -> None:
        def broken_check() -> bool:
            raise ValueError("broken")

        check = ComponentCheck(name="broken", check_fn=broken_check)
        result = await check.execute()
        assert result.status == HealthStatus.UNHEALTHY
        assert result.error == "ValueError"


# ============================================================================
# HealthChecker 测试 (10 个)
# ============================================================================


class TestHealthChecker:
    """健康检查器测试"""

    def test_empty_checker(self) -> None:
        checker = HealthChecker()
        assert checker.list_checks() == []

    def test_register(self) -> None:
        checker = HealthChecker()
        checker.register(ComponentCheck(name="test", check_fn=lambda: True))
        assert "test" in checker.list_checks()

    def test_register_chain(self) -> None:
        checker = HealthChecker()
        returned = checker.register(ComponentCheck(name="a", check_fn=lambda: True))
        assert returned is checker

    def test_unregister(self) -> None:
        checker = HealthChecker()
        checker.register(ComponentCheck(name="test", check_fn=lambda: True))
        assert checker.unregister("test") is True

    def test_unregister_missing(self) -> None:
        checker = HealthChecker()
        assert checker.unregister("nonexistent") is False

    def test_get_check(self) -> None:
        checker = HealthChecker()
        fn = lambda: True
        checker.register(ComponentCheck(name="test", check_fn=fn))
        check = checker.get_check("test")
        assert check is not None
        assert check.name == "test"

    def test_get_check_missing(self) -> None:
        checker = HealthChecker()
        assert checker.get_check("nonexistent") is None

    @pytest.mark.asyncio
    async def test_run_single(self) -> None:
        checker = HealthChecker()
        checker.register(ComponentCheck(name="test", check_fn=lambda: True))
        result = await checker.run("test")
        assert result.status == HealthStatus.HEALTHY

    @pytest.mark.asyncio
    async def test_run_missing(self) -> None:
        checker = HealthChecker()
        result = await checker.run("nonexistent")
        assert result.status == HealthStatus.UNKNOWN

    @pytest.mark.asyncio
    async def test_run_all_empty(self) -> None:
        checker = HealthChecker()
        results = await checker.run_all()
        assert results == []


# ============================================================================
# HealthChecker 聚合与 critical 测试 (5 个)
# ============================================================================


class TestHealthCheckerAggregation:
    """聚合与 critical 短路测试"""

    @pytest.mark.asyncio
    async def test_aggregate_all_healthy(self) -> None:
        checker = HealthChecker()
        checker.register(ComponentCheck(name="a", check_fn=lambda: True))
        checker.register(ComponentCheck(name="b", check_fn=lambda: True))
        results = await checker.run_all()
        status = checker.get_status(results)
        assert status == HealthStatus.HEALTHY

    @pytest.mark.asyncio
    async def test_aggregate_degraded(self) -> None:
        checker = HealthChecker()
        checker.register(ComponentCheck(name="a", check_fn=lambda: True))
        checker.register(ComponentCheck(name="b", check_fn=lambda: False))
        results = await checker.run_all()
        status = checker.get_status(results)
        assert status == HealthStatus.UNHEALTHY

    @pytest.mark.asyncio
    async def test_critical_failure_short_circuit(self) -> None:
        checker = HealthChecker()
        checker.register(ComponentCheck(name="a", check_fn=lambda: True, critical=False))
        checker.register(ComponentCheck(name="b", check_fn=lambda: False, critical=True))
        results = await checker.run_all()
        status = checker.get_status(results)
        assert status == HealthStatus.UNHEALTHY

    @pytest.mark.asyncio
    async def test_non_critical_failure(self) -> None:
        checker = HealthChecker()
        checker.register(
            ComponentCheck(name="a", check_fn=lambda: "warning", critical=False)
        )
        results = await checker.run_all()
        status = checker.get_status(results)
        assert status == HealthStatus.DEGRADED

    def test_get_status_empty_results(self) -> None:
        checker = HealthChecker()
        assert checker.get_status([]) == HealthStatus.UNKNOWN


# ============================================================================
# DiskUsageCheck 测试 (5 个)
# ============================================================================


class TestDiskUsageCheck:
    """磁盘空间检查测试"""

    def test_default_params(self) -> None:
        check = DiskUsageCheck()
        assert check.path == "/"
        assert check.warning_threshold == 0.8
        assert check.critical_threshold == 0.95

    def test_custom_params(self) -> None:
        check = DiskUsageCheck(path="/tmp", warning_threshold=0.5, critical_threshold=0.9)
        assert check.path == "/tmp"

    def test_check_returns_result(self) -> None:
        check = DiskUsageCheck(path="/")
        result = check.check()
        assert isinstance(result, CheckResult)
        assert result.name == "disk_usage"
        assert result.details["path"] == "/"

    def test_check_includes_details(self) -> None:
        check = DiskUsageCheck(path="/")
        result = check.check()
        assert "total_gb" in result.details
        assert "used_gb" in result.details
        assert "free_gb" in result.details
        assert "usage_percent" in result.details

    def test_check_status(self) -> None:
        check = DiskUsageCheck(path="/")
        result = check.check()
        assert result.status in (
            HealthStatus.HEALTHY,
            HealthStatus.DEGRADED,
            HealthStatus.UNHEALTHY,
        )


# ============================================================================
# MemoryUsageCheck 测试 (5 个)
# ============================================================================


class TestMemoryUsageCheck:
    """内存使用检查测试"""

    def test_default_params(self) -> None:
        check = MemoryUsageCheck()
        assert check.warning_threshold == 0.85
        assert check.critical_threshold == 0.95

    def test_check_returns_result(self) -> None:
        check = MemoryUsageCheck()
        result = check.check()
        assert isinstance(result, CheckResult)
        assert result.name == "memory_usage"

    def test_check_includes_details(self) -> None:
        check = MemoryUsageCheck()
        result = check.check()
        # 在 Linux 上 /proc/meminfo 存在
        assert result.status != HealthStatus.UNKNOWN
        assert "total_mb" in result.details
        assert "used_mb" in result.details

    def test_custom_thresholds(self) -> None:
        check = MemoryUsageCheck(warning_threshold=0.5, critical_threshold=0.8)
        assert check.warning_threshold == 0.5
        assert check.critical_threshold == 0.8

    def test_read_meminfo(self) -> None:
        check = MemoryUsageCheck()
        info = check._read_meminfo()
        if info is not None:
            assert "MemTotal" in info
            assert info["MemTotal"] > 0


# ============================================================================
# PortCheck 测试 (5 个)
# ============================================================================


class TestPortCheck:
    """端口检查测试"""

    def test_default_params(self) -> None:
        check = PortCheck(port=19876)
        assert check.port == 19876
        assert check.host == "0.0.0.0"

    def test_custom_host(self) -> None:
        check = PortCheck(port=19877, host="127.0.0.1")
        assert check.host == "127.0.0.1"

    def test_port_available(self) -> None:
        """测试随机端口应该可用"""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        check = PortCheck(port=port, host="127.0.0.1")
        result = check.check()
        assert result.status == HealthStatus.HEALTHY

    def test_port_occupied(self) -> None:
        """测试占用端口"""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
            check = PortCheck(port=port, host="127.0.0.1")
            result = check.check()
            assert result.status == HealthStatus.UNHEALTHY

    def test_result_details(self) -> None:
        check = PortCheck(port=19878, host="127.0.0.1")
        result = check.check()
        assert result.details["port"] == 19878
        assert result.details["host"] == "127.0.0.1"


# ============================================================================
# FilePermissionCheck 测试 (5 个)
# ============================================================================


class TestFilePermissionCheck:
    """文件权限检查测试"""

    def test_nonexistent_path(self) -> None:
        check = FilePermissionCheck(filepath="/nonexistent/path/xyz123")
        result = check.check()
        assert result.status == HealthStatus.UNHEALTHY

    def test_existing_readable(self) -> None:
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"test")
            path = f.name
        try:
            check = FilePermissionCheck(filepath=path, readable=True)
            result = check.check()
            assert result.status == HealthStatus.HEALTHY
        finally:
            os.unlink(path)

    def test_existing_writable(self) -> None:
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"test")
            path = f.name
        try:
            check = FilePermissionCheck(filepath=path, writable=True)
            result = check.check()
            assert result.status == HealthStatus.HEALTHY
        finally:
            os.unlink(path)

    def test_existing_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            check = FilePermissionCheck(filepath=tmpdir, readable=True, writable=True)
            result = check.check()
            assert result.status == HealthStatus.HEALTHY

    def test_result_details(self) -> None:
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"test")
            path = f.name
        try:
            check = FilePermissionCheck(filepath=path, readable=True)
            result = check.check()
            assert "readable" in result.details
        finally:
            os.unlink(path)


# ============================================================================
# ProcessHealthMonitor 测试 (10 个)
# ============================================================================


class TestProcessHealthMonitor:
    """进程健康监控测试"""

    def test_write_pid_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pid_file = os.path.join(tmpdir, "test.pid")
            monitor = ProcessHealthMonitor(pid_file)
            monitor.write_pid()
            assert Path(pid_file).exists()
            pid = monitor.read_pid()
            assert pid == os.getpid()

    def test_write_pid_custom(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pid_file = os.path.join(tmpdir, "test.pid")
            monitor = ProcessHealthMonitor(pid_file)
            monitor.write_pid(12345)
            assert monitor.read_pid() == 12345

    def test_read_pid_nonexistent(self) -> None:
        monitor = ProcessHealthMonitor("/tmp/nonexistent_pid_12345.pid")
        assert monitor.read_pid() is None

    def test_read_pid_invalid(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".pid") as f:
            f.write("not_a_number")
            path = f.name
        try:
            monitor = ProcessHealthMonitor(path)
            assert monitor.read_pid() is None
        finally:
            os.unlink(path)

    def test_is_alive_current_process(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pid_file = os.path.join(tmpdir, "test.pid")
            monitor = ProcessHealthMonitor(pid_file)
            monitor.write_pid()
            assert monitor.is_alive() is True

    def test_is_alive_dead_process(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pid_file = os.path.join(tmpdir, "test.pid")
            monitor = ProcessHealthMonitor(pid_file)
            monitor.write_pid(99999999)
            assert monitor.is_alive() is False

    def test_is_alive_no_pid_file(self) -> None:
        monitor = ProcessHealthMonitor("/tmp/no_pid_file_xyz.pid")
        assert monitor.is_alive() is False

    def test_check_alive(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pid_file = os.path.join(tmpdir, "test.pid")
            monitor = ProcessHealthMonitor(pid_file)
            monitor.write_pid()
            result = monitor.check()
            assert result.status == HealthStatus.HEALTHY
            assert result.details["alive"] is True

    def test_check_no_pid(self) -> None:
        monitor = ProcessHealthMonitor("/tmp/no_pid_xyz.pid")
        result = monitor.check()
        assert result.status == HealthStatus.UNKNOWN

    def test_remove_pid_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pid_file = os.path.join(tmpdir, "test.pid")
            monitor = ProcessHealthMonitor(pid_file)
            monitor.write_pid()
            assert monitor.remove_pid_file() is True
            assert not Path(pid_file).exists()

    def test_remove_pid_file_not_exists(self) -> None:
        monitor = ProcessHealthMonitor("/tmp/no_pid_xyz.pid")
        assert monitor.remove_pid_file() is False

    def test_cleanup_if_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pid_file = os.path.join(tmpdir, "test.pid")
            monitor = ProcessHealthMonitor(pid_file)
            monitor.write_pid(99999999)
            assert monitor.cleanup_if_stale() is True
            assert not Path(pid_file).exists()

    def test_cleanup_if_alive(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pid_file = os.path.join(tmpdir, "test.pid")
            monitor = ProcessHealthMonitor(pid_file)
            monitor.write_pid()
            assert monitor.cleanup_if_stale() is False
            assert Path(pid_file).exists()

    def test_creates_parent_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pid_file = os.path.join(tmpdir, "nested", "deep", "test.pid")
            monitor = ProcessHealthMonitor(pid_file)
            monitor.write_pid()
            assert Path(pid_file).exists()


# ============================================================================
# health_report 测试 (5 个)
# ============================================================================


class TestHealthReport:
    """健康报告测试"""

    def test_report_structure(self) -> None:
        checker = HealthChecker()
        result = health_report(checker, results=[])
        assert "overall_status" in result
        assert "timestamp" in result
        assert "checks" in result
        assert "summary" in result
        assert "errors" in result

    def test_report_empty(self) -> None:
        checker = HealthChecker()
        result = health_report(checker, results=[])
        assert result["overall_status"] == "unknown"
        assert result["summary"]["total"] == 0

    def test_report_with_results(self) -> None:
        checker = HealthChecker()
        results = [
            CheckResult(
                name="a", status=HealthStatus.HEALTHY, message="ok", duration=0.1
            ),
            CheckResult(
                name="b", status=HealthStatus.UNHEALTHY, message="fail", duration=0.2
            ),
        ]
        report = health_report(checker, results=results)
        assert report["overall_status"] == "unhealthy"
        assert report["summary"]["total"] == 2
        assert report["summary"]["passed"] == 1
        assert report["summary"]["failed"] == 1

    def test_report_includes_errors(self) -> None:
        checker = HealthChecker()
        results = [
            CheckResult(
                name="err",
                status=HealthStatus.UNHEALTHY,
                message="fail",
                error="ValueError",
                duration=0.1,
            ),
        ]
        report = health_report(checker, results=results)
        assert len(report["errors"]) == 1
        assert report["errors"][0]["error_type"] == "ValueError"

    def test_report_timestamp_format(self) -> None:
        checker = HealthChecker()
        result = health_report(checker, results=[])
        ts = result["timestamp"]
        assert ts.endswith("Z")
        assert "T" in ts
