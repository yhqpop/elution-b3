"""Elution 健康检查系统 — Health Check System.

参考 Hermes status.py 的 PID/status 模式,提供:
1. 组件化健康检查 (磁盘、内存、端口、权限)
2. 聚合健康状态 (HEALTHY / DEGRADED / UNHEALTHY / UNKNOWN)
3. 进程存活监控 (PID 文件管理)
4. 支持同步和异步检查函数
5. 超时处理和 critical 检查短路

架构:
- HealthStatus: 健康状态枚举
- ComponentCheck: 单个组件检查定义
- HealthChecker: 检查注册与执行引擎
- 专项检查: DiskUsageCheck, MemoryUsageCheck, PortCheck, FilePermissionCheck
- ProcessHealthMonitor: PID 文件管理与进程存活检测
- health_report(): 生成健康报告
"""

from __future__ import annotations

import asyncio
import functools
import os
import shutil
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union


# ============================================================================
# 健康状态枚举
# ============================================================================


class HealthStatus(str, Enum):
    """健康状态枚举.

    Values:
        HEALTHY: 所有检查通过
        DEGRADED: 部分非关键检查失败
        UNHEALTHY: 有关键检查失败或严重问题
        UNKNOWN: 无法确定状态
    """

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"

    @classmethod
    def aggregate(cls, statuses: List["HealthStatus"]) -> "HealthStatus":
        """聚合多个健康状态.

        优先级: UNHEALTHY > DEGRADED > HEALTHY
        只要有一个 UNHEALTHY 就返回 UNHEALTHY
        只要有 DEGRADED 且没有 UNHEALTHY 就返回 DEGRADED
        全部 HEALTHY 才返回 HEALTHY

        Args:
            statuses: 健康状态列表

        Returns:
            聚合后的健康状态
        """
        if not statuses:
            return cls.UNKNOWN
        if cls.UNHEALTHY in statuses:
            return cls.UNHEALTHY
        if cls.DEGRADED in statuses:
            return cls.DEGRADED
        return cls.HEALTHY


# ============================================================================
# 检查结果数据类
# ============================================================================


@dataclass
class CheckResult:
    """单个检查的结果.

    Attributes:
        name: 检查名称
        status: 健康状态
        message: 结果描述
        details: 额外详情信息
        duration: 检查耗时 (秒)
        error: 异常信息 (如有)
    """

    name: str
    status: HealthStatus
    message: str
    details: Dict[str, Any] = field(default_factory=dict)
    duration: float = 0.0
    error: Optional[str] = None


# ============================================================================
# 组件检查定义
# ============================================================================


@dataclass
class ComponentCheck:
    """组件检查定义.

    Attributes:
        name: 检查名称
        check_fn: 检查函数,返回 CheckResult
        timeout: 超时时间 (秒, 默认 30)
        critical: 是否为关键检查,失败直接 UNHEALTHY (默认 False)
    """

    name: str
    check_fn: Callable[..., Union[CheckResult, bool, str, None]]
    timeout: float = 30.0
    critical: bool = False

    async def execute(self, **kwargs: Any) -> CheckResult:
        """执行检查,支持同步和异步函数.

        Args:
            **kwargs: 传递给检查函数的参数

        Returns:
            检查结果
        """
        start = time.monotonic()
        try:
            # 判断是否为协程函数
            if asyncio.iscoroutinefunction(self.check_fn):
                # 异步函数,设置超时
                result = await asyncio.wait_for(
                    self.check_fn(**kwargs),
                    timeout=self.timeout,
                )
            else:
                # 同步函数,在线程池中执行并设置超时
                loop = asyncio.events.get_running_loop()
                fn = functools.partial(self.check_fn, **kwargs)
                result = await asyncio.wait_for(
                    loop.run_in_executor(
                        ThreadPoolExecutor(max_workers=1), fn
                    ),
                    timeout=self.timeout,
                )

            # 转换结果为 CheckResult
            check_result = self._normalize_result(result, start)
            return check_result

        except asyncio.TimeoutError:
            return CheckResult(
                name=self.name,
                status=HealthStatus.UNHEALTHY,
                message=f"检查超时 ({self.timeout}s)",
                duration=time.monotonic() - start,
                error="TimeoutError",
            )
        except Exception as e:
            return CheckResult(
                name=self.name,
                status=HealthStatus.UNHEALTHY,
                message=f"检查异常: {e}",
                duration=time.monotonic() - start,
                error=str(type(e).__name__),
            )

    def _normalize_result(self, result: Any, start: float) -> CheckResult:
        """将检查结果规范化为 CheckResult.

        支持返回类型: CheckResult, bool, str, None

        Args:
            result: 检查函数返回值
            start: 开始时间

        Returns:
            规范化的 CheckResult
        """
        if isinstance(result, CheckResult):
            result.duration = time.monotonic() - start
            return result

        if isinstance(result, bool):
            return CheckResult(
                name=self.name,
                status=HealthStatus.HEALTHY if result else HealthStatus.UNHEALTHY,
                message="检查通过" if result else "检查失败",
                duration=time.monotonic() - start,
            )

        if isinstance(result, str):
            return CheckResult(
                name=self.name,
                status=HealthStatus.HEALTHY if not result else HealthStatus.DEGRADED,
                message=result if result else "检查通过",
                duration=time.monotonic() - start,
            )

        # None 或其他值视为通过
        return CheckResult(
            name=self.name,
            status=HealthStatus.HEALTHY,
            message="检查通过",
            duration=time.monotonic() - start,
        )


# ============================================================================
# 健康检查器
# ============================================================================


class HealthChecker:
    """健康检查器,注册和执行组件检查.

    使用示例:
        checker = HealthChecker()
        checker.register(ComponentCheck("disk", disk_check_fn, critical=True))
        checker.register(ComponentCheck("memory", memory_check_fn))
        results = await checker.run_all()
    """

    def __init__(self) -> None:
        """初始化健康检查器."""
        self._checks: Dict[str, ComponentCheck] = {}

    def register(self, check: ComponentCheck) -> "HealthChecker":
        """注册组件检查.

        Args:
            check: 组件检查定义

        Returns:
            self (支持链式调用)
        """
        self._checks[check.name] = check
        return self

    def unregister(self, name: str) -> bool:
        """取消注册组件检查.

        Args:
            name: 检查名称

        Returns:
            是否成功取消注册
        """
        return self._checks.pop(name, None) is not None

    def get_check(self, name: str) -> Optional[ComponentCheck]:
        """获取已注册的检查.

        Args:
            name: 检查名称

        Returns:
            组件检查定义或 None
        """
        return self._checks.get(name)

    def list_checks(self) -> List[str]:
        """列出所有已注册的检查名称.

        Returns:
            检查名称列表
        """
        return list(self._checks.keys())

    async def run(self, name: str, **kwargs: Any) -> CheckResult:
        """执行单个检查.

        Args:
            name: 检查名称
            **kwargs: 传递给检查函数的参数

        Returns:
            检查结果
        """
        check = self._checks.get(name)
        if check is None:
            return CheckResult(
                name=name,
                status=HealthStatus.UNKNOWN,
                message=f"未找到检查: {name}",
            )
        return await check.execute(**kwargs)

    async def run_all(self, **kwargs: Any) -> List[CheckResult]:
        """执行所有注册的检查.

        所有检查并行执行.

        Args:
            **kwargs: 传递给所有检查函数的参数

        Returns:
            所有检查结果列表
        """
        if not self._checks:
            return []

        tasks = [check.execute(**kwargs) for check in self._checks.values()]
        return await asyncio.gather(*tasks)

    def get_status(self, results: List[CheckResult]) -> HealthStatus:
        """根据检查结果聚合总体状态.

        critical 检查失败直接返回 UNHEALTHY.

        Args:
            results: 检查结果列表

        Returns:
            聚合后的健康状态
        """
        if not results:
            return HealthStatus.UNKNOWN

        # 检查是否有 critical 检查失败
        for result in results:
            check = self._checks.get(result.name)
            if check and check.critical and result.status == HealthStatus.UNHEALTHY:
                return HealthStatus.UNHEALTHY

        # 常规聚合
        statuses = [r.status for r in results]
        return HealthStatus.aggregate(statuses)


# ============================================================================
# 磁盘空间检查
# ============================================================================


class DiskUsageCheck:
    """磁盘空间检查.

    检查指定路径所在分区的磁盘使用率.
    """

    def __init__(self, path: str = "/", warning_threshold: float = 0.8,
                 critical_threshold: float = 0.95) -> None:
        """初始化磁盘检查.

        Args:
            path: 检查路径 (默认 "/")
            warning_threshold: 警告阈值 (默认 80%)
            critical_threshold: 严重阈值 (默认 95%)
        """
        self.path = path
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold

    def check(self) -> CheckResult:
        """执行磁盘空间检查.

        Returns:
            检查结果
        """
        try:
            usage = shutil.disk_usage(self.path)
            total_gb = usage.total / (1024 ** 3)
            used_gb = usage.used / (1024 ** 3)
            free_gb = usage.free / (1024 ** 3)
            percent = usage.used / usage.total if usage.total > 0 else 0

            if percent >= self.critical_threshold:
                status = HealthStatus.UNHEALTHY
                message = f"磁盘空间严重不足: {percent:.1%} 已使用"
            elif percent >= self.warning_threshold:
                status = HealthStatus.DEGRADED
                message = f"磁盘空间不足: {percent:.1%} 已使用"
            else:
                status = HealthStatus.HEALTHY
                message = f"磁盘空间正常: {percent:.1%} 已使用"

            return CheckResult(
                name="disk_usage",
                status=status,
                message=message,
                details={
                    "path": self.path,
                    "total_gb": round(total_gb, 2),
                    "used_gb": round(used_gb, 2),
                    "free_gb": round(free_gb, 2),
                    "usage_percent": round(percent * 100, 2),
                },
            )
        except Exception as e:
            return CheckResult(
                name="disk_usage",
                status=HealthStatus.UNKNOWN,
                message=f"磁盘检查失败: {e}",
                error=str(type(e).__name__),
            )


# ============================================================================
# 内存使用检查
# ============================================================================


class MemoryUsageCheck:
    """内存使用检查.

    检查系统内存使用情况 (读取 /proc/meminfo 或使用 psutil 模拟).
    """

    def __init__(self, warning_threshold: float = 0.85,
                 critical_threshold: float = 0.95) -> None:
        """初始化内存检查.

        Args:
            warning_threshold: 警告阈值 (默认 85%)
            critical_threshold: 严重阈值 (默认 95%)
        """
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold

    def check(self) -> CheckResult:
        """执行内存使用检查.

        Returns:
            检查结果
        """
        try:
            meminfo = self._read_meminfo()
            if meminfo is None:
                return CheckResult(
                    name="memory_usage",
                    status=HealthStatus.UNKNOWN,
                    message="无法读取内存信息",
                )

            total = meminfo["MemTotal"]
            available = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
            used = total - available
            percent = used / total if total > 0 else 0

            total_mb = total / 1024
            used_mb = used / 1024
            available_mb = available / 1024

            if percent >= self.critical_threshold:
                status = HealthStatus.UNHEALTHY
                message = f"内存严重不足: {percent:.1%} 已使用"
            elif percent >= self.warning_threshold:
                status = HealthStatus.DEGRADED
                message = f"内存不足: {percent:.1%} 已使用"
            else:
                status = HealthStatus.HEALTHY
                message = f"内存正常: {percent:.1%} 已使用"

            return CheckResult(
                name="memory_usage",
                status=status,
                message=message,
                details={
                    "total_mb": round(total_mb, 2),
                    "used_mb": round(used_mb, 2),
                    "available_mb": round(available_mb, 2),
                    "usage_percent": round(percent * 100, 2),
                },
            )
        except Exception as e:
            return CheckResult(
                name="memory_usage",
                status=HealthStatus.UNKNOWN,
                message=f"内存检查失败: {e}",
                error=str(type(e).__name__),
            )

    def _read_meminfo(self) -> Optional[Dict[str, int]]:
        """读取 /proc/meminfo.

        Returns:
            内存信息字典 (值为 KB) 或 None
        """
        meminfo_path = Path("/proc/meminfo")
        if not meminfo_path.exists():
            return None

        info: Dict[str, int] = {}
        try:
            with open(meminfo_path, "r") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2:
                        key = parts[0].rstrip(":")
                        value = int(parts[1])
                        info[key] = value
            return info if info else None
        except (OSError, ValueError):
            return None


# ============================================================================
# 端口检查
# ============================================================================


class PortCheck:
    """端口可用性检查.

    检查指定端口是否可绑定 (未被占用).
    """

    def __init__(self, port: int, host: str = "0.0.0.0") -> None:
        """初始化端口检查.

        Args:
            port: 端口号
            host: 绑定地址 (默认 "0.0.0.0")
        """
        self.port = port
        self.host = host

    def check(self) -> CheckResult:
        """执行端口检查.

        Returns:
            检查结果
        """
        try:
            # 尝试创建 socket 并绑定
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.settimeout(2)

            try:
                sock.bind((self.host, self.port))
                sock.close()
                return CheckResult(
                    name=f"port_{self.port}",
                    status=HealthStatus.HEALTHY,
                    message=f"端口 {self.port} 可用",
                    details={"port": self.port, "host": self.host},
                )
            except OSError as e:
                sock.close()
                return CheckResult(
                    name=f"port_{self.port}",
                    status=HealthStatus.UNHEALTHY,
                    message=f"端口 {self.port} 已被占用: {e}",
                    details={"port": self.port, "host": self.host},
                    error="OSError",
                )
        except Exception as e:
            return CheckResult(
                name=f"port_{self.port}",
                status=HealthStatus.UNKNOWN,
                message=f"端口检查异常: {e}",
                details={"port": self.port},
                error=str(type(e).__name__),
            )


# ============================================================================
# 文件/目录权限检查
# ============================================================================


class FilePermissionCheck:
    """文件/目录权限检查.

    检查文件或目录是否满足预期的访问权限.
    """

    def __init__(self, filepath: str,
                 readable: bool = True,
                 writable: bool = False,
                 executable: bool = False) -> None:
        """初始化文件权限检查.

        Args:
            filepath: 文件或目录路径
            readable: 是否需要可读权限 (默认 True)
            writable: 是否需要可写权限 (默认 False)
            executable: 是否需要可执行权限 (默认 False)
        """
        self.filepath = filepath
        self.readable = readable
        self.writable = writable
        self.executable = executable

    def check(self) -> CheckResult:
        """执行文件权限检查.

        Returns:
            检查结果
        """
        filepath = Path(self.filepath)

        # 检查路径是否存在
        if not filepath.exists():
            return CheckResult(
                name=f"file_permission_{self.filepath}",
                status=HealthStatus.UNHEALTHY,
                message=f"路径不存在: {self.filepath}",
                details={"path": str(filepath)},
            )

        issues: List[str] = []

        if self.readable and not os.access(self.filepath, os.R_OK):
            issues.append("不可读")
        if self.writable and not os.access(self.filepath, os.W_OK):
            issues.append("不可写")
        if self.executable and not os.access(self.filepath, os.X_OK):
            issues.append("不可执行")

        if issues:
            return CheckResult(
                name=f"file_permission_{self.filepath}",
                status=HealthStatus.UNHEALTHY,
                message=f"权限不足 ({', '.join(issues)}): {self.filepath}",
                details={
                    "path": str(filepath),
                    "issues": issues,
                    "readable": os.access(self.filepath, os.R_OK),
                    "writable": os.access(self.filepath, os.W_OK),
                    "executable": os.access(self.filepath, os.X_OK),
                },
            )

        return CheckResult(
            name=f"file_permission_{self.filepath}",
            status=HealthStatus.HEALTHY,
            message=f"权限正常: {self.filepath}",
            details={
                "path": str(filepath),
                "readable": os.access(self.filepath, os.R_OK),
                "writable": os.access(self.filepath, os.W_OK),
                "executable": os.access(self.filepath, os.X_OK),
            },
        )


# ============================================================================
# 进程健康监控
# ============================================================================


class ProcessHealthMonitor:
    """进程健康监控.

    管理 PID 文件,检测进程是否存活.
    参考 Hermes status.py 的 PID/status 模式.

    Attributes:
        pid_file: PID 文件路径
    """

    def __init__(self, pid_file: str | Path) -> None:
        """初始化进程健康监控.

        Args:
            pid_file: PID 文件路径
        """
        self.pid_file = Path(pid_file)

    def write_pid(self, pid: Optional[int] = None) -> None:
        """写入 PID 文件.

        Args:
            pid: 进程 ID (默认使用当前进程 PID)
        """
        if pid is None:
            pid = os.getpid()

        # 确保目录存在
        self.pid_file.parent.mkdir(parents=True, exist_ok=True)

        with open(self.pid_file, "w") as f:
            f.write(str(pid))

    def read_pid(self) -> Optional[int]:
        """读取 PID 文件.

        Returns:
            进程 ID 或 None (文件不存在/无效)
        """
        if not self.pid_file.exists():
            return None

        try:
            with open(self.pid_file, "r") as f:
                content = f.read().strip()
                if content:
                    return int(content)
        except (ValueError, OSError):
            return None

        return None

    def is_alive(self) -> bool:
        """检测 PID 对应的进程是否存活.

        在 Linux 上通过发送信号 0 来检查进程是否存在.

        Returns:
            进程是否存活
        """
        pid = self.read_pid()
        if pid is None:
            return False

        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def check(self) -> CheckResult:
        """执行进程健康检查.

        Returns:
            检查结果
        """
        pid = self.read_pid()

        if pid is None:
            return CheckResult(
                name="process_health",
                status=HealthStatus.UNKNOWN,
                message=f"PID 文件不存在: {self.pid_file}",
                details={"pid_file": str(self.pid_file)},
            )

        alive = self.is_alive()
        status = HealthStatus.HEALTHY if alive else HealthStatus.UNHEALTHY
        message = f"进程 {pid} {'存活' if alive else '已终止'}"

        return CheckResult(
            name="process_health",
            status=status,
            message=message,
            details={
                "pid": pid,
                "alive": alive,
                "pid_file": str(self.pid_file),
            },
        )

    def remove_pid_file(self) -> bool:
        """移除 PID 文件.

        Returns:
            是否成功移除
        """
        try:
            if self.pid_file.exists():
                self.pid_file.unlink()
                return True
            return False
        except OSError:
            return False

    def cleanup_if_stale(self) -> bool:
        """如果进程已终止,清理 PID 文件.

        Returns:
            是否清理了 PID 文件
        """
        if self.pid_file.exists() and not self.is_alive():
            return self.remove_pid_file()
        return False


# ============================================================================
# 健康报告生成
# ============================================================================


def health_report(checker: HealthChecker,
                  results: Optional[List[CheckResult]] = None) -> Dict[str, Any]:
    """生成健康报告.

    执行所有检查并生成结构化报告.

    Args:
        checker: 健康检查器实例
        results: 预先生成的检查结果 (可选,为 None 时自动执行)

    Returns:
        健康报告字典,包含:
        - overall_status: 总体健康状态
        - timestamp: 报告生成时间
        - checks: 各组件检查结果列表
        - check_count: 检查总数
        - passed_count: 通过数
        - failed_count: 失败数
        - errors: 错误详情列表
    """
    # 如果没有预先生成的结果,执行所有检查
    if results is None:
        # 同步执行: 用 run_in_executor 包装
        loop = asyncio.new_event_loop()
        results = loop.run_until_complete(checker.run_all())
        loop.close()

    # 聚合状态
    overall_status = checker.get_status(results)

    # 统计
    passed = sum(1 for r in results if r.status == HealthStatus.HEALTHY)
    failed = sum(1 for r in results if r.status == HealthStatus.UNHEALTHY)
    degraded = sum(1 for r in results if r.status == HealthStatus.DEGRADED)
    errors = [r for r in results if r.error is not None]

    return {
        "overall_status": overall_status.value,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
        "checks": [
            {
                "name": r.name,
                "status": r.status.value,
                "message": r.message,
                "duration": round(r.duration, 4),
                "details": r.details,
                "error": r.error,
            }
            for r in results
        ],
        "summary": {
            "total": len(results),
            "passed": passed,
            "failed": failed,
            "degraded": degraded,
        },
        "errors": [
            {
                "name": e.name,
                "error_type": e.error,
                "message": e.message,
            }
            for e in errors
        ],
    }
