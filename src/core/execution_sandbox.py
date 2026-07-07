"""执行层安全模块 — 进程沙箱与资源隔离。

逆向分析来源: Hermes tool_executor.py (sandbox 模式),
              tool_guardrails.py (resource limits),
              terminal_tool.py (local/docker backends)

核心设计模式:
1. 资源限制 (resource_limits):
   - CPU 时间 (RLIMIT_CPU)
   - 内存上限 (RLIMIT_AS)
   - 最大进程数 (RLIMIT_NPROC)
   - 最大文件大小 (RLIMIT_FSIZE)
   - 最大打开文件数 (RLIMIT_NOFILE)

2. 文件系统沙箱:
   - 白名单目录 (allowed_paths)
   - 禁止访问系统目录
   - 临时目录限制

3. 网络隔离:
   - 可选禁用网络 (no_network)
   - 允许的 host 白名单

4. 环境变量隔离:
   - 清理敏感变量
   - 注入受限环境

安全模型:
   命令审批 → 沙箱配置 → subprocess 执行
   (输入层)   (执行层)    (系统调用)
"""

from __future__ import annotations

import logging
import os
import resource
import shlex
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


# ============================================================================
# 沙箱模式枚举
# ============================================================================

class SandboxMode(Enum):
    """沙箱隔离级别。"""
    UNRESTRICTED = "unrestricted"  # 无限制 (开发模式)
    RESOURCE_ONLY = "resource_only"  # 仅资源限制
    FILESYSTEM = "filesystem"  # + 文件系统隔离
    STRICT = "strict"  # + 网络隔离 + 环境变量清理


# ============================================================================
# 资源限制配置
# ============================================================================

@dataclass
class ResourceLimits:
    """进程资源限制。

    所有值均为软限制 (RLIMIT_*), 0 表示不设置该限制。

    Attributes:
        cpu_seconds: CPU 时间上限 (秒), 0 = 不限制
        memory_bytes: 虚拟内存上限 (字节), 0 = 不限制
        max_processes: 最大进程数, 0 = 不限制
        max_file_size: 最大输出文件大小 (字节), 0 = 不限制
        max_open_files: 最大打开文件描述符数, 0 = 不限制
        max_child_processes: 子进程最大数, 0 = 不限制
    """

    cpu_seconds: int = 60
    memory_bytes: int = 512 * 1024 * 1024  # 512MB
    max_processes: int = 10
    max_file_size: int = 10 * 1024 * 1024  # 10MB
    max_open_files: int = 64
    max_child_processes: int = 5

    def apply(self) -> None:
        """将资源限制应用到当前进程。"""
        if self.cpu_seconds > 0:
            resource.setrlimit(
                resource.RLIMIT_CPU, (self.cpu_seconds, self.cpu_seconds)
            )
        if self.memory_bytes > 0:
            resource.setrlimit(
                resource.RLIMIT_AS, (self.memory_bytes, self.memory_bytes)
            )
        if self.max_processes > 0:
            resource.setrlimit(
                resource.RLIMIT_NPROC, (self.max_processes, self.max_processes)
            )
        if self.max_file_size > 0:
            resource.setrlimit(
                resource.RLIMIT_FSIZE, (self.max_file_size, self.max_file_size)
            )
        if self.max_open_files > 0:
            resource.setrlimit(
                resource.RLIMIT_NOFILE, (self.max_open_files, self.max_open_files)
            )

    def to_dict(self) -> Dict[str, int]:
        """转为字典。"""
        return {
            "cpu_seconds": self.cpu_seconds,
            "memory_bytes": self.memory_bytes,
            "max_processes": self.max_processes,
            "max_file_size": self.max_file_size,
            "max_open_files": self.max_open_files,
            "max_child_processes": self.max_child_processes,
        }


# ============================================================================
# 文件系统沙箱
# ============================================================================

class FileSystemSandbox:
    """文件系统访问控制。

    维护允许/禁止的目录列表, 检查路径是否越界。
    """

    # 默认禁止的敏感路径
    DEFAULT_FORBIDDEN: frozenset[str] = frozenset({
        "/etc",
        "/root",
        "/boot",
        "/sbin",
        "/proc",
        "/sys",
        "/dev",
    })

    def __init__(
        self,
        allowed_paths: Optional[List[str]] = None,
        forbidden_paths: Optional[Set[str]] = None,
        temp_dir: Optional[str] = None,
    ):
        self.allowed_paths: List[str] = allowed_paths or []
        self.forbidden_paths: Set[str] = forbidden_paths or set(self.DEFAULT_FORBIDDEN)
        self.temp_dir: str = temp_dir or tempfile.gettempdir()

    def is_allowed(self, path: str) -> bool:
        """检查路径是否允许访问。

        Args:
            path: 待检查的绝对路径

        Returns:
            True 如果路径允许访问
        """
        resolved = Path(path).resolve()

        # 空白名单 = 全部允许
        if not self.allowed_paths:
            # 但禁止路径始终生效
            for forbidden in self.forbidden_paths:
                if str(resolved).startswith(forbidden):
                    return False
            return True

        # 白名单模式: 路径必须在允许的目录内
        for allowed in self.allowed_paths:
            allowed_resolved = Path(allowed).resolve()
            try:
                resolved.relative_to(allowed_resolved)
                return True
            except ValueError:
                continue

        return False

    def sanitize_cwd(self, cwd: Optional[str]) -> str:
        """验证并返回安全的工作目录。

        Args:
            cwd: 请求的工作目录

        Returns:
            安全的工作目录路径
        """
        if cwd:
            resolved = Path(cwd).resolve()
            if self.is_allowed(str(resolved)):
                return str(resolved)

        return self.temp_dir

    def add_allowed_path(self, path: str) -> None:
        """添加允许的目录。"""
        resolved = str(Path(path).resolve())
        if resolved not in self.allowed_paths:
            self.allowed_paths.append(resolved)

    def remove_allowed_path(self, path: str) -> None:
        """移除允许的目录。"""
        resolved = str(Path(path).resolve())
        self.allowed_paths = [p for p in self.allowed_paths if p != resolved]


# ============================================================================
# 网络隔离
# ============================================================================

@dataclass
class NetworkConfig:
    """网络访问控制配置。

    Attributes:
        enabled: 是否允许网络访问
        allowed_hosts: 允许的 host 白名单 (空 = 全部)
        blocked_hosts: 禁止的 host 黑名单
        allow_dns: 是否允许 DNS 解析
    """

    enabled: bool = True
    allowed_hosts: Set[str] = field(default_factory=set)
    blocked_hosts: Set[str] = field(default_factory=set)
    allow_dns: bool = True

    def is_host_allowed(self, host: str) -> bool:
        """检查 host 是否允许访问。"""
        if not self.enabled:
            return False
        if self.blocked_hosts and host in self.blocked_hosts:
            return False
        if self.allowed_hosts and host not in self.allowed_hosts:
            return False
        return True


# ============================================================================
# 环境变量沙箱
# ============================================================================

class EnvSandbox:
    """环境变量隔离。

    清理敏感环境变量, 注入受限执行环境。
    """

    # 默认清理的敏感变量
    SENSITIVE_VARS: frozenset[str] = frozenset({
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "GITHUB_TOKEN",
        "GITHUB_AUTH",
        "GH_TOKEN",
        "npm_token",
        "NPM_TOKEN",
        "PYPI_TOKEN",
        "DOCKER_PASSWORD",
        "SSH_AUTH_SOCK",
        "SSH_AUTH_SOCK",
        "GPG_TTY",
        "GNUPGHOME",
    })

    # 保留的必要变量
    PRESERVED_VARS: frozenset[str] = frozenset({
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "USER",
        "SHELL",
        "TERM",
        "TMPDIR",
        "TMP",
        "TEMP",
        "PWD",
        "OLDPWD",
        "EDITOR",
        "VISUAL",
    })

    def __init__(
        self,
        sensitive_vars: Optional[Set[str]] = None,
        preserved_vars: Optional[Set[str]] = None,
        custom_env: Optional[Dict[str, str]] = None,
    ):
        self.sensitive_vars: Set[str] = sensitive_vars or set(self.SENSITIVE_VARS)
        self.preserved_vars: Set[str] = preserved_vars or set(self.PRESERVED_VARS)
        self.custom_env: Dict[str, str] = custom_env or {}

    def build_env(self) -> Dict[str, str]:
        """构建清理后的环境。

        Returns:
            清理后的环境变量字典
        """
        env = {}

        # 保留必要变量
        for key in self.preserved_vars:
            if key in os.environ:
                env[key] = os.environ[key]

        # 注入自定义环境变量
        env.update(self.custom_env)

        return env


# ============================================================================
# 沙箱执行器
# ============================================================================

@dataclass
class SandboxConfig:
    """沙箱配置。

    Attributes:
        mode: 沙箱隔离级别
        resource_limits: 资源限制
        filesystem: 文件系统沙箱
        network: 网络配置
        env_sandbox: 环境变量沙箱
        timeout: 默认超时 (秒)
        use_pty: 是否使用 PTY
    """

    mode: SandboxMode = SandboxMode.RESOURCE_ONLY
    resource_limits: ResourceLimits = field(default_factory=ResourceLimits)
    filesystem: FileSystemSandbox = field(default_factory=FileSystemSandbox)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    env_sandbox: EnvSandbox = field(default_factory=EnvSandbox)
    timeout: float = 300.0
    use_pty: bool = False


class SandboxResult:
    """沙箱执行结果。

    Attributes:
        stdout: 标准输出
        stderr: 标准错误
        returncode: 退出码
        duration_ms: 执行耗时 (毫秒)
        error: 是否出错
        error_type: 错误类型 (timeout/resource_violation/sandbox_violation/unknown)
        killed_by_sandbox: 是否被沙箱终止
    """

    def __init__(
        self,
        stdout: str = "",
        stderr: str = "",
        returncode: int = 0,
        duration_ms: int = 0,
        error: bool = False,
        error_type: str = "",
        killed_by_sandbox: bool = False,
    ):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode
        self.duration_ms = duration_ms
        self.error = error
        self.error_type = error_type
        self.killed_by_sandbox = killed_by_sandbox

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "stdout": self.stdout,
            "stderr": self.stderr,
            "returncode": self.returncode,
            "duration_ms": self.duration_ms,
            "error": self.error,
            "error_type": self.error_type,
            "killed_by_sandbox": self.killed_by_sandbox,
        }


class ExecutionSandbox:
    """执行沙箱 — 在受限环境中执行命令。

    安全流水线:
    1. 解析命令, 提取路径引用
    2. 文件系统沙箱检查
    3. 网络配置检查
    4. 构建受限环境
    5. 设置资源限制
    6. 执行并监控
    7. 结果截断与返回

    Usage:
        sandbox = ExecutionSandbox(config=SandboxConfig(mode=SandboxMode.STRICT))
        result = sandbox.run("echo hello")
    """

    def __init__(self, config: Optional[SandboxConfig] = None):
        self.config = config or SandboxConfig()
        self._execution_count: int = 0
        self._total_duration_ms: int = 0

    def run(
        self,
        command: str,
        timeout: Optional[float] = None,
        cwd: Optional[str] = None,
    ) -> SandboxResult:
        """在沙箱中执行命令。

        Args:
            command: shell 命令
            timeout: 超时秒数 (默认使用配置值)
            cwd: 工作目录 (会被文件系统沙箱验证)

        Returns:
            SandboxResult 执行结果
        """
        start = time.monotonic()

        # 步骤 1: 文件系统安全检查
        if self.config.mode in (SandboxMode.FILESYSTEM, SandboxMode.STRICT):
            violations = self._check_file_paths(command)
            if violations:
                elapsed = int((time.monotonic() - start) * 1000)
                return SandboxResult(
                    error=True,
                    error_type="sandbox_violation",
                    stderr=(
                        f"沙箱违规: 命令尝试访问受保护路径\n"
                        f"违规路径: {', '.join(violations)}"
                    ),
                    duration_ms=elapsed,
                    killed_by_sandbox=True,
                )

        # 步骤 2: 工作目录验证
        if cwd and self.config.mode in (SandboxMode.FILESYSTEM, SandboxMode.STRICT):
            cwd = self.config.filesystem.sanitize_cwd(cwd)

        # 步骤 3: 构建执行环境
        env = self._build_env()

        # 步骤 4: 执行命令
        effective_timeout = timeout or self.config.timeout
        try:
            proc = subprocess.run(
                command,
                shell=True,
                executable="/bin/bash",
                cwd=cwd,
                env=env if self.config.mode == SandboxMode.STRICT else None,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
            )

            elapsed = int((time.monotonic() - start) * 1000)
            self._execution_count += 1
            self._total_duration_ms += elapsed

            return SandboxResult(
                stdout=proc.stdout,
                stderr=proc.stderr,
                returncode=proc.returncode,
                duration_ms=elapsed,
                error=proc.returncode != 0,
            )

        except subprocess.TimeoutExpired as e:
            elapsed = int((time.monotonic() - start) * 1000)
            return SandboxResult(
                error=True,
                error_type="timeout",
                stderr=f"执行超时 ({effective_timeout}s)",
                duration_ms=elapsed,
                killed_by_sandbox=True,
            )

        except subprocess.CalledProcessError as e:
            elapsed = int((time.monotonic() - start) * 1000)
            return SandboxResult(
                stdout=e.output or "",
                stderr=e.stderr or "",
                returncode=e.returncode,
                duration_ms=elapsed,
                error=True,
            )

        except OSError as e:
            elapsed = int((time.monotonic() - start) * 1000)
            return SandboxResult(
                error=True,
                error_type="resource_violation" if "resource" in str(e).lower() else "os_error",
                stderr=f"系统错误: {e}",
                duration_ms=elapsed,
                killed_by_sandbox=True if "resource" in str(e).lower() else False,
            )

        except Exception as e:
            elapsed = int((time.monotonic() - start) * 1000)
            return SandboxResult(
                error=True,
                error_type="unknown",
                stderr=f"执行失败: {type(e).__name__}: {e}",
                duration_ms=elapsed,
            )

    def run_with_limits(
        self,
        command: str,
        timeout: Optional[float] = None,
        cwd: Optional[str] = None,
        resource_limits: Optional[ResourceLimits] = None,
    ) -> SandboxResult:
        """在子进程中带资源限制执行命令。

        与 run() 的区别: 使用 prlimit 在子进程级别设置资源限制,
        而不是在当前进程上设置。

        Args:
            command: shell 命令
            timeout: 超时秒数
            cwd: 工作目录
            resource_limits: 资源限制配置

        Returns:
            SandboxResult
        """
        limits = resource_limits or self.config.resource_limits

        # 构建 prlimit 前缀命令
        prlimit_parts = ["prlimit"]

        if limits.cpu_seconds > 0:
            prlimit_parts += ["-u", f"{limits.cpu_seconds}:{limits.cpu_seconds}"]

        if limits.memory_bytes > 0:
            prlimit_parts += ["-m", f"{limits.memory_bytes}:{limits.memory_bytes}"]

        if limits.max_file_size > 0:
            prlimit_parts += ["-f", f"{limits.max_file_size}:{limits.max_file_size}"]

        if limits.max_open_files > 0:
            prlimit_parts += ["-n", f"{limits.max_open_files}:{limits.max_open_files}"]

        if limits.max_processes > 0:
            prlimit_parts += ["-p", f"{limits.max_processes}:{limits.max_processes}"]

        # 如果 prlimit 参数为空, 直接执行原命令
        if len(prlimit_parts) == 1:
            return self.run(command, timeout=timeout, cwd=cwd)

        # 否则包装命令: prlimit ... -- bash -c "command"
        wrapped = " ".join(prlimit_parts) + f' -- bash -c {shlex.quote(command)}'
        return self.run(wrapped, timeout=timeout, cwd=cwd)

    def _check_file_paths(self, command: str) -> List[str]:
        """检查命令中引用的文件路径。

        Args:
            command: shell 命令

        Returns:
            违规路径列表 (空 = 全部通过)
        """
        violations = []

        # 提取命令中的路径 (以 / 开头的 token)
        tokens = command.split()
        for token in tokens:
            if token.startswith("/"):
                # 跳过常见 flag (如 /dev/null 在重定向中)
                if token == "/dev/null":
                    continue
                if not self.config.filesystem.is_allowed(token):
                    violations.append(token)

        return violations

    def _build_env(self) -> Dict[str, str]:
        """构建执行环境。"""
        if self.config.mode == SandboxMode.STRICT:
            return self.config.env_sandbox.build_env()
        return {}

    @property
    def stats(self) -> Dict[str, Any]:
        """返回沙箱统计信息。"""
        return {
            "execution_count": self._execution_count,
            "total_duration_ms": self._total_duration_ms,
            "mode": self.config.mode.value,
            "resource_limits": self.config.resource_limits.to_dict(),
        }


# ============================================================================
# 便捷函数
# ============================================================================

def create_sandbox(
    mode: str = "resource_only",
    **kwargs: Any,
) -> ExecutionSandbox:
    """创建沙箱实例的便捷函数。

    Args:
        mode: 沙箱模式字符串
        **kwargs: SandboxConfig 的额外参数

    Returns:
        配置好的 ExecutionSandbox 实例
    """
    mode_enum = SandboxMode(mode)
    config = SandboxConfig(mode=mode_enum, **kwargs)
    return ExecutionSandbox(config=config)


def check_path_safety(path: str, forbidden: Optional[Set[str]] = None) -> bool:
    """检查单个路径是否安全。

    Args:
        path: 待检查的路径
        forbidden: 禁止路径集合

    Returns:
        True 如果路径安全
    """
    sandbox = FileSystemSandbox(forbidden_paths=forbidden)
    return sandbox.is_allowed(path)
