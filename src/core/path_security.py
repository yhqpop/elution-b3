"""路径安全模块 — 路径遍历防护、设备文件阻止与敏感路径检测。

设计哲学
--------
借鉴 Hermes file_tools.py + path_security.py 的路径安全机制：

1. **路径遍历防护** — 检测 .. 组件，确保解析后路径在 root 内
2. **设备文件阻止** — /dev/zero, /dev/random, /proc/*/environ 等
3. **敏感路径写入阻止** — /etc/, /boot/, /usr/lib/systemd/
4. **符号链接感知** — 逐跳检查 symlink 目标，防止通过 symlink 绕过

安全原则
--------
- 路径安全检查必须跟随符号链接链，而非仅检查字面路径
- 设备文件检测在打开文件前进行
- 敏感路径写入需要额外审批
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import Final


# ──────────────────────────────────────────────────────────────────────
# 阻止的设备路径
# ──────────────────────────────────────────────────────────────────────

_BLOCKED_DEVICE_EXACT: Final[frozenset[str]] = frozenset({
    # 无限输出设备
    "/dev/zero",
    "/dev/random",
    "/dev/urandom",
    "/dev/full",
    # 阻塞等待输入设备
    "/dev/stdin",
    "/dev/tty",
    "/dev/console",
    # 无意义读取
    "/dev/stdout",
    "/dev/stderr",
    # fd 别名
    "/dev/fd/0",
    "/dev/fd/1",
    "/dev/fd/2",
})

# /proc 信息泄露路径
_PROC_LEAK_PATTERNS: Final[frozenset[str]] = frozenset({
    "/proc/self/environ",
    "/proc/self/cmdline",
    "/proc/self/maps",
    "/proc/self/status",
})


# ──────────────────────────────────────────────────────────────────────
# 敏感路径前缀
# ──────────────────────────────────────────────────────────────────────

_SENSITIVE_PREFIXES: Final[frozenset[str]] = frozenset({
    "/etc/",
    "/boot/",
    "/usr/lib/systemd/",
    "/private/etc/",
    "/private/var/",
})

# Docker socket 等特殊路径
_SENSITIVE_EXACT: Final[frozenset[str]] = frozenset({
    "/var/run/docker.sock",
    "/run/docker.sock",
})


# ──────────────────────────────────────────────────────────────────────
# 路径遍历检测
# ──────────────────────────────────────────────────────────────────────

def has_traversal_component(path: str) -> bool:
    """检查路径是否包含遍历组件 (.. 或 ../)。

    Args:
        path: 待检查的路径字符串

    Returns:
        True 如果包含路径遍历组件
    """
    # 检测 .. 组件（包括 ./../, /../ 等形式）
    if ".." in path.split(os.sep):
        return True
    # 也检测 URL 编码的遍历
    if "%2e%2e" in path.lower() or "%2E%2E" in path:
        return True
    if "%252e%252e" in path.lower():  # 双重编码
        return True
    return False


def validate_within_dir(path: str, root: str) -> bool:
    """验证解析后的路径是否在指定目录内。

    通过 os.path.realpath 解析符号链接和相对路径后比较。

    Args:
        path: 待验证的路径
        root: 根目录路径

    Returns:
        True 如果解析后路径在 root 内
    """
    try:
        # 将相对路径转为绝对路径
        if not os.path.isabs(path):
            path = os.path.abspath(path)

        # 解析符号链接
        real_path = os.path.realpath(path)
        real_root = os.path.realpath(root)

        # 确保 root 以分隔符结尾用于前缀比较
        if not real_root.endswith(os.sep):
            real_root_check = real_root + os.sep
        else:
            real_root_check = real_root

        # 路径必须在 root 内或等于 root
        return real_path == real_root or real_path.startswith(real_root_check)
    except (OSError, ValueError):
        return False


# ──────────────────────────────────────────────────────────────────────
# 设备文件检测
# ──────────────────────────────────────────────────────────────────────

def is_blocked_device(filepath: str, *, follow_symlinks: bool = True) -> bool:
    """检查路径是否为阻止的设备文件。

    Args:
        filepath: 待检查的文件路径
        follow_symlinks: 是否跟随符号链接（默认 True）

    Returns:
        True 如果路径指向阻止的设备文件
    """
    # 第一步: 检查字面路径
    _filepath = filepath.rstrip()
    if _filepath in _BLOCKED_DEVICE_EXACT:
        return True
    if _filepath in _PROC_LEAK_PATTERNS:
        return True

    # 第二步: 检查 /proc/*/environ 等模式
    if re.match(r'/proc/\d+/(environ|cmdline|maps|status|fd)/?', _filepath):
        return True

    # 第三步: 跟随符号链接
    if follow_symlinks:
        try:
            # 逐跳检查 symlink（最多 20 跳防止循环）
            current = _filepath
            for _ in range(20):
                # 解析符号链接
                if os.path.islink(current):
                    target = os.readlink(current)
                    # 如果目标是绝对路径，直接检查
                    if os.path.isabs(target):
                        if target in _BLOCKED_DEVICE_EXACT or target in _PROC_LEAK_PATTERNS:
                            return True
                        if re.match(r'/proc/\d+/(environ|cmdline|maps|status|fd)/?', target):
                            return True
                        current = target
                    else:
                        # 相对路径，解析为绝对路径
                        parent = os.path.dirname(current)
                        current = os.path.normpath(os.path.join(parent, target))
                else:
                    # 不是符号链接，检查最终路径
                    final = os.path.realpath(current)
                    if final in _BLOCKED_DEVICE_EXACT or final in _PROC_LEAK_PATTERNS:
                        return True
                    if re.match(r'/proc/\d+/(environ|cmdline|maps|status|fd)/?', final):
                        return True
                    break
        except (OSError, ValueError):
            # 路径不存在或无法读取，保守放行
            pass

    return False


# ──────────────────────────────────────────────────────────────────────
# 敏感路径检测
# ──────────────────────────────────────────────────────────────────────

def is_sensitive_path(filepath: str) -> bool:
    """检查路径是否为敏感系统路径。

    Args:
        filepath: 待检查的文件路径

    Returns:
        True 如果路径指向敏感系统路径
    """
    _filepath = filepath.rstrip()

    # 精确匹配
    if _filepath in _SENSITIVE_EXACT:
        return True

    # 前缀匹配
    for prefix in _SENSITIVE_PREFIXES:
        if _filepath.startswith(prefix):
            return True

    # 解析符号链接后再次检查
    try:
        real = os.path.realpath(_filepath)
        if real in _SENSITIVE_EXACT:
            return True
        for prefix in _SENSITIVE_PREFIXES:
            if real.startswith(prefix):
                return True
    except (OSError, ValueError):
        pass

    return False


# ──────────────────────────────────────────────────────────────────────
# 综合安全检查
# ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PathCheckResult:
    """路径安全检查结果。

    Attributes:
        is_safe: 路径是否安全
        is_traversal: 是否包含路径遍历
        is_device: 是否指向阻止的设备
        is_sensitive: 是否指向敏感路径
        message: 检查结果描述
    """
    is_safe: bool
    is_traversal: bool
    is_device: bool
    is_sensitive: bool
    message: str


def check_path(
    filepath: str,
    *,
    root: str | None = None,
    allow_sensitive: bool = False,
    follow_symlinks: bool = True,
) -> PathCheckResult:
    """执行综合路径安全检查。

    Args:
        filepath: 待检查的文件路径
        root: 可选的根目录限制（如果设置，路径必须在 root 内）
        allow_sensitive: 是否允许敏感路径
        follow_symlinks: 是否跟随符号链接

    Returns:
        PathCheckResult 检查结果
    """
    reasons = []

    # 检查路径遍历
    traversal = has_traversal_component(filepath)
    if traversal:
        reasons.append("包含路径遍历组件 (..)")

    # 检查是否在指定根目录内
    if root is not None:
        if not validate_within_dir(filepath, root):
            reasons.append(f"路径超出根目录限制: {root}")

    # 检查设备文件
    device = is_blocked_device(filepath, follow_symlinks=follow_symlinks)
    if device:
        reasons.append("指向阻止的设备文件")

    # 检查敏感路径
    sensitive = is_sensitive_path(filepath)
    if sensitive and not allow_sensitive:
        reasons.append("指向敏感系统路径")

    is_safe = not reasons

    if is_safe:
        message = "路径安全检查通过"
    else:
        message = "路径安全警告: " + "; ".join(reasons)

    return PathCheckResult(
        is_safe=is_safe,
        is_traversal=traversal,
        is_device=device,
        is_sensitive=sensitive,
        message=message,
    )


__all__ = [
    "has_traversal_component",
    "validate_within_dir",
    "is_blocked_device",
    "is_sensitive_path",
    "PathCheckResult",
    "check_path",
]
