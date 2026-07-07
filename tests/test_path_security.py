"""路径安全模块测试 — path_security.py

测试覆盖:
1. has_traversal_component — 路径遍历检测 (8 tests)
2. validate_within_dir — 目录内验证 (6 tests)
3. is_blocked_device — 阻止设备检测 (8 tests)
4. is_sensitive_path — 敏感路径检测 (6 tests)
5. check_path — 综合安全检查 (8 tests)
"""

import os
import sys
import tempfile

# 确保可以导入 src 下的模块
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from core.path_security import (
    PathCheckResult,
    check_path,
    has_traversal_component,
    is_blocked_device,
    is_sensitive_path,
    validate_within_dir,
)

# ══════════════════════════════════════════════════════════════════════
# 1. 路径遍历检测 — has_traversal_component (8 tests)
# ══════════════════════════════════════════════════════════════════════


class TestTraversalDetection:
    """路径遍历组件检测测试"""

    def test_traversal_double_dot(self) -> None:
        """../ 基本遍历检测"""
        assert has_traversal_component("../etc/passwd") is True

    def test_traversal_double_dot_slash(self) -> None:
        """../../ 嵌套遍历检测"""
        assert has_traversal_component("../../etc/passwd") is True

    def test_no_traversal_simple(self) -> None:
        """正常相对路径不应被标记"""
        assert has_traversal_component("foo/bar.txt") is False

    def test_no_traversal_abs(self) -> None:
        """正常绝对路径不应被标记"""
        assert has_traversal_component("/home/user/document.txt") is False

    def test_url_encoded_traversal(self) -> None:
        """URL 编码的遍历 (%2e%2e) 应被检测"""
        assert has_traversal_component("%2e%2e/etc/passwd") is True
        assert has_traversal_component("%2E%2E/etc/passwd") is True

    def test_double_url_encoded(self) -> None:
        """双重 URL 编码的遍历 (%252e%252e) 应被检测"""
        assert has_traversal_component("%252e%252e/etc/passwd") is True

    def test_nested_traversal(self) -> None:
        """深层嵌套遍历路径应被检测"""
        assert has_traversal_component("a/b/c/../../../etc/shadow") is True

    def test_filename_with_dotdot_not_traversal(self) -> None:
        """文件名中包含 .. 但非路径分隔的不应被标记为遍历"""
        # "file..txt" 中的 .. 不是路径遍历组件
        assert has_traversal_component("file..txt") is False
        assert has_traversal_component("dir/file..txt") is False


# ══════════════════════════════════════════════════════════════════════
# 2. validate_within_dir (6 tests)
# ══════════════════════════════════════════════════════════════════════


class TestValidateWithinDir:
    """目录内路径验证测试"""

    def test_within_dir_yes(self) -> None:
        """路径在根目录内应返回 True"""
        assert validate_within_dir("/home/user/data/file.txt", "/home/user/data") is True

    def test_within_dir_nested(self) -> None:
        """嵌套子路径在根目录内应返回 True"""
        assert validate_within_dir(
            "/home/user/data/sub1/sub2/file.txt", "/home/user/data"
        ) is True

    def test_outside_dir(self) -> None:
        """路径不在根目录内应返回 False"""
        assert validate_within_dir("/home/other/file.txt", "/home/user/data") is False

    def test_relative_inside(self) -> None:
        """相对路径在 CWD 下应被正确解析并验证"""
        cwd = os.getcwd()
        assert validate_within_dir("file.txt", cwd) is True

    def test_relative_outside(self) -> None:
        """相对路径超出 root 应返回 False"""
        assert validate_within_dir("file.txt", "/tmp/nonexistent_root") is False

    def test_path_traversal_outside(self) -> None:
        """路径遍历企图逃逸 root 应返回 False"""
        root = "/home/user/data"
        escape_path = "/home/user/data/../../etc/passwd"
        assert validate_within_dir(escape_path, root) is False


# ══════════════════════════════════════════════════════════════════════
# 3. is_blocked_device (8 tests)
# ══════════════════════════════════════════════════════════════════════


class TestIsBlockedDevice:
    """阻止设备文件检测测试"""

    def test_dev_zero(self) -> None:
        """/dev/zero 应被阻止"""
        assert is_blocked_device("/dev/zero") is True

    def test_dev_random(self) -> None:
        """/dev/random 应被阻止"""
        assert is_blocked_device("/dev/random") is True

    def test_dev_urandom(self) -> None:
        """/dev/urandom 应被阻止"""
        assert is_blocked_device("/dev/urandom") is True

    def test_dev_full(self) -> None:
        """/dev/full 应被阻止"""
        assert is_blocked_device("/dev/full") is True

    def test_proc_environ(self) -> None:
        """/proc/self/environ 应被阻止"""
        assert is_blocked_device("/proc/self/environ") is True

    def test_proc_cmdline(self) -> None:
        """/proc/self/cmdline 应被阻止"""
        assert is_blocked_device("/proc/self/cmdline") is True

    def test_proc_maps(self) -> None:
        """/proc/self/maps 应被阻止"""
        assert is_blocked_device("/proc/self/maps") is True

    def test_not_blocked_regular_file(self) -> None:
        """普通文件不应被阻止"""
        assert is_blocked_device("/home/user/document.txt") is False
        assert is_blocked_device("/tmp/output.log") is False


# ══════════════════════════════════════════════════════════════════════
# 4. is_sensitive_path (6 tests)
# ══════════════════════════════════════════════════════════════════════


class TestIsSensitivePath:
    """敏感路径检测测试"""

    def test_etc_path(self) -> None:
        """/etc/ 路径应被标记为敏感"""
        assert is_sensitive_path("/etc/passwd") is True
        assert is_sensitive_path("/etc/shadow") is True

    def test_boot_path(self) -> None:
        """/boot/ 路径应被标记为敏感"""
        assert is_sensitive_path("/boot/vmlinuz") is True
        assert is_sensitive_path("/boot/grub/grub.cfg") is True

    def test_systemd_path(self) -> None:
        """/usr/lib/systemd/ 路径应被标记为敏感"""
        assert is_sensitive_path("/usr/lib/systemd/system/evil.service") is True

    def test_docker_socket(self) -> None:
        """Docker socket 路径应被标记为敏感"""
        assert is_sensitive_path("/var/run/docker.sock") is True
        assert is_sensitive_path("/run/docker.sock") is True

    def test_private_etc(self) -> None:
        """/private/etc/ (macOS 风格) 应被标记为敏感"""
        assert is_sensitive_path("/private/etc/passwd") is True

    def test_not_sensitive_regular(self) -> None:
        """普通用户路径不应被标记为敏感"""
        assert is_sensitive_path("/home/user/project/main.py") is False
        assert is_sensitive_path("/tmp/data.csv") is False


# ══════════════════════════════════════════════════════════════════════
# 5. check_path 综合检查 (8 tests)
# ══════════════════════════════════════════════════════════════════════


class TestCheckPath:
    """综合路径安全检查测试"""

    def test_safe_path(self) -> None:
        """安全路径应通过所有检查"""
        result = check_path("/home/user/document.txt")
        assert result.is_safe is True
        assert result.is_traversal is False
        assert result.is_device is False
        assert result.is_sensitive is False
        assert "通过" in result.message

    def test_traversal_unsafe(self) -> None:
        """路径遍历应导致检查失败"""
        result = check_path("../etc/passwd")
        assert result.is_safe is False
        assert result.is_traversal is True

    def test_device_unsafe(self) -> None:
        """设备文件应导致检查失败"""
        result = check_path("/dev/zero")
        assert result.is_safe is False
        assert result.is_device is True

    def test_sensitive_unsafe(self) -> None:
        """敏感路径(未授权)应导致检查失败"""
        result = check_path("/etc/shadow")
        assert result.is_safe is False
        assert result.is_sensitive is True

    def test_sensitive_allowed(self) -> None:
        """敏感路径在 allow_sensitive=True 时应通过"""
        result = check_path("/etc/shadow", allow_sensitive=True)
        assert result.is_safe is True
        assert result.is_sensitive is True  # 仍然标记为敏感

    def test_root_restriction(self) -> None:
        """超出 root 限制应导致检查失败"""
        result = check_path("/home/other/file.txt", root="/home/user/data")
        assert result.is_safe is False
        assert "路径超出根目录限制" in result.message

    def test_multiple_violations(self) -> None:
        """多重违规应全部被记录"""
        # /dev/../../../dev/zero 包含 .. (遍历) 且 realpath 解析为 /dev/zero (设备)
        result = check_path("/dev/../../../dev/zero")
        assert result.is_safe is False
        assert result.is_traversal is True
        assert result.is_device is True

    def test_message_content(self) -> None:
        """错误消息应包含具体违规描述"""
        result = check_path("../etc/passwd")
        assert "路径安全警告" in result.message
        assert "路径遍历" in result.message
