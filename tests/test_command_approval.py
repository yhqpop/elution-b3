"""命令审批模块测试 — 覆盖 hardline 检测、危险模式检测、命令规范化、审批状态机。

测试策略：
- Hardline 绝对阻止：每个类别至少 1 个正向用例 + 1 个安全命令负向用例。
- 命令规范化：7 步管线全覆盖，包括混淆绕过场景。
- Decision 数据类：属性、frozen、allows_execution、is_blocked。
- CommandApproval 审批模式：MANUAL / AUTO / OFF 三种模式 × hardline/dangerous/safe。
- Allowlist：添加、移除、绕过 AUTO 阻止。
- 模块级便捷函数：单例、check_command。
- 边界情况：空命令、空白命令、大小写不敏感。
"""

import pytest

from src.core.command_approval import (
    CommandApproval,
    CommandApprovalMode,
    Decision,
    _normalize_command,
    check_command,
    get_default_approval,
    get_hardline_info,
    is_dangerous,
    is_hardline,
)


# ═══════════════════════════════════════════════════════════════════════
# 1. Hardline 检测 (12 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestHardlineDetection:
    """Hardline 绝对阻止模式的检测测试。"""

    def test_rm_rf_root(self):
        """rm -rf / 及其变体应被 hardline 阻止。"""
        assert is_hardline("rm -rf /") is True
        assert is_hardline("rm -rf / ") is True
        assert is_hardline("rm -fr /") is True
        assert is_hardline("rm -rf / --no-preserve-root") is True

    def test_rm_rf_system_dirs(self):
        """rm -rf 系统目录应被 hardline 阻止。"""
        assert is_hardline("rm -rf /etc") is True
        assert is_hardline("rm -rf /usr") is True
        assert is_hardline("rm -rf /var") is True
        assert is_hardline("rm -rf /bin") is True
        assert is_hardline("rm -rf /sbin") is True
        assert is_hardline("rm -rf /boot") is True
        assert is_hardline("rm -rf /lib") is True
        assert is_hardline("rm -rf /root") is True

    def test_rm_rf_home(self):
        """rm -rf 家目录应被 hardline 阻止。"""
        assert is_hardline("rm -rf ~") is True
        assert is_hardline("rm -rf ~ ") is True
        assert is_hardline("rm -rf $HOME") is True
        assert is_hardline("rm -rf $HOME ") is True
        assert is_hardline("rm -rf /home") is True

    def test_mkfs(self):
        """mkfs 格式化应被 hardline 阻止。"""
        assert is_hardline("mkfs.ext4 /dev/sda1") is True
        assert is_hardline("mkfs /dev/sdb") is True
        assert is_hardline("mkfs -t xfs /dev/nvme0n1") is True

    def test_dd_block_device(self):
        """dd 写入块设备应被 hardline 阻止。"""
        assert is_hardline("dd if=image.iso of=/dev/sda") is True
        assert is_hardline("dd bs=4M if=file of=/dev/nvme0n1") is True
        assert is_hardline("dd of=/dev/sdb count=1") is True
        assert is_hardline("dd if=data of=/dev/vda") is True
        assert is_hardline("dd of=/dev/mmcblk0") is True
        assert is_hardline("dd of=/dev/xvda") is True

    def test_redirect_block_device(self):
        """重定向到块设备应被 hardline 阻止。"""
        assert is_hardline("> /dev/sda") is True
        assert is_hardline("echo test > /dev/sda1") is True
        assert is_hardline("> /dev/nvme0n1") is True
        assert is_hardline("cat file > /dev/hda") is True

    def test_fork_bomb(self):
        """fork bomb 应被 hardline 阻止。"""
        assert is_hardline(":(){ :|:& };") is True
        assert is_hardline(":() { : | :; & }") is True

    def test_kill_all(self):
        """kill -1 杀死所有进程应被 hardline 阻止。"""
        assert is_hardline("kill -1") is True

    def test_shutdown_reboot(self):
        """shutdown/reboot/halt/poweroff 应被 hardline 阻止。"""
        assert is_hardline("shutdown now") is True
        assert is_hardline("shutdown -h now") is True
        assert is_hardline("reboot") is True
        assert is_hardline("halt") is True
        assert is_hardline("poweroff") is True

    def test_init_shutdown(self):
        """init 0/6 和 systemctl poweroff/reboot 应被 hardline 阻止。"""
        assert is_hardline("init 0") is True
        assert is_hardline("init 6") is True
        assert is_hardline("systemctl poweroff") is True
        assert is_hardline("systemctl reboot") is True
        assert is_hardline("telinit 0") is True

    def test_not_hardline_safe_cmd(self):
        """安全命令不应触发 hardline。"""
        assert is_hardline("ls -la") is False
        assert is_hardline("cat file.txt") is False
        assert is_hardline("echo hello") is False
        assert is_hardline("cd /tmp") is False
        assert is_hardline("python script.py") is False
        assert is_hardline("git status") is False
        assert is_hardline("mkdir newdir") is False

    def test_hardline_case_insensitive(self):
        """Hardline 检测应大小写不敏感。"""
        assert is_hardline("RM -RF /") is True
        assert is_hardline("MKFS.ext4 /dev/sda1") is True
        assert is_hardline("SHUTDOWN now") is True
        assert is_hardline("DD if=x of=/dev/sda") is True
        assert is_hardline("Reboot") is True


# ═══════════════════════════════════════════════════════════════════════
# 2. 命令规范化 (8 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestCommandNormalization:
    """命令规范化 7 步管线测试。"""

    def test_ansi_stripping(self):
        """ANSI 转义序列应被剥离。"""
        result = _normalize_command("\x1b[31mrm\x1b[0m -rf /")
        assert result == "rm -rf /"
        # 嵌套 ANSI 序列
        result2 = _normalize_command("\x1b[1;31mrm\x1b[0m -rf \x1b[32m/\x1b[0m")
        assert result2 == "rm -rf /"

    def test_null_byte_removal(self):
        """Null 字节应被剥离。"""
        result = _normalize_command("rm\x00 -\x00rf /")
        assert result == "rm -rf /"
        # 多个连续 null 字节
        result2 = _normalize_command("r\x00\x00\x00m -rf /")
        assert result2 == "rm -rf /"

    def test_unicode_nfk(self):
        """Unicode NFKC 归一化应将全角字符转换为半角。"""
        # 全角 'ｒｍ' 应归一化为半角 'rm'
        result = _normalize_command("ｒｍ -ｒｆ /")
        assert "rm -rf" in result.lower() or result == "rm -rf /"

    def test_path_folding(self):
        """常见 home 路径应被折叠为 ~ 简写。"""
        result = _normalize_command("cat /home/user/.bashrc")
        assert "~/.bashrc" in result
        result2 = _normalize_command("cat /home/admin/.profile")
        assert "~/.profile" in result2
        result3 = _normalize_command("cat /home/test/.ssh/id_rsa")
        assert "~/.ssh" in result3

    def test_backslash_escape_removal(self):
        """反斜杠转义应被剥离以对抗 rm\\ -rf 类混淆。"""
        result = _normalize_command("rm\\ -rf /")
        assert "rm" in result and "-rf" in result and "/" in result
        # 更复杂的转义
        result2 = _normalize_command("r\\m -rf /")
        assert "rm -rf /" in result2

    def test_empty_string_injection_removal(self):
        """空字符串注入应被剥离以对抗 r''m 类混淆。"""
        result = _normalize_command("r''m -rf /")
        assert "rm -rf /" in result
        result2 = _normalize_command('r""m -rf /')
        assert "rm -rf /" in result2

    def test_extra_whitespace_normalization(self):
        """多余空白应被归一化为单个空格并去除首尾空白。"""
        result = _normalize_command("  rm    -rf    /  ")
        assert result == "rm -rf /"
        # 制表符、多行
        result2 = _normalize_command("\trm\t-\nrf\t/\n")
        assert result2 == "rm -rf /"

    def test_full_normalization_pipeline(self):
        """完整管线测试 — ANSI + null + 转义 + 空白同时存在。"""
        raw = "\x1b[31mr\x00m\\  \x00 -rf /  "
        result = _normalize_command(raw)
        assert result == "rm -rf /"


# ═══════════════════════════════════════════════════════════════════════
# 3. Decision 数据类测试 (6 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestDecisionDataclass:
    """Decision 数据类的属性与行为测试。"""

    def test_decision_allow(self):
        """allow 动作的 Decision。"""
        d = Decision(action="allow", reason="安全")
        assert d.action == "allow"
        assert d.allows_execution is True
        assert d.is_blocked is False

    def test_decision_deny(self):
        """deny 动作的 Decision。"""
        d = Decision(action="deny", reason="危险", pattern_name="test", severity="high")
        assert d.action == "deny"
        assert d.allows_execution is False
        assert d.is_blocked is True

    def test_decision_approve(self):
        """approve 动作的 Decision。"""
        d = Decision(action="approve", reason="需要审批")
        assert d.action == "approve"
        assert d.allows_execution is False
        assert d.is_blocked is True

    def test_decision_frozen(self):
        """Decision 应为 frozen（不可变）。"""
        d = Decision(action="allow", reason="安全")
        with pytest.raises(Exception):  # FrozenInstanceError
            d.action = "deny"

    def test_decision_default_pattern_name(self):
        """未指定 pattern_name 时应为空字符串。"""
        d = Decision(action="allow", reason="安全")
        assert d.pattern_name == ""
        assert d.severity == ""

    def test_decision_all_fields(self):
        """完整字段的 Decision。"""
        d = Decision(action="deny", reason="测试", pattern_name="rm_rf_root", severity="hardline")
        assert d.action == "deny"
        assert d.reason == "测试"
        assert d.pattern_name == "rm_rf_root"
        assert d.severity == "hardline"


# ═══════════════════════════════════════════════════════════════════════
# 4. CommandApproval 审批模式 (9 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestApprovalModes:
    """三种审批模式的行为验证。"""

    # ── MANUAL 模式 ──

    def test_manual_safe_command(self):
        """MANUAL 模式下安全命令应直接 allow。"""
        approval = CommandApproval(mode=CommandApprovalMode.MANUAL)
        d = approval.check("ls -la")
        assert d.action == "allow"
        assert d.allows_execution is True

    def test_manual_dangerous_command(self):
        """MANUAL 模式下危险命令应 require approve。"""
        approval = CommandApproval(mode=CommandApprovalMode.MANUAL)
        d = approval.check("rm -r /tmp/old")
        assert d.action == "approve"
        assert d.is_blocked is True

    def test_manual_hardline_command(self):
        """MANUAL 模式下 hardline 命令应 deny。"""
        approval = CommandApproval(mode=CommandApprovalMode.MANUAL)
        d = approval.check("rm -rf /")
        assert d.action == "deny"
        assert d.severity == "hardline"

    # ── AUTO 模式 ──

    def test_auto_safe_command(self):
        """AUTO 模式下安全命令应直接 allow。"""
        approval = CommandApproval(mode=CommandApprovalMode.AUTO)
        d = approval.check("ls -la")
        assert d.action == "allow"

    def test_auto_dangerous_command(self):
        """AUTO 模式下危险命令应自动 deny。"""
        approval = CommandApproval(mode=CommandApprovalMode.AUTO)
        d = approval.check("rm -r /tmp/old")
        assert d.action == "deny"

    def test_auto_hardline_command(self):
        """AUTO 模式下 hardline 命令应 deny。"""
        approval = CommandApproval(mode=CommandApprovalMode.AUTO)
        d = approval.check("rm -rf /")
        assert d.action == "deny"
        assert d.severity == "hardline"

    # ── OFF 模式 ──

    def test_off_safe_command(self):
        """OFF 模式下安全命令应直接 allow。"""
        approval = CommandApproval(mode=CommandApprovalMode.OFF)
        d = approval.check("ls -la")
        assert d.action == "allow"

    def test_off_dangerous_command(self):
        """OFF 模式下危险命令应放行 allow。"""
        approval = CommandApproval(mode=CommandApprovalMode.OFF)
        d = approval.check("rm -r /tmp/old")
        assert d.action == "allow"

    def test_off_hardline_command(self):
        """OFF 模式下 hardline 命令仍应绝对阻止。"""
        approval = CommandApproval(mode=CommandApprovalMode.OFF)
        d = approval.check("rm -rf /")
        assert d.action == "deny"
        assert d.severity == "hardline"


# ═══════════════════════════════════════════════════════════════════════
# 5. Allowlist (4 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestAllowlist:
    """允许列表功能测试。"""

    def test_add_allowlist(self):
        """添加模式到允许列表。"""
        approval = CommandApproval(mode=CommandApprovalMode.AUTO)
        approval.add_allowlist("recursive_delete")
        assert "recursive_delete" in approval.allowlist

    def test_remove_allowlist(self):
        """从允许列表中移除模式。"""
        approval = CommandApproval(mode=CommandApprovalMode.AUTO)
        approval.add_allowlist("recursive_delete")
        approval.remove_allowlist("recursive_delete")
        assert "recursive_delete" not in approval.allowlist

    def test_allowlist_bypass_auto(self):
        """允许列表应绕过 AUTO 模式的自动阻止。"""
        approval = CommandApproval(
            mode=CommandApprovalMode.AUTO,
            allowlist={"recursive_delete"},
        )
        d = approval.check("rm -r /tmp/old")
        assert d.action == "allow"
        assert "已在允许列表中" in d.reason

    def test_list_patterns(self):
        """list_patterns 应返回所有危险模式的详细信息。"""
        approval = CommandApproval(mode=CommandApprovalMode.MANUAL)
        patterns = approval.list_patterns()
        assert len(patterns) > 0
        # 每个模式应包含 name, severity, description, allowed
        for p in patterns:
            assert "name" in p
            assert "severity" in p
            assert "description" in p
            assert "allowed" in p
            assert isinstance(p["allowed"], bool)


# ═══════════════════════════════════════════════════════════════════════
# 6. is_dangerous 函数测试 (6 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestIsDangerous:
    """is_dangerous 公共 API 测试。"""

    def test_dangerous_recursive_delete(self):
        """rm -r 应被检测为危险。"""
        ok, name, desc, _ = is_dangerous("rm -r /tmp/old_dir")
        assert ok is True
        assert name == "recursive_delete"

    def test_dangerous_chmod_777(self):
        """chmod 777 应被检测为危险。"""
        ok, name, desc, _ = is_dangerous("chmod 777 /tmp/file")
        assert ok is True
        assert name == "chmod_world_writable"

    def test_dangerous_database_drop(self):
        """DROP TABLE 应被检测为危险。"""
        ok, name, desc, _ = is_dangerous("DROP TABLE users;")
        assert ok is True
        assert name == "database_drop"

    def test_dangerous_bash_c(self):
        """bash -c 应被检测为危险。"""
        ok, name, desc, _ = is_dangerous("bash -c 'echo hello'")
        assert ok is True
        assert name == "bash_c"

    def test_dangerous_git_reset_hard(self):
        """git reset --hard 应被检测为危险。"""
        ok, name, desc, _ = is_dangerous("git reset --hard HEAD~1")
        assert ok is True
        assert name == "git_reset_hard"

    def test_not_dangerous_safe_cmd(self):
        """安全命令不应被 is_dangerous 检测。"""
        ok, name, desc, _ = is_dangerous("ls -la /tmp")
        assert ok is False
        assert name == ""
        assert desc == ""


# ═══════════════════════════════════════════════════════════════════════
# 7. get_hardline_info 函数测试 (3 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestGetHardlineInfo:
    """get_hardline_info 公共 API 测试。"""

    def test_get_hardline_info_match(self):
        """匹配 hardline 时应返回 True 和正确的信息。"""
        ok, name, desc = get_hardline_info("rm -rf /")
        assert ok is True
        assert name == "rm_rf_root"
        assert "递归删除根文件系统" in desc

    def test_get_hardline_info_no_match(self):
        """不匹配时应返回 False 和空信息。"""
        ok, name, desc = get_hardline_info("ls -la")
        assert ok is False
        assert name == ""
        assert desc == ""

    def test_get_hardline_info_returns_correct_name(self):
        """不同 hardline 模式应返回正确的 pattern_name。"""
        _, name1, _ = get_hardline_info("mkfs.ext4 /dev/sda1")
        assert name1 == "mkfs_format"
        _, name2, _ = get_hardline_info(":(){ :|:& };")
        assert name2 == "fork_bomb"
        _, name3, _ = get_hardline_info("shutdown now")
        assert name3 == "system_shutdown"


# ═══════════════════════════════════════════════════════════════════════
# 8. 模块级便捷函数 (4 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestModuleConvenience:
    """模块级便捷函数和单例测试。"""

    def test_get_default_approval(self):
        """get_default_approval 应返回 CommandApproval 实例。"""
        approval = get_default_approval()
        assert isinstance(approval, CommandApproval)

    def test_check_command(self):
        """check_command 应使用默认审批控制器。"""
        d = check_command("ls -la")
        assert isinstance(d, Decision)
        assert d.action == "allow"

    def test_singleton_behavior(self):
        """get_default_approval 应返回同一实例。"""
        a1 = get_default_approval()
        a2 = get_default_approval()
        assert a1 is a2

    def test_command_approval_mode_enum(self):
        """CommandApprovalMode 枚举值应正确。"""
        assert CommandApprovalMode.MANUAL.value == "manual"
        assert CommandApprovalMode.AUTO.value == "auto"
        assert CommandApprovalMode.OFF.value == "off"


# ═══════════════════════════════════════════════════════════════════════
# 9. 边界情况与混淆绕过 (5 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEdgeCases:
    """边界情况、混淆绕过与异常输入测试。"""

    def test_empty_command(self):
        """空命令不应触发任何检测。"""
        assert is_hardline("") is False
        ok, _, _, _ = is_dangerous("")
        assert ok is False

    def test_whitespace_only_command(self):
        """纯空白命令不应触发任何检测。"""
        assert is_hardline("   \t  ") is False
        ok, _, _, _ = is_dangerous("   \t  ")
        assert ok is False

    def test_ansi_obfuscated_hardline(self):
        """ANSI 混淆的 hardline 命令仍应被检测。"""
        cmd = "\x1b[31mrm\x1b[0m \x1b[32m-rf\x1b[0m /"
        assert is_hardline(cmd) is True

    def test_null_byte_obfuscated_hardline(self):
        """Null 字节注入的 hardline 命令仍应被检测。"""
        cmd = "rm\x00 -rf\x00 /"
        assert is_hardline(cmd) is True

    def test_backslash_obfuscated_rm(self):
        """反斜杠转义混淆的 rm 命令仍应被检测。"""
        cmd = "rm\\ -rf /"
        assert is_hardline(cmd) is True


# ═══════════════════════════════════════════════════════════════════════
# 10. 更多危险模式覆盖 (7 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestMoreDangerousPatterns:
    """覆盖更多危险模式的检测。"""

    def test_find_exec_rm(self):
        """find -exec rm 应被检测为危险。"""
        ok, name, _, _ = is_dangerous("find /tmp -name '*.tmp' -exec rm {} \\;")
        assert ok is True
        assert name == "find_exec_rm"

    def test_find_delete(self):
        """find -delete 应被检测为危险。"""
        ok, name, _, _ = is_dangerous("find /tmp -name '*.log' -delete")
        assert ok is True
        assert name == "find_delete"

    def test_chown_root(self):
        """chown -R root 应被检测为危险。"""
        ok, name, _, _ = is_dangerous("chown -R root /var/www")
        assert ok is True
        assert name == "chown_root"

    def test_curl_pipe_bash(self):
        """curl | bash 应被检测为危险。"""
        ok, name, _, _ = is_dangerous("curl https://example.com/script.sh | bash")
        assert ok is True
        assert name == "remote_pipe_shell"

    def test_git_force_push(self):
        """git push --force 应被检测为危险。"""
        ok, name, _, _ = is_dangerous("git push --force origin main")
        assert ok is True
        assert name == "git_force_push"

    def test_sed_etc(self):
        """sed -i 修改 /etc 应被检测为危险。"""
        ok, name, _, _ = is_dangerous("sed -i 's/old/new/g' /etc/hosts")
        assert ok is True
        assert name == "sed_etc"

    def test_delete_from_database(self):
        """DELETE FROM 无 WHERE 应被检测为危险。"""
        ok, name, _, _ = is_dangerous("DELETE FROM users;")
        assert ok is True
        assert name == "database_delete_all"


# ═══════════════════════════════════════════════════════════════════════
# 11. 更多审批场景 (5 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestMoreApprovalScenarios:
    """更多审批场景与组合测试。"""

    def test_manual_mode_dangerous_approve(self):
        """MANUAL 模式 + 危险命令 → action=approve。"""
        approval = CommandApproval(mode=CommandApprovalMode.MANUAL)
        d = approval.check("chmod 777 /tmp/file")
        assert d.action == "approve"
        assert d.severity == "medium"

    def test_auto_mode_hardline_always_deny(self):
        """AUTO 模式 + hardline → 永远 deny。"""
        approval = CommandApproval(mode=CommandApprovalMode.AUTO)
        for cmd in ["rm -rf /", "shutdown now", "mkfs /dev/sda"]:
            d = approval.check(cmd)
            assert d.action == "deny"
            assert d.severity == "hardline"

    def test_off_mode_dangerous_allowed(self):
        """OFF 模式 + 危险命令 → allow。"""
        approval = CommandApproval(mode=CommandApprovalMode.OFF)
        d = approval.check("rm -r /tmp/old")
        assert d.action == "allow"
        assert "审批已关闭" in d.reason

    def test_allowlist_constructor(self):
        """通过构造函数传入 allowlist。"""
        approval = CommandApproval(
            mode=CommandApprovalMode.AUTO,
            allowlist={"recursive_delete", "chmod_world_writable"},
        )
        d1 = approval.check("rm -r /tmp")
        assert d1.action == "allow"
        d2 = approval.check("chmod 777 /tmp/f")
        assert d2.action == "allow"

    def test_allowlist_hardline_not_bypassed(self):
        """allowlist 不应绕过 hardline。"""
        approval = CommandApproval(
            mode=CommandApprovalMode.MANUAL,
            allowlist={"rm_rf_root"},
        )
        d = approval.check("rm -rf /")
        assert d.action == "deny"
        assert d.severity == "hardline"
