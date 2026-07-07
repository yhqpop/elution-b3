"""命令层安全模块 — 危险命令检测与审批系统。

设计哲学
--------
借鉴 Hermes approval.py (2128行) 的分级审批架构：

1. **Hardline 绝对阻止** — 不可绕过的底线（即使 OFF 模式也生效）
2. **命令规范化反混淆** — 7 步管线统一表示后再检测
3. **危险模式分级** — low/medium/high 三级危险度
4. **审批状态机** — MANUAL / AUTO / OFF 三种模式

审批流程
--------
命令输入
  │
  ├─→ 规范化（反混淆管线）
  │
  ├─→ Hardline 检测 → 匹配? → 绝对阻止 (不可绕过)
  │     │
  │     └─→ 不匹配 ↓
  │
  ├─→ 危险模式检测 → 匹配?
  │     ├─→ MANUAL 模式 → 需要用户审批
  │     ├─→ AUTO 模式 → 自动阻止
  │     └─→ OFF 模式 → 放行（仅硬线仍生效）
  │
  └─→ 无匹配 → 放行
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum
from typing import Final


# ──────────────────────────────────────────────────────────────────────
# 审批模式枚举
# ──────────────────────────────────────────────────────────────────────

class CommandApprovalMode(Enum):
    """命令审批模式。"""

    MANUAL = "manual"  # 危险命令需用户确认
    AUTO = "auto"      # 危险命令自动阻止
    OFF = "off"        # 跳过审批（hardline 仍生效）


# ──────────────────────────────────────────────────────────────────────
# 决策结果
# ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Decision:
    """命令审批决策结果。

    Attributes:
        action: 决策动作 — allow / deny / approve
        reason: 决策原因说明
        pattern_name: 触发的模式名称（无匹配时为 ""）
        severity: 危险级别 — hardline / high / medium / low
    """

    action: str
    reason: str
    pattern_name: str = ""
    severity: str = ""

    @property
    def allows_execution(self) -> bool:
        """是否允许执行。"""
        return self.action == "allow"

    @property
    def is_blocked(self) -> bool:
        """是否被阻止。"""
        return self.action in {"deny", "approve"}


# ──────────────────────────────────────────────────────────────────────
# Hardline 绝对阻止模式
# ──────────────────────────────────────────────────────────────────────
# 无论什么审批模式都无法绕过。

_HARDLINE_PATTERNS: Final = [
    # rm -rf / 及其变体 (接受 -rf 或 -fr 标志顺序)
    (
        r'\brm\s+(-[rf]\s+-[rf]\s+|-[rf]{2}\s+)(\/\s*$|\/\s|\/$|~\s|~$|\$HOME\s|\$HOME$)',
        "rm_rf_root",
        "递归删除根文件系统",
    ),
    (
        r'\brm\s+(-[rf]\s+-[rf]\s+|-[rf]{2}\s+)(/home|/root|/etc|/usr|/var|/bin|/sbin|/boot|/lib)\b',
        "rm_rf_system",
        "递归删除系统目录",
    ),
    (
        r'\brm\s+(-[rf]\s+-[rf]\s+|-[rf]{2}\s+)(~\s|~$|\$HOME\s|\$HOME$)',
        "rm_rf_home",
        "递归删除家目录",
    ),
    # mkfs 格式化
    (
        r'\bmkfs(?:\.\w+)?(?:\s|\s+-t\s)',
        "mkfs_format",
        "格式化文件系统",
    ),
    # dd 写入块设备
    (
        r'\bdd\s+[^|]*?of=/dev/(?:sd|nvme|hd|mmcblk|vd|xvd)\w*',
        "dd_block_device",
        "dd 写入原始块设备",
    ),
    # 重定向到块设备
    (
        r'>\s*/dev/(?:sd|nvme|hd|mmcblk|vd|xvd)\w*',
        "redirect_block_device",
        "重定向到块设备",
    ),
    # fork bomb
    (
        r':\(\s*\)\s*\{\s*:\s*\|\s*:',
        "fork_bomb",
        "fork bomb 进程炸弹",
    ),
    # kill -1 (杀死所有进程)
    (
        r'\bkill\s+-1\b',
        "kill_all",
        "杀死所有进程",
    ),
    # shutdown/reboot/halt/poweroff
    (
        r'\b(?:shutdown|reboot|halt|poweroff)\b',
        "system_shutdown",
        "系统关机/重启",
    ),
    # init 0/6, systemctl poweroff/reboot
    (
        r'\b(?:init\s+(?:0|6)|systemctl\s+(?:poweroff|reboot)|telinit\s+(?:0|6))\b',
        "system_init_shutdown",
        "init/systemctl 关机/重启",
    ),
]


# ──────────────────────────────────────────────────────────────────────
# 危险模式列表
# ──────────────────────────────────────────────────────────────────────
# (regex, pattern_name, severity, description)

_DANGEROUS_PATTERNS: Final = [
    # ── 文件删除 ────────────────────────────────────────────
    (
        r'\brm\s+-r\s+',
        "recursive_delete",
        "medium",
        "递归删除目录",
    ),
    (
        r'\brm\s+--recursive\s+',
        "recursive_delete_flag",
        "medium",
        "递归删除目录 (--recursive)",
    ),
    (
        r'\bfind\s+.*\s+-exec\s+rm\s+',
        "find_exec_rm",
        "high",
        "find 批量删除文件",
    ),
    (
        r'\bfind\s+.*\s+-delete\b',
        "find_delete",
        "high",
        "find 直接删除文件",
    ),

    # ── 权限修改 ────────────────────────────────────────────
    (
        r'\bchmod\s+(?:777|666|o\+w|a\+w)\s+',
        "chmod_world_writable",
        "medium",
        "设置世界可写权限",
    ),
    (
        r'\bchown\s+-R\s+root\s+',
        "chown_root",
        "medium",
        "递归修改为 root 拥有",
    ),

    # ── 数据库操作 ──────────────────────────────────────────
    (
        r'\bDROP\s+(?:TABLE|DATABASE)\b',
        "database_drop",
        "high",
        "删除数据库表/库",
    ),
    (
        r'\bDELETE\s+FROM\s+\w+\s*;',
        "database_delete_all",
        "high",
        "删除全表数据 (无 WHERE)",
    ),
    (
        r'\bTRUNCATE\s+(?:TABLE\s+)?\w+',
        "database_truncate",
        "high",
        "清空数据库表",
    ),

    # ── 系统服务 ────────────────────────────────────────────
    (
        r'\bsystemctl\s+(?:stop|restart|disable|mask)\s+',
        "systemctl_modify",
        "medium",
        "修改系统服务状态",
    ),

    # ── 进程管理 ────────────────────────────────────────────
    (
        r'\bkill\s+-9\s+-1\b',
        "kill_9_all",
        "high",
        "强制杀死所有进程",
    ),
    (
        r'\bpkill\s+-9\s+',
        "pkill_9",
        "medium",
        "pkill 强制终止",
    ),
    (
        r'\bkillall\s+-KILL\s+',
        "killall_kill",
        "medium",
        "killall 强制终止",
    ),

    # ── 脚本执行 ────────────────────────────────────────────
    (
        r'\bbash\s+-c\s+',
        "bash_c",
        "low",
        "bash -c 执行脚本",
    ),
    (
        r'\bpython\s+-c\s+',
        "python_c",
        "low",
        "python -c 执行代码",
    ),
    (
        r'\b(curl|wget)\s+.*\s*\|\s*(?:bash|sh|zsh)\b',
        "remote_pipe_shell",
        "high",
        "远程内容管道到 shell",
    ),

    # ── Git 破坏操作 ────────────────────────────────────────
    (
        r'\bgit\s+reset\s+--hard\b',
        "git_reset_hard",
        "medium",
        "git reset --hard 丢弃更改",
    ),
    (
        r'\bgit\s+push\s+--force\b',
        "git_force_push",
        "medium",
        "git push --force 强制推送",
    ),
    (
        r'\bgit\s+clean\s+-f\b',
        "git_clean_force",
        "medium",
        "git clean -f 强制清理",
    ),
    (
        r'\bgit\s+branch\s+-D\b',
        "git_delete_branch",
        "low",
        "git branch -D 强制删除分支",
    ),

    # ── 敏感文件操作 ────────────────────────────────────────
    (
        r'(?:tee|>)\s+.*(?:\.ssh/|\.netrc|\.pgpass|\.env)\b',
        "sensitive_file_write",
        "high",
        "写入敏感配置文件",
    ),

    # ── 配置文件修改 ────────────────────────────────────────
    (
        r'\bsed\s+-i\s+.*\s+/etc/',
        "sed_etc",
        "high",
        "sed -i 修改 /etc 配置文件",
    ),
    (
        r'\b(?:cp|mv|install)\s+.*\s+>/?\s*/etc/',
        "overwrite_etc",
        "high",
        "覆盖 /etc 配置文件",
    ),
]


# ──────────────────────────────────────────────────────────────────────
# 命令规范化管线
# ──────────────────────────────────────────────────────────────────────

def _normalize_command(command: str) -> str:
    """对命令进行 7 步规范化，统一表示以对抗混淆绕过。

    管线顺序:
    1. 剥离 ANSI 转义序列
    2. 剥离 null 字节
    3. Unicode NFKC 归一化（全角→半角）
    4. 绝对路径折叠为 ~ 简写
    5. 反斜杠转义剥离
    6. 空字符串注入剥离
    7. 多余空白归一化

    Args:
        command: 原始命令字符串

    Returns:
        规范化后的命令字符串
    """
    # 步骤 1: 剥离 ANSI 转义序列
    normalized = re.sub(r'\x1b\[[0-9;]*m', '', command)  # SGR 颜色码
    normalized = re.sub(r'\x1b\[[0-9;]*[A-Z]', '', normalized)  # 其他 CSI (A-Z 终止符)
    normalized = re.sub(r'\x1b\((.)', '', normalized)  # SO 字符集

    # 步骤 2: 剥离 null 字节
    normalized = normalized.replace('\x00', '')

    # 步骤 3: Unicode NFKC 归一化
    normalized = unicodedata.normalize('NFKC', normalized)

    # 步骤 4: 路径折叠（简化版，折叠常见 home 路径）
    normalized = re.sub(r'/home/[^/]+/\.bashrc', '~/.bashrc', normalized)
    normalized = re.sub(r'/home/[^/]+/\.profile', '~/.profile', normalized)
    normalized = re.sub(r'/home/[^/]+/\.ssh', '~/.ssh', normalized)

    # 步骤 5: 反斜杠转义剥离 (rm\ → rm, r\m → rm, \ 全部清除)
    normalized = normalized.replace('\\', '')

    # 步骤 6: 空字符串注入剥离 (r''m → rm)
    normalized = re.sub(r"(''|\"{2})+", '', normalized)

    # 步骤 7: 合并被空格拆散的短选项 (rm - rf → rm -rf)
    normalized = re.sub(r'(-)\s+([a-zA-Z])', r'\1\2', normalized)

    # 步骤 8: 多余空白归一化
    normalized = re.sub(r'\s+', ' ', normalized).strip()

    return normalized


# ──────────────────────────────────────────────────────────────────────
# 预编译正则
# ──────────────────────────────────────────────────────────────────────

_HARDLINE_COMPILED: Final[list[tuple[re.Pattern[str], str, str]]] = [
    (re.compile(regex, re.IGNORECASE), name, desc)
    for regex, name, desc in _HARDLINE_PATTERNS
]

_DANGEROUS_COMPILED: Final[list[tuple[re.Pattern[str], str, str, str]]] = [
    (re.compile(regex, re.IGNORECASE), name, severity, desc)
    for regex, name, severity, desc in _DANGEROUS_PATTERNS
]


# ──────────────────────────────────────────────────────────────────────
# 公共 API
# ──────────────────────────────────────────────────────────────────────

def is_hardline(command: str) -> bool:
    """检查命令是否触发 hardline 绝对阻止。

    Args:
        command: 待检查的命令

    Returns:
        True 如果命令匹配 hardline 模式
    """
    normalized = _normalize_command(command)
    for compiled, _name, _desc in _HARDLINE_COMPILED:
        if compiled.search(normalized):
            return True
    return False


def is_dangerous(command: str) -> tuple[bool, str, str, str]:
    """检查命令是否匹配危险模式。

    Args:
        command: 待检查的命令

    Returns:
        (是否危险, 模式名称, 危险级别, 描述)
    """
    normalized = _normalize_command(command)
    for compiled, name, severity, desc in _DANGEROUS_COMPILED:
        if compiled.search(normalized):
            return True, name, severity, desc
    return False, "", "", ""


def get_hardline_info(command: str) -> tuple[bool, str, str]:
    """获取 hardline 阻止信息。

    Args:
        command: 待检查的命令

    Returns:
        (是否阻止, 模式名称, 描述)
    """
    normalized = _normalize_command(command)
    for compiled, name, desc in _HARDLINE_COMPILED:
        if compiled.search(normalized):
            return True, name, desc
    return False, "", ""


# ──────────────────────────────────────────────────────────────────────
# 命令审批控制器
# ──────────────────────────────────────────────────────────────────────

class CommandApproval:
    """命令审批控制器。

    基于审批模式执行分级安全检查。

    Attributes:
        mode: 审批模式 (MANUAL/AUTO/OFF)
        allowlist: 永久允许的模式名称集合
    """

    def __init__(
        self,
        mode: CommandApprovalMode = CommandApprovalMode.MANUAL,
        allowlist: set[str] | None = None,
    ):
        self.mode = mode
        self.allowlist: set[str] = allowlist or set()

    def check(self, command: str) -> Decision:
        """执行完整的命令安全检查。

        流程:
        1. 规范化命令
        2. Hardline 检测（不可绕过）
        3. 危险模式检测（按审批模式处理）

        Args:
            command: 待检查的命令

        Returns:
            Decision 决策结果
        """
        # 第一步: Hardline 绝对阻止
        hardline_match, pattern_name, desc = get_hardline_info(command)
        if hardline_match:
            return Decision(
                action="deny",
                reason=f"绝对阻止: {desc}",
                pattern_name=pattern_name,
                severity="hardline",
            )

        # 第二步: 危险模式检测
        dangerous, pattern_name, severity, desc = is_dangerous(command)
        if not dangerous:
            return Decision(
                action="allow",
                reason="命令安全检查通过",
            )

        # 第三步: 检查是否在允许列表
        if pattern_name in self.allowlist:
            return Decision(
                action="allow",
                reason=f"已在允许列表中: {pattern_name}",
                pattern_name=pattern_name,
            )

        # 第四步: 按审批模式决策
        if self.mode == CommandApprovalMode.AUTO:
            return Decision(
                action="deny",
                reason=f"自动阻止危险命令: {desc}",
                pattern_name=pattern_name,
                severity=severity,
            )
        elif self.mode == CommandApprovalMode.OFF:
            return Decision(
                action="allow",
                reason=f"审批已关闭，放行危险命令: {desc}",
                pattern_name=pattern_name,
                severity=severity,
            )
        else:  # MANUAL
            return Decision(
                action="approve",
                reason=f"需要用户审批: {desc}",
                pattern_name=pattern_name,
                severity=severity,
            )

    def add_allowlist(self, pattern_name: str) -> None:
        """将模式添加到永久允许列表。"""
        self.allowlist.add(pattern_name)

    def remove_allowlist(self, pattern_name: str) -> None:
        """从永久允许列表中移除模式。"""
        self.allowlist.discard(pattern_name)

    def list_patterns(self) -> list[dict]:
        """列出所有已注册的危险模式。"""
        patterns = []
        for _compiled, name, severity, desc in _DANGEROUS_COMPILED:
            patterns.append({
                "name": name,
                "severity": severity,
                "description": desc,
                "allowed": name in self.allowlist,
            })
        return patterns


# ──────────────────────────────────────────────────────────────────────
# 模块级便捷函数
# ──────────────────────────────────────────────────────────────────────

_default_approval: CommandApproval | None = None


def get_default_approval() -> CommandApproval:
    """获取默认审批控制器（单例）。"""
    global _default_approval
    if _default_approval is None:
        _default_approval = CommandApproval()
    return _default_approval


def check_command(command: str) -> Decision:
    """使用默认审批控制器检查命令。

    Args:
        command: 待检查的命令

    Returns:
        Decision 决策结果
    """
    return get_default_approval().check(command)


__all__ = [
    "CommandApprovalMode",
    "Decision",
    "CommandApproval",
    "is_hardline",
    "is_dangerous",
    "get_hardline_info",
    "get_default_approval",
    "check_command",
]
