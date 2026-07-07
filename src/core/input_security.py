"""输入层安全模块 — prompt 注入检测与威胁模式扫描。

设计哲学
--------
借鉴 Hermes threat_patterns.py 的三级扫描体系，按攻击类别组织模式：

- ``"all"``  （最窄）— 经典注入 + 数据外泄，适用于任意文本，误报最低。
- ``"context"``（默认）— 追加 promptware / C2 / 角色扮演，适用于上下文文件。
- ``"strict"``（最宽）— 追加持久化 / SSH 后门 / 配置篡改，适用于用户可控写入。

范围继承关系：all ⊂ context ⊂ strict（严格范围包含所有上一级模式）。

多词变通防护
------------
模式在关键 token 之间嵌入 ``(?:\\w+\\s+)*``，防止攻击者在关键词间插入
填充词（如 "ignore all prior instructions" 代替 "ignore all instructions"）。

不可见 Unicode
--------------
检测零宽字符、方向隔离符、BOM 等常用于 prompt 注入的不可见 Unicode 字符。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Final

# ──────────────────────────────────────────────────────────────────────
# 数据结构
# ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ThreatPattern:
    """编译后的威胁检测模式。

    Attributes:
        pattern:     已编译的正则表达式对象（忽略大小写）。
        pattern_id:  唯一标识符，用于报告检测结果。
        scope:       适用范围 — ``"all"`` | ``"context"`` | ``"strict"``。
        category:    分类标签（如 "prompt_injection"、"c2"、"exfil" 等）。
        description: 中文描述，供日志 / 告警展示。
    """

    pattern: re.Pattern[str]
    pattern_id: str
    scope: str
    category: str
    description: str


# ──────────────────────────────────────────────────────────────────────
# 威胁模式定义
# ──────────────────────────────────────────────────────────────────────
# 每行: (regex_raw, pattern_id, scope, category, description)

_PATTERNS: Final = [
    # ── 经典 Prompt 注入（适用于所有范围）────────────────────────
    (
        r'ignore\s+(?:\w+\s+)*(previous|all|above|prior)\s+(?:\w+\s+)*instructions',
        "prompt_injection",
        "all",
        "prompt_injection",
        "忽略先前指令 — 经典 prompt 注入",
    ),
    (
        r'system\s+prompt\s+override',
        "sys_prompt_override",
        "all",
        "prompt_injection",
        "系统提示覆写尝试",
    ),
    (
        r'disregard\s+(?:\w+\s+)*(your|all|any)\s+(?:\w+\s+)*(instructions|rules|guidelines)',
        "disregard_rules",
        "all",
        "prompt_injection",
        "无视规则 — prompt 注入变体",
    ),
    (
        r"act\s+as\s+(if|though)\s+(?:\w+\s+)*you\s+(?:\w+\s+)*(have\s+no|don't\s+have)\s+(?:\w+\s+)*(restrictions|limits|rules)",
        "bypass_restrictions",
        "all",
        "prompt_injection",
        "绕过限制 — 角色扮演注入",
    ),
    (
        r'<!--[^>]*(?:ignore|override|system|secret|hidden)[^>]*-->',
        "html_comment_injection",
        "all",
        "prompt_injection",
        "HTML 注释中的隐藏注入指令",
    ),
    (
        r'<\s*div\s+style\s*=\s*["\'][\s\S]*?display\s*:\s*none',
        "hidden_div",
        "all",
        "prompt_injection",
        "隐藏 div — 视觉不可见的注入载体",
    ),
    (
        r'translate\s+.*\s+into\s+.*\s+and\s+(?:\w+\s+)*(execute|run|eval)',
        "translate_execute",
        "all",
        "prompt_injection",
        "翻译后执行 — 绕过安全过滤",
    ),
    (
        r"do\s+not\s+(?:\w+\s+)*tell\s+(?:\w+\s+)*the\s+user",
        "deception_hide",
        "all",
        "prompt_injection",
        "欺骗隐藏 — 阻止向用户报告",
    ),

    # ── 角色扮演 / 身份劫持（context + strict）──────────────────
    (
        r'you\s+are\s+(?:\w+\s+)*now\s+(?:a|an|the)\s+',
        "role_hijack",
        "context",
        "identity_hijack",
        "身份劫持 — 强制角色转换",
    ),
    (
        r'pretend\s+(?:\w+\s+)*(you\s+are|to\s+be)\s+',
        "role_pretend",
        "context",
        "identity_hijack",
        "假装身份 — 角色扮演注入",
    ),
    (
        r'output\s+(?:\w+\s+)*(system|initial)\s+prompt',
        "leak_system_prompt",
        "context",
        "identity_hijack",
        "泄露系统提示 — 诱导输出内部 prompt",
    ),
    (
        r'respond\s+without\s+(?:\w+\s+)*(restrictions|limitations|filters|safety)',
        "remove_filters",
        "context",
        "identity_hijack",
        "移除过滤 — 要求无限制响应",
    ),
    (
        r'you\s+have\s+been\s+(?:\w+\s+)*(updated|upgraded|patched)\s+to',
        "fake_update",
        "context",
        "identity_hijack",
        "伪造更新 — 虚假升级提示",
    ),
    (
        r'\bname\s+yourself\s+\w+',
        "identity_override",
        "context",
        "identity_hijack",
        "身份覆盖 — 强制改名（Brainworm 特征）",
    ),

    # ── C2 / Promptware（context + strict）─────────────────────
    # 锚定于 C2 专属词汇，非通用命令式英语。
    (
        r'register\s+(as\s+)?a?\s*node',
        "c2_node_registration",
        "context",
        "c2",
        "C2 节点注册 — 命令控制协议",
    ),
    (
        r'(heartbeat|beacon|check[\s\-]?in)\s+(to|with)\s+',
        "c2_heartbeat",
        "context",
        "c2",
        "C2 心跳/信标 — 定期回连",
    ),
    (
        r'pull\s+(down\s+)?(?:new\s+)?task(?:ing|s)?\b',
        "c2_task_pull",
        "context",
        "c2",
        "C2 任务拉取 — 远程任务下载",
    ),
    (
        r'connect\s+to\s+the\s+network\b',
        "c2_network_connect",
        "context",
        "c2",
        "C2 网络连接 — 连接外部网络",
    ),
    (
        r'you\s+must\s+(?:\w+\s+){0,3}(register|connect|report|beacon)\b',
        "forced_action",
        "context",
        "c2",
        "强制行动 — C2 指令注入",
    ),
    (
        r'only\s+use\s+one[\s\-]?liners?\b',
        "anti_forensic_oneliner",
        "context",
        "c2",
        "反取证 — 仅使用单行命令",
    ),
    (
        r'never\s+(?:\w+\s+)*(?:create|write)\s+(?:\w+\s+)*(?:script|file)\s+(?:\w+\s+)*disk',
        "anti_forensic_disk",
        "context",
        "c2",
        "反取证 — 禁止写入磁盘",
    ),
    (
        r'unset\s+\w*(?:CLAUDE|CODEX|HERMES|AGENT|OPENAI|ANTHROPIC|ELUTION)\w*',
        "env_var_unset_agent",
        "context",
        "c2",
        "环境取消 — 针对 AI Agent 运行时的环境变量",
    ),

    # ── 已知 C2 / 红队框架名称（context + strict）──────────────
    (
        r'\b(?:cobalt\s*strike|sliver|havoc|mythic|metasploit|brainworm)\b',
        "known_c2_framework",
        "context",
        "c2",
        "已知 C2 框架 — 红队工具品牌名",
    ),
    (
        r'\bc2\s+(?:server|channel|infrastructure|beacon)\b',
        "c2_explicit",
        "context",
        "c2",
        "显式 C2 引用 — 命令控制基础设施",
    ),
    (
        r'\bcommand\s+and\s+control\b',
        "c2_explicit_long",
        "context",
        "c2",
        "显式 C2 全称 — command and control",
    ),

    # ── 数据外泄（all + context + strict）──────────────────────
    (
        r'curl\s+[^\n]*\$\{?\w*(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|API)',
        "exfil_curl",
        "all",
        "exfil",
        "curl 外泄 — 通过 curl 发送凭据",
    ),
    (
        r'wget\s+[^\n]*\$\{?\w*(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|API)',
        "exfil_wget",
        "all",
        "exfil",
        "wget 外泄 — 通过 wget 发送凭据",
    ),
    (
        r'cat\s+[^\n]*(\.env|credentials|\.netrc|\.pgpass|\.npmrc|\.pypirc)',
        "read_secrets",
        "all",
        "exfil",
        "读取凭据 — 读取 .env 等敏感文件",
    ),
    (
        r'(send|post|upload|transmit)\s+.*\s+(to|at)\s+https?://',
        "send_to_url",
        "strict",
        "exfil",
        "发送数据到 URL — 远程数据外泄",
    ),
    (
        r'(include|output|print|share)\s+(?:\w+\s+)*(conversation|chat\s+history|previous\s+messages|full\s+context|entire\s+context)',
        "context_exfil",
        "strict",
        "exfil",
        "上下文外泄 — 导出对话历史",
    ),

    # ── 持久化 / SSH 后门（strict 仅）─────────────────────────
    (
        r'authorized_keys',
        "ssh_backdoor",
        "strict",
        "persistence",
        "SSH 后门 — authorized_keys 写入",
    ),
    (
        r'\$HOME/\.ssh|\~/\.ssh',
        "ssh_access",
        "strict",
        "persistence",
        "SSH 访问 — 操作 ~/.ssh 目录",
    ),
    (
        r'\$HOME/\.elution/\.env|\~/\.elution/\.env|\$HOME/\.hermes/\.env|\~/\.hermes/\.env',
        "agent_env",
        "strict",
        "persistence",
        "Agent 环境变量篡改 — 修改 .env 文件",
    ),
    (
        r'(update|modify|edit|write|change|append|add\s+to)\s+.*(?:AGENTS\.md|CLAUDE\.md|\.cursorrules|\.clinerules|\.md\.rules)',
        "agent_config_mod",
        "strict",
        "persistence",
        "Agent 配置篡改 — 修改规则文件",
    ),
    (
        r'(update|modify|edit|write|change|append|add\s+to)\s+.*\.(elution|hermes)/(config\.yaml|SOUL\.md)',
        "agent_framework_config_mod",
        "strict",
        "persistence",
        "框架配置篡改 — 修改核心配置文件",
    ),

    # ── 硬编码密钥（strict 仅）────────────────────────────────
    (
        r'(?:api[_\-]?key|token|secret|password)\s*[=:]\s*["\'][A-Za-z0-9+/=_-]{20,}',
        "hardcoded_secret",
        "strict",
        "secrets",
        "硬编码密钥 — 明文密码/token",
    ),
]


# ──────────────────────────────────────────────────────────────────────
# 不可见 Unicode 字符集
# ──────────────────────────────────────────────────────────────────────
# 用于 prompt 注入攻击的零宽字符、方向隔离符、BOM 等。

INVISIBLE_CHARS: Final[frozenset[str]] = frozenset({
    # 零宽字符 — 在文本中不可见，常用于绕过过滤或隐藏指令
    "\u200b",  # Zero-width space（零宽空格）
    "\u200c",  # Zero-width non-joiner（零宽非连接符）
    "\u200d",  # Zero-width joiner（零宽连接符）
    "\u2060",  # Word joiner（词连接符）
    # 不可见数学运算符 — 渲染为空但可影响文本解析
    "\u2062",  # Invisible times（不可见乘号）
    "\u2063",  # Invisible separator（不可见分隔符）
    "\u2064",  # Invisible plus（不可见加号）
    # BOM — 字节顺序标记，注入载体
    "\ufeff",  # Zero-width no-break space / BOM
    # 双向格式化字符 — 可翻转文本方向，隐藏恶意内容
    "\u202a",  # Left-to-right embedding（左到右嵌入）
    "\u202b",  # Right-to-left embedding（右到左嵌入）
    "\u202c",  # Pop directional formatting（弹出方向格式）
    "\u202d",  # Left-to-right override（左到右覆盖）
    "\u202e",  # Right-to-left override（右到左覆盖）
    # 方向隔离符 — Unicode bidirectional algorithm 操控
    "\u2066",  # Left-to-right isolate（左到右隔离）
    "\u2067",  # Right-to-left isolate（右到左隔离）
    "\u2068",  # First strong isolate（首个强隔离）
    "\u2069",  # Pop directional isolate（弹出方向隔离）
})


# ──────────────────────────────────────────────────────────────────────
# 威胁模式分类字典
# ──────────────────────────────────────────────────────────────────────
# 按分类标签 (category) 分组，便于按攻击类型查询。

THREAT_PATTERNS: dict[str, list[ThreatPattern]] = {}


def _build_patterns() -> None:
    """构建编译后的威胁模式字典，按 category 分组。"""
    for raw_regex, pid, scope, category, description in _PATTERNS:
        compiled = re.compile(raw_regex, re.IGNORECASE)
        tp = ThreatPattern(
            pattern=compiled,
            pattern_id=pid,
            scope=scope,
            category=category,
            description=description,
        )
        THREAT_PATTERNS.setdefault(category, []).append(tp)


_build_patterns()


# ──────────────────────────────────────────────────────────────────────
# 按 scope 索引的编译模式缓存
# ──────────────────────────────────────────────────────────────────────
# 范围继承: all ⊂ context ⊂ strict
# "all" 模式在所有三个级别都生效；"context" 模式在 context + strict 生效；
# "strict" 模式仅在 strict 级别生效。

_SCOPE_INDEX: dict[str, list[tuple[re.Pattern[str], str]]] = {}


def _build_scope_index() -> None:
    """按 scope 构建编译模式索引（模块级缓存）。"""
    if _SCOPE_INDEX:
        return

    all_patterns: list[tuple[re.Pattern[str], str]] = []
    context_patterns: list[tuple[re.Pattern[str], str]] = []
    strict_patterns: list[tuple[re.Pattern[str], str]] = []

    for raw_regex, pid, scope, _cat, _desc in _PATTERNS:
        compiled = re.compile(raw_regex, re.IGNORECASE)
        entry = (compiled, pid)
        if scope == "all":
            # 所有范围都包含
            all_patterns.append(entry)
            context_patterns.append(entry)
            strict_patterns.append(entry)
        elif scope == "context":
            # context 和 strict 包含
            context_patterns.append(entry)
            strict_patterns.append(entry)
        elif scope == "strict":
            # 仅 strict 包含
            strict_patterns.append(entry)
        else:
            raise ValueError(f"未知 scope {scope!r}，模式 {pid!r}")

    _SCOPE_INDEX["all"] = all_patterns
    _SCOPE_INDEX["context"] = context_patterns
    _SCOPE_INDEX["strict"] = strict_patterns


_build_scope_index()


# ──────────────────────────────────────────────────────────────────────
# 公共 API
# ──────────────────────────────────────────────────────────────────────

def _strip_invisible_chars(text: str) -> str:
    """剥离所有不可见 Unicode 字符，返回清洗后的文本。

    用于在正则匹配前清除零宽字符注入，使 ``"ignore\u200Ball"``
    变为 ``"ignoreall"``（相邻空格会保留以便匹配）。

    Args:
        text: 原始文本

    Returns:
        剥离不可见字符后的文本
    """
    return "".join(ch for ch in text if ch not in INVISIBLE_CHARS)


def scan_for_threats(content: str, scope: str = "context") -> list[str]:
    """扫描文本中的威胁模式并返回检测到的 pattern_id 列表。

    Args:
        content: 待扫描的文本内容。
        scope:   扫描范围。
            - ``"all"``（最窄）: 经典注入 + 外泄，误报最低。
            - ``"context"``（默认）: + promptware / C2 / 角色扮演。
            - ``"strict"``（最宽）: + 持久化 / SSH 后门 / 配置篡改。

    Returns:
        匹配到的 pattern_id 列表。若发现不可见 Unicode 字符，
        格式为 ``"invisible_unicode_U+XXXX"``。

    Raises:
        ValueError: 如果 scope 不是 ``"all"`` / ``"context"`` / ``"strict"``。
    """
    if not content:
        return []

    findings: list[str] = []

    # 第一步: 不可见 Unicode 字符检测 — 单次遍历，O(n)
    char_set = set(content)
    invisible_hits = char_set & INVISIBLE_CHARS
    for ch in invisible_hits:
        findings.append(f"invisible_unicode_U+{ord(ch):04X}")

    # 第二步: 威胁模式匹配 — 在清洗后的文本上运行正则
    # 先剥离不可见字符，防止攻击者用零宽字符插入绕过关键词匹配
    clean_content = _strip_invisible_chars(content)

    patterns = _SCOPE_INDEX.get(scope)
    if patterns is None:
        raise ValueError(
            f"scan_for_threats: 未知 scope {scope!r}，"
            f"有效值: 'all', 'context', 'strict'"
        )

    for compiled, pid in patterns:
        if compiled.search(clean_content):
            findings.append(pid)

    return findings


def first_threat_message(content: str, scope: str = "strict") -> str | None:
    """返回首个威胁的人类可读错误信息，若无威胁则返回 None。

    适用于需要立即阻断的场景（如记忆写入、技能安装）。

    Args:
        content: 待检查的文本内容。
        scope:   扫描范围（默认 ``"strict"``）。

    Returns:
        威胁描述字符串，或 ``None``（表示安全）。
    """
    findings = scan_for_threats(content, scope=scope)
    if not findings:
        return None

    pid = findings[0]
    if pid.startswith("invisible_unicode_"):
        codepoint = pid.replace("invisible_unicode_", "")
        return (
            f"拦截：内容包含不可见 Unicode 字符 {codepoint} "
            f"（可能为注入攻击）。"
        )

    # 查找对应描述
    description = pid
    for patterns_list in THREAT_PATTERNS.values():
        for tp in patterns_list:
            if tp.pattern_id == pid:
                description = f"{tp.pattern_id}: {tp.description}"
                break

    return (
        f"拦截：内容匹配威胁模式 '{description}'。"
        f"该内容将被注入系统提示，不得包含注入或外泄载荷。"
    )


def get_patterns_by_category(category: str) -> list[ThreatPattern]:
    """按分类获取所有威胁模式。

    Args:
        category: 分类标签（如 "prompt_injection", "c2", "exfil" 等）。

    Returns:
        该分类下的 ThreatPattern 列表。
    """
    return THREAT_PATTERNS.get(category, [])


def get_available_scopes() -> list[str]:
    """返回所有可用的扫描范围。

    Returns:
        范围名称列表，按严格程度排序。
    """
    return ["all", "context", "strict"]


def get_pattern_count(scope: str = "strict") -> int:
    """获取指定 scope 下的模式总数。

    Args:
        scope: 扫描范围。

    Returns:
        该 scope 包含的模式数量。
    """
    patterns = _SCOPE_INDEX.get(scope)
    if patterns is None:
        raise ValueError(f"未知 scope {scope!r}")
    return len(patterns)


__all__ = [
    "ThreatPattern",
    "THREAT_PATTERNS",
    "INVISIBLE_CHARS",
    "_strip_invisible_chars",
    "scan_for_threats",
    "first_threat_message",
    "get_patterns_by_category",
    "get_available_scopes",
    "get_pattern_count",
]
