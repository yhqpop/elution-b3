"""Elution CLI 输出格式化器 — 终端输出美化。

功能:
- 消息分隔线 (角色标签、颜色编码)
- 代码块语法高亮 (基础 ANSI)
- 表格格式化
- 文本截断与折叠
- 消息时间戳
- 结构化输出 (JSON、键值对)
- 自动终端宽度适配

设计原则:
- 非 TTY 环境自动降级为纯文本
- 所有格式化方法可链式调用
- 与 AnsiColor 集成
"""

from __future__ import annotations

import json
import os
import re
import sys
import textwrap
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 消息块
# =============================================================================

@dataclass
class MessageBlock:
    """格式化的消息块。

    Attributes:
        role: 角色标签 (用户/系统/助手)
        content: 消息内容
        timestamp: 时间戳
        metadata: 附加元数据
    """
    role: str
    content: str
    timestamp: Optional[float] = None
    metadata: Optional[Dict[str, str]] = None

    @property
    def time_str(self) -> str:
        """格式化时间字符串。"""
        if self.timestamp is None:
            return ""
        dt = datetime.fromtimestamp(self.timestamp)
        return dt.strftime("%H:%M:%S")


# =============================================================================
# 格式化器
# =============================================================================

class OutputFormatter:
    """终端输出格式化器。

    功能:
    - 消息分隔与角色标签
    - 代码块高亮
    - 表格输出
    - 文本截断
    - 结构化数据格式化
    - 终端宽度自适应

    Attributes:
        terminal_width: 终端宽度 (字符数)
        use_color: 是否使用颜色
        show_timestamps: 是否显示时间戳

    Example:
        >>> fmt = OutputFormatter()
        >>> fmt.user_message("你好")
        >>> fmt.assistant_message("你好！有什么可以帮你的？")
        >>> fmt.code_block("print('hello')", "python")
    """

    # 角色 -> 颜色映射
    ROLE_COLORS: Dict[str, str] = {
        "user": "\x1b[36m",      # cyan
        "assistant": "\x1b[33m", # yellow
        "system": "\x1b[35m",    # magenta
        "error": "\x1b[31m",     # red
        "tool": "\x1b[32m",      # green
    }

    # 角色 -> 图标映射
    ROLE_ICONS: Dict[str, str] = {
        "user": "👤",
        "assistant": "🤖",
        "system": "⚙",
        "error": "✗",
        "tool": "🔧",
    }

    # 代码高亮关键词映射 (基础)
    CODE_KEYWORDS: Dict[str, set] = {
        "python": {"def", "class", "import", "from", "return", "if", "else", "elif",
                    "for", "while", "try", "except", "with", "as", "yield", "lambda",
                    "True", "False", "None", "async", "await", "raise", "pass", "not", "in"},
        "bash": {"if", "then", "else", "fi", "for", "while", "do", "done", "echo",
                  "cd", "ls", "cat", "grep", "sed", "awk"},
        "javascript": {"function", "const", "let", "var", "return", "if", "else",
                        "for", "while", "async", "await", "class", "import", "export",
                        "true", "false", "null", "undefined"},
    }

    def __init__(
        self,
        terminal_width: Optional[int] = None,
        use_color: Optional[bool] = None,
        show_timestamps: bool = False,
    ) -> None:
        """初始化格式化器。

        Args:
            terminal_width: 终端宽度。None 表示自动检测。
            use_color: 是否使用颜色。None 表示自动检测。
            show_timestamps: 是否在消息前显示时间戳。
        """
        if terminal_width is None:
            try:
                terminal_width = os.get_terminal_size().columns
            except (OSError, AttributeError):
                terminal_width = 80
        self.terminal_width: int = max(40, terminal_width)

        if use_color is None:
            use_color = sys.stdout.isatty()
        self.use_color: bool = use_color

        self.show_timestamps: bool = show_timestamps
        self._separator_char = "─"

    def _colorize(self, text: str, color_code: str) -> str:
        """为文本添加颜色。

        Args:
            text: 文本
            color_code: ANSI 颜色代码

        Returns:
            着色文本
        """
        if not self.use_color:
            return text
        return f"{color_code}{text}\x1b[0m"

    def _bold(self, text: str) -> str:
        """粗体文本。"""
        if not self.use_color:
            return text
        return f"\x1b[1m{text}\x1b[0m"

    def _dim(self, text: str) -> str:
        """暗淡文本。"""
        if not self.use_color:
            return text
        return f"\x1b[2m{text}\x1b[0m"

    # ---- 消息格式化 ----

    def role_label(self, role: str, icon: bool = True) -> str:
        """生成角色标签。

        Args:
            role: 角色名称
            icon: 是否包含图标

        Returns:
            格式化的角色标签
        """
        color = self.ROLE_COLORS.get(role, "\x1b[37m")
        icon_str = self.ROLE_ICONS.get(role, "")
        if icon:
            label = f"{icon_str} [{role.upper()}]"
        else:
            label = f"[{role.upper()}]"
        return self._colorize(self._bold(label), color)

    def user_message(self, content: str, timestamp: Optional[float] = None) -> str:
        """格式化用户消息。

        Args:
            content: 消息内容
            timestamp: 时间戳

        Returns:
            格式化后的用户消息
        """
        return self._format_message("user", content, timestamp)

    def assistant_message(self, content: str, timestamp: Optional[float] = None) -> str:
        """格式化助手消息。

        Args:
            content: 消息内容
            timestamp: 时间戳

        Returns:
            格式化后的助手消息
        """
        return self._format_message("assistant", content, timestamp)

    def system_message(self, content: str, timestamp: Optional[float] = None) -> str:
        """格式化系统消息。

        Args:
            content: 消息内容
            timestamp: 时间戳

        Returns:
            格式化后的系统消息
        """
        return self._format_message("system", content, timestamp)

    def error_message(self, content: str) -> str:
        """格式化错误消息。

        Args:
            content: 错误内容

        Returns:
            格式化后的错误消息
        """
        return self._format_message("error", content)

    def tool_message(self, tool_name: str, content: str) -> str:
        """格式化工具调用消息。

        Args:
            tool_name: 工具名称
            content: 工具输出

        Returns:
            格式化的工具消息
        """
        label = f"🔧 [{tool_name}]"
        label = self._colorize(self._bold(label), self.ROLE_COLORS.get("tool", ""))
        return f"{label}\n{content}"

    def _format_message(self, role: str, content: str, timestamp: Optional[float] = None) -> str:
        """通用消息格式化。

        Args:
            role: 角色
            content: 内容
            timestamp: 时间戳

        Returns:
            格式化后的消息
        """
        lines = []
        # 头部
        header_parts = []
        if self.show_timestamps and timestamp is not None:
            dt = datetime.fromtimestamp(timestamp)
            header_parts.append(self._dim(dt.strftime("%H:%M:%S")))
        header_parts.append(self.role_label(role))
        header = " ".join(header_parts)
        lines.append(header)

        # 内容
        lines.append(content)
        return "\n".join(lines)

    # ---- 分隔线 ----

    def separator(self, char: Optional[str] = None, width: Optional[int] = None) -> str:
        """生成分隔线。

        Args:
            char: 分隔字符
            width: 宽度

        Returns:
            分隔线字符串
        """
        c = char or self._separator_char
        w = width or self.terminal_width
        return c * w

    def section_header(self, title: str, char: Optional[str] = None) -> str:
        """生成分节标题。

        Args:
            title: 标题文本
            char: 分隔线字符

        Returns:
            带分隔线的标题
        """
        c = char or "═"
        w = self.terminal_width
        return self._bold(c * w + "\n" + title + "\n" + c * w)

    def divider(self) -> str:
        """生成消息之间的分隔线。"""
        return self._dim(self.separator())

    # ---- 代码块 ----

    def code_block(self, code: str, language: str = "") -> str:
        """格式化代码块。

        Args:
            code: 代码文本
            language: 编程语言

        Returns:
            格式化后的代码块
        """
        lines = []
        # 头部
        if language:
            lang_label = self._colorize(f"[{language}]", "\x1b[35m")
            lines.append(f"```{lang_label}")
        else:
            lines.append(self._dim("```"))

        # 代码内容 (缩进 + 行号)
        code_lines = code.rstrip("\n").split("\n")
        max_line_num = len(code_lines)
        num_width = len(str(max_line_num))

        for i, line in enumerate(code_lines, 1):
            line_num = self._dim(f"{i:>{num_width}} ")
            highlighted_line = self._highlight_line(line, language)
            lines.append(f"  {line_num}{highlighted_line}")

        lines.append(self._dim("```"))
        return "\n".join(lines)

    def _highlight_line(self, line: str, language: Optional[str]) -> str:
        """对单行代码进行基础高亮。

        Args:
            line: 代码行
            language: 语言 (None 时跳过高亮)

        Returns:
            高亮后的行
        """
        if not self.use_color or not language:
            return line

        keywords = self.CODE_KEYWORDS.get(language.lower(), set())
        if not keywords:
            return line

        # 简单的关键词高亮
        result = line
        for keyword in keywords:
            # 只在单词边界替换
            pattern = rf"\b{re.escape(keyword)}\b"
            if re.search(pattern, result):
                result = re.sub(pattern, "\x1b[1;35m" + keyword + "\x1b[0m", result)

        # 字符串高亮 (使用 lambda 避免 re.sub 替换字符串中的转义问题)
        result = re.sub(r'"([^"]*)"', lambda m: '\x1b[32m"' + m.group(1) + '"\x1b[0m', result)
        result = re.sub(r"'([^']*)'", lambda m: "\x1b[32m'" + m.group(1) + "'\x1b[0m", result)

        # 注释高亮
        if language in ("python", "javascript"):
            comment_match = re.search(r"#(.*)$", result)
            if comment_match:
                comment = comment_match.group(0)
                result = result.replace(comment, "\x1b[2;37m" + comment + "\x1b[0m")

        return result

    # ---- 表格 ----

    def table(self, headers: List[str], rows: List[List[str]], padding: int = 2) -> str:
        """格式化表格。

        Args:
            headers: 表头列表
            rows: 行数据列表
            padding: 单元格内边距

        Returns:
            格式化后的表格字符串
        """
        all_rows = [headers] + rows
        # 计算每列宽度
        col_widths = [0] * len(headers)
        for row in all_rows:
            for i, cell in enumerate(row):
                if i < len(col_widths):
                    col_widths[i] = max(col_widths[i], len(str(cell)))

        # 添加内边距
        col_widths = [w + padding for w in col_widths]

        # 构建表格
        lines = []

        # 表头
        header_line = ""
        for i, header in enumerate(headers):
            header_line += f" {header:<{col_widths[i]}}"
        lines.append(self._bold(header_line))

        # 分隔线
        sep_line = ""
        for w in col_widths:
            sep_line += f"{'─' * w}"
        lines.append(sep_line)

        # 数据行
        for row in rows:
            data_line = ""
            for i, cell in enumerate(row):
                if i < len(col_widths):
                    data_line += f" {str(cell):<{col_widths[i]}}"
                else:
                    data_line += f" {str(cell)}"
            lines.append(data_line)

        return "\n".join(lines)

    # ---- 键值对 ----

    def key_value(self, pairs: List[Tuple[str, str]]) -> str:
        """格式化键值对。

        Args:
            pairs: (键, 值) 列表

        Returns:
            格式化后的键值对字符串
        """
        if not pairs:
            return ""

        # 计算最大键长
        max_key_len = max(len(str(k)) for k, _ in pairs)

        lines = []
        for key, value in pairs:
            key_str = self._bold(f"{key}:")
            lines.append(f"  {key_str:<{max_key_len + 2}} {value}")

        return "\n".join(lines)

    # ---- 文本截断 ----

    def truncate(self, text: str, max_length: int = 100, suffix: str = "...") -> str:
        """截断文本。

        Args:
            text: 原始文本
            max_length: 最大长度
            suffix: 截断后缀

        Returns:
            截断后的文本
        """
        if len(text) <= max_length:
            return text
        return text[:max_length - len(suffix)] + suffix

    def fold(self, text: str, preview_length: int = 80, label: str = "[详情]") -> str:
        """折叠长文本，显示预览。

        Args:
            text: 原始文本
            preview_length: 预览长度
            label: 折叠标签

        Returns:
            折叠后的文本
        """
        if len(text) <= preview_length:
            return text
        preview = text[:preview_length]
        return f"{preview} {self._dim(f'({label}: {len(text)} 字符)')}"

    # ---- 结构化输出 ----

    def json_pretty(self, data: Any, indent: int = 2) -> str:
        """格式化 JSON 输出。

        Args:
            data: 数据
            indent: 缩进空格数

        Returns:
            格式化后的 JSON 字符串
        """
        json_str = json.dumps(data, ensure_ascii=False, indent=indent)
        if self.use_color:
            # 简单 JSON 高亮
            json_str = re.sub(r'"[^"]*"', lambda m: f'\x1b[32m{m.group()}\x1b[0m', json_str)
            json_str = re.sub(r':\s*(\d+)', lambda m: f': \x1b[34m{m.group(1)}\x1b[0m', json_str)
            json_str = re.sub(r':\s*(true|false)', lambda m: f': \x1b[35m{m.group(1)}\x1b[0m', json_str)
            json_str = re.sub(r':\s*(null)', lambda m: f': \x1b[2m{m.group(1)}\x1b[0m', json_str)
        return json_str

    # ---- 列表 ----

    def bullet_list(self, items: List[str], bullet: str = "•", indent: int = 2) -> str:
        """格式化项目符号列表。

        Args:
            items: 列表项
            bullet: 项目符号
            indent: 缩进

        Returns:
            格式化后的列表
        """
        lines = []
        prefix = " " * indent
        for item in items:
            lines.append(f"{prefix}{self._colorize(bullet, '\\x1b[36m')} {item}")
        return "\n".join(lines)

    def numbered_list(self, items: List[str], start: int = 1, indent: int = 2) -> str:
        """格式化编号列表。

        Args:
            items: 列表项
            start: 起始编号
            indent: 缩进

        Returns:
            格式化后的列表
        """
        lines = []
        prefix = " " * indent
        for i, item in enumerate(items, start):
            num = self._colorize(f"{i}.", "\x1b[36m")
            lines.append(f"{prefix}{num} {item}")
        return "\n".join(lines)

    # ---- 文本包装 ----

    def wrap_text(self, text: str, width: Optional[int] = None, indent: int = 0) -> str:
        """文本自动换行。

        Args:
            text: 原始文本
            width: 换行宽度
            indent: 缩进

        Returns:
            换行后的文本
        """
        w = width or (self.terminal_width - indent - 2)
        prefix = " " * indent
        wrapped = textwrap.fill(
            text,
            width=w,
            initial_indent=prefix,
            subsequent_indent=prefix,
        )
        return wrapped

    # ---- 状态行 ----

    def status_line(self, items: Dict[str, str], width: Optional[int] = None) -> str:
        """生成状态行。

        Args:
            items: 状态键值对
            width: 总宽度

        Returns:
            状态行字符串
        """
        w = width or self.terminal_width
        parts = []
        for key, value in items.items():
            parts.append(f"{key}={value}")
        status_text = " | ".join(parts)
        # 居中
        padding = max(0, (w - len(status_text)) // 2)
        return " " * padding + self._dim(status_text)
