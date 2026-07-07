"""Elution CLI 输出格式化器测试 — OutputFormatter Tests.

测试覆盖:
- OutputFormatter 初始化
- role_label / 消息格式化
- 分隔线 / 分节标题
- 代码块高亮
- 表格格式化
- 键值对
- 文本截断/折叠
- JSON 输出
- 列表
"""

import json

import pytest

from src.cli.formatter import OutputFormatter, MessageBlock


# =============================================================================
# MessageBlock 测试
# =============================================================================

class TestMessageBlock:
    """MessageBlock 数据类测试。"""

    def test_init(self):
        """初始化。"""
        m = MessageBlock(role="user", content="hi")
        assert m.role == "user"
        assert m.content == "hi"
        assert m.timestamp is None
        assert m.metadata is None

    def test_time_str_with_ts(self):
        """带时间戳返回格式。"""
        m = MessageBlock(role="user", content="hi", timestamp=1700000000.0)
        assert ":" in m.time_str

    def test_time_str_no_ts(self):
        """无时间戳返回空。"""
        m = MessageBlock(role="user", content="hi")
        assert m.time_str == ""

    def test_with_metadata(self):
        """带元数据。"""
        m = MessageBlock(role="user", content="hi", metadata={"token": "123"})
        assert m.metadata["token"] == "123"


# =============================================================================
# 初始化测试
# =============================================================================

class TestFormatterInit:
    """OutputFormatter 初始化测试。"""

    def test_default_init(self):
        """默认参数。"""
        f = OutputFormatter(use_color=False)
        assert f.use_color is False
        assert f.show_timestamps is False
        assert f.terminal_width >= 40

    def test_custom_width(self):
        """自定义终端宽度。"""
        f = OutputFormatter(terminal_width=120, use_color=False)
        assert f.terminal_width == 120

    def test_min_width_clamped(self):
        """最小宽度 40。"""
        f = OutputFormatter(terminal_width=10, use_color=False)
        assert f.terminal_width == 40

    def test_show_timestamps(self):
        """显示时间戳。"""
        f = OutputFormatter(show_timestamps=True, use_color=False)
        assert f.show_timestamps is True


# =============================================================================
# 消息格式化测试
# =============================================================================

class TestMessageFormatting:
    """消息格式化测试。"""

    def test_user_message(self):
        """用户消息包含 [USER] 标签。"""
        f = OutputFormatter(use_color=False)
        result = f.user_message("hello")
        assert "[USER]" in result
        assert "hello" in result

    def test_assistant_message(self):
        """助手消息包含 [ASSISTANT] 标签。"""
        f = OutputFormatter(use_color=False)
        result = f.assistant_message("hi there")
        assert "[ASSISTANT]" in result
        assert "hi there" in result

    def test_system_message(self):
        """系统消息包含 [SYSTEM] 标签。"""
        f = OutputFormatter(use_color=False)
        result = f.system_message("booting")
        assert "[SYSTEM]" in result

    def test_error_message(self):
        """错误消息包含 [ERROR] 标签。"""
        f = OutputFormatter(use_color=False)
        result = f.error_message("not found")
        assert "[ERROR]" in result

    def test_tool_message(self):
        """工具消息包含工具名称。"""
        f = OutputFormatter(use_color=False)
        result = f.tool_message("read_file", "file content")
        assert "read_file" in result
        assert "file content" in result

    def test_message_with_timestamp(self):
        """带时间戳的消息。"""
        f = OutputFormatter(show_timestamps=True, use_color=False)
        result = f.user_message("hi", timestamp=1700000000.0)
        assert "hi" in result
        assert ":" in result  # 时间戳格式 HH:MM:SS


# =============================================================================
# role_label 测试
# =============================================================================

class TestRoleLabel:
    """role_label 测试。"""

    def test_label_default(self):
        """默认角色标签。"""
        f = OutputFormatter(use_color=False)
        label = f.role_label("user")
        assert "[USER]" in label

    def test_label_no_icon(self):
        """无图标模式。"""
        f = OutputFormatter(use_color=False)
        label = f.role_label("user", icon=False)
        assert "[USER]" in label

    def test_unknown_role(self):
        """未知角色。"""
        f = OutputFormatter(use_color=False)
        label = f.role_label("unknown")
        assert "[UNKNOWN]" in label


# =============================================================================
# 分隔线测试
# =============================================================================

class TestSeparators:
    """分隔线测试。"""

    def test_separator_default(self):
        """默认分隔线宽度等于终端宽度。"""
        f = OutputFormatter(terminal_width=40, use_color=False)
        sep = f.separator()
        assert len(sep) == 40
        assert all(c == "─" for c in sep)

    def test_separator_custom_char(self):
        """自定义分隔字符。"""
        f = OutputFormatter(terminal_width=40, use_color=False)
        sep = f.separator(char="-", width=10)
        assert sep == "-" * 10

    def test_separator_custom_width(self):
        """自定义宽度。"""
        f = OutputFormatter(terminal_width=40, use_color=False)
        sep = f.separator(width=20)
        assert len(sep) == 20

    def test_section_header(self):
        """分节标题包含分隔线。"""
        f = OutputFormatter(terminal_width=40, use_color=False)
        result = f.section_header("标题")
        assert "标题" in result
        assert "═" in result

    def test_divider(self):
        """divider 返回分隔线。"""
        f = OutputFormatter(terminal_width=40, use_color=False)
        d = f.divider()
        assert len(d) >= 40  # 可能有 ANSI 码


# =============================================================================
# 代码块测试
# =============================================================================

class TestCodeBlock:
    """code_block 测试。"""

    def test_code_block_no_lang(self):
        """无语言标签。"""
        f = OutputFormatter(use_color=False)
        result = f.code_block("print('hi')")
        assert "```" in result
        assert "print('hi')" in result

    def test_code_block_with_lang(self):
        """带语言标签。"""
        f = OutputFormatter(use_color=False)
        result = f.code_block("def foo():\n    pass", "python")
        assert "python" in result
        assert "def" in result

    def test_code_block_line_numbers(self):
        """行号显示。"""
        f = OutputFormatter(use_color=False)
        result = f.code_block("a\nb\nc", "python")
        lines = result.split("\n")
        # 应该有行号
        code_lines = [l for l in lines if l.strip() and "```" not in l]
        assert len(code_lines) == 3

    def test_keyword_highlight_disabled(self):
        """禁用颜色时不高亮。"""
        f = OutputFormatter(use_color=False)
        result = f.code_block("def foo():\n    return True", "python")
        assert "\x1b" not in result


# =============================================================================
# 表格测试
# =============================================================================

class TestTable:
    """table 测试。"""

    def test_simple_table(self):
        """简单表格。"""
        f = OutputFormatter(use_color=False)
        result = f.table(
            headers=["Name", "Age"],
            rows=[["Alice", "30"], ["Bob", "25"]],
        )
        assert "Name" in result
        assert "Alice" in result
        assert "Bob" in result
        assert "─" in result

    def test_table_alignment(self):
        """表格对齐。"""
        f = OutputFormatter(use_color=False)
        result = f.table(
            headers=["A", "BB", "CCC"],
            rows=[["1", "22", "333"]],
        )
        lines = result.split("\n")
        # 表头和行宽度一致
        assert len(lines[0]) == len(lines[2])

    def test_table_padding(self):
        """内边距。"""
        f = OutputFormatter(use_color=False)
        result = f.table(
            headers=["X"],
            rows=[["1"]],
            padding=4,
        )
        assert "1" in result

    def test_table_empty_rows(self):
        """空行。"""
        f = OutputFormatter(use_color=False)
        result = f.table(
            headers=["H"],
            rows=[],
        )
        assert "H" in result


# =============================================================================
# 键值对测试
# =============================================================================

class TestKeyValue:
    """key_value 测试。"""

    def test_basic_kvpairs(self):
        """基本键值对。"""
        f = OutputFormatter(use_color=False)
        result = f.key_value([("key1", "val1"), ("key2", "val2")])
        assert "key1:" in result
        assert "val1" in result

    def test_empty_kvpairs(self):
        """空列表返回空字符串。"""
        f = OutputFormatter(use_color=False)
        result = f.key_value([])
        assert result == ""

    def test_long_keys(self):
        """长键对齐。"""
        f = OutputFormatter(use_color=False)
        result = f.key_value([("short", "a"), ("very_long_key", "b")])
        assert "short" in result
        assert "very_long_key" in result


# =============================================================================
# 文本截断测试
# =============================================================================

class TestTruncate:
    """truncate 测试。"""

    def test_no_truncation_needed(self):
        """短文本不截断。"""
        f = OutputFormatter(use_color=False)
        result = f.truncate("hi", max_length=100)
        assert result == "hi"

    def test_truncate_with_suffix(self):
        """长文本截断带后缀。"""
        f = OutputFormatter(use_color=False)
        long_text = "x" * 50
        result = f.truncate(long_text, max_length=20, suffix="...")
        assert result.endswith("...")
        assert len(result) <= 20

    def test_custom_suffix(self):
        """自定义后缀。"""
        f = OutputFormatter(use_color=False)
        result = f.truncate("x" * 50, max_length=10, suffix=">>")
        assert result.endswith(">>")


# =============================================================================
# 折叠测试
# =============================================================================

class TestFold:
    """fold 测试。"""

    def test_no_fold_short(self):
        """短文本不折叠。"""
        f = OutputFormatter(use_color=False)
        result = f.fold("short text", preview_length=100)
        assert result == "short text"

    def test_fold_long(self):
        """长文本折叠。"""
        f = OutputFormatter(use_color=False)
        long_text = "x" * 200
        result = f.fold(long_text, preview_length=50)
        assert len(result) < len(long_text)
        assert "[详情]" in result or "(详情:" in result

    def test_fold_custom_label(self):
        """自定义标签。"""
        f = OutputFormatter(use_color=False)
        result = f.fold("x" * 200, preview_length=20, label="[更多]")
        assert "[更多]" in result or "(更多:" in result


# =============================================================================
# JSON 测试
# =============================================================================

class TestJSON:
    """json_pretty 测试。"""

    def test_json_dict(self):
        """字典 JSON。"""
        f = OutputFormatter(use_color=False)
        result = f.json_pretty({"key": "value"})
        assert '"key"' in result
        assert '"value"' in result

    def test_json_list(self):
        """列表 JSON。"""
        f = OutputFormatter(use_color=False)
        result = f.json_pretty([1, 2, 3])
        assert "1" in result

    def test_json_indent(self):
        """缩进控制。"""
        f = OutputFormatter(use_color=False)
        result = f.json_pretty({"a": 1}, indent=4)
        assert "    " in result

    def test_json_chinese(self):
        """中文字符。"""
        f = OutputFormatter(use_color=False)
        result = f.json_pretty({"name": "你好"})
        assert "你好" in result


# =============================================================================
# 列表测试
# =============================================================================

class TestList:
    """bullet_list / numbered_list 测试。"""

    def test_basic_bullet_list(self):
        """基本项目符号列表。"""
        f = OutputFormatter(use_color=False)
        result = f.bullet_list(["a", "b", "c"])
        assert "a" in result
        assert "b" in result
        assert "•" in result

    def test_empty_bullet_list(self):
        """空列表返回空字符串。"""
        f = OutputFormatter(use_color=False)
        result = f.bullet_list([])
        assert result == ""

    def test_numbered_list(self):
        """编号列表。"""
        f = OutputFormatter(use_color=False)
        result = f.numbered_list(["a", "b", "c"], start=1)
        assert "1." in result
        assert "2." in result
        assert "3." in result

    def test_numbered_list_start(self):
        """编号列表起始值。"""
        f = OutputFormatter(use_color=False)
        result = f.numbered_list(["a", "b"], start=10)
        assert "10." in result
        assert "11." in result


# =============================================================================
# wrap_text 测试
# =============================================================================

class TestWrapText:
    """wrap_text 测试。"""

    def test_short_text(self):
        """短文本不换行。"""
        f = OutputFormatter(terminal_width=80, use_color=False)
        result = f.wrap_text("hi", width=40)
        assert result == "hi"

    def test_long_text_wraps(self):
        """长文本换行。"""
        f = OutputFormatter(terminal_width=80, use_color=False)
        long = "a " * 30
        result = f.wrap_text(long, width=20)
        lines = result.split("\n")
        assert len(lines) > 1

    def test_indent(self):
        """缩进。"""
        f = OutputFormatter(terminal_width=80, use_color=False)
        result = f.wrap_text("x" * 30, width=10, indent=2)
        lines = result.split("\n")
        for line in lines:
            assert line.startswith("  ")


# =============================================================================
# 颜色测试
# =============================================================================

class TestColorMode:
    """颜色模式测试。"""

    def test_color_enabled(self):
        """启用颜色时包含 ANSI。"""
        f = OutputFormatter(use_color=True)
        result = f.user_message("hi")
        assert "\x1b" in result

    def test_color_disabled(self):
        """禁用颜色时无 ANSI。"""
        f = OutputFormatter(use_color=False)
        result = f.user_message("hi")
        assert "\x1b" not in result

    def test_code_highlight_disabled(self):
        """禁用颜色时代码不高亮。"""
        f = OutputFormatter(use_color=False)
        result = f.code_block("def x(): pass", "python")
        assert "\x1b" not in result
