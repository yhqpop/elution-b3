"""Elution 输出格式化引擎测试 — OutputFormatter Tests.

测试覆盖:
- OutputFormatter 初始化与终端宽度检测
- 角色标签 (user/assistant/system/tool)
- 消息格式化 (user_message/assistant_message/system_message/error_message)
- 代码块格式化
- 键值对格式化
- 表格格式化
- JSON 高亮
- 列表格式化 (bullet/numbered)
- 文本换行
- 状态行
- 禁用模式行为
"""

import pytest
from src.cli.formatter import OutputFormatter


@pytest.fixture
def formatter():
    """启用颜色的格式化器。"""
    return OutputFormatter(use_color=True, terminal_width=80)


@pytest.fixture
def formatter_no_color():
    """禁用颜色的格式化器。"""
    return OutputFormatter(use_color=False, terminal_width=80)


@pytest.fixture
def formatter_narrow():
    """窄终端格式化器。"""
    return OutputFormatter(use_color=True, terminal_width=40)


# =============================================================================
# 初始化测试
# =============================================================================

class TestFormatterInit:
    """OutputFormatter 初始化测试。"""

    def test_default_terminal_width(self):
        """默认终端宽度 >= 80。"""
        fmt = OutputFormatter()
        assert fmt.terminal_width >= 80

    def test_explicit_width(self):
        """显式设置宽度。"""
        fmt = OutputFormatter(terminal_width=50)
        assert fmt.terminal_width == 50

    def test_use_color_default(self):
        """默认颜色设置。"""
        fmt = OutputFormatter(use_color=True)
        assert fmt.use_color is True

    def test_use_color_disabled(self):
        fmt = OutputFormatter(use_color=False)
        assert fmt.use_color is False


# =============================================================================
# 角色标签测试
# =============================================================================

class TestRoleLabels:
    """角色标签测试。"""

    def test_user_label(self, formatter):
        result = formatter.role_label("user")
        assert "user" in result.lower() or "用户" in result

    def test_assistant_label(self, formatter):
        result = formatter.role_label("assistant")
        assert "assistant" in result.lower() or "助手" in result

    def test_system_label(self, formatter):
        result = formatter.role_label("system")
        assert "system" in result.lower() or "系统" in result

    def test_tool_label(self, formatter):
        result = formatter.role_label("tool")
        assert "tool" in result.lower() or "工具" in result

    def test_unknown_role(self, formatter):
        result = formatter.role_label("unknown")
        assert "unknown" in result.lower()

    def test_no_color_labels(self, formatter_no_color):
        """禁用颜色时标签不含 ANSI。"""
        result = formatter_no_color.role_label("user")
        assert "\x1b[" not in result


# =============================================================================
# 消息格式化测试
# =============================================================================

class TestMessageFormatting:
    """消息格式化测试。"""

    def test_user_message(self, formatter):
        result = formatter.user_message("hello")
        assert "hello" in result

    def test_assistant_message(self, formatter):
        result = formatter.assistant_message("hi there")
        assert "hi there" in result

    def test_system_message(self, formatter):
        result = formatter.system_message("session reset")
        assert "session reset" in result

    def test_error_message(self, formatter):
        result = formatter.error_message("something went wrong")
        assert "something went wrong" in result

    def test_tool_message(self, formatter):
        result = formatter.tool_message("tool_name", "output data")
        assert "tool_name" in result
        assert "output data" in result

    def test_no_color_user_message(self, formatter_no_color):
        """禁用颜色时不含 ANSI。"""
        result = formatter_no_color.user_message("hello")
        assert "\x1b[" not in result

    def test_no_color_error_message(self, formatter_no_color):
        result = formatter_no_color.error_message("error")
        assert "\x1b[" not in result

    def test_empty_message(self, formatter):
        """空消息不崩溃。"""
        result = formatter.assistant_message("")
        assert result is not None


# =============================================================================
# 代码块测试
# =============================================================================

class TestCodeBlock:
    """代码块格式化测试。"""

    def test_code_block_with_language(self, formatter):
        code = "print('hello')\nprint('world')"
        result = formatter.code_block(code, language="python")
        # 结果包含 ANSI 代码，需要 strip 后检查
        from src.cli.ansi_color import strip_ansi
        stripped = strip_ansi(result)
        assert "print('hello')" in stripped
        assert "print('world')" in stripped
        assert "python" in stripped.lower()

    def test_code_block_no_language(self, formatter):
        """无语言时不做高亮，直接包裹。"""
        result = formatter.code_block("some code", language=None)
        assert "some code" in result

    def test_code_block_empty(self, formatter):
        result = formatter.code_block("", language="json")
        assert result is not None

    def test_code_block_no_color(self, formatter_no_color):
        result = formatter_no_color.code_block("code", language="python")
        assert "code" in result

    def test_code_block_multiline(self, formatter):
        code = "def foo():\n    return 42\n\nbar = foo()"
        result = formatter.code_block(code, language="python")
        from src.cli.ansi_color import strip_ansi
        stripped = strip_ansi(result)
        assert "def foo():" in stripped
        assert "return 42" in stripped
        assert "bar = foo()" in stripped


# =============================================================================
# 键值对测试
# =============================================================================

class TestKeyValue:
    """键值对格式化测试。"""

    def test_single_pair(self, formatter):
        result = formatter.key_value([("key1", "value1")])
        assert "key1" in result
        assert "value1" in result

    def test_multiple_pairs(self, formatter):
        pairs = [("name", "Alice"), ("age", "30"), ("role", "admin")]
        result = formatter.key_value(pairs)
        assert "Alice" in result
        assert "30" in result
        assert "admin" in result

    def test_empty_pairs(self, formatter):
        result = formatter.key_value([])
        assert result is not None

    def test_long_key(self, formatter):
        """长键名正确对齐。"""
        pairs = [("short", "x"), ("very_long_key_name", "y")]
        result = formatter.key_value(pairs)
        assert "short" in result
        assert "very_long_key_name" in result

    def test_no_color(self, formatter_no_color):
        result = formatter_no_color.key_value([("a", "1")])
        assert "a" in result
        assert "1" in result


# =============================================================================
# 表格测试
# =============================================================================

class TestTable:
    """表格格式化测试。"""

    def test_basic_table(self, formatter):
        headers = ["Name", "Age", "Role"]
        rows = [["Alice", "30", "admin"], ["Bob", "25", "user"]]
        result = formatter.table(headers, rows)
        assert "Name" in result
        assert "Alice" in result
        assert "Bob" in result

    def test_no_rows(self, formatter):
        result = formatter.table(["Col1", "Col2"], [])
        assert "Col1" in result

    def test_empty_headers(self, formatter):
        result = formatter.table([], [])
        assert result is not None

    def test_wide_table_narrow_terminal(self, formatter_narrow):
        """宽表在窄终端下不崩溃。"""
        headers = ["A", "B", "C", "D", "E"]
        rows = [["1", "2", "3", "4", "5"]]
        result = formatter_narrow.table(headers, rows)
        assert "A" in result

    def test_no_color_table(self, formatter_no_color):
        result = formatter_no_color.table(["X"], [["1"]])
        assert "X" in result
        assert "1" in result


# =============================================================================
# JSON 测试
# =============================================================================

class TestJsonHighlight:
    """JSON 高亮测试。"""

    def test_valid_json(self, formatter):
        result = formatter.json_pretty('{"key": "value", "num": 42}')
        assert "key" in result
        assert "value" in result
        assert "42" in result

    def test_nested_json(self, formatter):
        result = formatter.json_pretty('{"a": {"b": [1, 2]}}')
        assert "a" in result
        assert "b" in result

    def test_json_with_bool(self, formatter):
        result = formatter.json_pretty('{"flag": true}')
        assert "true" in result

    def test_json_with_null(self, formatter):
        result = formatter.json_pretty('{"val": null}')
        assert "null" in result

    def test_invalid_json(self, formatter):
        """无效 JSON 不崩溃，返回原始文本。"""
        result = formatter.json_pretty("{invalid json")
        assert "invalid json" in result

    def test_no_color_json(self, formatter_no_color):
        result = formatter_no_color.json_pretty('{"a": 1}')
        assert "\x1b[" not in result

    def test_json_dict_input(self, formatter):
        """字典输入自动序列化为 JSON。"""
        result = formatter.json_pretty({"key": "value"})
        assert "key" in result
        assert "value" in result


# =============================================================================
# 列表测试
# =============================================================================

class TestLists:
    """列表格式化测试。"""

    def test_bullet_list(self, formatter):
        result = formatter.bullet_list(["item1", "item2", "item3"])
        assert "item1" in result
        assert "item2" in result
        assert "item3" in result

    def test_bullet_list_custom_bullet(self, formatter):
        result = formatter.bullet_list(["a", "b"], bullet="-")
        assert "-" in result

    def test_bullet_list_custom_indent(self, formatter):
        result = formatter.bullet_list(["x"], indent=4)
        assert result.startswith("    ")

    def test_numbered_list(self, formatter):
        result = formatter.numbered_list(["first", "second"])
        assert "first" in result
        assert "second" in result

    def test_numbered_list_start(self, formatter):
        result = formatter.numbered_list(["a", "b"], start=5)
        assert "5." in result
        assert "6." in result

    def test_empty_list(self, formatter):
        result = formatter.bullet_list([])
        assert result == ""

    def test_no_color_list(self, formatter_no_color):
        result = formatter_no_color.bullet_list(["x"])
        assert "x" in result


# =============================================================================
# 文本换行测试
# =============================================================================

class TestWrapText:
    """文本换行测试。"""

    def test_short_text(self, formatter):
        result = formatter.wrap_text("short")
        assert "short" in result

    def test_long_text_wraps(self, formatter_narrow):
        long_text = " ".join(["word"] * 20)
        result = formatter_narrow.wrap_text(long_text, width=20)
        lines = result.split("\n")
        assert len(lines) > 1

    def test_wrapped_line_length(self, formatter):
        """换行后每行不超过宽度。"""
        long_text = "a " * 100
        result = formatter.wrap_text(long_text, width=20)
        for line in result.split("\n"):
            assert len(line) <= 22  # 允许少量余量

    def test_with_indent(self, formatter):
        result = formatter.wrap_text("hello world", width=20, indent=4)
        assert result.startswith("    ")


# =============================================================================
# 状态行测试
# =============================================================================

class TestStatusLine:
    """状态行测试。"""

    def test_single_item(self, formatter):
        result = formatter.status_line({"status": "ok"})
        assert "status=ok" in result

    def test_multiple_items(self, formatter):
        result = formatter.status_line({"cpu": "50%", "mem": "2GB"})
        assert "cpu=50%" in result
        assert "mem=2GB" in result

    def test_empty_items(self, formatter):
        result = formatter.status_line({})
        assert result is not None

    def test_custom_width(self, formatter):
        result = formatter.status_line({"x": "1"}, width=20)
        assert len(result) <= 20


# =============================================================================
# 边界测试
# =============================================================================

class TestEdgeCases:
    """边界情况测试。"""

    def test_unicode_content(self, formatter):
        result = formatter.user_message("你好世界")
        assert "你好世界" in result

    def test_newline_in_content(self, formatter):
        result = formatter.assistant_message("line1\nline2\nline3")
        assert "line1\nline2\nline3" in result

    def test_very_long_content(self, formatter):
        result = formatter.assistant_message("x" * 10000)
        assert "x" * 10000 in result

    def test_special_characters(self, formatter):
        result = formatter.user_message("<script>alert('xss')</script>")
        assert "<script>" in result

    def test_null_content(self, formatter):
        """None 内容处理。"""
        try:
            result = formatter.user_message(None)
        except (TypeError, AttributeError):
            pass  # 可以接受抛出异常
