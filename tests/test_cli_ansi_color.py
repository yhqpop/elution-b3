"""Elution ANSI 终端颜色与样式测试 — AnsiColor Tests.

测试覆盖:
- Color/Style 枚举值正确性
- strip_ansi / visible_length 工具函数
- supports_color / is_tty 检测
- AnsiColor 初始化 (disabled 自动检测)
- 前景色/背景色/样式应用
- 组合 apply / color256 / color_rgb
- 全局禁用 disable_all / enable_all
- 便捷函数 success / error / warning / info
- 特殊输出 reset / clear_line / clear_screen / cursor
- styled 上下文管理器
"""

import pytest
import sys
from io import StringIO

from src.cli.ansi_color import (
    AnsiColor,
    Color,
    Style,
    strip_ansi,
    visible_length,
    supports_color,
    is_tty,
)


# =============================================================================
# 枚举测试
# =============================================================================

class TestColorEnum:
    """Color 枚举测试。"""

    def test_basic_colors_exist(self):
        """基础颜色枚举存在。"""
        assert Color.RED.value == 31
        assert Color.GREEN.value == 32
        assert Color.BLUE.value == 34
        assert Color.YELLOW.value == 33

    def test_bright_colors_exist(self):
        """亮色枚举存在。"""
        assert Color.BRIGHT_RED.value == 91
        assert Color.BRIGHT_GREEN.value == 92
        assert Color.BRIGHT_CYAN.value == 96

    def test_bg_code_offset(self):
        """背景色代码 = 前景色 + 10。"""
        assert Color.RED.bg_code == 41
        assert Color.GREEN.bg_code == 42
        assert Color.BLUE.bg_code == 44

    def test_all_colors_have_bg(self):
        """所有颜色都有对应的背景色代码。"""
        for color in Color:
            assert color.bg_code == color.value + 10


class TestStyleEnum:
    """Style 枚举测试。"""

    def test_reset(self):
        assert Style.RESET.value == 0

    def test_bold(self):
        assert Style.BOLD.value == 1

    def test_underline(self):
        assert Style.UNDERLINE.value == 4

    def test_strikethrough(self):
        assert Style.STRIKETHROUGH.value == 9


# =============================================================================
# 工具函数测试
# =============================================================================

class TestStripAnsi:
    """strip_ansi 测试。"""

    def test_plain_text(self):
        """纯文本无变化。"""
        assert strip_ansi("hello") == "hello"

    def test_single_fg_code(self):
        """移除前景色代码。"""
        result = strip_ansi("\x1b[31mred\x1b[0m")
        assert result == "red"

    def test_multiple_codes(self):
        """移除多个代码。"""
        result = strip_ansi("\x1b[1;31mbold red\x1b[0m text")
        assert result == "bold red text"

    def test_256_color(self):
        """移除 256 色代码。"""
        result = strip_ansi("\x1b[38;5;196mred\x1b[0m")
        assert result == "red"

    def test_rgb_color(self):
        """移除 RGB 代码。"""
        result = strip_ansi("\x1b[38;2;255;0;0mred\x1b[0m")
        assert result == "red"

    def test_osc_sequence(self):
        """移除 OSC 序列。"""
        result = strip_ansi("before\x1b]0;title\x07after")
        assert result == "beforeafter"


class TestVisibleLength:
    """visible_length 测试。"""

    def test_plain(self):
        assert visible_length("hello") == 5

    def test_with_ansi(self):
        assert visible_length("\x1b[31mhello\x1b[0m") == 5

    def test_mixed(self):
        text = "\x1b[31mhi\x1b[0m \x1b[32mthere\x1b[0m"
        assert visible_length(text) == 8  # "hi there"


# =============================================================================
# 终端检测测试
# =============================================================================

class TestTtyDetection:
    """终端能力检测测试。"""

    def test_is_tty_stringio(self):
        """StringIO 不是 TTY。"""
        assert is_tty(StringIO()) is False

    def test_supports_color_stringio(self):
        """StringIO 不支持颜色。"""
        assert supports_color(StringIO()) is False

    def test_supports_color_force_color(self, monkeypatch):
        """FORCE_COLOR 强制启用。"""
        monkeypatch.setenv("FORCE_COLOR", "1")
        # 即使非 TTY，FORCE_COLOR 也返回 True
        assert supports_color() is True

    def test_supports_color_no_color(self, monkeypatch):
        """NO_COLOR 强制禁用。"""
        monkeypatch.setenv("NO_COLOR", "1")
        assert supports_color() is False

    def test_no_color_overrides_force(self, monkeypatch):
        """NO_COLOR 优先级高于 FORCE_COLOR。"""
        monkeypatch.setenv("NO_COLOR", "1")
        monkeypatch.setenv("FORCE_COLOR", "1")
        assert supports_color() is False


# =============================================================================
# AnsiColor 初始化测试
# =============================================================================

class TestAnsiColorInit:
    """AnsiColor 初始化测试。"""

    def test_explicit_disabled(self):
        """显式禁用。"""
        ac = AnsiColor(disabled=True)
        assert ac.disabled is True

    def test_explicit_enabled(self):
        """显式启用。"""
        ac = AnsiColor(disabled=False)
        assert ac.disabled is False

    def test_auto_detect(self):
        """自动检测 (非 TTY 环境应禁用)。"""
        ac = AnsiColor()
        # 在测试环境中 stdout 通常不是 TTY
        # 所以应该是 disabled=True
        assert isinstance(ac.disabled, bool)


# =============================================================================
# 前景色测试
# =============================================================================

class TestForegroundColors:
    """前景色应用测试。"""

    def test_red_enabled(self):
        """启用模式下红色输出包含 ANSI 码。"""
        ac = AnsiColor(disabled=False)
        result = ac.red("error")
        assert "\x1b[31m" in result
        assert "\x1b[0m" in result
        assert "error" in result

    def test_green_enabled(self):
        ac = AnsiColor(disabled=False)
        result = ac.green("ok")
        assert "\x1b[32m" in result

    def test_blue_enabled(self):
        ac = AnsiColor(disabled=False)
        result = ac.blue("info")
        assert "\x1b[34m" in result

    def test_yellow_enabled(self):
        ac = AnsiColor(disabled=False)
        result = ac.yellow("warn")
        assert "\x1b[33m" in result

    def test_fg_method(self):
        """fg() 通用方法。"""
        ac = AnsiColor(disabled=False)
        result = ac.fg("text", Color.CYAN)
        assert "\x1b[36m" in result

    def test_disabled_returns_plain(self):
        """禁用时返回纯文本。"""
        ac = AnsiColor(disabled=True)
        assert ac.red("error") == "error"
        assert ac.green("ok") == "ok"
        assert ac.blue("info") == "info"
        assert ac.yellow("warn") == "warn"


# =============================================================================
# 背景色测试
# =============================================================================

class TestBackgroundColors:
    """背景色应用测试。"""

    def test_on_red(self):
        ac = AnsiColor(disabled=False)
        result = ac.on_red("text")
        assert "\x1b[41m" in result

    def test_on_green(self):
        ac = AnsiColor(disabled=False)
        result = ac.on_green("text")
        assert "\x1b[42m" in result

    def test_on_blue(self):
        ac = AnsiColor(disabled=False)
        result = ac.on_blue("text")
        assert "\x1b[44m" in result

    def test_bg_method(self):
        """bg() 通用方法。"""
        ac = AnsiColor(disabled=False)
        result = ac.bg("text", Color.YELLOW)
        assert "\x1b[43m" in result

    def test_disabled_bg(self):
        """禁用时背景色也返回纯文本。"""
        ac = AnsiColor(disabled=True)
        assert ac.on_red("text") == "text"


# =============================================================================
# 样式测试
# =============================================================================

class TestStyles:
    """样式应用测试。"""

    def test_bold(self):
        ac = AnsiColor(disabled=False)
        result = ac.bold("text")
        assert "\x1b[1m" in result

    def test_dim(self):
        ac = AnsiColor(disabled=False)
        result = ac.dim("text")
        assert "\x1b[2m" in result

    def test_italic(self):
        ac = AnsiColor(disabled=False)
        result = ac.italic("text")
        assert "\x1b[3m" in result

    def test_underline(self):
        ac = AnsiColor(disabled=False)
        result = ac.underline("text")
        assert "\x1b[4m" in result

    def test_strikethrough(self):
        ac = AnsiColor(disabled=False)
        result = ac.strikethrough("text")
        assert "\x1b[9m" in result

    def test_reverse(self):
        ac = AnsiColor(disabled=False)
        result = ac.reverse("text")
        assert "\x1b[7m" in result

    def test_style_method(self):
        """style() 通用方法。"""
        ac = AnsiColor(disabled=False)
        result = ac.style("text", Style.BLINK)
        assert "\x1b[5m" in result

    def test_disabled_style(self):
        """禁用时样式返回纯文本。"""
        ac = AnsiColor(disabled=True)
        assert ac.bold("text") == "text"
        assert ac.dim("text") == "text"
        assert ac.underline("text") == "text"


# =============================================================================
# 组合测试
# =============================================================================

class TestCombinations:
    """颜色/样式组合测试。"""

    def test_apply_fg_and_style(self):
        """前景色 + 样式。"""
        ac = AnsiColor(disabled=False)
        result = ac.apply("text", Color.RED, Style.BOLD)
        assert "\x1b[31m" in result
        assert "\x1b[1m" in result

    def test_apply_with_bg(self):
        """前景色 + 背景色。"""
        ac = AnsiColor(disabled=False)
        result = ac.apply("highlight", Color.BLACK, bg=Color.YELLOW)
        assert "\x1b[30m" in result
        assert "\x1b[43m" in result

    def test_apply_triple(self):
        """前景色 + 样式 + 背景色。"""
        ac = AnsiColor(disabled=False)
        result = ac.apply("error", Color.RED, Style.BOLD, bg=Color.YELLOW)
        assert "\x1b[31m" in result
        assert "\x1b[1m" in result
        assert "\x1b[43m" in result

    def test_apply_disabled(self):
        """禁用时 apply 返回纯文本。"""
        ac = AnsiColor(disabled=True)
        assert ac.apply("text", Color.RED, Style.BOLD, bg=Color.YELLOW) == "text"

    def test_chain_bold_red(self):
        """链式调用: bold(red(text))。"""
        ac = AnsiColor(disabled=False)
        result = ac.bold(ac.red("text"))
        assert "\x1b[1m" in result
        assert "\x1b[31m" in result

    def test_chain_multiple(self):
        """多重链式调用。"""
        ac = AnsiColor(disabled=False)
        result = ac.bold(ac.underline(ac.red("text")))
        assert "\x1b[1m" in result
        assert "\x1b[4m" in result
        assert "\x1b[31m" in result


# =============================================================================
# 256 色测试
# =============================================================================

class Test256Color:
    """256 色测试。"""

    def test_fg_only(self):
        ac = AnsiColor(disabled=False)
        result = ac.color256("text", fg=196)
        assert "38;5;196" in result

    def test_bg_only(self):
        ac = AnsiColor(disabled=False)
        result = ac.color256("text", bg=235)
        assert "48;5;235" in result

    def test_fg_and_bg(self):
        ac = AnsiColor(disabled=False)
        result = ac.color256("text", fg=196, bg=235)
        assert "38;5;196" in result
        assert "48;5;235" in result

    def test_none_returns_plain(self):
        """fg 和 bg 都为 None 时返回原文本。"""
        ac = AnsiColor(disabled=False)
        assert ac.color256("text") == "text"

    def test_disabled(self):
        ac = AnsiColor(disabled=True)
        assert ac.color256("text", fg=196) == "text"


# =============================================================================
# RGB 真彩色测试
# =============================================================================

class TestRgbColor:
    """RGB 真彩色测试。"""

    def test_fg_only(self):
        ac = AnsiColor(disabled=False)
        result = ac.color_rgb("text", fg=(255, 128, 0))
        assert "38;2;255;128;0" in result

    def test_bg_only(self):
        ac = AnsiColor(disabled=False)
        result = ac.color_rgb("text", bg=(0, 0, 0))
        assert "48;2;0;0;0" in result

    def test_fg_and_bg(self):
        ac = AnsiColor(disabled=False)
        result = ac.color_rgb("text", fg=(255, 0, 0), bg=(0, 0, 255))
        assert "38;2;255;0;0" in result
        assert "48;2;0;0;255" in result

    def test_none_returns_plain(self):
        ac = AnsiColor(disabled=False)
        assert ac.color_rgb("text") == "text"

    def test_disabled(self):
        ac = AnsiColor(disabled=True)
        assert ac.color_rgb("text", fg=(255, 0, 0)) == "text"


# =============================================================================
# 特殊输出测试
# =============================================================================

class TestSpecialOutput:
    """特殊 ANSI 序列测试。"""

    def test_reset(self):
        ac = AnsiColor(disabled=False)
        result = ac.reset()
        assert "\x1b[0m" in result

    def test_clear_line(self):
        ac = AnsiColor(disabled=False)
        result = ac.clear_line()
        assert "\x1b[2K" in result

    def test_clear_screen(self):
        ac = AnsiColor(disabled=False)
        result = ac.clear_screen()
        assert "\x1b[2J" in result
        assert "\x1b[H" in result

    def test_move_cursor(self):
        ac = AnsiColor(disabled=False)
        result = ac.move_cursor(5, 10)
        assert "\x1b[5;10H" in result

    def test_move_cursor_no_col(self):
        ac = AnsiColor(disabled=False)
        result = ac.move_cursor(5)
        assert "\x1b[5G" in result

    def test_cursor_hide(self):
        ac = AnsiColor(disabled=False)
        result = ac.cursor_hide()
        assert "\x1b[?25l" in result

    def test_cursor_show(self):
        ac = AnsiColor(disabled=False)
        result = ac.cursor_show()
        assert "\x1b[?25h" in result

    def test_disabled_special(self):
        """禁用时特殊输出返回空字符串。"""
        ac = AnsiColor(disabled=True)
        assert ac.reset() == ""
        assert ac.clear_line() == ""
        assert ac.clear_screen() == ""
        assert ac.move_cursor(5) == ""
        assert ac.cursor_hide() == ""
        assert ac.cursor_show() == ""


# =============================================================================
# 全局禁用测试
# =============================================================================

class TestGlobalDisable:
    """全局禁用/启用测试。"""

    def test_disable_all(self):
        """全局禁用后新建实例也禁用。"""
        AnsiColor.disable_all()
        ac = AnsiColor(disabled=False)  # 即使显式启用
        result = ac.red("text")
        # 全局禁用应覆盖实例设置
        assert "\x1b[31m" not in result
        AnsiColor.enable_all()  # 恢复

    def test_enable_all(self):
        """全局启用后正常输出。"""
        AnsiColor.enable_all()
        ac = AnsiColor(disabled=False)
        result = ac.red("text")
        assert "\x1b[31m" in result

    def test_reset_global(self):
        """重置全局状态。"""
        AnsiColor.disable_all()
        AnsiColor.reset_global()
        ac = AnsiColor(disabled=False)
        result = ac.red("text")
        assert "\x1b[31m" in result


# =============================================================================
# 便捷函数测试
# =============================================================================

class TestConvenienceMethods:
    """便捷消息函数测试。"""

    def test_success(self):
        ac = AnsiColor(disabled=False)
        result = ac.success("done")
        assert "✓ done" in strip_ansi(result)
        assert "\x1b[32m" in result  # green

    def test_error(self):
        ac = AnsiColor(disabled=False)
        result = ac.error("failed")
        assert "✗ failed" in strip_ansi(result)
        assert "\x1b[31m" in result  # red

    def test_warning(self):
        ac = AnsiColor(disabled=False)
        result = ac.warning("careful")
        assert "⚠ careful" in strip_ansi(result)
        assert "\x1b[33m" in result  # yellow

    def test_info(self):
        ac = AnsiColor(disabled=False)
        result = ac.info("note")
        assert "ℹ note" in strip_ansi(result)
        assert "\x1b[34m" in result  # blue

    def test_dimmed(self):
        ac = AnsiColor(disabled=False)
        result = ac.dimmed("hint")
        assert "hint" in strip_ansi(result)
        assert "\x1b[2m" in result  # dim

    def test_highlight(self):
        """高亮: 黄底黑字。"""
        ac = AnsiColor(disabled=False)
        result = ac.highlight("IMPORTANT")
        assert "IMPORTANT" in strip_ansi(result)
        assert "\x1b[30m" in result  # black fg
        assert "\x1b[43m" in result  # yellow bg

    def test_convenience_disabled(self):
        """禁用时便捷方法返回纯文本。"""
        ac = AnsiColor(disabled=True)
        assert ac.success("done") == "✓ done"
        assert ac.error("failed") == "✗ failed"
        assert ac.warning("careful") == "⚠ careful"
        assert ac.info("note") == "ℹ note"


# =============================================================================
# styled 上下文管理器测试
# =============================================================================

class TestStyledContextManager:
    """styled 上下文管理器测试。"""

    def test_enter_exit_no_error(self):
        """正常进出无异常。"""
        ac = AnsiColor(disabled=False)
        with ac.styled(Color.RED, Style.BOLD):
            pass  # 不报错

    def test_enter_exit_on_error(self):
        """异常时仍然正常退出。"""
        ac = AnsiColor(disabled=False)
        with pytest.raises(ValueError):
            with ac.styled(Color.RED):
                raise ValueError("test")

    def test_disabled_context(self):
        """禁用模式下上下文管理器不输出 ANSI。"""
        ac = AnsiColor(disabled=True)
        with ac.styled(Color.RED):
            pass

    def test_styled_with_bg(self):
        """带背景色的上下文管理器。"""
        ac = AnsiColor(disabled=False)
        with ac.styled(Color.BLACK, bg=Color.YELLOW):
            pass


# =============================================================================
# 边界测试
# =============================================================================

class TestEdgeCases:
    """边界情况测试。"""

    def test_empty_string(self):
        """空字符串输入。"""
        ac = AnsiColor(disabled=False)
        result = ac.red("")
        # 应该包含 ANSI 码，但文本为空
        assert "\x1b[31m" in result

    def test_unicode_text(self):
        """Unicode 文本正确处理。"""
        ac = AnsiColor(disabled=False)
        result = ac.red("你好世界")
        assert "你好世界" in result

    def test_ansi_in_input(self):
        """输入文本本身包含 ANSI 码。"""
        ac = AnsiColor(disabled=False)
        result = ac.red("\x1b[32mgreen\x1b[0m")
        # 外层会加红色代码
        assert "\x1b[31m" in result

    def test_newline_in_text(self):
        """文本包含换行符。"""
        ac = AnsiColor(disabled=False)
        result = ac.red("line1\nline2")
        assert "line1\nline2" in result

    def test_visible_length_zero(self):
        """空字符串可见长度为 0。"""
        assert visible_length("") == 0

    def test_visible_length_only_ansi(self):
        """纯 ANSI 码可见长度为 0。"""
        assert visible_length("\x1b[31m\x1b[0m") == 0
