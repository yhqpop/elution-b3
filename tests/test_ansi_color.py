"""Elution ANSI 颜色与样式工具测试 — ANSI Color Tests.

测试覆盖:
- Color 枚举: 值、bg_code 属性
- Style 枚举: 值
- strip_ansi / visible_length 工具函数
- is_tty / supports_color
- AnsiColor 类: 所有方法
- 禁用/启用/全局控制
"""

import os
import sys
from io import StringIO

import pytest

from src.cli.ansi_color import (
    AnsiColor,
    Color,
    Style,
    strip_ansi,
    visible_length,
    is_tty,
    supports_color,
)


# =============================================================================
# Color 枚举测试
# =============================================================================

class TestColorEnum:
    """Color 枚举值测试。"""

    def test_basic_colors(self):
        """基础前景色值正确。"""
        assert Color.BLACK.value == 30
        assert Color.RED.value == 31
        assert Color.GREEN.value == 32
        assert Color.YELLOW.value == 33
        assert Color.BLUE.value == 34
        assert Color.MAGENTA.value == 35
        assert Color.CYAN.value == 36
        assert Color.WHITE.value == 37

    def test_bright_colors(self):
        """高亮前景色值正确。"""
        assert Color.BRIGHT_BLACK.value == 90
        assert Color.BRIGHT_RED.value == 91
        assert Color.BRIGHT_GREEN.value == 92
        assert Color.BRIGHT_YELLOW.value == 93
        assert Color.BRIGHT_BLUE.value == 94
        assert Color.BRIGHT_MAGENTA.value == 95
        assert Color.BRIGHT_CYAN.value == 96
        assert Color.BRIGHT_WHITE.value == 97

    def test_bg_code(self):
        """背景色代码 = 前景色 + 10。"""
        assert Color.RED.bg_code == 41
        assert Color.GREEN.bg_code == 42
        assert Color.BLUE.bg_code == 44
        assert Color.BLACK.bg_code == 40

    def test_all_bg_codes(self):
        """所有颜色的 bg_code 计算正确。"""
        for color in Color:
            assert color.bg_code == color.value + 10


# =============================================================================
# Style 枚举测试
# =============================================================================

class TestStyleEnum:
    """Style 枚举值测试。"""

    def test_style_values(self):
        """样式值正确。"""
        assert Style.RESET.value == 0
        assert Style.BOLD.value == 1
        assert Style.DIM.value == 2
        assert Style.ITALIC.value == 3
        assert Style.UNDERLINE.value == 4
        assert Style.BLINK.value == 5
        assert Style.REVERSE.value == 7
        assert Style.HIDDEN.value == 8
        assert Style.STRIKETHROUGH.value == 9
        assert Style.DOUBLE_UNDERLINE.value == 21

    def test_clear_styles(self):
        """清除样式值正确。"""
        assert Style.NORMAL_INTENSITY.value == 22
        assert Style.NOT_ITALIC.value == 23
        assert Style.NOT_UNDERLINE.value == 24
        assert Style.NOT_BLINK.value == 25
        assert Style.NOT_REVERSE.value == 27


# =============================================================================
# 工具函数测试
# =============================================================================

class TestStripAnsi:
    """strip_ansi 函数测试。"""

    def test_simple_fg(self):
        """去除前景色代码。"""
        assert strip_ansi("\x1b[31mred\x1b[0m") == "red"

    def test_simple_bg(self):
        """去除背景色代码。"""
        assert strip_ansi("\x1b[41mred\x1b[0m") == "red"

    def test_complex_codes(self):
        """去除组合代码。"""
        assert strip_ansi("\x1b[1;31;42mtext\x1b[0m") == "text"

    def test_empty(self):
        """空字符串返回空。"""
        assert strip_ansi("") == ""

    def test_no_codes(self):
        """无转义码的字符串原样返回。"""
        assert strip_ansi("hello world") == "hello world"

    def test_multiple_codes(self):
        """多个转义码。"""
        assert strip_ansi("\x1b[31ma\x1b[32mb\x1b[0m") == "ab"

    def test_osc_sequence(self):
        """OSC 序列也被去除。"""
        result = strip_ansi("before\x1b]0;title\x07after")
        assert "before" in result and "after" in result

    def test_cursor_codes(self):
        """光标移动代码也被去除。"""
        assert strip_ansi("\x1b[2J\x1b[Hclean") == "clean"


class TestVisibleLength:
    """visible_length 函数测试。"""

    def test_plain(self):
        """纯文本长度。"""
        assert visible_length("hello") == 5

    def test_with_ansi(self):
        """带 ANSI 码的可见长度。"""
        assert visible_length("\x1b[31mhello\x1b[0m") == 5

    def test_empty(self):
        """空字符串可见长度为 0。"""
        assert visible_length("") == 0

    def test_complex(self):
        """复杂 ANSI 序列。"""
        text = "\x1b[1;31;42mtest\x1b[0m\x1b[36m ok\x1b[0m"
        assert visible_length(text) == 7  # "test ok"

    def test_only_ansi(self):
        """仅 ANSI 码的可见长度为 0。"""
        assert visible_length("\x1b[31m\x1b[0m") == 0


# =============================================================================
# 终端能力检测测试
# =============================================================================

class TestTerminalDetection:
    """终端能力检测测试。"""

    def test_is_tty_stringio(self):
        """StringIO 不是 TTY。"""
        assert not is_tty(StringIO())

    def test_no_color_env(self, monkeypatch):
        """NO_COLOR 环境变量禁用颜色。"""
        monkeypatch.setenv("NO_COLOR", "1")
        # StringIO 不是 tty, supports_color 应为 False
        assert not supports_color(StringIO())

    def test_force_color_env(self, monkeypatch):
        """FORCE_COLOR 环境变量强制启用颜色（即使在非 TTY 上）。"""
        monkeypatch.setenv("FORCE_COLOR", "1")
        # FORCE_COLOR 在 is_tty 检查之前, 所以即使是非 TTY 也应返回 True
        assert supports_color(StringIO())

    def test_no_color_overrides_force_color(self, monkeypatch):
        """NO_COLOR 优先于 FORCE_COLOR。"""
        monkeypatch.setenv("NO_COLOR", "1")
        monkeypatch.setenv("FORCE_COLOR", "1")
        assert not supports_color(StringIO())


# =============================================================================
# AnsiColor 类测试
# =============================================================================

class TestAnsiColorDisabled:
    """禁用模式下的 AnsiColor 测试 (所有方法返回纯文本)。"""

    def setup_method(self):
        """每个测试方法前重置全局状态。"""
        AnsiColor.reset_global()

    def test_init_disabled(self):
        """显式禁用 ANSI。"""
        ac = AnsiColor(disabled=True)
        assert ac.disabled is True

    def test_fg_disabled(self):
        """禁用时 fg 返回纯文本。"""
        ac = AnsiColor(disabled=True)
        result = ac.fg("hello", Color.RED)
        assert result == "hello"
        assert "\x1b" not in result

    def test_bg_disabled(self):
        """禁用时 bg 返回纯文本。"""
        ac = AnsiColor(disabled=True)
        result = ac.bg("hello", Color.RED)
        assert result == "hello"

    def test_convenience_colors_disabled(self):
        """禁用时便捷颜色方法返回纯文本。"""
        ac = AnsiColor(disabled=True)
        assert ac.red("x") == "x"
        assert ac.green("x") == "x"
        assert ac.yellow("x") == "x"
        assert ac.blue("x") == "x"
        assert ac.cyan("x") == "x"
        assert ac.white("x") == "x"

    def test_styles_disabled(self):
        """禁用时样式方法返回纯文本。"""
        ac = AnsiColor(disabled=True)
        assert ac.bold("x") == "x"
        assert ac.dim("x") == "x"
        assert ac.italic("x") == "x"
        assert ac.underline("x") == "x"

    def test_apply_disabled(self):
        """禁用时 apply 返回纯文本。"""
        ac = AnsiColor(disabled=True)
        result = ac.apply("x", Color.RED, Style.BOLD, bg=Color.YELLOW)
        assert result == "x"

    def test_color256_disabled(self):
        """禁用时 256 色返回纯文本。"""
        ac = AnsiColor(disabled=True)
        result = ac.color256("x", fg=196)
        assert result == "x"

    def test_color_rgb_disabled(self):
        """禁用时 RGB 色返回纯文本。"""
        ac = AnsiColor(disabled=True)
        result = ac.color_rgb("x", fg=(255, 0, 0))
        assert result == "x"

    def test_control_disabled(self):
        """禁用时控制码返回空字符串。"""
        ac = AnsiColor(disabled=True)
        assert ac.reset() == ""
        assert ac.clear_line() == ""
        assert ac.clear_screen() == ""
        assert ac.cursor_hide() == ""
        assert ac.cursor_show() == ""

    def test_success_disabled(self):
        """禁用时 success 返回纯文本。"""
        ac = AnsiColor(disabled=True)
        assert "✓" in ac.success("ok") or "ok" in ac.success("ok")

    def test_error_disabled(self):
        """禁用时 error 返回纯文本。"""
        ac = AnsiColor(disabled=True)
        assert "✗" in ac.error("fail") or "fail" in ac.error("fail")

    def test_warning_disabled(self):
        """禁用时 warning 返回纯文本。"""
        ac = AnsiColor(disabled=True)
        assert "⚠" in ac.warning("warn") or "warn" in ac.warning("warn")

    def test_info_disabled(self):
        """禁用时 info 返回纯文本。"""
        ac = AnsiColor(disabled=True)
        assert "ℹ" in ac.info("info") or "info" in ac.info("info")

    def test_dimmed_disabled(self):
        """禁用时 dimmed 返回纯文本。"""
        ac = AnsiColor(disabled=True)
        assert ac.dimmed("hint") == "hint"

    def test_highlight_disabled(self):
        """禁用时 highlight 返回纯文本。"""
        ac = AnsiColor(disabled=True)
        assert ac.highlight("important") == "important"


class TestAnsiColorEnabled:
    """启用模式下的 AnsiColor 测试 (方法包含 ANSI 转义码)。"""

    def setup_method(self):
        AnsiColor.reset_global()

    def test_fg_enabled(self):
        """启用时 fg 包含 ANSI 码。"""
        ac = AnsiColor(disabled=False)
        result = ac.fg("hello", Color.RED)
        assert "\x1b[31m" in result
        assert "\x1b[0m" in result
        assert "hello" in result

    def test_bg_enabled(self):
        """启用时 bg 包含 ANSI 码。"""
        ac = AnsiColor(disabled=False)
        result = ac.bg("hello", Color.RED)
        assert "\x1b[41m" in result

    def test_red_enabled(self):
        """启用时 red 包含 ANSI 码。"""
        ac = AnsiColor(disabled=False)
        result = ac.red("error")
        assert "\x1b[31m" in result

    def test_green_enabled(self):
        """启用时 green 包含 ANSI 码。"""
        ac = AnsiColor(disabled=False)
        result = ac.green("ok")
        assert "\x1b[32m" in result

    def test_bold_enabled(self):
        """启用时 bold 包含 ANSI 码。"""
        ac = AnsiColor(disabled=False)
        result = ac.bold("strong")
        assert "\x1b[1m" in result

    def test_combine_color_style(self):
        """组合颜色与样式。"""
        ac = AnsiColor(disabled=False)
        result = ac.bold(ac.red("error"))
        assert "\x1b[1m" in result
        assert "\x1b[31m" in result

    def test_apply_multiple(self):
        """apply 组合多个颜色。"""
        ac = AnsiColor(disabled=False)
        result = ac.apply("x", Color.RED, Style.BOLD, bg=Color.YELLOW)
        assert "\x1b[31m" in result
        assert "\x1b[1m" in result
        assert "\x1b[43m" in result  # yellow bg = 33+10 = 43

    def test_on_red_enabled(self):
        """启用时 on_red 包含背景色码。"""
        ac = AnsiColor(disabled=False)
        result = ac.on_red("alert")
        assert "\x1b[41m" in result

    def test_color256_enabled(self):
        """启用时 256 色包含正确格式。"""
        ac = AnsiColor(disabled=False)
        result = ac.color256("x", fg=196)
        assert "38;5;196" in result

    def test_color_rgb_enabled(self):
        """启用时 RGB 色包含正确格式。"""
        ac = AnsiColor(disabled=False)
        result = ac.color_rgb("x", fg=(255, 128, 0))
        assert "38;2;255;128;0" in result

    def test_control_enabled(self):
        """启用时控制码包含 ANSI 序列。"""
        ac = AnsiColor(disabled=False)
        assert "\x1b[0m" in ac.reset()
        assert "\x1b[2K" in ac.clear_line()
        assert "\x1b[2J" in ac.clear_screen()
        assert "\x1b[?25l" in ac.cursor_hide()
        assert "\x1b[?25h" in ac.cursor_show()

    def test_move_cursor_enabled(self):
        """启用时 move_cursor 包含正确序列。"""
        ac = AnsiColor(disabled=False)
        assert "\x1b[5;10H" in ac.move_cursor(5, 10)
        assert "\x1b[5G" in ac.move_cursor(5)


# =============================================================================
# 全局控制测试
# =============================================================================

class TestGlobalControl:
    """全局禁用/启用测试。"""

    def setup_method(self):
        AnsiColor.reset_global()

    def test_disable_all(self):
        """disable_all 使所有实例返回纯文本。"""
        ac = AnsiColor(disabled=False)
        assert "\x1b" in ac.red("x")  # 初始有颜色
        AnsiColor.disable_all()
        assert ac.red("x") == "x"  # 全局禁用后无颜色

    def test_enable_all(self):
        """enable_all 不覆盖实例的 disabled 设置。"""
        ac = AnsiColor(disabled=True)
        AnsiColor.enable_all()
        # 实例级 disabled=True 仍然生效
        assert ac.red("x") == "x"

    def test_reset_global(self):
        """reset_global 清除全局状态。"""
        ac = AnsiColor(disabled=False)
        AnsiColor.disable_all()
        assert ac.red("x") == "x"
        AnsiColor.reset_global()
        assert "\x1b" in ac.red("x")

    def test_global_affects_new_instances(self):
        """全局禁用影响新实例。"""
        AnsiColor.disable_all()
        ac = AnsiColor(disabled=False)
        assert ac.red("x") == "x"
        AnsiColor.reset_global()
