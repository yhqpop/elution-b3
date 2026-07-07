"""Elution ANSI 终端颜色与样式工具。

提供:
- 前景色/背景色常量 (Color 枚举)
- 文本样式常量 (Style 枚举)
- AnsiColor 工具类：带禁用开关、strip、组合应用
- 支持 256 色与 RGB 真彩色

设计原则:
- 检测终端能力，非 TTY 自动禁用 ANSI
- 所有颜色/样式可链式调用
"""

from __future__ import annotations

import os
import platform
import re
import sys
from contextlib import contextmanager
from enum import Enum
from typing import Generator, List, Optional, Sequence, Tuple, Union


# =============================================================================
# ANSI 转义码常量
# =============================================================================

class Color(Enum):
    """ANSI 前景色枚举。"""

    BLACK = 30
    RED = 31
    GREEN = 32
    YELLOW = 33
    BLUE = 34
    MAGENTA = 35
    CYAN = 36
    WHITE = 37
    BRIGHT_BLACK = 90
    BRIGHT_RED = 91
    BRIGHT_GREEN = 92
    BRIGHT_YELLOW = 93
    BRIGHT_BLUE = 94
    BRIGHT_MAGENTA = 95
    BRIGHT_CYAN = 96
    BRIGHT_WHITE = 97

    @property
    def bg_code(self) -> int:
        """对应的背景色代码。"""
        return self.value + 10  # 背景色 = 前景色 + 10


class Style(Enum):
    """ANSI 文本样式枚举。"""

    RESET = 0
    BOLD = 1
    DIM = 2
    ITALIC = 3
    UNDERLINE = 4
    BLINK = 5
    BLINK_FAST = 6
    REVERSE = 7
    HIDDEN = 8
    STRIKETHROUGH = 9
    DOUBLE_UNDERLINE = 21
    NORMAL_INTENSITY = 22
    NOT_ITALIC = 23
    NOT_UNDERLINE = 24
    NOT_BLINK = 25
    NOT_REVERSE = 27
    NOT_HIDDEN = 28
    NOT_STRIKETHROUGH = 29


# =============================================================================
# 工具函数
# =============================================================================

def strip_ansi(text: str) -> str:
    """移除字符串中所有 ANSI 转义序列。

    Args:
        text: 原始文本

    Returns:
        去除 ANSI 转义码后的纯文本

    Example:
        >>> strip_ansi("\\x1b[31mred\\x1b[0m")
        'red'
    """
    # 匹配 CSI 序列 (\x1b[...m) 和 OSC 序列 (\x1b]...\\x07)
    ansi_pattern = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]|\x1b\][^\x07]*\x07")
    return ansi_pattern.sub("", text)


def visible_length(text: str) -> int:
    """计算去除 ANSI 转义码后的可见字符长度。

    Args:
        text: 包含 ANSI 转义码的文本

    Returns:
        可见字符数

    Example:
        >>> visible_length("\\x1b[31mhello\\x1b[0m")
        5
    """
    return len(strip_ansi(text))


def is_tty(file=sys.stdout) -> bool:
    """判断文件描述符是否连接到 TTY 终端。

    Args:
        file: 文件对象

    Returns:
        True 如果连接到 TTY
    """
    try:
        return file.isatty()
    except (OSError, AttributeError):
        return False


def supports_color(file=sys.stdout) -> bool:
    """判断终端是否支持彩色输出。

    检查条件:
    1. 是否为 TTY
    2. 环境变量中是否设置了 NO_COLOR
    3. Windows 上是否支持虚拟终端处理

    Returns:
        True 如果终端支持颜色
    """
    # NO_COLOR 环境变量优先
    if os.environ.get("NO_COLOR"):
        return False

    # 强制彩色环境变量
    if os.environ.get("FORCE_COLOR"):
        return True

    if not is_tty(file):
        return False

    # Windows 特殊处理
    if platform.system() == "Windows":
        # Windows 10+ 支持虚拟终端处理
        return True

    return True


# =============================================================================
# 主工具类
# =============================================================================

class AnsiColor:
    """ANSI 颜色与样式工具类。

    功能:
    - 前景色/背景色设置
    - 样式组合 (bold, italic, underline 等)
    - 256 色与 RGB 真彩色支持
    - 全局禁用开关
    - 链式调用 API

    Attributes:
        disabled: 是否禁用 ANSI 输出

    Example:
        >>> ac = AnsiColor()
        >>> ac.red("错误信息")
        >>> ac.bold(ac.yellow("警告"))
        >>> ac.on_bg(ac.green("成功"), Color.RED)  # 红底绿字
    """

    _global_disabled: bool = False

    def __init__(self, disabled: Optional[bool] = None) -> None:
        """初始化颜色工具。

        Args:
            disabled: 是否禁用 ANSI。None 表示自动检测终端能力。
        """
        if disabled is None:
            self.disabled: bool = not supports_color()
        else:
            self.disabled = disabled

    @classmethod
    def disable_all(cls) -> None:
        """全局禁用所有 AnsiColor 实例的 ANSI 输出。"""
        cls._global_disabled = True

    @classmethod
    def enable_all(cls) -> None:
        """全局启用所有 AnsiColor 实例的 ANSI 输出。"""
        cls._global_disabled = False

    @classmethod
    def reset_global(cls) -> None:
        """重置全局禁用状态。"""
        cls._global_disabled = False

    def _wrap(self, codes: Sequence[Union[int, str]], text: str) -> str:
        """将文本包裹在 ANSI 转义序列中。

        Args:
            codes: ANSI 代码列表
            text: 要着色的文本

        Returns:
            带颜色的文本
        """
        if self.disabled or self._global_disabled or not codes:
            return text

        escape = "".join(f"\x1b[{code}m" for code in codes)
        return f"{escape}{text}\x1b[0m"

    def _code(self, codes: Sequence[Union[int, str]]) -> str:
        """生成纯 ANSI 转义序列（无文本）。

        Args:
            codes: ANSI 代码列表

        Returns:
            ANSI 转义序列字符串
        """
        if self.disabled or self._global_disabled or not codes:
            return ""
        return "".join(f"\x1b[{code}m" for code in codes)

    # ---- 前景色 ----

    def fg(self, text: str, color: Color) -> str:
        """设置前景色。

        Args:
            text: 文本
            color: Color 枚举值

        Returns:
            着色后的文本
        """
        return self._wrap([color.value], text)

    def black(self, text: str) -> str:
        return self._wrap([Color.BLACK.value], text)

    def red(self, text: str) -> str:
        return self._wrap([Color.RED.value], text)

    def green(self, text: str) -> str:
        return self._wrap([Color.GREEN.value], text)

    def yellow(self, text: str) -> str:
        return self._wrap([Color.YELLOW.value], text)

    def blue(self, text: str) -> str:
        return self._wrap([Color.BLUE.value], text)

    def magenta(self, text: str) -> str:
        return self._wrap([Color.MAGENTA.value], text)

    def cyan(self, text: str) -> str:
        return self._wrap([Color.CYAN.value], text)

    def white(self, text: str) -> str:
        return self._wrap([Color.WHITE.value], text)

    # ---- 背景色 ----

    def bg(self, text: str, color: Color) -> str:
        """设置背景色。

        Args:
            text: 文本
            color: Color 枚举值

        Returns:
            带背景色的文本
        """
        return self._wrap([color.bg_code], text)

    def on_red(self, text: str) -> str:
        """红底文本。"""
        return self._wrap([Color.RED.bg_code], text)

    def on_green(self, text: str) -> str:
        """绿底文本。"""
        return self._wrap([Color.GREEN.bg_code], text)

    def on_yellow(self, text: str) -> str:
        """黄底文本。"""
        return self._wrap([Color.YELLOW.bg_code], text)

    def on_blue(self, text: str) -> str:
        """蓝底文本。"""
        return self._wrap([Color.BLUE.bg_code], text)

    def on_black(self, text: str) -> str:
        """黑底文本。"""
        return self._wrap([Color.BLACK.bg_code], text)

    # ---- 样式 ----

    def bold(self, text: str) -> str:
        """粗体文本。"""
        return self._wrap([Style.BOLD.value], text)

    def dim(self, text: str) -> str:
        """暗淡文本。"""
        return self._wrap([Style.DIM.value], text)

    def italic(self, text: str) -> str:
        """斜体文本。"""
        return self._wrap([Style.ITALIC.value], text)

    def underline(self, text: str) -> str:
        """下划线文本。"""
        return self._wrap([Style.UNDERLINE.value], text)

    def blink(self, text: str) -> str:
        """闪烁文本。"""
        return self._wrap([Style.BLINK.value], text)

    def reverse(self, text: str) -> str:
        """反色文本。"""
        return self._wrap([Style.REVERSE.value], text)

    def strikethrough(self, text: str) -> str:
        """删除线文本。"""
        return self._wrap([Style.STRIKETHROUGH.value], text)

    def hidden(self, text: str) -> str:
        """隐藏文本。"""
        return self._wrap([Style.HIDDEN.value], text)

    def style(self, text: str, style: Style) -> str:
        """应用样式。

        Args:
            text: 文本
            style: Style 枚举值

        Returns:
            带样式的文本
        """
        return self._wrap([style.value], text)

    # ---- 组合 ----

    def apply(self, text: str, *colors: Union[Color, Style], bg: Optional[Color] = None) -> str:
        """组合应用多个颜色和样式。

        Args:
            text: 文本
            *colors: Color 或 Style 枚举值列表
            bg: 背景色 (可选)

        Returns:
            组合着色后的文本

        Example:
            >>> ac.apply("警告", Color.YELLOW, Style.BOLD)
            >>> ac.apply("错误", Color.RED, Style.BOLD, bg=Color.YELLOW)
        """
        codes = []
        for c in colors:
            if isinstance(c, Color):
                codes.append(c.value)
            elif isinstance(c, Style):
                codes.append(c.value)
        if bg:
            codes.append(bg.bg_code)
        return self._wrap(codes, text)

    # ---- 256 色 ----

    def color256(self, text: str, fg: Optional[int] = None, bg: Optional[int] = None) -> str:
        """应用 256 色。

        Args:
            text: 文本
            fg: 前景色代码 (0-255)
            bg: 背景色代码 (0-255)

        Returns:
            256 色文本

        Example:
            >>> ac.color256("文本", fg=196)  # 亮红色
        """
        if not fg and not bg:
            return text
        codes = []
        if fg is not None:
            codes.append(f"38;5;{fg}")
        if bg is not None:
            codes.append(f"48;5;{bg}")
        return self._wrap(codes, text)

    # ---- RGB 真彩色 ----

    def color_rgb(self, text: str, fg: Optional[Tuple[int, int, int]] = None, bg: Optional[Tuple[int, int, int]] = None) -> str:
        """应用 RGB 真彩色。

        Args:
            text: 文本
            fg: 前景色 (R, G, B) 元组
            bg: 背景色 (R, G, B) 元组

        Returns:
            真彩色文本

        Example:
            >>> ac.color_rgb("自定义颜色", fg=(255, 128, 0))
        """
        if not fg and not bg:
            return text
        codes = []
        if fg is not None:
            codes.append(f"38;2;{fg[0]};{fg[1]};{fg[2]}")
        if bg is not None:
            codes.append(f"48;2;{bg[0]};{bg[1]};{bg[2]}")
        return self._wrap(codes, text)

    # ---- 特殊输出 ----

    def reset(self) -> str:
        """生成 ANSI 重置代码。"""
        return self._code([Style.RESET.value])

    def clear_line(self) -> str:
        """清除当前行的 ANSI 序列。"""
        if self.disabled or self._global_disabled:
            return ""
        return "\r\x1b[2K"

    def clear_screen(self) -> str:
        """清屏 ANSI 序列。"""
        if self.disabled or self._global_disabled:
            return ""
        return "\x1b[2J\x1b[H"

    def move_cursor(self, line: int, col: Optional[int] = None) -> str:
        """移动光标位置。

        Args:
            line: 行号 (从 1 开始)
            col: 列号 (从 1 开始，可选)

        Returns:
            光标移动 ANSI 序列
        """
        if self.disabled or self._global_disabled:
            return ""
        if col is not None:
            return f"\x1b[{line};{col}H"
        return f"\x1b[{line}G"

    def cursor_hide(self) -> str:
        """隐藏光标。"""
        if self.disabled or self._global_disabled:
            return ""
        return "\x1b[?25l"

    def cursor_show(self) -> str:
        """显示光标。"""
        if self.disabled or self._global_disabled:
            return ""
        return "\x1b[?25h"

    # ---- 上下文管理器 ----

    @contextmanager
    def styled(self, *colors: Union[Color, Style], bg: Optional[Color] = None) -> Generator[None, None, None]:
        """上下文管理器：在作用域内设置颜色。

        Args:
            *colors: 颜色/样式列表
            bg: 背景色

        Yields:
            None

        Example:
            >>> with ac.styled(Color.RED, Style.BOLD):
            ...     print("这是一段红色粗体文本的开头")
        """
        start = self._code(
            [c.value if isinstance(c, (Color, Style)) else int(c) for c in colors]
            + ([bg.bg_code] if bg else [])
        )
        end = self._code([Style.RESET.value])
        sys.stdout.write(start)
        sys.stdout.flush()
        try:
            yield
        finally:
            sys.stdout.write(end)
            sys.stdout.flush()

    # ---- 便捷函数 ----

    def success(self, text: str) -> str:
        """绿色成功消息。"""
        return self.bold(self.green(f"✓ {text}"))

    def error(self, text: str) -> str:
        """红色错误消息。"""
        return self.bold(self.red(f"✗ {text}"))

    def warning(self, text: str) -> str:
        """黄色警告消息。"""
        return self.bold(self.yellow(f"⚠ {text}"))

    def info(self, text: str) -> str:
        """蓝色信息消息。"""
        return self.bold(self.blue(f"ℹ {text}"))

    def dimmed(self, text: str) -> str:
        """灰色提示文本。"""
        return self.dim(self.white(text))

    def highlight(self, text: str) -> str:
        """高亮文本 (黄底黑字)。"""
        return self.apply(text, Color.BLACK, bg=Color.YELLOW)


# 模块级便捷实例
_default_color = AnsiColor()
