"""Elution CLI 模块 — 命令行交互入口与增强工具。

子模块:
  ansi_color  — ANSI 颜色/样式工具
  completer   — readline 自动补全
  history     — 命令历史持久化
  progress    — Spinner / ProgressBar
  formatter   — 输出格式化

向后兼容: 同时导出旧 cli_main.py 中的 parse_args, build_config, setup_logging。
"""

# 颜色/样式
from .ansi_color import AnsiColor, Color, Style, strip_ansi, visible_length, supports_color

# 补全
from .completer import CLICompleter

# 历史
from .history import CLIHistory

# 进度
from .progress import ProgressBar, Spinner

# 状态栏
from .status_bar import SessionStatusBar, clear_status_bar

# 格式化
from .formatter import MessageBlock, OutputFormatter

__all__ = [
    # 颜色
    "AnsiColor", "Color", "Style", "strip_ansi", "visible_length", "supports_color",
    # 补全
    "CLICompleter", "CommandInfo", "ToolDef",
    # 历史
    "CLIHistory",
    # 进度
    "ProgressBar", "Spinner",
    # 状态栏
    "SessionStatusBar", "clear_status_bar",
    # 格式化
    "MessageBlock", "OutputFormatter",
]

# 延迟加载旧 CLI 入口函数（避免循环导入）
def __getattr__(name):
    if name == "parse_args":
        from ..cli_main import parse_args
        return parse_args
    if name == "build_config":
        from ..cli_main import build_config
        return build_config
    if name == "setup_logging":
        from ..cli_main import setup_logging
        return setup_logging
    if name == "main":
        from ..cli_main import main
        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")