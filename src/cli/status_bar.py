"""Elution CLI 会话状态栏 — 底部状态指示器。

类似 Hermes 的底部状态栏，实时显示:
  - 模型名称
  - Token 用量 / 上下文长度
  - 进度条 + 百分比
  - 消息数
  - 当前轮次耗时
  - 会话总时长

用法:
    >>> sb = SessionStatusBar(model="qwen3.6-27b", context_length=131072)
    >>> sb.start_turn()          # 开始轮次，启动实时刷新
    # 底部状态栏每 500ms 刷新一次，显示  思考中 + 耗时递增
    >>> sb.end_turn(tokens=5000) # 结束轮次，停止刷新，更新 token

设计原则:
  - 非 TTY 环境自动静默
  - thinking 状态时自动后台刷新 (500ms 间隔)
  - 使用 ANSI cursor save/restore 不干扰输出
"""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from typing import Optional


class SessionStatusBar:
    """底部会话状态栏，支持实时刷新。

    Attributes:
        model: 模型名称显示字符串
        context_length: 上下文窗口大小 (tokens)
        current_tokens: 当前已用 token 数
        message_count: 消息总数
        use_color: 是否启用颜色
        disabled: 是否禁用渲染
    """

    # 角色/状态图标
    ICON_READY = "⚙"      # 等待输入
    ICON_THINKING = "◐"   # 思考中
    ICON_DONE = "✓"       # 完成

    # 颜色
    COLOR_MODEL = "\x1b[1;36m"     # 粗体青色
    COLOR_TOKENS = "\x1b[33m"      # 黄色
    COLOR_BAR = "\x1b[35m"         # 洋红
    COLOR_MSGS = "\x1b[32m"        # 绿色
    COLOR_TIME = "\x1b[37m"        # 白色
    COLOR_SEPARATOR = "\x1b[2m"    # 暗淡分隔符
    RESET = "\x1b[0m"

    # 实时刷新间隔 (秒)
    LIVE_INTERVAL = 0.5

    def __init__(
        self,
        model: str = "",
        context_length: int = 131_072,
        use_color: Optional[bool] = None,
    ) -> None:
        self.model = model
        self.context_length = context_length
        self.current_tokens = 0
        self.message_count = 0
        self.use_color = use_color if use_color is not None else sys.stdout.isatty()
        self.disabled = not sys.stdout.isatty()

        self._session_start = time.time()
        self._turn_start: Optional[float] = None
        self._state = "ready"

        # 实时刷新线程
        self._live_thread: Optional[threading.Thread] = None
        self._live_running = False
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def start_turn(self) -> None:
        """标记新轮次开始 (思考中)，启动实时刷新。"""
        self._turn_start = time.time()
        self._state = "thinking"
        self._start_live_refresh()
        self._render_once()

    def end_turn(self, tokens: int = 0) -> None:
        """标记轮次结束，停止实时刷新，更新 token 计数。"""
        self._stop_live_refresh()
        self._turn_start = None
        self._state = "done"
        if tokens > 0:
            self.current_tokens += tokens
        self.inc_messages()
        self._render_once()

    # ------------------------------------------------------------------
    # 数据操作
    # ------------------------------------------------------------------

    def update_tokens(self, tokens: int) -> None:
        self.current_tokens = tokens

    def inc_tokens(self, amount: int = 1) -> None:
        self.current_tokens += amount

    def inc_messages(self) -> None:
        self.message_count += 1

    # ------------------------------------------------------------------
    # 属性
    # ------------------------------------------------------------------

    @property
    def session_elapsed(self) -> float:
        return time.time() - self._session_start

    @property
    def turn_elapsed(self) -> float:
        if self._turn_start is None:
            return 0.0
        return time.time() - self._turn_start

    @property
    def usage_pct(self) -> float:
        if self.context_length == 0:
            return 0.0
        return (self.current_tokens / self.context_length) * 100

    # ------------------------------------------------------------------
    # 格式化
    # ------------------------------------------------------------------

    def _format_tokens(self, tokens: int) -> str:
        if tokens >= 1_000_000:
            return f"{tokens / 1_000_000:.1f}M"
        elif tokens >= 1_000:
            return f"{tokens / 1_000:.1f}K"
        return str(tokens)

    def _format_time(self, seconds: float) -> str:
        if seconds < 1:
            return f"{int(seconds * 1000)}ms"
        elif seconds < 60:
            return f"{int(seconds)}s"
        elif seconds < 3600:
            minutes = int(seconds // 60)
            secs = int(seconds % 60)
            return f"{minutes}m {secs:02d}s"
        else:
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            return f"{hours}h {minutes:02d}m"

    def _format_model(self) -> str:
        if not self.model:
            return ""
        name = self.model
        for prefix in ["meta/", "openai/", "anthropic/", "google/"]:
            if name.startswith(prefix):
                name = name[len(prefix):]
        if len(name) > 24:
            name = name[:21] + "..."
        if self.use_color:
            return f"{self.COLOR_MODEL}{name}{self.RESET}"
        return name

    def _progress_bar(self, width: int = 16) -> str:
        pct = self.usage_pct
        filled = int(width * pct / 100)
        empty = width - filled
        bar = "\u2588" * filled + "\u2591" * empty
        if self.use_color:
            return f"{self.COLOR_BAR}[{bar}]{self.RESET}"
        return f"[{bar}]"

    def _state_icon(self) -> str:
        return {
            "ready": self.ICON_READY,
            "thinking": self.ICON_THINKING,
            "done": self.ICON_DONE,
        }.get(self._state, self.ICON_READY)

    def _format_separator(self) -> str:
        if self.use_color:
            return f"{self.COLOR_SEPARATOR} \u2502 {self.RESET}"
        return " \u2502 "

    @staticmethod
    def _visible_length(text: str) -> int:
        stripped = re.sub(r'\x1b\[[0-9;]*[mKH]|(\x1b\[[0-9]+[AB])', '', text)
        width = 0
        for ch in stripped:
            cp = ord(ch)
            if cp >= 0x1100 and (
                cp <= 0x115f or cp == 0x2329 or cp == 0x232a or
                (0x2e80 <= cp <= 0x9fff) or
                (0xe000 <= cp <= 0xf8ff) or
                (0xff00 <= cp <= 0xff60) or
                (0xffe0 <= cp <= 0xffe6) or
                (0x1f000 <= cp <= 0x1ffff) or
                (0x20000 <= cp <= 0x2ffff) or
                (0x1f300 <= cp <= 0x1f9ff)
            ):
                width += 2
            else:
                width += 1
        return width

    @staticmethod
    def _truncate(text: str, max_width: int) -> str:
        ansi_pattern = re.compile(r'\x1b\[[0-9;]*[mKH]')
        result = []
        current_width = 0
        i = 0
        chars = list(text)
        while i < len(chars) and current_width < max_width:
            ch = chars[i]
            if ch == '\x1b':
                match = ansi_pattern.match(text[i:])
                if match:
                    result.append(text[i:i + match.end()])
                    i += match.end()
                    continue
            cp = ord(ch)
            char_width = 2 if (cp >= 0x1100 and (
                cp <= 0x115f or cp == 0x2329 or cp == 0x232a or
                (0x2e80 <= cp <= 0x9fff) or
                (0xe000 <= cp <= 0xf8ff) or
                (0xff00 <= cp <= 0xff60) or
                (0xffe0 <= cp <= 0xffe6)
            )) else 1
            if current_width + char_width <= max_width:
                result.append(ch)
                current_width += char_width
            i += 1
        return ''.join(result)

    # ------------------------------------------------------------------
    # 构建完整状态栏字符串
    # ------------------------------------------------------------------

    def _build_line(self, width: int) -> str:
        """构建一行完整状态栏内容。"""
        parts = []

        model_str = self._format_model()
        icon = self._state_icon()
        parts.append(f"({icon} {model_str}")

        tokens_used = self._format_tokens(self.current_tokens)
        tokens_total = self._format_tokens(self.context_length)
        tokens_str = f"{tokens_used}/{tokens_total}"
        if self.use_color:
            tokens_str = f"{self.COLOR_TOKENS}{tokens_str}{self.RESET}"
        parts.append(tokens_str)

        bar = self._progress_bar()
        pct_str = f"{self.usage_pct:.1f}%"
        if self.use_color:
            pct_str = f"{self.COLOR_BAR}{pct_str}{self.RESET}"
        parts.append(f"{bar} {pct_str}")

        msgs_str = f"{self.message_count} msgs"
        if self.use_color:
            msgs_str = f"{self.COLOR_MSGS}{msgs_str}{self.RESET}"
        parts.append(msgs_str)

        turn_time = self._format_time(self.turn_elapsed)
        if self.use_color:
            turn_time = f"{self.COLOR_TIME}\u23f1 {turn_time}{self.RESET}"
        else:
            turn_time = f"\u23f1 {turn_time}"
        parts.append(turn_time)

        session_time = self._format_time(self.session_elapsed)
        if self.use_color:
            session_time = f"{self.COLOR_TIME}\u23f2 {session_time}{self.RESET}"
        else:
            session_time = f"\u23f2 {session_time}"
        parts.append(session_time)

        sep = self._format_separator()
        line = sep.join(parts) + ")"

        visible_len = self._visible_length(line)
        if visible_len < width:
            line += " " * (width - visible_len)
        elif visible_len > width:
            line = self._truncate(line, width)

        return line

    def _get_width(self) -> int:
        try:
            return os.get_terminal_size().columns
        except (OSError, AttributeError):
            return 80

    # ------------------------------------------------------------------
    # 渲染
    # ------------------------------------------------------------------

    def _render_once(self) -> None:
        """在终端底部渲染一行状态栏 (cursor save/restore)。"""
        if self.disabled:
            return

        width = self._get_width()
        line = self._build_line(width)

        # 换行 + 保存光标 -> 写状态栏 -> 恢复光标
        sys.stdout.write(f"\n\x1b[s\x1b[2K\r{line}\x1b[u")
        sys.stdout.flush()

    def render(self, width: Optional[int] = None) -> None:
        """一次性渲染 (向后兼容别名)。"""
        self._render_once()

    def render_inline(self, width: Optional[int] = None) -> str:
        """返回状态栏字符串 (不直接输出)，用于测试。"""
        if self.disabled:
            return ""
        w = width or self._get_width()
        return self._build_line(w)

    # ------------------------------------------------------------------
    # 实时刷新线程
    # ------------------------------------------------------------------

    def _start_live_refresh(self) -> None:
        """启动后台刷新线程。"""
        if self.disabled or self._live_running:
            return
        self._live_running = True
        self._live_thread = threading.Thread(
            target=self._live_loop, daemon=True
        )
        self._live_thread.start()

    def _stop_live_refresh(self) -> None:
        """停止后台刷新线程。"""
        self._live_running = False
        if self._live_thread is not None:
            self._live_thread.join(timeout=2.0)
            self._live_thread = None

    def _live_loop(self) -> None:
        """后台刷新循环。"""
        while self._live_running:
            with self._lock:
                if not self._live_running:
                    break
                try:
                    self._render_once()
                except Exception:
                    break
            # 分段 sleep，便于快速响应停止信号
            for _ in range(int(self.LIVE_INTERVAL * 10)):
                if not self._live_running:
                    break
                time.sleep(0.1)


def clear_status_bar() -> None:
    """清除终端底部的状态栏行。"""
    if not sys.stdout.isatty():
        return
    sys.stdout.write("\n\x1b[2K\r")
    sys.stdout.flush()
