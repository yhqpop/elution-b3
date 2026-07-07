"""Elution CLI 进度指示器 — Spinner 与 ProgressBar。

功能:
- Spinner: 旋转动画 (思考中指示器)
- ProgressBar: 进度条 (下载、处理进度)
- 支持自定义帧序列、颜色、速度
- 自动检测终端能力

设计原则:
- 非 TTY 环境自动静默
- 支持上下文管理器
- 可中断
"""

from __future__ import annotations

import math
import os
import sys
import time
from typing import List, Optional, Sequence


class Spinner:
    """终端旋转动画指示器。

    适用于长时间运行的操作，如 LLM 等待、文件下载等。

    Attributes:
        frames: 旋转帧字符序列
        interval: 帧切换间隔 (秒)
        color: 颜色 ANSI 代码
        disabled: 是否禁用动画 (非 TTY 时自动禁用)

    Example:
        >>> with Spinner("处理中..."):
        ...     time.sleep(2)
        # 输出: 处理中... ◐ (旋转中)
        # 结束后: 处理中... ✓ 完成

        >>> spinner = Spinner()
        >>> spinner.start("思考中")
        >>> time.sleep(1)
        >>> spinner.stop()
    """

    # 预设动画帧
    FRAMES_DEFAULT: List[str] = ["◴", "◷", "◶", "◵"]
    FRAMES_DOTS: List[str] = ["", ".", "..", "..."]
    FRAMES_SIMPLE: List[str] = ["|", "/", "-", "\\"]
    FRAMES_BOUNCE: List[str] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    FRAMES_HOURGLASS: List[str] = ["⢿", "⣻", "⣽", "⣾", "⣷", "⣯", "⣟", "⣿"]

    def __init__(
        self,
        message: str = "",
        frames: Optional[Sequence[str]] = None,
        interval: float = 0.1,
        color: str = "\x1b[36m",  # cyan
        disabled: Optional[bool] = None,
    ) -> None:
        """初始化旋转指示器。

        Args:
            message: 提示消息
            frames: 动画帧字符序列
            interval: 帧切换间隔 (秒)
            color: ANSI 颜色代码
            disabled: 是否禁用。None 表示自动检测。
        """
        self.message = message
        self.frames = list(frames) if frames else self.FRAMES_DEFAULT
        self.interval = interval
        self.color = color
        self.disabled = disabled if disabled is not None else not sys.stdout.isatty()
        self._running = False
        self._frame_index = 0
        self._thread = None
        self._stop_event = None

    def _get_frame(self) -> str:
        """获取当前帧字符。"""
        return self.frames[self._frame_index % len(self.frames)]

    def _render(self, suffix: str = "") -> str:
        """渲染当前帧的完整输出。

        Args:
            suffix: 后缀文本

        Returns:
            渲染后的字符串
        """
        if self.disabled:
            return ""
        frame = self._get_frame()
        parts = []
        if self.message:
            parts.append(self.message)
        if frame:
            parts.append(f"{self.color}{frame}\x1b[0m")
        if suffix:
            parts.append(suffix)
        return " ".join(parts)

    def _write_frame(self, suffix: str = "") -> None:
        """写入当前帧到终端。"""
        if self.disabled:
            return
        line = self._render(suffix)
        sys.stdout.write(f"\r{line}")
        sys.stdout.flush()

    def tick(self) -> None:
        """手动前进一帧。"""
        self._frame_index += 1
        self._write_frame()

    def update_message(self, message: str) -> None:
        """更新提示消息。

        Args:
            message: 新消息
        """
        self.message = message
        self._write_frame()

    def start(self, message: Optional[str] = None) -> None:
        """开始旋转动画。

        Args:
            message: 可选的新消息
        """
        if message:
            self.message = message
        self._running = True
        self._frame_index = 0
        self._write_frame()

    def stop(self, suffix: str = "") -> None:
        """停止旋转动画。

        Args:
            suffix: 停止时显示的后缀 (如 "✓ 完成")
        """
        self._running = False
        if not self.disabled:
            # 清除当前行并显示最终消息
            sys.stdout.write("\r")
            sys.stdout.write("\x1b[K")  # 清除行尾
            if self.message:
                sys.stdout.write(self.message)
            if suffix:
                sys.stdout.write(f" {suffix}")
            sys.stdout.write("\n")
            sys.stdout.flush()
        elif self.message:
            # 禁用模式下只输出纯文本
            sys.stdout.write(f"{self.message}\n")
            sys.stdout.flush()

    def finish(self) -> None:
        """停止动画并显示成功标记。"""
        self.stop("✓ 完成")

    def fail(self, suffix: str = "✗ 失败") -> None:
        """停止动画并显示失败标记。"""
        self.stop(suffix)

    def __enter__(self) -> "Spinner":
        """上下文管理器入口。"""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """上下文管理器出口。"""
        if exc_type is None:
            self.finish()
        else:
            self.fail()
        return None


class ProgressBar:
    """终端进度条。

    功能:
    - 固定宽度进度条
    - 百分比显示
    - 已处理/总数显示
    - _eta 估算
    - 自定义宽度、字符

    Attributes:
        width: 进度条宽度 (字符数)
        prefix: 前缀文本
        disabled: 是否禁用

    Example:
        >>> bar = ProgressBar("处理", total=100)
        >>> for i in range(100):
        ...     bar.update(i + 1)
        ...     do_work()
        >>> bar.finish()
        # 输出: 处理 |████████████████████░░░░| 80% (80/100)  ETA 1s
    """

    def __init__(
        self,
        prefix: str = "",
        total: int = 100,
        width: int = 40,
        fill_char: str = "█",
        empty_char: str = "░",
        disabled: Optional[bool] = None,
    ) -> None:
        """初始化进度条。

        Args:
            prefix: 前缀标签
            total: 总任务数
            width: 进度条宽度
            fill_char: 已填充字符
            empty_char: 未填充字符
            disabled: 是否禁用
        """
        self.prefix = prefix
        self.total = total
        self.width = width
        self.fill_char = fill_char
        self.empty_char = empty_char
        self.disabled = disabled if disabled is not None else not sys.stdout.isatty()
        self.current = 0
        self._start_time = time.time()
        self._last_update_time = time.time()

    def update(self, current: int) -> None:
        """更新进度。

        Args:
            current: 当前已完成数
        """
        self.current = current
        self._last_update_time = time.time()
        self._render()

    def increment(self, amount: int = 1) -> None:
        """增加进度。

        Args:
            amount: 增量
        """
        self.current = min(self.current + amount, self.total)
        self._last_update_time = time.time()
        self._render()

    @property
    def percentage(self) -> float:
        """当前完成百分比。"""
        if self.total == 0:
            return 0.0
        return (self.current / self.total) * 100

    @property
    def elapsed(self) -> float:
        """已用时间 (秒)。"""
        return time.time() - self._start_time

    @property
    def eta(self) -> float:
        """预计剩余时间 (秒)。"""
        if self.current == 0 or self.total == 0:
            return 0.0
        progress_ratio = self.current / self.total
        if progress_ratio >= 1.0:
            return 0.0
        elapsed = self.elapsed
        total_time = elapsed / progress_ratio
        return max(0.0, total_time - elapsed)

    def _format_time(self, seconds: float) -> str:
        """格式化时间为可读字符串。"""
        if seconds < 1:
            return f"{int(seconds * 1000)}ms"
        elif seconds < 60:
            return f"{int(seconds)}s"
        elif seconds < 3600:
            minutes = int(seconds // 60)
            secs = int(seconds % 60)
            return f"{minutes}m{secs}s"
        else:
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            return f"{hours}h{minutes}m"

    def _render(self) -> None:
        """渲染进度条到终端。"""
        if self.disabled:
            return

        pct = self.percentage
        filled_width = int(self.width * pct / 100)
        empty_width = self.width - filled_width

        bar = self.fill_char * filled_width + self.empty_char * empty_width

        eta_str = self._format_time(self.eta)

        parts = []
        if self.prefix:
            parts.append(f"{self.prefix}: ")
        parts.append(f"[{bar}]")
        parts.append(f" {pct:5.1f}%")
        parts.append(f" ({self.current}/{self.total})")
        parts.append(f" ETA {eta_str}")

        line = "".join(parts)
        sys.stdout.write(f"\r{line}")
        sys.stdout.flush()

    def finish(self) -> None:
        """完成进度条。"""
        self.current = self.total
        self._render()
        if not self.disabled:
            sys.stdout.write("\n")
            sys.stdout.flush()
        elif self.prefix:
            sys.stdout.write(f"{self.prefix}: 完成 ({self.total}/{self.total})\n")
            sys.stdout.flush()

    def __enter__(self) -> "ProgressBar":
        """上下文管理器入口。"""
        self._render()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """上下文管理器出口。"""
        self.finish()
        return None
