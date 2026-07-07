"""Elution SessionStatusBar 单元测试。

测试范围:
  - 初始化与默认值
  - token 计数与百分比
  - 时间格式化
  - 状态图标切换 (ready/thinking/done)
  - 模型名称格式化
  - 进度条生成
  - 消息计数
  - 非 TTY 自动禁用
  - 无颜色模式
  - 实时刷新线程
"""

from __future__ import annotations

import sys
import time
import pytest
from src.cli.status_bar import SessionStatusBar, clear_status_bar


@pytest.fixture
def status_bar():
    """创建测试用的状态栏，强制启用。"""
    sb = SessionStatusBar(
        model="Qwen3.6-27B-Q4_K_M",
        context_length=100100,
        use_color=True,
    )
    sb.disabled = False  # 强制启用 (测试环境非 TTY)
    return sb


@pytest.fixture
def status_bar_no_color():
    """创建无颜色模式的状态栏。"""
    sb = SessionStatusBar(
        model="gpt-4",
        context_length=8192,
        use_color=False,
    )
    sb.disabled = False
    return sb


# =============================================================================
# 初始化与默认值
# =============================================================================

class TestInit:
    def test_default_values(self, status_bar):
        assert status_bar.model == "Qwen3.6-27B-Q4_K_M"
        assert status_bar.context_length == 100100
        assert status_bar.current_tokens == 0
        assert status_bar.message_count == 0
        assert status_bar.usage_pct == 0.0

    def test_empty_model(self):
        sb = SessionStatusBar(model="")
        sb.disabled = False
        line = sb.render_inline(width=80)
        # 即使模型为空，也不会崩溃
        assert "│" in line or "├" in line or "(" in line

    def test_zero_context_length(self):
        sb = SessionStatusBar(context_length=0)
        assert sb.usage_pct == 0.0


# =============================================================================
# Token 计数与百分比
# =============================================================================

class TestTokenTracking:
    def test_update_tokens(self, status_bar):
        status_bar.update_tokens(50000)
        assert status_bar.current_tokens == 50000
        assert abs(status_bar.usage_pct - 49.95) < 0.1

    def test_inc_tokens(self, status_bar):
        status_bar.inc_tokens(100)
        assert status_bar.current_tokens == 100
        status_bar.inc_tokens(200)
        assert status_bar.current_tokens == 300

    def test_end_turn_adds_tokens(self, status_bar):
        status_bar.update_tokens(1000)
        status_bar.end_turn(tokens=500)
        assert status_bar.current_tokens == 1500

    def test_format_tokens_small(self, status_bar):
        assert status_bar._format_tokens(500) == "500"

    def test_format_tokens_thousands(self, status_bar):
        assert status_bar._format_tokens(1000) == "1.0K"
        assert status_bar._format_tokens(28000) == "28.0K"
        assert status_bar._format_tokens(100100) == "100.1K"

    def test_format_tokens_millions(self, status_bar):
        assert status_bar._format_tokens(1_500_000) == "1.5M"


# =============================================================================
# 消息计数
# =============================================================================

class TestMessageCount:
    def test_inc_messages(self, status_bar):
        assert status_bar.message_count == 0
        status_bar.inc_messages()
        assert status_bar.message_count == 1
        status_bar.inc_messages()
        status_bar.inc_messages()
        assert status_bar.message_count == 3

    def test_end_turn_inc_messages(self, status_bar):
        status_bar.end_turn()
        assert status_bar.message_count == 1
        status_bar.end_turn()
        assert status_bar.message_count == 2


# =============================================================================
# 时间格式化
# =============================================================================

class TestTimeFormatting:
    def test_format_time_subsecond(self, status_bar):
        assert status_bar._format_time(0.5) == "500ms"

    def test_format_time_seconds(self, status_bar):
        assert status_bar._format_time(30) == "30s"
        assert status_bar._format_time(59) == "59s"

    def test_format_time_minutes(self, status_bar):
        assert status_bar._format_time(60) == "1m 00s"
        assert status_bar._format_time(125) == "2m 05s"
        assert status_bar._format_time(3599) == "59m 59s"
        # 3600+ switches to hours format
        assert status_bar._format_time(3661) == "1h 01m"

    def test_format_time_hours(self, status_bar):
        assert status_bar._format_time(7200) == "2h 00m"
        assert status_bar._format_time(3661) == "1h 01m"

    def test_elapsed_times(self, status_bar):
        time.sleep(0.1)
        assert status_bar.session_elapsed >= 0.1

    def test_turn_elapsed_not_started(self, status_bar):
        assert status_bar.turn_elapsed == 0.0

    def test_turn_elapsed_running(self, status_bar):
        status_bar.start_turn()
        time.sleep(0.05)
        assert status_bar.turn_elapsed > 0
        status_bar.end_turn()


# =============================================================================
# 实时刷新
# =============================================================================

class TestLiveRefresh:
    def test_live_thread_starts(self, status_bar):
        status_bar.start_turn()
        assert status_bar._live_running is True
        assert status_bar._live_thread is not None
        time.sleep(0.6)
        status_bar.end_turn()

    def test_live_thread_stops(self, status_bar):
        status_bar.start_turn()
        time.sleep(0.2)
        status_bar.end_turn()
        assert status_bar._live_running is False

    def test_disabled_does_not_start_thread(self):
        sb = SessionStatusBar()
        sb.disabled = True
        sb.start_turn()
        assert sb._live_thread is None

    def test_double_start_no_extra_thread(self, status_bar):
        status_bar.start_turn()
        time.sleep(0.1)
        # Calling start_turn again should not spawn another thread
        status_bar.start_turn()
        assert status_bar._live_thread is not None
        status_bar.end_turn()

    def test_live_refresh_updates_time(self, status_bar):
        status_bar.start_turn()
        t1 = status_bar.turn_elapsed
        time.sleep(0.3)
        t2 = status_bar.turn_elapsed
        assert t2 > t1
        status_bar.end_turn()


# =============================================================================
# 状态图标
# =============================================================================

class TestStateIcon:
    def test_ready_icon(self, status_bar):
        assert status_bar._state_icon() == SessionStatusBar.ICON_READY

    def test_thinking_icon(self, status_bar):
        status_bar.start_turn()
        assert status_bar._state_icon() == SessionStatusBar.ICON_THINKING
        status_bar.end_turn()

    def test_done_icon(self, status_bar):
        status_bar.end_turn()
        assert status_bar._state_icon() == SessionStatusBar.ICON_DONE

    def test_icon_constants(self):
        assert SessionStatusBar.ICON_READY == "⚙"
        assert SessionStatusBar.ICON_THINKING == "◐"
        assert SessionStatusBar.ICON_DONE == "✓"


# =============================================================================
# 模型名称格式化
# =============================================================================

class TestModelFormatting:
    def test_no_prefix(self, status_bar):
        model_str = status_bar._format_model()
        assert "Qwen3.6" in model_str

    def test_with_prefix(self):
        sb = SessionStatusBar(model="meta/llama-3.1-70b")
        sb.disabled = False
        model_str = sb._format_model()
        assert "llama-3.1-70b" in model_str
        assert "meta/" not in model_str

    def test_truncated_name(self):
        sb = SessionStatusBar(model="anthropic/this-is-a-very-long-model-name-that-exceeds")
        sb.disabled = False
        model_str = sb._format_model()
        assert "..." in model_str

    def test_no_color_model(self, status_bar_no_color):
        model_str = status_bar_no_color._format_model()
        assert "\x1b[" not in model_str  # No ANSI codes


# =============================================================================
# 进度条
# =============================================================================

class TestProgressBar:
    def test_empty_bar(self, status_bar):
        bar = status_bar._progress_bar(10)
        assert "░" * 10 in bar

    def test_full_bar(self, status_bar):
        status_bar.update_tokens(100100)
        bar = status_bar._progress_bar(10)
        assert "█" * 10 in bar

    def test_half_bar(self, status_bar):
        status_bar.update_tokens(50050)
        bar = status_bar._progress_bar(10)
        assert "█" * 5 in bar
        assert "░" * 5 in bar


# =============================================================================
# 渲染
# =============================================================================

class TestRender:
    def test_render_inline_contains_parts(self, status_bar):
        status_bar.update_tokens(28000)
        status_bar.inc_messages()

        line = status_bar.render_inline(width=120)
        assert "Qwen3.6" in line
        assert "28.0K" in line
        assert "100.1K" in line
        assert "1 msgs" in line
        assert "│" in line

    def test_render_no_color(self, status_bar_no_color):
        status_bar_no_color.update_tokens(1000)
        status_bar_no_color.inc_messages()

        line = status_bar_no_color.render_inline(width=120)
        assert "\x1b[" not in line  # No ANSI codes
        assert "gpt-4" in line
        assert "1 msgs" in line

    def test_disabled_does_not_render(self):
        sb = SessionStatusBar()
        assert sb.disabled is True  # 非 TTY 自动禁用
        line = sb.render_inline()
        assert line == ""

    def test_visible_length_no_ansi(self):
        assert SessionStatusBar._visible_length("hello") == 5

    def test_visible_length_with_ansi(self):
        text = "\x1b[31mhello\x1b[0m"
        length = SessionStatusBar._visible_length(text)
        assert length == 5  # ANSI codes excluded

    def test_render_fits_width(self):
        sb = SessionStatusBar(model="test", context_length=1000, use_color=False)
        sb.disabled = False
        line = sb.render_inline(width=200)
        visible = SessionStatusBar._visible_length(line)
        assert visible == 200


# =============================================================================
# 完整工作流
# =============================================================================

class TestWorkflow:
    def test_full_turn_cycle(self):
        sb = SessionStatusBar(
            model="qwen3.6-27b",
            context_length=131072,
            use_color=True,
        )
        sb.disabled = False

        # 初始状态
        assert sb.message_count == 0
        assert sb.current_tokens == 0

        # 开始轮次
        sb.start_turn()
        assert sb._state == "thinking"

        time.sleep(0.01)

        # 结束轮次
        sb.end_turn(tokens=5000)
        assert sb._state == "done"
        assert sb.message_count == 1
        assert sb.current_tokens == 5000

        # 第二轮
        sb.start_turn()
        time.sleep(0.01)
        sb.end_turn(tokens=3000)
        assert sb.message_count == 2
        assert sb.current_tokens == 8000

        # 渲染检查
        line = sb.render_inline(width=120)
        assert "2 msgs" in line
        assert "8.0K" in line

    def test_multiple_turns_accumulate(self):
        sb = SessionStatusBar(
            model="test",
            context_length=10000,
            use_color=False,
        )
        sb.disabled = False

        for i in range(10):
            sb.start_turn()
            time.sleep(0.001)
            sb.end_turn(tokens=100)

        assert sb.message_count == 10
        assert sb.current_tokens == 1000
        assert abs(sb.usage_pct - 10.0) < 0.1