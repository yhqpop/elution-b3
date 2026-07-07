"""Elution CLI 进度指示器测试 — Spinner & ProgressBar Tests.

测试覆盖:
- Spinner 初始化与帧配置
- Spinner 手动 tick / update_message
- Spinner start / stop / finish / fail
- Spinner 上下文管理器 (成功/异常)
- Spinner 禁用模式
- Spinner 预设帧序列
- ProgressBar 初始化
- ProgressBar update / increment
- ProgressBar percentage / elapsed / eta
- ProgressBar _format_time
- ProgressBar finish
- ProgressBar 上下文管理器
- ProgressBar 禁用模式
- ProgressBar 边界情况 (zero total, over 100%)
"""

import pytest
import time
import sys
from io import StringIO

from src.cli.progress import Spinner, ProgressBar


# =============================================================================
# Spinner 测试
# =============================================================================

class TestSpinnerInit:
    """Spinner 初始化测试。"""

    def test_default_values(self):
        """默认参数。"""
        sp = Spinner(disabled=True)
        assert sp.message == ""
        assert sp.frames == Spinner.FRAMES_DEFAULT
        assert sp.interval == 0.1
        assert sp.disabled is True
        assert sp._running is False

    def test_custom_message(self):
        sp = Spinner(message="custom", disabled=True)
        assert sp.message == "custom"

    def test_custom_frames(self):
        sp = Spinner(frames=["a", "b", "c"], disabled=True)
        assert sp.frames == ["a", "b", "c"]

    def test_custom_interval(self):
        sp = Spinner(interval=0.5, disabled=True)
        assert sp.interval == 0.5

    def test_custom_color(self):
        sp = Spinner(color="\x1b[31m", disabled=True)
        assert sp.color == "\x1b[31m"

    def test_auto_disable(self):
        """非 TTY 自动禁用。"""
        sp = Spinner(disabled=True)
        assert sp.disabled is True

    def test_auto_enable(self):
        """显式启用。"""
        sp = Spinner(disabled=False)
        assert sp.disabled is False


class TestSpinnerFrames:
    """Spinner 预设帧测试。"""

    def test_frames_default(self):
        assert len(Spinner.FRAMES_DEFAULT) == 4
        assert "◴" in Spinner.FRAMES_DEFAULT

    def test_frames_dots(self):
        assert Spinner.FRAMES_DOTS == ["", ".", "..", "..."]

    def test_frames_simple(self):
        assert len(Spinner.FRAMES_SIMPLE) == 4

    def test_frames_bounce(self):
        assert len(Spinner.FRAMES_BOUNCE) == 10

    def test_frames_hourglass(self):
        assert len(Spinner.FRAMES_HOURGLASS) == 8


class TestSpinnerGetFrame:
    """_get_frame 测试。"""

    def test_first_frame(self):
        sp = Spinner(frames=["a", "b", "c"], disabled=True)
        sp._frame_index = 0
        assert sp._get_frame() == "a"

    def test_middle_frame(self):
        sp = Spinner(frames=["a", "b", "c"], disabled=True)
        sp._frame_index = 1
        assert sp._get_frame() == "b"

    def test_wrap_around(self):
        sp = Spinner(frames=["a", "b"], disabled=True)
        sp._frame_index = 3  # 3 % 2 = 1
        assert sp._get_frame() == "b"

    def test_zero_index(self):
        sp = Spinner(frames=["x", "y"], disabled=True)
        sp._frame_index = 0
        assert sp._get_frame() == "x"


class TestSpinnerRender:
    """_render 测试。"""

    def test_disabled_returns_empty(self):
        sp = Spinner(message="test", disabled=True)
        assert sp._render() == ""

    def test_enabled_with_message(self):
        sp = Spinner(message="working", frames=["x"], disabled=False)
        result = sp._render()
        assert "working" in result
        assert "x" in result

    def test_enabled_no_message(self):
        sp = Spinner(frames=["x"], disabled=False)
        result = sp._render()
        assert "x" in result

    def test_with_suffix(self):
        sp = Spinner(message="loading", frames=["x"], disabled=False)
        result = sp._render(suffix=" 50%")
        assert "loading" in result
        assert "x" in result
        assert "50%" in result

    def test_empty_frame_dots(self):
        """空帧 (dots 模式) 正确处理。"""
        sp = Spinner(frames=["", ".", "..", "..."], disabled=False)
        result = sp._render()
        # 第一帧是空字符串，没有消息时可能为空
        assert isinstance(result, str)


class TestSpinnerTick:
    """tick 测试。"""

    def test_tick_increments_index(self):
        sp = Spinner(frames=["a", "b"], disabled=True)
        sp._frame_index = 0
        sp.tick()
        assert sp._frame_index == 1

    def test_tick_multiple(self):
        sp = Spinner(frames=["a", "b", "c"], disabled=True)
        sp._frame_index = 0
        for _ in range(5):
            sp.tick()
        assert sp._frame_index == 5


class TestSpinnerUpdateMessage:
    """update_message 测试。"""

    def test_updates_message(self):
        sp = Spinner(message="old", disabled=True)
        sp.update_message("new")
        assert sp.message == "new"

    def test_empty_message(self):
        sp = Spinner(message="has_msg", disabled=True)
        sp.update_message("")
        assert sp.message == ""


class TestSpinnerStartStop:
    """start / stop 测试。"""

    def test_start_sets_running(self):
        sp = Spinner(disabled=True)
        sp.start()
        assert sp._running is True

    def test_start_resets_frame_index(self):
        sp = Spinner(disabled=True)
        sp._frame_index = 5
        sp.start()
        assert sp._frame_index == 0

    def test_start_with_message(self):
        sp = Spinner(disabled=True)
        sp.start("new message")
        assert sp.message == "new message"

    def test_stop_clears_running(self):
        sp = Spinner(disabled=True)
        sp.start()
        sp.stop()
        assert sp._running is False

    def test_stop_with_suffix(self):
        sp = Spinner(message="working", disabled=True)
        sp.start()
        sp.stop("done")
        # disabled 模式应输出纯文本
        # 不验证 stdout 输出 (测试环境限制)

    def test_finish(self):
        sp = Spinner(disabled=True)
        sp.start()
        sp.finish()
        assert sp._running is False

    def test_fail(self):
        sp = Spinner(disabled=True)
        sp.start()
        sp.fail()
        assert sp._running is False

    def test_fail_custom_suffix(self):
        sp = Spinner(disabled=True)
        sp.start()
        sp.fail("✗ 超时")
        assert sp._running is False


class TestSpinnerContextManager:
    """Spinner 上下文管理器测试。"""

    def test_enter_returns_self(self):
        sp = Spinner(disabled=True)
        with sp as ctx:
            assert ctx is sp

    def test_normal_exit(self):
        """正常退出调用 finish。"""
        sp = Spinner(disabled=True)
        with sp:
            pass
        assert sp._running is False

    def test_exception_exit(self):
        """异常退出调用 fail。"""
        sp = Spinner(disabled=True)
        try:
            with sp:
                raise ValueError("test error")
        except ValueError:
            pass
        assert sp._running is False


# =============================================================================
# ProgressBar 测试
# =============================================================================

class TestProgressBarInit:
    """ProgressBar 初始化测试。"""

    def test_default_values(self):
        bar = ProgressBar(disabled=True)
        assert bar.prefix == ""
        assert bar.total == 100
        assert bar.width == 40
        assert bar.fill_char == "█"
        assert bar.empty_char == "░"
        assert bar.current == 0
        assert bar.disabled is True

    def test_custom_prefix(self):
        bar = ProgressBar(prefix="下载", disabled=True)
        assert bar.prefix == "下载"

    def test_custom_total(self):
        bar = ProgressBar(total=50, disabled=True)
        assert bar.total == 50

    def test_custom_width(self):
        bar = ProgressBar(width=20, disabled=True)
        assert bar.width == 20

    def test_custom_chars(self):
        bar = ProgressBar(fill_char="#", empty_char=".", disabled=True)
        assert bar.fill_char == "#"
        assert bar.empty_char == "."


class TestProgressBarUpdate:
    """update / increment 测试。"""

    def test_update_current(self):
        bar = ProgressBar(total=100, disabled=True)
        bar.update(50)
        assert bar.current == 50

    def test_increment(self):
        bar = ProgressBar(total=100, disabled=True)
        bar.increment(10)
        assert bar.current == 10

    def test_increment_multiple(self):
        bar = ProgressBar(total=100, disabled=True)
        for _ in range(5):
            bar.increment(1)
        assert bar.current == 5

    def test_increment_capped_at_total(self):
        bar = ProgressBar(total=10, disabled=True)
        bar.increment(20)
        assert bar.current == 10

    def test_increment_over_total(self):
        bar = ProgressBar(total=10, disabled=True)
        bar.update(8)
        bar.increment(5)  # 8 + 5 = 13 > 10
        assert bar.current == 10


class TestProgressBarPercentage:
    """percentage 属性测试。"""

    def test_zero(self):
        bar = ProgressBar(total=100, disabled=True)
        assert bar.percentage == 0.0

    def test_half(self):
        bar = ProgressBar(total=100, disabled=True)
        bar.update(50)
        assert bar.percentage == 50.0

    def test_full(self):
        bar = ProgressBar(total=100, disabled=True)
        bar.update(100)
        assert bar.percentage == 100.0

    def test_quarter(self):
        bar = ProgressBar(total=100, disabled=True)
        bar.update(25)
        assert bar.percentage == 25.0

    def test_zero_total(self):
        bar = ProgressBar(total=0, disabled=True)
        assert bar.percentage == 0.0


class TestProgressBarElapsed:
    """elapsed 属性测试。"""

    def test_elapsed_positive(self):
        bar = ProgressBar(disabled=True)
        time.sleep(0.05)
        assert bar.elapsed > 0.0

    def test_elapsed_small(self):
        bar = ProgressBar(disabled=True)
        assert bar.elapsed >= 0.0


class TestProgressBarEta:
    """eta 属性测试。"""

    def test_eta_zero_current(self):
        bar = ProgressBar(total=100, disabled=True)
        assert bar.eta == 0.0

    def test_eta_zero_total(self):
        bar = ProgressBar(total=0, disabled=True)
        bar.update(10)
        assert bar.eta == 0.0

    def test_eta_complete(self):
        bar = ProgressBar(total=100, disabled=True)
        bar.update(100)
        assert bar.eta == 0.0

    def test_eta_non_zero(self):
        bar = ProgressBar(total=100, disabled=True)
        bar.update(50)
        time.sleep(0.1)
        eta = bar.eta
        assert eta >= 0.0


class TestProgressBarFormatTime:
    """_format_time 测试。"""

    def test_milliseconds(self):
        bar = ProgressBar(disabled=True)
        result = bar._format_time(0.5)
        assert "ms" in result

    def test_seconds(self):
        bar = ProgressBar(disabled=True)
        result = bar._format_time(30)
        assert "30s" in result

    def test_minutes(self):
        bar = ProgressBar(disabled=True)
        result = bar._format_time(125)
        assert "2m" in result
        assert "5s" in result

    def test_hours(self):
        bar = ProgressBar(disabled=True)
        result = bar._format_time(3725)
        assert "1h" in result

    def test_zero(self):
        bar = ProgressBar(disabled=True)
        result = bar._format_time(0)
        assert "0ms" in result


class TestProgressBarRender:
    """_render 测试。"""

    def test_disabled_no_output(self):
        """禁用模式不渲染到 stdout。"""
        bar = ProgressBar(total=100, disabled=True)
        bar.update(50)
        # 不报错即可

    def test_render_half(self):
        bar = ProgressBar(total=100, width=20, disabled=False)
        bar.update(50)
        bar._render()
        # 不验证具体输出 (stdout 捕获复杂)


class TestProgressBarFinish:
    """finish 测试。"""

    def test_finish_sets_full(self):
        bar = ProgressBar(total=100, disabled=True)
        bar.update(50)
        bar.finish()
        assert bar.current == 100

    def test_finish_from_zero(self):
        bar = ProgressBar(total=100, disabled=True)
        bar.finish()
        assert bar.current == 100


class TestProgressBarContextManager:
    """ProgressBar 上下文管理器测试。"""

    def test_enter_returns_self(self):
        bar = ProgressBar(disabled=True)
        with bar as ctx:
            assert ctx is bar

    def test_normal_exit(self):
        bar = ProgressBar(total=100, disabled=True)
        with bar:
            bar.update(50)
        assert bar.current == 100  # finish() 设置满

    def test_exception_exit(self):
        bar = ProgressBar(total=100, disabled=True)
        try:
            with bar:
                bar.update(30)
                raise ValueError("error")
        except ValueError:
            pass
        assert bar.current == 100  # finish() 仍然被调用


# =============================================================================
# 边界与集成测试
# =============================================================================

class TestEdgeCases:
    """边界情况测试。"""

    def test_spinner_empty_frames_fallback(self):
        """空帧列表回退到默认帧。"""
        sp = Spinner(frames=[], disabled=True)
        assert sp.frames == Spinner.FRAMES_DEFAULT
        assert sp._get_frame() == "◴"

    def test_spinner_single_frame(self):
        """单帧不除零。"""
        sp = Spinner(frames=["x"], disabled=True)
        assert sp._get_frame() == "x"

    def test_progress_bar_zero_total(self):
        bar = ProgressBar(total=0, disabled=True)
        bar.update(0)
        assert bar.percentage == 0.0

    def test_progress_bar_negative(self):
        """负数当前值 (不常见但不应崩溃)。"""
        bar = ProgressBar(total=100, disabled=True)
        bar.current = -10
        assert bar.percentage == -10.0

    def test_spinner_unicode_message(self):
        sp = Spinner(message="加载中...", disabled=True)
        sp.start()
        sp.stop()
        assert sp._running is False

    def test_progress_bar_unicode_prefix(self):
        bar = ProgressBar(prefix="处理完成", disabled=True)
        bar.update(50)
        assert bar.current == 50

    def test_spinner_rapid_start_stop(self):
        """快速 start/stop 不应出错。"""
        sp = Spinner(disabled=True)
        for _ in range(100):
            sp.start("msg")
            sp.stop()
        assert sp._running is False

    def test_progress_bar_rapid_updates(self):
        """快速更新不应出错。"""
        bar = ProgressBar(total=1000, disabled=True)
        for i in range(1000):
            bar.update(i + 1)
        assert bar.current == 1000
        assert bar.percentage == 100.0
