"""Elution CLI 进度指示器测试 — Progress Tests.

测试覆盖:
- Spinner: 初始化、帧序列、tick、update_message、start/stop、上下文管理器
- ProgressBar: 初始化、update/increment、percentage、elapsed/eta、render、finish、上下文管理器
- 禁用模式: 非 TTY 自动静默
"""

import sys
import time

import pytest

from src.cli.progress import Spinner, ProgressBar


# =============================================================================
# Spinner 初始化测试
# =============================================================================

class TestSpinnerInit:
    """Spinner 初始化测试。"""

    def test_default_init(self):
        """默认参数。"""
        s = Spinner(disabled=True)
        assert s.message == ""
        assert s.frames == Spinner.FRAMES_DEFAULT
        assert s.interval == 0.1
        assert s.disabled is True

    def test_custom_message(self):
        """自定义消息。"""
        s = Spinner(message="加载中", disabled=True)
        assert s.message == "加载中"

    def test_custom_frames(self):
        """自定义帧序列。"""
        s = Spinner(frames=["a", "b", "c"], disabled=True)
        assert s.frames == ["a", "b", "c"]

    def test_custom_interval(self):
        """自定义间隔。"""
        s = Spinner(interval=0.5, disabled=True)
        assert s.interval == 0.5

    def test_all_frame_presets(self):
        """所有预设帧。"""
        assert len(Spinner.FRAMES_DEFAULT) == 4
        assert len(Spinner.FRAMES_DOTS) == 4
        assert len(Spinner.FRAMES_SIMPLE) == 4
        assert len(Spinner.FRAMES_BOUNCE) == 10
        assert len(Spinner.FRAMES_HOURGLASS) == 8

    def test_dots_frames(self):
        """DOTS 帧序列。"""
        s = Spinner(frames=Spinner.FRAMES_DOTS, disabled=True)
        assert s.frames[0] == ""
        assert s.frames[-1] == "..."

    def test_simple_frames(self):
        """SIMPLE 帧序列。"""
        s = Spinner(frames=Spinner.FRAMES_SIMPLE, disabled=True)
        assert s.frames == ["|", "/", "-", "\\"]


# =============================================================================
# Spinner 方法测试
# =============================================================================

class TestSpinnerMethods:
    """Spinner 方法测试。"""

    def test_get_frame(self):
        """_get_frame 循环返回帧。"""
        s = Spinner(frames=["a", "b", "c"], disabled=True)
        s._frame_index = 0
        assert s._get_frame() == "a"
        s._frame_index = 3
        assert s._get_frame() == "a"  # 3 % 3 = 0

    def test_render_disabled(self):
        """禁用时渲染返回空。"""
        s = Spinner(message="test", disabled=True)
        assert s._render() == ""

    def test_render_with_message(self, capsys):
        """启用时渲染包含消息和帧。"""
        s = Spinner(message="loading", frames=["*"], disabled=False)
        output = s._render()
        assert "loading" in output
        assert "*" in output

    def test_tick_advances_frame(self):
        """tick 前进帧索引。"""
        s = Spinner(frames=["a", "b"], disabled=True)
        s._frame_index = 0
        s.tick()
        assert s._frame_index == 1
        s.tick()
        assert s._frame_index == 2

    def test_update_message(self):
        """update_message 更新消息。"""
        s = Spinner(message="old", disabled=True)
        s.update_message("new")
        assert s.message == "new"

    def test_start_sets_running(self):
        """start 设置 running=True。"""
        s = Spinner(disabled=True)
        s.start()
        assert s._running is True
        assert s._frame_index == 0

    def test_start_with_message(self):
        """start 可传入新消息。"""
        s = Spinner(disabled=True)
        s.start("new msg")
        assert s.message == "new msg"

    def test_stop_sets_not_running(self):
        """stop 设置 running=False。"""
        s = Spinner(disabled=True)
        s.start()
        s.stop()
        assert s._running is False

    def test_finish_calls_stop(self, capsys):
        """finish 显示成功标记。"""
        s = Spinner(message="done", disabled=True)
        s.start()
        s.finish()
        captured = capsys.readouterr()
        assert "done" in captured.out

    def test_fail_calls_stop(self, capsys):
        """fail 显示失败标记。"""
        s = Spinner(message="error", disabled=True)
        s.start()
        s.fail()
        captured = capsys.readouterr()
        assert "error" in captured.out

    def test_fail_custom_suffix(self, capsys):
        """fail 自定义后缀。"""
        s = Spinner(message="x", disabled=False)
        s.start()
        s.fail("自定义失败")
        captured = capsys.readouterr()
        assert "自定义失败" in captured.out


# =============================================================================
# Spinner 上下文管理器测试
# =============================================================================

class TestSpinnerContextManager:
    """Spinner 上下文管理器测试。"""

    def test_enter_returns_self(self):
        """__enter__ 返回自身。"""
        s = Spinner(disabled=True)
        with s as ctx:
            assert ctx is s

    def test_context_success(self, capsys):
        """正常退出时 finish。"""
        s = Spinner(message="ok", disabled=True)
        with s:
            pass
        captured = capsys.readouterr()
        assert "ok" in captured.out

    def test_context_exception(self, capsys):
        """异常退出时 fail。"""
        s = Spinner(message="err", disabled=True)
        try:
            with s:
                raise ValueError("test")
        except ValueError:
            pass
        captured = capsys.readouterr()
        assert "err" in captured.out


# =============================================================================
# ProgressBar 初始化测试
# =============================================================================

class TestProgressBarInit:
    """ProgressBar 初始化测试。"""

    def test_default_init(self):
        """默认参数。"""
        b = ProgressBar(disabled=True)
        assert b.prefix == ""
        assert b.total == 100
        assert b.width == 40
        assert b.fill_char == "█"
        assert b.empty_char == "░"
        assert b.current == 0
        assert b.disabled is True

    def test_custom_total(self):
        """自定义总数。"""
        b = ProgressBar(total=50, disabled=True)
        assert b.total == 50

    def test_custom_width(self):
        """自定义宽度。"""
        b = ProgressBar(width=20, disabled=True)
        assert b.width == 20

    def test_custom_prefix(self):
        """自定义前缀。"""
        b = ProgressBar(prefix="下载", disabled=True)
        assert b.prefix == "下载"

    def test_custom_chars(self):
        """自定义填充/空字符。"""
        b = ProgressBar(fill_char="#", empty_char="-", disabled=True)
        assert b.fill_char == "#"
        assert b.empty_char == "-"


# =============================================================================
# ProgressBar 更新测试
# =============================================================================

class TestProgressBarUpdate:
    """ProgressBar 更新测试。"""

    def test_update_sets_current(self):
        """update 设置当前值。"""
        b = ProgressBar(total=100, disabled=True)
        b.update(50)
        assert b.current == 50

    def test_increment(self):
        """increment 增加进度。"""
        b = ProgressBar(total=100, disabled=True)
        b.increment(10)
        assert b.current == 10

    def test_increment_default_amount(self):
        """increment 默认增加 1。"""
        b = ProgressBar(total=100, disabled=True)
        b.increment()
        assert b.current == 1

    def test_increment_caps_at_total(self):
        """increment 不超过总数。"""
        b = ProgressBar(total=100, disabled=True)
        b.increment(150)
        assert b.current == 100

    def test_update_no_cap(self):
        """update 不限制最大值 (由调用者负责)。"""
        b = ProgressBar(total=100, disabled=True)
        b.update(150)
        assert b.current == 150


# =============================================================================
# ProgressBar 属性测试
# =============================================================================

class TestProgressBarProperties:
    """ProgressBar 属性测试。"""

    def test_percentage_zero(self):
        """0 进度百分比。"""
        b = ProgressBar(total=100, disabled=True)
        assert b.percentage == 0.0

    def test_percentage_half(self):
        """50% 进度。"""
        b = ProgressBar(total=100, disabled=True)
        b.update(50)
        assert b.percentage == 50.0

    def test_percentage_full(self):
        """100% 进度。"""
        b = ProgressBar(total=100, disabled=True)
        b.update(100)
        assert b.percentage == 100.0

    def test_percentage_zero_total(self):
        """总数为 0 时返回 0。"""
        b = ProgressBar(total=0, disabled=True)
        assert b.percentage == 0.0

    def test_elapsed_positive(self):
        """elapsed 返回正数。"""
        b = ProgressBar(total=100, disabled=True)
        time.sleep(0.05)
        assert b.elapsed > 0

    def test_eta_zero_current(self):
        """进度为 0 时 eta 为 0。"""
        b = ProgressBar(total=100, disabled=True)
        assert b.eta == 0.0

    def test_eta_zero_total(self):
        """总数为 0 时 eta 为 0。"""
        b = ProgressBar(total=0, disabled=True)
        assert b.eta == 0.0

    def test_eta_complete(self):
        """100% 时 eta 为 0。"""
        b = ProgressBar(total=100, disabled=True)
        b.update(100)
        assert b.eta == 0.0

    def test_eta_positive(self):
        """有进度时 eta 为正数。"""
        b = ProgressBar(total=100, disabled=True)
        b._start_time = time.time() - 10
        b.update(50)
        assert b.eta > 0


# =============================================================================
# ProgressBar 格式化测试
# =============================================================================

class TestProgressBarFormat:
    """ProgressBar 格式化测试。"""

    def test_format_time_ms(self):
        """毫秒格式。"""
        b = ProgressBar(disabled=True)
        assert "ms" in b._format_time(0.5)

    def test_format_time_seconds(self):
        """秒格式。"""
        b = ProgressBar(disabled=True)
        assert "s" in b._format_time(30)

    def test_format_time_minutes(self):
        """分钟格式。"""
        b = ProgressBar(disabled=True)
        result = b._format_time(90)
        assert "m" in result and "s" in result

    def test_format_time_hours(self):
        """小时格式。"""
        b = ProgressBar(disabled=True)
        result = b._format_time(3700)
        assert "h" in result


# =============================================================================
# ProgressBar 完成测试
# =============================================================================

class TestProgressBarFinish:
    """ProgressBar finish 测试。"""

    def test_finish_sets_total(self):
        """finish 设置当前值为总数。"""
        b = ProgressBar(total=100, disabled=True)
        b.update(50)
        b.finish()
        assert b.current == 100

    def test_finish_with_prefix(self, capsys):
        """禁用模式下 finish 输出前缀。"""
        b = ProgressBar(prefix="下载", total=100, disabled=True)
        b.finish()
        captured = capsys.readouterr()
        assert "下载" in captured.out
        assert "完成" in captured.out


# =============================================================================
# ProgressBar 上下文管理器测试
# =============================================================================

class TestProgressBarContextManager:
    """ProgressBar 上下文管理器测试。"""

    def test_enter_returns_self(self):
        """__enter__ 返回自身。"""
        b = ProgressBar(disabled=True)
        with b as ctx:
            assert ctx is b

    def test_context_finishes(self):
        """退出时自动 finish。"""
        b = ProgressBar(total=100, disabled=True)
        with b:
            b.update(50)
        assert b.current == 100


# =============================================================================
# ProgressBar render 测试
# =============================================================================

class TestProgressBarRender:
    """ProgressBar render 测试。"""

    def test_render_disabled_no_output(self, capsys):
        """禁用时不输出。"""
        b = ProgressBar(total=100, disabled=True)
        b.update(50)
        captured = capsys.readouterr()
        assert captured.out == ""

    def test_render_enabled(self, capsys):
        """启用时输出包含进度条元素。"""
        b = ProgressBar(prefix="test", total=100, width=10, disabled=False)
        b.update(50)
        captured = capsys.readouterr()
        assert "test" in captured.out
        assert "%" in captured.out
