"""Elution REPL 增强版测试 — REPL Enhanced Tests.

测试覆盖:
- handle_command: 所有内置命令 (增强/非增强模式)
- interactive_repl: 欢迎横幅、输入循环、内置命令处理
- non_interactive_stream / non_interactive_run
- 增强模块集成
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.repl import handle_command, interactive_repl


# =============================================================================
# Mock AgentLoop
# =============================================================================

class MockMemory:
    def get_snapshot(self):
        return {"user": "name: test", "memory": "fact: x"}


class MockAgentLoop:
    def __init__(self):
        self.messages_count = 0
        self.memory = MockMemory()
        self.context_length = 128000
        self.llm = MagicMock()
        self.llm.model_name = "qwen3.6-27b"

    def reset(self):
        self.messages_count = 0

    def get_stats(self):
        return {
            "messages": self.messages_count,
            "estimated_tokens": 100,
            "context_length": 100,
            "usage_pct": 10.0,
            "compression_count": 0,
            "should_compress": False,
        }


# =============================================================================
# handle_command 测试
# =============================================================================

class TestHandleCommand:
    """handle_command 测试。"""

    def setup_method(self):
        self.agent = MockAgentLoop()

    def test_exit_returns_none(self):
        """/exit 返回 None。"""
        assert handle_command("/exit", self.agent) is None

    def test_exit_lowercase(self):
        """exit 返回 None。"""
        assert handle_command("exit", self.agent) is None

    def test_quit(self):
        """quit 返回 None。"""
        assert handle_command("quit", self.agent) is None

    def test_reset(self):
        """/reset 重置并返回消息。"""
        self.agent.messages_count = 5
        result = handle_command("/reset", self.agent)
        assert result is not None
        assert "重置" in result
        assert self.agent.messages_count == 0

    def test_reset_with_formatter(self):
        """/reset + formatter 返回格式化消息。"""
        from src.cli.formatter import OutputFormatter
        f = OutputFormatter(use_color=False)
        self.agent.messages_count = 5
        result = handle_command("/reset", self.agent, formatter=f)
        assert "重置" in result
        assert self.agent.messages_count == 0

    def test_stats(self):
        """/stats 返回统计信息。"""
        result = handle_command("/stats", self.agent)
        assert result is not None
        assert "100" in result

    def test_stats_with_formatter(self):
        """/stats + formatter。"""
        from src.cli.formatter import OutputFormatter
        f = OutputFormatter(use_color=False)
        result = handle_command("/stats", self.agent, formatter=f)
        assert result is not None

    def test_memory(self):
        """/memory 返回记忆快照。"""
        result = handle_command("/memory", self.agent)
        assert result is not None
        assert "记忆" in result or "name" in result

    def test_memory_empty(self):
        """/memory 空记忆。"""
        agent = MockAgentLoop()
        agent.memory = MagicMock()
        agent.memory.get_snapshot.return_value = {}
        result = handle_command("/memory", agent)
        assert result is not None
        assert "没有" in result or "空" in result or "没有" in str(result)

    def test_help(self):
        """/help 返回帮助。"""
        result = handle_command("/help", self.agent)
        assert result is not None
        assert "/exit" in result
        assert "/reset" in result
        assert "/stats" in result

    def test_help_with_formatter(self):
        """/help + formatter。"""
        from src.cli.formatter import OutputFormatter
        f = OutputFormatter(use_color=False)
        result = handle_command("/help", self.agent, formatter=f)
        assert result is not None
        assert "/exit" in result

    def test_unknown_command(self):
        """未知命令返回提示信息。"""
        result = handle_command("/unknown", self.agent)
        assert result is not None
        assert "未知" in result

    def test_non_command(self):
        """非命令字符串返回 None。"""
        result = handle_command("hello world", self.agent)
        assert result is None


# =============================================================================
# interactive_repl 测试
# =============================================================================

class TestInteractiveRepl:
    """interactive_repl 测试。"""

    def test_welcome_banner(self, capsys):
        """欢迎横幅输出。"""
        agent = MockAgentLoop()
        with patch("builtins.input", side_effect=["/exit"]):
            asyncio.run(interactive_repl(agent))
        captured = capsys.readouterr()
        assert "Elution" in captured.out

    def test_welcome_enhanced(self, capsys):
        """增强版欢迎横幅。"""
        agent = MockAgentLoop()
        with patch("builtins.input", side_effect=["/exit"]):
            asyncio.run(interactive_repl(agent, enhanced=True))
        captured = capsys.readouterr()
        assert "Elution" in captured.out
        assert "增强" in captured.out

    def test_stream_banner(self, capsys):
        """流式模式横幅。"""
        agent = MockAgentLoop()
        with patch("builtins.input", side_effect=["/exit"]):
            asyncio.run(interactive_repl(agent, stream=True))
        captured = capsys.readouterr()
        assert "流式" in captured.out

    def test_exit_message(self, capsys):
        """/exit 输出再见消息。"""
        agent = MockAgentLoop()
        with patch("builtins.input", side_effect=["/exit"]):
            asyncio.run(interactive_repl(agent))
        captured = capsys.readouterr()
        assert "再见" in captured.out

    def test_reset_command(self, capsys):
        """/reset 命令输出。"""
        agent = MockAgentLoop()
        agent.messages_count = 3
        with patch("builtins.input", side_effect=["/reset", "/exit"]):
            asyncio.run(interactive_repl(agent))
        captured = capsys.readouterr()
        assert "重置" in captured.out

    def test_help_command(self, capsys):
        """/help 命令输出。"""
        agent = MockAgentLoop()
        with patch("builtins.input", side_effect=["/help", "/exit"]):
            asyncio.run(interactive_repl(agent))
        captured = capsys.readouterr()
        assert "/exit" in captured.out

    def test_empty_input_skipped(self, capsys):
        """空输入被跳过。"""
        agent = MockAgentLoop()
        with patch("builtins.input", side_effect=["", "/exit"]):
            asyncio.run(interactive_repl(agent))
        captured = capsys.readouterr()
        assert "Elution" in captured.out

    def test_eof_exit(self, capsys):
        """EOF 退出。"""
        agent = MockAgentLoop()
        with patch("builtins.input", side_effect=[EOFError]):
            asyncio.run(interactive_repl(agent))
        captured = capsys.readouterr()
        assert "再见" in captured.out

    def test_ctrl_c_exit(self, capsys):
        """Ctrl+C 退出。"""
        agent = MockAgentLoop()
        with patch("builtins.input", side_effect=[KeyboardInterrupt]):
            asyncio.run(interactive_repl(agent))
        captured = capsys.readouterr()
        assert "再见" in captured.out


# =============================================================================
# 增强模式测试
# =============================================================================

class TestEnhancedMode:
    """增强模式测试。"""

    def test_enhanced_imports(self):
        """增强模块可导入。"""
        from src.cli.ansi_color import AnsiColor
        from src.cli.completer import CLICompleter
        from src.cli.history import CLIHistory
        from src.cli.progress import Spinner
        from src.cli.formatter import OutputFormatter
        AnsiColor(disabled=True)
        CLICompleter()
        CLIHistory("/dev/null/.elution_history.json")
        Spinner(disabled=True)
        OutputFormatter(use_color=False)

    def test_enhanced_prompt_color(self, capsys):
        """增强模式下输出包含 Elution。"""
        agent = MockAgentLoop()
        with patch("builtins.input", side_effect=["/exit"]):
            asyncio.run(interactive_repl(agent, enhanced=True))
        captured = capsys.readouterr()
        assert "Elution" in captured.out
        assert "增强" in captured.out

    def test_enhanced_exit_message(self, capsys):
        """增强模式下再见消息。"""
        agent = MockAgentLoop()
        with patch("builtins.input", side_effect=["/exit"]):
            asyncio.run(interactive_repl(agent, enhanced=True))
        captured = capsys.readouterr()
        assert "再见" in captured.out


# =============================================================================
# 非交互模式测试
# =============================================================================

class TestNonInteractive:
    """非交互模式测试。"""

    def test_non_interactive_run(self, capsys):
        """non_interactive_run 输出。"""
        agent = MockAgentLoop()
        agent.run = AsyncMock(return_value="response text")
        from src.repl import non_interactive_run
        non_interactive_run(agent, "test prompt")
        captured = capsys.readouterr()
        assert "test prompt" in captured.out
        assert "response text" in captured.out

    def test_non_interactive_run_enhanced(self, capsys):
        """non_interactive_run 增强模式。"""
        agent = MockAgentLoop()
        agent.run = AsyncMock(return_value="response text")
        from src.repl import non_interactive_run
        non_interactive_run(agent, "test prompt", enhanced=True)
        captured = capsys.readouterr()
        assert "test prompt" in captured.out

    def test_non_interactive_stream(self, capsys):
        """non_interactive_stream 输出。"""
        agent = MockAgentLoop()
        async def mock_stream(msg):
            yield "chunk1"
            yield "chunk2"
        agent.run_stream = mock_stream
        from src.repl import non_interactive_stream
        asyncio.run(non_interactive_stream(agent, "test prompt"))
        captured = capsys.readouterr()
        assert "test prompt" in captured.out
        assert "chunk1" in captured.out

    def test_non_interactive_stream_enhanced(self, capsys):
        """non_interactive_stream 增强模式。"""
        agent = MockAgentLoop()
        async def mock_stream(msg):
            yield "hello"
        agent.run_stream = mock_stream
        from src.repl import non_interactive_stream
        asyncio.run(non_interactive_stream(agent, "test", enhanced=True))
        captured = capsys.readouterr()
        assert "test" in captured.out
        assert "hello" in captured.out


# =============================================================================
# 导入测试
# =============================================================================

class TestReplImports:
    """REPL 导入测试。"""

    def test_import_repl(self):
        """导入 repl 模块。"""
        from src import repl
        assert hasattr(repl, "interactive_repl")
        assert hasattr(repl, "handle_command")
        assert hasattr(repl, "non_interactive_run")
        assert hasattr(repl, "non_interactive_stream")

    def test_import_functions(self):
        """导入具体函数。"""
        from src.repl import interactive_repl, handle_command
        assert callable(interactive_repl)
        assert callable(handle_command)
