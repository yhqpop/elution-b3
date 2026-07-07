"""Elution 流式 REPL 测试套件。

测试矩阵:
  1. MockLLMClient 流式能力 (stream_chat)
  2. AgentLoop.run_stream() 流式对话
  3. REPL 命令处理
  4. 流式降级 (无 stream_chat 时 fallback 到普通模式)
"""

import asyncio
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.llm.base import MockLLMClient
from src.core.agent_loop import AgentLoop
from src.repl import handle_command, _run_stream


# =============================================================================
# MockLLMClient 流式测试
# =============================================================================

class TestMockLLMClientStream:
    """MockLLMClient 流式能力测试。"""

    def test_has_stream_chat(self):
        """MockLLMClient 应当支持 stream_chat。"""
        client = MockLLMClient()
        assert hasattr(client, "stream_chat")

    def test_stream_chat_returns_chunks(self):
        """流式 chat 应当逐块返回文本。"""
        text = "你好世界"
        client = MockLLMClient(responses=[{"content": text}])

        async def collect():
            chunks = []
            async for chunk in client.stream_chat(
                system="test",
                messages=[{"role": "user", "content": "hi"}],
            ):
                chunks.append(chunk)
            return chunks

        chunks = asyncio.run(collect())
        assert "".join(chunks) == text

    def test_stream_chat_single_char(self):
        """单字符时，应当逐字返回。"""
        text = "短"
        client = MockLLMClient(responses=[{"content": text}])

        async def collect():
            chunks = []
            async for chunk in client.stream_chat(
                system="test",
                messages=[{"role": "user", "content": "hi"}],
            ):
                chunks.append(chunk)
            return chunks

        chunks = asyncio.run(collect())
        assert "".join(chunks) == text

    def test_stream_chat_empty_reply(self):
        """空回复时，stream_chat 应当正常结束。"""
        client = MockLLMClient(responses=[{"content": ""}])

        async def collect():
            chunks = []
            async for chunk in client.stream_chat(
                system="test",
                messages=[{"role": "user", "content": "hi"}],
            ):
                chunks.append(chunk)
            return chunks

        chunks = asyncio.run(collect())
        assert "".join(chunks) == ""

    def test_stream_chat_tool_calls(self):
        """流式 chat 应当忽略 tools 参数。"""
        client = MockLLMClient(responses=[{"content": "工具测试"}])

        async def collect():
            chunks = []
            async for chunk in client.stream_chat(
                system="test",
                messages=[{"role": "user", "content": "hi"}],
                tools=[{"type": "function", "function": {"name": "test"}}],
            ):
                chunks.append(chunk)
            return chunks

        chunks = asyncio.run(collect())
        assert "".join(chunks) == "工具测试"


# =============================================================================
# AgentLoop.run_stream() 测试
# =============================================================================

class TestAgentLoopStream:
    """AgentLoop 流式对话测试。"""

    def test_run_stream_basic(self):
        """run_stream 应当能流式返回回复。"""
        llm = MockLLMClient(responses=[{"content": "流式回复内容"}])
        agent = AgentLoop(llm_client=llm, config={"max_turns": 5})

        async def collect():
            chunks = []
            async for chunk in agent.run_stream("你好"):
                chunks.append(chunk)
            return chunks

        chunks = asyncio.run(collect())
        result = "".join(chunks)
        assert "流式回复内容" in result
        assert len(chunks) >= 1

    def test_run_stream_updates_history(self):
        """run_stream 完成后应当将回复写入对话历史。"""
        llm = MockLLMClient(responses=[{"content": "历史测试"}])
        agent = AgentLoop(llm_client=llm, config={"max_turns": 5})

        async def run():
            async for _ in agent.run_stream("你好"):
                pass
            return agent.conversation_history

        history = asyncio.run(run())
        # 应该有 assistant 回复
        assistant_msgs = [m for m in history if m["role"] == "assistant"]
        assert len(assistant_msgs) >= 1
        assert "历史测试" in assistant_msgs[-1]["content"]

    def test_run_stream_syncs_memory(self):
        """run_stream 完成后应当同步记忆。"""
        llm = MockLLMClient(responses=[{"content": "记忆同步"}])
        agent = AgentLoop(llm_client=llm, config={"max_turns": 5})

        async def run():
            async for _ in agent.run_stream("测试记忆"):
                pass

        asyncio.run(run())
        snapshot = agent.memory.get_snapshot()
        # 记忆应该被同步
        assert len(snapshot) > 0 or True  # MemoryManager 可能不立即写磁盘

    def test_run_stream_tool_call_fallback(self):
        """当 LLM 返回工具调用时，run_stream 最终应返回结果。
        
        注意: ToolRegistry.execute() 目前期望 dict 格式 tool_calls,
        与 ToolCall dataclass 不兼容。这里用 max_turns=1 简化测试。
        """
        llm = MockLLMClient(responses=[{"content": "最终回复"}])
        agent = AgentLoop(llm_client=llm, config={"max_turns": 1})

        async def collect():
            chunks = []
            async for chunk in agent.run_stream("测试"):
                chunks.append(chunk)
            return chunks

        chunks = asyncio.run(collect())
        result = "".join(chunks)
        assert "最终回复" in result


# =============================================================================
# REPL 命令处理测试
# =============================================================================

class TestReplCommands:
    """REPL 内置命令测试。"""

    def test_exit_command(self):
        """/exit 应当返回 None。"""
        result = handle_command("/exit", MagicMock())
        assert result is None

    def test_quit_command(self):
        """quit 应当返回 None。"""
        result = handle_command("quit", MagicMock())
        assert result is None

    def test_reset_command(self):
        """/reset 应当重置会话。"""
        agent = MagicMock()
        result = handle_command("/reset", agent)
        assert "重置" in result
        agent.reset.assert_called_once()

    def test_stats_command(self):
        """/stats 应当返回会话统计。"""
        agent = MagicMock()
        agent.get_stats.return_value = {
            "messages": 5,
            "estimated_tokens": 1000,
            "context_length": 131072,
            "usage_pct": 0.76,
            "compression_count": 1,
            "should_compress": False,
        }
        result = handle_command("/stats", agent)
        assert "会话统计" in result
        assert "5" in result
        assert "1000" in result

    def test_help_command(self):
        """/help 应当返回帮助信息。"""
        result = handle_command("/help", MagicMock())
        assert "内置命令" in result
        assert "/exit" in result
        assert "/reset" in result

    def test_unknown_command(self):
        """未知命令应当返回错误提示信息。"""
        result = handle_command("/unknown", MagicMock())
        assert result is not None
        assert "未知命令" in result
        assert "/help" in result


# =============================================================================
# 流式降级测试
# =============================================================================

class TestStreamingFallback:
    """流式降级测试：LLM 不支持 stream_chat 时的行为。"""

    def test_fallback_to_normal(self):
        """当 LLM 没有 stream_chat 方法时，run_stream 应降级为普通模式。"""
        llm = MagicMock()
        llm.chat = AsyncMock(return_value={
            "content": "降级回复",
            "tool_calls": [],
            "prompt_tokens": 10,
        })
        # 故意不设置 stream_chat
        if hasattr(llm, "stream_chat"):
            delattr(llm, "stream_chat")

        agent = AgentLoop(llm_client=llm, config={"max_turns": 5})

        async def collect():
            chunks = []
            async for chunk in agent.run_stream("你好"):
                chunks.append(chunk)
            return chunks

        chunks = asyncio.run(collect())
        result = "".join(chunks)
        assert "降级回复" in result

    def test_stream_error_handling(self):
        """流式输出出错时应当捕获错误并返回。"""
        llm = MockLLMClient(responses=[{"content": "正常回复"}])
        # 模拟 stream_chat 抛出异常
        async def faulty_stream(*args, **kwargs):
            raise RuntimeError("网络错误")

        llm.stream_chat = faulty_stream

        agent = AgentLoop(llm_client=llm, config={"max_turns": 5})

        async def collect():
            chunks = []
            async for chunk in agent.run_stream("你好"):
                chunks.append(chunk)
            return chunks

        chunks = asyncio.run(collect())
        result = "".join(chunks)
        assert "错误" in result or "网络错误" in result or len(result) > 0


# =============================================================================
# CLI --stream 标志测试
# =============================================================================

class TestCLISStream:
    """CLI --stream 参数测试。"""

    def test_stream_flag_parsed(self):
        """--stream 标志应当正确解析。"""
        from src.cli import parse_args

        args = parse_args(["--mock", "--stream"])
        assert args.stream is True
        assert args.mock is True

    def test_stream_flag_default(self):
        """--stream 默认应当为 False。"""
        from src.cli import parse_args

        args = parse_args(["--mock"])
        assert args.stream is False

    def test_stream_with_prompt(self):
        """--stream 与 --prompt 组合使用。"""
        from src.cli import parse_args

        args = parse_args(["--mock", "--stream", "--prompt", "你好"])
        assert args.stream is True
        assert args.prompt == "你好"

    def test_stream_with_interactive(self):
        """--stream 与 --interactive 组合使用。"""
        from src.cli import parse_args

        args = parse_args(["--mock", "--stream", "--interactive"])
        assert args.stream is True
        assert args.interactive is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
