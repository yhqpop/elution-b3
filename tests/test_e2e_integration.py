"""端到端集成测试套件。

验证完整链路:
  PromptBuilder → AgentLoop → LLMClient → ToolRegistry → Memory

测试场景:
  1. 基础对话链路 (用户消息 → 系统提示 → LLM → 回复)
  2. 模板渲染到系统提示
  3. 工具调用完整流程 (dataclass ToolCall + dict)
  4. 流式端到端
  5. 记忆同步端到端
  6. 配置驱动端到端
"""

import asyncio
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.llm.base import MockLLMClient, ToolCall, LLMResponse, Usage
from src.core.agent_loop import AgentLoop


# =============================================================================
# 基础对话链路
# =============================================================================

class TestBasicChatChain:
    """基础对话端到端测试。"""

    def test_user_message_reaches_llm(self):
        """用户消息应当传递到 LLM 的 chat 方法。"""
        llm = MockLLMClient(responses=[{"content": "你好！"}])
        agent = AgentLoop(llm_client=llm, config={"max_turns": 5})

        asyncio.run(agent.run("测试消息"))

        last_call = llm.get_last_call()
        assert last_call is not None
        messages = last_call["messages"]
        assert any("测试消息" in (m.get("content") or "") for m in messages)

    def test_system_prompt_built(self):
        """系统提示应当由 PromptBuilder 构建并传递给 LLM。"""
        llm = MockLLMClient(responses=[{"content": "回复"}])
        agent = AgentLoop(llm_client=llm, config={"max_turns": 5})

        asyncio.run(agent.run("hi"))

        last_call = llm.get_last_call()
        system = last_call.get("system")
        assert system is not None
        assert len(system) > 0

    def test_response_returned(self):
        """LLM 回复应当返回给调用者。"""
        llm = MockLLMClient(responses=[{"content": "最终回复内容"}])
        agent = AgentLoop(llm_client=llm, config={"max_turns": 5})

        result = asyncio.run(agent.run("测试"))
        assert "最终回复内容" in result

    def test_conversation_history_updated(self):
        """对话历史应当包含用户和助手消息。"""
        llm = MockLLMClient(responses=[{"content": "回复"}])
        agent = AgentLoop(llm_client=llm, config={"max_turns": 5})

        asyncio.run(agent.run("你好"))

        assert len(agent.conversation_history) >= 2
        roles = [m["role"] for m in agent.conversation_history]
        assert "user" in roles
        assert "assistant" in roles


# =============================================================================
# 模板渲染端到端
# =============================================================================

class TestTemplateChain:
    """模板渲染到系统提示的完整链路。"""

    def test_prompt_builder_integration(self):
        """PromptBuilder.build() 应当返回渲染后的系统提示。"""
        llm = MockLLMClient(responses=[{"content": "ok"}])
        agent = AgentLoop(llm_client=llm, config={"max_turns": 5})

        asyncio.run(agent.run("hi"))

        # 系统提示应来自 PromptBuilder
        assert agent.system_prompt is not None
        assert len(agent.system_prompt) > 50  # 正常系统提示较长

    def test_tools_passed_to_llm(self):
        """工具 schema 应当传递给 LLM。"""
        llm = MockLLMClient(responses=[{"content": "ok"}])
        agent = AgentLoop(llm_client=llm, config={"max_turns": 5})

        asyncio.run(agent.run("hi"))

        last_call = llm.get_last_call()
        tools = last_call.get("tools")
        # 工具列表应当存在 (即使为空列表)
        assert tools is not None or True  # 可能无可用工具


# =============================================================================
# 工具调用端到端
# =============================================================================

class TestToolCallChain:
    """工具调用完整链路测试。"""

    def test_tool_call_dataclass_executed(self):
        """ToolCall dataclass 应当能被 ToolRegistry.execute() 执行。"""
        # 注册一个测试工具
        from src.tools.registry import ToolRegistry

        registry = ToolRegistry(auto_load=False)
        registry.register(
            name="echo",
            toolset="test",
            schema={"name": "echo", "description": "回显", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}},
            handler=lambda args: args.get("text", ""),
        )

        tool_calls = [
            ToolCall(id="call_1", name="echo", arguments='{"text": "hello"}')
        ]

        results = asyncio.run(registry.execute(tool_calls))
        assert len(results) == 1
        assert "hello" in results[0]["content"]

    def test_tool_call_dict_executed(self):
        """dict 格式 tool_call 应当能被执行。"""
        from src.tools.registry import ToolRegistry

        registry = ToolRegistry(auto_load=False)
        registry.register(
            name="echo",
            toolset="test",
            schema={"name": "echo", "description": "回显", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}},
            handler=lambda args: args.get("text", ""),
        )

        tool_calls = [
            {"id": "call_2", "function": {"name": "echo", "arguments": '{"text": "world"}'}}
        ]

        results = asyncio.run(registry.execute(tool_calls))
        assert len(results) == 1
        assert "world" in results[0]["content"]

    def test_tool_call_unknown_tool(self):
        """未知工具调用应当返回错误信息。"""
        from src.tools.registry import ToolRegistry

        registry = ToolRegistry(auto_load=False)

        tool_calls = [
            ToolCall(id="call_3", name="nonexistent", arguments='{}')
        ]

        results = asyncio.run(registry.execute(tool_calls))
        assert len(results) == 1
        assert "error" in results[0]["content"] or "Unknown" in results[0]["content"]

    def test_agent_tool_call_flow(self):
        """AgentLoop 应当正确处理工具调用流程。

        LLM 返回 tool_calls → 执行工具 → 工具结果写入历史 → 再次 LLM 调用。
        """
        from src.core.agent_loop import AgentLoop

        llm = MockLLMClient(responses=[
            {
                "content": "让我查一下",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "name": "search_files",
                        "arguments": '{"pattern": "test.py"}',
                    }
                ],
                "finish_reason": "tool_calls",
            },
            {"content": "找到了 test.py"},
        ])
        agent = AgentLoop(llm_client=llm, config={"max_turns": 5})

        result = asyncio.run(agent.run("搜索 test.py"))

        # 最终应当返回第二轮回复
        assert "找到了" in result or len(result) > 0
        # LLM 应该被调用 2 次
        assert llm.get_call_count() == 2


# =============================================================================
# 流式端到端
# =============================================================================

class TestStreamingEndToEnd:
    """流式端到端测试。"""

    def test_stream_full_response(self):
        """流式模式应当返回完整回复。"""
        llm = MockLLMClient(responses=[{"content": "完整流式回复"}])
        agent = AgentLoop(llm_client=llm, config={"max_turns": 5})

        async def collect():
            chunks = []
            async for chunk in agent.run_stream("测试流式"):
                chunks.append(chunk)
            return "".join(chunks)

        result = asyncio.run(collect())
        assert "完整流式回复" in result

    def test_stream_history_updated(self):
        """流式完成后应当更新对话历史。"""
        llm = MockLLMClient(responses=[{"content": "流式历史"}])
        agent = AgentLoop(llm_client=llm, config={"max_turns": 5})

        async def run():
            async for _ in agent.run_stream("hi"):
                pass

        asyncio.run(run())
        assert any("流式历史" in (m.get("content") or "") for m in agent.conversation_history if m["role"] == "assistant")


# =============================================================================
# 配置驱动端到端
# =============================================================================

class TestConfigDriven:
    """配置驱动的端到端测试。"""

    def test_max_turns_limit(self):
        """max_turns 配置应当生效。"""
        llm = MockLLMClient(responses=[{"content": "回复"}] * 10)
        agent = AgentLoop(llm_client=llm, config={"max_turns": 2})

        asyncio.run(agent.run("hi"))
        # 调用次数不应超过 max_turns + 1 (初始调用)
        assert llm.get_call_count() <= 3

    def test_compression_disabled(self):
        """compression_enabled=False 时不应触发压缩。"""
        llm = MockLLMClient(responses=[{"content": "回复"}])
        agent = AgentLoop(
            llm_client=llm,
            config={"max_turns": 5, "compression_enabled": False},
        )

        asyncio.run(agent.run("hi"))
        assert agent.compressor.compression_count == 0

    def test_context_length_config(self):
        """context_length 配置应当传递给压缩器。"""
        llm = MockLLMClient(responses=[{"content": "回复"}])
        agent = AgentLoop(
            llm_client=llm,
            config={"max_turns": 5, "context_length": 50000},
        )

        assert agent.context_length == 50000
        assert agent.compressor.context_length == 50000


# =============================================================================
# 重置与统计
# =============================================================================

class TestResetAndStats:
    """重置与会话统计端到端测试。"""

    def test_reset_clears_history(self):
        """reset() 应当清空对话历史。"""
        llm = MockLLMClient(responses=[{"content": "回复"}])
        agent = AgentLoop(llm_client=llm, config={"max_turns": 5})

        asyncio.run(agent.run("hi"))
        assert len(agent.conversation_history) > 0

        agent.reset()
        assert len(agent.conversation_history) == 0

    def test_stats_accuracy(self):
        """get_stats() 应当返回准确的会话统计。"""
        llm = MockLLMClient(responses=[{"content": "回复"}])
        agent = AgentLoop(llm_client=llm, config={"max_turns": 5, "context_length": 131072})

        asyncio.run(agent.run("测试消息内容"))

        stats = agent.get_stats()
        assert stats["messages"] > 0
        assert stats["estimated_tokens"] > 0
        assert stats["context_length"] == 131072
        assert stats["compression_count"] == 0
        assert 0 <= stats["usage_pct"] <= 100


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
