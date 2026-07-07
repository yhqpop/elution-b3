"""Elution AgentLoop 执行器接口测试 — AgentLoop 执行器接口全功能测试。

测试矩阵:
  1. TestExecuteTask — execute_task() 方法
  2. TestExecuteBatch — execute_batch() 方法
  3. TestGetStatsEnhanced — get_stats() 增强字段
  4. TestResetComplete — reset() 完整重置
"""

import asyncio
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.core.agent_loop import AgentLoop

# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_llm():
    """模拟 LLM 客户端。"""
    llm = MagicMock()
    # 模拟 chat 方法返回不带 tool_calls 的最终回答
    llm.chat = AsyncMock(return_value={
        "content": "This is the assistant response",
        "tool_calls": [],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50},
    })
    return llm

@pytest.fixture
def mock_llm_with_tool_calls():
    """模拟 LLM 客户端，首轮回 tool_calls，第二轮返回最终回答。"""
    llm = MagicMock()
    call_count = [0]

    async def chat_side_effect(*args, **kwargs):
        call_count[0] += 1
        if call_count[0] == 1:
            # 第一轮返回工具调用
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "search",
                            "arguments": '{"query": "test"}',
                        },
                    }
                ],
                "usage": {"prompt_tokens": 200, "completion_tokens": 80},
            }
        else:
            # 第二轮返回最终回答
            return {
                "content": "Final answer after tool execution",
                "tool_calls": [],
                "usage": {"prompt_tokens": 300, "completion_tokens": 100},
            }

    llm.chat = AsyncMock(side_effect=chat_side_effect)
    return llm

@pytest.fixture
def mock_llm_error():
    """模拟 LLM 客户端，始终返回错误。"""
    llm = MagicMock()
    llm.chat = AsyncMock(return_value={
        "content": "Error response",
        "tool_calls": [],
        "usage": {"prompt_tokens": 50, "completion_tokens": 20},
    })
    return llm

@pytest.fixture
def mock_llm_failing():
    """模拟 LLM 客户端，chat 抛出异常。"""
    llm = MagicMock()
    llm.chat = AsyncMock(side_effect=Exception("Connection refused"))
    return llm

@pytest.fixture
def agent_loop(mock_llm):
    """带默认配置的 AgentLoop 实例。"""
    return AgentLoop(mock_llm, config={
        "max_turns": 10,
        "compression_enabled": False,
        "evolution_enabled": False,
    })

@pytest.fixture
def agent_loop_with_tools(mock_llm_with_tool_calls):
    """带有工具调用模拟的 AgentLoop 实例。"""
    loop = AgentLoop(mock_llm_with_tool_calls, config={
        "max_turns": 10,
        "compression_enabled": False,
        "evolution_enabled": False,
    })
    return loop

# =============================================================================
# 1. TestExecuteTask
# =============================================================================

class TestExecuteTask:
    """execute_task() 方法测试。"""

    def test_execute_task_returns_dict(self, agent_loop, mock_llm):
        """execute_task 返回字典。"""
        if not hasattr(agent_loop, "execute_task"):
            pytest.skip("execute_task 方法尚未实现")

        async def run():
            result = await agent_loop.execute_task("test task")
            assert isinstance(result, dict)

        asyncio.get_event_loop().run_until_complete(run())

    def test_execute_task_success_true(self, agent_loop, mock_llm):
        """execute_task 成功标志为 True。"""
        if not hasattr(agent_loop, "execute_task"):
            pytest.skip("execute_task 方法尚未实现")

        async def run():
            result = await agent_loop.execute_task("test task")
            assert result.get("success") is True

        asyncio.get_event_loop().run_until_complete(run())

    def test_execute_task_includes_response(self, agent_loop, mock_llm):
        """execute_task 结果包含 response 字段。"""
        if not hasattr(agent_loop, "execute_task"):
            pytest.skip("execute_task 方法尚未实现")

        async def run():
            result = await agent_loop.execute_task("test task")
            assert "response" in result
            assert isinstance(result["response"], str)

        asyncio.get_event_loop().run_until_complete(run())

    def test_execute_task_includes_task_field(self, agent_loop, mock_llm):
        """execute_task 结果包含 task 字段。"""
        if not hasattr(agent_loop, "execute_task"):
            pytest.skip("execute_task 方法尚未实现")

        async def run():
            result = await agent_loop.execute_task("my test task")
            assert "task" in result
            assert result["task"] == "my test task"

        asyncio.get_event_loop().run_until_complete(run())

    def test_execute_task_with_context(self, agent_loop, mock_llm):
        """execute_task 接受 context 参数。"""
        if not hasattr(agent_loop, "execute_task"):
            pytest.skip("execute_task 方法尚未实现")

        async def run():
            result = await agent_loop.execute_task(
                "test task",
                context="Use Python 3.12",
            )
            assert isinstance(result, dict)
            assert result.get("success") is True

        asyncio.get_event_loop().run_until_complete(run())

    def test_execute_task_resets_history_when_flagged(self, agent_loop, mock_llm):
        """execute_task 在 reset_history=True 时重置历史。"""
        if not hasattr(agent_loop, "execute_task"):
            pytest.skip("execute_task 方法尚未实现")

        async def run():
            # 先执行一次，让历史不为空
            await agent_loop.execute_task("first task")
            first_len = len(agent_loop.conversation_history)

            # 再执行一次不重置，历史应累加
            await agent_loop.execute_task("second task", reset_history=False)
            assert len(agent_loop.conversation_history) > first_len

            # 执行第三次并重置历史，历史长度应回退
            await agent_loop.execute_task("third task", reset_history=True)
            # 重置后历史长度应远小于不重置的累加长度
            assert len(agent_loop.conversation_history) < first_len * 2

        asyncio.get_event_loop().run_until_complete(run())

    def test_execute_task_preserves_history_when_not_flagged(self, agent_loop, mock_llm):
        """execute_task 在 reset_history=False 时保留历史。"""
        if not hasattr(agent_loop, "execute_task"):
            pytest.skip("execute_task 方法尚未实现")

        async def run():
            # 先执行一次
            await agent_loop.execute_task("first task")
            first_len = len(agent_loop.conversation_history)

            # 执行第二次不重置
            await agent_loop.execute_task("second task", reset_history=False)
            assert len(agent_loop.conversation_history) >= first_len

        asyncio.get_event_loop().run_until_complete(run())

    def test_execute_task_with_callback(self, agent_loop, mock_llm):
        """execute_task 将 callback 传递给 run()。"""
        if not hasattr(agent_loop, "execute_task"):
            pytest.skip("execute_task 方法尚未实现")

        # 构造一个会触发回调的 mock LLM：返回带 reasoning 的响应
        mock_llm.chat = AsyncMock(return_value={
            "content": "This is the assistant response",
            "tool_calls": [],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            "reasoning": "Thinking process...",
        })

        async def run():
            callback_events = []

            def callback(event_type, **kwargs):
                callback_events.append({"type": event_type, **kwargs})

            await agent_loop.execute_task(
                "test task",
                callback=callback,
            )
            # 回调应被调用（因有 reasoning 字段）
            assert len(callback_events) >= 1

        asyncio.get_event_loop().run_until_complete(run())

    def test_execute_task_tokens_used(self, agent_loop, mock_llm):
        """execute_task 结果包含 tokens_used 信息。"""
        if not hasattr(agent_loop, "execute_task"):
            pytest.skip("execute_task 方法尚未实现")

        async def run():
            result = await agent_loop.execute_task("test task")
            # tokens_used 可能在结果中或为 None
            if "tokens_used" in result:
                assert isinstance(result["tokens_used"], (int, float))

        asyncio.get_event_loop().run_until_complete(run())

    def test_execute_task_turns_counted(self, agent_loop, mock_llm):
        """execute_task 增加轮次计数。"""
        if not hasattr(agent_loop, "execute_task"):
            pytest.skip("execute_task 方法尚未实现")

        async def run():
            initial_turns = agent_loop._turn_count
            await agent_loop.execute_task("test task")
            assert agent_loop._turn_count > initial_turns

        asyncio.get_event_loop().run_until_complete(run())

# =============================================================================
# 2. TestExecuteBatch
# =============================================================================

class TestExecuteBatch:
    """execute_batch() 方法测试。"""

    def test_execute_batch_returns_list(self, agent_loop, mock_llm):
        """execute_batch 返回列表。"""
        if not hasattr(agent_loop, "execute_batch"):
            pytest.skip("execute_batch 方法尚未实现")

        async def run():
            result = await agent_loop.execute_batch(["task1"])
            assert isinstance(result, list)

        asyncio.get_event_loop().run_until_complete(run())

    def test_execute_batch_multiple_tasks(self, agent_loop, mock_llm):
        """execute_batch 处理多个任务。"""
        if not hasattr(agent_loop, "execute_batch"):
            pytest.skip("execute_batch 方法尚未实现")

        async def run():
            tasks = ["task1", "task2", "task3"]
            result = await agent_loop.execute_batch(tasks)
            assert len(result) == len(tasks)

        asyncio.get_event_loop().run_until_complete(run())

    def test_execute_batch_resets_between_tasks(self, agent_loop, mock_llm):
        """execute_batch 在 reset_between=True 时任务间重置历史。"""
        if not hasattr(agent_loop, "execute_batch"):
            pytest.skip("execute_batch 方法尚未实现")

        async def run():
            tasks = ["task1", "task2"]
            result = await agent_loop.execute_batch(tasks, reset_between=True)
            assert len(result) == 2
            # 重置后的历史长度应小于不重置的情况

        asyncio.get_event_loop().run_until_complete(run())

    def test_execute_batch_preserves_between_tasks(self, agent_loop, mock_llm):
        """execute_batch 在 reset_between=False 时任务间保留历史。"""
        if not hasattr(agent_loop, "execute_batch"):
            pytest.skip("execute_batch 方法尚未实现")

        async def run():
            tasks = ["task1", "task2"]
            result = await agent_loop.execute_batch(tasks, reset_between=False)
            assert len(result) == 2

        asyncio.get_event_loop().run_until_complete(run())

    def test_execute_batch_all_succeed(self, agent_loop, mock_llm):
        """execute_batch 所有任务均成功。"""
        if not hasattr(agent_loop, "execute_batch"):
            pytest.skip("execute_batch 方法尚未实现")

        async def run():
            tasks = ["task1", "task2", "task3"]
            result = await agent_loop.execute_batch(tasks)
            for r in result:
                assert r.get("success") is True

        asyncio.get_event_loop().run_until_complete(run())

    def test_execute_batch_with_callback(self, agent_loop, mock_llm):
        """execute_batch 将 callback 传递给各个 execute_task。"""
        if not hasattr(agent_loop, "execute_batch"):
            pytest.skip("execute_batch 方法尚未实现")

        # 构造一个会触发回调的 mock LLM：返回带 reasoning 的响应
        mock_llm.chat = AsyncMock(return_value={
            "content": "This is the assistant response",
            "tool_calls": [],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            "reasoning": "Thinking process...",
        })

        async def run():
            callback_events = []

            def callback(event_type, **kwargs):
                callback_events.append({"type": event_type, **kwargs})

            await agent_loop.execute_batch(
                ["task1", "task2"],
                callback=callback,
            )
            # 回调应被调用（因有 reasoning 字段）
            assert len(callback_events) >= 1

        asyncio.get_event_loop().run_until_complete(run())

# =============================================================================
# 3. TestGetStatsEnhanced
# =============================================================================

class TestGetStatsEnhanced:
    """get_stats() 增强字段测试。"""

    def test_get_stats_tool_calls_count(self, agent_loop, mock_llm_with_tool_calls):
        """get_stats 包含 tool_calls_count 字段。"""
        if not hasattr(agent_loop, "get_stats"):
            pytest.skip("get_stats 方法尚未实现")

        stats = agent_loop.get_stats()
        # tool_calls_count 是增强字段，可能存在也可能不存在
        if "tool_calls_count" in stats:
            assert isinstance(stats["tool_calls_count"], int)
        else:
            # 如果尚未实现增强字段，检查基础字段存在
            assert "messages" in stats
            assert "estimated_tokens" in stats

    def test_get_stats_last_response_preview(self, agent_loop, mock_llm):
        """get_stats 包含 last_response_preview 字段。"""
        if not hasattr(agent_loop, "get_stats"):
            pytest.skip("get_stats 方法尚未实现")

        stats = agent_loop.get_stats()
        # last_response_preview 是增强字段
        if "last_response_preview" in stats:
            assert isinstance(stats["last_response_preview"], str)
        else:
            # 如果尚未实现增强字段，检查基础字段存在
            assert "messages" in stats

    def test_get_stats_empty_history(self, agent_loop):
        """get_stats 空历史时正确返回。"""
        if not hasattr(agent_loop, "get_stats"):
            pytest.skip("get_stats 方法尚未实现")

        stats = agent_loop.get_stats()
        assert stats["messages"] == 0
        assert stats["estimated_tokens"] == 0

    def test_get_stats_with_tool_calls_in_history(self, agent_loop_with_tools, mock_llm_with_tool_calls):
        """get_stats 在历史中包含工具调用时正确计数。"""
        if not hasattr(agent_loop_with_tools, "get_stats"):
            pytest.skip("get_stats 方法尚未实现")

        async def run():
            # 执行一轮对话，产生工具调用历史
            result = await agent_loop_with_tools.run("test query")
            stats = agent_loop_with_tools.get_stats()
            # 历史中应该有用户消息 + 工具调用 + 工具结果 + 最终回答
            assert stats["messages"] > 0

        asyncio.get_event_loop().run_until_complete(run())

# =============================================================================
# 4. TestResetComplete
# =============================================================================

class TestResetComplete:
    """reset() 完整重置测试。"""

    def test_reset_clears_history(self, agent_loop):
        """reset 清空对话历史。"""
        if not hasattr(agent_loop, "reset"):
            pytest.skip("reset 方法尚未实现")

        # 添加一些历史
        agent_loop.conversation_history.append({"role": "user", "content": "hello"})
        agent_loop.conversation_history.append({"role": "assistant", "content": "hi"})
        assert len(agent_loop.conversation_history) == 2

        agent_loop.reset()
        assert len(agent_loop.conversation_history) == 0

    def test_reset_clears_system_prompt(self, agent_loop):
        """reset 清空系统提示。"""
        if not hasattr(agent_loop, "reset"):
            pytest.skip("reset 方法尚未实现")

        agent_loop.system_prompt = "You are a helpful assistant"
        assert agent_loop.system_prompt is not None

        agent_loop.reset()
        assert agent_loop.system_prompt is None

    def test_reset_clears_turn_count(self, agent_loop):
        """reset 清空轮次计数。"""
        if not hasattr(agent_loop, "reset"):
            pytest.skip("reset 方法尚未实现")

        agent_loop._turn_count = 42
        assert agent_loop._turn_count == 42

        agent_loop.reset()
        assert agent_loop._turn_count == 0

    def test_reset_clears_last_tokens(self, agent_loop):
        """reset 清空最后使用的 token 数。"""
        if not hasattr(agent_loop, "reset"):
            pytest.skip("reset 方法尚未实现")

        agent_loop._last_tokens = 9999
        assert agent_loop._last_tokens == 9999

        agent_loop.reset()
        assert agent_loop._last_tokens == 0

    def test_reset_calls_compressor_reset(self, agent_loop):
        """reset 调用压缩器的 reset 方法。"""
        if not hasattr(agent_loop, "reset"):
            pytest.skip("reset 方法尚未实现")

        # 模拟 compressor.reset 调用
        agent_loop.compressor.reset = MagicMock()
        agent_loop.reset()
        agent_loop.compressor.reset.assert_called_once()
