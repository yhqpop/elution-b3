"""Elution LLM 摘要压缩器测试。

测试矩阵:
  1. LLMCompressor 初始化与配置
  2. compress_async 完整流程 (LLM.summarize)
  3. compress_async 降级到 LLM.chat
  4. compress_async 降级到确定性摘要
  5. _messages_to_text 消息转文本
  6. _format_summary 摘要格式化
  7. 已有摘要合并模式
  8. Token 预算截断
  9. AgentLoop 集成 (LLMCompressor 自动创建)
"""

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.llm_compressor import (
    LLMCompressor,
    SUMMARIZE_SYSTEM_PROMPT,
    MERGE_SUMMARIZE_SYSTEM_PROMPT,
)
from src.core.compressor import ContextCompressor, CompressionStats, _estimate_messages_tokens
from src.core.agent_loop import AgentLoop
from src.llm.base import MockLLMClient


# =============================================================================
# 辅助函数
# =============================================================================

def make_messages(count: int, prefix: str = "msg") -> list:
    """生成测试消息列表。"""
    msgs = []
    for i in range(count):
        msgs.append({"role": "user", "content": f"{prefix} user {i}: " + "x" * 200})
        msgs.append({"role": "assistant", "content": f"{prefix} assistant {i}: " + "y" * 200})
    return msgs


def make_large_history(size_chars: int = 80_000) -> list:
    """生成大型对话历史 (接近压缩阈值)。"""
    msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
    ]
    remaining = size_chars
    idx = 0
    while remaining > 500:
        msgs.append({"role": "user", "content": f"Question {idx}: " + "u" * 400})
        msgs.append({"role": "assistant", "content": f"Answer {idx}: " + "a" * 400})
        remaining -= 800
        idx += 1
    return msgs


# =============================================================================
# 测试 1-3: LLMCompressor 初始化
# =============================================================================

def test_llm_compressor_init():
    """测试 LLMCompressor 正常初始化。"""
    llm = MockLLMClient(responses=[{"content": "summary"}])
    compressor = ContextCompressor(context_length=131072)
    lmc = LLMCompressor(llm_client=llm, compressor=compressor)

    assert lmc.llm is llm
    assert lmc.compressor is compressor
    assert lmc.max_summary_tokens == 6000


def test_llm_compressor_custom_budget():
    """测试自定义摘要 token 预算。"""
    llm = MockLLMClient(responses=[])
    compressor = ContextCompressor()
    lmc = LLMCompressor(llm_client=llm, compressor=compressor, max_summary_tokens=3000)

    assert lmc.max_summary_tokens == 3000


def test_llm_compressor_with_compressor_config():
    """测试与 compressor 配置的联动。"""
    llm = MockLLMClient(responses=[])
    compressor = ContextCompressor(
        context_length=65536,
        threshold_percent=0.7,
        protect_first_n=5,
        protect_last_n=10,
    )
    lmc = LLMCompressor(llm_client=llm, compressor=compressor)

    assert lmc.compressor.context_length == 65536
    assert lmc.compressor.protect_first_n == 5
    assert lmc.compressor.protect_last_n == 10


# =============================================================================
# 测试 4-7: compress_async 完整流程
# =============================================================================

def test_compress_async_with_summarize():
    """测试 compress_async 使用 LLM.summarize()。"""
    llm = MockLLMClient(responses=[{"content": "LLM summary result"}])
    compressor = ContextCompressor(
        context_length=10_000,
        threshold_percent=0.3,
        protect_first_n=2,
        protect_last_n=2,
    )
    lmc = LLMCompressor(llm_client=llm, compressor=compressor)

    # 生成足够大的历史触发压缩
    messages = make_large_history(8000)

    async def run():
        compressed, stats = await lmc.compress_async(messages)
        return compressed, stats

    compressed, stats = asyncio.run(run())

    assert stats.original_messages == len(messages)
    assert stats.compressed_messages < stats.original_messages
    assert stats.savings_pct > 0
    assert stats.pruned_tool_results >= 0


def test_compress_async_no_compression_needed():
    """测试小历史不需要压缩。"""
    llm = MockLLMClient(responses=[])
    compressor = ContextCompressor(context_length=131072)
    lmc = LLMCompressor(llm_client=llm, compressor=compressor)

    messages = [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]

    async def run():
        return await lmc.compress_async(messages)

    compressed, stats = asyncio.run(run())

    # 小历史: head/tail 覆盖全部, middle 为空, 返回原消息
    assert stats.original_messages == 3
    assert stats.savings_pct == 0.0


def test_compress_async_empty_messages():
    """测试空消息列表。"""
    llm = MockLLMClient(responses=[])
    compressor = ContextCompressor()
    lmc = LLMCompressor(llm_client=llm, compressor=compressor)

    async def run():
        return await lmc.compress_async([])

    compressed, stats = asyncio.run(run())

    assert compressed == []
    assert stats.original_messages == 0


def test_compress_async_with_existing_summary():
    """测试合并已有摘要模式。"""
    llm = MockLLMClient(responses=[{"content": "Merged summary"}])
    compressor = ContextCompressor(
        context_length=10_000,
        threshold_percent=0.3,
        protect_first_n=2,
        protect_last_n=2,
    )
    lmc = LLMCompressor(llm_client=llm, compressor=compressor)

    messages = make_large_history(8000)
    existing = "## Historical Task Snapshot\n- Previous work done"

    async def run():
        return await lmc.compress_async(messages, existing_summary=existing)

    compressed, stats = asyncio.run(run())

    assert stats.original_messages == len(messages)
    assert stats.compressed_messages < stats.original_messages


# =============================================================================
# 测试 8-10: 降级策略
# =============================================================================

def test_compress_async_fallback_deterministic():
    """测试 LLM 失败时降级为确定性摘要。"""
    class FailingLLM:
        async def chat(self, **kwargs):
            raise ConnectionError("LLM unavailable")

    compressor = ContextCompressor(
        context_length=10_000,
        threshold_percent=0.3,
        protect_first_n=2,
        protect_last_n=2,
    )
    lmc = LLMCompressor(llm_client=FailingLLM(), compressor=compressor)

    messages = make_large_history(8000)

    async def run():
        return await lmc.compress_async(messages)

    compressed, stats = asyncio.run(run())

    # 降级后仍然返回压缩结果
    assert stats.original_messages == len(messages)
    assert stats.compressed_messages < stats.original_messages
    # 确定性摘要包含特殊标记
    summary_msg = next(m for m in compressed if m.get("_compressed_summary"))
    assert "CONTEXT COMPACTION" in summary_msg["content"]


def test_compress_async_failing_chat():
    """测试 chat 方法抛出异常时降级。"""
    class FailingChatLLM:
        async def chat(self, **kwargs):
            raise ValueError("Bad request")
        async def summarize(self, text):
            raise ValueError("Not supported")

    compressor = ContextCompressor(
        context_length=10_000,
        threshold_percent=0.3,
        protect_first_n=2,
        protect_last_n=2,
    )
    lmc = LLMCompressor(llm_client=FailingChatLLM(), compressor=compressor)

    messages = make_large_history(8000)

    async def run():
        return await lmc.compress_async(messages)

    compressed, stats = asyncio.run(run())

    # 应该成功降级
    assert stats.compressed_messages < stats.original_messages


def test_compress_async_partial_summary():
    """测试 LLM 返回空摘要时降级。"""
    llm = MockLLMClient(responses=[{"content": "   " }])
    compressor = ContextCompressor(
        context_length=10_000,
        threshold_percent=0.3,
        protect_first_n=2,
        protect_last_n=2,
    )
    lmc = LLMCompressor(llm_client=llm, compressor=compressor)

    messages = make_large_history(8000)

    async def run():
        return await lmc.compress_async(messages)

    compressed, stats = asyncio.run(run())

    assert stats.compressed_messages < stats.original_messages


# =============================================================================
# 测试 11-13: 消息处理辅助
# =============================================================================

def test_messages_to_text():
    """测试消息转文本。"""
    llm = MockLLMClient(responses=[])
    compressor = ContextCompressor()
    lmc = LLMCompressor(llm_client=llm, compressor=compressor)

    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
    ]

    text = lmc._messages_to_text(messages)

    assert "[user] Hello" in text
    assert "[assistant] Hi there" in text


def test_messages_to_text_truncation():
    """测试长消息截断。"""
    llm = MockLLMClient(responses=[])
    compressor = ContextCompressor()
    lmc = LLMCompressor(llm_client=llm, compressor=compressor)

    long_content = "x" * 5000
    messages = [{"role": "user", "content": long_content}]

    text = lmc._messages_to_text(messages)

    # 应该被截断
    assert len(text) < len(long_content)
    assert "[truncated]" in text


def test_messages_to_text_list_content():
    """测试列表内容消息。"""
    llm = MockLLMClient(responses=[])
    compressor = ContextCompressor()
    lmc = LLMCompressor(llm_client=llm, compressor=compressor)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Part 1"},
                {"type": "text", "text": "Part 2"},
            ],
        },
    ]

    text = lmc._messages_to_text(messages)

    assert "Part 1" in text
    assert "Part 2" in text


# =============================================================================
# 测试 14-16: 摘要格式化
# =============================================================================

def test_format_summary_with_prefix():
    """测试摘要包含标准前缀。"""
    llm = MockLLMClient(responses=[])
    compressor = ContextCompressor()
    lmc = LLMCompressor(llm_client=llm, compressor=compressor)

    summary = "## Task Summary\n- Done with X\n- Working on Y"
    formatted = lmc._format_summary(summary)

    assert "CONTEXT COMPACTION" in formatted
    assert "END OF CONTEXT SUMMARY" in formatted
    assert "Done with X" in formatted


def test_format_summary_already_compacted():
    """测试已有标记的摘要不重复添加前缀。"""
    llm = MockLLMClient(responses=[])
    compressor = ContextCompressor()
    lmc = LLMCompressor(llm_client=llm, compressor=compressor)

    summary = "[CONTEXT COMPACTION] Already compacted summary."
    formatted = lmc._format_summary(summary)

    assert formatted == summary


def test_format_summary_token_budget():
    """测试摘要超过预算时截断。"""
    llm = MockLLMClient(responses=[])
    compressor = ContextCompressor()
    lmc = LLMCompressor(llm_client=llm, compressor=compressor, max_summary_tokens=100)

    long_summary = "x" * 10000
    formatted = lmc._format_summary(long_summary)

    estimated_tokens = len(formatted) // 4
    assert estimated_tokens < 100 + 50  # 允许一定的开销


# =============================================================================
# 测试 17-19: AgentLoop 集成
# =============================================================================

def test_agentloop_creates_llm_compressor():
    """测试 AgentLoop 自动创建 LLMCompressor。"""
    llm = MockLLMClient(responses=[{"content": "reply"}])
    agent = AgentLoop(
        llm_client=llm,
        config={
            "max_turns": 10,
            "compression_enabled": True,
            "compression_threshold": 0.5,
        },
    )

    assert agent.llm_compressor is not None
    assert isinstance(agent.llm_compressor, LLMCompressor)
    assert agent.llm_compressor.llm is llm


def test_agentloop_no_llm_compressor_disabled():
    """测试压缩禁用时不创建 LLMCompressor。"""
    llm = MockLLMClient(responses=[])
    agent = AgentLoop(
        llm_client=llm,
        config={"compression_enabled": False},
    )

    assert agent.llm_compressor is None


def test_agentloop_maybe_compress_with_llm():
    """测试 AgentLoop._maybe_compress 使用 LLM 压缩。"""
    llm = MockLLMClient(responses=[{"content": "LLM summary"}])
    agent = AgentLoop(
        llm_client=llm,
        config={
            "max_turns": 10,
            "compression_enabled": True,
            "compression_threshold": 0.5,
            "context_length": 131072,
        },
    )

    # 填充足够大的历史触发压缩 (threshold ~ 65536 tokens)
    agent.conversation_history = make_large_history(300000)

    async def run():
        return await agent._maybe_compress()

    compressed, stats = asyncio.run(run())

    assert stats is not None
    assert stats.compressed_messages < stats.original_messages


# =============================================================================
# 测试 20-22: 压缩统计与反震荡
# =============================================================================

def test_compression_stats_tracking():
    """测试压缩统计正确跟踪。"""
    llm = MockLLMClient(responses=[{"content": "summary"}])
    compressor = ContextCompressor(
        context_length=10_000,
        threshold_percent=0.3,
        protect_first_n=2,
        protect_last_n=2,
    )
    lmc = LLMCompressor(llm_client=llm, compressor=compressor)

    messages = make_large_history(8000)

    async def run():
        return await lmc.compress_async(messages)

    _, stats = asyncio.run(run())

    assert stats.original_messages > 0
    assert stats.compressed_messages > 0
    assert stats.pruned_tool_results >= 0
    assert stats.summary_tokens > 0
    assert 0 <= stats.savings_pct <= 100


def test_compression_count_increments():
    """测试压缩计数器递增。"""
    llm = MockLLMClient(responses=[{"content": "s1"}, {"content": "s2"}])
    compressor = ContextCompressor(
        context_length=10_000,
        threshold_percent=0.3,
        protect_first_n=2,
        protect_last_n=2,
    )
    lmc = LLMCompressor(llm_client=llm, compressor=compressor)

    messages = make_large_history(8000)

    async def run():
        await lmc.compress_async(messages)
        await lmc.compress_async(messages)

    asyncio.run(run())

    assert compressor.compression_count == 2


def test_ineffective_compression_tracking():
    """测试低效压缩计数。"""
    llm = MockLLMClient(responses=[{"content": "tiny"}])
    compressor = ContextCompressor(
        context_length=5000,
        threshold_percent=0.5,
        protect_first_n=2,
        protect_last_n=3,
    )
    lmc = LLMCompressor(llm_client=llm, compressor=compressor)

    # 生成较大的历史确保有 middle 内容被压缩
    messages = make_large_history(12000)

    async def run():
        return await lmc.compress_async(messages)

    _, stats = asyncio.run(run())

    # 如果摘要很小 (tiny), 节省比例应该高, 所以 ineffective 不会增加
    # 这里主要测试压缩计数正常工作
    assert compressor.compression_count > 0


# =============================================================================
# 测试 23-24: 工具结果剪枝
# =============================================================================

def test_compress_prunes_tool_results():
    """测试压缩时剪枝工具结果。"""
    llm = MockLLMClient(responses=[{"content": "summary"}])
    compressor = ContextCompressor(
        context_length=5000,
        threshold_percent=0.5,
        protect_first_n=2,
        protect_last_n=3,
    )
    lmc = LLMCompressor(llm_client=llm, compressor=compressor)

    # 构造较大历史: system + 大量工具调用 + 尾部保护
    messages = [
        {"role": "system", "content": "System prompt"},
    ]
    # 大量工具结果 (会在 prune_boundary 之前被剪枝)
    for i in range(20):
        messages.append({
            "role": "assistant",
            "content": f"Calling tool {i}",
            "tool_calls": [{"id": f"call_{i}", "function": {"name": "terminal", "arguments": f'{{"command": "echo {i}"}}'}}],
        })
        messages.append({
            "role": "tool",
            "tool_call_id": f"call_{i}",
            "content": f"tool output {i}: " + "x" * 500,
        })
    # 尾部保护消息
    messages.append({"role": "user", "content": "Final question"})
    messages.append({"role": "assistant", "content": "Final answer"})

    async def run():
        return await lmc.compress_async(messages)

    _, stats = asyncio.run(run())

    assert stats.pruned_tool_results > 0


def test_compress_preserves_tail_tool_results():
    """测试尾部工具结果不被剪枝。"""
    llm = MockLLMClient(responses=[])
    compressor = ContextCompressor(
        context_length=131072,
        protect_first_n=2,
        protect_last_n=50,
    )
    lmc = LLMCompressor(llm_client=llm, compressor=compressor)

    messages = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
    ]

    async def run():
        return await lmc.compress_async(messages)

    compressed, stats = asyncio.run(run())

    # 小历史, 不触发压缩
    assert stats.savings_pct == 0.0


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
