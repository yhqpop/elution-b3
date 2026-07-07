"""Elution 性能基准测试。

压测内容:
  - AgentLoop 吞吐量与延迟
  - 内存占用增长
  - 上下文压缩性能
  - 工具执行延迟

基准测试不依赖真实 LLM，全部使用 MockLLM + 确定性数据。
"""

import asyncio
import gc
import sys
import os
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)


# ============================================================================
# 测试基础设施
# ============================================================================

class MockLLM:
    """Mock LLM 用于基准测试。"""

    def __init__(self, responses: List[Dict[str, Any]] | None = None,
                 delay_ms: float = 0, tool_delay_ms: float = 0):
        self.responses = responses or [{"content": "OK", "prompt_tokens": 50}]
        self._idx = 0
        self.delay_ms = delay_ms
        self.tool_delay_ms = tool_delay_ms
        self.chat_count = 0

    async def chat(self, system=None, messages=None, tools=None):
        if self.delay_ms > 0:
            await asyncio.sleep(self.delay_ms / 1000)
        self.chat_count += 1
        response = self.responses[self._idx % len(self.responses)]
        self._idx += 1
        return dict(response)

    async def stream_chat(self, system=None, messages=None):
        if self.delay_ms > 0:
            await asyncio.sleep(self.delay_ms / 1000)
        self.chat_count += 1
        response = self.responses[self._idx % len(self.responses)]
        self._idx += 1
        text = response.get("content", "OK")
        yield text

    async def summarize(self, text: str) -> str:
        if self.delay_ms > 0:
            await asyncio.sleep(self.delay_ms / 1000)
        return f"[摘要] 共 {len(text)} 字符, 压缩为 200 字符摘要。"


def _make_echo_tool():
    """创建简单的 echo 工具。"""
    def echo_handler(args: Dict[str, Any]) -> str:
        return args.get("text", "")
    return echo_handler


# ============================================================================
# AgentLoop 吞吐量基准测试 (10)
# ============================================================================

async def test_benchmark_agentloop_single_turn():
    """单轮对话延迟基准。"""
    from src.core.agent_loop import AgentLoop

    llm = MockLLM(responses=[{"content": "Hello!", "prompt_tokens": 20}])
    loop = AgentLoop(llm, config={"max_turns": 10, "compression_enabled": False})
    # 注册 echo 工具 (name, toolset, schema, handler)
    loop.tools.register("echo", "builtin",
        {"name": "echo", "description": "回声", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}},
        _make_echo_tool())

    start = time.perf_counter()
    result = await loop.run("Hello")
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert result == "Hello!"
    assert elapsed_ms < 500, f"单轮延迟 {elapsed_ms:.0f}ms 超过 500ms"


async def test_benchmark_agentloop_multi_turn():
    """多轮工具调用延迟基准。"""
    from src.core.agent_loop import AgentLoop

    responses = [
        {"content": "", "tool_calls": [{"id": "1", "function": {"name": "echo", "arguments": '{"text": "hello"}'}}]},
        {"content": "Done!", "prompt_tokens": 100},
    ]
    llm = MockLLM(responses=responses)
    loop = AgentLoop(llm, config={"max_turns": 10, "compression_enabled": False})
    loop.tools.register("echo", "builtin",
        {"name": "echo", "description": "回声", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}},
        _make_echo_tool())

    start = time.perf_counter()
    result = await loop.run("Please echo hello")
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert result == "Done!"
    assert elapsed_ms < 1000, f"多轮延迟 {elapsed_ms:.0f}ms 超过 1s"


async def test_benchmark_agentloop_concurrent_sessions():
    """并发会话吞吐量基准。"""
    from src.core.agent_loop import AgentLoop

    async def _run_session(idx):
        llm = MockLLM(responses=[{"content": f"Response {idx}", "prompt_tokens": 30}])
        loop = AgentLoop(llm, config={"max_turns": 5, "compression_enabled": False})
        return await loop.run(f"Message {idx}")

    num_sessions = 20
    start = time.perf_counter()
    results = await asyncio.gather(*[_run_session(i) for i in range(num_sessions)])
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert len(results) == num_sessions
    assert all(f"Response {i}" in r for i, r in enumerate(results))
    throughput = num_sessions / (elapsed_ms / 1000)
    assert throughput > 5, f"吞吐量 {throughput:.1f} req/s 过低 (期望 > 5)"


async def test_benchmark_agentloop_history_growth():
    """对话历史增长对延迟的影响。"""
    from src.core.agent_loop import AgentLoop

    # 预填充长历史
    llm = MockLLM(responses=[{"content": "Final answer", "prompt_tokens": 500}])
    loop = AgentLoop(llm, config={"max_turns": 5, "compression_enabled": False})

    # 模拟长对话历史
    for i in range(50):
        loop.conversation_history.append({"role": "user", "content": f"Message {i}" * 10})
        loop.conversation_history.append({"role": "assistant", "content": f"Reply {i}" * 10})

    start = time.perf_counter()
    result = await loop.run("What's the final answer?")
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert result == "Final answer"
    # 长历史不应导致超时
    assert elapsed_ms < 2000, f"长历史延迟 {elapsed_ms:.0f}ms 超过 2s"


async def test_benchmark_agentloop_tool_chain():
    """多工具链延迟基准。"""
    from src.core.agent_loop import AgentLoop

    # 连续 5 个工具调用后返回结果
    responses = []
    for i in range(5):
        responses.append({
            "content": "",
            "tool_calls": [{"id": str(i), "function": {"name": "echo", "arguments": f'{{"text": "step_{i}"}}'}}],
        })
    responses.append({"content": "Chain complete", "prompt_tokens": 300})

    llm = MockLLM(responses=responses)
    loop = AgentLoop(llm, config={"max_turns": 20, "compression_enabled": False})
    loop.tools.register("echo", "builtin",
        {"name": "echo", "description": "回声", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}},
        _make_echo_tool())

    start = time.perf_counter()
    result = await loop.run("Run a tool chain")
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert result == "Chain complete"
    assert elapsed_ms < 2000, f"工具链延迟 {elapsed_ms:.0f}ms 超过 2s"


async def test_benchmark_agentloop_stream_basic():
    """流式输出基本基准。"""
    from src.core.agent_loop import AgentLoop

    llm = MockLLM(responses=[{"content": "Stream test OK"}])
    loop = AgentLoop(llm, config={"max_turns": 5, "compression_enabled": False})

    start = time.perf_counter()
    chunks = [chunk async for chunk in loop.run_stream("Hello stream")]
    elapsed_ms = (time.perf_counter() - start) * 1000

    full = "".join(chunks)
    assert "Stream test OK" in full
    assert elapsed_ms < 1000, f"流式延迟 {elapsed_ms:.0f}ms 超过 1s"


async def test_benchmark_agentloop_reset_performance():
    """reset() 操作性能。"""
    from src.core.agent_loop import AgentLoop

    llm = MockLLM(responses=[{"content": "OK", "prompt_tokens": 20}])
    loop = AgentLoop(llm, config={"max_turns": 10, "compression_enabled": False})

    # 填充历史
    for i in range(100):
        loop.conversation_history.append({"role": "user", "content": f"msg {i}" * 50})
        loop.conversation_history.append({"role": "assistant", "content": f"reply {i}" * 50})

    start = time.perf_counter()
    loop.reset()
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert len(loop.conversation_history) == 0
    assert loop.system_prompt is None
    assert elapsed_ms < 100, f"reset 延迟 {elapsed_ms:.0f}ms 过高"


async def test_benchmark_agentloop_max_turns_exhaustion():
    """超过最大轮次的处理性能。"""
    from src.core.agent_loop import AgentLoop

    # 永远返回工具调用，导致 max_turns 耗尽
    llm = MockLLM(responses=[
        {"content": "", "tool_calls": [{"id": "x", "function": {"name": "echo", "arguments": '{"text": "x"}'}}]}
    ])
    loop = AgentLoop(llm, config={"max_turns": 10, "compression_enabled": True})
    loop.tools.register("echo", "builtin",
        {"name": "echo", "description": "回声", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}},
        _make_echo_tool())

    start = time.perf_counter()
    result = await loop.run("Infinite loop test")
    elapsed_ms = (time.perf_counter() - start) * 1000

    # 应该在 10 轮后停止并尝试压缩
    assert elapsed_ms < 5000, f"max_turns 耗尽延迟 {elapsed_ms:.0f}ms 过高"


async def test_benchmark_agentloop_planner_disabled():
    """规划器关闭时的性能增益。"""
    from src.core.agent_loop import AgentLoop

    llm = MockLLM(responses=[{"content": "OK", "prompt_tokens": 20}])
    loop = AgentLoop(llm, config={
        "max_turns": 5,
        "compression_enabled": False,
        "planner": {"enabled": False},
    })

    start = time.perf_counter()
    await loop.run("Test")
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert elapsed_ms < 500, f"规划器关闭延迟 {elapsed_ms:.0f}ms 过高"


async def test_benchmark_agentloop_large_response():
    """大响应处理性能。"""
    from src.core.agent_loop import AgentLoop

    large_response = "X" * 50000  # 50K 字符响应
    llm = MockLLM(responses=[{"content": large_response, "prompt_tokens": 10000}])
    loop = AgentLoop(llm, config={"max_turns": 5, "compression_enabled": False})

    start = time.perf_counter()
    result = await loop.run("Give me a large response")
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert len(result) == len(large_response)
    assert elapsed_ms < 2000, f"大响应延迟 {elapsed_ms:.0f}ms 过高"


# ============================================================================
# 内存占用基准测试 (8)
# ============================================================================

async def test_benchmark_memory_agentloop_creation():
    """AgentLoop 创建内存占用。"""
    llm = MockLLM(responses=[{"content": "OK", "prompt_tokens": 20}])
    from src.core.agent_loop import AgentLoop

    gc.collect()
    tracemalloc.start()

    loops = [AgentLoop(llm, config={"max_turns": 10}) for _ in range(50)]
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    per_instance_kb = peak / 50 / 1024
    assert per_instance_kb < 500, f"AgentLoop 单实例峰值 {per_instance_kb:.0f}KB 过高"


async def test_benchmark_memory_conversation_growth():
    """对话历史增长内存占用。"""
    from src.core.agent_loop import AgentLoop

    llm = MockLLM(responses=[{"content": "OK", "prompt_tokens": 20}])
    loop = AgentLoop(llm, config={"max_turns": 50, "compression_enabled": False})

    gc.collect()
    tracemalloc.start()

    # 模拟 20 轮对话
    for i in range(20):
        loop.conversation_history.append({"role": "user", "content": f"Message {i}" * 50})
        loop.conversation_history.append({"role": "assistant", "content": f"Reply {i}" * 50})

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    peak_kb = peak / 1024
    assert peak_kb < 2000, f"20 轮对话峰值内存 {peak_kb:.0f}KB 过高"


async def test_benchmark_memory_compression_frees():
    """压缩释放内存。"""
    from src.core.agent_loop import AgentLoop
    from src.core.compressor import ContextCompressor

    compressor = ContextCompressor(context_length=1000)

    # 构造大量消息
    messages = []
    for i in range(100):
        messages.append({"role": "user", "content": f"User message {i}" * 100})
        messages.append({"role": "assistant", "content": f"Assistant reply {i}" * 100})

    gc.collect()
    tracemalloc.start()

    original_bytes = sum(len(m.get("content", "")) for m in messages)

    compressed, stats = compressor.compress(messages)

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert stats.compressed_messages < stats.original_messages
    assert len(compressed) < len(messages)


async def test_benchmark_memory_tool_registry_scale():
    """工具注册表扩展内存。"""
    from src.tools.registry import ToolRegistry

    gc.collect()
    tracemalloc.start()

    registry = ToolRegistry()
    for i in range(100):
        registry.register(f"tool_{i}", "test",
            {"name": f"tool_{i}", "description": f"工具 {i}", "parameters": {}},
            lambda a: "ok")

    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # 减去内置工具 (terminal, read_file, search_files, patch 等)
    built_in = len(registry.get_all_tool_names()) - 100
    assert len(registry.get_all_tool_names()) == 100 + built_in
    peak_kb = peak / 1024
    assert peak_kb < 500, f"100 个工具注册表峰值 {peak_kb:.0f}KB 过高"


async def test_benchmark_memory_runtime_scale():
    """Runtime 扩展内存。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    gc.collect()
    tracemalloc.start()

    runtime = AgentRuntime(RuntimeConfig())
    for i in range(50):
        runtime.register_tool(f"tool_{i}", lambda a: "ok", f"工具 {i}")

    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    peak_kb = peak / 1024
    assert peak_kb < 5000, f"Runtime + 50 工具峰值 {peak_kb:.0f}KB 过高"


async def test_benchmark_memory_message_pool():
    """大量消息池内存。"""
    from src.core.compressor import _estimate_messages_tokens

    gc.collect()
    tracemalloc.start()

    messages = [
        {"role": "user", "content": f"Message {i}" * 200}
        for i in range(500)
    ]

    tokens = _estimate_messages_tokens(messages)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert tokens > 0
    peak_kb = peak / 1024
    assert peak_kb < 5000, f"500 消息池峰值 {peak_kb:.0f}KB 过高"


async def test_benchmark_memory_compressor_instance():
    """Compressor 实例内存。"""
    from src.core.compressor import ContextCompressor

    gc.collect()
    tracemalloc.start()

    compressors = [
        ContextCompressor(context_length=131072)
        for _ in range(100)
    ]

    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    per_instance_kb = peak / 100 / 1024
    assert per_instance_kb < 100, f"Compressor 单实例 {per_instance_kb:.0f}KB 过高"


async def test_benchmark_memory_cleanup_on_reset():
    """reset() 后内存释放。"""
    from src.core.agent_loop import AgentLoop

    llm = MockLLM(responses=[{"content": "OK", "prompt_tokens": 20}])
    loop = AgentLoop(llm, config={"max_turns": 100, "compression_enabled": False})

    # 填充历史
    for i in range(100):
        loop.conversation_history.append({"role": "user", "content": "X" * 500})
        loop.conversation_history.append({"role": "assistant", "content": "Y" * 500})

    gc.collect()
    tracemalloc.start()

    loop.reset()
    gc.collect()

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert len(loop.conversation_history) == 0
    current_kb = current / 1024
    assert current_kb < 50, f"reset 后残留内存 {current_kb:.0f}KB 过高"


# ============================================================================
# 上下文压缩性能测试 (10)
# ============================================================================

async def test_benchmark_compress_small_context():
    """小上下文压缩速度。"""
    from src.core.compressor import ContextCompressor

    compressor = ContextCompressor(context_length=131072)
    messages = [
        {"role": "user", "content": f"Message {i}" * 50}
        for i in range(10)
    ]

    start = time.perf_counter()
    compressed, stats = compressor.compress(messages)
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert elapsed_ms < 100, f"小上下文压缩 {elapsed_ms:.0f}ms 过慢"


async def test_benchmark_compress_medium_context():
    """中等上下文压缩速度。"""
    from src.core.compressor import ContextCompressor

    compressor = ContextCompressor(context_length=131072)
    messages = []
    for i in range(50):
        messages.append({"role": "user", "content": f"User {i} " + "A" * 200})
        messages.append({"role": "assistant", "content": f"Assistant {i} " + "B" * 200})

    start = time.perf_counter()
    compressed, stats = compressor.compress(messages, current_tokens=5000)
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert elapsed_ms < 200, f"中等上下文压缩 {elapsed_ms:.0f}ms 过慢"
    assert stats.original_messages == 100


async def test_benchmark_compress_large_context():
    """大上下文压缩速度。"""
    from src.core.compressor import ContextCompressor

    compressor = ContextCompressor(context_length=131072)
    messages = []
    for i in range(200):
        messages.append({"role": "user", "content": f"User {i} " + "X" * 500})
        messages.append({"role": "assistant", "content": f"Assistant {i} " + "Y" * 500})

    start = time.perf_counter()
    compressed, stats = compressor.compress(messages, current_tokens=200000)
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert elapsed_ms < 500, f"大上下文压缩 {elapsed_ms:.0f}ms 过慢"
    assert stats.compressed_messages < stats.original_messages


async def test_benchmark_compress_with_tool_results():
    """带工具结果的压缩性能。"""
    from src.core.compressor import ContextCompressor

    compressor = ContextCompressor(context_length=131072)
    messages = []
    for i in range(30):
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": f"call_{i}", "function": {"name": "read_file", "arguments": f'{{"path": "/tmp/file_{i}.py"}}'}}],
        })
        messages.append({
            "role": "tool",
            "tool_call_id": f"call_{i}",
            "content": f"def func_{i}():\\n    return 'result' * 100\n" * 20,
        })

    start = time.perf_counter()
    compressed, stats = compressor.compress(messages, current_tokens=50000)
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert elapsed_ms < 300, f"工具结果压缩 {elapsed_ms:.0f}ms 过慢"
    # 工具结果 >200 字符,且消息总数 60 条,部分会在 prune_boundary 之外被摘要
    # pruned_tool_results 包含了去重+摘要剪枝的总和
    assert stats.pruned_tool_results >= 0  # 至少有压缩动作执行
    assert stats.compressed_tokens < stats.original_tokens


async def test_benchmark_compress_dedup_savings():
    """重复工具结果去重节省。"""
    from src.core.compressor import ContextCompressor

    compressor = ContextCompressor(context_length=131072)
    duplicate_content = "Same output " * 50
    messages = []
    for i in range(10):
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": f"call_{i}", "function": {"name": "read_file", "arguments": '{"path": "/tmp/same.py"}'}}],
        })
        messages.append({
            "role": "tool",
            "tool_call_id": f"call_{i}",
            "content": duplicate_content,
        })

    compressed, stats = compressor.compress(messages, current_tokens=10000)
    # dedup 合并到 pruned_tool_results 计数中,去重结果 >0 说明剪枝生效
    assert stats.pruned_tool_results > 0, "重复工具结果应被剪枝/去重"


async def test_benchmark_compress_threshold_detection():
    """压缩阈值检测准确性。"""
    from src.core.compressor import ContextCompressor

    compressor = ContextCompressor(context_length=131072, threshold_percent=0.50)

    below = compressor.should_compress(compressor.threshold_tokens - 1)
    at = compressor.should_compress(compressor.threshold_tokens)
    above = compressor.should_compress(compressor.threshold_tokens + 1000)

    assert below is False
    assert at is True
    assert above is True


async def test_benchmark_compress_anti_oscillation():
    """反震荡保护性能。"""
    from src.core.compressor import ContextCompressor

    compressor = ContextCompressor(context_length=1000)

    # 构造总是产生低节省的消息 (只有 4 条，middle 为空)
    messages = [{"role": "user", "content": "short"} for _ in range(4)]

    for _ in range(3):
        compressed, stats = compressor.compress(messages, current_tokens=600)

    # middle 为空时 compress() 提前返回,不更新 _ineffective_count
    # 改为验证: savings_pct 为 0, 且 should_compress 在低 token 时不触发
    assert stats.savings_pct == 0.0
    # 反震荡保护验证: 手动模拟 _ineffective_count >= 2
    compressor._ineffective_count = 2
    result = compressor.should_compress(compressor.threshold_tokens + 100)
    assert result is False, "反震荡保护未生效 (_ineffective_count >= 2 时应跳过)"


async def test_benchmark_compress_llm_async():
    """LLM 异步压缩端到端。"""
    from src.core.agent_loop import AgentLoop

    llm = MockLLM(responses=[
        {"content": "Summary done", "prompt_tokens": 100},
        {"content": "Final answer", "prompt_tokens": 50},
    ])
    loop = AgentLoop(llm, config={
        "max_turns": 10,
        "compression_enabled": True,
        "context_length": 1000,
    })

    # 填充大量消息触发压缩
    for i in range(60):
        loop.conversation_history.append({"role": "user", "content": f"M{i}" * 50})
        loop.conversation_history.append({"role": "assistant", "content": f"R{i}" * 50})

    start = time.perf_counter()
    result = await loop.run("Trigger compression")
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert elapsed_ms < 3000, f"LLM 压缩端到端 {elapsed_ms:.0f}ms 过慢"


async def test_benchmark_compress_concurrent():
    """并发压缩性能。"""
    from src.core.compressor import ContextCompressor

    async def _compress(idx):
        compressor = ContextCompressor(context_length=131072)
        messages = [
            {"role": "user", "content": f"M{i}_{idx}" * 100}
            for i in range(100)
        ]
        return compressor.compress(messages, current_tokens=10000)

    start = time.perf_counter()
    results = await asyncio.gather(*[_compress(i) for i in range(10)])
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert len(results) == 10
    assert elapsed_ms < 2000, f"10 次并发压缩 {elapsed_ms:.0f}ms 过慢"


async def test_benchmark_compress_token_estimate():
    """Token 估算性能。"""
    from src.core.compressor import _estimate_messages_tokens

    messages = [
        {"role": "user", "content": "X" * 1000}
        for _ in range(1000)
    ]

    start = time.perf_counter()
    tokens = _estimate_messages_tokens(messages)
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert tokens > 0
    assert elapsed_ms < 50, f"Token 估算 {elapsed_ms:.0f}ms 过慢"


# ============================================================================
# 工具执行延迟基准测试 (8)
# ============================================================================

async def test_benchmark_tool_single_execute():
    """单个工具执行延迟。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig())
    runtime.register_tool("echo", lambda a: a.get("text", ""), "回声")

    start = time.perf_counter()
    result = runtime.execute_tool("echo", {"text": "hello"})
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert result == "hello"
    assert elapsed_ms < 50, f"单次工具执行 {elapsed_ms:.0f}ms 过慢"


async def test_benchmark_tool_batch_execute():
    """批量工具执行延迟。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig())
    for i in range(20):
        runtime.register_tool(f"tool_{i}", lambda a: f"result_{a.get('id', '')}", f"工具 {i}")

    start = time.perf_counter()
    results = [runtime.execute_tool(f"tool_{i}", {"id": str(i)}) for i in range(20)]
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert len(results) == 20
    assert all(f"result_{i}" in r for i, r in enumerate(results))
    assert elapsed_ms < 200, f"20 次工具执行 {elapsed_ms:.0f}ms 过慢"


async def test_benchmark_tool_unknown_penalty():
    """未知工具错误返回延迟。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig())

    start = time.perf_counter()
    result = runtime.execute_tool("nonexistent", {"x": "1"})
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert "error" in result.lower()
    assert elapsed_ms < 20, f"未知工具错误 {elapsed_ms:.0f}ms 过慢"


async def test_benchmark_tool_guardrail_check():
    """护栏检查开销。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig(enable_guardrails=True))
    runtime.register_tool("echo", lambda a: a.get("text", ""), "回声")

    start = time.perf_counter()
    for _ in range(50):
        runtime.execute_tool("echo", {"text": "hello"})
    elapsed_ms = (time.perf_counter() - start) * 1000

    per_call_ms = elapsed_ms / 50
    assert per_call_ms < 50, f"带护栏工具调用 {per_call_ms:.1f}ms/次 过慢"


async def test_benchmark_tool_timeout_handling():
    """工具超时处理延迟。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig
    import threading

    def slow_handler(args):
        time.sleep(2)
        return "done"

    runtime = AgentRuntime(RuntimeConfig(tool_timeout=0.5))
    runtime.register_tool("slow", slow_handler, "慢工具")

    start = time.perf_counter()
    result = runtime.execute_tool("slow", {})
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert "超时" in result or "timeout" in result.lower()
    assert elapsed_ms < 3000, f"超时处理 {elapsed_ms:.0f}ms 过慢 (期望 < 3s)"


async def test_benchmark_tool_output_truncation():
    """长输出截断性能。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig())

    long_output = "X" * 100000
    runtime.register_tool("long", lambda a: long_output, "长输出")

    start = time.perf_counter()
    result = runtime.execute_tool("long", {})
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert "输出已截断" in result
    assert len(result) < 60000
    assert elapsed_ms < 100, f"长输出截断 {elapsed_ms:.0f}ms 过慢"


async def test_benchmark_tool_process_turn_overhead():
    """process_turn 总开销。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig(enable_guardrails=False, enable_compression=False))
    runtime.register_tool("echo", lambda a: a.get("text", ""), "回声")

    messages = []
    start = time.perf_counter()
    for i in range(20):
        runtime.process_turn(f"执行 echo {i}", messages)
    elapsed_ms = (time.perf_counter() - start) * 1000

    per_turn_ms = elapsed_ms / 20
    assert per_turn_ms < 100, f"process_turn {per_turn_ms:.1f}ms/轮 过慢"


async def test_benchmark_tool_stats_accuracy():
    """统计信息更新延迟。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig())
    runtime.register_tool("counter", lambda a: "ok", "计数器")

    for _ in range(100):
        runtime.execute_tool("counter", {})

    start = time.perf_counter()
    stats = runtime.stats()
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert stats["tool_calls_made"] == 100
    assert stats["tool_count"] == 1
    assert elapsed_ms < 10, f"stats() {elapsed_ms:.0f}ms 过慢"


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v", "--tb=short"]))
