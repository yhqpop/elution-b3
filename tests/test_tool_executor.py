"""Tool Executor Test Suite — 工具调度与执行引擎测试.

覆盖:
1. ToolCall / ToolResult 数据类
2. ToolExecutorConfig 默认值与自定义
3. ToolExecutor.execute() — 单工具执行
4. ToolExecutor.execute() — 工具不存在 / 异常
5. ToolExecutor.execute_batch(mode="sequential")
6. ToolExecutor.execute_batch(mode="concurrent")
7. ToolExecutor.execute_async()
8. _call_tool() — 多种 registry 适配
9. _measure_duration()
10. _truncate() — 输出截断
11. _enforce_turn_budget() — turn 预算
12. Timeout 处理
13. 并发执行顺序保证
"""

import json
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.tools.executor import (
    ToolCall,
    ToolResult,
    ToolExecutorConfig,
    ToolExecutor,
)
from src.tools.registry import ToolRegistry


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def simple_registry():
    """简易 dict-based registry,不依赖真实 ToolRegistry。"""
    return {
        "echo": lambda args: f"echo: {args.get('message', '')}",
        "add": lambda args: args.get("a", 0) + args.get("b", 0),
        "error_tool": lambda args: 1 / 0,
    }


@pytest.fixture
def full_registry():
    """完整 ToolRegistry (auto_load=False, 手动注册测试工具)。"""
    reg = ToolRegistry(auto_load=False)
    reg.register(
        name="echo",
        toolset="test",
        schema={"name": "echo", "description": "echo back", "parameters": {}},
        handler=lambda args: f"echo: {args.get('message', '')}",
    )
    reg.register(
        name="add",
        toolset="math",
        schema={"name": "add", "description": "add two numbers", "parameters": {}},
        handler=lambda args: args.get("a", 0) + args.get("b", 0),
    )
    reg.register(
        name="slow",
        toolset="test",
        schema={"name": "slow", "description": "slow tool", "parameters": {}},
        handler=lambda args: (time.sleep(args.get("seconds", 0)), "done")[1],
    )
    reg.register(
        name="big_output",
        toolset="test",
        schema={"name": "big", "description": "big output", "parameters": {}},
        handler=lambda args: "X" * args.get("size", 1000),
    )
    reg.register(
        name="raise_error",
        toolset="test",
        schema={"name": "err", "description": "always errors", "parameters": {}},
        handler=lambda args: (_ for _ in ()).throw(ValueError("boom")),
    )
    return reg


@pytest.fixture
def config():
    return ToolExecutorConfig()


@pytest.fixture
def executor(full_registry, config):
    return ToolExecutor(full_registry, config)


# ============================================================================
# 1. ToolCall 数据类
# ============================================================================

class TestToolCall:
    """ToolCall 数据类测试。"""

    def test_create_minimal(self):
        tc = ToolCall(name="echo")
        assert tc.name == "echo"
        assert tc.arguments == {}
        assert tc.tool_call_id == ""

    def test_create_full(self):
        tc = ToolCall(name="add", arguments={"a": 1, "b": 2}, tool_call_id="call_123")
        assert tc.name == "add"
        assert tc.arguments == {"a": 1, "b": 2}
        assert tc.tool_call_id == "call_123"

    def test_default_factory_arguments(self):
        tc1 = ToolCall(name="x")
        tc2 = ToolCall(name="y")
        tc1.arguments["a"] = 1
        assert "a" not in tc2.arguments  # 独立副本

    def test_equality(self):
        tc1 = ToolCall(name="echo", arguments={"msg": "hi"}, tool_call_id="c1")
        tc2 = ToolCall(name="echo", arguments={"msg": "hi"}, tool_call_id="c1")
        assert tc1 == tc2

    def test_repr(self):
        tc = ToolCall(name="test", arguments={"k": "v"}, tool_call_id="id1")
        assert "ToolCall" in repr(tc)


# ============================================================================
# 2. ToolResult 数据类
# ============================================================================

class TestToolResult:
    """ToolResult 数据类测试。"""

    def test_create_success(self):
        r = ToolResult(name="echo", content="hello", tool_call_id="c1", duration_ms=5)
        assert r.name == "echo"
        assert r.content == "hello"
        assert r.tool_call_id == "c1"
        assert r.error is False
        assert r.duration_ms == 5

    def test_create_error(self):
        r = ToolResult(name="bad", content="error msg", error=True)
        assert r.error is True
        assert r.content == "error msg"

    def test_to_dict(self):
        r = ToolResult(name="x", content="v", tool_call_id="t1", error=False, duration_ms=10)
        d = r.to_dict()
        assert d["name"] == "x"
        assert d["content"] == "v"
        assert d["tool_call_id"] == "t1"
        assert d["error"] is False
        assert d["duration_ms"] == 10

    def test_to_dict_error_case(self):
        r = ToolResult(name="fail", content="err", error=True)
        d = r.to_dict()
        assert d["error"] is True


# ============================================================================
# 3. ToolExecutorConfig
# ============================================================================

class TestToolExecutorConfig:
    """ToolExecutorConfig 测试。"""

    def test_defaults(self):
        c = ToolExecutorConfig()
        assert c.max_concurrent == 8
        assert c.default_timeout == 300.0
        assert c.output_max_chars == 100_000
        assert c.turn_budget_chars == 200_000
        assert c.persist_large_results is True

    def test_custom(self):
        c = ToolExecutorConfig(max_concurrent=4, default_timeout=60.0, output_max_chars=5000)
        assert c.max_concurrent == 4
        assert c.default_timeout == 60.0
        assert c.output_max_chars == 5000


# ============================================================================
# 4. ToolExecutor — 单工具执行
# ============================================================================

class TestToolExecutorExecute:
    """ToolExecutor.execute() 测试。"""

    def test_execute_echo(self, full_registry):
        ex = ToolExecutor(full_registry)
        tc = ToolCall(name="echo", arguments={"message": "hello"}, tool_call_id="call_1")
        result = ex.execute(tc)
        assert result.error is False
        assert "hello" in result.content
        assert result.name == "echo"
        assert result.tool_call_id == "call_1"
        assert result.duration_ms >= 0

    def test_execute_add(self, full_registry):
        ex = ToolExecutor(full_registry)
        tc = ToolCall(name="add", arguments={"a": 3, "b": 7}, tool_call_id="call_2")
        result = ex.execute(tc)
        assert result.error is False
        assert "10" in result.content

    def test_execute_unknown_tool(self, simple_registry):
        ex = ToolExecutor(simple_registry)
        tc = ToolCall(name="nonexistent")
        result = ex.execute(tc)
        assert result.error is True
        assert "Unknown tool" in result.content or "nonexistent" in result.content

    def test_execute_tool_that_raises(self, full_registry):
        ex = ToolExecutor(full_registry)
        tc = ToolCall(name="raise_error")
        result = ex.execute(tc)
        assert result.error is True
        assert "boom" in result.content or "ValueError" in result.content

    def test_execute_measures_duration(self, full_registry):
        ex = ToolExecutor(full_registry)
        tc = ToolCall(name="echo", arguments={"message": "time test"})
        result = ex.execute(tc)
        assert result.duration_ms >= 0
        # 合理范围: 0-500ms
        assert result.duration_ms < 500

    def test_execute_returns_tool_result_type(self, full_registry):
        ex = ToolExecutor(full_registry)
        result = ex.execute(ToolCall(name="echo"))
        assert isinstance(result, ToolResult)

    def test_execute_dict_registry(self, simple_registry):
        ex = ToolExecutor(simple_registry)
        tc = ToolCall(name="echo", arguments={"message": "dict test"})
        result = ex.execute(tc)
        assert result.error is False
        assert "dict test" in result.content

    def test_execute_empty_result(self):
        reg = {"noop": lambda args: None}
        ex = ToolExecutor(reg)
        result = ex.execute(ToolCall(name="noop"))
        assert result.content == ""
        assert result.error is False


# ============================================================================
# 5. ToolExecutor — execute_batch (sequential)
# ============================================================================

class TestToolExecutorBatchSequential:
    """execute_batch(mode='sequential') 测试。"""

    def test_sequential_multiple_tools(self, full_registry):
        ex = ToolExecutor(full_registry)
        calls = [
            ToolCall(name="echo", arguments={"message": "a"}, tool_call_id="c1"),
            ToolCall(name="add", arguments={"a": 1, "b": 2}, tool_call_id="c2"),
        ]
        results = ex.execute_batch(calls, mode="sequential")
        assert len(results) == 2
        assert results[0].tool_call_id == "c1"
        assert results[1].tool_call_id == "c2"

    def test_sequential_order_preserved(self, full_registry):
        ex = ToolExecutor(full_registry)
        calls = [
            ToolCall(name="echo", arguments={"message": f"seq{i}"}, tool_call_id=f"c{i}")
            for i in range(5)
        ]
        results = ex.execute_batch(calls)
        assert len(results) == 5
        for i, r in enumerate(results):
            assert r.tool_call_id == f"c{i}"

    def test_sequential_error_handling(self, full_registry):
        ex = ToolExecutor(full_registry)
        calls = [
            ToolCall(name="echo", arguments={"message": "ok"}, tool_call_id="c1"),
            ToolCall(name="raise_error", tool_call_id="c2"),
            ToolCall(name="echo", arguments={"message": "recovered"}, tool_call_id="c3"),
        ]
        results = ex.execute_batch(calls)
        assert len(results) == 3
        assert results[0].error is False
        assert results[1].error is True
        assert results[2].error is False

    def test_sequential_empty_batch(self, full_registry):
        ex = ToolExecutor(full_registry)
        results = ex.execute_batch([])
        assert results == []

    def test_sequential_default_mode(self, full_registry):
        ex = ToolExecutor(full_registry)
        calls = [ToolCall(name="echo", tool_call_id="c1")]
        results = ex.execute_batch(calls)  # 默认 sequential
        assert len(results) == 1
        assert results[0].tool_call_id == "c1"


# ============================================================================
# 6. ToolExecutor — execute_batch (concurrent)
# ============================================================================

class TestToolExecutorBatchConcurrent:
    """execute_batch(mode='concurrent') 测试。"""

    def test_concurrent_basic(self, full_registry):
        ex = ToolExecutor(full_registry)
        calls = [
            ToolCall(name="echo", arguments={"message": f"n{i}"}, tool_call_id=f"c{i}")
            for i in range(3)
        ]
        results = ex.execute_batch(calls, mode="concurrent")
        assert len(results) == 3
        ids = [r.tool_call_id for r in results]
        assert set(ids) == {"c0", "c1", "c2"}

    def test_concurrent_order_preserved(self, full_registry):
        ex = ToolExecutor(full_registry)
        calls = [
            ToolCall(name="echo", arguments={"message": f"i{i}"}, tool_call_id=f"c{i}")
            for i in range(10)
        ]
        results = ex.execute_batch(calls, mode="concurrent")
        assert len(results) == 10
        for i, r in enumerate(results):
            assert r.tool_call_id == f"c{i}"

    def test_concurrent_with_errors(self, full_registry):
        ex = ToolExecutor(full_registry)
        calls = [
            ToolCall(name="echo", arguments={"message": "ok"}, tool_call_id="c0"),
            ToolCall(name="raise_error", tool_call_id="c1"),
            ToolCall(name="add", arguments={"a": 1, "b": 1}, tool_call_id="c2"),
        ]
        results = ex.execute_batch(calls, mode="concurrent")
        assert len(results) == 3
        assert results[1].error is True
        assert results[0].error is False
        assert results[2].error is False

    def test_concurrent_custom_max_workers(self, full_registry):
        ex = ToolExecutor(full_registry, ToolExecutorConfig(max_concurrent=2))
        calls = [
            ToolCall(name="echo", arguments={"message": f"w{i}"}, tool_call_id=f"c{i}")
            for i in range(4)
        ]
        results = ex.execute_batch(calls, mode="concurrent")
        assert len(results) == 4

    def test_concurrent_single_tool(self, full_registry):
        ex = ToolExecutor(full_registry)
        calls = [ToolCall(name="echo", tool_call_id="only")]
        results = ex.execute_batch(calls, mode="concurrent")
        assert len(results) == 1
        assert results[0].tool_call_id == "only"

    def test_concurrent_empty_batch(self, full_registry):
        ex = ToolExecutor(full_registry)
        results = ex.execute_batch([], mode="concurrent")
        assert results == []


# ============================================================================
# 7. ToolExecutor — execute_async
# ============================================================================

class TestToolExecutorAsync:
    """execute_async() 测试。"""

    def test_async_basic(self, full_registry):
        ex = ToolExecutor(full_registry)
        calls = [
            ToolCall(name="echo", arguments={"message": "async1"}, tool_call_id="a1"),
            ToolCall(name="add", arguments={"a": 5, "b": 3}, tool_call_id="a2"),
        ]
        results = ex.execute_async(calls)
        assert len(results) == 2
        assert results[0].tool_call_id == "a1"
        assert results[1].tool_call_id == "a2"

    def test_async_order_preserved(self, full_registry):
        ex = ToolExecutor(full_registry)
        calls = [
            ToolCall(name="echo", tool_call_id=f"a{i}")
            for i in range(5)
        ]
        results = ex.execute_async(calls)
        assert len(results) == 5
        for i, r in enumerate(results):
            assert r.tool_call_id == f"a{i}"

    def test_async_with_error(self, full_registry):
        ex = ToolExecutor(full_registry)
        calls = [
            ToolCall(name="echo", tool_call_id="ok"),
            ToolCall(name="raise_error", tool_call_id="err"),
        ]
        results = ex.execute_async(calls)
        assert results[0].error is False
        assert results[1].error is True

    def test_async_empty(self, full_registry):
        ex = ToolExecutor(full_registry)
        results = ex.execute_async([])
        assert results == []


# ============================================================================
# 8. _call_tool — registry 适配
# ============================================================================

class TestCallTool:
    """_call_tool() 内部方法测试。"""

    def test_dispatch_registry(self, full_registry):
        ex = ToolExecutor(full_registry)
        result = ex._call_tool("echo", {"message": "dispatch"})
        assert "dispatch" in result

    def test_dict_registry(self, simple_registry):
        ex = ToolExecutor(simple_registry)
        result = ex._call_tool("echo", {"message": "dict"})
        assert "dict" in result

    def test_unknown_tool_raises(self, simple_registry):
        ex = ToolExecutor(simple_registry)
        with pytest.raises(ValueError, match="Unknown tool"):
            ex._call_tool("does_not_exist", {})

    def test_dict_registry_unknown_raises(self):
        ex = ToolExecutor({})
        with pytest.raises(ValueError):
            ex._call_tool("missing", {})


# ============================================================================
# 9. _measure_duration
# ============================================================================

class TestMeasureDuration:
    """_measure_duration() 测试。"""

    def test_basic(self, executor):
        result, duration = executor._measure_duration(lambda: 42)
        assert result == 42
        assert duration >= 0
        assert isinstance(duration, int)

    def test_with_sleep(self, executor):
        start = time.monotonic()
        result, duration = executor._measure_duration(time.sleep, 0.05)
        elapsed = time.monotonic() - start
        assert result is None
        assert duration >= 40  # 至少 40ms
        assert duration < 200   # 不会太久

    def test_with_kwargs(self, executor):
        def greet(name, greeting="hello"):
            return f"{greeting}, {name}"
        result, duration = executor._measure_duration(greet, "World", greeting="hi")
        assert result == "hi, World"


# ============================================================================
# 10. _truncate — 输出截断
# ============================================================================

class TestTruncate:
    """_truncate() 测试。"""

    def test_no_truncation_needed(self, full_registry):
        ex = ToolExecutor(full_registry, ToolExecutorConfig(output_max_chars=1000))
        short = "hello"
        assert ex._truncate(short) == short

    def test_truncation(self, full_registry):
        ex = ToolExecutor(full_registry, ToolExecutorConfig(output_max_chars=50))
        long_content = "X" * 200
        result = ex._truncate(long_content)
        assert "[truncated:" in result
        assert "200 chars total" in result
        assert "50]" in result

    def test_truncation_boundary(self, full_registry):
        ex = ToolExecutor(full_registry, ToolExecutorConfig(output_max_chars=100))
        exact = "Y" * 100
        assert ex._truncate(exact) == exact

    def test_truncation_with_persist(self, full_registry):
        ex = ToolExecutor(full_registry, ToolExecutorConfig(
            output_max_chars=10,
            persist_large_results=True,
        ))
        result = ex._truncate("A" * 50)
        assert len(result) > 10  # 截断 + 标记 > 10


# ============================================================================
# 11. _enforce_turn_budget
# ============================================================================

class TestEnforceTurnBudget:
    """_enforce_turn_budget() 测试。"""

    def test_within_budget(self, full_registry):
        ex = ToolExecutor(full_registry, ToolExecutorConfig(turn_budget_chars=10000))
        results = [
            ToolResult(name="r1", content="A" * 100),
            ToolResult(name="r2", content="B" * 100),
        ]
        ex._enforce_turn_budget(results)
        assert len(results[0].content) == 100
        assert len(results[1].content) == 100

    def test_exceeds_budget(self, full_registry):
        ex = ToolExecutor(full_registry, ToolExecutorConfig(turn_budget_chars=250))
        results = [
            ToolResult(name="r1", content="A" * 100),
            ToolResult(name="r2", content="B" * 100),
            ToolResult(name="r3", content="C" * 100),
        ]
        ex._enforce_turn_budget(results)
        assert "[turn budget exceeded]" in results[2].content
        # 前两个完整,第三个被截断
        assert len(results[0].content) == 100
        assert len(results[1].content) == 100
        assert len(results[2].content) < 100

    def test_empty_results(self, full_registry):
        ex = ToolExecutor(full_registry)
        ex._enforce_turn_budget([])  # 不抛异常

    def test_budget_zero(self, full_registry):
        ex = ToolExecutor(full_registry, ToolExecutorConfig(turn_budget_chars=0))
        results = [ToolResult(name="x", content="any")]
        ex._enforce_turn_budget(results)
        assert "[turn budget exceeded]" in results[0].content


# ============================================================================
# 12. Timeout 处理
# ============================================================================

class TestTimeout:
    """超时处理测试。"""

    def test_concurrent_timeout(self, full_registry):
        config = ToolExecutorConfig(default_timeout=0.1, max_concurrent=2)
        ex = ToolExecutor(full_registry, config)
        # slow 工具 sleep 2秒,超时 0.1秒
        calls = [ToolCall(name="slow", arguments={"seconds": 2}, tool_call_id="slow1")]
        results = ex.execute_batch(calls, mode="concurrent")
        assert len(results) == 1
        assert results[0].error is True
        assert "Timeout" in results[0].content or "timeout" in results[0].content.lower()


# ============================================================================
# 13. 并发执行顺序保证
# ============================================================================

class TestConcurrentOrder:
    """并发执行顺序保证测试。"""

    def test_order_with_varying_speeds(self, full_registry):
        """即使工具执行速度不同,结果顺序应与输入一致。"""
        ex = ToolExecutor(full_registry, ToolExecutorConfig(max_concurrent=4))
        calls = [
            ToolCall(name="slow", arguments={"seconds": 0.15}, tool_call_id="slow"),
            ToolCall(name="echo", arguments={"message": "fast"}, tool_call_id="fast"),
            ToolCall(name="echo", arguments={"message": "instant"}, tool_call_id="inst"),
        ]
        results = ex.execute_batch(calls, mode="concurrent")
        assert len(results) == 3
        assert results[0].tool_call_id == "slow"
        assert results[1].tool_call_id == "fast"
        assert results[2].tool_call_id == "inst"

    def test_all_results_present(self, full_registry):
        """所有结果都返回,无遗漏。"""
        ex = ToolExecutor(full_registry, ToolExecutorConfig(max_concurrent=2))
        n = 20
        calls = [
            ToolCall(name="echo", arguments={"message": str(i)}, tool_call_id=f"c{i}")
            for i in range(n)
        ]
        results = ex.execute_batch(calls, mode="concurrent")
        assert len(results) == n
        ids = [r.tool_call_id for r in results]
        assert ids == [f"c{i}" for i in range(n)]

    def test_mixed_tools_concurrent(self, full_registry):
        """混合工具类型并发执行。"""
        ex = ToolExecutor(full_registry)
        calls = [
            ToolCall(name="echo", arguments={"message": "a"}, tool_call_id="e0"),
            ToolCall(name="add", arguments={"a": 10, "b": 20}, tool_call_id="a0"),
            ToolCall(name="echo", arguments={"message": "b"}, tool_call_id="e1"),
            ToolCall(name="add", arguments={"a": 30, "b": 40}, tool_call_id="a1"),
        ]
        results = ex.execute_batch(calls, mode="concurrent")
        assert len(results) == 4
        assert results[0].tool_call_id == "e0"
        assert results[1].tool_call_id == "a0"
        assert results[2].tool_call_id == "e1"
        assert results[3].tool_call_id == "a1"


# ============================================================================
# 14. 边缘情况
# ============================================================================

class TestEdgeCases:
    """边缘情况测试。"""

    def test_tool_returns_dict(self):
        reg = {"json_tool": lambda args: {"status": "ok", "data": [1, 2]}}
        ex = ToolExecutor(reg)
        result = ex.execute(ToolCall(name="json_tool"))
        assert result.error is False
        parsed = json.loads(result.content)
        assert parsed["status"] == "ok"

    def test_tool_returns_list(self):
        reg = {"list_tool": lambda args: ["a", "b", "c"]}
        ex = ToolExecutor(reg)
        result = ex.execute(ToolCall(name="list_tool"))
        assert result.error is False
        parsed = json.loads(result.content)
        assert parsed == ["a", "b", "c"]

    def test_tool_returns_none(self):
        reg = {"none_tool": lambda args: None}
        ex = ToolExecutor(reg)
        result = ex.execute(ToolCall(name="none_tool"))
        assert result.content == ""
        assert result.error is False

    def test_tool_returns_number(self):
        reg = {"num_tool": lambda args: 42}
        ex = ToolExecutor(reg)
        result = ex.execute(ToolCall(name="num_tool"))
        assert "42" in result.content

    def test_tool_returns_boolean(self):
        reg = {"bool_tool": lambda args: True}
        ex = ToolExecutor(reg)
        result = ex.execute(ToolCall(name="bool_tool"))
        assert "True" in result.content

    def test_execute_batch_with_turn_budget(self, full_registry):
        """批量执行时 turn_budget 被强制执行。"""
        config = ToolExecutorConfig(
            turn_budget_chars=350,
            output_max_chars=100000,
        )
        ex = ToolExecutor(full_registry, config)
        calls = [
            ToolCall(name="big_output", arguments={"size": 500}, tool_call_id=f"c{i}")
            for i in range(5)
        ]
        results = ex.execute_batch(calls)
        total_chars = sum(len(r.content) for r in results)
        # 总字符数应 <= budget + truncation marker overhead
        assert total_chars <= 500

    def test_executor_clears_buffer_each_batch(self, full_registry):
        """每次 execute_batch 清空 results buffer。"""
        ex = ToolExecutor(full_registry, ToolExecutorConfig(turn_budget_chars=100))
        r1 = ex.execute_batch([ToolCall(name="echo", arguments={"message": "A" * 50})])
        r2 = ex.execute_batch([ToolCall(name="echo", arguments={"message": "B" * 50})])
        # 第二次不应受第一次影响
        assert "echo: B" in r2[0].content

    def test_execute_with_special_characters(self):
        reg = {"special": lambda args: f"<script>alert('{args.get('x', '')}')</script>"}
        ex = ToolExecutor(reg)
        result = ex.execute(ToolCall(name="special", arguments={"x": "hello"}))
        assert result.error is False
        assert "hello" in result.content

    def test_concurrent_single_worker(self, full_registry):
        """max_concurrent=1 时仍使用并发模式但单线程。"""
        ex = ToolExecutor(full_registry, ToolExecutorConfig(max_concurrent=1))
        calls = [
            ToolCall(name="echo", arguments={"message": f"s{i}"}, tool_call_id=f"c{i}")
            for i in range(3)
        ]
        results = ex.execute_batch(calls, mode="concurrent")
        assert len(results) == 3

    def test_execute_async_returns_tool_results(self, full_registry):
        """execute_async 返回的都是 ToolResult 实例。"""
        ex = ToolExecutor(full_registry)
        calls = [ToolCall(name="echo", tool_call_id="a1")]
        results = ex.execute_async(calls)
        assert all(isinstance(r, ToolResult) for r in results)
