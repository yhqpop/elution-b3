"""Elution 端到端集成测试 — Agent Loop + 工具 + 压缩。

测试矩阵:
  1. 简单对话 (无工具)
  2. 工具调用 (terminal, read_file, write_file, search_files)
  3. 多轮工具调用链
  4. 压缩触发 (模拟长上下文)
  5. 错误恢复 (LLM 报错 → 压缩重试)
  6. 轮次耗尽 + 压缩恢复
"""

import asyncio
import sys
import os
import json
import tempfile
from pathlib import Path

# 加入项目根目录 (src 的父目录,使 src 成为可导入包)
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

# ============================================================================
# Mock LLM
# ============================================================================

class MockLLM:
    """模拟 LLM 客户端，支持可编程响应序列。

    用法:
        llm = MockLLM(responses=[
            {"content": "", "tool_calls": [...]},  # 第一轮: 调用工具
            {"content": "Final answer.", "tool_calls": []},  # 第二轮: 最终回答
        ])
    """

    def __init__(self, responses=None, fail_count=0, summarize_fn=None):
        """
        Args:
            responses: 响应列表，按顺序消耗
            fail_count: 前 N 次调用抛出 413 错误 (测试压缩恢复)
            summarize_fn: 自定义摘要函数
        """
        self.responses = responses or [
            {"content": "Here is the answer.", "tool_calls": []}
        ]
        self.idx = 0
        self.fail_count = fail_count
        self.fail_remaining = fail_count
        self.summarize_fn = summarize_fn
        self.call_count = 0
        self.last_call_args = None

    async def chat(self, system=None, messages=None, tools=None):
        """模拟 chat 调用。"""
        self.call_count += 1
        self.last_call_args = {
            "system": system,
            "messages": messages,
            "tools": tools,
        }

        # 模拟 413 错误 (测试压缩恢复)
        if self.fail_remaining > 0:
            self.fail_remaining -= 1
            raise Exception("HTTP 413: payload too large (context length exceeded)")

        # 返回预设响应
        if self.idx < len(self.responses):
            resp = self.responses[self.idx]
            self.idx += 1
            return {
                "content": resp.get("content", ""),
                "tool_calls": resp.get("tool_calls", []),
                "prompt_tokens": len(str(messages)) // 4,  # 粗略估算
                "completion_tokens": len(resp.get("content", "")) // 4,
            }

        # 默认 fallback
        return {
            "content": "I have completed the task.",
            "tool_calls": [],
            "prompt_tokens": 100,
            "completion_tokens": 10,
        }

    async def summarize(self, text):
        """模拟摘要调用。"""
        if self.summarize_fn:
            return self.summarize_fn(text)
        return f"[summary: {len(text)} chars compressed]"

    def reset(self):
        """重置调用计数。"""
        self.idx = 0
        self.call_count = 0
        self.fail_remaining = self.fail_count


# ============================================================================
# 测试 1: 简单对话 (无工具)
# ============================================================================

async def test_simple_conversation():
    print("\n" + "=" * 60)
    print("TEST 1: 简单对话 (无工具)")
    print("=" * 60)

    from src.core.agent_loop import AgentLoop

    llm = MockLLM(responses=[
        {"content": "Hello! How can I help you today?", "tool_calls": []},
    ])

    loop = AgentLoop(
        llm_client=llm,
        config={
            "max_turns": 10,
            "context_length": 131_072,
            "compression_enabled": True,
        },
    )

    result = await loop.run("Hello, who are you?")

    assert llm.call_count == 1, f"Expected 1 LLM call, got {llm.call_count}"
    assert "Hello" in result, f"Response should contain greeting: {result[:50]}"

    stats = loop.get_stats()
    assert stats["messages"] >= 2, "Should have at least 2 messages in history"
    assert stats["compression_count"] == 0, "Short conversation should not trigger compression"

    print(f"  LLM calls: {llm.call_count}")
    print(f"  Response: {result[:80]}...")
    print(f"  Stats: {stats['messages']} messages, {stats['estimated_tokens']} tokens")
    print("  PASSED ✓")
    return True


# ============================================================================
# 测试 2: 工具调用 — terminal
# ============================================================================

async def test_tool_terminal():
    print("\n" + "=" * 60)
    print("TEST 2: 工具调用 — terminal")
    print("=" * 60)

    from src.core.agent_loop import AgentLoop

    tool_call_id = "call_test_terminal_001"

    llm = MockLLM(responses=[
        {
            "content": "",
            "tool_calls": [
                {
                    "id": tool_call_id,
                    "type": "function",
                    "function": {
                        "name": "terminal",
                        "arguments": json.dumps({"command": "echo 'Hello from Elution'"}),
                    },
                }
            ],
        },
        {
            "content": "The terminal command ran successfully and output: Hello from Elution",
            "tool_calls": [],
        },
    ])

    loop = AgentLoop(
        llm_client=llm,
        config={"max_turns": 10, "context_length": 131_072, "compression_enabled": False},
    )

    result = await loop.run("Run: echo 'Hello from Elution'")

    assert llm.call_count == 2, f"Expected 2 LLM calls, got {llm.call_count}"
    assert len(loop.conversation_history) >= 4, "Should have user + assistant + tool + assistant"

    print(f"  LLM calls: {llm.call_count}")
    print(f"  History messages: {len(loop.conversation_history)}")
    print(f"  Response: {result[:80]}...")
    print("  PASSED ✓")
    return True


# ============================================================================
# 测试 3: 工具调用链 — write_file → read_file
# ============================================================================

async def test_tool_chain_write_read():
    print("\n" + "=" * 60)
    print("TEST 3: 工具链 — write_file → read_file")
    print("=" * 60)

    from src.core.agent_loop import AgentLoop

    test_file = "/tmp/elution_integration_test.txt"
    test_content = "Line 1: Integration test\nLine 2: Data science\nLine 3: AI agents"

    llm = MockLLM(responses=[
        # Turn 1: write_file
        {
            "content": "",
            "tool_calls": [{
                "id": "call_write_001",
                "type": "function",
                "function": {
                    "name": "write_file",
                    "arguments": json.dumps({
                        "path": test_file,
                        "content": test_content,
                    }),
                },
            }],
        },
        # Turn 2: read_file
        {
            "content": "",
            "tool_calls": [{
                "id": "call_read_001",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": json.dumps({"path": test_file}),
                },
            }],
        },
        # Turn 3: final answer
        {
            "content": "I created a file with 3 lines and verified its contents.",
            "tool_calls": [],
        },
    ])

    loop = AgentLoop(
        llm_client=llm,
        config={"max_turns": 10, "context_length": 131_072, "compression_enabled": False},
    )

    result = await loop.run("Create a test file, then read it back")

    assert llm.call_count == 3, f"Expected 3 LLM calls, got {llm.call_count}"
    assert Path(test_file).exists(), f"Test file should exist: {test_file}"

    # 验证文件内容
    actual = Path(test_file).read_text()
    assert actual == test_content, f"File content mismatch"

    # 清理
    Path(test_file).unlink()

    print(f"  LLM calls: {llm.call_count}")
    print(f"  File created and read: OK")
    print(f"  Response: {result[:80]}...")
    print("  PASSED ✓")
    return True


# ============================================================================
# 测试 4: search_files
# ============================================================================

async def test_tool_search():
    print("\n" + "=" * 60)
    print("TEST 4: search_files")
    print("=" * 60)

    from src.core.agent_loop import AgentLoop

    llm = MockLLM(responses=[
        {
            "content": "",
            "tool_calls": [{
                "id": "call_search_001",
                "type": "function",
                "function": {
                    "name": "search_files",
                    "arguments": json.dumps({
                        "pattern": "*.py",
                        "target": "files",
                        "path": "src",
                        "limit": 5,
                    }),
                },
            }],
        },
        {
            "content": "Found 5 Python files in the src directory.",
            "tool_calls": [],
        },
    ])

    loop = AgentLoop(
        llm_client=llm,
        config={"max_turns": 10, "context_length": 131_072, "compression_enabled": False},
    )

    result = await loop.run("Search for Python files")

    assert llm.call_count == 2, f"Expected 2 LLM calls, got {llm.call_count}"

    print(f"  LLM calls: {llm.call_count}")
    print(f"  Response: {result[:80]}...")
    print("  PASSED ✓")
    return True


# ============================================================================
# 测试 5: 压缩触发
# ============================================================================

async def test_compression_trigger():
    print("\n" + "=" * 60)
    print("TEST 5: 压缩触发 (模拟长上下文)")
    print("=" * 60)

    from src.core.agent_loop import AgentLoop

    llm = MockLLM(responses=[
        {"content": "Done.", "tool_calls": []},
    ])

    loop = AgentLoop(
        llm_client=llm,
        config={
            "max_turns": 10,
            "context_length": 131_072,
            "compression_enabled": True,
            "compression_threshold": 0.50,
        },
    )

    # 注入长消息来模拟长上下文
    long_block = "x " * 5000  # 每段 ~10KB 文本
    for i in range(50):  # 总共 ~500KB 文本, 远超 65K token 阈值
        loop.conversation_history.append({
            "role": "user" if i % 2 == 0 else "assistant",
            "content": long_block,
        })

    loop.conversation_history.append({
        "role": "user",
        "content": "Final question after long conversation?",
    })

    stats_before = loop.get_stats()
    print(f"  Before: {stats_before['messages']} messages, ~{stats_before['estimated_tokens']} tokens")

    result = await loop.run("Final question after long conversation?")

    stats_after = loop.get_stats()
    print(f"  After:  {stats_after['messages']} messages, ~{stats_after['estimated_tokens']} tokens")
    print(f"  Compression count: {stats_after['compression_count']}")
    print(f"  Should compress: {stats_after['should_compress']}")

    assert stats_after["compression_count"] >= 1, "Long context should trigger compression"

    print("  PASSED ✓")
    return True


# ============================================================================
# 测试 6: 错误恢复 — 413 → 压缩重试
# ============================================================================

async def test_error_recovery_413():
    print("\n" + "=" * 60)
    print("TEST 6: 错误恢复 — 413 → 压缩重试")
    print("=" * 60)

    from src.core.agent_loop import AgentLoop

    # 前 2 次调用返回 413,第 3 次成功
    llm = MockLLM(
        responses=[
            {"content": "OK after compression.", "tool_calls": []},
        ],
        fail_count=2,
    )

    loop = AgentLoop(
        llm_client=llm,
        config={
            "max_turns": 10,
            "context_length": 131_072,
            "compression_enabled": True,
            "compression_threshold": 0.50,
        },
    )

    # 注入长上下文以触发压缩
    long_block = "y " * 3000
    for i in range(30):
        loop.conversation_history.append({
            "role": "user" if i % 2 == 0 else "assistant",
            "content": long_block,
        })

    result = await loop.run("Question after overflow?")

    print(f"  LLM calls: {llm.call_count}")
    print(f"  Compression count: {loop.get_stats()['compression_count']}")
    print(f"  Result: {result[:80]}...")

    assert llm.call_count >= 1, "Should have made at least 1 call"
    assert "error" not in result.lower() or "completed" in result.lower(), \
        f"Should recover from 413, got: {result[:100]}"

    print("  PASSED ✓")
    return True


# ============================================================================
# 测试 7: Registry 完整工具列表
# ============================================================================

async def test_registry_complete():
    print("\n" + "=" * 60)
    print("TEST 7: Registry 完整工具列表")
    print("=" * 60)

    from src.tools.registry import ToolRegistry

    reg = ToolRegistry(auto_load=True)
    names = reg.get_all_tool_names()
    schemas = reg.get_schemas()

    print(f"  注册工具 ({len(names)} 个): {names}")

    expected = ["terminal", "read_file", "write_file", "search_files", "patch", "web_search", "web_extract"]
    for tool_name in expected:
        assert tool_name in names, f"{tool_name} should be registered"

    assert len(names) >= 7, f"Should have at least 7 tools, got {len(names)}"
    assert len(schemas) >= 7, f"Should have at least 7 schemas"

    # 验证 schema 格式
    for schema in schemas:
        assert "function" in schema, "Schema should have 'function' key"
        assert "name" in schema["function"], "Function should have 'name'"
        assert "parameters" in schema["function"], "Function should have 'parameters'"

    print(f"  全部 {len(names)} 个工具 Schema 验证通过")
    print("  PASSED ✓")
    return True


# ============================================================================
# 测试 8: 端到端 — 多轮对话 + 工具 + 记忆
# ============================================================================

async def test_end_to_end_full():
    print("\n" + "=" * 60)
    print("TEST 8: 端到端 — 多轮对话 + 工具 + 记忆")
    print("=" * 60)

    from src.core.agent_loop import AgentLoop

    llm = MockLLM(responses=[
        # Round 1: 调用 terminal
        {"content": "", "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "terminal", "arguments": json.dumps({"command": "pwd"})},
        }]},
        {"content": "Current directory is /mnt/c/Users/t/Desktop/elution", "tool_calls": []},
        # Round 2: 调用 search_files
        {"content": "", "tool_calls": [{
            "id": "call_2",
            "type": "function",
            "function": {"name": "search_files", "arguments": json.dumps({
                "pattern": "*.py",
                "target": "files",
                "path": "src",
            })}},
        ],
        },
        {"content": "Found 12 Python files in the src directory.", "tool_calls": []},
        # Round 3: 简单回答
        {"content": "The Elution project has a well-structured codebase with core, memory, tools, and prompt modules.", "tool_calls": []},
    ])

    loop = AgentLoop(
        llm_client=llm,
        config={
            "max_turns": 10,
            "context_length": 131_072,
            "compression_enabled": True,
            "compression_threshold": 0.50,
        },
    )

    # Round 1
    r1 = await loop.run("What is my current directory?")
    print(f"  Round 1: {r1[:60]}...")

    # Round 2
    r2 = await loop.run("List all Python files in src/")
    print(f"  Round 2: {r2[:60]}...")

    # Round 3
    r3 = await loop.run("Describe the project structure")
    print(f"  Round 3: {r3[:60]}...")

    stats = loop.get_stats()
    print(f"\n  Final stats:")
    print(f"    Messages: {stats['messages']}")
    print(f"    Tokens: ~{stats['estimated_tokens']}")
    print(f"    Usage: {stats['usage_pct']:.1f}%")
    print(f"    Compressions: {stats['compression_count']}")

    assert llm.call_count == 5, f"Expected 5 LLM calls, got {llm.call_count}"
    assert stats["messages"] >= 8, "Should have significant conversation history"

    print("  PASSED ✓")
    return True


# ============================================================================
# 测试 9: Patch 工具 Agent Loop 集成
# ============================================================================

async def test_patch_integration():
    print("\n" + "=" * 60)
    print("TEST 9: Patch 工具 Agent Loop 集成")
    print("=" * 60)

    from src.core.agent_loop import AgentLoop
    import tempfile

    test_file = "/tmp/elution_patch_integration.py"
    original_content = 'def hello():\n    print("Hello")\n\ndef world():\n    print("World")\n'
    Path(test_file).write_text(original_content)

    llm = MockLLM(responses=[
        # Turn 1: patch REPLACE mode
        {
            "content": "",
            "tool_calls": [{
                "id": "call_patch_001",
                "type": "function",
                "function": {
                    "name": "patch",
                    "arguments": json.dumps({
                        "mode": "replace",
                        "path": test_file,
                        "old_string": 'print("Hello")',
                        "new_string": 'print("Hello from Elution v2")',
                    }),
                },
            }],
        },
        # Turn 2: read_file to verify
        {
            "content": "",
            "tool_calls": [{
                "id": "call_read_verify",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": json.dumps({"path": test_file}),
                },
            }],
        },
        # Turn 3: final answer
        {"content": "Successfully patched the file. 'Hello' replaced with 'Hello from Elution v2'.", "tool_calls": []},
    ])

    loop = AgentLoop(
        llm_client=llm,
        config={"max_turns": 10, "context_length": 131_072, "compression_enabled": False},
    )

    result = await loop.run("Patch the hello function to say 'Hello from Elution v2'")

    assert llm.call_count == 3, f"Expected 3 LLM calls, got {llm.call_count}"

    # 验证文件内容确实被修改
    patched_content = Path(test_file).read_text()
    assert "Hello from Elution v2" in patched_content, "File should contain patched content"
    assert 'print("Hello")' not in patched_content, "Old string should be gone"

    # 清理
    Path(test_file).unlink()

    print(f"  LLM calls: {llm.call_count}")
    print(f"  File patched: 'Hello' → 'Hello from Elution v2'")
    print(f"  Response: {result[:80]}...")
    print("  PASSED ✓")
    return True


# ============================================================================
# 测试 10: Web Search Agent Loop 集成
# ============================================================================

async def test_web_search_integration():
    print("\n" + "=" * 60)
    print("TEST 10: Web Search Agent Loop 集成")
    print("=" * 60)

    from src.core.agent_loop import AgentLoop

    llm = MockLLM(responses=[
        # Turn 1: web_search
        {
            "content": "",
            "tool_calls": [{
                "id": "call_web_001",
                "type": "function",
                "function": {
                    "name": "web_search",
                    "arguments": json.dumps({
                        "query": "Elution AI framework",
                        "limit": 3,
                    }),
                },
            }],
        },
        # Turn 2: final answer
        {"content": "I searched for 'Elution AI framework' and found relevant results.", "tool_calls": []},
    ])

    loop = AgentLoop(
        llm_client=llm,
        config={"max_turns": 10, "context_length": 131_072, "compression_enabled": False},
    )

    result = await loop.run("Search for 'Elution AI framework'")

    assert llm.call_count == 2, f"Expected 2 LLM calls, got {llm.call_count}"
    # 工具结果应该在历史中
    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    assert len(tool_msgs) >= 1, "Should have at least 1 tool result in history"

    print(f"  LLM calls: {llm.call_count}")
    print(f"  Tool results in history: {len(tool_msgs)}")
    print(f"  Response: {result[:80]}...")
    print("  PASSED ✓")
    return True


# ============================================================================
# 测试 11: Web Extract Agent Loop 集成
# ============================================================================

async def test_web_extract_integration():
    print("\n" + "=" * 60)
    print("TEST 11: Web Extract Agent Loop 集成")
    print("=" * 60)

    from src.core.agent_loop import AgentLoop

    llm = MockLLM(responses=[
        # Turn 1: web_extract
        {
            "content": "",
            "tool_calls": [{
                "id": "call_extract_001",
                "type": "function",
                "function": {
                    "name": "web_extract",
                    "arguments": json.dumps({
                        "url": "https://httpbin.org/html",
                        "max_length": 2000,
                    }),
                },
            }],
        },
        # Turn 2: final answer
        {"content": "I extracted the webpage content. It contains HTML sample text.", "tool_calls": []},
    ])

    loop = AgentLoop(
        llm_client=llm,
        config={"max_turns": 10, "context_length": 131_072, "compression_enabled": False},
    )

    result = await loop.run("Extract content from https://httpbin.org/html")

    assert llm.call_count == 2, f"Expected 2 LLM calls, got {llm.call_count}"
    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    assert len(tool_msgs) >= 1, "Should have at least 1 tool result in history"

    print(f"  LLM calls: {llm.call_count}")
    print(f"  Tool results in history: {len(tool_msgs)}")
    print(f"  Response: {result[:80]}...")
    print("  PASSED ✓")
    return True


# ============================================================================
# 测试 12: 全工具 E2E — 7 工具依次调用
# ============================================================================

async def test_all_tools_e2e():
    print("\n" + "=" * 60)
    print("TEST 12: 全工具 E2E — 7 工具依次调用链路")
    print("=" * 60)

    from src.core.agent_loop import AgentLoop

    test_file = "/tmp/elution_all_tools_e2e.txt"

    tool_sequence = [
        # 1. terminal — 创建测试目录
        {"name": "terminal", "args": {"command": f"mkdir -p /tmp/elution_e2e"}},
        # 2. write_file — 写入文件
        {"name": "write_file", "args": {"path": test_file, "content": "Line A\\nLine B\\nLine C"}},
        # 3. read_file — 读取文件
        {"name": "read_file", "args": {"path": test_file}},
        # 4. patch — 修改文件
        {"name": "patch", "args": {"mode": "replace", "path": test_file, "old_string": "Line B", "new_string": "Line B (patched)"}},
        # 5. search_files — 搜索文件
        {"name": "search_files", "args": {"pattern": "Line B", "target": "content", "path": "/tmp/elution_e2e", "limit": 5}},
        # 6. web_search — 网络搜索
        {"name": "web_search", "args": {"query": "Elution AI", "limit": 2}},
        # 7. terminal — 清理
        {"name": "terminal", "args": {"command": f"rm -rf /tmp/elution_e2e && rm -f {test_file}"}},
    ]

    # 构建响应序列: 每个工具调用后跟一次最终回答
    responses = []
    for i, tool in enumerate(tool_sequence):
        call_id = f"call_e2e_{i:03d}"
        responses.append({
            "content": "",
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "arguments": json.dumps(tool["args"]),
                },
            }],
        })

    # 最终回答
    responses.append({
        "content": "All 7 tools executed successfully in sequence.",
        "tool_calls": [],
    })

    llm = MockLLM(responses=responses)

    loop = AgentLoop(
        llm_client=llm,
        config={"max_turns": 20, "context_length": 131_072, "compression_enabled": False},
    )

    result = await loop.run("Execute all 7 tools in sequence: terminal, write_file, read_file, patch, search_files, web_search, terminal")

    # 验证
    expected_calls = len(tool_sequence) + 1  # 工具调用 + 最终回答
    assert llm.call_count == expected_calls, f"Expected {expected_calls} LLM calls, got {llm.call_count}"

    # 统计历史中的工具结果
    tool_results = [m for m in loop.conversation_history if m.get("role") == "tool"]
    assert len(tool_results) == len(tool_sequence), \
        f"Expected {len(tool_sequence)} tool results, got {len(tool_results)}"

    stats = loop.get_stats()

    print(f"\n  工具调用序列 ({len(tool_sequence)} 步):")
    for i, tool in enumerate(tool_sequence):
        print(f"    {i+1}. {tool['name']} ✓")

    print(f"\n  LLM 总调用: {llm.call_count}")
    print(f"  工具结果数: {len(tool_results)}")
    print(f"  对话消息数: {stats['messages']}")
    print(f"  Token 估算: ~{stats['estimated_tokens']}")
    print(f"  最终回复: {result[:80]}...")
    print("  PASSED ✓")
    return True


# ============================================================================
# 主测试运行器
# ============================================================================

async def run_all_tests():
    tests = [
        ("Registry 完整工具列表", test_registry_complete),
        ("简单对话 (无工具)", test_simple_conversation),
        ("工具调用 — terminal", test_tool_terminal),
        ("工具链 — write/read", test_tool_chain_write_read),
        ("search_files", test_tool_search),
        ("压缩触发 (长上下文)", test_compression_trigger),
        ("错误恢复 (413→压缩)", test_error_recovery_413),
        ("端到端 — 多轮对话", test_end_to_end_full),
        ("Patch 工具集成", test_patch_integration),
        ("Web Search 集成", test_web_search_integration),
        ("Web Extract 集成", test_web_extract_integration),
        ("全工具 E2E (7 工具)", test_all_tools_e2e),
    ]

    passed = 0
    failed = 0
    errors = []

    for name, test_fn in tests:
        try:
            result = await test_fn()
            if result:
                passed += 1
        except Exception as e:
            failed += 1
            errors.append((name, str(e)))
            print(f"  FAILED ✗: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 60)
    print(f"测试结果: {passed}/{passed + failed} 通过")
    if errors:
        print("\n失败详情:")
        for name, err in errors:
            print(f"  - {name}: {err}")
    print("=" * 60)

    return passed, failed


if __name__ == "__main__":
    print(f"工作目录: {PROJECT_ROOT}")
    print(f"Python: {sys.version}")

    # 清除旧的 pyc 缓存,确保加载最新代码
    import subprocess
    subprocess.run(["find", str(PROJECT_ROOT / "src"), "-name", "__pycache__", "-type", "d", "-exec", "rm", "-rf", "{}", "+"],
                   capture_output=True)

    result = asyncio.run(run_all_tests())
    sys.exit(0 if result[1] == 0 else 1)
