"""Runtime + Guardrails 端到端集成测试。

验证完整链路:
  RuntimeConfig -> AgentRuntime -> ToolRegister/Unregister/Execute -> Guardrails -> Stats

Runtime (12 测试):
  1. 创建 runtime
  2. 注册工具
  3. 注销工具
  4. 获取工具列表
  5. 构建系统提示
  6. 构建系统提示带自定义 message
  7. 对话压缩 (未达阈值)
  8. 对话压缩 (触发)
  9. 工具执行成功
  10. 工具执行未知工具
  11. process_turn 完整流程
  12. 统计信息

Guardrails (8 测试):
  13. 正常调用 allow
  14. 精确失败重复 warn
  15. 同工具失败 warn
  16. 幂等工具无进展 warn
  17. 精确失败 block (hard_stop)
  18. 同工具失败 halt (hard_stop)
  19. 幂等无进展 block (hard_stop)
  20. before_call/after_call 双钩子流程
"""

import asyncio
import json
import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)


# ============================================================================
# Runtime Tests
# ============================================================================

async def test_runtime_e2e_create():
    """创建 AgentRuntime 并验证默认配置。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    config = RuntimeConfig()
    runtime = AgentRuntime(config)

    assert runtime.config.model == "default"
    assert runtime.config.provider == "local"
    assert runtime.config.context_length == 131072
    assert runtime.config.max_turns == 100
    assert runtime.config.enable_guardrails is True
    assert runtime.config.enable_compression is True
    assert runtime.tool_count() == 0


async def test_runtime_e2e_register_tool():
    """Runtime 注册工具。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig())

    def echo_handler(args):
        return f"echo: {args.get('text', '')}"

    result = runtime.register_tool("echo", echo_handler, "回声工具", {
        "name": "echo",
        "description": "回声工具",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}}},
    })

    assert result is True
    assert runtime.tool_count() == 1
    tools = runtime.get_tools()
    assert "echo" in tools


async def test_runtime_e2e_unregister_tool():
    """Runtime 注销工具。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig())

    runtime.register_tool("temp", lambda a: "ok", "临时工具")
    assert runtime.tool_count() == 1

    result = runtime.unregister_tool("temp")
    assert result is True
    assert runtime.tool_count() == 0

    # 不存在的工具注销
    result = runtime.unregister_tool("nonexistent")
    assert result is False


async def test_runtime_e2e_get_tools():
    """Runtime 获取工具列表。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig())

    runtime.register_tool("tool_a", lambda a: "a", "工具 A")
    runtime.register_tool("tool_b", lambda a: "b", "工具 B")

    tools = runtime.get_tools()
    assert len(tools) == 2
    assert tools["tool_a"]["name"] == "tool_a"
    assert tools["tool_b"]["description"] == "工具 B"


async def test_runtime_e2e_build_system_prompt():
    """Runtime 构建系统提示。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig(model="test-model", provider="local"))
    runtime.register_tool("read_file", lambda a: "content", "读取文件")

    prompt = runtime.build_system_prompt()

    assert "Elution AI 代理" in prompt
    assert "read_file" in prompt
    assert "读取文件" in prompt
    assert "test-model" in prompt


async def test_runtime_e2e_build_system_prompt_custom():
    """Runtime 构建系统提示带自定义 message。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig())

    prompt = runtime.build_system_prompt(system_message="你是一个代码审查助手。")

    assert "代码审查助手" in prompt


async def test_runtime_e2e_compress_no_trigger():
    """Runtime 对话压缩 — 未达阈值不触发。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig(enable_compression=True))

    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]

    compressed, stats = runtime.compress_conversation(messages)

    assert len(compressed) == len(messages)
    assert stats["compressed"] is False
    assert stats["savings_pct"] == 0.0


async def test_runtime_e2e_compress_triggered():
    """Runtime 对话压缩 — 超过阈值触发。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    # 使用小上下文窗口以触发压缩
    config = RuntimeConfig(context_length=100, enable_compression=True)
    runtime = AgentRuntime(config)

    # 构造 50 条消息: head(3) + middle(27) + tail(20)，确保压缩有意义
    messages = []
    for i in range(50):
        role = "user" if i % 2 == 0 else "assistant"
        messages.append({"role": role, "content": "X" * 200})

    compressed, stats = runtime.compress_conversation(messages, current_tokens=5000)

    assert stats["compressed"] is True
    assert stats["original_messages"] == len(messages)
    assert stats["compressed_messages"] < stats["original_messages"]


async def test_runtime_e2e_compress_disabled():
    """Runtime 压缩关闭时不压缩。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    config = RuntimeConfig(enable_compression=False)
    runtime = AgentRuntime(config)

    messages = [{"role": "user", "content": "A" * 1000}]
    compressed, stats = runtime.compress_conversation(messages, current_tokens=5000)

    assert stats["compressed"] is False
    assert len(compressed) == len(messages)


async def test_runtime_e2e_execute_tool():
    """Runtime 执行工具。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig(tool_timeout=10))

    runtime.register_tool("add", lambda args: str(int(args["a"]) + int(args["b"])), "加法")

    result = runtime.execute_tool("add", {"a": "3", "b": "4"})
    assert result == "7"


async def test_runtime_e2e_execute_unknown_tool():
    """Runtime 执行未知工具 — 返回错误。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig())

    result = runtime.execute_tool("nonexistent", {"x": "1"})
    parsed = json.loads(result)
    assert "error" in parsed
    assert "未知工具" in parsed["error"]


async def test_runtime_e2e_process_turn():
    """Runtime process_turn 完整流程。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig(enable_compression=False, enable_guardrails=False))

    runtime.register_tool("echo", lambda args: args.get("text", ""), "回声")

    messages = []
    result = runtime.process_turn("执行 echo", messages)

    assert result["turn_number"] == 1
    assert "user_message" in result
    assert "assistant_response" in result
    assert "tool_calls" in result
    assert "tool_results" in result


async def test_runtime_e2e_stats():
    """Runtime 统计信息。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig())

    runtime.register_tool("greet", lambda a: "hello", "问候")
    runtime.execute_tool("greet", {})

    stats = runtime.stats()
    assert stats["turn_count"] == 0
    assert stats["tool_calls_made"] == 1
    assert stats["tool_count"] == 1
    assert "config" in stats
    assert stats["config"]["max_turns"] == 100


async def test_runtime_e2e_max_turns():
    """Runtime 超过最大轮数限制。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    config = RuntimeConfig(max_turns=1)
    runtime = AgentRuntime(config)

    messages = []
    runtime.process_turn("turn 1", messages)
    result = runtime.process_turn("turn 2", messages)

    assert result["turn_number"] == 2
    assert result.get("max_turns_reached") is True
    assert "最大对话轮数限制" in result["assistant_response"]


async def test_runtime_e2e_platform_detect():
    """Runtime 平台自动检测。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig, detect_platform

    platform = detect_platform()
    assert platform in ("wsl", "linux", "darwin", "win32")

    runtime = AgentRuntime(RuntimeConfig(platform=platform))
    assert runtime._platform == platform


async def test_runtime_e2e_tool_overwrite():
    """Runtime 覆盖已有工具。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig())

    runtime.register_tool("v1", lambda a: "version1", "v1")
    assert runtime.execute_tool("v1") == "version1"

    runtime.register_tool("v1", lambda a: "version2", "v2")
    assert runtime.execute_tool("v1") == "version2"
    assert runtime.tool_count() == 1


async def test_runtime_e2e_output_truncation():
    """Runtime 长输出自动截断。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig())

    long_content = "X" * 60000
    runtime.register_tool("long_output", lambda a: long_content, "长输出")

    result = runtime.execute_tool("long_output", {})
    assert "输出已截断" in result


async def test_runtime_e2e_create_factory():
    """Runtime create 工厂函数。"""
    from src.core.runtime import create_runtime

    runtime = create_runtime(model="gpt-4", provider="openai", max_turns=50)

    assert runtime.config.model == "gpt-4"
    assert runtime.config.provider == "openai"
    assert runtime.config.max_turns == 50


async def test_runtime_e2e_system_prompt_cache():
    """Runtime 系统提示缓存。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig())
    runtime.register_tool("tool_x", lambda a: "x", "工具 X")

    prompt1 = runtime.build_system_prompt()
    prompt2 = runtime.build_system_prompt()

    assert prompt1 == prompt2

    # 注册新工具后缓存失效
    runtime.register_tool("tool_y", lambda a: "y", "工具 Y")
    prompt3 = runtime.build_system_prompt()
    assert "tool_y" in prompt3


async def test_runtime_e2e_empty_compress():
    """Runtime 空消息压缩。"""
    from src.core.runtime import AgentRuntime, RuntimeConfig

    runtime = AgentRuntime(RuntimeConfig(enable_compression=True))

    compressed, stats = runtime.compress_conversation([])
    assert len(compressed) == 0
    assert stats["compressed"] is False
    assert stats["original_messages"] == 0


# ============================================================================
# Guardrails Tests
# ============================================================================

async def test_guardrail_e2e_allow():
    """Guardrails 正常调用返回 allow。"""
    from src.tools.guardrails import ToolCallGuardrailController, ToolCallGuardrailConfig

    controller = ToolCallGuardrailController(ToolCallGuardrailConfig())

    decision = controller.before_call("read_file", {"path": "/tmp/test.txt"})
    assert decision.action == "allow"
    assert decision.allows_execution is True


async def test_guardrail_e2e_exact_failure_warn():
    """Guardrails 精确失败重复触发 warn。"""
    from src.tools.guardrails import ToolCallGuardrailController, ToolCallGuardrailConfig

    config = ToolCallGuardrailConfig(exact_failure_warn_after=2)
    controller = ToolCallGuardrailController(config)

    # 第一次失败 — allow
    d1 = controller.after_call("web_search", {"query": "test"}, '{"error": "not found"}', failed=True)
    assert d1.action == "allow"

    # 第二次相同失败 — warn
    d2 = controller.after_call("web_search", {"query": "test"}, '{"error": "not found"}', failed=True)
    assert d2.action == "warn"
    assert d2.count == 2


async def test_guardrail_e2e_same_tool_failure_warn():
    """Guardrails 同工具不同参数失败触发 warn。"""
    from src.tools.guardrails import ToolCallGuardrailController, ToolCallGuardrailConfig

    config = ToolCallGuardrailConfig(same_tool_failure_warn_after=3)
    controller = ToolCallGuardrailController(config)

    for i in range(2):
        controller.after_call("terminal", {"command": f"cmd_{i}"}, '{"error": "fail"}', failed=True)

    d3 = controller.after_call("terminal", {"command": "cmd_2"}, '{"error": "fail"}', failed=True)
    assert d3.action == "warn"
    assert d3.count == 3


async def test_guardrail_e2e_idempotent_no_progress_warn():
    """Guardrails 幂等工具无进展触发 warn。"""
    from src.tools.guardrails import ToolCallGuardrailController, ToolCallGuardrailConfig

    config = ToolCallGuardrailConfig(no_progress_warn_after=2)
    controller = ToolCallGuardrailController(config)

    # 第一次 — allow
    d1 = controller.after_call("read_file", {"path": "/tmp/x"}, "same content", failed=False)
    assert d1.action == "allow"

    # 第二次相同结果 — warn
    d2 = controller.after_call("read_file", {"path": "/tmp/x"}, "same content", failed=False)
    assert d2.action == "warn"
    assert d2.code == "idempotent_no_progress_warning"


async def test_guardrail_e2e_exact_failure_block():
    """Guardrails 精确失败超过 block 阈值 (hard_stop)。"""
    from src.tools.guardrails import ToolCallGuardrailController, ToolCallGuardrailConfig

    config = ToolCallGuardrailConfig(
        hard_stop_enabled=True,
        exact_failure_block_after=3,
    )
    controller = ToolCallGuardrailController(config)

    # 积累 3 次精确失败
    for i in range(3):
        controller.after_call("terminal", {"command": "bad_cmd"}, '{"error": "fail"}', failed=True)

    # before_call 应该 block
    decision = controller.before_call("terminal", {"command": "bad_cmd"})
    assert decision.action == "block"
    assert decision.should_halt is True


async def test_guardrail_e2e_same_tool_halt():
    """Guardrails 同工具失败超过 halt 阈值。"""
    from src.tools.guardrails import ToolCallGuardrailController, ToolCallGuardrailConfig

    config = ToolCallGuardrailConfig(
        hard_stop_enabled=True,
        same_tool_failure_halt_after=4,
    )
    controller = ToolCallGuardrailController(config)

    for i in range(3):
        controller.after_call("execute_code", {"code": f"bad_{i}"}, '{"error": "fail"}', failed=True)

    d4 = controller.after_call("execute_code", {"code": "bad_3"}, '{"error": "fail"}', failed=True)
    assert d4.action == "halt"
    assert d4.should_halt is True
    assert controller.halt_decision is not None


async def test_guardrail_e2e_idempotent_block():
    """Guardrails 幂等无进展超过 block 阈值。"""
    from src.tools.guardrails import ToolCallGuardrailController, ToolCallGuardrailConfig

    config = ToolCallGuardrailConfig(
        hard_stop_enabled=True,
        no_progress_block_after=3,
    )
    controller = ToolCallGuardrailController(config)

    # 积累 3 次相同结果
    for i in range(3):
        controller.after_call("search_files", {"pattern": "x"}, '{"matches": []}', failed=False)

    decision = controller.before_call("search_files", {"pattern": "x"})
    assert decision.action == "block"
    assert decision.code == "idempotent_no_progress_block"


async def test_guardrail_e2e_before_after_hook():
    """Guardrails before_call + after_call 双钩子流程。"""
    from src.tools.guardrails import ToolCallGuardrailController, ToolCallGuardrailConfig

    config = ToolCallGuardrailConfig(hard_stop_enabled=True, exact_failure_block_after=5)
    controller = ToolCallGuardrailController(config)

    # 正常流程: before -> execute -> after
    before = controller.before_call("read_file", {"path": "/tmp/a"})
    assert before.action == "allow"

    after = controller.after_call("read_file", {"path": "/tmp/a"}, "content here", failed=False)
    assert after.action == "allow"

    # 成功后不应 block
    before2 = controller.before_call("read_file", {"path": "/tmp/a"})
    assert before2.action == "allow"


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v", "--tb=short"]))
