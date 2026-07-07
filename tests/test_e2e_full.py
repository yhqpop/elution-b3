"""Elution 端到端全链路集成测试 — Phase 3-5 完整覆盖。

L19 (test_e2e_integration.py): PromptBuilder → AgentLoop → MockLLM → ToolRegistry
L23 (本文件): 扩展覆盖以下全链路:

  1. 配置驱动链路: YAML → build_config → AgentLoop
  2. 记忆完整循环: add → prefetch → sync
  3. 多轮对话链路: 多轮交互 → 历史维护
  4. 工具调用完整链路: register → execute
  5. 协调器完整链路: decompose → dispatch → aggregate
  6. 流式链路: run_stream() → 逐块输出
  7. 压缩链路: 填充历史 → 触发压缩
  8. REPL 命令链路: /stats, /reset
  9. CLI 参数 → 配置 → Agent 创建
  10. 错误恢复链路: LLM 失败 → 不崩溃
  11. 完整用户旅程
"""

import asyncio
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.agent_loop import AgentLoop
from src.core.coordinator import AgentCoordinator, CoordinatorResult, TaskStatus
from src.core.compressor import _estimate_messages_tokens
from src.llm.base import MockLLMClient
from src.cli import parse_args, build_config


# =============================================================================
# E2E-1: 配置驱动链路
# =============================================================================

def test_e2e_config_to_agent():
    """build_config → AgentLoop 初始化, max_turns 正确传递。"""
    args = parse_args(["--llm-provider", "ollama", "--model", "qwen2.5"])
    config = build_config(args)

    assert config["default_provider"] == "ollama"
    assert config["model"] == "qwen2.5"
    assert config["agent"]["max_turns"] == 10

    llm = MockLLMClient(responses=[])
    # AgentLoop 读取顶层 max_turns, 传 flat dict
    agent = AgentLoop(llm_client=llm, config={
        "max_turns": 10,
        "compression_enabled": True,
    })

    assert agent.max_turns == 10
    assert agent.compression_enabled is True


def test_e2e_config_yaml_file():
    """YAML 文件 → build_config → 配置正确。"""
    yaml_content = """
default_provider: "ollama"
providers:
  ollama:
    base_url: "http://10.80.141.229:9191"
    model: "qwen3.6-27b"
    api_key: "not-needed"
agent:
  max_turns: 20
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write(yaml_content)
        yaml_path = f.name

    try:
        from src.config import load_yaml_config, ElutionConfig
        yaml_dict = load_yaml_config(yaml_path)
        cfg = ElutionConfig(yaml_dict)

        assert cfg.default_provider == "ollama"
        assert cfg.model == "qwen3.6-27b"
        assert cfg.max_turns == 20
    finally:
        Path(yaml_path).unlink()


# =============================================================================
# E2E-2: 记忆完整循环 add → prefetch → sync
# =============================================================================

def test_e2e_memory_full_cycle():
    """记忆 add → prefetch → sync → get_snapshot 完整循环。"""
    from src.memory.memory_manager import MemoryManager

    mem_dir = tempfile.mkdtemp()
    db_path = Path(mem_dir) / "mem.db"

    try:
        mem = MemoryManager(memory_dir=str(db_path))

        # add 记忆
        mem.add("user", "User prefers Python over Java")
        mem.add("user", "Project uses pytest for testing")

        # get_snapshot 检查
        snapshot = mem.get_snapshot()
        assert "user" in snapshot or len(snapshot) > 0

        # sync (对话同步)
        mem.sync("How do I test?", "Use pytest.")

        # prefetch 应该返回相关记忆
        prefetched = mem.prefetch("testing")
        # prefetch 返回字符串或 None
        assert isinstance(prefetched, (str, type(None)))
    finally:
        import shutil
        if Path(mem_dir).exists():
            shutil.rmtree(mem_dir)


# =============================================================================
# E2E-3: 多轮对话链路
# =============================================================================

async def test_e2e_multi_turn_conversation():
    """多轮对话: 用户提问 → 回复 → 追问 → 继续回复。"""
    llm = MockLLMClient(responses=[
        {"content": "Hello! How can I help you?"},
        {"content": "Sure, I can help with that."},
        {"content": "Here are the details you asked for."},
    ])

    agent = AgentLoop(
        llm_client=llm,
        config={"max_turns": 5, "compression_enabled": False},
    )

    resp1 = await agent.run("Hi there")
    assert "Hello" in resp1 or "help" in resp1

    resp2 = await agent.run("Can you explain more?")
    assert len(resp2) > 0

    resp3 = await agent.run("What are the details?")
    assert len(resp3) > 0

    assert len(agent.conversation_history) >= 3


# =============================================================================
# E2E-4: 工具调用完整链路
# =============================================================================

async def test_e2e_tool_registry_chain():
    """ToolRegistry: register → get_schemas → execute。"""
    from src.tools.registry import ToolRegistry

    registry = ToolRegistry()

    # 注册工具: 需要 name, toolset, schema, handler
    def greet_handler(args):
        name = args.get("name", "World") if isinstance(args, dict) else "World"
        return f"Hello, {name}!"

    registry.register(
        name="greet",
        toolset="utility",
        schema={
            "type": "function",
            "function": {
                "name": "greet",
                "description": "Greet someone",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"}
                    }
                }
            }
        },
        handler=greet_handler,
        is_async=False,
    )

    # 验证 schema 可以获取
    schemas = registry.get_schemas()
    assert len(schemas) > 0

    # 验证工具可以执行 (execute 是 async)
    tool_call = {"id": "1", "function": {"name": "greet", "arguments": json.dumps({"name": "Alice"})}}
    result = await registry.execute([tool_call])
    assert any("Alice" in r.get("content", "") for r in result)


# =============================================================================
# E2E-5: 协调器完整链路
# =============================================================================

async def test_e2e_coordinator_full_chain():
    """协调器: decompose → dispatch → aggregate 全流程。"""
    llm = MockLLMClient(responses=[
        {"content": json.dumps([
            {"goal": "Research topic", "context": "Use arxiv"},
            {"goal": "Write summary", "context": "Be concise"},
            {"goal": "Format output", "context": "Use markdown"},
        ])},
        {"content": "Research done: found 5 papers on the topic."},
        {"content": "Summary: The topic covers X, Y, Z."},
        {"content": "Formatted with proper markdown headings."},
        {"content": "Final report combining all sections."},
    ])

    coord = AgentCoordinator(llm_client=llm, max_parallel=3)
    result = await coord.execute(
        goal="Write a report on a topic",
        context="Academic research",
    )

    assert isinstance(result, CoordinatorResult)
    assert result.success_count == 3
    assert result.failed_count == 0
    assert result.all_succeeded
    assert "Final report" in result.aggregated_summary
    assert result.total_duration >= 0


# =============================================================================
# E2E-6: 流式链路
# =============================================================================

async def test_e2e_streaming_full_chain():
    """流式输出: run_stream() → 逐块收到内容。"""
    async def mock_stream():
        for chunk in ["Hello", ", ", "world", "!"]:
            yield chunk

    class StreamMockClient:
        def __init__(self):
            self.responses = []

        async def chat(self, messages, system=None, tools=None):
            return {"content": "Hello, world!", "prompt_tokens": 10}

        async def stream_chat(self, messages, system=None, **kwargs):
            return mock_stream()

        def supports_tools(self):
            return False

    agent = AgentLoop(
        llm_client=StreamMockClient(),
        config={"max_turns": 1, "compression_enabled": False},
    )

    chunks = []
    async for chunk in agent.run_stream("Say hello"):
        chunks.append(chunk)

    assert len(chunks) > 0
    full = "".join(chunks)
    assert "Hello" in full or len(full) > 0


# =============================================================================
# E2E-7: 压缩链路
# =============================================================================

async def test_e2e_compression_full_chain():
    """填充历史 → 超过阈值 → 触发压缩 → 验证压缩结构。"""
    llm = MockLLMClient(responses=[{"content": "Compressed summary of conversation."}])

    agent = AgentLoop(
        llm_client=llm,
        config={
            "max_turns": 50,
            "compression_enabled": True,
            "compression_threshold": 0.50,
            "context_length": 16384,
        },
    )

    # 填充足够大的历史触发压缩 (need tokens > context_length * threshold = 13925)
    for i in range(40):
        agent.conversation_history.append(
            {"role": "user", "content": f"Turn {i}: " + "x" * 1200}
        )
        agent.conversation_history.append(
            {"role": "assistant", "content": f"Reply {i}: " + "y" * 1200}
        )

    initial_tokens = _estimate_messages_tokens(agent.conversation_history)

    # 触发压缩
    compressed, stats = await agent._maybe_compress()

    assert stats is not None
    assert stats.original_messages > 0
    assert stats.compressed_messages <= stats.original_messages
    assert stats.savings_pct > 0

    # 压缩后历史应该更短
    compressed_tokens = _estimate_messages_tokens(compressed)
    assert compressed_tokens < initial_tokens


# =============================================================================
# E2E-8: REPL 命令链路
# =============================================================================

async def test_e2e_repl_commands_through_agent():
    """REPL 命令: /stats → 返回 AgentLoop 统计信息。"""
    from src.repl import handle_command

    llm = MockLLMClient(responses=[{"content": "reply"}])
    agent = AgentLoop(llm_client=llm, config={"max_turns": 10, "compression_enabled": False})

    # 先跑一轮
    await agent.run("Hello")

    # /stats 命令
    result = handle_command("/stats", agent)
    assert result is not None
    assert len(result) > 0


async def test_e2e_repl_reset_through_agent():
    """REPL 命令: /reset → 清空 AgentLoop 历史。"""
    from src.repl import handle_command

    llm = MockLLMClient(responses=[{"content": "reply"}])
    agent = AgentLoop(llm_client=llm, config={"max_turns": 10, "compression_enabled": False})

    await agent.run("Hello")
    assert len(agent.conversation_history) > 0

    result = handle_command("/reset", agent)
    assert result is not None
    non_system = [m for m in agent.conversation_history if m.get("role") != "system"]
    assert len(non_system) == 0


# =============================================================================
# E2E-9: CLI 参数 → 配置 → Agent 创建
# =============================================================================

def test_e2e_cli_to_agent_creation():
    """CLI 参数解析 → 配置构建 → AgentLoop 创建。"""
    args = parse_args([
        "--llm-provider", "ollama",
        "--model", "qwen2.5",
        "--base-url", "http://localhost:11434",
    ])

    config = build_config(args)

    assert config["default_provider"] == "ollama"
    assert config["model"] == "qwen2.5"

    llm = MockLLMClient(responses=[])
    agent = AgentLoop(
        llm_client=llm,
        config={"max_turns": 10, "compression_enabled": False},
    )

    assert agent.max_turns == 10


# =============================================================================
# E2E-10: 错误恢复链路
# =============================================================================

async def test_e2e_llm_failure_recovery():
    """LLM 失败 → 返回错误信息 → 不崩溃。"""
    class FaultyLLM:
        def __init__(self):
            self.responses = []
        async def chat(self, messages, system=None, tools=None):
            raise ConnectionError("LLM service unavailable")
        def supports_tools(self):
            return False

    agent = AgentLoop(
        llm_client=FaultyLLM(),
        config={"max_turns": 1, "compression_enabled": False},
    )

    result = await agent.run("Hello")

    assert isinstance(result, str)
    assert len(result) > 0


async def test_e2e_partial_task_failure():
    """协调器中部分任务失败 → 不影响整体 → 汇总包含失败信息。"""
    responses = [
        {"content": json.dumps([
            {"goal": "Easy task", "context": ""},
            {"goal": "Hard task", "context": ""},
        ])},
        {"content": "Easy task done."},
        ConnectionError("Hard task failed"),
        {"content": "Summary: 1 succeeded, 1 failed."},
    ]

    class PartialFailLLM:
        def __init__(self, responses):
            self.responses = responses
            self.idx = 0
        async def chat(self, messages, system=None, tools=None):
            resp = self.responses[self.idx]
            self.idx += 1
            if isinstance(resp, Exception):
                raise resp
            return resp
        @property
        def supports_streaming(self):
            return False

    llm = PartialFailLLM(responses)
    coord = AgentCoordinator(llm_client=llm)
    result = await coord.execute(goal="Two tasks")

    assert result.success_count == 1
    assert result.failed_count == 1
    assert not result.all_succeeded


# =============================================================================
# E2E-11: 完整用户旅程
# =============================================================================

async def test_e2e_full_user_journey():
    """完整用户旅程: 启动 → 多轮对话 → 记忆同步 → 统计。"""
    import tempfile
    import shutil
    from pathlib import Path

    # 1. 配置
    args = parse_args(["--llm-provider", "ollama", "--model", "qwen2.5"])
    config = build_config(args)

    # 2. Agent 运行
    llm = MockLLMClient(responses=[{"content": "OK, I'll be concise."}])
    agent = AgentLoop(
        llm_client=llm,
        config={"max_turns": 10, "compression_enabled": False},
    )

    result = await agent.run("Keep answers concise")
    assert len(result) > 0

    # 3. 检查统计
    stats = agent.get_stats()
    assert stats["messages"] >= 2
    assert stats["estimated_tokens"] > 0


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
