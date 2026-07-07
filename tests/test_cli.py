"""Elution CLI 测试套件 — CLI 交互入口模块测试。

测试矩阵:
  1. 参数解析: 各参数是否正常解析
  2. 配置构建: 命令行参数与 config 模块的集成
  3. MockLLMClient: 模拟 LLM 返回正确格式
  4. 内置命令: /exit, /reset, /stats, /memory, /help
  5. 非交互模式: 单次 prompt 执行
  6. 流式标志解析
"""

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

# 加入项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.cli import (
    parse_args,
    build_config,
    setup_logging,
)
from src.llm.base import MockLLMClient
from src.repl import handle_command


# =============================================================================
# 测试 1-7: 参数解析
# =============================================================================

def test_parse_args_defaults():
    """测试默认参数解析。"""
    args = parse_args([])
    assert args.config is None
    assert args.model is None
    assert args.memory_dir is None
    assert args.verbose is False
    assert args.interactive is False
    assert args.prompt is None
    assert args.mock is False
    assert args.stream is False


def test_parse_args_interactive():
    """测试 --interactive 标志。"""
    args = parse_args(["--interactive"])
    assert args.interactive is True

    args_short = parse_args(["-I"])
    assert args_short.interactive is True


def test_parse_args_prompt():
    """测试 --prompt 参数。"""
    args = parse_args(["--prompt", "你好世界"])
    assert args.prompt == "你好世界"

    args_short = parse_args(["-p", "测试消息"])
    assert args_short.prompt == "测试消息"


def test_parse_args_mock():
    """测试 --mock 标志。"""
    args = parse_args(["--mock"])
    assert args.mock is True


def test_parse_args_config():
    """测试 --config 参数。"""
    args = parse_args(["--config", "/path/to/config.yaml"])
    assert args.config == "/path/to/config.yaml"

    args_short = parse_args(["-c", "config.json"])
    assert args_short.config == "config.json"


def test_parse_args_model():
    """测试 --model 参数。"""
    args = parse_args(["--model", "gpt-4"])
    assert args.model == "gpt-4"


def test_parse_args_stream():
    """测试 --stream 标志。"""
    args = parse_args(["--stream"])
    assert args.stream is True

    args_default = parse_args([])
    assert args_default.stream is False


def test_parse_args_llm_provider():
    """测试 --llm-provider 参数。"""
    args = parse_args(["--llm-provider", "ollama"])
    assert args.llm_provider == "ollama"


def test_parse_args_api_key():
    """测试 --api-key 参数。"""
    args = parse_args(["--api-key", "sk-test-123"])
    assert args.api_key == "sk-test-123"


def test_parse_args_base_url():
    """测试 --base-url 参数。"""
    args = parse_args(["--base-url", "http://localhost:11434/v1"])
    assert args.base_url == "http://localhost:11434/v1"


# =============================================================================
# 测试 8-10: 配置构建
# =============================================================================

def test_build_config_with_provider():
    """测试 CLI 参数覆盖 provider。"""
    args = MagicMock(
        config=None,
        llm_provider="ollama",
        model="qwen2.5",
        api_key=None,
        base_url=None,
        max_tokens=None,
        temperature=None,
    )
    config = build_config(args)
    assert config["default_provider"] == "ollama"


def test_build_config_defaults():
    """测试不加载配置文件时的默认值。"""
    args = MagicMock(
        config=None,
        llm_provider=None,
        model=None,
        api_key=None,
        base_url=None,
        max_tokens=None,
        temperature=None,
    )
    config = build_config(args)
    assert config["default_provider"] == "openai"
    assert config["agent"]["context_length"] == 131072
    assert config["compression"]["enabled"] is True


def test_build_config_with_yaml():
    """测试 YAML 配置文件加载。"""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    ) as f:
        f.write("default_provider: openrouter\n")
        f.write("agent:\n  max_turns: 20\n")
        f.flush()
        config_path = f.name

    args = MagicMock(
        config=config_path,
        llm_provider=None,
        model=None,
        api_key=None,
        base_url=None,
        max_tokens=None,
        temperature=None,
    )
    config = build_config(args)
    assert config["default_provider"] == "openrouter"
    assert config["agent"]["max_turns"] == 20

    Path(config_path).unlink()


# =============================================================================
# 测试 11-13: MockLLMClient
# =============================================================================

def test_mockllm_client_chat():
    """测试 MockLLMClient chat 方法返回正确格式。"""
    llm = MockLLMClient(responses=[{"content": "测试回复"}])

    async def _run():
        result = await llm.chat(
            system="You are a test.",
            messages=[{"role": "user", "content": "Hi"}],
            tools=[],
        )
        return result

    result = asyncio.run(_run())
    assert result.content == "测试回复"
    assert result.finish_reason == "stop"
    assert result.usage is not None


def test_mockllm_client_custom_reply():
    """测试 MockLLMClient 自定义回复。"""
    llm = MockLLMClient(responses=[{"content": "自定义内容"}])

    async def _run():
        return await llm.chat()

    result = asyncio.run(_run())
    assert result.content == "自定义内容"


def test_mockllm_client_stream():
    """测试 MockLLMClient 流式输出。"""
    llm = MockLLMClient(responses=[{"content": "流式内容"}])

    async def collect():
        chunks = []
        async for chunk in llm.stream_chat(
            system="test",
            messages=[{"role": "user", "content": "hi"}],
        ):
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(collect())
    assert "".join(chunks) == "流式内容"


# =============================================================================
# 测试 14-19: 内置命令处理
# =============================================================================

def test_command_exit():
    """测试 /exit 命令返回 None (退出信号)。"""
    result = handle_command("/exit", MagicMock())
    assert result is None


def test_command_reset():
    """测试 /reset 命令清空 agent。"""
    agent = MagicMock()
    result = handle_command("/reset", agent)
    agent.reset.assert_called_once()
    assert "已重置" in result


def test_command_stats():
    """测试 /stats 命令显示会话统计。"""
    agent = MagicMock()
    agent.get_stats.return_value = {
        "messages": 10,
        "estimated_tokens": 500,
        "context_length": 131_072,
        "usage_pct": 0.38,
        "compression_count": 1,
        "should_compress": False,
    }
    result = handle_command("/stats", agent)
    assert "会话统计" in result
    assert "消息数" in result
    assert "10" in result


def test_command_memory():
    """测试 /memory 命令显示记忆快照。"""
    agent = MagicMock()
    agent.memory.get_snapshot.return_value = {
        "memory": "用户喜欢 Python 编程",
    }
    result = handle_command("/memory", agent)
    assert "记忆快照" in result or "没有记忆" in result


def test_command_help():
    """测试 /help 命令显示帮助信息。"""
    result = handle_command("/help", MagicMock())
    assert "/exit" in result
    assert "/reset" in result
    assert "/stats" in result
    assert "/memory" in result
    assert "/help" in result


# =============================================================================
# 测试 20: 日志配置
# =============================================================================

def test_setup_logging():
    """测试日志配置不报错。"""
    setup_logging(verbose=True)
    setup_logging(verbose=False)
    # 能正常运行即通过


# =============================================================================
# 测试 21: 综合集成 — MockLLMClient + AgentLoop
# =============================================================================

def test_integration_mock_agent_loop():
    """测试 MockLLMClient 与 AgentLoop 集成。"""
    from src.core.agent_loop import AgentLoop

    llm = MockLLMClient(responses=[{"content": "集成测试通过！"}])
    agent = AgentLoop(
        llm_client=llm,
        config={
            "max_turns": 10,
            "context_length": 131_072,
            "compression_enabled": False,
        },
    )

    async def _run():
        return await agent.run("集成测试问题")

    result = asyncio.run(_run())
    assert "集成测试通过" in result
    assert agent.get_stats()["messages"] >= 2


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
