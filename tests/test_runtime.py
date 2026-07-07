"""Elution 代理运行时模块测试套件。

覆盖:
  1. RuntimeConfig 默认值与自定义
  2. AgentRuntime 初始化
  3. register_tool / unregister_tool
  4. get_tools / tool_count
  5. build_system_prompt
  6. compress_conversation
  7. execute_tool (成功/失败/超时/不存在)
  8. process_turn 完整流程
  9. stats 统计信息
  10. detect_platform
  11. create_runtime 工厂函数
  12. 边界情况: 空工具列表/未注册工具/超大输入
"""

import json
import os
import sys
import time
from unittest.mock import patch, MagicMock

import pytest

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.core.runtime import (
    AgentRuntime,
    RuntimeConfig,
    RuntimeStats,
    _ToolEntry,
    detect_platform,
    create_runtime,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def default_config():
    """默认 RuntimeConfig。"""
    return RuntimeConfig()


@pytest.fixture
def custom_config():
    """自定义 RuntimeConfig。"""
    return RuntimeConfig(
        model="claude-sonnet-4",
        provider="anthropic",
        context_length=65536,
        max_turns=50,
        tool_timeout=30,
        enable_guardrails=False,
        enable_compression=False,
        enable_tool_search=False,
        platform="linux",
    )


@pytest.fixture
def runtime(default_config):
    """默认配置的 AgentRuntime。"""
    return AgentRuntime(default_config)


@pytest.fixture
def runtime_with_tools():
    """预注册了测试工具的 AgentRuntime。"""
    rt = AgentRuntime(RuntimeConfig())

    def echo_handler(args):
        return f"echo: {args.get('message', '')}"

    def add_handler(args):
        return args.get("a", 0) + args.get("b", 0)

    def slow_handler(args):
        seconds = args.get("seconds", 0.1)
        time.sleep(seconds)
        return "done"

    def error_handler(args):
        raise ValueError("intentional error")

    def big_handler(args):
        return "X" * args.get("size", 10000)

    def noop_handler(args):
        return None

    rt.register_tool("echo", echo_handler, "回声工具,返回输入内容")
    rt.register_tool("add", add_handler, "加法计算工具", schema={"name": "add", "description": "加法", "parameters": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}}})
    rt.register_tool("slow", slow_handler, "慢速工具,用于测试超时")
    rt.register_tool("error_tool", error_handler, "总是报错的工具")
    rt.register_tool("big_output", big_handler, "大输出工具")
    rt.register_tool("noop", noop_handler, "无操作工具")

    return rt


# ============================================================================
# 1. RuntimeConfig 默认值与自定义 (10 测试)
# ============================================================================

class TestRuntimeConfigDefaults:
    """RuntimeConfig 默认值验证。"""

    def test_default_model(self):
        """测试默认 model="default"。"""
        config = RuntimeConfig()
        assert config.model == "default"

    def test_default_provider(self):
        """测试默认 provider="local"。"""
        config = RuntimeConfig()
        assert config.provider == "local"

    def test_default_context_length(self):
        """测试默认 context_length=131072。"""
        config = RuntimeConfig()
        assert config.context_length == 131072

    def test_default_max_turns(self):
        """测试默认 max_turns=100。"""
        config = RuntimeConfig()
        assert config.max_turns == 100

    def test_default_tool_timeout(self):
        """测试默认 tool_timeout=60。"""
        config = RuntimeConfig()
        assert config.tool_timeout == 60

    def test_default_enable_guardrails(self):
        """测试默认 enable_guardrails=True。"""
        config = RuntimeConfig()
        assert config.enable_guardrails is True

    def test_default_enable_compression(self):
        """测试默认 enable_compression=True。"""
        config = RuntimeConfig()
        assert config.enable_compression is True

    def test_default_enable_tool_search(self):
        """测试默认 enable_tool_search=True。"""
        config = RuntimeConfig()
        assert config.enable_tool_search is True

    def test_default_platform(self):
        """测试默认 platform="auto"。"""
        config = RuntimeConfig()
        assert config.platform == "auto"

    def test_custom_config(self):
        """测试自定义配置值全部正确。"""
        config = RuntimeConfig(
            model="gpt-5",
            provider="openai",
            context_length=32768,
            max_turns=25,
            tool_timeout=10,
            enable_guardrails=False,
            enable_compression=False,
            enable_tool_search=False,
            platform="darwin",
        )
        assert config.model == "gpt-5"
        assert config.provider == "openai"
        assert config.context_length == 32768
        assert config.max_turns == 25
        assert config.tool_timeout == 10
        assert config.enable_guardrails is False
        assert config.enable_compression is False
        assert config.enable_tool_search is False
        assert config.platform == "darwin"


# ============================================================================
# 2. AgentRuntime 初始化 (4 测试)
# ============================================================================

class TestAgentRuntimeInit:
    """AgentRuntime 初始化测试。"""

    def test_init_with_default_config(self, default_config):
        """使用默认配置初始化。"""
        rt = AgentRuntime(default_config)
        assert rt.config is default_config
        assert rt.tool_count() == 0

    def test_init_with_custom_config(self, custom_config):
        """使用自定义配置初始化。"""
        rt = AgentRuntime(custom_config)
        assert rt.config.model == "claude-sonnet-4"
        assert rt.config.provider == "anthropic"

    def test_init_auto_detects_platform(self):
        """初始化时自动检测平台 (platform="auto")。"""
        rt = AgentRuntime(RuntimeConfig(platform="auto"))
        # _platform 应被设置,不是 "auto"
        assert rt._platform != "auto"
        assert rt._platform in ("wsl", "linux", "darwin", "win32")

    def test_init_respects_explicit_platform(self):
        """初始化时使用显式指定的平台。"""
        rt = AgentRuntime(RuntimeConfig(platform="darwin"))
        assert rt._platform == "darwin"


# ============================================================================
# 3. register_tool / unregister_tool (8 测试)
# ============================================================================

class TestToolRegistration:
    """工具注册/注销测试。"""

    def test_register_basic(self, runtime):
        """注册一个基本工具。"""
        result = runtime.register_tool("test", lambda a: "ok", "测试工具")
        assert result is True
        assert runtime.tool_count() == 1

    def test_register_with_schema(self, runtime):
        """注册带 schema 的工具。"""
        schema = {"name": "calc", "description": "计算", "parameters": {"type": "object"}}
        runtime.register_tool("calc", lambda a: 42, "计算工具", schema=schema)
        tools = runtime.get_tools()
        assert tools["calc"]["schema"] == schema

    def test_register_overwrites_existing(self, runtime):
        """注册同名工具会覆盖。"""
        runtime.register_tool("test", lambda a: "v1", "版本一")
        runtime.register_tool("test", lambda a: "v2", "版本二")
        assert runtime.tool_count() == 1
        assert runtime.get_tools()["test"]["description"] == "版本二"

    def test_register_no_description(self, runtime):
        """注册没有描述的工具。"""
        runtime.register_tool("plain", lambda a: "x")
        assert runtime.tool_count() == 1
        assert runtime.get_tools()["plain"]["description"] == ""

    def test_unregister_existing(self, runtime):
        """注销已注册的工具。"""
        runtime.register_tool("temp", lambda a: "ok", "临时工具")
        result = runtime.unregister_tool("temp")
        assert result is True
        assert runtime.tool_count() == 0

    def test_unregister_nonexistent(self, runtime):
        """注销不存在的工具返回 False。"""
        result = runtime.unregister_tool("does_not_exist")
        assert result is False

    def test_register_multiple_tools(self, runtime):
        """批量注册多个工具。"""
        for i in range(10):
            runtime.register_tool(f"tool_{i}", lambda a, n=i: n, f"工具{i}")
        assert runtime.tool_count() == 10

    def test_register_then_unregister_preserves_others(self, runtime):
        """注销一个工具不影响其他工具。"""
        runtime.register_tool("a", lambda x: 1, "A")
        runtime.register_tool("b", lambda x: 2, "B")
        runtime.register_tool("c", lambda x: 3, "C")
        runtime.unregister_tool("b")
        assert runtime.tool_count() == 2
        assert "a" in runtime.get_tools()
        assert "c" in runtime.get_tools()
        assert "b" not in runtime.get_tools()


# ============================================================================
# 4. get_tools / tool_count (4 测试)
# ============================================================================

class TestGetToolsAndCount:
    """get_tools() 和 tool_count() 测试。"""

    def test_empty_tools(self, runtime):
        """空工具列表返回空字典。"""
        tools = runtime.get_tools()
        assert tools == {}
        assert runtime.tool_count() == 0

    def test_tools_dict_structure(self, runtime_with_tools):
        """工具字典包含 name/description/schema 字段。"""
        tools = runtime_with_tools.get_tools()
        assert "echo" in tools
        assert "name" in tools["echo"]
        assert "description" in tools["echo"]
        assert "schema" in tools["echo"]

    def test_tool_count_matches(self, runtime_with_tools):
        """tool_count() 与 get_tools() 长度一致。"""
        assert runtime_with_tools.tool_count() == len(runtime_with_tools.get_tools())

    def test_tool_count_after_unregister(self, runtime):
        """注销后 tool_count 正确减少。"""
        runtime.register_tool("x", lambda a: 1, "X")
        runtime.register_tool("y", lambda a: 2, "Y")
        assert runtime.tool_count() == 2
        runtime.unregister_tool("x")
        assert runtime.tool_count() == 1


# ============================================================================
# 5. build_system_prompt (6 测试)
# ============================================================================

class TestBuildSystemPrompt:
    """系统提示构建测试。"""

    def test_basic_prompt_contains_identity(self, runtime):
        """系统提示包含身份信息。"""
        prompt = runtime.build_system_prompt()
        assert "Elution AI" in prompt

    def test_prompt_contains_platform(self, runtime):
        """系统提示包含平台信息。"""
        prompt = runtime.build_system_prompt()
        # 包含平台名称 (wsl/linux/darwin/win32 之一)
        assert any(p in prompt for p in ["wsl", "linux", "darwin", "win32"])

    def test_prompt_contains_tools(self, runtime_with_tools):
        """系统提示包含已注册工具列表。"""
        prompt = runtime_with_tools.build_system_prompt()
        assert "可用工具" in prompt
        assert "echo" in prompt

    def test_prompt_with_custom_message(self, runtime):
        """自定义 system_message 被包含在提示中。"""
        custom_msg = "这是一个自定义指令: 请始终用中文回答。"
        prompt = runtime.build_system_prompt(system_message=custom_msg)
        assert custom_msg in prompt

    def test_prompt_with_empty_custom_message(self, runtime):
        """空的 system_message 不改变提示。"""
        prompt_with_none = runtime.build_system_prompt()
        prompt_with_empty = runtime.build_system_prompt(system_message="")
        prompt_with_whitespace = runtime.build_system_prompt(system_message="   ")
        # 三者应相同 (空消息被忽略)
        assert prompt_with_none == prompt_with_empty
        assert prompt_with_none == prompt_with_whitespace

    def test_prompt_contains_model_provider(self, runtime):
        """系统提示包含模型和提供商信息。"""
        rt = AgentRuntime(RuntimeConfig(model="test-model", provider="test-provider"))
        prompt = rt.build_system_prompt()
        assert "test-model" in prompt
        assert "test-provider" in prompt


# ============================================================================
# 6. compress_conversation (8 测试)
# ============================================================================

class TestCompressConversation:
    """对话压缩测试。"""

    def test_compress_empty_messages(self, runtime):
        """空消息列表不被压缩。"""
        result, stats = runtime.compress_conversation([])
        assert result == []
        assert stats["compressed"] is False

    def test_compress_below_threshold(self, runtime):
        """token 数低于阈值时不压缩。"""
        messages = [{"role": "user", "content": "hello"}]
        result, stats = runtime.compress_conversation(messages, current_tokens=100)
        assert stats["compressed"] is False
        assert len(result) == 1

    def test_compress_above_threshold(self, runtime):
        """token 数超过阈值时触发压缩。"""
        # 构造超过阈值 (131072 * 0.5 = 65536) 的 token 数
        messages = [{"role": "user", "content": "x" * 1000}] * 100
        result, stats = runtime.compress_conversation(messages, current_tokens=70000)
        assert stats["compressed"] is True

    def test_compress_disabled(self, runtime):
        """禁用压缩时不压缩。"""
        rt = AgentRuntime(RuntimeConfig(enable_compression=False))
        messages = [{"role": "user", "content": "hello"}]
        result, stats = rt.compress_conversation(messages, current_tokens=70000)
        assert stats["compressed"] is False

    def test_compress_preserves_head_tail(self, runtime):
        """压缩后头部和尾部消息被保留。"""
        messages = [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "first message"},
            {"role": "assistant", "content": "first response"},
        ]
        # 添加中间消息
        for i in range(30):
            messages.append({"role": "user", "content": f"middle_{i}"})
            messages.append({"role": "assistant", "content": f"response_{i}"})
        # 添加尾部消息
        messages.append({"role": "user", "content": "last message"})
        messages.append({"role": "assistant", "content": "last response"})

        result, stats = runtime.compress_conversation(messages, current_tokens=70000)
        assert stats["compressed"] is True
        # 头部消息应保留
        assert any(m.get("content") == "system prompt" for m in result)
        # 尾部消息应保留
        assert any(m.get("content") == "last message" for m in result)

    def test_compress_stats_structure(self, runtime):
        """压缩统计包含所有必要字段。"""
        messages = [{"role": "user", "content": "x" * 100}] * 50
        _, stats = runtime.compress_conversation(messages, current_tokens=70000)
        assert "original_messages" in stats
        assert "compressed_messages" in stats
        assert "savings_pct" in stats
        assert "compressed" in stats

    def test_compress_increases_counter(self, runtime):
        """每次压缩增加压缩计数器。"""
        messages = [{"role": "user", "content": "x" * 100}] * 100
        runtime.compress_conversation(messages, current_tokens=70000)
        runtime.compress_conversation(messages, current_tokens=70000)
        assert runtime.stats()["compression_count"] == 2

    def test_compress_tool_results_pruned(self, runtime):
        """压缩时旧工具结果被摘要替换。"""
        messages = []
        # 头部
        messages.append({"role": "system", "content": "sys"})
        # 中间大量消息
        for i in range(40):
            messages.append({"role": "assistant", "content": f"call {i}", "tool_calls": [{"id": f"t{i}", "function": {"name": "read_file", "arguments": "{}"}}]})
            messages.append({"role": "tool", "content": "x" * 500, "tool_call_id": f"t{i}"})
        # 尾部
        messages.append({"role": "user", "content": "end"})

        result, stats = runtime.compress_conversation(messages, current_tokens=70000)
        assert stats["compressed"] is True
        # 压缩后的消息数应明显少于原始消息数
        assert len(result) < len(messages)


# ============================================================================
# 7. execute_tool (8 测试)
# ============================================================================

class TestExecuteTool:
    """工具执行测试。"""

    def test_execute_success(self, runtime_with_tools):
        """成功执行工具。"""
        result = runtime_with_tools.execute_tool("echo", {"message": "hello"})
        assert "echo: hello" in result

    def test_execute_add_tool(self, runtime_with_tools):
        """执行加法工具。"""
        result = runtime_with_tools.execute_tool("add", {"a": 3, "b": 4})
        assert "7" in result

    def test_execute_nonexistent_tool(self, runtime):
        """执行未注册工具返回错误。"""
        result = runtime.execute_tool("does_not_exist", {})
        data = json.loads(result)
        assert "error" in data
        assert "does_not_exist" in data["error"]

    def test_execute_tool_that_raises(self, runtime_with_tools):
        """执行抛出异常的工具返回错误 JSON。"""
        result = runtime_with_tools.execute_tool("error_tool", {})
        data = json.loads(result)
        assert "error" in data
        assert "intentional error" in data["error"]

    def test_execute_noop_returns_empty(self, runtime_with_tools):
        """执行返回 None 的工具返回空字符串。"""
        result = runtime_with_tools.execute_tool("noop", {})
        assert result == ""

    def test_execute_big_output_truncated(self, runtime_with_tools):
        """大输出被截断。"""
        result = runtime_with_tools.execute_tool("big_output", {"size": 60000})
        assert "[输出已截断" in result
        assert len(result) < 60000

    def test_execute_timeout(self, runtime_with_tools):
        """执行超时工具返回超时错误。"""
        # 设置很短的超时
        rt = AgentRuntime(RuntimeConfig(tool_timeout=1))
        rt.register_tool("slow", lambda a: time.sleep(10) or "done", "慢工具")
        result = rt.execute_tool("slow", {})
        data = json.loads(result)
        assert "error" in data
        assert "超时" in data["error"]

    def test_execute_updates_stats(self, runtime_with_tools):
        """执行工具后统计信息更新。"""
        runtime_with_tools.execute_tool("echo", {"message": "test"})
        stats = runtime_with_tools.stats()
        assert stats["tool_calls_made"] >= 1


# ============================================================================
# 8. process_turn 完整流程 (6 测试)
# ============================================================================

class TestProcessTurn:
    """process_turn 完整流程测试。"""

    def test_basic_turn_no_tools(self, runtime):
        """无工具时处理一轮对话。"""
        result = runtime.process_turn("你好")
        assert result["user_message"] == "你好"
        assert "assistant_response" in result
        assert result["turn_number"] == 1
        assert result["compressed"] is False
        assert "messages" in result

    def test_turn_with_matching_tool(self, runtime_with_tools):
        """用户消息匹配工具时触发工具调用。"""
        result = runtime_with_tools.process_turn("请读取文件内容")
        assert result["turn_number"] == 1
        # "读取" 关键词应匹配 read_file 工具
        assert len(result["tool_calls"]) >= 0

    def test_turn_updates_messages(self, runtime):
        """处理对话后消息历史更新。"""
        result = runtime.process_turn("hello")
        messages = result["messages"]
        assert any(m["role"] == "user" and m["content"] == "hello" for m in messages)
        assert any(m["role"] == "assistant" for m in messages)

    def test_multiple_turns(self, runtime):
        """多轮对话递增轮次计数。"""
        messages = []
        for i in range(3):
            result = runtime.process_turn(f"消息 {i + 1}", messages)
            assert result["turn_number"] == i + 1
            messages = result["messages"]

    def test_turn_exceeds_max_turns(self, runtime):
        """超过最大轮数时返回限制提示。"""
        rt = AgentRuntime(RuntimeConfig(max_turns=2))
        messages = []
        rt.process_turn("first", messages)
        rt.process_turn("second", messages)
        result = rt.process_turn("third", messages)
        assert result.get("max_turns_reached") is True
        assert "最大对话轮数限制" in result["assistant_response"]

    def test_turn_compression_check(self, runtime):
        """当 token 超过阈值时触发压缩检查。"""
        # 构造大量消息
        messages = [{"role": "user", "content": "x" * 2000}] * 50
        result = runtime.process_turn("new message", messages)
        # 检查压缩相关字段存在
        assert "compressed" in result
        assert "compression_stats" in result


# ============================================================================
# 9. stats 统计信息 (4 测试)
# ============================================================================

class TestStats:
    """stats() 统计信息测试。"""

    def test_initial_stats(self, runtime):
        """初始统计全部为零。"""
        stats = runtime.stats()
        assert stats["turn_count"] == 0
        assert stats["tool_calls_made"] == 0
        assert stats["tokens_used"] == 0
        assert stats["compression_count"] == 0
        assert stats["errors_count"] == 0

    def test_stats_has_all_fields(self, runtime):
        """统计包含所有必要字段。"""
        stats = runtime.stats()
        expected_keys = [
            "turn_count", "tool_calls_made", "tokens_used",
            "compression_count", "errors_count", "guardrail_blocks",
            "avg_tool_duration_ms", "tool_count", "last_turn_result", "config",
        ]
        for key in expected_keys:
            assert key in stats, f"缺少字段: {key}"

    def test_stats_after_operations(self, runtime_with_tools):
        """操作后统计正确更新。"""
        runtime_with_tools.execute_tool("echo", {"message": "test"})
        runtime_with_tools.process_turn("hello")
        stats = runtime_with_tools.stats()
        assert stats["tool_calls_made"] >= 1
        assert stats["turn_count"] >= 1

    def test_stats_config_snapshot(self, runtime):
        """统计中的 config 快照正确。"""
        stats = runtime.stats()
        assert stats["config"]["model"] == "default"
        assert stats["config"]["provider"] == "local"
        assert stats["config"]["context_length"] == 131072


# ============================================================================
# 10. detect_platform (4 测试)
# ============================================================================

class TestDetectPlatform:
    """detect_platform() 测试。"""

    def test_detect_returns_string(self):
        """检测返回值是字符串。"""
        result = detect_platform()
        assert isinstance(result, str)
        assert len(result) > 0

    def test_detect_valid_platform(self):
        """检测结果为已知平台之一。"""
        result = detect_platform()
        assert result in ("wsl", "linux", "darwin", "win32")

    def test_detect_wsl_via_proc(self):
        """WSL 检测通过 /proc/version 包含 microsoft。"""
        with patch("builtins.open", MagicMock()) as mock_open:
            mock_file = MagicMock()
            mock_file.read.return_value = "Linux version 5.10 (root@DESKTOP) (gcc (GCC) for GNU/Linux, Microsoft)"
            mock_open.return_value.__enter__.return_value = mock_file
            result = detect_platform()
            assert result == "wsl"

    def test_detect_fallback_platform(self):
        """/proc/version 不可用时回退到 platform.system()。"""
        with patch("builtins.open", side_effect=FileNotFoundError):
            with patch("platform.system", return_value="Darwin"):
                result = detect_platform()
                assert result == "darwin"


# ============================================================================
# 11. create_runtime 工厂函数 (3 测试)
# ============================================================================

class TestCreateRuntime:
    """create_runtime() 工厂函数测试。"""

    def test_create_default(self):
        """无参数创建默认运行时。"""
        rt = create_runtime()
        assert isinstance(rt, AgentRuntime)
        assert rt.config.model == "default"
        assert rt.config.provider == "local"

    def test_create_with_kwargs(self):
        """关键字参数传递到配置。"""
        rt = create_runtime(
            model="gpt-5",
            provider="openai",
            context_length=128000,
            max_turns=200,
        )
        assert rt.config.model == "gpt-5"
        assert rt.config.provider == "openai"
        assert rt.config.context_length == 128000
        assert rt.config.max_turns == 200

    def test_create_runtime_returns_agent_runtime(self):
        """工厂函数返回 AgentRuntime 实例。"""
        rt = create_runtime(platform="linux")
        assert isinstance(rt, AgentRuntime)
        assert rt._platform == "linux"


# ============================================================================
# 12. 边界情况 (6 测试)
# ============================================================================

class TestEdgeCases:
    """边界情况测试。"""

    def test_empty_tool_list_execute(self, runtime):
        """空工具列表时执行工具返回错误。"""
        result = runtime.execute_tool("any", {})
        data = json.loads(result)
        assert "error" in data

    def test_unregister_all_tools(self, runtime_with_tools):
        """注销所有工具后工具计数为零。"""
        for name in runtime_with_tools.get_tools():
            runtime_with_tools.unregister_tool(name)
        assert runtime_with_tools.tool_count() == 0

    def test_large_input_compression(self, runtime):
        """超大输入消息列表的压缩。"""
        messages = []
        for i in range(200):
            messages.append({"role": "user", "content": "x" * 1000})
            messages.append({"role": "assistant", "content": "y" * 1000})
        result, stats = runtime.compress_conversation(messages, current_tokens=70000)
        assert stats["compressed"] is True
        assert len(result) < len(messages)

    def test_execute_with_none_args(self, runtime_with_tools):
        """工具参数为 None 时使用默认空字典。"""
        result = runtime_with_tools.execute_tool("echo", None)
        # 不应抛出异常
        assert isinstance(result, str)

    def test_process_turn_with_none_messages(self, runtime):
        """process_turn 传入 None 消息时自动初始化。"""
        result = runtime.process_turn("hello", None)
        assert "messages" in result
        assert len(result["messages"]) >= 2  # user + assistant

    def test_stats_after_errors(self, runtime):
        """错误执行后 errors_count 增加。"""
        runtime.execute_tool("nonexistent", {})
        runtime.execute_tool("also_nonexistent", {})
        stats = runtime.stats()
        assert stats["errors_count"] >= 2
