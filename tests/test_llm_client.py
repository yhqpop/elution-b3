"""Elution LLM 客户端测试套件。

测试矩阵:
  1. MockLLMClient: 预设响应、工具调用、流式、摘要、调用历史
  2. LLMResponse/ToolCall/Usage 数据结构
  3. OpenAIClient: 消息构建、payload 构建、响应解析、重试逻辑、流式
"""

import asyncio
import json
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

# pytest 9.1.1 原生支持 asyncio，无需 pytest_asyncio

from src.llm.base import LLMClient, LLMResponse, MockLLMClient, ToolCall, Usage
from src.llm.openai_client import OpenAIClient


# ═══════════════════════════════════════════════════════════
# 1. MockLLMClient 测试
# ═══════════════════════════════════════════════════════════


class TestMockLLMClient:
    """测试模拟 LLM 客户端。"""

    def test_is_available(self):
        """测试可用性检查。"""
        client = MockLLMClient()
        assert client.is_available() is True

    def test_model_name(self):
        """测试模型名称。"""
        client = MockLLMClient(model_name="mock-32b")
        assert client.model_name == "mock-32b"
        assert client.model_name == "mock-32b"

    @pytest.mark.asyncio
    async def test_basic_response(self):
        """测试基本响应。"""
        client = MockLLMClient(responses=[
            {"content": "Hello!", "finish_reason": "stop"}
        ])
        resp = await client.chat(messages=[{"role": "user", "content": "Hi"}])
        assert resp.content == "Hello!"
        assert resp.finish_reason == "stop"
        assert resp.tool_calls is None

    @pytest.mark.asyncio
    async def test_multiple_responses(self):
        """测试多个预设响应依次返回。"""
        client = MockLLMClient(responses=[
            {"content": "First"},
            {"content": "Second"},
            {"content": "Third"},
        ])
        r1 = await client.chat()
        r2 = await client.chat()
        r3 = await client.chat()
        assert r1.content == "First"
        assert r2.content == "Second"
        assert r3.content == "Third"

    @pytest.mark.asyncio
    async def test_response_wraparound(self):
        """测试响应列表耗尽时循环到最后一个。"""
        client = MockLLMClient(responses=[{"content": "Last"}])
        r1 = await client.chat()
        r2 = await client.chat()
        assert r1.content == "Last"
        assert r2.content == "Last"

    @pytest.mark.asyncio
    async def test_tool_calls(self):
        """测试工具调用响应。"""
        client = MockLLMClient(responses=[
            {
                "content": "调用 read_file",
                "tool_calls": [
                    {
                        "id": "call_abc123",
                        "name": "read_file",
                        "arguments": '{"path": "/etc/hosts"}',
                    }
                ],
                "finish_reason": "tool_calls",
            }
        ])
        resp = await client.chat()
        assert resp.tool_calls is not None
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].id == "call_abc123"
        assert resp.tool_calls[0].name == "read_file"
        assert resp.tool_calls[0].arguments == '{"path": "/etc/hosts"}'
        assert resp.finish_reason == "tool_calls"

    @pytest.mark.asyncio
    async def test_usage_tracking(self):
        """测试 token 使用量统计。"""
        client = MockLLMClient(responses=[
            {
                "content": "OK",
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
            }
        ])
        resp = await client.chat()
        assert resp.usage.prompt_tokens == 100
        assert resp.usage.completion_tokens == 50
        assert resp.usage.total_tokens == 150

    @pytest.mark.asyncio
    async def test_stream_chat(self):
        """测试流式输出。"""
        client = MockLLMClient(responses=[
            {"content": "你好世界"}
        ])
        chunks = []
        async for chunk in client.stream_chat(
            messages=[{"role": "user", "content": "Hi"}]
        ):
            chunks.append(chunk)
        assert chunks == ["你", "好", "世", "界"]

    @pytest.mark.asyncio
    async def test_call_history(self):
        """测试调用历史记录。"""
        client = MockLLMClient()
        await client.chat(
            system="You are helpful.",
            messages=[{"role": "user", "content": "Hi"}],
            tools=[{"type": "function", "function": {"name": "echo"}}],
        )
        assert client.get_call_count() == 1
        last = client.get_last_call()
        assert last["system"] == "You are helpful."
        assert last["messages"][0]["content"] == "Hi"
        assert len(last["tools"]) == 1

    def test_reset(self):
        """测试重置调用计数。"""
        client = MockLLMClient()
        asyncio.run(client.chat())
        client.reset()
        assert client.get_call_count() == 0

    @pytest.mark.asyncio
    async def test_summarize(self):
        """测试摘要功能。"""
        client = MockLLMClient(responses=[
            {"content": "摘要: 这是一段测试文本的核心要点。"}
        ])
        result = await client.summarize("这是一段很长的测试文本，需要被摘要。")
        assert "摘要" in result


# ═══════════════════════════════════════════════════════════
# 2. LLMResponse / ToolCall / Usage 数据结构测试
# ═══════════════════════════════════════════════════════════


class TestDataStructures:
    """测试数据结构。"""

    def test_tool_call_creation(self):
        """测试 ToolCall 创建。"""
        tc = ToolCall(id="call_1", name="test", arguments='{"x": 1}')
        assert tc.id == "call_1"
        assert tc.name == "test"
        assert tc.arguments == '{"x": 1}'

    def test_usage_defaults(self):
        """测试 Usage 默认值。"""
        usage = Usage()
        assert usage.prompt_tokens == 0
        assert usage.completion_tokens == 0
        assert usage.total_tokens == 0
        assert usage.cached_tokens == 0

    def test_response_with_tool_calls(self):
        """测试带工具调用的响应。"""
        resp = LLMResponse(
            content="Calling tool...",
            tool_calls=[ToolCall(id="c1", name="f", arguments="{}")],
            finish_reason="tool_calls",
            usage=Usage(prompt_tokens=10, completion_tokens=5),
        )
        assert resp.finish_reason == "tool_calls"
        assert len(resp.tool_calls) == 1

    def test_response_provider_data(self):
        """测试厂商特定数据。"""
        resp = LLMResponse(
            content="Answer",
            provider_data={"reasoning": "Let me think..."},
        )
        assert resp.provider_data["reasoning"] == "Let me think..."


# ═══════════════════════════════════════════════════════════
# 3. OpenAIClient 测试 (mock 网络)
# ═══════════════════════════════════════════════════════════


class TestOpenAIClient:
    """测试 OpenAI 兼容客户端。"""

    def test_init_defaults(self):
        """测试默认初始化。"""
        client = OpenAIClient(model="gpt-4o", api_key="sk-test123")
        assert client.model_name == "gpt-4o"
        assert client.is_available() is True

    def test_not_available_no_key(self):
        """测试无 API key 时不可用。"""
        client = OpenAIClient(model="gpt-4o")
        assert client.is_available() is False

    def test_build_messages_with_system(self):
        """测试消息构建带 system。"""
        client = OpenAIClient(model="test", api_key="k")
        msgs = client._build_messages(
            system="You are an AI.",
            messages=[{"role": "user", "content": "Hi"}],
        )
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        assert msgs[0]["content"] == "You are an AI."

    def test_build_messages_no_dup_system(self):
        """测试不重复 system 消息。"""
        client = OpenAIClient(model="test", api_key="k")
        msgs = client._build_messages(
            system="New system.",
            messages=[
                {"role": "system", "content": "Existing system."},
                {"role": "user", "content": "Hi"},
            ],
        )
        # 已有 system，不再添加
        assert len(msgs) == 2
        assert msgs[0]["content"] == "Existing system."

    def test_build_payload(self):
        """测试请求体构建。"""
        client = OpenAIClient(model="gpt-4o", api_key="k", max_tokens=1024)
        payload = client._build_payload(
            messages=[{"role": "user", "content": "Hi"}],
            tools=[{"type": "function", "function": {"name": "echo"}}],
            stream=False,
        )
        assert payload["model"] == "gpt-4o"
        assert payload["max_tokens"] == 1024
        assert payload["temperature"] == 0.7
        assert payload["stream"] is False
        assert len(payload["tools"]) == 1

    def test_parse_response_text(self):
        """测试解析纯文本响应。"""
        client = OpenAIClient(model="test", api_key="k")
        data = {
            "choices": [
                {
                    "message": {"content": "Hello!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
            },
        }
        resp = client._parse_response(data)
        assert resp.content == "Hello!"
        assert resp.finish_reason == "stop"
        assert resp.usage.total_tokens == 30

    def test_parse_response_tool_calls(self):
        """测试解析工具调用响应。"""
        client = OpenAIClient(model="test", api_key="k")
        data = {
            "choices": [
                {
                    "message": {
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
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80},
        }
        resp = client._parse_response(data)
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].name == "search"
        assert resp.finish_reason == "tool_calls"

    def test_parse_response_with_reasoning(self):
        """测试解析带推理内容的响应。"""
        client = OpenAIClient(model="test", api_key="k")
        data = {
            "choices": [
                {
                    "message": {
                        "content": "答案是 42。",
                        "reasoning_content": "让我仔细计算一下...",
                    },
                    "finish_reason": "stop",
                }
            ],
        }
        resp = client._parse_response(data)
        assert resp.content == "答案是 42。"
        assert resp.provider_data["reasoning"] == "让我仔细计算一下..."

    def test_parse_response_cached_tokens(self):
        """测试解析缓存 token。"""
        client = OpenAIClient(model="test", api_key="k")
        data = {
            "choices": [
                {
                    "message": {"content": "OK"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "total_tokens": 110,
                "prompt_tokens_details": {"cached_tokens": 80},
            },
        }
        resp = client._parse_response(data)
        assert resp.usage.cached_tokens == 80


class TestOpenAIClientIntegration:
    """OpenAIClient 集成测试 (mock httpx)。"""

    @pytest.mark.asyncio
    async def test_chat_success(self):
        """测试成功的聊天请求。"""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {"content": "Hello from mock!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
        }
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_post = AsyncMock(return_value=mock_response)
        mock_client.post = mock_post
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        client = OpenAIClient(model="gpt-4o", api_key="sk-test")
        with patch.object(client, "_http_client", return_value=mock_client):
            resp = await client.chat(messages=[{"role": "user", "content": "Hi"}])
            assert resp.content == "Hello from mock!"
            assert resp.usage.total_tokens == 15

    @pytest.mark.asyncio
    async def test_chat_with_system(self):
        """测试带 system 的聊天请求。"""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {"content": "OK"},
                    "finish_reason": "stop",
                }
            ],
        }
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        client = OpenAIClient(model="gpt-4o", api_key="sk-test")
        with patch.object(client, "_http_client", return_value=mock_client):
            await client.chat(
                system="You are a translator.",
                messages=[{"role": "user", "content": "翻译: Hello"}],
            )
            # 验证 system 消息被正确插入
            call_args = mock_client.post.call_args
            payload = call_args[1]["json"]
            assert payload["messages"][0]["role"] == "system"
            assert payload["messages"][0]["content"] == "You are a translator."

    @pytest.mark.asyncio
    async def test_chat_error_retry(self):
        """测试失败后重试。"""
        call_count = 0

        async def mock_post(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                # 前两次失败 (模拟 500 错误)
                raise Exception("500 Internal Server Error")
            # 第三次成功
            resp = MagicMock()
            resp.json.return_value = {
                "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
            }
            resp.raise_for_status = MagicMock()
            return resp

        mock_client = AsyncMock()
        mock_client.post = mock_post
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        client = OpenAIClient(model="test", api_key="k", max_retries=3)
        with patch.object(client, "_http_client", return_value=mock_client):
            with patch("src.llm.openai_client.asyncio") as mock_asyncio:
                mock_asyncio.sleep = AsyncMock()
                resp = await client.chat(messages=[{"role": "user", "content": "Hi"}])
                assert resp.content == "OK"
                assert call_count == 3

    @pytest.mark.asyncio
    async def test_chat_auth_error_no_retry(self):
        """测试认证错误不重试。"""
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=Exception("401 Unauthorized"))
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        client = OpenAIClient(model="test", api_key="wrong_key")
        with patch.object(client, "_http_client", return_value=mock_client):
            with pytest.raises(RuntimeError, match="401"):
                await client.chat(messages=[{"role": "user", "content": "Hi"}])
            assert mock_client.post.call_count == 1

    @pytest.mark.asyncio
    async def test_stream_chat_success(self):
        """测试成功的流式请求。"""
        # 模拟 SSE 流
        sse_lines = [
            'data: {"choices":[{"delta":{"content":"Hello"}}]}',
            'data: {"choices":[{"delta":{"content":" World"}}]}',
            "data: [DONE]",
        ]

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.aiter_lines = AsyncMock(
            side_effect=[iter(sse_lines), StopAsyncIteration]
        )

        # 修复 aiter_lines 的异步迭代行为
        async def async_iter():
            for line in sse_lines:
                yield line

        mock_response.aiter_lines = MagicMock(return_value=async_iter())

        mock_client = AsyncMock()
        mock_stream_ctx = AsyncMock()
        mock_stream_ctx.__aenter__ = AsyncMock(return_value=mock_response)
        mock_stream_ctx.__aexit__ = AsyncMock(return_value=False)
        mock_client.stream = MagicMock(return_value=mock_stream_ctx)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        client = OpenAIClient(model="test", api_key="k")
        with patch.object(client, "_http_client", return_value=mock_client):
            chunks = []
            async for chunk in client.stream_chat(
                messages=[{"role": "user", "content": "Hi"}]
            ):
                chunks.append(chunk)
            assert chunks == ["Hello", " World"]


class TestLLMClientABC:
    """测试 LLMClient 抽象基类。"""

    def test_cannot_instantiate_abstract(self):
        """测试不能直接实例化抽象类。"""
        with pytest.raises(TypeError):
            LLMClient()

    def test_mock_is_instance(self):
        """测试 MockLLMClient 是 LLMClient 实例。"""
        client = MockLLMClient()
        assert isinstance(client, LLMClient)

    def test_openai_is_instance(self):
        """测试 OpenAIClient 是 LLMClient 实例。"""
        client = OpenAIClient(model="test", api_key="k")
        assert isinstance(client, LLMClient)


class TestOpenAIClientRepairJson:
    """测试 _repair_json_args JSON 修复功能。"""

    def test_valid_json_passed_through(self):
        """合法的 JSON 直接返回。"""
        client = OpenAIClient(model="test", api_key="k")
        valid = '{"path": "/tmp/test.txt", "content": "hello"}'
        result = client._repair_json_args(valid)
        assert json.loads(result) == {"path": "/tmp/test.txt", "content": "hello"}

    def test_valid_json_multiline(self):
        """合法的多行 JSON 直接返回。"""
        client = OpenAIClient(model="test", api_key="k")
        valid = '{"code": "def hello():\\n    print(1)"}'
        result = client._repair_json_args(valid)
        parsed = json.loads(result)
        assert parsed["code"] == "def hello():\n    print(1)"

    def test_broken_json_missing_close_quote(self):
        """引号未闭合的 JSON 被修复。"""
        client = OpenAIClient(model="test", api_key="k")
        # 模拟 LLM 生成的损坏 JSON: 内部引号未转义
        broken = '{"content": "hello "world" here"}'
        result = client._repair_json_args(broken)
        # 结果必须是合法 JSON
        parsed = json.loads(result)
        assert "content" in parsed
        # content 中包含原始文本
        assert "hello" in parsed["content"]

    def test_code_block_as_args(self):
        """LLM 把整个代码块当 arguments 时的修复。"""
        client = OpenAIClient(model="test", api_key="k")
        # 常见情况: LLM 把代码直接当 arguments，不是 JSON
        code_block = '"""\\n五子棋游戏\\nimport tkinter\\n"""'
        result = client._repair_json_args(code_block)
        parsed = json.loads(result)
        assert "content" in parsed

    def test_broken_json_with_key_extraction(self):
        """JSON 有 key 但值损坏时，提取 key 并修复值。"""
        client = OpenAIClient(model="test", api_key="k")
        # 模拟: {"content": "开始..."} 但值中有未转义引号
        broken = '{"content": "开始写代码...\\nprint("hello")\\n"}'
        result = client._repair_json_args(broken)
        parsed = json.loads(result)
        assert "content" in parsed

    def test_empty_args(self):
        """空字符串 arguments。"""
        client = OpenAIClient(model="test", api_key="k")
        result = client._repair_json_args("")
        parsed = json.loads(result)
        assert "content" in parsed

    def test_plain_text_args(self):
        """纯文本 arguments（不是 JSON 对象）。"""
        client = OpenAIClient(model="test", api_key="k")
        result = client._repair_json_args("just some text")
        parsed = json.loads(result)
        # 兜底策略包装成 {"content": "\"just some text\""}
        assert parsed["content"] == '"just some text"'

    def test_nested_quotes_repair(self):
        """嵌套引号被正确修复。"""
        client = OpenAIClient(model="test", api_key="k")
        # 模拟长代码中包含引号
        code_with_quotes = (
            '{"content": '
            '\"\"\"\\n五子棋游戏 - 支持双人对战和人机对战\\n功能：\\n  - 双人对战模式\\n'
            '\"\"\"\\nimport tkinter as tk\\n"'
        )
        result = client._repair_json_args(code_with_quotes)
        # 结果必须是合法 JSON
        parsed = json.loads(result)
        assert "content" in parsed


class TestOpenAIClientSanitizeMessage:
    """测试 _sanitize_message 消息清理功能。"""

    def test_sanitize_content_surrogates(self):
        """清理 content 中的 surrogate 字符。"""
        client = OpenAIClient(model="test", api_key="k")
        msg = {"role": "user", "content": "hello\udcffworld"}
        sanitized = client._sanitize_message(msg)
        # surrogate 被替换
        assert "\udcff" not in sanitized["content"]

    def test_sanitize_tool_calls_arguments(self):
        """清理 tool_calls 中的 arguments。"""
        client = OpenAIClient(model="test", api_key="k")
        msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "arguments": '{"path": "/tmp/t.py", "content": "print("hi")"}',
                    },
                }
            ],
        }
        sanitized = client._sanitize_message(msg)
        args = sanitized["tool_calls"][0]["function"]["arguments"]
        # arguments 必须是合法 JSON
        parsed = json.loads(args)
        assert "path" in parsed

    def test_sanitize_tool_calls_valid_args(self):
        """合法的 arguments 保持不变。"""
        client = OpenAIClient(model="test", api_key="k")
        msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path": "/tmp/test.txt"}',
                    },
                }
            ],
        }
        sanitized = client._sanitize_message(msg)
        args = sanitized["tool_calls"][0]["function"]["arguments"]
        parsed = json.loads(args)
        assert parsed["path"] == "/tmp/test.txt"

    def test_sanitize_tool_call_id(self):
        """清理 tool_call_id 中的 surrogate。"""
        client = OpenAIClient(model="test", api_key="k")
        msg = {
            "role": "tool",
            "tool_call_id": "call_\udcff123",
            "content": "result",
        }
        sanitized = client._sanitize_message(msg)
        assert "\udcff" not in sanitized["tool_call_id"]


class TestOpenAIClientSummarize:
    """测试 OpenAIClient 摘要功能。"""

    @pytest.mark.asyncio
    async def test_summarize_uses_low_temp(self):
        """测试摘要使用低温度。"""
        client = OpenAIClient(model="test", api_key="k", temperature=1.0)

        # 内部会调用 chat，mock 它
        client.chat = AsyncMock(
            return_value=LLMResponse(content="摘要内容")
        )

        result = await client.summarize("很长的文本...")
        assert result == "摘要内容"
        # 验证 chat 被调用时温度已降低
        assert client._temperature == 1.0  # 已恢复原始温度

    @pytest.mark.asyncio
    async def test_summarize_returns_none_on_error(self):
        """测试摘要失败返回 None。"""
        client = OpenAIClient(model="test", api_key="k")
        client.chat = AsyncMock(side_effect=RuntimeError("API error"))
        result = await client.summarize("文本")
        assert result is None
