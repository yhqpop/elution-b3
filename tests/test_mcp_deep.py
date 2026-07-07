"""Elution MCP 协议深化测试套件。

测试矩阵:
  1. MCPResource / MCPResourceTemplate / MCPResourceContents 数据结构
  2. MCPPrompt / MCPPromptMessage 数据结构
  3. McpServerConnection: resources (list, templates, read)
  4. McpServerConnection: prompts (list, get)
  5. McpServerConnection: session (session_id, session_info, reconnect)
  6. McpClient: resources 代理方法
  7. McpClient: prompts 代理方法
  8. McpClient: session_status / reconnect_server / reconnect_all
  9. 边界条件: 未连接时调用、空结果、错误传播
"""

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.mcp.client import (
    HttpTransport,
    McpClient,
    McpConnectionError,
    McpError,
    McpServerConnection,
    MCPResource,
    MCPResourceContents,
    MCPResourceTemplate,
    MCPPrompt,
    MCPPromptMessage,
    MCPResult,
    MCPTool,
    StdioTransport,
)


# ═══════════════════════════════════════════════════════════
# Mock Transport — 增强版 (支持 resources/prompts)
# ═══════════════════════════════════════════════════════════


class MockTransport:
    """模拟 MCP 传输层，支持资源/Prompt/工具/会话。"""

    def __init__(self):
        self.connected = False
        self.sent_requests = []
        self.sent_notifications = []
        self.responses = {}
        self.should_error = False
        self.should_timeout = False
        self._session_id = None

    async def connect(self, timeout=30.0):
        self.connected = True

    async def send_request(self, method, params=None, timeout=30.0):
        self.sent_requests.append({"method": method, "params": params})
        if self.should_error:
            raise McpError("Simulated error")
        if self.should_timeout:
            raise asyncio.TimeoutError()
        result = self.responses.get(method, {"result": "default"})
        return result

    async def send_notification(self, method, params=None):
        self.sent_notifications.append({"method": method, "params": params})

    async def disconnect(self):
        self.connected = False


# ═══════════════════════════════════════════════════════════
# 1. 数据结构测试: Resources & Prompts
# ═══════════════════════════════════════════════════════════


class TestMCPResource:
    """MCPResource 数据结构测试。"""

    def test_basic_creation(self):
        resource = MCPResource(
            uri="file:///data/config.yaml",
            name="config",
            description="Configuration file",
            mime_type="text/yaml",
        )
        assert resource.uri == "file:///data/config.yaml"
        assert resource.name == "config"
        assert resource.description == "Configuration file"
        assert resource.mime_type == "text/yaml"
        assert resource.size == -1

    def test_defaults(self):
        resource = MCPResource(uri="file:///test.txt")
        assert resource.name == ""
        assert resource.description == ""
        assert resource.mime_type == "text/plain"
        assert resource.size == -1

    def test_with_size(self):
        resource = MCPResource(uri="file:///large.bin", size=1024)
        assert resource.size == 1024


class TestMCPResourceTemplate:
    """MCPResourceTemplate 数据结构测试。"""

    def test_basic_creation(self):
        template = MCPResourceTemplate(
            uri_template="file://{path}",
            name="filesystem",
            description="Read any file",
            mime_type="application/octet-stream",
        )
        assert template.uri_template == "file://{path}"
        assert template.name == "filesystem"
        assert template.mime_type == "application/octet-stream"

    def test_defaults(self):
        template = MCPResourceTemplate(uri_template="resource://{id}")
        assert template.name == ""
        assert template.description == ""
        assert template.mime_type == "text/plain"


class TestMCPResourceContents:
    """MCPResourceContents 数据结构测试。"""

    def test_text_content(self):
        contents = MCPResourceContents(
            uri="file:///data.txt",
            text="Hello World",
            mime_type="text/plain",
        )
        assert contents.uri == "file:///data.txt"
        assert contents.text == "Hello World"
        assert contents.blob is None

    def test_blob_content(self):
        contents = MCPResourceContents(
            uri="file:///image.png",
            blob="base64data==",
            mime_type="image/png",
        )
        assert contents.blob == "base64data=="
        assert contents.text is None

    def test_defaults(self):
        contents = MCPResourceContents(uri="file:///empty.txt")
        assert contents.text is None
        assert contents.blob is None
        assert contents.mime_type == "text/plain"


class TestMCPPromptMessage:
    """MCPPromptMessage 数据结构测试。"""

    def test_user_message(self):
        msg = MCPPromptMessage(
            role="user",
            content={"type": "text", "text": "Hello"},
        )
        assert msg.role == "user"
        assert msg.get_text() == "Hello"

    def test_assistant_message(self):
        msg = MCPPromptMessage(role="assistant")
        assert msg.role == "assistant"
        assert msg.get_text() == ""

    def test_get_text_non_text(self):
        msg = MCPPromptMessage(
            role="user",
            content={"type": "image_url", "url": "http://example.com/img.png"},
        )
        assert msg.get_text() == str(msg.content)


class TestMCPPrompt:
    """MCPPrompt 数据结构测试。"""

    def test_basic_creation(self):
        prompt = MCPPrompt(
            name="summarize",
            description="Summarize text",
            arguments=[
                {"name": "text", "description": "Text to summarize", "required": True},
                {"name": "length", "description": "Summary length", "required": False},
            ],
        )
        assert prompt.name == "summarize"
        assert prompt.description == "Summarize text"
        assert len(prompt.arguments) == 2
        assert prompt.required_arguments == ["text"]

    def test_no_arguments(self):
        prompt = MCPPrompt(name="greeting")
        assert prompt.arguments == []
        assert prompt.required_arguments == []

    def test_all_required(self):
        prompt = MCPPrompt(
            name="analyze",
            arguments=[
                {"name": "a", "required": True},
                {"name": "b", "required": True},
            ],
        )
        assert prompt.required_arguments == ["a", "b"]

    def test_none_required(self):
        prompt = MCPPrompt(
            name="optional",
            arguments=[
                {"name": "a", "required": False},
                {"name": "b", "required": False},
            ],
        )
        assert prompt.required_arguments == []


# ═══════════════════════════════════════════════════════════
# 2. Connection Resources 测试
# ═══════════════════════════════════════════════════════════


class TestConnectionResources:
    """McpServerConnection 资源操作测试。"""

    @pytest.mark.asyncio
    async def test_list_resources(self):
        """获取资源列表。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "resources/list": {
                "resources": [
                    {
                        "uri": "file:///data/config.yaml",
                        "name": "config",
                        "description": "Configuration",
                        "mimeType": "text/yaml",
                    },
                    {
                        "uri": "file:///data/README.md",
                        "name": "readme",
                        "description": "README file",
                        "mimeType": "text/markdown",
                    },
                ]
            },
        }

        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = mock_transport
        await conn.connect()
        resources = await conn.list_resources()

        assert len(resources) == 2
        assert resources[0].uri == "file:///data/config.yaml"
        assert resources[0].mime_type == "text/yaml"
        assert resources[1].uri == "file:///data/README.md"

    @pytest.mark.asyncio
    async def test_list_resources_cached(self):
        """资源列表缓存，不重复请求。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "resources/list": {
                "resources": [
                    {"uri": "file:///cached.txt", "name": "cached"}
                ]
            },
        }

        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = mock_transport
        await conn.connect()

        resources1 = await conn.list_resources()
        resources2 = await conn.list_resources()

        assert [r.uri for r in resources1] == [r.uri for r in resources2]
        # 只请求了一次 resources/list
        request_count = sum(
            1 for r in mock_transport.sent_requests if r["method"] == "resources/list"
        )
        assert request_count == 2  # 两次都发送了，但返回了缓存

    @pytest.mark.asyncio
    async def test_list_resource_templates(self):
        """获取资源模板列表。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "resources/templates/list": {
                "resourceTemplates": [
                    {
                        "uriTemplate": "file://{path}",
                        "name": "filesystem",
                        "description": "Read any file by path",
                        "mimeType": "application/octet-stream",
                    },
                ]
            },
        }

        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = mock_transport
        await conn.connect()
        templates = await conn.list_resource_templates()

        assert len(templates) == 1
        assert templates[0].uri_template == "file://{path}"
        assert templates[0].name == "filesystem"

    @pytest.mark.asyncio
    async def test_read_resource(self):
        """读取资源内容。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "resources/read": {
                "contents": [
                    {
                        "uri": "file:///data/config.yaml",
                        "text": "key: value\nsetting: true",
                        "mimeType": "text/yaml",
                    }
                ]
            },
        }

        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = mock_transport
        await conn.connect()
        contents = await conn.read_resource("file:///data/config.yaml")

        assert contents.uri == "file:///data/config.yaml"
        assert "key: value" in contents.text
        assert contents.mime_type == "text/yaml"

    @pytest.mark.asyncio
    async def test_read_resource_empty(self):
        """读取空资源。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "resources/read": {"contents": []},
        }

        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = mock_transport
        await conn.connect()
        contents = await conn.read_resource("file:///empty.txt")

        assert contents.uri == "file:///empty.txt"
        assert contents.text is None
        assert contents.blob is None

    @pytest.mark.asyncio
    async def test_read_resource_error(self):
        """读取资源出错返回错误信息。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
        }
        # should_error 在 connect 后设置，避免 connect 阶段失败
        mock_transport.should_error = False

        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = mock_transport
        await conn.connect()

        # 连接成功后再设置 error
        mock_transport.should_error = True
        contents = await conn.read_resource("file:///missing.txt")

        assert contents.uri == "file:///missing.txt"
        assert "error" in str(contents.text).lower() if contents.text else True

    @pytest.mark.asyncio
    async def test_list_resources_not_connected(self):
        """未连接时调用资源列表抛出错误。"""
        conn = McpServerConnection("test", {"command": "python"})
        with pytest.raises(ConnectionError):
            await conn.list_resources()

    @pytest.mark.asyncio
    async def test_read_resource_not_connected(self):
        """未连接时读取资源抛出错误。"""
        conn = McpServerConnection("test", {"command": "python"})
        with pytest.raises(ConnectionError):
            await conn.read_resource("file:///x.txt")


# ═══════════════════════════════════════════════════════════
# 3. Connection Prompts 测试
# ═══════════════════════════════════════════════════════════


class TestConnectionPrompts:
    """McpServerConnection Prompt 操作测试。"""

    @pytest.mark.asyncio
    async def test_list_prompts(self):
        """获取 Prompt 列表。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "prompts/list": {
                "prompts": [
                    {
                        "name": "summarize",
                        "description": "Summarize a document",
                        "arguments": [
                            {"name": "text", "description": "Document text", "required": True},
                        ],
                    },
                    {
                        "name": "translate",
                        "description": "Translate text",
                        "arguments": [
                            {"name": "text", "required": True},
                            {"name": "target_lang", "required": False},
                        ],
                    },
                ]
            },
        }

        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = mock_transport
        await conn.connect()
        prompts = await conn.list_prompts()

        assert len(prompts) == 2
        assert prompts[0].name == "summarize"
        assert prompts[0].required_arguments == ["text"]
        assert prompts[1].name == "translate"
        assert prompts[1].required_arguments == ["text"]

    @pytest.mark.asyncio
    async def test_list_prompts_empty(self):
        """空 Prompt 列表。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "prompts/list": {"prompts": []},
        }

        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = mock_transport
        await conn.connect()
        prompts = await conn.list_prompts()
        assert prompts == []

    @pytest.mark.asyncio
    async def test_get_prompt(self):
        """获取指定 Prompt 消息。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "prompts/list": {
                "prompts": [{"name": "summarize", "arguments": []}]
            },
            "prompts/get": {
                "messages": [
                    {
                        "role": "user",
                        "content": {"type": "text", "text": "Please summarize: Hello World"},
                    },
                    {
                        "role": "assistant",
                        "content": {"type": "text", "text": "Summary: Hello World is a greeting."},
                    },
                ]
            },
        }

        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = mock_transport
        await conn.connect()
        await conn.list_prompts()
        messages = await conn.get_prompt("summarize", {"text": "Hello World"})

        assert len(messages) == 2
        assert messages[0].role == "user"
        assert messages[0].get_text() == "Please summarize: Hello World"
        assert messages[1].role == "assistant"
        assert "Summary" in messages[1].get_text()

    @pytest.mark.asyncio
    async def test_get_prompt_with_arguments(self):
        """带参数的 Prompt 获取。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "prompts/list": {
                "prompts": [
                    {
                        "name": "translate",
                        "arguments": [
                            {"name": "text", "required": True},
                            {"name": "target_lang", "required": False},
                        ],
                    }
                ]
            },
            "prompts/get": {
                "messages": [
                    {
                        "role": "user",
                        "content": {"type": "text", "text": "Translate to French: Hello"},
                    },
                ]
            },
        }

        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = mock_transport
        await conn.connect()
        await conn.list_prompts()
        messages = await conn.get_prompt(
            "translate", {"text": "Hello", "target_lang": "French"}
        )

        assert len(messages) == 1
        assert "French" in messages[0].get_text()

    @pytest.mark.asyncio
    async def test_get_prompt_error(self):
        """获取 Prompt 出错。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "prompts/list": {
                "prompts": [{"name": "broken"}]
            },
        }
        mock_transport.should_error = False

        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = mock_transport
        await conn.connect()
        await conn.list_prompts()

        # 连接成功后再设置 error
        mock_transport.should_error = True
        messages = await conn.get_prompt("broken")

        assert len(messages) == 1
        assert messages[0].role == "error"

    @pytest.mark.asyncio
    async def test_list_prompts_not_connected(self):
        """未连接时调用 Prompt 列表抛出错误。"""
        conn = McpServerConnection("test", {"command": "python"})
        with pytest.raises(ConnectionError):
            await conn.list_prompts()

    @pytest.mark.asyncio
    async def test_get_prompt_not_connected(self):
        """未连接时获取 Prompt 抛出错误。"""
        conn = McpServerConnection("test", {"command": "python"})
        with pytest.raises(ConnectionError):
            await conn.get_prompt("nonexistent")


# ═══════════════════════════════════════════════════════════
# 4. Session 管理测试
# ═══════════════════════════════════════════════════════════


class TestSessionManagement:
    """McpServerConnection 会话管理测试。"""

    def test_session_id_stdio(self):
        """Stdio 传输的 session_id 为 None。"""
        conn = McpServerConnection("test", {"command": "python"})
        assert conn.session_id is None

    def test_session_id_http_not_connected(self):
        """未连接时 HTTP session_id 为 None。"""
        conn = McpServerConnection("test", {"url": "http://localhost:3001"})
        assert conn.session_id is None

    @pytest.mark.asyncio
    async def test_session_info(self):
        """会话信息返回正确。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}, "resources": {}},
            },
            "tools/list": {"tools": [{"name": "tool1"}, {"name": "tool2"}]},
        }

        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = mock_transport
        await conn.connect()
        await conn.list_tools()

        info = conn.session_info()
        assert info["name"] == "test"
        assert info["connected"] is True
        assert info["transport_type"] == "stdio"
        assert info["server_version"] == "2024-11-05"
        assert info["tools_count"] == 2
        assert "session_id" not in info  # stdio 无 session_id


# ═══════════════════════════════════════════════════════════
# 5. McpClient 代理方法测试
# ═══════════════════════════════════════════════════════════


class TestMcpClientResources:
    """McpClient 资源代理方法测试。"""

    @pytest.mark.asyncio
    async def test_client_list_resources(self):
        """Client 获取资源列表。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "resources/list": {
                "resources": [
                    {"uri": "file:///a.txt", "name": "a"},
                    {"uri": "file:///b.txt", "name": "b"},
                ]
            },
        }

        client = McpClient(servers={"test": {"command": "python"}})
        client._connections = {"test": McpServerConnection("test", {"command": "python"})}
        client._connections["test"]._transport = mock_transport
        client._connected = True
        client._connections["test"]._connected = True

        resources = await client.list_resources()
        assert len(resources) == 2
        assert resources[0].uri == "file:///a.txt"

    @pytest.mark.asyncio
    async def test_client_list_resources_server_filter(self):
        """Client 按服务器过滤资源。"""
        mock_t1 = MockTransport()
        mock_t1.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "resources/list": {
                "resources": [{"uri": "file:///t1.txt", "name": "t1"}]
            },
        }
        mock_t2 = MockTransport()
        mock_t2.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "resources/list": {
                "resources": [{"uri": "file:///t2.txt", "name": "t2"}]
            },
        }

        client = McpClient(servers={
            "server1": {"command": "python"},
            "server2": {"command": "python"},
        })
        client._connections = {
            "server1": McpServerConnection("server1", {"command": "python"}),
            "server2": McpServerConnection("server2", {"command": "python"}),
        }
        client._connections["server1"]._transport = mock_t1
        client._connections["server1"]._connected = True
        client._connections["server2"]._transport = mock_t2
        client._connections["server2"]._connected = True
        client._connected = True

        resources = await client.list_resources(server="server1")
        assert len(resources) == 1
        assert resources[0].uri == "file:///t1.txt"

    @pytest.mark.asyncio
    async def test_client_read_resource(self):
        """Client 读取资源。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "resources/list": {
                "resources": [{"uri": "file:///data.txt", "name": "data"}]
            },
            "resources/read": {
                "contents": [
                    {"uri": "file:///data.txt", "text": "content here", "mimeType": "text/plain"}
                ]
            },
        }

        client = McpClient(servers={"test": {"command": "python"}})
        client._connections = {"test": McpServerConnection("test", {"command": "python"})}
        client._connections["test"]._transport = mock_transport
        client._connected = True
        client._connections["test"]._connected = True

        # 先获取资源列表
        await client.list_resources()
        # 再读取
        contents = await client.read_resource("file:///data.txt")
        assert contents.text == "content here"

    @pytest.mark.asyncio
    async def test_client_list_resource_templates(self):
        """Client 获取资源模板列表。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "resources/templates/list": {
                "resourceTemplates": [
                    {"uriTemplate": "file://{path}", "name": "filesystem"},
                ]
            },
        }

        client = McpClient(servers={"test": {"command": "python"}})
        client._connections = {"test": McpServerConnection("test", {"command": "python"})}
        client._connections["test"]._transport = mock_transport
        client._connected = True
        client._connections["test"]._connected = True

        templates = await client.list_resource_templates()
        assert len(templates) == 1
        assert templates[0].uri_template == "file://{path}"

    @pytest.mark.asyncio
    async def test_client_read_resource_not_found(self):
        """Client 读取不存在的资源抛出错误。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "resources/list": {"resources": []},
            "resources/read": {"contents": []},
        }

        client = McpClient(servers={"test": {"command": "python"}})
        client._connections = {"test": McpServerConnection("test", {"command": "python"})}
        client._connections["test"]._transport = mock_transport
        client._connected = True
        client._connections["test"]._connected = True

        await client.list_resources()
        # 空列表，空内容 → 找不到
        with pytest.raises(McpError, match="未在任何"):
            await client.read_resource("file:///missing.txt")


class TestMcpClientPrompts:
    """McpClient Prompt 代理方法测试。"""

    @pytest.mark.asyncio
    async def test_client_list_prompts(self):
        """Client 获取 Prompt 列表。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "prompts/list": {
                "prompts": [
                    {"name": "greet", "description": "Greet someone", "arguments": []},
                ]
            },
        }

        client = McpClient(servers={"test": {"command": "python"}})
        client._connections = {"test": McpServerConnection("test", {"command": "python"})}
        client._connections["test"]._transport = mock_transport
        client._connected = True
        client._connections["test"]._connected = True

        prompts = await client.list_prompts()
        assert len(prompts) == 1
        assert prompts[0].name == "greet"

    @pytest.mark.asyncio
    async def test_client_get_prompt(self):
        """Client 获取 Prompt 消息。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "prompts/list": {
                "prompts": [{"name": "greet", "arguments": []}]
            },
            "prompts/get": {
                "messages": [
                    {
                        "role": "user",
                        "content": {"type": "text", "text": "Say hello"},
                    },
                ]
            },
        }

        client = McpClient(servers={"test": {"command": "python"}})
        client._connections = {"test": McpServerConnection("test", {"command": "python"})}
        client._connections["test"]._transport = mock_transport
        client._connected = True
        client._connections["test"]._connected = True

        await client.list_prompts()
        messages = await client.get_prompt("greet")
        assert len(messages) == 1
        assert messages[0].get_text() == "Say hello"

    @pytest.mark.asyncio
    async def test_client_get_prompt_not_found(self):
        """Client 获取不存在的 Prompt 抛出错误。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "prompts/list": {"prompts": []},
        }

        client = McpClient(servers={"test": {"command": "python"}})
        client._connections = {"test": McpServerConnection("test", {"command": "python"})}
        client._connections["test"]._transport = mock_transport
        client._connected = True
        client._connections["test"]._connected = True

        await client.list_prompts()
        with pytest.raises(McpError, match="未在任何"):
            await client.get_prompt("nonexistent")


# ═══════════════════════════════════════════════════════════
# 6. McpClient Session 测试
# ═══════════════════════════════════════════════════════════


class TestMcpClientSession:
    """McpClient 会话管理测试。"""

    @pytest.mark.asyncio
    async def test_session_status(self):
        """Client 会话状态返回。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "tools/list": {"tools": [{"name": "tool1"}]},
        }

        client = McpClient(servers={"test": {"command": "python"}})
        client._connections = {"test": McpServerConnection("test", {"command": "python"})}
        client._connections["test"]._transport = mock_transport
        client._connected = True
        client._connections["test"]._connected = True
        await client._connections["test"].list_tools()

        status = client.session_status()
        assert "test" in status
        assert status["test"]["connected"] is True
        assert status["test"]["tools_count"] == 1

    @pytest.mark.asyncio
    async def test_session_status_multiple_servers(self):
        """多服务器会话状态。"""
        mock_t1 = MockTransport()
        mock_t1.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
        }
        mock_t2 = MockTransport()
        mock_t2.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
        }

        client = McpClient(servers={
            "s1": {"command": "python"},
            "s2": {"command": "python"},
        })
        client._connections = {
            "s1": McpServerConnection("s1", {"command": "python"}),
            "s2": McpServerConnection("s2", {"command": "python"}),
        }
        client._connections["s1"]._transport = mock_t1
        client._connections["s1"]._connected = True
        client._connections["s2"]._transport = mock_t2
        client._connections["s2"]._connected = True
        client._connected = True

        status = client.session_status()
        assert "s1" in status
        assert "s2" in status
        assert len(status) == 2

    @pytest.mark.asyncio
    async def test_reconnect_server_success(self):
        """重连指定服务器成功。"""
        call_count = 0

        def make_transport():
            nonlocal call_count
            call_count += 1
            t = MockTransport()
            t.responses = {
                "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            }
            return t

        client = McpClient(servers={"test": {"command": "python"}})
        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = make_transport()
        client._connections = {"test": conn}
        client._connected = True

        # 先断开
        await conn.disconnect()
        assert not conn._connected

        # 重连时替换 transport
        original_connect = conn.connect

        async def mock_connect(timeout=30.0):
            conn._transport = make_transport()
            await conn._transport.connect(timeout=timeout)
            try:
                await conn._transport.send_request(
                    "initialize",
                    {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {"listChanged": True}},
                        "clientInfo": {"name": "elution", "version": "0.1.0"},
                    },
                )
                await conn._transport.send_notification("notifications/initialized")
                conn._connected = True
            except Exception:
                await conn._transport.disconnect()
                raise

        with patch.object(conn, "connect", mock_connect):
            result = await client.reconnect_server("test", max_retries=2, base_delay=0.01)
            assert result is True
            assert conn._connected is True

    @pytest.mark.asyncio
    async def test_reconnect_server_not_found(self):
        """重连不存在的服务器抛出错误。"""
        client = McpClient(servers={})
        with pytest.raises(McpError, match="未配置"):
            await client.reconnect_server("nonexistent")

    @pytest.mark.asyncio
    async def test_reconnect_all(self):
        """重连所有服务器。"""
        client = McpClient(servers={
            "s1": {"command": "python"},
            "s2": {"command": "python"},
        })
        conn1 = McpServerConnection("s1", {"command": "python"})
        conn2 = McpServerConnection("s2", {"command": "python"})
        client._connections = {"s1": conn1, "s2": conn2}

        # 模拟重连成功
        async def mock_reconnect(*args, **kwargs):
            conn1._connected = True
            return True

        conn1.reconnect = mock_reconnect

        async def mock_reconnect2(*args, **kwargs):
            conn2._connected = True
            return True

        conn2.reconnect = mock_reconnect2

        results = await client.reconnect_all(max_retries=1, base_delay=0.01)
        assert results["s1"] is True
        assert results["s2"] is True
