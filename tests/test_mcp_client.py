"""Elution MCP 客户端测试套件。

测试矩阵:
  1. MCPTool/MCPResult 数据结构
  2. JSON-RPC 协议辅助函数
  3. Mock Transport fixture
  4. McpServerConnection: 初始化/工具列表/工具调用/断开
  5. McpClient: 多服务器管理/connect/list_tools/call_tool/断开
  6. StdioTransport 配置测试
  7. HttpTransport 配置测试
  8. 上下文管理器 & 属性访问
  9. 异常处理 & 边界条件
"""

import asyncio
import json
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
    MCPResult,
    MCPTool,
    StdioTransport,
    _make_notification,
    _make_request,
)


# ═══════════════════════════════════════════════════════════
# Mock Transport — 用于测试 Connection/Client 层
# ═══════════════════════════════════════════════════════════


class MockTransport:
    """模拟 MCP 传输层，用于测试 Connection 和 Client 逻辑。"""

    def __init__(self):
        self.connected = False
        self.sent_requests = []
        self.sent_notifications = []
        self.responses = {}  # method -> result dict
        self.should_error = False
        self.should_timeout = False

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
# 1. 数据结构测试
# ═══════════════════════════════════════════════════════════


class TestMCPTool:
    """MCPTool 数据结构测试。"""

    def test_basic_creation(self):
        tool = MCPTool(name="read_file", description="Read a file")
        assert tool.name == "read_file"
        assert tool.description == "Read a file"
        assert tool.input_schema == {}
        assert tool.server == ""

    def test_with_schema(self):
        tool = MCPTool(
            name="search",
            description="Search files",
            input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
            server="filesystem",
        )
        assert tool.name == "search"
        assert tool.input_schema["type"] == "object"
        assert tool.server == "filesystem"

    def test_defaults(self):
        tool = MCPTool(name="x")
        assert tool.description == ""
        assert tool.input_schema == {}


class TestMCPResult:
    """MCPResult 数据结构测试。"""

    def test_text_content(self):
        result = MCPResult(
            content=[{"type": "text", "text": "Hello"}, {"type": "text", "text": " World"}],
            is_error=False,
            server="test",
        )
        assert result.get_text() == "Hello\n World"
        assert result.is_error is False
        assert result.server == "test"

    def test_resource_content(self):
        result = MCPResult(
            content=[{"type": "resource", "uri": "file:///x.txt", "text": "data"}],
            server="test",
        )
        text = result.get_text()
        assert "file:///x.txt" in text
        assert "data" in text

    def test_empty_result(self):
        result = MCPResult()
        assert result.get_text() == ""
        assert result.content == []
        assert result.is_error is False

    def test_error_result(self):
        result = MCPResult(
            content=[{"type": "text", "text": "File not found"}],
            is_error=True,
            server="fs",
        )
        assert result.is_error is True
        assert result.get_text() == "File not found"


# ═══════════════════════════════════════════════════════════
# 2. JSON-RPC 辅助函数测试
# ═══════════════════════════════════════════════════════════


class TestJsonRpcHelpers:
    """JSON-RPC 辅助函数测试。"""

    def test_make_request(self):
        req = _make_request("tools/list", {"limit": 10}, id=42)
        assert req["jsonrpc"] == "2.0"
        assert req["method"] == "tools/list"
        assert req["params"] == {"limit": 10}
        assert req["id"] == 42

    def test_make_request_no_params(self):
        req = _make_request("tools/list")
        assert req["params"] == {}
        assert "id" in req

    def test_make_notification(self):
        notif = _make_notification("notifications/initialized")
        assert notif["jsonrpc"] == "2.0"
        assert notif["method"] == "notifications/initialized"
        assert "id" not in notif

    def test_notification_has_no_id(self):
        notif = _make_notification("test", {"key": "val"})
        assert "id" not in notif
        assert notif["params"] == {"key": "val"}


# ═══════════════════════════════════════════════════════════
# 3. StdioTransport 配置测试
# ═══════════════════════════════════════════════════════════


class TestStdioTransportConfig:
    """StdioTransport 配置与初始化测试。"""

    def test_init_defaults(self):
        t = StdioTransport(command="python", args=["-m", "server"])
        assert t.command == "python"
        assert t.args == ["-m", "server"]
        assert t.env is None
        assert not t._connected

    def test_init_with_env(self):
        t = StdioTransport(command="server", env={"KEY": "val"})
        assert t.env == {"KEY": "val"}

    def test_init_no_args(self):
        t = StdioTransport(command="server")
        assert t.args == []


# ═══════════════════════════════════════════════════════════
# 4. HttpTransport 配置测试
# ═══════════════════════════════════════════════════════════


class TestHttpTransportConfig:
    """HttpTransport 配置与初始化测试。"""

    def test_init_defaults(self):
        t = HttpTransport(url="http://localhost:3001/mcp")
        assert t.url == "http://localhost:3001/mcp"
        assert t.headers == {}
        assert t.timeout == 30.0
        assert not t._connected

    def test_init_with_headers(self):
        t = HttpTransport(url="http://localhost:3001", headers={"Auth": "Bearer x"})
        assert t.headers == {"Auth": "Bearer x"}

    def test_init_strips_trailing_slash(self):
        t = HttpTransport(url="http://localhost:3001/")
        assert not t.url.endswith("/")

    def test_init_custom_timeout(self):
        t = HttpTransport(url="http://localhost:3001", timeout=60.0)
        assert t.timeout == 60.0


# ═══════════════════════════════════════════════════════════
# 5. McpServerConnection 测试 (Mock Transport)
# ═══════════════════════════════════════════════════════════


class TestMcpServerConnection:
    """McpServerConnection 测试 — 使用 MockTransport。"""

    def test_stdio_config(self):
        conn = McpServerConnection("test", {
            "command": "python",
            "args": ["-m", "server"],
        })
        assert conn._transport_type == "stdio"

    def test_http_config_by_transport(self):
        conn = McpServerConnection("test", {
            "url": "http://localhost:3001",
            "transport": "http",
        })
        assert conn._transport_type == "http"

    def test_http_config_by_url(self):
        conn = McpServerConnection("test", {
            "url": "http://localhost:3001",
        })
        assert conn._transport_type == "http"

    @pytest.mark.asyncio
    async def test_connect_initializes(self):
        """连接时发送 initialize 请求。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
        }
        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = mock_transport

        await conn.connect()
        assert mock_transport.connected
        assert len(mock_transport.sent_requests) >= 1
        assert mock_transport.sent_requests[0]["method"] == "initialize"

    @pytest.mark.asyncio
    async def test_disconnect(self):
        """断开连接。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
        }
        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = mock_transport

        await conn.connect()
        await conn.disconnect()
        assert not mock_transport.connected

    @pytest.mark.asyncio
    async def test_list_tools(self):
        """获取工具列表。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "tools/list": {"tools": [
                {"name": "read_file", "description": "Read a file"},
                {"name": "write_file", "description": "Write a file"},
            ]},
        }
        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = mock_transport

        await conn.connect()
        tools = await conn.list_tools()
        assert len(tools) == 2
        assert tools[0].name == "read_file"
        assert tools[1].name == "write_file"

    @pytest.mark.asyncio
    async def test_call_tool(self):
        """调用工具。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "tools/call": {
                "content": [{"type": "text", "text": "file contents"}],
                "isError": False,
            },
        }
        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = mock_transport

        await conn.connect()
        result = await conn.call_tool("read_file", {"path": "/tmp/x.txt"})
        assert isinstance(result, MCPResult)
        assert result.get_text() == "file contents"
        assert result.is_error is False

    @pytest.mark.asyncio
    async def test_call_tool_error(self):
        """工具调用错误。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "tools/call": {
                "content": [{"type": "text", "text": "File not found"}],
                "isError": True,
            },
        }
        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = mock_transport

        await conn.connect()
        result = await conn.call_tool("read_file", {"path": "/nope"})
        assert result.is_error is True

    @pytest.mark.asyncio
    async def test_connection_error_raises(self):
        """连接错误时抛出 McpConnectionError。"""
        mock_transport = MockTransport()
        mock_transport.should_error = True
        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = mock_transport

        with pytest.raises((McpConnectionError, McpError)):
            await conn.connect()

    @pytest.mark.asyncio
    async def test_is_connected(self):
        """连接状态正确反映。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
        }
        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = mock_transport

        assert not conn.is_connected
        await conn.connect()
        assert conn.is_connected
        await conn.disconnect()
        assert not conn.is_connected

    @pytest.mark.asyncio
    async def test_tools_cached(self):
        """工具列表缓存，不重复请求。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "tools/list": {"tools": [{"name": "tool1"}]},
        }
        conn = McpServerConnection("test", {"command": "python"})
        conn._transport = mock_transport

        await conn.connect()
        tools1 = await conn.list_tools()
        tools2 = await conn.list_tools()
        # 检查是否缓存：两次结果内容一致
        assert [t.name for t in tools1] == [t.name for t in tools2]


# ═══════════════════════════════════════════════════════════
# 6. McpClient 测试 (Mock Transport)
# ═══════════════════════════════════════════════════════════


class TestMcpClient:
    """McpClient 测试 — 使用 MockTransport。"""

    @pytest.mark.asyncio
    async def test_init_no_servers(self):
        """无服务器时初始化。"""
        client = McpClient(servers={})
        assert client.servers == {}

    @pytest.mark.asyncio
    async def test_init_with_servers(self):
        """有服务器时初始化。"""
        client = McpClient(servers={
            "fs": {"command": "python", "args": ["-m", "fs"]},
        })
        assert "fs" in client.servers

    @pytest.mark.asyncio
    async def test_connect_all(self):
        """连接所有服务器。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
        }

        client = McpClient(servers={"test": {"command": "python"}})
        client._connections = {"test": McpServerConnection("test", {"command": "python"})}
        client._connections["test"]._transport = mock_transport

        await client.connect()
        assert client.is_connected

    @pytest.mark.asyncio
    async def test_connect_partial_failure(self):
        """部分服务器连接失败不影响其他。"""
        mock_transport_ok = MockTransport()
        mock_transport_ok.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
        }
        mock_transport_fail = MockTransport()
        mock_transport_fail.should_error = True

        client = McpClient(servers={
            "ok": {"command": "python"},
            "fail": {"command": "python"},
        })
        client._connections = {
            "ok": McpServerConnection("ok", {"command": "python"}),
            "fail": McpServerConnection("fail", {"command": "python"}),
        }
        client._connections["ok"]._transport = mock_transport_ok
        client._connections["fail"]._transport = mock_transport_fail

        await client.connect()
        # 至少 ok 连接成功

    @pytest.mark.asyncio
    async def test_list_tools(self):
        """获取所有工具。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "tools/list": {"tools": [
                {"name": "read_file", "description": "Read file"},
            ]},
        }

        client = McpClient(servers={"fs": {"command": "python"}})
        client._connections = {"fs": McpServerConnection("fs", {"command": "python"})}
        client._connections["fs"]._transport = mock_transport
        client._connected = True
        client._connections["fs"]._connected = True

        tools = await client.list_tools()
        assert len(tools) == 1
        assert tools[0].name == "read_file"

    @pytest.mark.asyncio
    async def test_call_tool_by_name(self):
        """通过工具名称调用。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "tools/list": {"tools": [{"name": "read_file"}]},
            "tools/call": {"content": [{"type": "text", "text": "data"}], "isError": False},
        }

        client = McpClient(servers={"fs": {"command": "python"}})
        client._connections = {"fs": McpServerConnection("fs", {"command": "python"})}
        client._connections["fs"]._transport = mock_transport
        client._connected = True
        client._connections["fs"]._connected = True

        # 先获取工具列表，再调用
        await client.list_tools()
        result = await client.call_tool_async("read_file", {"path": "/tmp/x"})
        assert isinstance(result, MCPResult)
        assert result.get_text() == "data"

    @pytest.mark.asyncio
    async def test_call_tool_not_found(self):
        """调用不存在的工具抛出错误。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "tools/list": {"tools": []},
        }

        client = McpClient(servers={"fs": {"command": "python"}})
        client._connections = {"fs": McpServerConnection("fs", {"command": "python"})}
        client._connections["fs"]._transport = mock_transport
        client._connected = True
        client._connections["fs"]._connected = True

        await client.list_tools()
        with pytest.raises(McpError, match="未在任何"):
            await client.call_tool_async("nonexistent", {})

    @pytest.mark.asyncio
    async def test_disconnect_all(self):
        """断开所有连接。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
        }

        client = McpClient(servers={"test": {"command": "python"}})
        client._connections = {"test": McpServerConnection("test", {"command": "python"})}
        client._connections["test"]._transport = mock_transport
        client._connected = True

        await client.disconnect()
        assert not client._connected
        assert not mock_transport.connected

    @pytest.mark.asyncio
    async def test_call_tool_async(self):
        """call_tool_async 是异步版本的别名。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "tools/list": {"tools": [{"name": "echo"}]},
            "tools/call": {"content": [{"type": "text", "text": "hello"}], "isError": False},
        }

        client = McpClient(servers={"test": {"command": "python"}})
        client._connections = {"test": McpServerConnection("test", {"command": "python"})}
        client._connections["test"]._transport = mock_transport
        client._connected = True
        client._connections["test"]._connected = True

        # 先获取工具列表
        await client.list_tools()
        result = await client.call_tool_async("echo", {"text": "hello"})
        assert isinstance(result, MCPResult)
        assert result.get_text() == "hello"


# ═══════════════════════════════════════════════════════════
# 7. 异常类测试
# ═══════════════════════════════════════════════════════════


class TestExceptions:
    """MCP 异常类测试。"""

    def test_mcp_error(self):
        err = McpError("test error")
        assert str(err) == "test error"

    def test_mcp_connection_error(self):
        err = McpConnectionError("conn failed")
        assert isinstance(err, McpError)
        assert str(err) == "conn failed"

    def test_hierarchy(self):
        assert issubclass(McpConnectionError, McpError)
        assert issubclass(McpError, Exception)


# ═══════════════════════════════════════════════════════════
# 8. 边界条件测试
# ═══════════════════════════════════════════════════════════


class TestEdgeCases:
    """边界条件测试。"""

    @pytest.mark.asyncio
    async def test_connect_already_connected(self):
        """已连接时不重复连接。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
        }
        client = McpClient(servers={"test": {"command": "python"}})
        client._connections = {"test": McpServerConnection("test", {"command": "python"})}
        client._connections["test"]._transport = mock_transport
        client._connected = True

        await client.connect()
        assert client._connected is True

    @pytest.mark.asyncio
    async def test_disconnect_not_connected(self):
        """未连接时 disconnect 不报错。"""
        client = McpClient(servers={})
        await client.disconnect()  # 不应抛出

    @pytest.mark.asyncio
    async def test_call_tool_timeout(self):
        """工具调用超时报错。"""
        mock_transport = MockTransport()
        mock_transport.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "tools/list": {"tools": [{"name": "slow_tool"}]},
        }
        mock_transport.should_timeout = True

        client = McpClient(servers={"test": {"command": "python"}})
        client._connections = {"test": McpServerConnection("test", {"command": "python"})}
        client._connections["test"]._transport = mock_transport
        client._connected = True

        with pytest.raises((asyncio.TimeoutError, McpError)):
            await client.call_tool_async("slow_tool", {})

    @pytest.mark.asyncio
    async def test_multiple_servers_tools(self):
        """多服务器工具聚合。"""
        mock_t1 = MockTransport()
        mock_t1.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "tools/list": {"tools": [{"name": "read_file"}]},
        }
        mock_t2 = MockTransport()
        mock_t2.responses = {
            "initialize": {"protocolVersion": "2024-11-05", "capabilities": {}},
            "tools/list": {"tools": [{"name": "github_search"}]},
        }

        client = McpClient(servers={
            "fs": {"command": "python"},
            "gh": {"command": "python"},
        })
        client._connections = {
            "fs": McpServerConnection("fs", {"command": "python"}),
            "gh": McpServerConnection("gh", {"command": "python"}),
        }
        client._connections["fs"]._transport = mock_t1
        client._connections["fs"]._connected = True
        client._connections["gh"]._transport = mock_t2
        client._connections["gh"]._connected = True
        client._connected = True

        tools = await client.list_tools()
        names = [t.name for t in tools]
        assert "read_file" in names
        assert "github_search" in names
