"""MCP (Model Context Protocol) 客户端实现。

逆向自 MCP spec (modelcontextprotocol.io):
  - JSON-RPC 2.0 协议层
  - stdio 传输 (subprocess)
  - HTTP SSE 传输 (httpx)

核心设计:
  - McpClient 管理多个 MCP 服务器的连接
  - 每个服务器独立连接，独立 JSON-RPC 会话
  - 支持同步 (调用 async 包装) 和异步接口
  - 自动初始化握手 (initialize -> initialized notification)
  - 工具发现 (tools/list) 和工具调用 (tools/call)
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════════════════


@dataclass
class MCPTool:
    """MCP 工具描述。

    Attributes:
        name: 工具名称
        description: 工具描述
        input_schema: JSON Schema 输入定义
        server: 所属服务器名称
    """

    name: str
    description: str = ""
    input_schema: Dict[str, Any] = field(default_factory=dict)
    server: str = ""


@dataclass
class MCPResult:
    """MCP 工具调用结果。

    Attributes:
        content: 结果内容列表 [{type: "text", text: "..."}]
        is_error: 是否为错误结果
        server: 来源服务器名称
    """

    content: List[Dict[str, Any]] = field(default_factory=list)
    is_error: bool = False
    server: str = ""

    def get_text(self) -> str:
        """提取所有文本内容并拼接。"""
        parts: List[str] = []
        for item in self.content:
            if item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif item.get("type") == "resource":
                uri_content = item.get("uri", "")
                text_content = item.get("text", "")
                parts.append(f"[{uri_content}] {text_content}")
        return "\n".join(parts)


@dataclass
class MCPResource:
    """MCP 资源描述。

    Attributes:
        uri: 资源 URI (如 file:///data/config.yaml)
        name: 资源名称
        description: 资源描述
        mime_type: MIME 类型
        size: 资源大小 (字节)，-1 表示未知
    """

    uri: str
    name: str = ""
    description: str = ""
    mime_type: str = "text/plain"
    size: int = -1


@dataclass
class MCPResourceTemplate:
    """MCP 资源模板描述。

    用于动态资源，URI 包含参数占位符。
    例如: file://{path} 可匹配 file:///data/*.txt

    Attributes:
        uri_template: URI 模板 (RFC 6570)
        name: 模板名称
        description: 模板描述
        mime_type: MIME 类型
    """

    uri_template: str
    name: str = ""
    description: str = ""
    mime_type: str = "text/plain"


@dataclass
class MCPPromptMessage:
    """MCP Prompt 消息角色与内容。

    Attributes:
        role: 消息角色 (user | assistant)
        content: 消息内容 {type: "text", text: "..."}
    """

    role: str
    content: Dict[str, Any] = field(default_factory=dict)

    def get_text(self) -> str:
        """提取纯文本内容。"""
        if isinstance(self.content, dict):
            if self.content.get("type") == "text":
                return self.content.get("text", "")
            if not self.content:
                return ""
        return str(self.content)


@dataclass
class MCPPrompt:
    """MCP Prompt 描述。

    Attributes:
        name: Prompt 名称
        description: Prompt 描述
        arguments: 参数列表 [{name, description, required}]
    """

    name: str
    description: str = ""
    arguments: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def required_arguments(self) -> List[str]:
        """返回必填参数名称列表。"""
        return [arg["name"] for arg in self.arguments if arg.get("required", False)]


@dataclass
class MCPResourceContents:
    """MCP 资源读取结果内容。

    Attributes:
        uri: 资源 URI
        text: 文本内容 (如果 mime_type 是文本类型)
        blob: 二进制内容 (base64 编码，如果 mime_type 是二进制类型)
        mime_type: MIME 类型
    """

    uri: str
    text: Optional[str] = None
    blob: Optional[str] = None
    mime_type: str = "text/plain"


# ═══════════════════════════════════════════════════════════
# JSON-RPC 2.0 协议层
# ═══════════════════════════════════════════════════════════


def _make_request(method: str, params: Optional[Dict] = None, id: Optional[int] = None) -> Dict:
    """构造 JSON-RPC 2.0 请求。"""
    return {
        "jsonrpc": "2.0",
        "method": method,
        "params": params or {},
        "id": id or next(_request_id_counter()),
    }


def _make_notification(method: str, params: Optional[Dict] = None) -> Dict:
    """构造 JSON-RPC 2.0 通知（无 id，不需响应）。"""
    return {
        "jsonrpc": "2.0",
        "method": method,
        "params": params or {},
    }


def _request_id_counter():
    """生成递增的请求 ID。"""
    counter = 1
    while True:
        yield counter
        counter += 1


# ═══════════════════════════════════════════════════════════
# stdio 传输层
# ═══════════════════════════════════════════════════════════


class StdioTransport:
    """JSON-RPC over stdio (子进程) 传输层。

    使用 asyncio.create_subprocess_exec 启动 MCP 服务器进程，
    通过 stdin/stdout 进行 JSON-RPC 通信。
    """

    def __init__(self, command: str, args: List[str] = None, env: Dict[str, str] = None):
        self.command = command
        self.args = args or []
        self.env = env
        self._process: Optional[asyncio.subprocess.Process] = None
        self._reader_task: Optional[asyncio.Task] = None
        self._pending: Dict[int, asyncio.Future] = {}
        self._lock = asyncio.Lock()
        self._connected = False

    async def connect(self, timeout: float = 30.0) -> None:
        """启动子进程并建立连接。"""
        if self._connected:
            return

        # 准备环境变量
        proc_env: Optional[Dict[str, str]] = None
        if self.env:
            import os
            proc_env = dict(os.environ)
            proc_env.update(self.env)

        self._process = await asyncio.create_subprocess_exec(
            self.command,
            *self.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=proc_env,
        )

        self._connected = True
        self._reader_task = asyncio.create_task(self._read_loop())

        # 等待进程就绪（给一点启动时间）
        try:
            await asyncio.wait_for(self._handshake_done(timeout), timeout=timeout)
        except asyncio.TimeoutError:
            await self.disconnect()
            raise ConnectionError(
                f"MCP stdio 连接超时 ({self.command} {' '.join(self.args)})"
            )

    async def _handshake_done(self, timeout: float) -> None:
        """握手占位 — 等待 reader 任务启动。"""
        await asyncio.sleep(0.1)

    async def _read_loop(self) -> None:
        """读取 stdout 并分派 JSON-RPC 响应。"""
        try:
            while self._connected and self._process and self._process.stdout:
                line = await self._process.stdout.readline()
                if not line:
                    break

                line_str = line.decode("utf-8", errors="replace").strip()
                if not line_str:
                    continue

                # 处理多行 JSON (batch)
                for json_line in line_str.split("\n"):
                    json_line = json_line.strip()
                    if not json_line:
                        continue

                    try:
                        msg = json.loads(json_line)
                    except json.JSONDecodeError:
                        logger.warning(f"Invalid JSON from MCP server: {json_line[:200]}")
                        continue

                    if "id" in msg and msg["id"] in self._pending:
                        future = self._pending.pop(msg["id"])
                        if not future.done():
                            if "error" in msg:
                                future.set_exception(
                                    McpError(msg["error"].get("message", "Unknown error"))
                                )
                            else:
                                future.set_result(msg.get("result", {}))
                    elif "method" in msg:
                        # 服务器推送的通知 (progress, logging 等)
                        logger.debug(f"MCP notification: {msg.get('method')}")
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Stdio read loop error: {e}")

    async def send_request(self, method: str, params: Dict = None, timeout: float = 30.0) -> Dict:
        """发送 JSON-RPC 请求并等待响应。"""
        if not self._connected:
            raise ConnectionError("Transport not connected")

        req = _make_request(method, params)
        req_id = req["id"]

        future: asyncio.Future = asyncio.get_event_loop().create_future()
        self._pending[req_id] = future

        try:
            async with self._lock:
                if self._process and self._process.stdin:
                    data = json.dumps(req) + "\n"
                    self._process.stdin.write(data.encode("utf-8"))
                    await self._process.stdin.drain()

            return await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError:
            self._pending.pop(req_id, None)
            raise McpError(f"MCP 请求超时 ({method}, {timeout}s)")
        except Exception:
            self._pending.pop(req_id, None)
            raise

    async def send_notification(self, method: str, params: Dict = None) -> None:
        """发送 JSON-RPC 通知（不等待响应）。"""
        if not self._connected:
            return

        notif = _make_notification(method, params)
        if self._process and self._process.stdin:
            data = json.dumps(notif) + "\n"
            self._process.stdin.write(data.encode("utf-8"))
            try:
                await self._process.stdin.drain()
            except Exception:
                pass

    async def disconnect(self) -> None:
        """断开连接，清理资源。"""
        self._connected = False

        if self._reader_task:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except (asyncio.CancelledError, Exception):
                pass
            self._reader_task = None

        # 取消所有 pending futures
        for future in self._pending.values():
            if not future.done():
                future.set_exception(ConnectionError("Transport disconnected"))
        self._pending.clear()

        if self._process:
            try:
                self._process.stdin.close()
            except Exception:
                pass
            try:
                self._process.terminate()
                await asyncio.wait_for(self._process.wait(), timeout=5.0)
            except (asyncio.TimeoutError, ProcessLookupError, Exception):
                try:
                    self._process.kill()
                except Exception:
                    pass
            self._process = None


# ═══════════════════════════════════════════════════════════
# HTTP SSE 传输层
# ═══════════════════════════════════════════════════════════


class HttpTransport:
    """JSON-RPC over HTTP SSE 传输层。

    MCP-over-HTTP 协议:
      - 客户端 POST JSON-RPC 请求到 /messages 端点
      - 服务器通过 SSE (EventSource) 推送响应
      - 支持 requestId 匹配请求-响应
    """

    def __init__(self, url: str, headers: Dict[str, str] = None, timeout: float = 30.0):
        self.url = url.rstrip("/")
        self.headers = headers or {}
        self.timeout = timeout
        self._http_client: Optional[httpx.AsyncClient] = None
        self._pending: Dict[str, asyncio.Future] = {}
        self._sse_task: Optional[asyncio.Task] = None
        self._connected = False
        self._session_id: Optional[str] = None

    async def connect(self, timeout: float = 30.0) -> None:
        """建立 HTTP 连接。"""
        if self._connected:
            return

        self._http_client = httpx.AsyncClient(
            base_url=self.url,
            headers={
                "Accept": "application/json, text/event-stream",
                **self.headers,
            },
            timeout=httpx.Timeout(timeout, connect=10.0),
        )

        self._connected = True
        self._sse_task = asyncio.create_task(self._sse_read_loop())

    async def _sse_read_loop(self) -> None:
        """SSE 事件读取循环。"""
        try:
            async with self._http_client.stream(
                "GET", "/messages", headers={"Accept": "text/event-stream"}
            ) as response:
                async for line in response.aiter_lines():
                    if not line or line.startswith(":"):
                        continue

                    if line.startswith("event:"):
                        continue

                    if line.startswith("data:"):
                        data_str = line[5:].strip()
                        if not data_str:
                            continue

                        try:
                            msg = json.loads(data_str)
                        except json.JSONDecodeError:
                            logger.warning(f"Invalid SSE JSON: {data_str[:200]}")
                            continue

                        # SSE 响应包含 sessionId 和 JSON-RPC 消息
                        if "sessionId" in msg and self._session_id is None:
                            self._session_id = msg["sessionId"]

                        if "jsonrpc" in msg:
                            rpc_msg = msg
                            # 有些实现把 jsonrpc 消息包在 root level
                            req_id = rpc_msg.get("id")
                            if req_id is not None and str(req_id) in self._pending:
                                future = self._pending.pop(str(req_id))
                                if not future.done():
                                    if "error" in rpc_msg:
                                        future.set_exception(
                                            McpError(rpc_msg["error"].get("message", "Unknown error"))
                                        )
                                    else:
                                        future.set_result(rpc_msg.get("result", {}))
        except asyncio.CancelledError:
            pass
        except ConnectionError:
            pass
        except Exception as e:
            logger.error(f"SSE read loop error: {e}")

    async def send_request(self, method: str, params: Dict = None, timeout: float = 30.0) -> Dict:
        """发送 HTTP JSON-RPC 请求。"""
        if not self._connected:
            raise ConnectionError("HTTP transport not connected")

        req = _make_request(method, params)
        req_id = str(req["id"])

        future: asyncio.Future = asyncio.get_event_loop().create_future()
        self._pending[req_id] = future

        # POST JSON-RPC 请求
        try:
            response = await self._http_client.post(
                "/messages",
                json=req,
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()

            # 检查是否是同步响应 (某些 MCP 服务器直接返回)
            if response.status_code == 202:
                # 异步模式 — 等待 SSE
                return await asyncio.wait_for(future, timeout=timeout)
            else:
                # 同步响应
                self._pending.pop(req_id, None)
                return response.json()
        except asyncio.TimeoutError:
            self._pending.pop(req_id, None)
            raise McpError(f"MCP HTTP 请求超时 ({method}, {timeout}s)")
        except httpx.HTTPStatusError as e:
            self._pending.pop(req_id, None)
            raise McpError(f"MCP HTTP 错误: {e.response.status_code} {e.response.text[:200]}")
        except Exception:
            self._pending.pop(req_id, None)
            raise

    async def send_notification(self, method: str, params: Dict = None) -> None:
        """发送 HTTP JSON-RPC 通知。"""
        if not self._connected or not self._http_client:
            return

        notif = _make_notification(method, params)
        try:
            await self._http_client.post(
                "/messages",
                json=notif,
                headers={"Content-Type": "application/json"},
            )
        except Exception:
            pass

    async def disconnect(self) -> None:
        """断开 HTTP 连接。"""
        self._connected = False

        if self._sse_task:
            self._sse_task.cancel()
            try:
                await self._sse_task
            except (asyncio.CancelledError, Exception):
                pass
            self._sse_task = None

        for future in self._pending.values():
            if not future.done():
                future.set_exception(ConnectionError("HTTP transport disconnected"))
        self._pending.clear()

        if self._http_client:
            try:
                await self._http_client.aclose()
            except Exception:
                pass
            self._http_client = None


# ═══════════════════════════════════════════════════════════
# 异常定义
# ═══════════════════════════════════════════════════════════


class McpError(Exception):
    """MCP 协议错误。"""
    pass


class McpConnectionError(McpError):
    """MCP 连接错误。"""
    pass


# ═══════════════════════════════════════════════════════════
# MCP 服务器连接 (单个服务器)
# ═══════════════════════════════════════════════════════════


class McpServerConnection:
    """单个 MCP 服务器的连接管理。

    负责:
      - 初始化握手 (initialize)
      - 工具列表缓存
      - 工具调用
    """

    def __init__(self, name: str, config: Dict[str, Any]):
        self.name = name
        self.config = config
        self._transport: Optional[StdioTransport | HttpTransport] = None
        self._tools: List[MCPTool] = []
        self._resources: List[MCPResource] = []
        self._resource_templates: List[MCPResourceTemplate] = []
        self._prompts: List[MCPPrompt] = []
        self._connected = False
        self._server_version: str = ""
        self._server_capabilities: Dict[str, Any] = {}

        # 解析配置
        transport_type = config.get("transport", "stdio")
        if transport_type == "http":
            self._transport_type = "http"
        elif "url" in config:
            self._transport_type = "http"
        else:
            self._transport_type = "stdio"

    async def connect(self, timeout: float = 30.0) -> None:
        """连接到 MCP 服务器并完成初始化握手。"""
        if self._connected:
            return

        # 如果没有 transport，创建一个新的；已有则复用（支持 mock 注入）
        if self._transport is None:
            if self._transport_type == "http":
                self._transport = HttpTransport(
                    url=self.config["url"],
                    headers=self.config.get("headers", {}),
                    timeout=timeout,
                )
            else:
                self._transport = StdioTransport(
                    command=self.config["command"],
                    args=self.config.get("args", []),
                    env=self.config.get("env", {}),
                )

        await self._transport.connect(timeout=timeout)

        # 初始化握手
        try:
            init_result = await self._transport.send_request(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {
                        "tools": {"listChanged": True},
                    },
                    "clientInfo": {
                        "name": "elution",
                        "version": "0.1.0",
                    },
                },
                timeout=timeout,
            )

            self._server_version = init_result.get("protocolVersion", "unknown")
            self._server_capabilities = init_result.get("capabilities", {})

            # 发送 initialized 通知
            await self._transport.send_notification("notifications/initialized")

            self._connected = True
            logger.info(f"MCP server '{self.name}' connected (version={self._server_version})")
        except Exception as e:
            await self._transport.disconnect()
            raise McpConnectionError(f"MCP 服务器 '{self.name}' 初始化失败: {e}")

    async def list_tools(self, timeout: float = 30.0) -> List[MCPTool]:
        """获取服务器提供的工具列表。"""
        if not self._connected:
            raise ConnectionError(f"MCP server '{self.name}' not connected")

        try:
            result = await self._transport.send_request("tools/list", timeout=timeout)
            tools_data = result.get("tools", [])

            self._tools = [
                MCPTool(
                    name=tool.get("name", ""),
                    description=tool.get("description", ""),
                    input_schema=tool.get("inputSchema", {}),
                    server=self.name,
                )
                for tool in tools_data
            ]

            return self._tools
        except McpError as e:
            logger.warning(f"Failed to list tools from '{self.name}': {e}")
            return self._tools  # 返回缓存

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any] = None, timeout: float = 60.0) -> MCPResult:
        """调用远程工具。"""
        if not self._connected:
            raise ConnectionError(f"MCP server '{self.name}' not connected")

        try:
            result = await self._transport.send_request(
                "tools/call",
                {
                    "name": tool_name,
                    "arguments": arguments or {},
                },
                timeout=timeout,
            )

            return MCPResult(
                content=result.get("content", []),
                is_error=result.get("isError", False),
                server=self.name,
            )
        except McpError as e:
            return MCPResult(
                content=[{"type": "text", "text": str(e)}],
                is_error=True,
                server=self.name,
            )

    async def disconnect(self) -> None:
        """断开此服务器的连接。"""
        if self._transport:
            await self._transport.disconnect()
            self._transport = None
        self._connected = False
        logger.info(f"MCP server '{self.name}' disconnected")

    @property
    def is_connected(self) -> bool:
        return self._connected

    # ─── Resources ─────────────────────────────────────────

    async def list_resources(self, timeout: float = 30.0) -> List[MCPResource]:
        """获取服务器提供的资源列表。"""
        if not self._connected:
            raise ConnectionError(f"MCP server '{self.name}' not connected")

        try:
            result = await self._transport.send_request("resources/list", timeout=timeout)
            resources_data = result.get("resources", [])

            self._resources = [
                MCPResource(
                    uri=r.get("uri", ""),
                    name=r.get("name", ""),
                    description=r.get("description", ""),
                    mime_type=r.get("mimeType", "text/plain"),
                )
                for r in resources_data
            ]
            return self._resources
        except McpError as e:
            logger.warning(f"Failed to list resources from '{self.name}': {e}")
            return self._resources  # 返回缓存

    async def list_resource_templates(self, timeout: float = 30.0) -> List[MCPResourceTemplate]:
        """获取服务器提供的资源模板列表。"""
        if not self._connected:
            raise ConnectionError(f"MCP server '{self.name}' not connected")

        try:
            result = await self._transport.send_request(
                "resources/templates/list", timeout=timeout
            )
            templates_data = result.get("resourceTemplates", [])

            self._resource_templates = [
                MCPResourceTemplate(
                    uri_template=t.get("uriTemplate", ""),
                    name=t.get("name", ""),
                    description=t.get("description", ""),
                    mime_type=t.get("mimeType", "text/plain"),
                )
                for t in templates_data
            ]
            return self._resource_templates
        except McpError as e:
            logger.warning(f"Failed to list resource templates from '{self.name}': {e}")
            return self._resource_templates  # 返回缓存

    async def read_resource(
        self, uri: str, timeout: float = 30.0
    ) -> MCPResourceContents:
        """读取指定 URI 的资源内容。

        Args:
            uri: 资源 URI
            timeout: 请求超时

        Returns:
            MCPResourceContents 资源内容
        """
        if not self._connected:
            raise ConnectionError(f"MCP server '{self.name}' not connected")

        try:
            result = await self._transport.send_request(
                "resources/read",
                {"uri": uri},
                timeout=timeout,
            )
            contents_data = result.get("contents", [])

            # 返回第一个资源内容
            if contents_data:
                item = contents_data[0]
                return MCPResourceContents(
                    uri=item.get("uri", uri),
                    text=item.get("text"),
                    blob=item.get("blob"),
                    mime_type=item.get("mimeType", "text/plain"),
                )
            return MCPResourceContents(uri=uri)
        except McpError as e:
            return MCPResourceContents(uri=uri, text=str(e))

    # ─── Prompts ───────────────────────────────────────────

    async def list_prompts(self, timeout: float = 30.0) -> List[MCPPrompt]:
        """获取服务器提供的 Prompt 列表。"""
        if not self._connected:
            raise ConnectionError(f"MCP server '{self.name}' not connected")

        try:
            result = await self._transport.send_request("prompts/list", timeout=timeout)
            prompts_data = result.get("prompts", [])

            self._prompts = [
                MCPPrompt(
                    name=p.get("name", ""),
                    description=p.get("description", ""),
                    arguments=p.get("arguments", []),
                )
                for p in prompts_data
            ]
            return self._prompts
        except McpError as e:
            logger.warning(f"Failed to list prompts from '{self.name}': {e}")
            return self._prompts  # 返回缓存

    async def get_prompt(
        self, name: str, arguments: Dict[str, Any] = None, timeout: float = 30.0
    ) -> List[MCPPromptMessage]:
        """获取指定名称的 Prompt 消息。

        Args:
            name: Prompt 名称
            arguments: Prompt 参数
            timeout: 请求超时

        Returns:
            MCPPromptMessage 消息列表
        """
        if not self._connected:
            raise ConnectionError(f"MCP server '{self.name}' not connected")

        try:
            result = await self._transport.send_request(
                "prompts/get",
                {"name": name, "arguments": arguments or {}},
                timeout=timeout,
            )
            messages_data = result.get("messages", [])

            return [
                MCPPromptMessage(
                    role=m.get("role", "user"),
                    content=m.get("content", {}),
                )
                for m in messages_data
            ]
        except McpError as e:
            return [MCPPromptMessage(role="error", content={"type": "text", "text": str(e)})]

    # ─── Session ───────────────────────────────────────────

    @property
    def session_id(self) -> Optional[str]:
        """返回当前会话 ID (HTTP transport 由服务器分配)。"""
        if isinstance(self._transport, HttpTransport):
            return self._transport._session_id
        return None

    def session_info(self) -> Dict[str, Any]:
        """返回会话诊断信息。"""
        info: Dict[str, Any] = {
            "name": self.name,
            "connected": self._connected,
            "transport_type": self._transport_type,
            "server_version": self._server_version,
            "server_capabilities": self._server_capabilities,
            "tools_count": len(self._tools),
            "resources_count": len(getattr(self, "_resources", [])),
            "prompts_count": len(getattr(self, "_prompts", [])),
        }
        if self.session_id:
            info["session_id"] = self.session_id
        return info

    # ─── Auto-reconnect ────────────────────────────────────

    async def reconnect(self, max_retries: int = 3, base_delay: float = 1.0) -> bool:
        """自动重连，使用指数退避。

        Args:
            max_retries: 最大重试次数
            base_delay: 初始延迟 (秒)

        Returns:
            True 如果重连成功
        """
        await self.disconnect()

        for attempt in range(max_retries):
            delay = base_delay * (2 ** attempt)
            logger.info(
                f"MCP server '{self.name}' reconnect attempt {attempt + 1}/{max_retries} "
                f"(delay={delay}s)"
            )
            await asyncio.sleep(delay)
            try:
                await self.connect()
                logger.info(f"MCP server '{self.name}' reconnected successfully")
                return True
            except Exception as e:
                logger.warning(f"MCP server '{self.name}' reconnect attempt {attempt + 1} failed: {e}")

        logger.error(f"MCP server '{self.name}' reconnection failed after {max_retries} attempts")
        return False


# ═══════════════════════════════════════════════════════════
# MCP 客户端 (多服务器管理)
# ═══════════════════════════════════════════════════════════


class McpClient:
    """MCP 客户端 — 管理多个 MCP 服务器连接。

    Args:
        servers: 服务器配置字典 {name: config}
            config 支持两种格式:
            - stdio: {"command": str, "args": [], "env": {}}
            - http:  {"url": str, "headers": {}, "transport": "http"}

    用法:
        client = McpClient(servers={"fs": {"command": "npx", "args": ["..."]}})
        await client.connect()
        tools = await client.list_tools()
        result = await client.call_tool_async("read_file", {"path": "/tmp/x"})
        await client.disconnect()
    """

    def __init__(self, servers: Dict[str, Dict[str, Any]] = None):
        self.servers = servers or {}
        self._connections: Dict[str, McpServerConnection] = {}
        self._connected = False
        self._default_timeout = 30.0

        # 构建连接
        for name, config in self.servers.items():
            self._connections[name] = McpServerConnection(name, config)

    @property
    def connected_servers(self) -> List[str]:
        """已连接的服务器名称列表。"""
        return [
            name for name, conn in self._connections.items()
            if conn.is_connected
        ]

    @property
    def is_connected(self) -> bool:
        """是否至少有一个服务器已连接。"""
        return any(conn.is_connected for conn in self._connections.values())

    async def connect(self, timeout: float = 30.0) -> List[str]:
        """连接到所有已配置的 MCP 服务器。

        Returns:
            成功连接的服务器名称列表
        """
        connected: List[str] = []
        errors: List[str] = []

        for name, conn in self._connections.items():
            try:
                await conn.connect(timeout=timeout)
                connected.append(name)
            except Exception as e:
                errors.append(f"{name}: {e}")
                logger.error(f"MCP server '{name}' connection failed: {e}")

        if connected:
            self._connected = True

        if errors and not connected:
            raise McpConnectionError(f"所有 MCP 服务器连接失败: {'; '.join(errors)}")

        return connected

    async def connect_async(self, timeout: float = 30.0) -> List[str]:
        """异步连接到所有 MCP 服务器 (并发)。

        与 connect() 的区别: 所有服务器同时连接。
        """
        tasks = [
            asyncio.create_task(conn.connect(timeout=timeout))
            for conn in self._connections.values()
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        connected: List[str] = []
        errors: List[str] = []

        for name, result in zip(self._connections.keys(), results):
            if isinstance(result, Exception):
                errors.append(f"{name}: {result}")
                logger.error(f"MCP server '{name}' connection failed: {result}")
            else:
                connected.append(name)

        if connected:
            self._connected = True

        if errors and not connected:
            raise McpConnectionError(f"所有 MCP 服务器连接失败: {'; '.join(errors)}")

        return connected

    async def list_tools(self, server: str = None, timeout: float = 30.0) -> List[MCPTool]:
        """获取所有（或指定）服务器的工具列表。

        Args:
            server: 指定服务器名称，None 表示所有服务器
            timeout: 请求超时

        Returns:
            合并后的工具列表
        """
        all_tools: List[MCPTool] = []

        targets = {server: self._connections[server]} if server else self._connections

        for name, conn in targets.items():
            if not conn.is_connected:
                logger.warning(f"Server '{name}' not connected, skipping tool list")
                continue
            try:
                tools = await conn.list_tools(timeout=timeout)
                all_tools.extend(tools)
            except Exception as e:
                logger.error(f"Failed to list tools from '{name}': {e}")

        return all_tools

    async def call_tool_async(self, name: str, arguments: Dict[str, Any] = None, timeout: float = 60.0) -> MCPResult:
        """异步调用远程工具。

        自动查找工具所属的服务器并调用。

        Args:
            name: 工具名称
            arguments: 工具参数
            timeout: 请求超时

        Returns:
            MCPResult 工具调用结果

        Raises:
            McpError: 工具未找到或调用失败
        """
        # 查找工具所在的服务器
        target_server: Optional[str] = None
        for sname, conn in self._connections.items():
            if not conn.is_connected:
                continue
            for tool in conn._tools:
                if tool.name == name:
                    target_server = sname
                    break
            if target_server:
                break

        if not target_server:
            # 尝试在所有已连接服务器上查找
            raise McpError(f"工具 '{name}' 未在任何已连接的 MCP 服务器上找到")

        conn = self._connections[target_server]
        return await conn.call_tool(name, arguments or {}, timeout=timeout)

    def call_tool(self, name: str, arguments: Dict[str, Any] = None, timeout: float = 60.0) -> MCPResult:
        """同步调用远程工具 (内部包装 async)。

        Args:
            name: 工具名称
            arguments: 工具参数
            timeout: 请求超时

        Returns:
            MCPResult 工具调用结果
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            raise RuntimeError(
                "call_tool() 不能在已运行的事件循环中调用。请使用 call_tool_async()。"
            )
        return asyncio.run(self.call_tool_async(name, arguments, timeout=timeout))

    # ─── Resources 代理方法 ─────────────────────────────────

    async def list_resources(
        self, server: str = None, timeout: float = 30.0
    ) -> List[MCPResource]:
        """获取所有（或指定）服务器的资源列表。"""
        all_resources: List[MCPResource] = []
        targets = {server: self._connections[server]} if server else self._connections

        for name, conn in targets.items():
            if not conn.is_connected:
                continue
            try:
                resources = await conn.list_resources(timeout=timeout)
                all_resources.extend(resources)
            except Exception as e:
                logger.error(f"Failed to list resources from '{name}': {e}")
        return all_resources

    async def list_resource_templates(
        self, server: str = None, timeout: float = 30.0
    ) -> List[MCPResourceTemplate]:
        """获取所有（或指定）服务器的资源模板列表。"""
        all_templates: List[MCPResourceTemplate] = []
        targets = {server: self._connections[server]} if server else self._connections

        for name, conn in targets.items():
            if not conn.is_connected:
                continue
            try:
                templates = await conn.list_resource_templates(timeout=timeout)
                all_templates.extend(templates)
            except Exception as e:
                logger.error(f"Failed to list resource templates from '{name}': {e}")
        return all_templates

    async def read_resource(
        self, uri: str, timeout: float = 30.0
    ) -> MCPResourceContents:
        """读取指定 URI 的资源内容 (自动查找服务器)。"""
        for name, conn in self._connections.items():
            if not conn.is_connected:
                continue
            # 检查资源是否属于此服务器
            for resource in conn._resources:
                if resource.uri == uri:
                    return await conn.read_resource(uri, timeout=timeout)
            # 如果没有缓存资源列表，尝试直接读取
            contents = await conn.read_resource(uri, timeout=timeout)
            if contents.text is not None or contents.blob is not None:
                return contents
        raise McpError(f"资源 '{uri}' 未在任何已连接的 MCP 服务器上找到")

    # ─── Prompts 代理方法 ───────────────────────────────────

    async def list_prompts(
        self, server: str = None, timeout: float = 30.0
    ) -> List[MCPPrompt]:
        """获取所有（或指定）服务器的 Prompt 列表。"""
        all_prompts: List[MCPPrompt] = []
        targets = {server: self._connections[server]} if server else self._connections

        for name, conn in targets.items():
            if not conn.is_connected:
                continue
            try:
                prompts = await conn.list_prompts(timeout=timeout)
                all_prompts.extend(prompts)
            except Exception as e:
                logger.error(f"Failed to list prompts from '{name}': {e}")
        return all_prompts

    async def get_prompt(
        self, name: str, arguments: Dict[str, Any] = None, timeout: float = 30.0
    ) -> List[MCPPromptMessage]:
        """获取指定名称的 Prompt 消息 (自动查找服务器)。"""
        for sname, conn in self._connections.items():
            if not conn.is_connected:
                continue
            for prompt in conn._prompts:
                if prompt.name == name:
                    return await conn.get_prompt(name, arguments or {}, timeout=timeout)
        raise McpError(f"Prompt '{name}' 未在任何已连接的 MCP 服务器上找到")

    # ─── Session 管理 ──────────────────────────────────────

    def session_status(self) -> Dict[str, Any]:
        """返回所有服务器的会话状态摘要。"""
        return {
            name: conn.session_info()
            for name, conn in self._connections.items()
        }

    async def reconnect_server(
        self, server: str, max_retries: int = 3, base_delay: float = 1.0
    ) -> bool:
        """重连指定服务器。"""
        if server not in self._connections:
            raise McpError(f"服务器 '{server}' 未配置")
        return await self._connections[server].reconnect(max_retries, base_delay)

    async def reconnect_all(
        self, max_retries: int = 3, base_delay: float = 1.0
    ) -> Dict[str, bool]:
        """重连所有服务器。"""
        tasks = [
            asyncio.create_task(conn.reconnect(max_retries, base_delay))
            for conn in self._connections.values()
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        return {
            name: not isinstance(result, Exception)
            for name, result in zip(self._connections.keys(), results)
        }

    async def disconnect(self) -> None:
        """断开所有 MCP 服务器连接。"""
        tasks = [conn.disconnect() for conn in self._connections.values()]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._connected = False
        logger.info("All MCP servers disconnected")

    async def __aenter__(self):
        """异步上下文管理器入口。"""
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器出口。"""
        await self.disconnect()
        return False

# 别名，兼容 McpResult 命名
McpResult = MCPResult
