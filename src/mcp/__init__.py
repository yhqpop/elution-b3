"""Elution MCP (Model Context Protocol) 客户端模块。

支持连接外部 MCP 服务器获取远程工具、资源和 Prompt。

传输方式:
  - stdio: JSON-RPC 2.0 over 子进程标准输入输出 (本地 MCP 服务器)
  - http:  HTTP SSE (Server-Sent Events) 传输 (远程 MCP 服务器)

用法:
    from src.mcp import McpClient

    client = McpClient(servers={
        "filesystem": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem", "/data"],
        },
        "github": {
            "url": "http://localhost:3001/mcp",
            "transport": "http",
        },
    })

    await client.connect()
    tools = await client.list_tools()
    resources = await client.list_resources()
    result = await client.call_tool_async("read_file", {"path": "/data/test.txt"})
    await client.disconnect()
"""

from .client import (
    # 客户端
    McpClient,
    # 服务器连接
    McpServerConnection,
    # 传输层
    StdioTransport,
    HttpTransport,
    # 数据结构
    MCPTool,
    MCPResult,
    McpResult,
    MCPResource,
    MCPResourceTemplate,
    MCPResourceContents,
    MCPPrompt,
    MCPPromptMessage,
    # 异常
    McpError,
    McpConnectionError,
    # JSON-RPC 辅助
    _make_request,
    _make_notification,
)

__all__ = [
    # 客户端
    "McpClient",
    "McpServerConnection",
    # 传输层
    "StdioTransport",
    "HttpTransport",
    # 数据结构
    "MCPTool",
    "MCPResult",
    "McpResult",
    "MCPResource",
    "MCPResourceTemplate",
    "MCPResourceContents",
    "MCPPrompt",
    "MCPPromptMessage",
    # 异常
    "McpError",
    "McpConnectionError",
]
