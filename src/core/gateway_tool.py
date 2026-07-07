"""Elution 网关工具接口层 — Gateway Tool.

对标 Hermes Gateway 工具, 作为 agent tool 暴露给模型调用.

核心设计:
1. 统一入口: execute(params) 接收网关操作参数, 路由到 GatewayServer
2. 动作分发: "start","stop","status","sessions","send"
3. 标准化返回: {"status", ...} 格式
4. 参数校验: 对 action 做完整性校验
5. 错误处理: 统一返回 {"status": "error", "error": ...} 格式

参数格式 (示例):
    params = {
        "action": "send",
        "session_id": "sess_xxx",
        "message": {"text": "Hello"},
    }
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from .gateway import GatewayConfig, GatewayMessage, GatewayServer

logger = logging.getLogger(__name__)

# ============================================================================
# 工具 Schema
# ============================================================================

GATEWAY_TOOL_SCHEMA: Dict[str, Any] = {
    "name": "gateway",
    "description": "网关/TUI 工具。管理 WebSocket 网关服务器的启停、状态查询、会话管理和消息发送。",
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["start", "stop", "status", "sessions", "send"],
                "description": "动作类型: start(启动), stop(停止), status(状态), sessions(会话列表), send(发送消息)",
            },
            "session_id": {
                "type": "string",
                "description": "会话 ID (send 动作时必需)",
            },
            "message": {
                "type": "object",
                "description": "消息负载, 包含 text 字段 (send 动作时使用)",
            },
            "config": {
                "type": "object",
                "description": "网关配置 (start 动作时可覆盖默认配置)",
                "properties": {
                    "host": {"type": "string"},
                    "port": {"type": "integer"},
                    "api_key": {"type": "string"},
                    "max_connections": {"type": "integer"},
                    "ping_interval": {"type": "integer"},
                },
            },
        },
        "required": ["action"],
    },
}


# ============================================================================
# 网关工具
# ============================================================================


class GatewayTool:
    """网关 Agent 工具.

    封装 GatewayServer, 作为 agent tool 暴露给模型调用.

    Args:
        server: GatewayServer 实例, 默认创建使用默认配置
        auto_start: 是否自动启动服务器, 默认 False

    示例:
        tool = GatewayTool()
        tool.execute({"action": "start"})
        result = tool.execute({"action": "status"})
        tool.execute({"action": "stop"})
    """

    def __init__(
        self,
        server: GatewayServer | None = None,
        auto_start: bool = False,
    ) -> None:
        """初始化网关工具.

        Args:
            server: GatewayServer 实例, 默认使用默认配置
            auto_start: 是否自动启动服务器
        """
        self.server = server or GatewayServer()
        self._auto_start = auto_start
        if auto_start:
            self.server.start()

    def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """执行网关操作.

        Args:
            params: 参数字典, 必须包含 "action" 字段

        Returns:
            操作结果字典
        """
        action = params.get("action")

        if not action:
            return self._error("缺少必需参数: 'action'")

        # 路由分发
        if action == "start":
            return self._start(params)
        elif action == "stop":
            return self._stop()
        elif action == "status":
            return self._status()
        elif action == "sessions":
            return self._sessions()
        elif action == "send":
            return self._send(params)
        else:
            return self._error(
                f"未知动作: '{action}', 支持: start, stop, status, sessions, send"
            )

    def _start(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """启动服务器.

        Args:
            params: 参数字典, 可选 "config" 覆盖默认配置
        """
        try:
            config = params.get("config")
            if config:
                # 用传入配置创建新服务器
                self.server = GatewayServer(GatewayConfig(**config))

            self.server.start()
            return self._success(self.server.get_status())
        except ValueError as e:
            return self._error(str(e))
        except Exception as e:
            return self._error(f"启动失败: {e}")

    def _stop(self) -> Dict[str, Any]:
        """停止服务器."""
        self.server.stop()
        return self._success({"running": False, "message": "服务器已停止"})

    def _status(self) -> Dict[str, Any]:
        """获取服务器状态."""
        if not self.server.is_running:
            return self._error("服务器未在运行")
        return self._success(self.server.get_status())

    def _sessions(self) -> Dict[str, Any]:
        """获取会话列表."""
        if not self.server.is_running:
            return self._error("服务器未在运行")
        sessions = self.server.get_sessions()
        return self._success({
            "sessions": sessions,
            "count": len(sessions),
        })

    def _send(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """发送消息到指定会话.

        Args:
            params: 参数字典, 需包含 "session_id" 和 "message"
        """
        session_id = params.get("session_id")
        if not session_id:
            return self._error("缺少必需参数: 'session_id'")

        if not self.server.is_running:
            return self._error("服务器未在运行")

        payload = params.get("message", {})
        if not isinstance(payload, dict):
            return self._error("'message' 必须是字典类型")

        try:
            message = GatewayMessage(
                msg_id=self.server._generate_id(),
                msg_type="message",
                payload={"text": payload.get("text", "")},
            )
            response = self.server.handle_message(session_id, message)
            return self._success(response.to_dict())
        except ValueError as e:
            return self._error(str(e))
        except RuntimeError as e:
            return self._error(str(e))
        except Exception as e:
            return self._error(f"发送失败: {e}")

    @staticmethod
    def _success(data: Dict[str, Any]) -> Dict[str, Any]:
        """构建成功结果.

        Args:
            data: 结果数据

        Returns:
            成功结果字典
        """
        return {
            "status": "success",
            **data,
        }

    @staticmethod
    def _error(message: str) -> Dict[str, Any]:
        """构建错误结果.

        Args:
            message: 错误信息

        Returns:
            错误结果字典
        """
        logger.warning("GatewayTool 错误: %s", message)
        return {
            "status": "error",
            "error": message,
        }
