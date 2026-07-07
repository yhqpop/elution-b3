"""Elution 网关/TUI 模块 — Gateway & Terminal UI.

对标 Hermes Gateway, 提供 WebSocket 服务器暴露 Agent API 端点.

核心设计:
1. 消息协议: JSON 消息带 type, id, payload
2. 支持消息类型: "message"(聊天), "ping", "pong", "config", "status", "error"
3. API Key / Token 认证
4. 并发会话管理
5. TUI 斜杠命令接口 (终端 UI)
6. 默认 mock 模式, 无需外部依赖即可测试

架构:
- GatewayConfig 封装服务器配置
- GatewayMessage 封装消息协议
- GatewaySession 封装会话管理
- GatewayServer 封装核心服务器逻辑
"""

from __future__ import annotations

import logging
import secrets
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ============================================================================
# 常量
# ============================================================================

DEFAULT_HOST: str = "127.0.0.1"
DEFAULT_PORT: int = 8765
DEFAULT_PING_INTERVAL: int = 30
DEFAULT_MAX_CONNECTIONS: int = 100
DEFAULT_API_KEY: str = ""
DEFAULT_ALLOWED_ORIGINS: List[str] = ["*"]
MAX_MESSAGE_SIZE: int = 65536  # 64KB

# 合法的消息类型
VALID_MESSAGE_TYPES: List[str] = [
    "message",
    "ping",
    "pong",
    "config",
    "status",
    "error",
]


# ============================================================================
# 配置数据类
# ============================================================================


@dataclass
class GatewayConfig:
    """网关服务器配置.

    Attributes:
        host: 服务器监听地址
        port: 服务器监听端口
        api_key: API Key, 用于认证 (空字符串表示跳过认证)
        max_connections: 最大并发连接数
        ping_interval: Ping/Pong 心跳间隔 (秒)
        allowed_origins: 允许的跨域来源列表
    """

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    api_key: str = DEFAULT_API_KEY
    max_connections: int = DEFAULT_MAX_CONNECTIONS
    ping_interval: int = DEFAULT_PING_INTERVAL
    allowed_origins: List[str] = field(default_factory=lambda: DEFAULT_ALLOWED_ORIGINS)

    def __post_init__(self) -> None:
        """校验配置参数."""
        if self.port < 1 or self.port > 65535:
            raise ValueError(f"端口号必须在 1-65535 范围内, 当前: {self.port}")
        if self.max_connections < 1:
            raise ValueError(f"最大连接数必须 >= 1, 当前: {self.max_connections}")
        if self.ping_interval < 1:
            raise ValueError(f"Ping 间隔必须 >= 1, 当前: {self.ping_interval}")
        if not self.host:
            raise ValueError("主机地址不能为空")

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典."""
        return {
            "host": self.host,
            "port": self.port,
            "api_key": "***" if self.api_key else "",
            "max_connections": self.max_connections,
            "ping_interval": self.ping_interval,
            "allowed_origins": list(self.allowed_origins),
        }


# ============================================================================
# 消息数据类
# ============================================================================


@dataclass
class GatewayMessage:
    """网关消息协议.

    Attributes:
        msg_id: 消息唯一标识
        msg_type: 消息类型 (message|ping|pong|config|status|error)
        payload: 消息负载 (dict)
        timestamp: 消息时间戳
    """

    msg_id: str
    msg_type: str
    payload: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        """校验消息类型."""
        if self.msg_type not in VALID_MESSAGE_TYPES:
            raise ValueError(
                f"无效的消息类型: '{self.msg_type}', "
                f"合法类型: {VALID_MESSAGE_TYPES}"
            )

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典 (JSON 友好)."""
        return {
            "id": self.msg_id,
            "type": self.msg_type,
            "payload": self.payload,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> GatewayMessage:
        """从字典反序列化."""
        return cls(
            msg_id=data["id"],
            msg_type=data["type"],
            payload=data.get("payload", {}),
            timestamp=data.get("timestamp", time.time()),
        )


# ============================================================================
# 会话数据类
# ============================================================================


@dataclass
class GatewaySession:
    """网关会话.

    Attributes:
        session_id: 会话唯一标识
        client_addr: 客户端地址 (host:port)
        connected_at: 连接时间戳
        message_count: 消息计数
        last_activity: 最后活动时间戳
        metadata: 附加元数据
    """

    session_id: str
    client_addr: str
    connected_at: float = field(default_factory=time.time)
    message_count: int = 0
    last_activity: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def update_activity(self) -> None:
        """更新最后活动时间与消息计数."""
        self.last_activity = time.time()
        self.message_count += 1

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典."""
        return {
            "session_id": self.session_id,
            "client_addr": self.client_addr,
            "connected_at": self.connected_at,
            "message_count": self.message_count,
            "last_activity": self.last_activity,
            "metadata": dict(self.metadata),
        }


# ============================================================================
# 网关服务器
# ============================================================================


class GatewayServer:
    """Elution 网关 WebSocket 服务器.

    提供消息协议路由、会话管理、ping/pong 心跳、配置热更新.
    默认使用 mock 模式, 不启动真实 WebSocket 监听器.

    Args:
        config: GatewayConfig 实例, 默认使用默认配置

    示例:
        server = GatewayServer()
        server.start()
        resp = server.handle_message("sess_1", GatewayMessage("msg_1", "ping", {}))
        print(resp.to_dict())
        server.stop()
    """

    def __init__(self, config: GatewayConfig | None = None) -> None:
        """初始化网关服务器.

        Args:
            config: 配置实例, 默认使用默认配置
        """
        self.config = config or GatewayConfig()
        self._sessions: Dict[str, GatewaySession] = {}
        self._running: bool = False
        self._started_at: Optional[float] = None
        self._total_messages: int = 0
        self._config_updates: List[Dict[str, Any]] = []

    @property
    def is_running(self) -> bool:
        """服务器是否正在运行."""
        return self._running

    @property
    def session_count(self) -> int:
        """当前活跃会话数."""
        return len(self._sessions)

    def start(self) -> None:
        """启动服务器 (mock 模式).

        设置运行标志, 记录启动时间. 生产环境下会启动真实 WebSocket 监听.
        """
        if self._running:
            logger.warning("服务器已经在运行")
            return
        self._running = True
        self._started_at = time.time()
        logger.info(
            "网关服务器启动 (mock): %s:%d, 最大连接: %d",
            self.config.host, self.config.port, self.config.max_connections,
        )

    def stop(self) -> None:
        """停止服务器.

        关闭所有会话, 清除会话数据.
        """
        if not self._running:
            logger.warning("服务器未在运行")
            return
        self._running = False
        self._sessions.clear()
        logger.info("网关服务器已停止, 会话已清理")

    def handle_message(
        self, session_id: str, message: GatewayMessage
    ) -> GatewayMessage:
        """处理入站消息, 按类型路由到对应处理器.

        Args:
            session_id: 会话 ID
            message: GatewayMessage 实例

        Returns:
            响应消息

        Raises:
            RuntimeError: 服务器未启动时抛出
            ValueError: 会话不存在时抛出
        """
        if not self._running:
            raise RuntimeError("服务器未启动, 请先调用 start()")

        if session_id not in self._sessions:
            raise ValueError(f"会话不存在: '{session_id}'")

        self._sessions[session_id].update_activity()
        self._total_messages += 1

        # 按消息类型路由
        if message.msg_type == "ping":
            return self.handle_ping(session_id)
        elif message.msg_type == "message":
            return self.handle_chat(session_id, message)
        elif message.msg_type == "config":
            return self.handle_config(session_id, message)
        elif message.msg_type == "status":
            return self._handle_status(session_id, message)
        else:
            # pong 和 error 类型通常作为响应, 但也接受入站
            return self._handle_passthrough(session_id, message)

    def handle_ping(self, session_id: str) -> GatewayMessage:
        """处理 Ping 消息, 返回 Pong 响应.

        Args:
            session_id: 会话 ID

        Returns:
            pong 类型的 GatewayMessage
        """
        return GatewayMessage(
            msg_id=self._generate_id(),
            msg_type="pong",
            payload={"status": "ok", "server_time": time.time()},
        )

    def handle_chat(
        self, session_id: str, message: GatewayMessage
    ) -> GatewayMessage:
        """处理聊天消息, 转发给 Agent 并返回响应.

        Args:
            session_id: 会话 ID
            message: 包含聊天内容的消息

        Returns:
            包含 Agent 响应的消息

        Note:
            Mock 模式下返回模拟 Agent 响应.
        """
        user_text = message.payload.get("text", "")
        # Mock agent response
        response_text = (
            f"[Agent] Received: {user_text[:100]}"
            if user_text
            else "[Agent] Empty message received"
        )
        return GatewayMessage(
            msg_id=self._generate_id(),
            msg_type="message",
            payload={
                "text": response_text,
                "from": "agent",
                "original_id": message.msg_id,
            },
        )

    def handle_config(
        self, session_id: str, message: GatewayMessage
    ) -> GatewayMessage:
        """处理配置更新消息.

        支持热更新以下运行时配置:
        - ping_interval: 心跳间隔
        - max_connections: 最大连接数
        - allowed_origins: 允许的来源

        Args:
            session_id: 会话 ID
            message: 包含配置更新的负载

        Returns:
            确认消息
        """
        updates = message.payload.get("updates", {})
        self._config_updates.append({"session_id": session_id, "updates": updates})

        # 应用配置更新
        if "ping_interval" in updates:
            val = int(updates["ping_interval"])
            if val >= 1:
                self.config.ping_interval = val
        if "max_connections" in updates:
            val = int(updates["max_connections"])
            if val >= 1:
                self.config.max_connections = val
        if "allowed_origins" in updates:
            origins = updates["allowed_origins"]
            if isinstance(origins, list):
                self.config.allowed_origins = origins

        return GatewayMessage(
            msg_id=self._generate_id(),
            msg_type="config",
            payload={"status": "updated", "config": self.config.to_dict()},
        )

    def _handle_status(
        self, session_id: str, message: GatewayMessage
    ) -> GatewayMessage:
        """处理状态查询消息.

        Args:
            session_id: 会话 ID
            message: 入站消息

        Returns:
            包含服务器状态的响应
        """
        return GatewayMessage(
            msg_id=self._generate_id(),
            msg_type="status",
            payload=self.get_status(),
        )

    def _handle_passthrough(
        self, session_id: str, message: GatewayMessage
    ) -> GatewayMessage:
        """透传处理 (pong/error 类型).

        Args:
            session_id: 会话 ID
            message: 入站消息

        Returns:
            确认消息
        """
        return GatewayMessage(
            msg_id=self._generate_id(),
            msg_type="status",
            payload={"ack": True, "original_type": message.msg_type},
        )

    def get_status(self) -> Dict[str, Any]:
        """获取服务器状态.

        Returns:
            状态字典, 包含运行状态、会话数、总消息数等
        """
        uptime = 0.0
        if self._started_at:
            uptime = time.time() - self._started_at

        return {
            "running": self._running,
            "host": self.config.host,
            "port": self.config.port,
            "session_count": self.session_count,
            "total_messages": self._total_messages,
            "max_connections": self.config.max_connections,
            "ping_interval": self.config.ping_interval,
            "uptime": round(uptime, 2),
            "started_at": self._started_at,
        }

    def get_sessions(self) -> List[Dict[str, Any]]:
        """获取所有活跃会话列表.

        Returns:
            会话字典列表
        """
        return [s.to_dict() for s in self._sessions.values()]

    def create_session(
        self, client_addr: str, session_id: str | None = None
    ) -> GatewaySession:
        """创建新会话.

        Args:
            client_addr: 客户端地址
            session_id: 可选会话 ID, 默认自动生成

        Returns:
            新创建的 GatewaySession

        Raises:
            RuntimeError: 达到最大连接数限制
        """
        if len(self._sessions) >= self.config.max_connections:
            raise RuntimeError(
                f"达到最大连接数限制 ({self.config.max_connections})"
            )

        sid = session_id or self._generate_id()
        session = GatewaySession(session_id=sid, client_addr=client_addr)
        self._sessions[sid] = session
        logger.info("新会话创建: %s (来自 %s)", sid, client_addr)
        return session

    def close_session(self, session_id: str) -> bool:
        """关闭指定会话.

        Args:
            session_id: 要关闭的会话 ID

        Returns:
            True 如果会话被成功关闭, False 如果会话不存在
        """
        if session_id in self._sessions:
            del self._sessions[session_id]
            logger.info("会话关闭: %s", session_id)
            return True
        logger.warning("尝试关闭不存在的会话: %s", session_id)
        return False

    def authenticate(self, api_key: str) -> bool:
        """验证 API Key.

        Args:
            api_key: 客户端提供的 API Key

        Returns:
            True 如果认证通过
        """
        if not self.config.api_key:
            return True  # 未设置 API Key 则跳过认证
        return secrets.compare_digest(self.config.api_key, api_key)

    @staticmethod
    def _generate_id() -> str:
        """生成消息/会话 ID.

        Returns:
            UUID 格式的字符串
        """
        return str(uuid.uuid4())
