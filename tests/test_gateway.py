"""Elution Gateway/TUI 测试套件 — Phase 11.12.

覆盖:
1. GatewayConfig 数据类 — 默认值、自定义值、校验
2. GatewayMessage 数据类 — 创建、序列化、全消息类型
3. GatewaySession 数据类 — 创建、更新、序列化
4. GatewayServer — 启停、消息路由、ping/pong、聊天、配置、状态、会话
5. GatewayTool — 全部动作执行、参数校验、错误处理
6. 边界情况 — 最大连接数、无效会话、未知消息类型、服务器未启动
7. Schema — 结构、参数定义
"""

import os
import sys
import time
from dataclasses import asdict
from datetime import datetime
from unittest.mock import patch, MagicMock

import pytest

# 确保项目根目录在 path 中
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.gateway import (
    GatewayConfig,
    GatewayMessage,
    GatewaySession,
    GatewayServer,
    DEFAULT_HOST,
    DEFAULT_PORT,
    DEFAULT_PING_INTERVAL,
    DEFAULT_MAX_CONNECTIONS,
    DEFAULT_API_KEY,
    DEFAULT_ALLOWED_ORIGINS,
    MAX_MESSAGE_SIZE,
    VALID_MESSAGE_TYPES,
)
from src.core.gateway_tool import GatewayTool, GATEWAY_TOOL_SCHEMA


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def config():
    """默认配置."""
    return GatewayConfig()


@pytest.fixture
def custom_config():
    """自定义配置."""
    return GatewayConfig(
        host="0.0.0.0",
        port=9000,
        api_key="secret-key",
        max_connections=50,
        ping_interval=15,
        allowed_origins=["https://example.com"],
    )


@pytest.fixture
def server(config):
    """默认服务器."""
    return GatewayServer(config)


@pytest.fixture
def running_server(config):
    """已启动的服务器."""
    s = GatewayServer(config)
    s.start()
    yield s
    s.stop()


@pytest.fixture
def server_with_session(running_server):
    """已启动且有一个会话的服务器."""
    running_server.create_session("127.0.0.1:54321", "sess_test")
    return running_server


@pytest.fixture
def tool():
    """默认网关工具."""
    return GatewayTool()


@pytest.fixture
def running_tool():
    """已启动的网关工具."""
    t = GatewayTool(auto_start=True)
    yield t
    t.server.stop()


# ============================================================================
# 1. GatewayConfig 测试
# ============================================================================


class TestGatewayConfig:
    """测试 GatewayConfig 数据类: 默认值、自定义值、校验."""

    def test_defaults_host(self, config):
        """默认 host 为 127.0.0.1."""
        assert config.host == DEFAULT_HOST == "127.0.0.1"

    def test_defaults_port(self, config):
        """默认 port 为 8765."""
        assert config.port == DEFAULT_PORT == 8765

    def test_defaults_api_key(self, config):
        """默认 api_key 为空字符串."""
        assert config.api_key == DEFAULT_API_KEY == ""

    def test_defaults_max_connections(self, config):
        """默认 max_connections 为 100."""
        assert config.max_connections == DEFAULT_MAX_CONNECTIONS == 100

    def test_defaults_ping_interval(self, config):
        """默认 ping_interval 为 30."""
        assert config.ping_interval == DEFAULT_PING_INTERVAL == 30

    def test_defaults_allowed_origins(self, config):
        """默认 allowed_origins 为 ['*']."""
        assert config.allowed_origins == DEFAULT_ALLOWED_ORIGINS == ["*"]

    def test_custom_values(self, custom_config):
        """自定义值正确设置."""
        assert custom_config.host == "0.0.0.0"
        assert custom_config.port == 9000
        assert custom_config.api_key == "secret-key"
        assert custom_config.max_connections == 50
        assert custom_config.ping_interval == 15
        assert custom_config.allowed_origins == ["https://example.com"]

    def test_invalid_port_zero(self):
        """端口号为 0 抛 ValueError."""
        with pytest.raises(ValueError, match="端口"):
            GatewayConfig(port=0)

    def test_invalid_port_negative(self):
        """端口号为负数抛 ValueError."""
        with pytest.raises(ValueError, match="端口"):
            GatewayConfig(port=-1)

    def test_invalid_port_too_large(self):
        """端口号超过 65535 抛 ValueError."""
        with pytest.raises(ValueError, match="端口"):
            GatewayConfig(port=70000)

    def test_invalid_max_connections_zero(self):
        """最大连接数为 0 抛 ValueError."""
        with pytest.raises(ValueError, match="连接数"):
            GatewayConfig(max_connections=0)

    def test_invalid_ping_interval_zero(self):
        """ping 间隔为 0 抛 ValueError."""
        with pytest.raises(ValueError, match="Ping"):
            GatewayConfig(ping_interval=0)

    def test_empty_host(self):
        """空主机地址抛 ValueError."""
        with pytest.raises(ValueError, match="主机"):
            GatewayConfig(host="")

    def test_to_dict(self, custom_config):
        """to_dict 序列化."""
        d = custom_config.to_dict()
        assert d["host"] == "0.0.0.0"
        assert d["port"] == 9000
        assert d["api_key"] == "***"  # 隐藏真实 key
        assert d["max_connections"] == 50
        assert d["ping_interval"] == 15
        assert d["allowed_origins"] == ["https://example.com"]

    def test_to_dict_empty_api_key(self, config):
        """to_dict 空 api_key 时显示空字符串."""
        d = config.to_dict()
        assert d["api_key"] == ""

    def test_valid_boundary_port(self):
        """端口号边界值有效."""
        assert GatewayConfig(port=1).port == 1
        assert GatewayConfig(port=65535).port == 65535

    def test_asdict_compatible(self, config):
        """dataclass.asdict 兼容."""
        d = asdict(config)
        assert d["host"] == "127.0.0.1"
        assert d["port"] == 8765


# ============================================================================
# 2. GatewayMessage 测试
# ============================================================================


class TestGatewayMessage:
    """测试 GatewayMessage 数据类: 创建、序列化、全消息类型."""

    def test_create_basic(self):
        """基本创建."""
        msg = GatewayMessage(msg_id="msg_1", msg_type="ping")
        assert msg.msg_id == "msg_1"
        assert msg.msg_type == "ping"
        assert msg.payload == {}
        assert isinstance(msg.timestamp, float)

    def test_create_with_payload(self):
        """带负载创建."""
        msg = GatewayMessage(
            msg_id="msg_2",
            msg_type="message",
            payload={"text": "Hello"},
        )
        assert msg.payload["text"] == "Hello"

    def test_create_with_timestamp(self):
        """指定时间戳创建."""
        ts = 1234567890.0
        msg = GatewayMessage(msg_id="msg_3", msg_type="pong", timestamp=ts)
        assert msg.timestamp == ts

    def test_to_dict(self):
        """to_dict 序列化."""
        msg = GatewayMessage(
            msg_id="msg_1", msg_type="ping", payload={"data": "test"}
        )
        d = msg.to_dict()
        assert d["id"] == "msg_1"
        assert d["type"] == "ping"
        assert d["payload"] == {"data": "test"}
        assert "timestamp" in d

    def test_to_dict_empty_payload(self):
        """to_dict 空负载."""
        msg = GatewayMessage(msg_id="msg_1", msg_type="pong")
        d = msg.to_dict()
        assert d["payload"] == {}

    # 全消息类型创建测试
    def test_type_message(self):
        """message 类型合法."""
        msg = GatewayMessage(msg_id="1", msg_type="message")
        assert msg.msg_type == "message"

    def test_type_ping(self):
        """ping 类型合法."""
        msg = GatewayMessage(msg_id="1", msg_type="ping")
        assert msg.msg_type == "ping"

    def test_type_pong(self):
        """pong 类型合法."""
        msg = GatewayMessage(msg_id="1", msg_type="pong")
        assert msg.msg_type == "pong"

    def test_type_config(self):
        """config 类型合法."""
        msg = GatewayMessage(msg_id="1", msg_type="config")
        assert msg.msg_type == "config"

    def test_type_status(self):
        """status 类型合法."""
        msg = GatewayMessage(msg_id="1", msg_type="status")
        assert msg.msg_type == "status"

    def test_type_error(self):
        """error 类型合法."""
        msg = GatewayMessage(msg_id="1", msg_type="error")
        assert msg.msg_type == "error"

    def test_invalid_type(self):
        """无效消息类型抛 ValueError."""
        with pytest.raises(ValueError, match="无效的消息类型"):
            GatewayMessage(msg_id="1", msg_type="invalid")

    def test_from_dict(self):
        """from_dict 反序列化."""
        data = {
            "id": "msg_1",
            "type": "ping",
            "payload": {"data": "test"},
            "timestamp": 1234567890.0,
        }
        msg = GatewayMessage.from_dict(data)
        assert msg.msg_id == "msg_1"
        assert msg.msg_type == "ping"
        assert msg.payload == {"data": "test"}
        assert msg.timestamp == 1234567890.0

    def test_from_dict_no_timestamp(self):
        """from_dict 无时间戳时用当前时间."""
        data = {"id": "msg_1", "type": "ping"}
        msg = GatewayMessage.from_dict(data)
        assert msg.timestamp > 0

    def test_from_dict_no_payload(self):
        """from_dict 无负载时为空字典."""
        data = {"id": "msg_1", "type": "pong", "timestamp": 1.0}
        msg = GatewayMessage.from_dict(data)
        assert msg.payload == {}

    def test_roundtrip(self):
        """序列化-反序列化往返一致."""
        original = GatewayMessage(
            msg_id="msg_1",
            msg_type="message",
            payload={"text": "Hello"},
            timestamp=12345.0,
        )
        d = original.to_dict()
        restored = GatewayMessage.from_dict(d)
        assert restored.msg_id == original.msg_id
        assert restored.msg_type == original.msg_type
        assert restored.payload == original.payload
        assert restored.timestamp == original.timestamp


# ============================================================================
# 3. GatewaySession 测试
# ============================================================================


class TestGatewaySession:
    """测试 GatewaySession 数据类: 创建、更新、序列化."""

    def test_create_basic(self):
        """基本创建."""
        sess = GatewaySession(session_id="s1", client_addr="127.0.0.1:5432")
        assert sess.session_id == "s1"
        assert sess.client_addr == "127.0.0.1:5432"
        assert sess.message_count == 0
        assert isinstance(sess.connected_at, float)
        assert isinstance(sess.last_activity, float)
        assert sess.metadata == {}

    def test_create_with_metadata(self):
        """带元数据创建."""
        sess = GatewaySession(
            session_id="s2",
            client_addr="0.0.0.0:8080",
            metadata={"user": "alice"},
        )
        assert sess.metadata["user"] == "alice"

    def test_update_activity(self):
        """update_activity 增加消息计数."""
        sess = GatewaySession(session_id="s1", client_addr="127.0.0.1:1")
        sess.update_activity()
        assert sess.message_count == 1
        sess.update_activity()
        assert sess.message_count == 2

    def test_update_activity_time(self):
        """update_activity 更新时间."""
        sess = GatewaySession(session_id="s1", client_addr="127.0.0.1:1")
        before = sess.last_activity
        time.sleep(0.01)
        sess.update_activity()
        assert sess.last_activity > before

    def test_to_dict(self):
        """to_dict 序列化."""
        sess = GatewaySession(
            session_id="s1",
            client_addr="127.0.0.1:5432",
            metadata={"role": "admin"},
        )
        sess.update_activity()
        d = sess.to_dict()
        assert d["session_id"] == "s1"
        assert d["client_addr"] == "127.0.0.1:5432"
        assert d["message_count"] == 1
        assert d["metadata"]["role"] == "admin"

    def test_to_dict_defaults(self):
        """to_dict 默认值."""
        sess = GatewaySession(session_id="s1", client_addr="x:1")
        d = sess.to_dict()
        assert d["message_count"] == 0
        assert d["metadata"] == {}

    def test_asdict_compatible(self):
        """dataclass.asdict 兼容."""
        sess = GatewaySession(session_id="s1", client_addr="x:1")
        d = asdict(sess)
        assert d["session_id"] == "s1"
        assert d["client_addr"] == "x:1"

    def test_equality(self):
        """相等比较."""
        a = GatewaySession(session_id="s1", client_addr="127.0.0.1:1",
                          connected_at=1.0, last_activity=1.0)
        b = GatewaySession(session_id="s1", client_addr="127.0.0.1:1",
                          connected_at=1.0, last_activity=1.0)
        assert a == b

    def test_inequality(self):
        """不等比较."""
        a = GatewaySession(session_id="s1", client_addr="127.0.0.1:1")
        b = GatewaySession(session_id="s2", client_addr="127.0.0.1:1")
        assert a != b


# ============================================================================
# 4. GatewayServer 测试
# ============================================================================


class TestGatewayServer:
    """测试 GatewayServer: 启停、消息路由、ping/pong、聊天、配置、状态、会话."""

    # -- 启停 --

    def test_initial_state(self, server):
        """初始状态: 未运行, 无会话."""
        assert server.is_running is False
        assert server.session_count == 0

    def test_start(self, server):
        """start 设置运行标志."""
        server.start()
        assert server.is_running is True

    def test_start_idempotent(self, server):
        """start 幂等, 不抛异常."""
        server.start()
        server.start()
        assert server.is_running is True

    def test_stop(self, running_server):
        """stop 停止服务器."""
        running_server.stop()
        assert running_server.is_running is False

    def test_stop_clears_sessions(self, server_with_session):
        """stop 清理会话."""
        assert server_with_session.session_count == 1
        server_with_session.stop()
        assert server_with_session.session_count == 0

    def test_stop_when_not_running(self, server):
        """stop 未运行时不抛异常."""
        server.stop()

    # -- 会话管理 --

    def test_create_session(self, running_server):
        """创建会话."""
        sess = running_server.create_session("127.0.0.1:5432")
        assert isinstance(sess, GatewaySession)
        assert running_server.session_count == 1

    def test_create_session_auto_id(self, running_server):
        """创建会话自动生成 ID."""
        sess = running_server.create_session("127.0.0.1:5432")
        assert len(sess.session_id) > 0

    def test_create_session_custom_id(self, running_server):
        """创建会话指定 ID."""
        sess = running_server.create_session("127.0.0.1:5432", "my_session")
        assert sess.session_id == "my_session"

    def test_close_session(self, server_with_session):
        """关闭会话返回 True."""
        result = server_with_session.close_session("sess_test")
        assert result is True
        assert server_with_session.session_count == 0

    def test_close_nonexistent_session(self, running_server):
        """关闭不存在会话返回 False."""
        result = running_server.close_session("nonexistent")
        assert result is False

    def test_get_sessions_empty(self, running_server):
        """无会话时 get_sessions 返回空列表."""
        assert running_server.get_sessions() == []

    def test_get_sessions_with_session(self, server_with_session):
        """有会话时 get_sessions 返回列表."""
        sessions = server_with_session.get_sessions()
        assert len(sessions) == 1
        assert sessions[0]["session_id"] == "sess_test"

    def test_get_sessions_structure(self, server_with_session):
        """get_sessions 返回结构正确."""
        sessions = server_with_session.get_sessions()
        s = sessions[0]
        assert "session_id" in s
        assert "client_addr" in s
        assert "connected_at" in s
        assert "message_count" in s
        assert "last_activity" in s
        assert "metadata" in s

    # -- 消息路由 --

    def test_handle_message_not_running(self, server):
        """服务器未启动时 handle_message 抛 RuntimeError."""
        server.create_session("127.0.0.1:1", "s1")
        msg = GatewayMessage(msg_id="m1", msg_type="ping")
        with pytest.raises(RuntimeError, match="未启动"):
            server.handle_message("s1", msg)

    def test_handle_message_invalid_session(self, running_server):
        """无效会话 handle_message 抛 ValueError."""
        msg = GatewayMessage(msg_id="m1", msg_type="ping")
        with pytest.raises(ValueError, match="不存在"):
            running_server.handle_message("nonexistent", msg)

    def test_handle_ping(self, server_with_session):
        """ping 消息返回 pong 类型."""
        msg = GatewayMessage(msg_id="m1", msg_type="ping")
        resp = server_with_session.handle_message("sess_test", msg)
        assert resp.msg_type == "pong"

    def test_handle_ping_payload(self, server_with_session):
        """pong 负载包含 status 和 server_time."""
        msg = GatewayMessage(msg_id="m1", msg_type="ping")
        resp = server_with_session.handle_message("sess_test", msg)
        assert resp.payload["status"] == "ok"
        assert "server_time" in resp.payload

    def test_handle_message_chat(self, server_with_session):
        """message 类型返回 agent 响应."""
        msg = GatewayMessage(msg_id="m2", msg_type="message", payload={"text": "Hi"})
        resp = server_with_session.handle_message("sess_test", msg)
        assert resp.msg_type == "message"
        assert "[Agent]" in resp.payload["text"]
        assert resp.payload["from"] == "agent"

    def test_handle_message_chat_empty_text(self, server_with_session):
        """message 空文本返回提示."""
        msg = GatewayMessage(msg_id="m2", msg_type="message", payload={})
        resp = server_with_session.handle_message("sess_test", msg)
        assert "Empty" in resp.payload["text"]

    def test_handle_config(self, server_with_session):
        """config 类型返回更新后的配置."""
        msg = GatewayMessage(
            msg_id="m3",
            msg_type="config",
            payload={"updates": {"ping_interval": 60}},
        )
        resp = server_with_session.handle_message("sess_test", msg)
        assert resp.msg_type == "config"
        assert resp.payload["status"] == "updated"
        assert server_with_session.config.ping_interval == 60

    def test_handle_config_max_connections(self, server_with_session):
        """config 更新 max_connections."""
        msg = GatewayMessage(
            msg_id="m4",
            msg_type="config",
            payload={"updates": {"max_connections": 200}},
        )
        resp = server_with_session.handle_message("sess_test", msg)
        assert server_with_session.config.max_connections == 200

    def test_handle_config_invalid_ping(self, server_with_session):
        """config 无效 ping 值不被应用."""
        old = server_with_session.config.ping_interval
        msg = GatewayMessage(
            msg_id="m5",
            msg_type="config",
            payload={"updates": {"ping_interval": -1}},
        )
        server_with_session.handle_message("sess_test", msg)
        assert server_with_session.config.ping_interval == old

    def test_handle_status(self, server_with_session):
        """status 类型返回服务器状态."""
        msg = GatewayMessage(msg_id="m6", msg_type="status")
        resp = server_with_session.handle_message("sess_test", msg)
        assert resp.msg_type == "status"
        assert resp.payload["running"] is True

    def test_handle_pong_passthrough(self, server_with_session):
        """pong 入站消息透传返回 ack."""
        msg = GatewayMessage(msg_id="m7", msg_type="pong")
        resp = server_with_session.handle_message("sess_test", msg)
        assert resp.payload["ack"] is True
        assert resp.payload["original_type"] == "pong"

    def test_handle_error_passthrough(self, server_with_session):
        """error 入站消息透传返回 ack."""
        msg = GatewayMessage(msg_id="m8", msg_type="error")
        resp = server_with_session.handle_message("sess_test", msg)
        assert resp.payload["ack"] is True
        assert resp.payload["original_type"] == "error"

    def test_message_increments_count(self, server_with_session):
        """消息处理增加 total_messages."""
        assert server_with_session._total_messages == 0
        msg = GatewayMessage(msg_id="m1", msg_type="ping")
        server_with_session.handle_message("sess_test", msg)
        assert server_with_session._total_messages == 1

    def test_message_updates_session_activity(self, server_with_session):
        """消息处理更新会话活动."""
        msg = GatewayMessage(msg_id="m1", msg_type="ping")
        server_with_session.handle_message("sess_test", msg)
        sess = server_with_session._sessions["sess_test"]
        assert sess.message_count >= 1

    # -- 状态 --

    def test_get_status(self, running_server):
        """get_status 返回正确字段."""
        status = running_server.get_status()
        assert status["running"] is True
        assert status["host"] == "127.0.0.1"
        assert status["port"] == 8765
        assert status["session_count"] == 0
        assert status["total_messages"] == 0
        assert "uptime" in status
        assert "started_at" in status

    def test_get_status_after_stop(self, running_server):
        """停止后 get_status 显示 running=False."""
        running_server.stop()
        status = running_server.get_status()
        assert status["running"] is False

    # -- 认证 --

    def test_auth_no_key_required(self, running_server):
        """无 API Key 要求时任何 key 通过."""
        assert running_server.authenticate("anything") is True

    def test_auth_correct_key(self, custom_config):
        """正确 API Key 通过认证."""
        s = GatewayServer(custom_config)
        assert s.authenticate("secret-key") is True

    def test_auth_wrong_key(self, custom_config):
        """错误 API Key 不通过认证."""
        s = GatewayServer(custom_config)
        assert s.authenticate("wrong-key") is False

    # -- ID 生成 --

    def test_generate_id_unique(self):
        """_generate_id 生成唯一 ID."""
        ids = [GatewayServer._generate_id() for _ in range(10)]
        assert len(set(ids)) == 10

    def test_generate_id_format(self):
        """_generate_id 生成 UUID 格式."""
        uid = GatewayServer._generate_id()
        assert len(uid) == 36  # standard UUID string


# ============================================================================
# 5. GatewayTool 测试
# ============================================================================


class TestGatewayTool:
    """测试 GatewayTool: 全部动作执行、参数校验、错误处理."""

    def test_execute_start(self, tool):
        """execute start 成功."""
        result = tool.execute({"action": "start"})
        assert result["status"] == "success"
        assert result["running"] is True

    def test_execute_stop(self, running_tool):
        """execute stop 成功."""
        result = running_tool.execute({"action": "stop"})
        assert result["status"] == "success"
        assert result["running"] is False

    def test_execute_status(self, running_tool):
        """execute status 返回状态."""
        result = running_tool.execute({"action": "status"})
        assert result["status"] == "success"
        assert result["host"] == "127.0.0.1"
        assert result["port"] == 8765

    def test_execute_status_not_running(self, tool):
        """execute status 未运行返回错误."""
        result = tool.execute({"action": "status"})
        assert result["status"] == "error"
        assert "未在运行" in result["error"]

    def test_execute_sessions(self, running_tool):
        """execute sessions 返回列表."""
        result = running_tool.execute({"action": "sessions"})
        assert result["status"] == "success"
        assert result["count"] == 0
        assert result["sessions"] == []

    def test_execute_sessions_not_running(self, tool):
        """execute sessions 未运行返回错误."""
        result = tool.execute({"action": "sessions"})
        assert result["status"] == "error"

    def test_execute_send(self, running_tool):
        """execute send 成功."""
        running_tool.server.create_session("127.0.0.1:1", "s1")
        result = running_tool.execute({
            "action": "send",
            "session_id": "s1",
            "message": {"text": "Hello"},
        })
        assert result["status"] == "success"
        assert "id" in result
        assert result["type"] == "message"

    def test_execute_send_not_running(self, tool):
        """execute send 未运行返回错误."""
        result = tool.execute({
            "action": "send",
            "session_id": "s1",
            "message": {"text": "Hi"},
        })
        assert result["status"] == "error"

    def test_execute_send_missing_session(self, running_tool):
        """execute send 缺少 session_id 返回错误."""
        result = running_tool.execute({
            "action": "send",
            "message": {"text": "Hi"},
        })
        assert result["status"] == "error"
        assert "session_id" in result["error"]

    def test_execute_send_invalid_session(self, running_tool):
        """execute send 无效会话返回错误."""
        result = running_tool.execute({
            "action": "send",
            "session_id": "nonexistent",
            "message": {"text": "Hi"},
        })
        assert result["status"] == "error"

    def test_execute_send_invalid_message_type(self, running_tool):
        """execute send message 非字典返回错误."""
        result = running_tool.execute({
            "action": "send",
            "session_id": "s1",
            "message": "not a dict",
        })
        assert result["status"] == "error"

    # -- 参数校验 --

    def test_execute_missing_action(self, tool):
        """execute 缺少 action 返回错误."""
        result = tool.execute({})
        assert result["status"] == "error"
        assert "action" in result["error"]

    def test_execute_unknown_action(self, tool):
        """execute 未知 action 返回错误."""
        result = tool.execute({"action": "unknown"})
        assert result["status"] == "error"
        assert "未知" in result["error"]

    # -- 自定义配置 --

    def test_execute_start_with_config(self, tool):
        """execute start 带自定义配置."""
        result = tool.execute({
            "action": "start",
            "config": {"host": "0.0.0.0", "port": 9999},
        })
        assert result["status"] == "success"
        assert result["port"] == 9999

    def test_execute_start_invalid_config(self, tool):
        """execute start 无效配置返回错误."""
        result = tool.execute({
            "action": "start",
            "config": {"port": 99999},
        })
        assert result["status"] == "error"

    # -- auto_start --

    def test_auto_start_true(self):
        """auto_start=True 自动启动."""
        tool = GatewayTool(auto_start=True)
        assert tool.server.is_running is True
        tool.server.stop()

    def test_auto_start_false(self):
        """auto_start=False 不自动启动."""
        tool = GatewayTool(auto_start=False)
        assert tool.server.is_running is False


# ============================================================================
# 6. 边界情况测试
# ============================================================================


class TestEdgeCases:
    """测试边界情况: 最大连接数、无效会话、未知消息类型、服务器未启动."""

    def test_max_connections_limit(self):
        """达到最大连接数限制."""
        cfg = GatewayConfig(max_connections=2)
        server = GatewayServer(cfg)
        server.start()
        server.create_session("127.0.0.1:1", "s1")
        server.create_session("127.0.0.1:2", "s2")
        with pytest.raises(RuntimeError, match="最大连接数"):
            server.create_session("127.0.0.1:3", "s3")
        server.stop()

    def test_max_connections_after_close(self):
        """关闭会话后允许新连接."""
        cfg = GatewayConfig(max_connections=1)
        server = GatewayServer(cfg)
        server.start()
        server.create_session("127.0.0.1:1", "s1")
        server.close_session("s1")
        server.create_session("127.0.0.1:2", "s2")
        server.stop()

    def test_handle_message_unknown_type(self):
        """未知消息类型 (非 6 种标准类型) 通过 passthrough."""
        cfg = GatewayConfig()
        server = GatewayServer(cfg)
        server.start()
        server.create_session("127.0.0.1:1", "s1")

        # 手动创建非标准类型的消息 (绕过 __post_init__ 校验)
        msg = object.__new__(GatewayMessage)
        msg.msg_id = "m1"
        msg.msg_type = "custom_unknown"
        msg.payload = {}
        msg.timestamp = time.time()

        resp = server.handle_message("s1", msg)
        assert resp.payload["ack"] is True
        server.stop()

    def test_stop_clears_all_sessions(self):
        """stop 清除所有会话."""
        cfg = GatewayConfig()
        server = GatewayServer(cfg)
        server.start()
        server.create_session("127.0.0.1:1", "s1")
        server.create_session("127.0.0.1:2", "s2")
        server.create_session("127.0.0.1:3", "s3")
        assert server.session_count == 3
        server.stop()
        assert server.session_count == 0
        assert server.is_running is False

    def test_handle_message_before_start(self):
        """未启动服务器处理消息抛 RuntimeError."""
        server = GatewayServer()
        server.create_session("127.0.0.1:1", "s1")
        msg = GatewayMessage(msg_id="m1", msg_type="ping")
        with pytest.raises(RuntimeError, match="未启动"):
            server.handle_message("s1", msg)

    def test_close_session_after_stop(self):
        """停止后关闭会话返回 False."""
        server = GatewayServer()
        server.start()
        server.create_session("127.0.0.1:1", "s1")
        server.stop()
        assert server.close_session("s1") is False

    def test_server_total_messages_across_sessions(self):
        """总消息数跨会话累计."""
        server = GatewayServer()
        server.start()
        server.create_session("127.0.0.1:1", "s1")
        server.create_session("127.0.0.1:2", "s2")
        msg = GatewayMessage(msg_id="m1", msg_type="ping")
        server.handle_message("s1", msg)
        server.handle_message("s2", msg)
        assert server._total_messages == 2
        server.stop()

    def test_handle_config_updates_list(self):
        """config 更新记录历史."""
        server = GatewayServer()
        server.start()
        server.create_session("127.0.0.1:1", "s1")
        msg = GatewayMessage(
            msg_id="m1",
            msg_type="config",
            payload={"updates": {"ping_interval": 10}},
        )
        server.handle_message("s1", msg)
        assert len(server._config_updates) == 1
        server.stop()

    def test_auth_empty_key_any_value_passes(self):
        """空 API Key 时任何值通过认证."""
        server = GatewayServer()
        assert server.authenticate("") is True
        assert server.authenticate("random") is True
        assert server.authenticate(None) is True

    def test_generate_id_returns_string(self):
        """_generate_id 返回字符串."""
        uid = GatewayServer._generate_id()
        assert isinstance(uid, str)


# ============================================================================
# 7. Schema 测试
# ============================================================================


class TestSchema:
    """测试 GATEWAY_TOOL_SCHEMA 结构和参数定义."""

    def test_schema_has_name(self):
        """schema 包含 name 字段."""
        assert GATEWAY_TOOL_SCHEMA["name"] == "gateway"

    def test_schema_has_description(self):
        """schema 包含 description 字段."""
        assert "description" in GATEWAY_TOOL_SCHEMA
        assert len(GATEWAY_TOOL_SCHEMA["description"]) > 0

    def test_schema_has_parameters(self):
        """schema 包含 parameters 字段."""
        assert "parameters" in GATEWAY_TOOL_SCHEMA

    def test_schema_params_type(self):
        """parameters.type 为 object."""
        assert GATEWAY_TOOL_SCHEMA["parameters"]["type"] == "object"

    def test_schema_params_properties(self):
        """parameters 包含 properties."""
        props = GATEWAY_TOOL_SCHEMA["parameters"]["properties"]
        assert "action" in props
        assert "session_id" in props
        assert "message" in props
        assert "config" in props

    def test_schema_action_required(self):
        """action 为必需参数."""
        assert "action" in GATEWAY_TOOL_SCHEMA["parameters"]["required"]

    def test_schema_action_enum(self):
        """action 枚举值正确."""
        actions = GATEWAY_TOOL_SCHEMA["parameters"]["properties"]["action"]["enum"]
        assert "start" in actions
        assert "stop" in actions
        assert "status" in actions
        assert "sessions" in actions
        assert "send" in actions

    def test_schema_action_type(self):
        """action 类型为 string."""
        assert GATEWAY_TOOL_SCHEMA["parameters"]["properties"]["action"]["type"] == "string"

    def test_schema_session_id_type(self):
        """session_id 类型为 string."""
        assert GATEWAY_TOOL_SCHEMA["parameters"]["properties"]["session_id"]["type"] == "string"

    def test_schema_message_type(self):
        """message 类型为 object."""
        assert GATEWAY_TOOL_SCHEMA["parameters"]["properties"]["message"]["type"] == "object"

    def test_schema_config_type(self):
        """config 类型为 object."""
        assert GATEWAY_TOOL_SCHEMA["parameters"]["properties"]["config"]["type"] == "object"

    def test_schema_config_properties(self):
        """config 包含子属性."""
        config_props = GATEWAY_TOOL_SCHEMA["parameters"]["properties"]["config"]["properties"]
        assert "host" in config_props
        assert "port" in config_props
        assert "api_key" in config_props
        assert "max_connections" in config_props
        assert "ping_interval" in config_props

    def test_valid_message_types_constant(self):
        """VALID_MESSAGE_TYPES 包含所有类型."""
        assert "message" in VALID_MESSAGE_TYPES
        assert "ping" in VALID_MESSAGE_TYPES
        assert "pong" in VALID_MESSAGE_TYPES
        assert "config" in VALID_MESSAGE_TYPES
        assert "status" in VALID_MESSAGE_TYPES
        assert "error" in VALID_MESSAGE_TYPES

    def test_max_message_size_constant(self):
        """MAX_MESSAGE_SIZE 为 65536."""
        assert MAX_MESSAGE_SIZE == 65536


# ============================================================================
# 8. 常量测试
# ============================================================================


class TestConstants:
    """测试模块常量."""

    def test_default_host(self):
        """DEFAULT_HOST 为 127.0.0.1."""
        assert DEFAULT_HOST == "127.0.0.1"

    def test_default_port(self):
        """DEFAULT_PORT 为 8765."""
        assert DEFAULT_PORT == 8765

    def test_default_ping_interval(self):
        """DEFAULT_PING_INTERVAL 为 30."""
        assert DEFAULT_PING_INTERVAL == 30

    def test_default_max_connections(self):
        """DEFAULT_MAX_CONNECTIONS 为 100."""
        assert DEFAULT_MAX_CONNECTIONS == 100

    def test_default_api_key(self):
        """DEFAULT_API_KEY 为空字符串."""
        assert DEFAULT_API_KEY == ""

    def test_default_allowed_origins(self):
        """DEFAULT_ALLOWED_ORIGINS 为 ['*']."""
        assert DEFAULT_ALLOWED_ORIGINS == ["*"]

    def test_max_message_size(self):
        """MAX_MESSAGE_SIZE 为 65536."""
        assert MAX_MESSAGE_SIZE == 65536
