"""Elution 浏览器自动化测试 — Browser Engine & Tool Tests.

覆盖:
1. BrowserEngine 核心操作 (navigate, snapshot, click, type_text, screenshot, get_console, close, close_all)
2. BrowserTool execute 接口
3. 会话管理与边界条件
4. 错误处理 (无效 URL, 不存在的会话, 已关闭会话)
5. 模拟截图与 snapshot 格式
6. 工具 Schema
"""

import pytest
from src.core.browser import (
    BrowserEngine,
    BrowserSession,
    DEFAULT_TIMEOUT,
    SUPPORTED_ACTIONS,
)
from src.core.browser_tool import (
    BrowserTool,
    TOOL_NAME,
    TOOL_DESCRIPTION,
    TOOL_PARAMS,
)


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def engine():
    """BrowserEngine 实例."""
    return BrowserEngine(headless=True, timeout=30)


@pytest.fixture
def tool():
    """BrowserTool 实例."""
    return BrowserTool(headless=True, timeout=30)


@pytest.fixture
def session(engine):
    """已导航的会话."""
    return engine.navigate("https://example.com")


# ============================================================================
# 1. BrowserEngine 核心操作
# ============================================================================


class TestNavigate:
    """导航操作测试."""

    def test_navigate_returns_session(self, engine):
        """navigate 返回 BrowserSession."""
        result = engine.navigate("https://example.com")
        assert isinstance(result, BrowserSession)

    def test_navigate_session_id_format(self, engine):
        """会话 ID 格式为 bs_NNNN."""
        session = engine.navigate("https://example.com")
        assert session.session_id.startswith("bs_")
        assert len(session.session_id) == 7  # bs_0001

    def test_navigate_url_preserved(self, engine):
        """URL 正确保存."""
        session = engine.navigate("https://example.com/path?q=1")
        assert session.url == "https://example.com/path?q=1"

    def test_navigate_title_generated(self, engine):
        """标题自动生成."""
        session = engine.navigate("https://example.com")
        assert "example.com" in session.title

    def test_navigate_history(self, engine):
        """导航历史包含 URL."""
        session = engine.navigate("https://example.com")
        assert session.history == ["https://example.com"]

    def test_navigate_snapshot_generated(self, engine):
        """导航后自动生成 snapshot."""
        session = engine.navigate("https://example.com")
        assert session.snapshot is not None
        assert "url" in session.snapshot
        assert "nodes" in session.snapshot

    def test_navigate_increases_counter(self, engine):
        """每次导航增加会话计数."""
        s1 = engine.navigate("https://example.com")
        s2 = engine.navigate("https://other.com")
        assert s1.session_id != s2.session_id
        assert engine._session_counter == 2

    def test_navigate_multiple_urls(self, engine):
        """多个 URL 创建多个独立会话."""
        s1 = engine.navigate("https://a.com")
        s2 = engine.navigate("https://b.com")
        s3 = engine.navigate("https://c.com")
        assert s1.url != s2.url
        assert s2.url != s3.url
        assert engine.active_sessions == 3


class TestSnapshot:
    """Snapshot 测试."""

    def test_snapshot_returns_dict(self, engine, session):
        """snapshot 返回字典."""
        snap = engine.snapshot(session.session_id)
        assert isinstance(snap, dict)

    def test_snapshot_has_url(self, engine, session):
        """snapshot 包含 URL."""
        snap = engine.snapshot(session.session_id)
        assert snap["url"] == "https://example.com"

    def test_snapshot_has_title(self, engine, session):
        """snapshot 包含标题."""
        snap = engine.snapshot(session.session_id)
        assert "title" in snap

    def test_snapshot_has_nodes(self, engine, session):
        """snapshot 包含节点列表."""
        snap = engine.snapshot(session.session_id)
        assert isinstance(snap["nodes"], list)
        assert len(snap["nodes"]) > 0

    def test_snapshot_nodes_have_refs(self, engine, session):
        """节点有 @eN 引用."""
        snap = engine.snapshot(session.session_id)
        for node in snap["nodes"]:
            assert "ref" in node
            assert node["ref"].startswith("@e")

    def test_snapshot_nodes_have_roles(self, engine, session):
        """节点有 role 属性."""
        snap = engine.snapshot(session.session_id)
        for node in snap["nodes"]:
            assert "role" in node

    def test_snapshot_node_count(self, engine, session):
        """node_count 等于实际节点数."""
        snap = engine.snapshot(session.session_id)
        assert snap["node_count"] == len(snap["nodes"])

    def test_snapshot_updates_session(self, engine, session):
        """snapshot 更新会话的 snapshot 字段."""
        snap = engine.snapshot(session.session_id)
        assert session.snapshot is snap
        assert "generated_at" in session.snapshot


class TestClick:
    """Click 操作测试."""

    def test_click_returns_success(self, engine, session):
        """click 返回成功."""
        result = engine.click(session.session_id, "@e5")
        assert result["success"] is True

    def test_click_preserves_selector(self, engine, session):
        """click 保留 selector."""
        result = engine.click(session.session_id, "@e3")
        assert result["selector"] == "@e3"

    def test_click_preserves_session_id(self, engine, session):
        """click 保留 session_id."""
        result = engine.click(session.session_id, "@e5")
        assert result["session_id"] == session.session_id

    def test_click_adds_console_log(self, engine, session):
        """click 添加控制台日志."""
        engine.click(session.session_id, "@e5")
        logs = engine.get_console(session.session_id)
        assert len(logs) == 1
        assert "@e5" in logs[0]["text"]

    def test_click_strips_selector(self, engine, session):
        """click 自动去除 selector 空格."""
        result = engine.click(session.session_id, "  @e5  ")
        assert result["selector"] == "@e5"

    def test_click_multiple(self, engine, session):
        """多次 click 累积日志."""
        engine.click(session.session_id, "@e1")
        engine.click(session.session_id, "@e2")
        engine.click(session.session_id, "@e3")
        logs = engine.get_console(session.session_id)
        assert len(logs) == 3


class TestTypeText:
    """输入文本测试."""

    def test_type_text_returns_success(self, engine, session):
        """type_text 返回成功."""
        result = engine.type_text(session.session_id, "@e7", "hello")
        assert result["success"] is True

    def test_type_text_preserves_text(self, engine, session):
        """type_text 保留输入文本."""
        result = engine.type_text(session.session_id, "@e7", "hello world")
        assert result["text"] == "hello world"

    def test_type_text_preserves_selector(self, engine, session):
        """type_text 保留 selector."""
        result = engine.type_text(session.session_id, "@e7", "test")
        assert result["selector"] == "@e7"

    def test_type_text_adds_console_log(self, engine, session):
        """type_text 添加控制台日志."""
        engine.type_text(session.session_id, "@e7", "hello")
        logs = engine.get_console(session.session_id)
        assert "hello" in logs[-1]["text"]

    def test_type_text_strips_selector(self, engine, session):
        """type_text 自动去除 selector 空格."""
        result = engine.type_text(session.session_id, "  @e7  ", "text")
        assert result["selector"] == "@e7"

    def test_type_text_empty_string(self, engine, session):
        """type_text 允许空字符串."""
        result = engine.type_text(session.session_id, "@e7", "")
        assert result["success"] is True
        assert result["text"] == ""


class TestScreenshot:
    """截图测试."""

    def test_screenshot_returns_success(self, engine, session):
        """screenshot 返回成功."""
        result = engine.screenshot(session.session_id)
        assert result["success"] is True

    def test_screenshot_returns_data_url(self, engine, session):
        """screenshot 返回 data URL."""
        result = engine.screenshot(session.session_id)
        assert "data_url" in result
        assert result["data_url"].startswith("data:image/png;base64,")

    def test_screenshot_dimensions(self, engine, session):
        """screenshot 返回宽高."""
        result = engine.screenshot(session.session_id)
        assert result["width"] == 1
        assert result["height"] == 1

    def test_screenshot_preserves_session_id(self, engine, session):
        """screenshot 保留 session_id."""
        result = engine.screenshot(session.session_id)
        assert result["session_id"] == session.session_id

    def test_screenshot_base64_decodable(self, engine, session):
        """screenshot base64 可解码."""
        import base64
        result = engine.screenshot(session.session_id)
        b64_part = result["data_url"].split(",", 1)[1]
        decoded = base64.b64decode(b64_part)
        assert len(decoded) > 0
        # PNG 魔数
        assert decoded[:4] == b"\x89PNG"


class TestGetConsole:
    """控制台日志测试."""

    def test_get_console_empty(self, engine, session):
        """新会话控制台为空."""
        logs = engine.get_console(session.session_id)
        assert logs == []

    def test_get_console_after_click(self, engine, session):
        """click 后控制台有日志."""
        engine.click(session.session_id, "@e5")
        logs = engine.get_console(session.session_id)
        assert len(logs) == 1

    def test_get_console_after_type(self, engine, session):
        """type_text 后控制台有日志."""
        engine.type_text(session.session_id, "@e7", "hello")
        logs = engine.get_console(session.session_id)
        assert len(logs) == 1

    def test_get_console_returns_copy(self, engine, session):
        """get_console 返回列表副本."""
        engine.click(session.session_id, "@e1")
        logs1 = engine.get_console(session.session_id)
        logs2 = engine.get_console(session.session_id)
        assert logs1 == logs2
        assert logs1 is not logs2

    def test_get_console_accumulates(self, engine, session):
        """控制台日志累积."""
        engine.click(session.session_id, "@e1")
        engine.click(session.session_id, "@e2")
        logs = engine.get_console(session.session_id)
        assert len(logs) == 2


class TestClose:
    """关闭会话测试."""

    def test_close_returns_success(self, engine, session):
        """close 返回成功."""
        result = engine.close(session.session_id)
        assert result["success"] is True

    def test_close_preserves_session_id(self, engine, session):
        """close 保留 session_id."""
        result = engine.close(session.session_id)
        assert result["session_id"] == session.session_id

    def test_close_preserves_url(self, engine, session):
        """close 保留 URL."""
        result = engine.close(session.session_id)
        assert result["url"] == session.url

    def test_close_decreases_active_sessions(self, engine, session):
        """close 减少活跃会话数."""
        assert engine.active_sessions == 1
        engine.close(session.session_id)
        assert engine.active_sessions == 0

    def test_close_marks_session_closed(self, engine, session):
        """close 标记会话已关闭."""
        engine.close(session.session_id)
        assert session.closed is True

    def test_close_again_raises_error(self, engine, session):
        """对已关闭会话操作抛出 RuntimeError."""
        engine.close(session.session_id)
        with pytest.raises(RuntimeError, match="已关闭"):
            engine.snapshot(session.session_id)

    def test_close_nonexistent_raises_key_error(self, engine):
        """关闭不存在的会话抛出 KeyError."""
        with pytest.raises(KeyError, match="不存在"):
            engine.close("bs_9999")

    def test_close_one_keeps_other_active(self, engine):
        """关闭一个会话不影响其他."""
        s1 = engine.navigate("https://a.com")
        s2 = engine.navigate("https://b.com")
        assert engine.active_sessions == 2
        engine.close(s1.session_id)
        assert engine.active_sessions == 1
        assert not s2.closed


class TestCloseAll:
    """关闭全部测试."""

    def test_close_all_empty(self, engine):
        """关闭全部空列表."""
        result = engine.close_all()
        assert result["closed_count"] == 0
        assert result["session_ids"] == []

    def test_close_all_multiple(self, engine):
        """关闭多个会话."""
        engine.navigate("https://a.com")
        engine.navigate("https://b.com")
        engine.navigate("https://c.com")
        result = engine.close_all()
        assert result["closed_count"] == 3
        assert len(result["session_ids"]) == 3

    def test_close_all_clears_sessions(self, engine):
        """关闭全部后无会话."""
        engine.navigate("https://a.com")
        engine.close_all()
        assert engine.active_sessions == 0
        assert engine.all_session_ids == []


# ============================================================================
# 2. 会话管理与边界条件
# ============================================================================


class TestSessionManagement:
    """会话管理测试."""

    def test_active_sessions_count(self, engine):
        """活跃会话数正确."""
        assert engine.active_sessions == 0
        engine.navigate("https://a.com")
        assert engine.active_sessions == 1
        engine.navigate("https://b.com")
        assert engine.active_sessions == 2

    def test_all_session_ids(self, engine):
        """所有会话 ID 列表正确."""
        s1 = engine.navigate("https://a.com")
        s2 = engine.navigate("https://b.com")
        ids = engine.all_session_ids
        assert len(ids) == 2
        assert s1.session_id in ids
        assert s2.session_id in ids

    def test_session_to_dict(self, engine, session):
        """session.to_dict 正确序列化."""
        d = session.to_dict()
        assert d["session_id"] == session.session_id
        assert d["url"] == session.url
        assert d["closed"] == session.closed
        assert "created_at" in d

    def test_get_session_not_found(self, engine):
        """获取不存在的会话抛出 KeyError."""
        with pytest.raises(KeyError, match="不存在"):
            engine._get_session("bs_9999")

    def test_get_session_closed_raises(self, engine, session):
        """获取已关闭会话抛出 RuntimeError."""
        engine.close(session.session_id)
        with pytest.raises(RuntimeError, match="已关闭"):
            engine._get_session(session.session_id)


class TestValidation:
    """参数校验测试."""

    def test_navigate_empty_url_raises(self, engine):
        """空 URL 抛出 ValueError."""
        with pytest.raises(ValueError, match="不能为空"):
            engine.navigate("")

    def test_navigate_none_url_raises(self, engine):
        """None URL 抛出 ValueError."""
        with pytest.raises(ValueError, match="不能为空"):
            engine.navigate(None)

    def test_navigate_invalid_url_raises(self, engine):
        """无效 URL 抛出 ValueError."""
        with pytest.raises(ValueError, match="无效"):
            engine.navigate("not-a-url")

    def test_navigate_whitespace_url_raises(self, engine):
        """纯空格 URL 抛出 ValueError."""
        with pytest.raises(ValueError, match="无效"):
            engine.navigate("   ")

    def test_click_empty_selector_raises(self, engine, session):
        """空 selector 抛出 ValueError."""
        with pytest.raises(ValueError, match="不能为空"):
            engine.click(session.session_id, "")

    def test_click_none_selector_raises(self, engine, session):
        """None selector 抛出 ValueError."""
        with pytest.raises(ValueError, match="不能为空"):
            engine.click(session.session_id, None)

    def test_type_text_empty_selector_raises(self, engine, session):
        """空 selector 抛出 ValueError."""
        with pytest.raises(ValueError, match="不能为空"):
            engine.type_text(session.session_id, "", "text")

    def test_type_text_non_string_raises(self, engine, session):
        """非字符串 text 抛出 ValueError."""
        with pytest.raises(ValueError, match="必须是字符串"):
            engine.type_text(session.session_id, "@e7", 123)

    def test_url_stripped(self, engine):
        """URL 自动去除空格."""
        session = engine.navigate("  https://example.com  ")
        assert session.url == "https://example.com"


# ============================================================================
# 3. BrowserTool 测试
# ============================================================================


class TestBrowserTool:
    """BrowserTool execute 接口测试."""

    def test_execute_navigate(self, tool):
        """execute navigate 返回 session_id."""
        result = tool.execute({"action": "navigate", "url": "https://example.com"})
        assert result["success"] is True
        assert "session_id" in result

    def test_execute_navigate_has_url(self, tool):
        """navigate 结果包含 URL."""
        result = tool.execute({"action": "navigate", "url": "https://example.com"})
        assert result["url"] == "https://example.com"

    def test_execute_navigate_has_title(self, tool):
        """navigate 结果包含标题."""
        result = tool.execute({"action": "navigate", "url": "https://example.com"})
        assert result["title"]
        assert "example.com" in result["title"]

    def test_execute_navigate_has_snapshot(self, tool):
        """navigate 结果包含 snapshot."""
        result = tool.execute({"action": "navigate", "url": "https://example.com"})
        assert "snapshot" in result
        assert "nodes" in result["snapshot"]

    def test_execute_snapshot(self, tool):
        """execute snapshot 返回快照."""
        nav = tool.execute({"action": "navigate", "url": "https://example.com"})
        result = tool.execute({"action": "snapshot", "task_id": nav["session_id"]})
        assert result["success"] is True
        assert "snapshot" in result

    def test_execute_click(self, tool):
        """execute click 返回成功."""
        nav = tool.execute({"action": "navigate", "url": "https://example.com"})
        result = tool.execute({
            "action": "click",
            "task_id": nav["session_id"],
            "selector": "@e5",
        })
        assert result["success"] is True

    def test_execute_type_text(self, tool):
        """execute type_text 返回成功."""
        nav = tool.execute({"action": "navigate", "url": "https://example.com"})
        result = tool.execute({
            "action": "type_text",
            "task_id": nav["session_id"],
            "selector": "@e7",
            "text": "hello",
        })
        assert result["success"] is True
        assert result["text"] == "hello"

    def test_execute_screenshot(self, tool):
        """execute screenshot 返回 data_url."""
        nav = tool.execute({"action": "navigate", "url": "https://example.com"})
        result = tool.execute({
            "action": "screenshot",
            "task_id": nav["session_id"],
        })
        assert result["success"] is True
        assert result["data_url"].startswith("data:image/png")

    def test_execute_get_console(self, tool):
        """execute get_console 返回日志列表."""
        nav = tool.execute({"action": "navigate", "url": "https://example.com"})
        result = tool.execute({
            "action": "get_console",
            "task_id": nav["session_id"],
        })
        assert result["success"] is True
        assert isinstance(result["logs"], list)

    def test_execute_close(self, tool):
        """execute close 返回成功."""
        nav = tool.execute({"action": "navigate", "url": "https://example.com"})
        result = tool.execute({
            "action": "close",
            "task_id": nav["session_id"],
        })
        assert result["success"] is True

    def test_execute_close_all(self, tool):
        """execute close_all 返回关闭数量."""
        tool.execute({"action": "navigate", "url": "https://a.com"})
        tool.execute({"action": "navigate", "url": "https://b.com"})
        result = tool.execute({"action": "close_all"})
        assert result["closed_count"] == 2

    def test_execute_missing_action_raises(self, tool):
        """缺少 action 抛出 ValueError."""
        with pytest.raises(ValueError, match="required"):
            tool.execute({"url": "https://example.com"})

    def test_execute_invalid_action_raises(self, tool):
        """不支持的 action 抛出 ValueError."""
        with pytest.raises(ValueError, match="不支持"):
            tool.execute({"action": "invalid_action"})

    def test_execute_navigate_missing_url_raises(self, tool):
        """navigate 缺少 URL 抛出 ValueError."""
        with pytest.raises(ValueError, match="required"):
            tool.execute({"action": "navigate"})

    def test_execute_snapshot_missing_task_id_raises(self, tool):
        """snapshot 缺少 task_id 抛出 ValueError."""
        with pytest.raises(ValueError, match="required"):
            tool.execute({"action": "snapshot"})

    def test_execute_click_missing_selector_raises(self, tool):
        """click 缺少 selector 抛出 ValueError."""
        nav = tool.execute({"action": "navigate", "url": "https://example.com"})
        with pytest.raises(ValueError, match="required"):
            tool.execute({
                "action": "click",
                "task_id": nav["session_id"],
            })

    def test_execute_type_text_missing_text_raises(self, tool):
        """type_text 缺少 text 抛出 ValueError."""
        nav = tool.execute({"action": "navigate", "url": "https://example.com"})
        with pytest.raises(ValueError, match="required"):
            tool.execute({
                "action": "type_text",
                "task_id": nav["session_id"],
                "selector": "@e7",
            })

    def test_execute_close_missing_task_id_raises(self, tool):
        """close 缺少 task_id 抛出 ValueError."""
        with pytest.raises(ValueError, match="required"):
            tool.execute({"action": "close"})

    def test_execute_chain_workflow(self, tool):
        """完整工作流: navigate → click → type → screenshot → close."""
        nav = tool.execute({"action": "navigate", "url": "https://example.com"})
        sid = nav["session_id"]

        click_r = tool.execute({"action": "click", "task_id": sid, "selector": "@e5"})
        assert click_r["success"]

        type_r = tool.execute({"action": "type_text", "task_id": sid, "selector": "@e7", "text": "test"})
        assert type_r["success"]

        ss = tool.execute({"action": "screenshot", "task_id": sid})
        assert ss["success"]

        logs = tool.execute({"action": "get_console", "task_id": sid})
        assert len(logs["logs"]) >= 2

        close_r = tool.execute({"action": "close", "task_id": sid})
        assert close_r["success"]


# ============================================================================
# 4. Schema 测试
# ============================================================================


class TestSchema:
    """工具 Schema 测试."""

    def test_schema_name(self, tool):
        """Schema 名称正确."""
        assert tool.schema["name"] == TOOL_NAME

    def test_schema_description(self, tool):
        """Schema 描述非空."""
        assert tool.schema["description"]
        assert "browser" in tool.schema["description"].lower()

    def test_schema_parameters_type(self, tool):
        """参数类型为 object."""
        assert tool.schema["parameters"]["type"] == "object"

    def test_schema_action_required(self, tool):
        """action 为必填."""
        assert "action" in tool.schema["parameters"]["required"]

    def test_schema_action_enum(self, tool):
        """action 枚举包含所有操作."""
        enum = tool.schema["parameters"]["properties"]["action"]["enum"]
        assert set(enum) == set(SUPPORTED_ACTIONS)

    def test_schema_url_property(self, tool):
        """url 属性存在."""
        assert "url" in tool.schema["parameters"]["properties"]

    def test_schema_task_id_property(self, tool):
        """task_id 属性存在."""
        assert "task_id" in tool.schema["parameters"]["properties"]

    def test_schema_selector_property(self, tool):
        """selector 属性存在."""
        assert "selector" in tool.schema["parameters"]["properties"]

    def test_schema_text_property(self, tool):
        """text 属性存在."""
        assert "text" in tool.schema["parameters"]["properties"]


# ============================================================================
# 5. 常量与配置测试
# ============================================================================


class TestConstants:
    """常量测试."""

    def test_default_timeout(self):
        """默认超时为 30."""
        assert DEFAULT_TIMEOUT == 30

    def test_tool_name(self):
        """工具名称正确."""
        assert TOOL_NAME == "browser"

    def test_tool_description_not_empty(self):
        """工具描述非空."""
        assert TOOL_DESCRIPTION

    def test_supported_actions_length(self):
        """支持 8 个操作."""
        assert len(SUPPORTED_ACTIONS) == 8

    def test_supported_actions_navigate(self):
        """navigate 在支持列表中."""
        assert "navigate" in SUPPORTED_ACTIONS

    def test_supported_actions_snapshot(self):
        """snapshot 在支持列表中."""
        assert "snapshot" in SUPPORTED_ACTIONS

    def test_supported_actions_click(self):
        """click 在支持列表中."""
        assert "click" in SUPPORTED_ACTIONS

    def test_supported_actions_type_text(self):
        """type_text 在支持列表中."""
        assert "type_text" in SUPPORTED_ACTIONS

    def test_supported_actions_screenshot(self):
        """screenshot 在支持列表中."""
        assert "screenshot" in SUPPORTED_ACTIONS

    def test_supported_actions_get_console(self):
        """get_console 在支持列表中."""
        assert "get_console" in SUPPORTED_ACTIONS

    def test_supported_actions_close(self):
        """close 在支持列表中."""
        assert "close" in SUPPORTED_ACTIONS

    def test_supported_actions_close_all(self):
        """close_all 在支持列表中."""
        assert "close_all" in SUPPORTED_ACTIONS


# ============================================================================
# 6. 引擎配置测试
# ============================================================================


class TestEngineConfig:
    """引擎配置测试."""

    def test_headless_default(self, engine):
        """默认无头模式."""
        assert engine.headless is True

    def test_timeout_default(self, engine):
        """默认超时."""
        assert engine.timeout == 30

    def test_timeout_min(self):
        """超时最小为 1."""
        e = BrowserEngine(timeout=0)
        assert e.timeout == 1

    def test_custom_timeout(self):
        """自定义超时."""
        e = BrowserEngine(timeout=60)
        assert e.timeout == 60

    def test_non_headless(self):
        """非无头模式."""
        e = BrowserEngine(headless=False)
        assert e.headless is False
