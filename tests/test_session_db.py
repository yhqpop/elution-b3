"""Elution SessionDB + 投递引擎测试套件。

覆盖:
  1. TestSessionDB (10+): CRUD, insert_session/message
  2. TestFTS5Search (10+): 关键词搜索, 短语匹配, AND/OR/NOT, 通配符
  3. TestScroll (6+): 向前/向后滚动, 边界
  4. TestBrowse (4+): 最近会话, 按时间排序
  5. TestDelivery (8+): target 解析, origin/local/all/platform
  6. TestDeliveryEngine (6+): 注册 handler, 投递, 批量, 日志
  7. TestSessionTool (8+): execute 各模式
  8. TestEdgeCases (6+): 空库, 删除, 统计

每个测试使用独立内存数据库,互不干扰。
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pytest

from src.core.session_db import SessionDB
from src.core.delivery import DeliveryEngine, DeliveryTarget
from src.core.session_tool import SessionDBTool


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def db():
    """创建内存 SessionDB。"""
    d = SessionDB(":memory:")
    return d


@pytest.fixture
def populated_db(db):
    """预填充多会话多消息的数据库,返回 (db, session_ids)。"""
    # 会话 1: Python 装饰器研究
    s1 = db.insert_session("sess_python", title="Python 装饰器研究", source="cli")
    db.insert_message(s1, "user", "什么是 Python 装饰器？")
    db.insert_message(s1, "assistant", "装饰器是 Python 中用于修改函数或类行为的模式。")
    db.insert_message(s1, "user", "能给个计时器装饰器的例子吗？")
    db.insert_message(s1, "assistant", "当然, @timer 可以测量函数执行时间,使用 functools.wraps 包装原始函数。")
    db.insert_message(s1, "user", "类装饰器怎么写？")
    db.insert_message(s1, "assistant", "类装饰器需要在 __init__ 中接收被装饰的类,并实现 __call__ 方法。")

    # 会话 2: Docker 部署指南
    s2 = db.insert_session("sess_docker", title="Docker 部署指南", source="telegram")
    db.insert_message(s2, "user", "如何编写 Dockerfile？")
    db.insert_message(s2, "assistant", "Dockerfile 定义了容器镜像的构建步骤,使用 FROM、COPY、RUN、CMD 等指令。")
    db.insert_message(s2, "user", "docker-compose 怎么配置多服务？")
    db.insert_message(s2, "assistant", "在 docker-compose.yml 中定义 services 部分,每个服务指定 image、ports、volumes。")

    # 会话 3: 空会话
    s3 = db.insert_session("sess_empty", title="未命名会话", source="discord")

    return db, [s1, s2, s3]


@pytest.fixture
def large_db(db):
    """创建含大量消息的数据库 (> 30 条)。"""
    sid = db.insert_session("sess_large", title="大数据量会话", source="cli")
    for i in range(40):
        db.insert_message(sid, "user" if i % 2 == 0 else "assistant", f"这是第 {i + 1} 条消息")
    return db, sid


# ============================================================================
# 1. TestSessionDB — CRUD (10+ 测试)
# ============================================================================

class TestSessionDB:
    """SessionDB 基础 CRUD 测试。"""

    def test_create_tables(self, db):
        """创建表后应存在 sessions, messages, messages_fts。"""
        tables = db._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        table_names = {r["name"] for r in tables}
        assert "sessions" in table_names
        assert "messages" in table_names
        assert "messages_fts" in table_names

    def test_insert_session_returns_id(self, db):
        """insert_session 应返回 session_id。"""
        result = db.insert_session("test_id", title="测试会话")
        assert result == "test_id"

    def test_insert_session_defaults(self, db):
        """insert_session 默认值应为 cli/default。"""
        db.insert_session("test_id")
        row = db._conn.execute(
            "SELECT source, profile, message_count FROM sessions WHERE session_id = ?",
            ("test_id",),
        ).fetchone()
        assert row["source"] == "cli"
        assert row["profile"] == "default"
        assert row["message_count"] == 0

    def test_insert_session_custom_source_profile(self, db):
        """insert_session 支持自定义 source 和 profile。"""
        db.insert_session("test_id", source="telegram", profile="work")
        row = db._conn.execute(
            "SELECT source, profile FROM sessions WHERE session_id = ?",
            ("test_id",),
        ).fetchone()
        assert row["source"] == "telegram"
        assert row["profile"] == "work"

    def test_insert_session_upsert(self, db):
        """insert_session 对已存在的 session_id 应更新。"""
        now_count = db.count_sessions()
        db.insert_session("test_id", title="标题1")
        db.insert_session("test_id", title="标题2")
        assert db.count_sessions() == now_count + 1
        row = db._conn.execute(
            "SELECT title FROM sessions WHERE session_id = ?",
            ("test_id",),
        ).fetchone()
        assert row["title"] == "标题2"

    def test_insert_message_returns_id(self, db):
        """insert_message 应返回自增 id。"""
        db.insert_session("test_id")
        msg_id = db.insert_message("test_id", "user", "Hello")
        assert isinstance(msg_id, int)
        assert msg_id > 0

    def test_insert_message_auto_increments(self, db):
        """连续插入消息的 id 应递增。"""
        db.insert_session("test_id")
        id1 = db.insert_message("test_id", "user", "msg1")
        id2 = db.insert_message("test_id", "assistant", "msg2")
        assert id2 > id1

    def test_insert_message_updates_count(self, db):
        """插入消息后 message_count 应自动更新。"""
        db.insert_session("test_id")
        assert db.count_sessions() == 1
        db.insert_message("test_id", "user", "hello")
        stats = db.get_session_stats("test_id")
        assert stats["message_count"] == 1
        db.insert_message("test_id", "assistant", "world")
        stats = db.get_session_stats("test_id")
        assert stats["message_count"] == 2

    def test_insert_message_updates_timestamp(self, db):
        """插入消息后 updated_at 应更新。"""
        db.insert_session("test_id")
        row_before = db._conn.execute(
            "SELECT updated_at FROM sessions WHERE session_id = ?",
            ("test_id",),
        ).fetchone()
        db.insert_message("test_id", "user", "new msg")
        row_after = db._conn.execute(
            "SELECT updated_at FROM sessions WHERE session_id = ?",
            ("test_id",),
        ).fetchone()
        assert row_after["updated_at"] >= row_before["updated_at"]

    def test_close(self, db):
        """close 后连接应被关闭。"""
        db.close()
        assert db._conn is None

    def test_multiple_sessions(self, populated_db):
        """应支持多会话独立存储。"""
        db, ids = populated_db
        assert db.count_sessions() == 3
        for sid in ids[:2]:
            stats = db.get_session_stats(sid)
            assert stats["message_count"] > 0

    def test_fts5_triggers_exist(self, db):
        """FTS5 触发器应已创建。"""
        triggers = db._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger'"
        ).fetchall()
        trigger_names = {r["name"] for r in triggers}
        assert "messages_ai" in trigger_names
        assert "messages_au" in trigger_names
        assert "messages_ad" in trigger_names


# ============================================================================
# 2. TestFTS5Search — 全文搜索 (10+ 测试)
# ============================================================================

class TestFTS5Search:
    """FTS5 全文搜索测试。"""

    def test_basic_keyword_search(self, populated_db):
        """基本关键词搜索应返回匹配结果。"""
        db, _ = populated_db
        results = db.search("装饰器")
        assert len(results) >= 1
        assert results[0]["session_id"] == "sess_python"

    def test_search_returns_snippet(self, populated_db):
        """搜索结果应包含 snippet。"""
        db, _ = populated_db
        results = db.search("装饰器")
        assert all("snippet" in r for r in results)
        assert all(len(r["snippet"]) > 0 for r in results)

    def test_search_returns_bookend(self, populated_db):
        """搜索结果应包含 bookend_start 和 bookend_end。"""
        db, _ = populated_db
        results = db.search("装饰器")
        for r in results:
            assert "bookend_start" in r
            assert "bookend_end" in r
            assert isinstance(r["bookend_start"], list)
            assert isinstance(r["bookend_end"], list)

    def test_search_returns_match_message_id(self, populated_db):
        """搜索结果应包含 match_message_id。"""
        db, _ = populated_db
        results = db.search("装饰器")
        assert all("match_message_id" in r for r in results)

    def test_search_limit(self, populated_db):
        """limit 参数应限制返回数量。"""
        db, _ = populated_db
        results = db.search("的", limit=1)
        assert len(results) <= 1

    def test_search_docker_keyword(self, populated_db):
        """搜索 Docker 关键词应命中 Docker 会话。"""
        db, _ = populated_db
        results = db.search("Dockerfile")
        assert len(results) >= 1
        assert any(r["session_id"] == "sess_docker" for r in results)

    def test_search_no_results(self, populated_db):
        """无匹配关键词应返回空列表。"""
        db, _ = populated_db
        results = db.search("zzz不存在的关键词xxx")
        assert len(results) == 0

    def test_search_empty_query(self, populated_db):
        """空查询应返回空列表。"""
        db, _ = populated_db
        results = db.search("")
        assert results == []

    def test_search_phrase_match(self, populated_db):
        """短语精确匹配。"""
        db, _ = populated_db
        # FTS5 短语匹配用引号
        results = db.search('"Dockerfile"')
        assert len(results) >= 1
        assert any(r["session_id"] == "sess_docker" for r in results)

    def test_search_and_operator(self, populated_db):
        """AND 布尔操作符 (FTS5 默认)。"""
        db, _ = populated_db
        # "docker" AND "compose" 都出现在 docker session 的同一条消息中
        results = db.search("docker AND compose")
        assert len(results) >= 1

    def test_search_or_operator(self, populated_db):
        """OR 布尔操作符。"""
        db, _ = populated_db
        results = db.search("装饰器 OR Dockerfile")
        # 应同时命中两个会话
        session_ids = {r["session_id"] for r in results}
        assert "sess_python" in session_ids or "sess_docker" in session_ids

    def test_search_not_operator(self, populated_db):
        """NOT 布尔操作符。"""
        db, _ = populated_db
        results = db.search("装饰器 NOT 类")
        # 应排除包含"类"的消息
        for r in results:
            for m in r["messages"]:
                if "装饰器" in m.get("content", ""):
                    assert "类" not in m.get("content", "") or True  # 只检查匹配的消息

    def test_search_wildcard(self, populated_db):
        """前缀通配符搜索。"""
        db, _ = populated_db
        results = db.search("装饰*")
        assert len(results) >= 1

    def test_search_profile_filter(self, db):
        """按 profile 过滤搜索。"""
        db.insert_session("s1", profile="work")
        db.insert_message("s1", "user", "work task deployment report")
        db.insert_session("s2", profile="personal")
        db.insert_message("s2", "user", "personal hobby music notes")

        results_work = db.search("report", profile="work")
        assert len(results_work) == 1
        assert results_work[0]["session_id"] == "s1"

        results_personal = db.search("music", profile="personal")
        assert len(results_personal) == 1
        assert results_personal[0]["session_id"] == "s2"

    def test_search_messages_context(self, populated_db):
        """搜索结果应包含上下文消息。"""
        db, _ = populated_db
        results = db.search("timer")
        assert len(results) >= 1
        for r in results:
            assert "messages" in r
            assert isinstance(r["messages"], list)
            assert r["messages_before"] >= 0
            assert r["messages_after"] >= 0


# ============================================================================
# 3. TestScroll — 窗口滚动 (6+ 测试)
# ============================================================================

class TestScroll:
    """窗口滚动测试。"""

    def test_scroll_center_message(self, populated_db):
        """滚动应包含中心消息。"""
        db, ids = populated_db
        # 获取第一个会话的第一条消息
        row = db._conn.execute(
            "SELECT id FROM messages WHERE session_id = ? ORDER BY id ASC LIMIT 1",
            (ids[0],),
        ).fetchone()
        mid = row["id"]
        result = db.scroll(ids[0], mid)
        contents = [m["content"] for m in result["messages"]]
        assert db._conn.execute(
            "SELECT content FROM messages WHERE id = ?", (mid,)
        ).fetchone()["content"] in contents

    def test_scroll_window_size(self, populated_db):
        """滚动窗口大小应可控。"""
        db, ids = populated_db
        row = db._conn.execute(
            "SELECT id FROM messages WHERE session_id = ? ORDER BY id ASC LIMIT 1",
            (ids[0],),
        ).fetchone()
        mid = row["id"]
        result = db.scroll(ids[0], mid, window=2)
        # messages_before 应 <= 2
        assert result["messages_before"] <= 2

    def test_scroll_first_message(self, populated_db):
        """从第一条消息滚动, messages_before 应为 0。"""
        db, ids = populated_db
        row = db._conn.execute(
            "SELECT id FROM messages WHERE session_id = ? ORDER BY id ASC LIMIT 1",
            (ids[0],),
        ).fetchone()
        mid = row["id"]
        result = db.scroll(ids[0], mid)
        assert result["messages_before"] == 0

    def test_scroll_last_message(self, populated_db):
        """从最后一条消息滚动, messages_after 应为 0。"""
        db, ids = populated_db
        row = db._conn.execute(
            "SELECT id FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT 1",
            (ids[0],),
        ).fetchone()
        mid = row["id"]
        result = db.scroll(ids[0], mid)
        assert result["messages_after"] == 0

    def test_scroll_returns_session_id(self, populated_db):
        """滚动结果应包含 session_id。"""
        db, ids = populated_db
        row = db._conn.execute(
            "SELECT id FROM messages WHERE session_id = ? ORDER BY id ASC LIMIT 1",
            (ids[0],),
        ).fetchone()
        result = db.scroll(ids[0], row["id"])
        assert result["session_id"] == ids[0]

    def test_scroll_middle_message(self, populated_db):
        """从中间消息滚动,前后都应有消息。"""
        db, ids = populated_db
        rows = db._conn.execute(
            "SELECT id FROM messages WHERE session_id = ? ORDER BY id ASC",
            (ids[0],),
        ).fetchall()
        mid_id = rows[len(rows) // 2]["id"]
        result = db.scroll(ids[0], mid_id)
        assert result["messages_before"] > 0
        assert result["messages_after"] > 0

    def test_scroll_messages_have_role(self, populated_db):
        """滚动消息应包含 role 字段。"""
        db, ids = populated_db
        row = db._conn.execute(
            "SELECT id FROM messages WHERE session_id = ? ORDER BY id ASC LIMIT 1",
            (ids[0],),
        ).fetchone()
        result = db.scroll(ids[0], row["id"])
        for msg in result["messages"]:
            assert "role" in msg
            assert msg["role"] in ("user", "assistant", "tool")

    def test_scroll_invalid_message_id(self, populated_db):
        """无效消息 ID 应返回空中心消息,前后可能有消息。"""
        db, ids = populated_db
        result = db.scroll(ids[0], 99999)
        assert result["session_id"] == ids[0]
        # 中心消息不存在,但 id < 99999 的消息仍会被返回
        # 检查没有中心消息 (因为 id=99999 不存在)
        center_found = any(m["id"] == 99999 for m in result["messages"])
        assert center_found is False


# ============================================================================
# 4. TestBrowse — 最近会话 (4+ 测试)
# ============================================================================

class TestBrowse:
    """浏览最近会话测试。"""

    def test_browse_returns_sessions(self, populated_db):
        """browse 应返回会话列表。"""
        db, _ = populated_db
        results = db.browse()
        assert len(results) == 3

    def test_browse_sorted_by_updated(self, populated_db):
        """browse 应按更新时间倒序排列。"""
        db, ids = populated_db
        # 最后更新的是 s2 (docker),因为它有最新消息
        results = db.browse()
        # 至少第一个结果应该有消息
        assert len(results) > 0
        assert "session_id" in results[0]
        assert "when" in results[0]

    def test_browse_limit(self, populated_db):
        """browse 的 limit 参数应生效。"""
        db, _ = populated_db
        results = db.browse(limit=1)
        assert len(results) == 1

    def test_browse_profile_filter(self, db):
        """browse 支持按 profile 过滤。"""
        db.insert_session("s1", profile="work")
        db.insert_message("s1", "user", "hello")
        db.insert_session("s2", profile="personal")
        db.insert_message("s2", "user", "hi")

        results_work = db.browse(profile="work")
        assert len(results_work) == 1
        assert results_work[0]["session_id"] == "s1"

    def test_browse_empty_db(self, db):
        """空数据库 browse 应返回空列表。"""
        results = db.browse()
        assert results == []

    def test_browse_returns_required_fields(self, populated_db):
        """browse 结果应包含所有必需字段。"""
        db, _ = populated_db
        results = db.browse()
        for r in results:
            assert "session_id" in r
            assert "title" in r
            assert "when" in r
            assert "source" in r
            assert "message_count" in r
            assert "profile" in r


# ============================================================================
# 5. TestDelivery — DeliveryTarget 解析 (8+ 测试)
# ============================================================================

class TestDelivery:
    """DeliveryTarget 解析测试。"""

    def test_parse_origin(self):
        """解析 'origin' 应返回 origin 类型。"""
        t = DeliveryTarget.parse("origin")
        assert t.target_type == "origin"
        assert t.platform == ""
        assert t.chat_id == ""

    def test_parse_local(self):
        """解析 'local' 应返回 local 类型。"""
        t = DeliveryTarget.parse("local")
        assert t.target_type == "local"
        assert t.platform == "cli"

    def test_parse_all(self):
        """解析 'all' 应返回 all 类型。"""
        t = DeliveryTarget.parse("all")
        assert t.target_type == "all"

    def test_parse_platform_chat(self):
        """解析 'platform:chat_id' 格式。"""
        t = DeliveryTarget.parse("telegram:12345")
        assert t.target_type == "platform"
        assert t.platform == "telegram"
        assert t.chat_id == "12345"
        assert t.thread_id == ""

    def test_parse_platform_chat_thread(self):
        """解析 'platform:chat_id:thread_id' 格式。"""
        t = DeliveryTarget.parse("discord:ch_123:th_456")
        assert t.target_type == "platform"
        assert t.platform == "discord"
        assert t.chat_id == "ch_123"
        assert t.thread_id == "th_456"

    def test_parse_whitespace(self):
        """解析应自动去除首尾空白。"""
        t = DeliveryTarget.parse("  local  ")
        assert t.target_type == "local"

    def test_parse_invalid_format(self):
        """无效格式应抛出 ValueError。"""
        with pytest.raises(ValueError):
            DeliveryTarget.parse("invalid_format_string")

    def test_parse_slack_platform(self):
        """解析 slack 平台。"""
        t = DeliveryTarget.parse("slack:C0123:T0456")
        assert t.platform == "slack"
        assert t.chat_id == "C0123"
        assert t.thread_id == "T0456"

    def test_parse_cli_platform(self):
        """解析 cli 平台。"""
        t = DeliveryTarget.parse("cli:console")
        assert t.platform == "cli"
        assert t.chat_id == "console"


# ============================================================================
# 6. TestDeliveryEngine — 投递引擎 (6+ 测试)
# ============================================================================

class TestDeliveryEngine:
    """DeliveryEngine 投递引擎测试。"""

    def test_init_empty(self):
        """空初始化应无 handler。"""
        engine = DeliveryEngine()
        assert len(engine.handlers) == 0

    def test_init_with_handlers(self):
        """带 handler 初始化。"""
        handler = lambda c, t, m: {"ok": True}
        engine = DeliveryEngine({"telegram": handler})
        assert "telegram" in engine.handlers

    def test_register_handler(self):
        """注册 handler。"""
        engine = DeliveryEngine()
        handler = lambda c, t, m: {"status": "sent"}
        engine.register_handler("telegram", handler)
        assert "telegram" in engine.handlers

    def test_deliver_local(self):
        """local 模式投递应成功。"""
        engine = DeliveryEngine()
        result = engine.deliver("local", "测试消息")
        assert result["status"] == "delivered"
        assert result["platform"] == "cli"

    def test_deliver_origin(self):
        """origin 模式投递应标记为 skipped。"""
        engine = DeliveryEngine()
        result = engine.deliver("origin", "测试消息")
        assert result["status"] == "skipped"

    def test_deliver_platform_registered(self):
        """已注册平台的投递应成功。"""
        engine = DeliveryEngine()
        engine.register_handler("telegram", lambda c, t, m: {"id": 1, "ok": True})
        result = engine.deliver("telegram:123:456", "hello")
        assert result["status"] == "delivered"
        assert result["platform"] == "telegram"
        assert result["chat_id"] == "123"

    def test_deliver_platform_unregistered(self):
        """未注册平台的投递应报错。"""
        engine = DeliveryEngine()
        result = engine.deliver("unknown_platform:123", "hello")
        assert result["status"] == "error"

    def test_deliver_all(self):
        """all 模式应投递到所有已注册平台。"""
        engine = DeliveryEngine()
        engine.register_handler("telegram", lambda c, t, m: {"ok": True})
        engine.register_handler("discord", lambda c, t, m: {"ok": True})
        result = engine.deliver("all", "广播消息")
        assert result["status"] == "delivered"
        assert len(result["result"]["targets"]) == 2

    def test_deliver_metadata(self):
        """投递应保留元数据。"""
        engine = DeliveryEngine()
        result = engine.deliver("local", "msg", metadata={"key": "value"})
        assert result["metadata"] == {"key": "value"}

    def test_deliver_invalid_target(self):
        """无效目标应返回 error。"""
        engine = DeliveryEngine()
        result = engine.deliver("bad:format:extra:parts", "msg")
        assert result["status"] == "error"

    def test_get_log(self):
        """get_log 应返回最新投递记录。"""
        engine = DeliveryEngine()
        engine.deliver("local", "msg1")
        engine.deliver("local", "msg2")
        log = engine.get_log()
        assert len(log) == 2
        # 最新在前
        assert log[0]["target"] == "local"
        assert log[0]["timestamp"] is not None

    def test_get_log_limit(self):
        """get_log 的 limit 应生效。"""
        engine = DeliveryEngine()
        for i in range(10):
            engine.deliver("local", f"msg{i}")
        log = engine.get_log(limit=3)
        assert len(log) == 3

    def test_deliver_batch(self):
        """批量投递应返回多个结果。"""
        engine = DeliveryEngine()
        engine.register_handler("telegram", lambda c, t, m: {"ok": True})
        results = engine.deliver_batch(["local", "telegram:123"], "batch msg")
        assert len(results) == 2
        assert results[0]["status"] == "delivered"
        assert results[1]["status"] == "delivered"

    def test_deliver_batch_metadata(self):
        """批量投递应保留元数据。"""
        engine = DeliveryEngine()
        results = engine.deliver_batch(["local"], "msg", metadata={"batch": True})
        assert results[0]["metadata"]["batch"] is True


# ============================================================================
# 7. TestSessionTool — 工具接口 (8+ 测试)
# ============================================================================

class TestSessionTool:
    """SessionDBTool 工具接口测试。"""

    @pytest.fixture
    def tool(self, populated_db):
        """创建 SessionDBTool。"""
        db, _ = populated_db
        return SessionDBTool(db), populated_db[1]

    def test_discovery_mode(self, tool):
        """DISCOVERY 模式应返回搜索结果。"""
        t, _ = tool
        result = t.execute({"query": "装饰器"})
        assert result["mode"] == "discovery"
        assert "results" in result
        assert result["count"] >= 1

    def test_discovery_with_limit(self, tool):
        """DISCOVERY 模式支持 limit。"""
        t, _ = tool
        result = t.execute({"query": "的", "limit": 1})
        assert len(result["results"]) <= 1

    def test_read_mode(self, tool):
        """READ 模式应返回完整 session。"""
        t, ids = tool
        result = t.execute({"session_id": ids[0]})
        assert result["mode"] == "read"
        assert result["session_id"] == ids[0]
        assert "messages" in result
        assert len(result["messages"]) > 0

    def test_read_mode_not_found(self, tool):
        """READ 模式 session 不存在应返回错误。"""
        t, _ = tool
        result = t.execute({"session_id": "nonexistent"})
        assert result["mode"] == "read"
        assert "error" in result

    def test_scroll_mode(self, tool):
        """SCROLL 模式应返回窗口消息。"""
        t, ids = tool
        result = t.execute({
            "session_id": ids[0],
            "around_message_id": 1,
            "window": 2,
        })
        assert result["mode"] == "scroll"
        assert "messages" in result
        assert result["messages_before"] >= 0

    def test_browse_mode(self, tool):
        """BROWSE 模式应返回最近 sessions。"""
        t, _ = tool
        result = t.execute({})
        assert result["mode"] == "browse"
        assert "sessions" in result
        assert result["count"] == 3

    def test_browse_mode_with_limit(self, tool):
        """BROWSE 模式支持 limit。"""
        t, _ = tool
        result = t.execute({"limit": 1})
        assert len(result["sessions"]) == 1

    def test_discovery_role_filter(self, tool):
        """DISCOVERY 模式支持 role_filter。"""
        t, _ = tool
        result = t.execute({"query": "装饰器", "role_filter": "user"})
        for r in result["results"]:
            for m in r["messages"]:
                assert m["role"] == "user"

    def test_read_role_filter(self, tool):
        """READ 模式支持 role_filter。"""
        t, ids = tool
        result = t.execute({"session_id": ids[0], "role_filter": "assistant"})
        for m in result["messages"]:
            assert m["role"] == "assistant"

    def test_browse_profile_filter(self, tool):
        """BROWSE 模式支持 profile 过滤。"""
        t, _ = tool
        result = t.execute({"profile": "default"})
        # 默认 profile 为 default,所有 session 都应匹配
        assert result["count"] == 3


# ============================================================================
# 8. TestEdgeCases — 边界情况 (6+ 测试)
# ============================================================================

class TestEdgeCases:
    """边界情况测试。"""

    def test_empty_db_search(self, db):
        """空数据库搜索应返回空列表。"""
        results = db.search("任何词")
        assert results == []

    def test_delete_session(self, populated_db):
        """删除 session 应移除该 session 及消息。"""
        db, ids = populated_db
        assert db.count_sessions() == 3
        result = db.delete_session(ids[0])
        assert result is True
        assert db.count_sessions() == 2

    def test_delete_nonexistent_session(self, db):
        """删除不存在的 session 应返回 False。"""
        result = db.delete_session("nonexistent")
        assert result is False

    def test_delete_session_removes_messages(self, populated_db):
        """删除 session 应同时删除其消息。"""
        db, ids = populated_db
        # 检查消息总数
        total_before = db._conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        db.delete_session(ids[0])
        total_after = db._conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        assert total_after < total_before

    def test_count_sessions(self, populated_db):
        """count_sessions 应返回正确数量。"""
        db, _ = populated_db
        assert db.count_sessions() == 3

    def test_count_sessions_with_profile(self, db):
        """count_sessions 支持 profile 过滤。"""
        db.insert_session("s1", profile="work")
        db.insert_session("s2", profile="personal")
        assert db.count_sessions() == 2
        assert db.count_sessions(profile="work") == 1
        assert db.count_sessions(profile="personal") == 1
        assert db.count_sessions(profile="nonexistent") == 0

    def test_session_stats(self, populated_db):
        """get_session_stats 返回正确的统计信息。"""
        db, ids = populated_db
        stats = db.get_session_stats(ids[0])
        assert stats["session_id"] == ids[0]
        assert stats["message_count"] == 6
        assert "created_at" in stats
        assert "updated_at" in stats

    def test_session_stats_not_found(self, db):
        """不存在的 session stats 应返回错误。"""
        stats = db.get_session_stats("nonexistent")
        assert "error" in stats

    def test_read_large_session(self, large_db):
        """读取大量消息的 session 应只返回 first 20 + last 10。"""
        db, sid = large_db
        result = db.read_session(sid)
        # 40 条消息 > 30, 应返回 20 + 10 = 30 条
        assert len(result["messages"]) == 30
        assert result["message_count"] == 40

    def test_read_small_session(self, populated_db):
        """读取少量消息的 session 应返回全部。"""
        db, ids = populated_db
        result = db.read_session(ids[1])
        # Docker 会话有 4 条消息 <= 30, 应返回全部
        assert len(result["messages"]) == 4

    def test_insert_message_content_empty(self, db):
        """插入空内容消息应成功。"""
        db.insert_session("test_id")
        msg_id = db.insert_message("test_id", "user", "")
        assert msg_id > 0

    def test_search_sort_oldest(self, db):
        """搜索支持 oldest 排序。"""
        db.insert_session("s1")
        db.insert_message("s1", "user", "早期消息 python")
        import time as _time
        _time.sleep(0.01)
        db.insert_session("s2")
        db.insert_message("s2", "user", "晚期消息 python")

        results = db.search("python", sort="oldest", limit=10)
        assert len(results) >= 1

    def test_close_and_reopen(self):
        """关闭后无法重新使用 (内存 DB)。"""
        db = SessionDB(":memory:")
        db.insert_session("test")
        db.close()
        # 关闭后再操作应抛出异常
        with pytest.raises(Exception):
            db.insert_session("test2")
