"""Phase 3-3: 多会话记忆检索模块 (session_search) 测试套件。

覆盖 SessionSearch 类的所有公开方法:
- discover(query, limit) — FTS5 风格关键词搜索
- scroll(session_id, around_message_id, window) — 会话窗口滚动
- read(session_id) — 读取完整会话
- browse() — 最近会话列表

使用临时 SQLite DB + SessionManager 做真实测试。
"""

import json
import tempfile
from pathlib import Path
from datetime import datetime, timezone

import pytest

from src.memory.session_search import SessionSearch


# ====================================================================
# Fixtures — 用 SessionManager 构建真实会话数据
# ====================================================================

@pytest.fixture
def tmp_session_dir():
    """临时会话目录。"""
    with tempfile.TemporaryDirectory() as tmp:
        yield tmp


@pytest.fixture
def populated_sessions(tmp_session_dir) -> list[str]:
    """创建 3 个会话,每个含多轮对话。返回 session_id 列表。"""
    from src.core.session import SessionManager

    mgr = SessionManager(sessions_dir=tmp_session_dir)
    ids = []

    # 会话 1: Python 研究
    sid1 = mgr.create(title="Python 装饰器研究", tags=["python", "research"])
    mgr.append_turn(sid1, "什么是 Python 装饰器？", "装饰器是 Python 中用于修改函数或类行为的模式。")
    mgr.append_turn(sid1, "能给个计时器装饰器的例子吗？", "当然, @timer 可以测量函数执行时间,使用 functools.wraps 包装原始函数。")
    mgr.append_turn(sid1, "类装饰器怎么写？", "类装饰器需要在 __init__ 中接收被装饰的类,并实现 __call__ 方法。")
    ids.append(sid1)

    # 会话 2: Docker 部署
    sid2 = mgr.create(title="Docker 部署指南", tags=["devops", "docker"])
    mgr.append_turn(sid2, "如何编写 Dockerfile？", "Dockerfile 定义了容器镜像的构建步骤,使用 FROM、COPY、RUN、CMD 等指令。")
    mgr.append_turn(sid2, "docker-compose 怎么配置多服务？", "在 docker-compose.yml 中定义 services 部分,每个服务指定 image、ports、volumes。")
    ids.append(sid2)

    # 会话 3: 空会话
    sid3 = mgr.create(title="未命名会话", tags=[])
    ids.append(sid3)

    # 保存所有状态
    from src.core.session import SessionState
    for sid in ids:
        state = mgr.load_state(sid) or SessionState()
        mgr.save_state(sid, state, truncate=False)

    return ids


@pytest.fixture
def session_search(tmp_session_dir, populated_sessions):
    """SessionSearch 实例,指向 populated sessions。"""
    return SessionSearch(sessions_dir=tmp_session_dir)


# ====================================================================
# 1. 初始化测试
# ====================================================================

class TestSessionSearchInit:

    def test_init_creates_db(self, tmp_session_dir):
        ss = SessionSearch(sessions_dir=tmp_session_dir)
        assert ss._db_path.exists()

    def test_init_with_custom_db_path(self, tmp_session_dir):
        db_path = Path(tmp_session_dir) / "custom_search.db"
        ss = SessionSearch(sessions_dir=tmp_session_dir, db_path=str(db_path))
        assert db_path.exists()

    def test_init_indexes_sessions(self, session_search, populated_sessions):
        # 索引后应能找到会话
        sessions = session_search.browse()
        assert len(sessions) == 3

    def test_init_empty_dir(self, tmp_session_dir):
        ss = SessionSearch(sessions_dir=tmp_session_dir)
        sessions = ss.browse()
        assert sessions == []


# ====================================================================
# 2. browse() — 最近会话列表
# ====================================================================

class TestBrowse:

    def test_browse_returns_all_sessions(self, session_search, populated_sessions):
        sessions = session_search.browse()
        assert len(sessions) == 3

    def test_browse_returns_dict_with_keys(self, session_search, populated_sessions):
        sessions = session_search.browse()
        for s in sessions:
            assert "session_id" in s
            assert "title" in s
            assert "turn_count" in s
            assert "last_updated" in s

    def test_browse_sorted_by_last_updated(self, session_search, populated_sessions):
        sessions = session_search.browse()
        # 最后创建的会话应该排最前 (reverse=True 是默认)
        assert sessions[0]["turn_count"] == 0  # 空会话最后创建

    def test_browse_with_limit(self, session_search, populated_sessions):
        sessions = session_search.browse(limit=2)
        assert len(sessions) == 2

    def test_browse_empty(self, tmp_session_dir):
        ss = SessionSearch(sessions_dir=tmp_session_dir)
        assert ss.browse() == []

    def test_browse_session_id_matches(self, session_search, populated_sessions):
        session_ids = {s["session_id"] for s in session_search.browse()}
        for sid in populated_sessions:
            assert sid in session_ids


# ====================================================================
# 3. read(session_id) — 读取完整会话
# ====================================================================

class TestRead:

    def test_read_returns_messages(self, session_search, populated_sessions):
        sid = populated_sessions[0]  # Python 装饰器研究
        messages = session_search.read(sid)
        assert len(messages) == 6  # 3 rounds * 2 (user + assistant)

    def test_read_message_structure(self, session_search, populated_sessions):
        sid = populated_sessions[0]
        messages = session_search.read(sid)
        for msg in messages:
            assert "role" in msg
            assert "content" in msg
            assert msg["role"] in ("user", "assistant")

    def test_read_preserves_order(self, session_search, populated_sessions):
        sid = populated_sessions[0]
        messages = session_search.read(sid)
        roles = [m["role"] for m in messages]
        # 应该交替 user, assistant
        assert roles == ["user", "assistant"] * 3

    def test_read_first_message(self, session_search, populated_sessions):
        sid = populated_sessions[0]
        messages = session_search.read(sid)
        assert messages[0]["role"] == "user"
        assert "装饰器" in messages[0]["content"]

    def test_read_empty_session(self, session_search, populated_sessions):
        sid = populated_sessions[2]  # 空会话
        messages = session_search.read(sid)
        assert messages == []

    def test_read_nonexistent_session(self, session_search):
        messages = session_search.read("nonexistent_id")
        assert messages == []

    def test_read_message_has_id(self, session_search, populated_sessions):
        sid = populated_sessions[0]
        messages = session_search.read(sid)
        for msg in messages:
            assert "id" in msg
            assert isinstance(msg["id"], int)


# ====================================================================
# 4. scroll(session_id, around_message_id, window) — 会话窗口滚动
# ====================================================================

class TestScroll:

    def test_scroll_returns_window(self, session_search, populated_sessions):
        sid = populated_sessions[0]
        messages = session_search.read(sid)
        mid = messages[2]["id"]  # 中间消息 (第3条, assistant回复)
        window = session_search.scroll(sid, mid, window=3)
        assert len(window) == 3

    def test_scroll_centered(self, session_search, populated_sessions):
        sid = populated_sessions[0]
        messages = session_search.read(sid)
        mid = messages[3]["id"]  # 第4条消息
        window = session_search.scroll(sid, mid, window=5)
        # 应该包含第2~6条(或全部如果不足)
        ids = [m["id"] for m in window]
        assert mid in ids

    def test_scroll_returns_messages_with_context(self, session_search, populated_sessions):
        sid = populated_sessions[0]
        messages = session_search.read(sid)
        mid = messages[0]["id"]
        window = session_search.scroll(sid, mid, window=3)
        # 包含第1条及其后2条
        assert window[0]["id"] == mid

    def test_scroll_window_larger_than_session(self, session_search, populated_sessions):
        sid = populated_sessions[0]
        messages = session_search.read(sid)
        mid = messages[0]["id"]
        window = session_search.scroll(sid, mid, window=100)
        assert len(window) == 6  # 总共只有6条

    def test_scroll_last_message(self, session_search, populated_sessions):
        sid = populated_sessions[0]
        messages = session_search.read(sid)
        last_id = messages[-1]["id"]
        window = session_search.scroll(sid, last_id, window=3)
        assert window[-1]["id"] == last_id

    def test_scroll_nonexistent_session(self, session_search):
        result = session_search.scroll("nonexistent_id", 1, window=5)
        assert result == []

    def test_scroll_nonexistent_message(self, session_search, populated_sessions):
        sid = populated_sessions[0]
        result = session_search.scroll(sid, 99999, window=3)
        assert result == []

    def test_scroll_preserves_order(self, session_search, populated_sessions):
        sid = populated_sessions[0]
        messages = session_search.read(sid)
        mid = messages[3]["id"]
        window = session_search.scroll(sid, mid, window=5)
        ids = [m["id"] for m in window]
        assert ids == sorted(ids)


# ====================================================================
# 5. discover(query, limit) — 跨会话关键词搜索
# ====================================================================

class TestDiscover:

    def test_discover_finds_python_session(self, session_search, populated_sessions):
        results = session_search.discover("装饰器")
        assert len(results) > 0
        # 应包含装饰器相关消息
        found_decorator = any("装饰器" in str(m.get("content", "")) for m in results)
        assert found_decorator

    def test_discover_finds_docker_session(self, session_search, populated_sessions):
        results = session_search.discover("docker")
        assert len(results) > 0
        found_docker = any("docker" in str(m.get("content", "")).lower() for m in results)
        assert found_docker

    def test_discover_returns_dict_list(self, session_search, populated_sessions):
        results = session_search.discover("Python")
        assert isinstance(results, list)
        for r in results:
            assert isinstance(r, dict)
            assert "session_id" in r
            assert "content" in r
            assert "role" in r

    def test_discover_limit(self, session_search, populated_sessions):
        results = session_search.discover("装饰器", limit=1)
        assert len(results) <= 1

    def test_discover_no_results(self, session_search, populated_sessions):
        results = session_search.discover("zzzzznonexistent12345")
        assert results == []

    def test_discover_returns_session_id(self, session_search, populated_sessions):
        results = session_search.discover("装饰器")
        python_sid = populated_sessions[0]
        found_sid = any(r["session_id"] == python_sid for r in results)
        assert found_sid

    def test_discover_case_insensitive(self, session_search, populated_sessions):
        results_upper = session_search.discover("PYTHON")
        results_lower = session_search.discover("python")
        # 应该找到相同的结果
        assert len(results_upper) == len(results_lower)

    def test_discover_result_has_timestamp(self, session_search, populated_sessions):
        results = session_search.discover("装饰器")
        for r in results:
            assert "timestamp" in r

    def test_discover_empty_db(self, tmp_session_dir):
        ss = SessionSearch(sessions_dir=tmp_session_dir)
        results = ss.discover("anything")
        assert results == []

    def test_discover_cross_session(self, session_search, populated_sessions):
        # 搜索一个在两个会话中都存在的通用词
        # "如何" 出现在 Docker 会话中
        results = session_search.discover("如何")
        assert len(results) > 0


# ====================================================================
# 6. 集成与边界测试
# ====================================================================

class TestIntegration:

    def test_full_workflow(self, tmp_session_dir):
        """完整工作流: 创建会话 → 索引 → 浏览 → 搜索 → 读取 → 滚动"""
        from src.core.session import SessionManager

        mgr = SessionManager(sessions_dir=tmp_session_dir)
        sid = mgr.create(title="测试工作流")
        mgr.append_turn(sid, "如何学习 Rust？", "Rust 是一门系统编程语言,强调内存安全和零成本抽象。")

        ss = SessionSearch(sessions_dir=tmp_session_dir)

        # 浏览
        sessions = ss.browse()
        assert len(sessions) == 1
        assert sessions[0]["session_id"] == sid

        # 搜索
        results = ss.discover("Rust")
        assert len(results) > 0
        assert any("Rust" in m["content"] for m in results)

        # 读取
        messages = ss.read(sid)
        assert len(messages) == 2

        # 滚动
        window = ss.scroll(sid, messages[0]["id"], window=2)
        assert len(window) == 2

    def test_reindex(self, tmp_session_dir):
        """动态添加会话后,重新索引能发现新数据。"""
        from src.core.session import SessionManager

        mgr = SessionManager(sessions_dir=tmp_session_dir)
        sid1 = mgr.create(title="会话1")
        mgr.append_turn(sid1, "Hello", "Hi there")

        ss = SessionSearch(sessions_dir=tmp_session_dir)
        assert len(ss.browse()) == 1

        # 添加新会话
        sid2 = mgr.create(title="会话2")
        mgr.append_turn(sid2, "World", "Hello World")

        # 重新索引
        ss.reindex()
        assert len(ss.browse()) == 2

    def test_discover_multilingual(self, session_search, populated_sessions):
        """中英文混合搜索。"""
        results_cn = session_search.discover("Python")
        results_en = session_search.discover("装饰器")
        # 两种搜索都应该有结果
        assert len(results_cn) > 0
        assert len(results_en) > 0

    def test_scroll_returns_all_on_small_window(self, session_search, populated_sessions):
        """会话消息少于 window 时,返回全部。"""
        sid = populated_sessions[0]
        messages = session_search.read(sid)
        mid = messages[0]["id"]
        window = session_search.scroll(sid, mid, window=100)
        assert len(window) == len(messages)


class TestSessionSearchEdgeCases:

    def test_read_with_invalid_session_id_format(self, session_search):
        """无效格式的 session_id 应返回空列表。"""
        assert session_search.read("") == []

    def test_scroll_window_zero(self, session_search, populated_sessions):
        """window=0 应返回空列表。"""
        sid = populated_sessions[0]
        messages = session_search.read(sid)
        if messages:
            mid = messages[0]["id"]
            assert session_search.scroll(sid, mid, window=0) == []

    def test_discover_with_special_chars(self, session_search, populated_sessions):
        """查询包含特殊字符。"""
        results = session_search.discover("装饰器？")
        # 特殊字符不应导致崩溃
        assert isinstance(results, list)
