"""L25 会话持久化测试 — 会话状态序列化/反序列化、跨会话恢复。"""

import asyncio
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import pytest_asyncio

from src.core.session import (
    SessionManager,
    SessionMetadata,
    SessionState,
    SESSION_DIR_DEFAULT,
    MAX_HISTORY_MESSAGES,
)


# ====================================================================
# 1. SessionMetadata 测试
# ====================================================================

class TestSessionMetadata:
    def test_create_default(self):
        meta = SessionMetadata()
        assert len(meta.session_id) == 16
        assert meta.title == ""
        assert meta.turn_count == 0
        assert meta.message_count == 0
        assert meta.tags == []
        assert meta.model_name == ""
        assert meta.created_at == meta.last_updated

    def test_create_with_params(self):
        meta = SessionMetadata(
            session_id="abc123",
            title="测试会话",
            tags=["research", "python"],
            model_name="qwen3.6",
        )
        assert meta.session_id == "abc123"
        assert meta.title == "测试会话"
        assert meta.tags == ["research", "python"]
        assert meta.model_name == "qwen3.6"

    def test_to_dict_and_from_dict(self):
        meta = SessionMetadata(
            session_id="test001",
            title="恢复测试",
            tags=["test"],
            model_name="gpt-4o",
        )
        meta.turn_count = 5
        meta.message_count = 10

        data = meta.to_dict()
        restored = SessionMetadata.from_dict(data)

        assert restored.session_id == "test001"
        assert restored.title == "恢复测试"
        assert restored.tags == ["test"]
        assert restored.model_name == "gpt-4o"
        assert restored.turn_count == 5
        assert restored.message_count == 10

    def test_roundtrip_empty(self):
        meta = SessionMetadata()
        data = meta.to_dict()
        restored = SessionMetadata.from_dict(data)
        assert restored.session_id == meta.session_id

    def test_touch_updates_timestamp(self):
        import time
        meta = SessionMetadata()
        old_ts = meta.last_updated
        time.sleep(0.01)
        meta.touch()
        assert meta.last_updated >= old_ts


# ====================================================================
# 2. SessionState 测试
# ====================================================================

class TestSessionState:
    def test_default_state(self):
        state = SessionState()
        assert state.history == []
        assert state.compressor_summary == ""
        assert state.compressor_count == 0
        assert state.system_prompt == ""
        assert state.turn_count == 0

    def test_state_with_data(self):
        history = [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好！"},
        ]
        state = SessionState(
            history=history,
            compressor_summary="摘要: 打招呼",
            compressor_count=2,
            system_prompt="你是助手",
            turn_count=1,
        )
        assert len(state.history) == 2
        assert state.compressor_summary == "摘要: 打招呼"
        assert state.compressor_count == 2
        assert state.system_prompt == "你是助手"
        assert state.turn_count == 1

    def test_to_dict_and_from_dict(self):
        state = SessionState(
            history=[{"role": "user", "content": "测试"}],
            compressor_summary="测试摘要",
            compressor_count=1,
            system_prompt="system",
            turn_count=1,
        )
        data = state.to_dict()
        restored = SessionState.from_dict(data)

        assert len(restored.history) == 1
        assert restored.history[0]["role"] == "user"
        assert restored.compressor_summary == "测试摘要"
        assert restored.compressor_count == 1
        assert restored.system_prompt == "system"
        assert restored.turn_count == 1

    def test_truncate_history(self):
        history = [{"role": "user", "content": f"msg{i}"} for i in range(600)]
        state = SessionState(history=history)
        state.truncate_history(max_messages=100)
        assert len(state.history) == 100
        # 保留最近的消息
        assert state.history[0]["content"] == "msg500"

    def test_truncate_history_no_op(self):
        history = [{"role": "user", "content": f"msg{i}"} for i in range(10)]
        state = SessionState(history=history)
        state.truncate_history(max_messages=100)
        assert len(state.history) == 10


# ====================================================================
# 3. SessionManager 测试
# ====================================================================

@pytest.fixture
def tmp_sessions_dir():
    with tempfile.TemporaryDirectory() as tmp:
        yield tmp


@pytest.fixture
def session_manager(tmp_sessions_dir):
    return SessionManager(sessions_dir=tmp_sessions_dir)


class TestSessionManagerCreate:
    def test_create_returns_id(self, session_manager):
        sid = session_manager.create(title="新会话")
        assert len(sid) == 16
        assert session_manager._session_path(sid).exists()

    def test_create_writes_metadata(self, session_manager):
        sid = session_manager.create(title="测试标题", tags=["tag1"], model_name="mock")
        meta = session_manager.load_metadata(sid)
        assert meta is not None
        assert meta.title == "测试标题"
        assert meta.tags == ["tag1"]
        assert meta.model_name == "mock"
        assert meta.session_id == sid

    def test_create_initializes_empty_state(self, session_manager):
        sid = session_manager.create()
        state = session_manager.load_state(sid)
        assert state is not None
        assert state.history == []
        assert state.compressor_count == 0

    def test_create_multiple_sessions(self, session_manager):
        sid1 = session_manager.create(title="会话1")
        sid2 = session_manager.create(title="会话2")
        assert sid1 != sid2

        meta1 = session_manager.load_metadata(sid1)
        meta2 = session_manager.load_metadata(sid2)
        assert meta1.title == "会话1"
        assert meta2.title == "会话2"


class TestSessionManagerSaveLoad:
    def test_save_and_load_state(self, session_manager):
        sid = session_manager.create()
        state = SessionState(
            history=[
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi there"},
            ],
            compressor_summary="摘要",
            compressor_count=1,
            system_prompt="你是助手",
            turn_count=2,
        )
        session_manager.save_state(sid, state)

        loaded = session_manager.load_state(sid)
        assert loaded is not None
        assert len(loaded.history) == 2
        assert loaded.compressor_summary == "摘要"
        assert loaded.compressor_count == 1
        assert loaded.system_prompt == "你是助手"
        assert loaded.turn_count == 2

    def test_save_truncates_history(self, session_manager):
        sid = session_manager.create()
        history = [{"role": "user", "content": f"msg{i}"} for i in range(600)]
        state = SessionState(history=history)
        session_manager.save_state(sid, state, truncate=True)

        loaded = session_manager.load_state(sid)
        assert len(loaded.history) == MAX_HISTORY_MESSAGES

    def test_save_no_truncate(self, session_manager):
        sid = session_manager.create()
        history = [{"role": "user", "content": f"msg{i}"} for i in range(600)]
        state = SessionState(history=history)
        session_manager.save_state(sid, state, truncate=False)

        loaded = session_manager.load_state(sid)
        assert len(loaded.history) == 600

    def test_load_nonexistent_session(self, session_manager):
        state = session_manager.load_state("nonexistent_id")
        assert state is None

    def test_load_metadata_nonexistent(self, session_manager):
        meta = session_manager.load_metadata("nonexistent_id")
        assert meta is None

    def test_append_turn(self, session_manager):
        sid = session_manager.create()
        session_manager.append_turn(sid, "你好", "你好！")
        session_manager.append_turn(sid, "今天天气如何？", "晴天。")

        history = session_manager.load_history(sid)
        assert len(history) == 2
        assert history[0]["user"] == "你好"
        assert history[0]["assistant"] == "你好！"
        assert history[1]["user"] == "今天天气如何？"
        assert "timestamp" in history[0]

    def test_append_turn_updates_metadata(self, session_manager):
        sid = session_manager.create()
        session_manager.append_turn(sid, "Q1", "A1")
        session_manager.append_turn(sid, "Q2", "A2")

        meta = session_manager.load_metadata(sid)
        assert meta.turn_count == 2
        assert meta.message_count == 4

    def test_append_turn_with_tool_calls(self, session_manager):
        sid = session_manager.create()
        tool_calls = [{"name": "search", "args": {"q": "python"}}]
        session_manager.append_turn(
            sid, "搜索python", "搜索结果...", tool_calls=tool_calls
        )

        history = session_manager.load_history(sid)
        assert len(history[0]["tool_calls"]) == 1
        assert history[0]["tool_calls"][0]["name"] == "search"

    def test_load_history_last_n(self, session_manager):
        sid = session_manager.create()
        for i in range(10):
            session_manager.append_turn(sid, f"Q{i}", f"A{i}")

        recent = session_manager.load_history(sid, last_n=3)
        assert len(recent) == 3
        assert recent[0]["user"] == "Q7"
        assert recent[-1]["user"] == "Q9"

    def test_load_history_empty(self, session_manager):
        sid = session_manager.create()
        history = session_manager.load_history(sid)
        assert history == []


# ====================================================================
# 4. 会话恢复集成测试
# ====================================================================

class TestSessionManagerResume:
    def _make_mock_loop(self, history=None, system_prompt=None):
        loop = MagicMock()
        loop.conversation_history = history or []
        loop.system_prompt = system_prompt
        loop.compressor = MagicMock()
        loop.compressor._previous_summary = ""
        loop.compressor.compression_count = 0
        return loop

    def test_resume_restores_history(self, session_manager):
        # 先保存一个有状态的会话
        sid = session_manager.create()
        state = SessionState(
            history=[
                {"role": "user", "content": "第一轮"},
                {"role": "assistant", "content": "回复一"},
                {"role": "user", "content": "第二轮"},
                {"role": "assistant", "content": "回复二"},
            ],
            compressor_summary="之前讨论了A和B",
            compressor_count=1,
            system_prompt="你是助手",
            turn_count=2,
        )
        session_manager.save_state(sid, state)

        # 恢复
        loop = self._make_mock_loop()
        result = session_manager.resume_to_loop(sid, loop)

        assert result is True
        assert len(loop.conversation_history) == 4
        assert loop.conversation_history[0]["content"] == "第一轮"
        assert loop.compressor._previous_summary == "之前讨论了A和B"
        assert loop.compressor.compression_count == 1
        assert loop.system_prompt == "你是助手"

    def test_resume_nonexistent_fails(self, session_manager):
        loop = self._make_mock_loop()
        result = session_manager.resume_to_loop("does_not_exist", loop)
        assert result is False

    def test_capture_from_loop(self, session_manager):
        sid = session_manager.create()
        loop = self._make_mock_loop(
            history=[
                {"role": "user", "content": "你好"},
                {"role": "assistant", "content": "你好！"},
            ],
            system_prompt="你是助手",
        )
        loop.compressor._previous_summary = "打招呼"
        loop.compressor.compression_count = 0

        state = session_manager.capture_from_loop(sid, loop)

        assert len(state.history) == 2
        assert state.compressor_summary == "打招呼"
        assert state.compressor_count == 0
        assert state.system_prompt == "你是助手"

    def test_save_loop_roundtrip(self, session_manager):
        sid = session_manager.create()
        loop = self._make_mock_loop(
            history=[
                {"role": "user", "content": "问题"},
                {"role": "assistant", "content": "回答"},
            ],
            system_prompt="system prompt",
        )
        loop.compressor._previous_summary = "摘要文本"
        loop.compressor.compression_count = 3

        # 保存
        session_manager.save_loop(sid, loop)

        # 恢复
        new_loop = self._make_mock_loop()
        session_manager.resume_to_loop(sid, new_loop)

        assert len(new_loop.conversation_history) == 2
        assert new_loop.system_prompt == "system prompt"
        assert new_loop.compressor._previous_summary == "摘要文本"
        assert new_loop.compressor.compression_count == 3


# ====================================================================
# 5. 会话管理操作测试
# ====================================================================

class TestSessionManagement:
    def test_list_sessions_empty(self, session_manager):
        sessions = session_manager.list_sessions()
        assert sessions == []

    def test_list_sessions(self, session_manager):
        sid1 = session_manager.create(title="A")
        sid2 = session_manager.create(title="B")
        sessions = session_manager.list_sessions()
        assert len(sessions) == 2
        ids = [s["session_id"] for s in sessions]
        assert sid1 in ids
        assert sid2 in ids

    def test_list_sessions_sorted(self, session_manager):
        sid1 = session_manager.create(title="First")
        import time
        time.sleep(0.01)
        sid2 = session_manager.create(title="Second")
        sessions = session_manager.list_sessions(sort_by="last_updated", reverse=True)
        assert sessions[0]["session_id"] == sid2
        assert sessions[1]["session_id"] == sid1

    def test_get_recent_session(self, session_manager):
        assert session_manager.get_recent_session() is None

        sid = session_manager.create(title="Recent")
        assert session_manager.get_recent_session() == sid

    def test_delete_session(self, session_manager):
        sid = session_manager.create()
        session_dir = session_manager.sessions_dir / sid
        assert session_dir.exists()

        result = session_manager.delete_session(sid)
        assert result is True
        assert not session_dir.exists()

    def test_delete_nonexistent(self, session_manager):
        result = session_manager.delete_session("ghost")
        assert result is False

    def test_update_title(self, session_manager):
        sid = session_manager.create(title="旧标题")
        result = session_manager.update_title(sid, "新标题")
        assert result is True
        meta = session_manager.load_metadata(sid)
        assert meta.title == "新标题"

    def test_update_title_nonexistent(self, session_manager):
        result = session_manager.update_title("ghost", "new")
        assert result is False

    def test_add_tag(self, session_manager):
        sid = session_manager.create(tags=["initial"])
        session_manager.add_tag(sid, "added")
        meta = session_manager.load_metadata(sid)
        assert "initial" in meta.tags
        assert "added" in meta.tags

    def test_add_tag_duplicate(self, session_manager):
        sid = session_manager.create(tags=["dup"])
        session_manager.add_tag(sid, "dup")
        session_manager.add_tag(sid, "dup")
        meta = session_manager.load_metadata(sid)
        assert meta.tags.count("dup") == 1


# ====================================================================
# 6. 端到端工作流测试
# ====================================================================

class TestSessionWorkflow:
    """完整生命周期: 创建 → 对话 → 保存 → 恢复 → 继续"""

    def test_full_lifecycle(self, tmp_sessions_dir):
        mgr = SessionManager(sessions_dir=tmp_sessions_dir)

        # 1. 创建会话
        sid = mgr.create(title="研究Python", tags=["python"], model_name="mock")

        # 2. 模拟多轮对话
        conversation = [
            ("什么是装饰器？", "装饰器是Python中修改函数行为的模式。"),
            ("能举个例子吗？", "比如 @timer 可以测量函数执行时间。"),
            ("那类装饰器呢？", "类装饰器用 __init__ 接收被装饰的类。"),
        ]

        loop = MagicMock()
        loop.conversation_history = []
        loop.system_prompt = "你是Python助手"
        loop.compressor = MagicMock()
        loop.compressor._previous_summary = ""
        loop.compressor.compression_count = 0

        for user_msg, assistant_msg in conversation:
            loop.conversation_history.append({"role": "user", "content": user_msg})
            loop.conversation_history.append({"role": "assistant", "content": assistant_msg})
            mgr.append_turn(sid, user_msg, assistant_msg)

        # 3. 保存状态
        mgr.save_loop(sid, loop)

        # 4. 恢复 (模拟新进程)
        mgr2 = SessionManager(sessions_dir=tmp_sessions_dir)
        new_loop = MagicMock()
        new_loop.conversation_history = []
        new_loop.system_prompt = None
        new_loop.compressor = MagicMock()
        new_loop.compressor._previous_summary = ""
        new_loop.compressor.compression_count = 0

        restored = mgr2.resume_to_loop(sid, new_loop)
        assert restored is True
        assert len(new_loop.conversation_history) == 6  # 3轮 * 2
        assert new_loop.conversation_history[0]["content"] == "什么是装饰器？"
        assert new_loop.system_prompt == "你是Python助手"

        # 5. 继续对话
        new_loop.conversation_history.append({"role": "user", "content": "谢谢"})
        new_loop.conversation_history.append({"role": "assistant", "content": "不客气"})
        mgr2.append_turn(sid, "谢谢", "不客气")

        # 6. 验证最终状态
        final_meta = mgr2.load_metadata(sid)
        assert final_meta.turn_count == 4  # 3 + 1
        assert final_meta.message_count == 8

        final_history = mgr2.load_history(sid)
        assert len(final_history) == 4

    def test_session_persists_across_manager_instances(self, tmp_sessions_dir):
        """验证会话数据在不同 SessionManager 实例间可共享。"""
        mgr1 = SessionManager(sessions_dir=tmp_sessions_dir)
        sid = mgr1.create(title="持久化测试")
        mgr1.append_turn(sid, "Q", "A")

        # 新管理器实例能看到之前的数据
        mgr2 = SessionManager(sessions_dir=tmp_sessions_dir)
        meta = mgr2.load_metadata(sid)
        assert meta is not None
        assert meta.title == "持久化测试"
        assert meta.turn_count == 1

    def test_disk_files_structure(self, tmp_sessions_dir):
        """验证磁盘文件结构。"""
        mgr = SessionManager(sessions_dir=tmp_sessions_dir)
        sid = mgr.create(title="结构测试")
        mgr.append_turn(sid, "Q", "A")
        mgr.save_loop(sid, MagicMock(
            conversation_history=[{"role": "user", "content": "Q"}],
            system_prompt="SP",
            compressor=MagicMock(_previous_summary="", compression_count=0),
        ))

        session_dir = Path(tmp_sessions_dir) / sid
        assert (session_dir / "state.json").exists()
        assert (session_dir / "history.jsonl").exists()
        assert (session_dir / "metadata.json").exists()

        # 验证 JSON 格式正确
        with open(session_dir / "state.json") as f:
            state_data = json.load(f)
            assert "history" in state_data

        with open(session_dir / "metadata.json") as f:
            meta_data = json.load(f)
            assert meta_data["title"] == "结构测试"

        # 验证 JSONL 格式正确
        with open(session_dir / "history.jsonl") as f:
            lines = f.readlines()
            assert len(lines) == 1
            turn = json.loads(lines[0])
            assert turn["user"] == "Q"
            assert turn["assistant"] == "A"
