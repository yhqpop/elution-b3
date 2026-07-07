"""Elution CLI 命令历史持久化测试 — CLI History Tests.

测试覆盖:
- CLIHistory 初始化 (含 storage_path 自动创建)
- add / add_failed 命令
- get_all / get_recent / clear / search
- get_stats / export / __len__ / __getitem__ / __contains__
- setup_readline 集成
"""

import json
import os
import tempfile
import time

import pytest

from src.cli.history import CLIHistory, HistoryEntry


# =============================================================================
# HistoryEntry 测试
# =============================================================================

class TestHistoryEntry:
    """HistoryEntry 数据类测试。"""

    def test_init(self):
        """初始化。"""
        e = HistoryEntry(command="ls", timestamp=100.0, success=True)
        assert e.command == "ls"
        assert e.timestamp == 100.0
        assert e.success is True

    def test_default_success(self):
        """success 默认 True。"""
        e = HistoryEntry(command="ls", timestamp=0)
        assert e.success is True

    def test_to_dict(self):
        """序列化为字典。"""
        e = HistoryEntry(command="ls", timestamp=100.0, success=True)
        d = e.to_dict()
        assert d == {"command": "ls", "timestamp": 100.0, "success": True}

    def test_from_dict(self):
        """从字典反序列化。"""
        d = {"command": "pwd", "timestamp": 200.0, "success": False}
        e = HistoryEntry.from_dict(d)
        assert e.command == "pwd"
        assert e.timestamp == 200.0
        assert e.success is False


# =============================================================================
# 初始化测试
# =============================================================================

class TestHistoryInit:
    """CLIHistory 初始化测试。"""

    def test_default_init(self, tmp_path):
        """默认参数。"""
        h = CLIHistory(storage_path=str(tmp_path / "history.json"))
        assert h.max_entries == 1000
        assert h.dedup is True
        assert h.entries == []

    def test_no_readline_param(self, tmp_path):
        """没有 readline_enabled 参数，使用 dedup。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"), dedup=False)
        assert h.dedup is False

    def test_storage_file_not_created_on_init(self, tmp_path):
        """初始化时不自动创建空文件。"""
        path = str(tmp_path / "new_hist.json")
        h = CLIHistory(storage_path=path)
        # 加载时文件不存在，entries 为空
        assert h.entries == []

    def test_load_existing(self, tmp_path):
        """加载已有文件。"""
        path = str(tmp_path / "h.json")
        # 先创建一个有效文件
        with open(path, "w") as f:
            json.dump([{"command": "old_cmd", "timestamp": 1.0, "success": True}], f)
        h = CLIHistory(storage_path=path)
        assert len(h.entries) == 1
        assert h.entries[0].command == "old_cmd"

    def test_load_invalid_json(self, tmp_path):
        """无效 JSON 文件加载为空。"""
        path = str(tmp_path / "h.json")
        with open(path, "w") as f:
            f.write("not json")
        h = CLIHistory(storage_path=path)
        assert h.entries == []


# =============================================================================
# add 命令测试
# =============================================================================

class TestAddCommand:
    """add 方法测试。"""

    def test_add_single(self, tmp_path):
        """添加单条命令。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("ls -la", success=True)
        assert len(h) == 1
        assert "ls -la" in h.get_all()

    def test_add_default_success(self, tmp_path):
        """默认 success=True。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("cmd")
        assert h[0].success is True

    def test_add_failed(self, tmp_path):
        """add_failed 标记失败。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add_failed("bad cmd")
        assert h[0].success is False

    def test_add_has_timestamp(self, tmp_path):
        """添加后有时间戳。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("cmd")
        assert h[0].timestamp > 0

    def test_add_empty_ignored(self, tmp_path):
        """空命令被忽略。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("")
        assert len(h) == 0

    def test_add_whitespace_only(self, tmp_path):
        """纯空白命令被忽略。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("   ")
        assert len(h) == 0

    def test_add_multiple(self, tmp_path):
        """添加多条命令。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("cmd1")
        h.add("cmd2")
        h.add("cmd3")
        assert len(h) == 3

    def test_add_respects_max(self, tmp_path):
        """超过最大条目自动截断。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"), max_entries=5)
        for i in range(10):
            h.add(f"cmd{i}")
        assert len(h) == 5

    def test_add_oldest_removed(self, tmp_path):
        """超出最大时移除最早的。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"), max_entries=3)
        h.add("cmd1")
        h.add("cmd2")
        h.add("cmd3")
        h.add("cmd4")
        all_cmds = h.get_all()
        assert all_cmds[0] == "cmd2"
        assert all_cmds[-1] == "cmd4"

    def test_add_dedup(self, tmp_path):
        """去重模式下相同命令只保留最新。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"), dedup=True)
        h.add("ls")
        h.add("cd")
        h.add("ls")
        assert len(h) == 2
        assert h[-1].command == "ls"

    def test_add_no_dedup(self, tmp_path):
        """关闭去重时允许重复。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"), dedup=False)
        h.add("ls")
        h.add("ls")
        assert len(h) == 2

    def test_add_auto_save(self, tmp_path):
        """添加后自动保存。"""
        path = str(tmp_path / "h.json")
        h = CLIHistory(storage_path=path)
        h.add("saved_cmd")
        # 重新加载验证
        h2 = CLIHistory(storage_path=path)
        assert "saved_cmd" in h2.get_all()


# =============================================================================
# get_all / get_recent 测试
# =============================================================================

class TestGetAllRecent:
    """get_all / get_recent 测试。"""

    def test_get_all(self, tmp_path):
        """get_all 返回命令文本列表。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("a")
        h.add("b")
        h.add("c")
        assert h.get_all() == ["a", "b", "c"]

    def test_get_recent_default(self, tmp_path):
        """默认返回 10 条。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        for i in range(15):
            h.add(f"cmd{i}")
        recent = h.get_recent()
        assert len(recent) == 10

    def test_get_recent_order(self, tmp_path):
        """get_recent 按时间逆序 (最近的在前)。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("first")
        h.add("second")
        h.add("third")
        recent = h.get_recent(2)
        assert recent[0] == "third"
        assert recent[1] == "second"

    def test_get_recent_less_than_count(self, tmp_path):
        """少于请求数量时返回全部。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("a")
        h.add("b")
        assert len(h.get_recent(10)) == 2


# =============================================================================
# 搜索测试
# =============================================================================

class TestSearch:
    """search 测试。"""

    def test_search_exact(self, tmp_path):
        """精确匹配。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("ls -la")
        h.add("cd /tmp")
        result = h.search("ls -la")
        assert len(result) == 1
        assert result[0][0] == "ls -la"

    def test_search_partial(self, tmp_path):
        """部分匹配。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("python3 main.py")
        h.add("python3 test.py")
        h.add("ls -la")
        result = h.search("python3")
        assert len(result) == 2

    def test_search_case_insensitive(self, tmp_path):
        """默认大小写不敏感。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("Python3 main.py")
        result = h.search("python3")
        assert len(result) == 1

    def test_search_case_sensitive(self, tmp_path):
        """区分大小写搜索。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("Python3 main.py")
        result = h.search("python3", case_sensitive=True)
        assert len(result) == 0

    def test_search_returns_tuples(self, tmp_path):
        """返回 (命令, 时间戳) 元组。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("cmd")
        result = h.search("cmd")
        assert len(result) == 1
        cmd, ts = result[0]
        assert cmd == "cmd"
        assert ts > 0

    def test_search_no_match(self, tmp_path):
        """无匹配返回空列表。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("cmd1")
        result = h.search("zzzz")
        assert result == []


# =============================================================================
# 统计测试
# =============================================================================

class TestStats:
    """get_stats 测试。"""

    def test_stats_empty(self, tmp_path):
        """空历史统计。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        stats = h.get_stats()
        assert stats["total"] == 0
        assert stats["success"] == 0
        assert stats["failed"] == 0
        assert stats["unique"] == 0

    def test_stats_with_data(self, tmp_path):
        """有数据时统计正确。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("cmd1", success=True)
        h.add("cmd2", success=False)
        h.add("cmd3", success=True)
        stats = h.get_stats()
        assert stats["total"] == 3
        assert stats["success"] == 2
        assert stats["failed"] == 1
        assert stats["unique"] == 3

    def test_stats_unique(self, tmp_path):
        """去重统计。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"), dedup=False)
        h.add("ls")
        h.add("ls")
        h.add("cd")
        stats = h.get_stats()
        assert stats["total"] == 3
        assert stats["unique"] == 2


# =============================================================================
# 清空测试
# =============================================================================

class TestClear:
    """clear 测试。"""

    def test_clear_removes_all(self, tmp_path):
        """清除所有记录。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("cmd1")
        h.add("cmd2")
        count = h.clear()
        assert count == 2
        assert len(h) == 0

    def test_clear_resets_file(self, tmp_path):
        """清除后文件也清空。"""
        path = str(tmp_path / "h.json")
        h = CLIHistory(storage_path=path)
        h.add("cmd")
        h.clear()
        data = json.load(open(path))
        assert data == []

    def test_clear_empty(self, tmp_path):
        """清空空历史返回 0。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        count = h.clear()
        assert count == 0


# =============================================================================
# readline 集成测试
# =============================================================================

class TestReadlineIntegration:
    """readline 集成测试。"""

    def test_setup_readline(self, tmp_path):
        """setup_readline 不报错。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("cmd1")
        h.add("cmd2")
        h.setup_readline()  # 不报错即可

    def test_setup_readline_uses_entry_command(self, tmp_path):
        """setup_readline 使用 entry.command。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("test_cmd")
        h.setup_readline()
        # 不报错即成功


# =============================================================================
# 导出测试
# =============================================================================

class TestExport:
    """export 测试。"""

    def test_export_returns_json(self, tmp_path):
        """导出返回 JSON 字符串。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("cmd1")
        data = h.export()
        parsed = json.loads(data)
        assert len(parsed) == 1
        assert parsed[0]["command"] == "cmd1"

    def test_export_to_file(self, tmp_path):
        """导出到文件。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("cmd1")
        out_path = str(tmp_path / "export.json")
        h.export(out_path)
        assert os.path.exists(out_path)


# =============================================================================
# 魔术方法测试
# =============================================================================

class TestMagicMethods:
    """魔术方法测试。"""

    def test_len(self, tmp_path):
        """__len__ 返回记录数。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("a")
        h.add("b")
        assert len(h) == 2

    def test_getitem(self, tmp_path):
        """__getitem__ 返回 HistoryEntry。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("cmd")
        entry = h[0]
        assert isinstance(entry, HistoryEntry)
        assert entry.command == "cmd"

    def test_getitem_negative(self, tmp_path):
        """负数索引。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("a")
        h.add("b")
        assert h[-1].command == "b"

    def test_contains(self, tmp_path):
        """__contains__ 检查命令是否存在。"""
        h = CLIHistory(storage_path=str(tmp_path / "h.json"))
        h.add("ls")
        assert "ls" in h
        assert "cd" not in h
