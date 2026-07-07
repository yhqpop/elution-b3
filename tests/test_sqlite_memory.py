"""Elution SQLite Memory Provider 测试套件。

测试矩阵:
  1. TfIdfVectorizer: tokenize, vectorize, cosine_similarity, serialize/deserialize
  2. SqliteMemoryProvider: 生命周期 (initialize/shutdown/is_available)
  3. sync_turn: 写入对话轮次
  4. prefetch: 语义检索 + 关键词后备
  5. 工具接口: search / add / remove
  6. system_prompt_block
  7. 事件钩子: on_session_switch / on_session_end
"""

import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path
from datetime import datetime

# 加入项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.memory.sqlite_provider import (
    SqliteMemoryProvider,
    TfIdfVectorizer,
)


# =============================================================================
# 测试 1-5: TfIdfVectorizer
# =============================================================================

def test_tokenize_english():
    """测试英文分词。"""
    tokens = TfIdfVectorizer.tokenize("The quick brown fox jumps over the lazy dog")
    # 停用词 the, over 应被过滤
    assert "quick" in tokens
    assert "brown" in tokens
    assert "fox" in tokens
    assert "the" not in tokens
    assert "over" not in tokens


def test_tokenize_chinese():
    """测试中文分词 (单字)，"你" 是停用词会被过滤。"""
    tokens = TfIdfVectorizer.tokenize("你好世界")
    assert "世" in tokens
    assert "界" in tokens
    # "你" 在 CN_STOP_WORDS 中，会被过滤
    assert "你" not in tokens
    # "好" 也在 CN_STOP_WORDS 中
    assert "好" not in tokens


def test_tokenize_mixed():
    """测试混合分词。"""
    tokens = TfIdfVectorizer.tokenize("Python 编程 language")
    assert "python" in tokens
    assert "编" in tokens
    assert "程" in tokens
    assert "language" in tokens


def test_tokenize_empty():
    """测试空输入。"""
    assert TfIdfVectorizer.tokenize("") == []
    assert TfIdfVectorizer.tokenize(None) == []


def test_cosine_similarity():
    """测试余弦相似度。"""
    vec_a = {"python": 1.0, "code": 0.8, "test": 0.5}
    vec_b = {"python": 0.9, "code": 0.7, "test": 0.4}
    sim = TfIdfVectorizer.cosine_similarity(vec_a, vec_b)
    assert 0 < sim <= 1.0


def test_cosine_similarity_zero():
    """测试无共同键时相似度为 0。"""
    vec_a = {"a": 1.0}
    vec_b = {"b": 1.0}
    assert TfIdfVectorizer.cosine_similarity(vec_a, vec_b) == 0.0


def test_cosine_similarity_empty():
    """测试空向量相似度为 0。"""
    assert TfIdfVectorizer.cosine_similarity({}, {"a": 1.0}) == 0.0
    assert TfIdfVectorizer.cosine_similarity({"a": 1.0}, {}) == 0.0


def test_vectorize_and_serialize():
    """测试向量化和序列化。"""
    v = TfIdfVectorizer()
    v._idf_cache = {"python": 2.0, "code": 1.5, "test": 1.2}

    vec = v.vectorize("python code test")
    assert "python" in vec
    assert "code" in vec
    assert "test" in vec

    serialized = v.serialize(vec)
    assert isinstance(serialized, str)

    deserialized = v.deserialize(serialized)
    assert deserialized == vec


def test_deserialize_empty():
    """测试反序列化空值。"""
    v = TfIdfVectorizer()
    assert v.deserialize("") == {}
    assert v.deserialize(None) == {}
    assert v.deserialize("invalid") == {}


# =============================================================================
# 测试 10-13: 生命周期
# =============================================================================

def test_provider_name():
    """测试 provider 名称。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        assert p.name == "sqlite"


def test_is_available():
    """测试可用性检查。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        assert p.is_available() is True


def test_initialize_shutdown():
    """测试初始化与关闭。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        p.initialize(session_id="test_session")
        assert p._initialized is True
        assert p._conn is not None

        # 表已创建
        count = p._conn.execute(
            "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='memories'"
        ).fetchone()[0]
        assert count == 1

        p.shutdown()
        assert p._initialized is False
        assert p._conn is None


def test_initialize_creates_table():
    """测试初始化创建表结构。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        p.initialize(session_id="test")

        # 检查列
        cursor = p._conn.execute("PRAGMA table_info(memories)")
        columns = {row[1] for row in cursor.fetchall()}
        expected = {"id", "target", "content", "embedding", "timestamp", "session_id", "turn_info"}
        assert expected.issubset(columns)

        p.shutdown()


# =============================================================================
# 测试 14-16: sync_turn
# =============================================================================

def test_sync_turn():
    """测试同步对话轮次。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        p.initialize(session_id="s1")

        p.sync_turn("你好", "你好，有什么可以帮助你的？", session_id="s1")

        count = p._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        assert count == 2  # 用户 + 助手

        rows = p._conn.execute("SELECT target FROM memories ORDER BY id").fetchall()
        targets = [r[0] for r in rows]
        assert "user" in targets
        assert "assistant" in targets

        p.shutdown()


def test_sync_turn_embedding():
    """测试 sync_turn 写入嵌入向量。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        p.initialize(session_id="s1")

        p.sync_turn("测试记忆", "这是一条测试回复", session_id="s1")

        rows = p._conn.execute("SELECT embedding FROM memories LIMIT 1").fetchall()
        emb = rows[0][0]
        assert emb is not None
        parsed = json.loads(emb)
        assert isinstance(parsed, dict)

        p.shutdown()


def test_sync_turn_uninitialized():
    """测试未初始化时 sync_turn 不报错。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        # 不调用 initialize
        p.sync_turn("你好", "你好", session_id="s1")  # 应静默跳过，不报错


# =============================================================================
# 测试 17-19: prefetch
# =============================================================================

def test_prefetch_semantic():
    """测试语义检索 (TF-IDF)。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        p.initialize(session_id="s1")

        # 写入多条记忆
        p.sync_turn("Python 编程教程", "Python 是一门流行的编程语言", session_id="s1")
        p.sync_turn("Java 开发指南", "Java 是企业级应用的主流语言", session_id="s1")
        p.sync_turn("食谱：番茄炒蛋", "番茄炒蛋是一道家常菜", session_id="s1")

        # 重建索引
        p._rebuild_tfidf_index()

        # 检索
        result = p.prefetch("Python 编程语言", session_id="s1")
        assert "Python" in result or "编程" in result

        p.shutdown()


def test_prefetch_uninitialized():
    """测试未初始化时 prefetch 返回空。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        result = p.prefetch("查询", session_id="s1")
        assert result == ""


def test_prefetch_keyword_fallback():
    """测试关键词后备搜索。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        p.initialize(session_id="s1")

        # 写入记忆
        p.sync_turn("数据库设计模式", "ORM 是对象关系映射", session_id="s1")

        # 用特殊字符查询,触发关键词后备
        result = p.prefetch("数据库设计", session_id="s1")
        # 可能返回语义或关键词结果,只要不报错即可
        assert isinstance(result, str)

        p.shutdown()


# =============================================================================
# 测试 20-25: 工具接口
# =============================================================================

def test_get_tool_schemas():
    """测试获取工具 schema 列表。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        schemas = p.get_tool_schemas()
        assert len(schemas) == 3
        names = [s["name"] for s in schemas]
        assert "elution_memory_search" in names
        assert "elution_memory_add" in names
        assert "elution_memory_remove" in names


def test_tool_add():
    """测试添加工具。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        p.initialize(session_id="s1")

        result_str = p.handle_tool_call("elution_memory_add", {"content": "测试记忆条目", "target": "memory"})
        result = json.loads(result_str)
        assert result["success"] is True
        assert "id" in result

        count = p._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        assert count == 1

        p.shutdown()


def test_tool_add_empty():
    """测试添加空内容报错。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        p.initialize(session_id="s1")

        result_str = p.handle_tool_call("elution_memory_add", {"content": ""})
        result = json.loads(result_str)
        assert result["success"] is False
        assert "required" in result["error"]

        p.shutdown()


def test_tool_search():
    """测试搜索工具。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        p.initialize(session_id="s1")

        # 先添加一条
        p.handle_tool_call("elution_memory_add", {"content": "机器学习入门教程", "target": "memory"})

        result_str = p.handle_tool_call("elution_memory_search", {"query": "机器学习"})
        result = json.loads(result_str)
        assert result["success"] is True
        assert "results" in result

        p.shutdown()


def test_tool_remove_by_id():
    """测试按 ID 删除。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        p.initialize(session_id="s1")

        # 添加
        add_result = json.loads(p.handle_tool_call("elution_memory_add", {"content": "待删除条目"}))
        entry_id = add_result["id"]

        # 删除
        del_result = json.loads(p.handle_tool_call("elution_memory_remove", {"memory_id": entry_id}))
        assert del_result["success"] is True

        count = p._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        assert count == 0

        p.shutdown()


def test_tool_remove_by_keyword():
    """测试按关键词删除。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        p.initialize(session_id="s1")

        p.handle_tool_call("elution_memory_add", {"content": "重要项目笔记：API 设计"})
        p.handle_tool_call("elution_memory_add", {"content": "随机想法"})

        del_result = json.loads(p.handle_tool_call("elution_memory_remove", {"keyword": "API 设计"}))
        assert del_result["success"] is True

        count = p._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        assert count == 1

        p.shutdown()


def test_tool_unknown():
    """测试未知工具报错。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        p.initialize(session_id="s1")

        result_str = p.handle_tool_call("unknown_tool", {})
        result = json.loads(result_str)
        assert result["success"] is False
        assert "Unknown" in result["error"]

        p.shutdown()


# =============================================================================
# 测试 26-27: system_prompt_block
# =============================================================================

def test_system_prompt_block():
    """测试系统提示块。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        p.initialize(session_id="s1")

        # 空时
        block = p.system_prompt_block()
        assert block == ""

        # 有数据时
        p.handle_tool_call("elution_memory_add", {"content": "测试"})
        block = p.system_prompt_block()
        assert "SQLite Memory" in block
        assert "1 entries" in block

        p.shutdown()


def test_system_prompt_block_uninitialized():
    """测试未初始化时系统提示块为空。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        assert p.system_prompt_block() == ""


# =============================================================================
# 测试 28-29: 事件钩子
# =============================================================================

def test_on_session_switch():
    """测试会话切换。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        p.initialize(session_id="s1")
        assert p._session_id == "s1"

        p.on_session_switch("s2")
        assert p._session_id == "s2"

        p.shutdown()


def test_on_session_end():
    """测试会话结束提交。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)
        p.initialize(session_id="s1")

        p.sync_turn("问题", "回答", session_id="s1")

        messages = [{"role": "user", "content": "问题"}]
        p.on_session_end(messages)  # 不应报错

        # 数据仍可用
        count = p._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        assert count == 2

        p.shutdown()


# =============================================================================
# 测试 30: 完整流程集成
# =============================================================================

def test_full_workflow():
    """测试完整工作流: 初始化 → 写入 → 检索 → 关闭。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        p = SqliteMemoryProvider(db_path=db)

        # 1. 初始化
        p.initialize(session_id="demo")
        assert p._initialized

        # 2. 写入多轮对话
        p.sync_turn("什么是 AI 智能体？", "AI 智能体是具备感知、推理、行动能力的系统。", session_id="demo")
        p.sync_turn("智能体有哪些组件？", "核心组件包括记忆系统、工具系统、上下文管理。", session_id="demo")

        # 3. 重建索引
        p._rebuild_tfidf_index()

        # 4. 语义检索
        result = p.prefetch("智能体架构", session_id="demo")
        assert isinstance(result, str)

        # 5. 工具搜索
        search_result = json.loads(p.handle_tool_call("elution_memory_search", {"query": "组件"}))
        assert search_result["success"] is True

        # 6. 系统提示块
        block = p.system_prompt_block()
        assert "SQLite Memory" in block

        # 7. 关闭
        p.shutdown()
        assert p._initialized is False


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
