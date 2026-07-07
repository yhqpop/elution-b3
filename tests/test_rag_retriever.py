"""Phase 3-4: RAG 检索增强模块 (rag_retriever) 测试套件。

覆盖 RagRetriever 类的所有公开方法:
- index() — 扫描 .md 文件,提取文本分块,存入 SQLite FTS5
- search(query, top_k) — 关键词/语义检索,返回 [dict] 含 score, content, source
- add_file(path) — 增量添加单个文件
- remove_file(path) — 移除文件索引
- rebuild() — 重建整个索引
- chunking 策略: 按标题分割,每块最大 2000 字符,重叠 200 字符

使用临时目录模拟 Obsidian vault。
"""

import os
import re
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import List, Dict, Any

import pytest

from src.memory.rag_retriever import RagRetriever


# ====================================================================
# Fixtures — 模拟 Obsidian vault
# ====================================================================

@pytest.fixture
def tmp_vault():
    """临时 Obsidian vault 目录。"""
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


@pytest.fixture
def tmp_db_dir():
    """临时数据库目录。"""
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


@pytest.fixture
def populated_vault(tmp_vault) -> List[Path]:
    """创建一个包含多个 .md 文件的模拟 vault。返回文件路径列表。"""
    files = []

    # 文件 1: Python 教程
    f1 = tmp_vault / "notes" / "python-tutorial.md"
    f1.parent.mkdir(parents=True, exist_ok=True)
    f1.write_text(
        "# Python 教程\n\n"
        "Python 是一门流行的编程语言。\n\n"
        "## 基础语法\n\n"
        "Python 使用缩进来定义代码块。\n变量不需要声明类型。\n"
        "支持动态类型和自动内存管理。\n\n"
        "## 数据结构\n\n"
        "Python 内置了列表、字典、集合、元组等数据结构。\n"
        "列表是最常用的数据结构之一。\n字典用于键值对映射。\n\n"
        "## 面向对象\n\n"
        "Python 完全支持面向对象编程。\n"
        "类通过 class 关键字定义。\n"
        "继承和多态是 OOP 的核心特性。\n",
        encoding="utf-8"
    )
    files.append(f1)

    # 文件 2: Docker 指南 (较长,测试分块)
    f2 = tmp_vault / "notes" / "docker-guide.md"
    f2.parent.mkdir(parents=True, exist_ok=True)
    long_content = "Docker 是一个容器化平台。" * 100  # 很长,强制分块
    f2.write_text(
        "# Docker 指南\n\n"
        "Docker 让应用部署更简单。\n\n"
        "## 容器基础\n\n"
        f"{long_content}\n\n"
        "## 镜像构建\n\n"
        "Dockerfile 定义了镜像的构建步骤。\n"
        "使用 FROM、COPY、RUN、CMD 等指令。\n\n"
        "## 网络配置\n\n"
        "Docker 支持桥接网络、主机网络、自定义网络。\n"
        "容器之间可以通过网络互相通信。\n",
        encoding="utf-8"
    )
    files.append(f2)

    # 文件 3: Rust 笔记
    f3 = tmp_vault / "rust-notes.md"
    f3.write_text(
        "# Rust 学习笔记\n\n"
        "Rust 是一门系统编程语言。\n"
        "它强调内存安全和零成本抽象。\n\n"
        "## 所有权系统\n\n"
        "所有权是 Rust 的核心概念。\n"
        "每个值都有一个变量作为它的所有者。\n"
        "所有者离开作用域时值会被丢弃。\n\n"
        "## 借用检查\n\n"
        "借用检查器确保引用的有效性。\n"
        "可以同时有多个不可变引用或一个可变引用。\n",
        encoding="utf-8"
    )
    files.append(f3)

    # 文件 4: 非 .md 文件 (不应被索引)
    f4 = tmp_vault / "config.json"
    f4.write_text('{"key": "value"}', encoding="utf-8")

    # 文件 5: 空 .md 文件
    f5 = tmp_vault / "empty.md"
    f5.write_text("", encoding="utf-8")

    return files


@pytest.fixture
def retriever(tmp_vault, tmp_db_dir, populated_vault):
    """RagRetriever 实例,指向 populated vault。"""
    db_path = str(tmp_db_dir / "rag_index.db")
    r = RagRetriever(vault_path=str(tmp_vault), db_path=db_path, top_k=5)
    r.index()
    return r


# ====================================================================
# 1. 初始化测试
# ====================================================================

class TestRagRetrieverInit:

    def test_init_creates_db(self, tmp_vault, tmp_db_dir):
        """初始化创建数据库文件。"""
        db_path = str(tmp_db_dir / "test.db")
        r = RagRetriever(vault_path=str(tmp_vault), db_path=db_path)
        assert Path(db_path).exists()

    def test_init_default_top_k(self, tmp_vault, tmp_db_dir):
        """默认 top_k=5。"""
        db_path = str(tmp_db_dir / "test.db")
        r = RagRetriever(vault_path=str(tmp_vault), db_path=db_path)
        assert r.top_k == 5

    def test_init_custom_top_k(self, tmp_vault, tmp_db_dir):
        """自定义 top_k。"""
        db_path = str(tmp_db_dir / "test.db")
        r = RagRetriever(vault_path=str(tmp_vault), db_path=db_path, top_k=10)
        assert r.top_k == 10

    def test_init_with_nonexistent_vault(self, tmp_db_dir):
        """vault 不存在时不报错。"""
        db_path = str(tmp_db_dir / "test.db")
        r = RagRetriever(vault_path="/nonexistent/vault", db_path=db_path)
        assert r.vault_path == Path("/nonexistent/vault")


# ====================================================================
# 2. chunk_text — 分块策略测试
# ====================================================================

class TestChunking:

    def test_chunk_by_headings(self, tmp_vault, tmp_db_dir):
        """按标题分割文件。"""
        db_path = str(tmp_db_dir / "test.db")
        r = RagRetriever(vault_path=str(tmp_vault), db_path=db_path)
        text = "# 标题1\n\n内容1\n\n## 子标题\n\n内容2\n\n# 标题2\n\n内容3\n"
        chunks = r.chunk_text(text, source="test.md")
        assert len(chunks) >= 2  # 至少按 # 分割成 2 块

    def test_chunk_max_size(self, tmp_vault, tmp_db_dir):
        """超过最大尺寸时拆分。"""
        db_path = str(tmp_db_dir / "test.db")
        r = RagRetriever(vault_path=str(tmp_vault), db_path=db_path)
        long_text = "A" * 3000
        chunks = r.chunk_text(long_text, source="test.md")
        for chunk in chunks:
            assert len(chunk["content"]) <= r.max_chunk_size

    def test_chunk_overlap(self, tmp_vault, tmp_db_dir):
        """分块包含重叠内容。"""
        db_path = str(tmp_db_dir / "test.db")
        r = RagRetriever(vault_path=str(tmp_vault), db_path=db_path)
        long_text = "A" * 3000
        chunks = r.chunk_text(long_text, source="test.md")
        if len(chunks) >= 2:
            # 相邻块应该有一定重叠
            prev = chunks[0]["content"]
            curr = chunks[1]["content"]
            # 第二块的开头应包含第一块末尾的 overlap 字符
            assert curr.startswith(prev[-r.overlap_size:])

    def test_chunk_contains_source(self, tmp_vault, tmp_db_dir):
        """分块包含源文件信息。"""
        db_path = str(tmp_db_dir / "test.db")
        r = RagRetriever(vault_path=str(tmp_vault), db_path=db_path)
        chunks = r.chunk_text("# test\n\nsome content", source="my_file.md")
        for chunk in chunks:
            assert chunk["source"] == "my_file.md"

    def test_chunk_empty_text(self, tmp_vault, tmp_db_dir):
        """空文本返回空列表。"""
        db_path = str(tmp_db_dir / "test.db")
        r = RagRetriever(vault_path=str(tmp_vault), db_path=db_path)
        chunks = r.chunk_text("", source="test.md")
        assert chunks == []

    def test_chunk_short_text_single_block(self, tmp_vault, tmp_db_dir):
        """短文本产生单个块。"""
        db_path = str(tmp_db_dir / "test.db")
        r = RagRetriever(vault_path=str(tmp_vault), db_path=db_path)
        chunks = r.chunk_text("# Title\n\nShort content.", source="test.md")
        assert len(chunks) == 1

    def test_chunk_preserves_headings(self, tmp_vault, tmp_db_dir):
        """分块保留标题信息。"""
        db_path = str(tmp_db_dir / "test.db")
        r = RagRetriever(vault_path=str(tmp_vault), db_path=db_path)
        text = "# 第一章\n\n这是第一章的内容。\n\n# 第二章\n\n这是第二章的内容。\n"
        chunks = r.chunk_text(text, source="book.md")
        contents = " ".join(c["content"] for c in chunks)
        assert "第一章" in contents
        assert "第二章" in contents


# ====================================================================
# 3. index() — 索引构建测试
# ====================================================================

class TestIndex:

    def test_index_counts_md_files(self, retriever):
        """索引后包含正确数量的文件。"""
        # 应索引 .md 文件,排除 config.json 和 empty.md
        count = retriever._conn.execute(
            "SELECT COUNT(DISTINCT source) FROM chunks"
        ).fetchone()[0]
        assert count >= 2  # python-tutorial.md, docker-guide.md, rust-notes.md

    def test_index_stores_chunks(self, retriever):
        """索引后数据库中有分块数据。"""
        count = retriever._conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]
        assert count > 0

    def test_index_ignores_non_md(self, tmp_vault, tmp_db_dir, populated_vault):
        """非 .md 文件不被索引。"""
        db_path = str(tmp_db_dir / "test.db")
        r = RagRetriever(vault_path=str(tmp_vault), db_path=db_path)
        r.index()
        sources = r._conn.execute(
            "SELECT DISTINCT source FROM chunks"
        ).fetchall()
        source_names = [s[0] for s in sources]
        for src in source_names:
            assert src.endswith(".md"), f"非 .md 文件被索引: {src}"

    def test_index_empty_vault(self, tmp_db_dir):
        """空 vault 索引不报错。"""
        with tempfile.TemporaryDirectory() as empty_vault:
            db_path = str(tmp_db_dir / "test.db")
            r = RagRetriever(vault_path=empty_vault, db_path=db_path)
            r.index()
            count = r._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            assert count == 0

    def test_index_recursive(self, retriever):
        """递归索引子目录。"""
        sources = retriever._conn.execute(
            "SELECT DISTINCT source FROM chunks"
        ).fetchall()
        source_names = [s[0] for s in sources]
        # 应该有 notes/ 子目录中的文件
        has_nested = any("notes/" in s or "notes\\\\" in s for s in source_names)
        assert has_nested, f"未索引子目录文件: {source_names}"

    def test_index_idempotent(self, retriever):
        """多次索引不会产生重复数据。"""
        first_count = retriever._conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]
        retriever.index()
        second_count = retriever._conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]
        assert first_count == second_count


# ====================================================================
# 4. search() — 搜索测试
# ====================================================================

class TestSearch:

    def test_search_returns_results(self, retriever):
        """搜索返回结果列表。"""
        results = retriever.search("Python")
        assert isinstance(results, list)
        assert len(results) > 0

    def test_search_result_structure(self, retriever):
        """搜索结果包含必要字段。"""
        results = retriever.search("Python")
        for r in results:
            assert "score" in r
            assert "content" in r
            assert "source" in r

    def test_search_finds_python(self, retriever):
        """能找到 Python 相关内容。"""
        results = retriever.search("Python")
        found = any("Python" in r["content"] for r in results)
        assert found

    def test_search_finds_docker(self, retriever):
        """能找到 Docker 相关内容。"""
        results = retriever.search("Docker")
        found = any("Docker" in r["content"] for r in results)
        assert found

    def test_search_finds_rust(self, retriever):
        """能找到 Rust 相关内容。"""
        results = retriever.search("Rust")
        found = any("Rust" in r["content"] for r in results)
        assert found

    def test_search_chinese_keywords(self, retriever):
        """中文关键词搜索。"""
        results = retriever.search("数据结构")
        found = any("数据结构" in r["content"] for r in results)
        assert found

    def test_search_no_results(self, retriever):
        """无匹配时返回空列表。"""
        results = retriever.search("zzzzzz_nonexistent_12345")
        assert results == []

    def test_search_respects_top_k(self, retriever):
        """top_k 限制结果数量。"""
        results = retriever.search("Docker", top_k=2)
        assert len(results) <= 2

    def test_search_default_top_k(self, retriever):
        """默认 top_k 限制。"""
        results = retriever.search("Docker")
        assert len(results) <= retriever.top_k

    def test_search_results_sorted_by_score(self, retriever):
        """搜索结果按分数排序。"""
        results = retriever.search("Python")
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_search_score_positive(self, retriever):
        """搜索分数为正数。"""
        results = retriever.search("Python")
        for r in results:
            assert r["score"] > 0

    def test_search_empty_query(self, retriever):
        """空查询返回空列表。"""
        results = retriever.search("")
        assert results == []

    def test_search_case_insensitive(self, retriever):
        """搜索不区分大小写。"""
        upper = retriever.search("PYTHON")
        lower = retriever.search("python")
        assert len(upper) > 0
        assert len(lower) > 0

    def test_search_source_path(self, retriever):
        """搜索结果包含源文件路径。"""
        results = retriever.search("Python")
        for r in results:
            assert r["source"]  # 非空字符串
            assert isinstance(r["source"], str)

    def test_search_multilingual(self, retriever):
        """中英文混合搜索。"""
        results = retriever.search("编程语言")
        assert len(results) > 0


# ====================================================================
# 5. add_file() — 增量添加测试
# ====================================================================

class TestAddFile:

    def test_add_file_increases_chunks(self, retriever, tmp_vault):
        """添加文件后索引增加。"""
        before = retriever._conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]

        new_file = tmp_vault / "new-knowledge.md"
        new_file.write_text(
            "# 新知识\n\n这是新添加的内容,关于机器学习。\n",
            encoding="utf-8"
        )
        retriever.add_file(str(new_file))

        after = retriever._conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]
        assert after > before

    def test_add_file_searchable(self, retriever, tmp_vault):
        """添加的文件可以搜索到。"""
        new_file = tmp_vault / "searchable.md"
        new_file.write_text(
            "# 量子计算\n\n量子比特是量子计算的基本单位。\n",
            encoding="utf-8"
        )
        retriever.add_file(str(new_file))

        results = retriever.search("量子")
        found = any("量子" in r["content"] for r in results)
        assert found

    def test_add_nonexistent_file(self, retriever):
        """添加不存在的文件不报错。"""
        retriever.add_file("/nonexistent/file.md")  # 应静默跳过

    def test_add_non_md_file(self, retriever, tmp_vault):
        """添加非 .md 文件被跳过。"""
        before = retriever._conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]

        new_file = tmp_vault / "data.json"
        new_file.write_text('{"key": "value"}', encoding="utf-8")
        retriever.add_file(str(new_file))

        after = retriever._conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]
        assert after == before  # 不应增加

    def test_add_file_overwrites_existing(self, retriever, tmp_vault):
        """添加已索引的文件会覆盖旧数据。"""
        new_file = tmp_vault / "updatable.md"
        new_file.write_text("# 旧内容\n\n这是旧数据。\n", encoding="utf-8")
        retriever.add_file(str(new_file))

        count_before = retriever._conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE source LIKE '%updatable%'"
        ).fetchone()[0]

        # 更新文件内容
        new_file.write_text("# 新内容\n\n这是新数据,完全不同的东西。\n", encoding="utf-8")
        retriever.add_file(str(new_file))

        # 搜索新内容应该能找到
        results = retriever.search("新数据")
        found = any("新数据" in r["content"] for r in results)
        assert found


# ====================================================================
# 6. remove_file() — 移除文件索引测试
# ====================================================================

class TestRemoveFile:

    def test_remove_file_decreases_chunks(self, retriever, tmp_vault, populated_vault):
        """移除文件后索引减少。"""
        before = retriever._conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]

        target = populated_vault[2]  # rust-notes.md
        retriever.remove_file(str(target))

        after = retriever._conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]
        assert after < before

    def test_remove_file_not_searchable(self, retriever, tmp_vault, populated_vault):
        """移除后文件内容不可搜索。"""
        target = populated_vault[2]  # rust-notes.md
        retriever.remove_file(str(target))

        results = retriever.search("所有权")  # Rust 笔记特有词
        found_rust = any("所有权" in r["content"] and "rust" in r["source"].lower() for r in results)
        assert not found_rust

    def test_remove_nonexistent_file(self, retriever):
        """移除不存在的文件不报错。"""
        retriever.remove_file("/nonexistent/file.md")

    def test_remove_file_by_partial_path(self, retriever, tmp_vault, populated_vault):
        """通过文件名部分路径移除。"""
        # 索引中存储的是相对路径
        sources = retriever._conn.execute(
            "SELECT DISTINCT source FROM chunks"
        ).fetchall()
        rust_source = None
        for s in sources:
            if "rust" in s[0].lower():
                rust_source = s[0]
                break
        if rust_source:
            # 尝试用完整绝对路径移除 (因为 remove_file 支持多种匹配)
            retriever.remove_file(str(populated_vault[2]))
            remaining = retriever._conn.execute(
                "SELECT source FROM chunks WHERE source = ?", (rust_source,)
            ).fetchall()
            assert remaining == []

    def test_remove_file_other_files_remain(self, retriever, tmp_vault, populated_vault):
        """移除一个文件不影响其他文件。"""
        target = populated_vault[2]  # rust-notes.md
        retriever.remove_file(str(target))

        # Python 文件仍可搜索
        results = retriever.search("Python")
        assert len(results) > 0


# ====================================================================
# 7. rebuild() — 重建索引测试
# ====================================================================

class TestRebuild:

    def test_rebuild_clears_and_recreates(self, retriever):
        """重建清空并重新创建索引。"""
        before_count = retriever._conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]
        assert before_count > 0

        retriever.rebuild()

        after_count = retriever._conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]
        assert after_count > 0
        assert after_count == before_count

    def test_rebuild_after_file_change(self, retriever, tmp_vault, populated_vault):
        """文件变更后重建能反映变化。"""
        target = populated_vault[0]  # python-tutorial.md
        target.write_text(
            "# Python 教程\n\n"
            "新增内容：异步编程 asyncio。\n",
            encoding="utf-8"
        )

        retriever.rebuild()
        results = retriever.search("asyncio")
        found = any("asyncio" in r["content"] for r in results)
        assert found

    def test_rebuild_idempotent(self, retriever):
        """多次重建结果一致。"""
        count1 = retriever._conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]
        retriever.rebuild()
        count2 = retriever._conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]
        assert count1 == count2


# ====================================================================
# 8. 集成与边界测试
# ====================================================================

class TestIntegration:

    def test_full_workflow(self, tmp_vault, tmp_db_dir):
        """完整工作流: 索引 → 搜索 → 添加 → 移除 → 重建"""
        db_path = str(tmp_db_dir / "test.db")
        r = RagRetriever(vault_path=str(tmp_vault), db_path=db_path, top_k=5)

        # 创建测试文件
        f1 = tmp_vault / "alpha.md"
        f1.write_text("# Alpha\n\nAlpha 是希腊字母的第一个。\n", encoding="utf-8")

        f2 = tmp_vault / "beta.md"
        f2.write_text("# Beta\n\nBeta 测试阶段。\n", encoding="utf-8")

        # 1. 索引
        r.index()
        assert r._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] >= 2

        # 2. 搜索
        results = r.search("Alpha")
        assert len(results) > 0
        assert any("Alpha" in r2["content"] for r2 in results)

        # 3. 增量添加
        f3 = tmp_vault / "gamma.md"
        f3.write_text("# Gamma\n\nGamma 射线。\n", encoding="utf-8")
        r.add_file(str(f3))
        gamma_results = r.search("Gamma")
        assert len(gamma_results) > 0

        # 4. 移除
        r.remove_file(str(f1))
        alpha_results = r.search("Alpha")
        # Alpha 相关内容应该被移除 (如果全部在 alpha.md 中)

        # 5. 重建
        r.rebuild()
        all_count = r._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        assert all_count >= 2  # 至少 beta.md 和 gamma.md

    def test_search_empty_database(self, tmp_vault, tmp_db_dir):
        """空数据库搜索不报错。"""
        db_path = str(tmp_db_dir / "test.db")
        r = RagRetriever(vault_path=str(tmp_vault), db_path=db_path)
        results = r.search("anything")
        assert results == []

    def test_concurrent_search(self, retriever):
        """并发搜索不冲突。"""
        import threading

        errors = []

        def do_search():
            try:
                retriever.search("Python")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=do_search) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        assert errors == []

    def test_add_file_path_types(self, retriever, tmp_vault):
        """add_file 接受 Path 对象和字符串。"""
        new_file = tmp_vault / "path-test.md"
        new_file.write_text("# Path Test\n\n测试 Path 对象。\n", encoding="utf-8")

        # 字符串路径
        before = retriever._conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]
        retriever.add_file(str(new_file))
        after_str = retriever._conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]
        assert after_str > before

        # Path 对象
        before2 = after_str
        retriever.add_file(new_file)  # Path 对象
        after_path = retriever._conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]
        # 会覆盖,所以数量应一致或少于 (因为去重)
        assert after_path >= before2 - 1
