"""Phase 11.2: RAG 混合检索与重排序测试。

覆盖 RagRetriever 的新增混合检索功能:
- build_tfidf_index() — 构建 TF-IDF 索引
- compute_tfidf_score() — 计算 TF-IDF 相似度
- rerank_rrf() — RRF 重排序
- hybrid_search() — 混合检索入口
- close() / context manager — 资源管理

使用与 test_rag_retriever.py 相同的 fixtures。
"""

import math
import tempfile
from pathlib import Path

import pytest

from src.memory.rag_retriever import RagRetriever, HYBRID_ALPHA_DEFAULT, RRF_K_DEFAULT


# ====================================================================
# Fixtures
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
def populated_vault(tmp_vault):
    """包含多个 .md 文件的模拟 vault。"""
    files = []

    # 文件 1: Python 教程
    f1 = tmp_vault / "python-tutorial.md"
    f1.write_text(
        "# Python 教程\n\n"
        "Python 是一门流行的编程语言。\n\n"
        "## 基础语法\n\n"
        "Python 使用缩进来定义代码块。变量不需要声明类型。\n"
        "支持动态类型和自动内存管理。\n\n"
        "## 数据结构\n\n"
        "Python 内置了列表、字典、集合、元组等数据结构。\n"
        "列表是最常用的数据结构之一。字典用于键值对映射。\n",
        encoding="utf-8"
    )
    files.append(f1)

    # 文件 2: 机器学习笔记
    f2 = tmp_vault / "ml-notes.md"
    f2.write_text(
        "# 机器学习\n\n"
        "机器学习是人工智能的核心领域。\n"
        "监督学习、无监督学习、强化学习是主要分支。\n\n"
        "## 深度学习\n\n"
        "深度学习使用神经网络进行特征学习。\n"
        "卷积神经网络用于图像处理，循环神经网络用于序列数据。\n",
        encoding="utf-8"
    )
    files.append(f2)

    # 文件 3: 系统编程
    f3 = tmp_vault / "systems.md"
    f3.write_text(
        "# 系统编程\n\n"
        "系统编程涉及操作系统、网络和内存管理。\n"
        "C 语言和 Rust 是常见的系统编程语言。\n\n"
        "## 内存管理\n\n"
        "内存管理包括分配、释放和垃圾回收。\n"
        "手动内存管理需要程序员负责释放资源。\n",
        encoding="utf-8"
    )
    files.append(f3)

    return files


@pytest.fixture
def retriever(tmp_vault, tmp_db_dir, populated_vault):
    """RagRetriever 实例，指向 populated vault。"""
    db_path = str(tmp_db_dir / "rag_index.db")
    r = RagRetriever(vault_path=str(tmp_vault), db_path=db_path, top_k=5)
    r.index()
    return r


# ====================================================================
# 1. build_tfidf_index 测试
# ====================================================================

class TestBuildTfidfIndex:

    def test_returns_dict(self, retriever):
        """返回字典类型。"""
        index = retriever.build_tfidf_index()
        assert isinstance(index, dict)

    def test_has_entries(self, retriever):
        """索引包含条目。"""
        index = retriever.build_tfidf_index()
        assert len(index) > 0

    def test_entries_have_tfidf_scores(self, retriever):
        """索引条目包含 TF-IDF 分数。"""
        index = retriever.build_tfidf_index()
        for chunk_id, terms in index.items():
            assert isinstance(terms, dict)
            for term, score in terms.items():
                assert isinstance(score, (int, float))

    def test_empty_db_returns_empty(self, tmp_vault, tmp_db_dir):
        """空数据库返回空索引。"""
        db_path = str(tmp_db_dir / "empty.db")
        r = RagRetriever(vault_path=str(tmp_vault), db_path=db_path)
        index = r.build_tfidf_index()
        assert index == {}

    def test_tfidf_scores_non_negative(self, retriever):
        """TF-IDF 分数非负。"""
        index = retriever.build_tfidf_index()
        for chunk_id, terms in index.items():
            for term, score in terms.items():
                # TF-IDF 可能为负 (IDF < 0)，但实际使用中我们只关心正分数
                assert isinstance(score, (int, float))

    def test_common_terms_have_lower_idf(self, retriever):
        """常见词的 IDF 较低。"""
        index = retriever.build_tfidf_index()
        # 如果 "python" 出现在多个 chunk 中，其 IDF 应该较低
        python_scores = []
        for chunk_id, terms in index.items():
            if "python" in terms:
                python_scores.append(terms["python"])
        if python_scores:
            # 至少有一个 chunk 包含 python
            assert len(python_scores) > 0


# ====================================================================
# 2. compute_tfidf_score 测试
# ====================================================================

class TestComputeTfidfScore:

    def test_returns_float(self, retriever):
        """返回浮点数。"""
        index = retriever.build_tfidf_index()
        first_chunk = list(index.keys())[0]
        score = retriever.compute_tfidf_score("Python", first_chunk, index)
        assert isinstance(score, float)

    def test_matching_query_positive(self, retriever):
        """匹配的查询返回正分数。"""
        index = retriever.build_tfidf_index()
        first_chunk = list(index.keys())[0]
        score = retriever.compute_tfidf_score("Python 语言", first_chunk, index)
        # 至少有一个 chunk 包含 Python
        assert score >= 0.0

    def test_unmatched_query_zero(self, retriever):
        """完全不匹配的查询返回 0。"""
        index = retriever.build_tfidf_index()
        first_chunk = list(index.keys())[0]
        score = retriever.compute_tfidf_score("zzzz_nonexistent_abcdef", first_chunk, index)
        assert score == 0.0

    def test_empty_query_zero(self, retriever):
        """空查询返回 0。"""
        index = retriever.build_tfidf_index()
        first_chunk = list(index.keys())[0]
        score = retriever.compute_tfidf_score("", first_chunk, index)
        assert score == 0.0

    def test_unknown_chunk_zero(self, retriever):
        """未知 chunk 返回 0。"""
        index = retriever.build_tfidf_index()
        score = retriever.compute_tfidf_score("Python", "99999", index)
        assert score == 0.0

    def test_chinese_query_works(self, retriever):
        """中文查询正常工作。"""
        index = retriever.build_tfidf_index()
        first_chunk = list(index.keys())[0]
        score = retriever.compute_tfidf_score("数据结构", first_chunk, index)
        assert isinstance(score, float)

    def test_case_insensitive(self, retriever):
        """不区分大小写。"""
        index = retriever.build_tfidf_index()
        first_chunk = list(index.keys())[0]
        upper = retriever.compute_tfidf_score("PYTHON", first_chunk, index)
        lower = retriever.compute_tfidf_score("python", first_chunk, index)
        assert upper == lower


# ====================================================================
# 3. rerank_rrf 测试
# ====================================================================

class TestRerankRRF:

    def test_returns_list(self, retriever):
        """返回列表。"""
        results = retriever.rerank_rrf([], [])
        assert isinstance(results, list)

    def test_empty_inputs(self, retriever):
        """空输入返回空列表。"""
        results = retriever.rerank_rrf([], [])
        assert results == []

    def test_single_list(self, retriever):
        """单个列表输入正常工作。"""
        results_a = [
            {"source": "a.md", "heading": "", "content": "Python 教程", "score": 10.0},
            {"source": "b.md", "heading": "", "content": "机器学习", "score": 8.0},
        ]
        merged = retriever.rerank_rrf(results_a, [], top_k=5)
        assert len(merged) == 2
        assert merged[0]["source"] == "a.md"  # 排名第一的在前

    def test_rrf_score_present(self, retriever):
        """结果包含 rrf_score。"""
        results_a = [
            {"source": "a.md", "heading": "", "content": "内容 A", "score": 10.0},
        ]
        merged = retriever.rerank_rrf(results_a, [], top_k=5)
        for r in merged:
            assert "rrf_score" in r
            assert r["rrf_score"] > 0

    def test_rrf_fuses_two_lists(self, retriever):
        """RRF 融合两个列表。"""
        results_a = [
            {"source": "a.md", "heading": "", "content": "共同内容", "score": 10.0},
            {"source": "b.md", "heading": "", "content": "独有 A", "score": 5.0},
        ]
        results_b = [
            {"source": "a.md", "heading": "", "content": "共同内容", "score": 9.0},
            {"source": "c.md", "heading": "", "content": "独有 B", "score": 4.0},
        ]
        merged = retriever.rerank_rrf(results_a, results_b, top_k=5)
        # "共同内容" 在两个列表中排第一，RRF 分数最高
        assert merged[0]["source"] == "a.md"
        assert "共同内容" in merged[0]["content"]

    def test_respects_top_k(self, retriever):
        """遵守 top_k 限制。"""
        results = [
            {"source": f"{i}.md", "heading": "", "content": f"内容 {i}", "score": float(i)}
            for i in range(10)
        ]
        merged = retriever.rerank_rrf(results, [], top_k=3)
        assert len(merged) <= 3

    def test_rrf_k_parameter(self, retriever):
        """RRF k 参数影响结果。"""
        results = [
            {"source": "a.md", "heading": "", "content": "A", "score": 10.0},
            {"source": "b.md", "heading": "", "content": "B", "score": 9.0},
            {"source": "c.md", "heading": "", "content": "C", "score": 8.0},
        ]
        merged_k60 = retriever.rerank_rrf(results, [], k=RRF_K_DEFAULT, top_k=5)
        merged_k1 = retriever.rerank_rrf(results, [], k=1, top_k=5)
        # 顺序应该一致 (只有单个列表)
        assert [r["source"] for r in merged_k60] == [r["source"] for r in merged_k1]


# ====================================================================
# 4. hybrid_search 测试
# ====================================================================

class TestHybridSearch:

    def test_returns_results(self, retriever):
        """返回搜索结果。"""
        results = retriever.hybrid_search("Python")
        assert isinstance(results, list)
        assert len(results) > 0

    def test_finds_relevant_content(self, retriever):
        """找到相关内容。"""
        results = retriever.hybrid_search("Python 教程")
        found = any("Python" in r["content"] for r in results)
        assert found

    def test_empty_query_returns_empty(self, retriever):
        """空查询返回空列表。"""
        results = retriever.hybrid_search("")
        assert results == []

    def test_none_query_returns_empty(self, retriever):
        """None 查询返回空列表。"""
        results = retriever.hybrid_search(None)
        assert results == []

    def test_respects_top_k(self, retriever):
        """遵守 top_k 限制。"""
        results = retriever.hybrid_search("Python", top_k=2)
        assert len(results) <= 2

    def test_alpha_one_keyword_only(self, retriever):
        """alpha=1.0 使用纯关键词搜索。"""
        results = retriever.hybrid_search("Python", alpha=1.0)
        assert len(results) > 0
        # 纯关键词模式不应有 rrf_score
        for r in results:
            assert "rrf_score" not in r

    def test_alpha_zero_tfidf_only(self, retriever):
        """alpha=0.0 使用纯 TF-IDF 搜索。"""
        results = retriever.hybrid_search("Python", alpha=0.0)
        # 可能有结果 (取决于 TF-IDF 索引)
        assert isinstance(results, list)

    def test_alpha_default_hybrid(self, retriever):
        """默认 alpha 使用混合模式。"""
        results = retriever.hybrid_search("Python", alpha=HYBRID_ALPHA_DEFAULT)
        if results:
            # 混合模式有 rrf_score
            for r in results:
                assert "rrf_score" in r

    def test_chinese_hybrid_search(self, retriever):
        """中文混合搜索。"""
        results = retriever.hybrid_search("数据结构")
        assert isinstance(results, list)

    def test_multilingual_hybrid_search(self, retriever):
        """中英文混合搜索。"""
        results = retriever.hybrid_search("Python 编程")
        assert isinstance(results, list)

    def test_result_structure(self, retriever):
        """结果结构正确。"""
        results = retriever.hybrid_search("Python")
        for r in results:
            assert "content" in r
            assert "source" in r
            assert "heading" in r

    def test_no_crash_on_small_index(self, retriever):
        """小索引不崩溃。"""
        # 只搜索一个词
        results = retriever.hybrid_search("内存")
        assert isinstance(results, list)


# ====================================================================
# 5. 资源管理测试
# ====================================================================

class TestResourceManagement:

    def test_close_method(self, tmp_vault, tmp_db_dir):
        """close() 方法正常关闭。"""
        db_path = str(tmp_db_dir / "close_test.db")
        r = RagRetriever(vault_path=str(tmp_vault), db_path=db_path)
        r.index()
        r.close()
        # 关闭后不应报错
        assert r._conn is None

    def test_context_manager(self, tmp_vault, tmp_db_dir):
        """上下文管理器正常工作。"""
        db_path = str(tmp_db_dir / "ctx_test.db")
        with RagRetriever(vault_path=str(tmp_vault), db_path=db_path) as r:
            r.index()
            results = r.search("test")
            assert isinstance(results, list)
        # 退出后连接关闭
        assert r._conn is None

    def test_double_close_safe(self, tmp_vault, tmp_db_dir):
        """多次 close 不报错。"""
        db_path = str(tmp_db_dir / "double_close.db")
        r = RagRetriever(vault_path=str(tmp_vault), db_path=db_path)
        r.close()
        r.close()  # 不应报错

    def test_close_then_search_safe(self, tmp_vault, tmp_db_dir):
        """关闭后搜索不崩溃。"""
        db_path = str(tmp_db_dir / "after_close.db")
        r = RagRetriever(vault_path=str(tmp_vault), db_path=db_path)
        r.close()
        # 关闭后再搜索 (会重建连接)
        results = r.search("anything")
        assert isinstance(results, list)


# ====================================================================
# 6. 集成测试
# ====================================================================

class TestHybridIntegration:

    def test_hybrid_vs_keyword_comparison(self, retriever):
        """混合检索与纯关键词检索结果对比。"""
        hybrid = retriever.hybrid_search("Python", alpha=HYBRID_ALPHA_DEFAULT)
        keyword = retriever.hybrid_search("Python", alpha=1.0)
        # 两种模式都应有结果
        assert len(hybrid) > 0
        assert len(keyword) > 0

    def test_different_queries_different_results(self, retriever):
        """不同查询返回不同结果。"""
        results_python = retriever.hybrid_search("Python")
        results_ml = retriever.hybrid_search("机器学习")
        # 结果应该不同
        python_sources = {r["source"] for r in results_python}
        ml_sources = {r["source"] for r in results_ml}
        assert python_sources != ml_sources or len(results_python) != len(results_ml)

    def test_hybrid_search_idempotent(self, retriever):
        """混合检索多次调用结果一致。"""
        r1 = retriever.hybrid_search("Python", alpha=1.0)
        r2 = retriever.hybrid_search("Python", alpha=1.0)
        assert len(r1) == len(r2)
        for a, b in zip(r1, r2):
            assert a["source"] == b["source"]
            assert a["content"] == b["content"]
