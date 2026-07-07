"""Elution RAG Retriever — Obsidian Vault 检索增强模块。

逆向分析来源: 标准 RAG pipeline 模式

核心设计:
1. 索引 Obsidian vault: 递归扫描 .md 文件,提取文本并按标题分块
2. SQLite FTS5 全文索引: 支持高效关键词检索
3. 增量更新: add_file / remove_file 无需全量重建
4. 分块策略: 按 Markdown 标题分割,每块最大 2000 字符,重叠 200 字符

用法:
    retriever = RagRetriever(vault_path="~/.obsidian/vault", db_path="~/.elution/rag.db")
    retriever.index()
    results = retriever.search("Python 装饰器")
    for r in results:
        print(f"[{r['score']:.3f}] {r['source']}: {r['content'][:100]}...")
"""

from __future__ import annotations

import logging
import math
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)

# 混合检索参数
HYBRID_ALPHA_DEFAULT = 0.5  # 关键词权重 vs TF-IDF 权重
RRF_K_DEFAULT = 60          # RRF 常数

# SQLite 表结构 — RAG 分块索引
CHUNKS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    source      TEXT    NOT NULL,     -- 源文件相对路径
    heading     TEXT    NOT NULL DEFAULT '', -- 所属标题
    content     TEXT    NOT NULL,     -- 分块内容
    file_mtime  REAL    NOT NULL DEFAULT 0 -- 文件修改时间 (用于增量检测)
)
"""

CHUNKS_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source);
CREATE INDEX IF NOT EXISTS idx_chunks_heading ON chunks(heading);
"""

# 文件元数据表 — 跟踪 vault 文件变更
FILES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS vault_files (
    source      TEXT PRIMARY KEY,
    mtime       REAL    NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0
)
"""


class RagRetriever:
    """RAG 检索器 — 索引 Obsidian vault 并支持检索。

    Args:
        vault_path: Obsidian vault 根目录
        db_path: SQLite 索引数据库路径
        top_k: 搜索默认返回结果数
        max_chunk_size: 分块最大字符数
        overlap_size: 分块重叠字符数
    """

    def __init__(
        self,
        vault_path: str | Path,
        db_path: Optional[str | Path] = None,
        top_k: int = 5,
        max_chunk_size: int = 2000,
        overlap_size: int = 200,
    ):
        self.vault_path = Path(vault_path)
        self.top_k = top_k
        self.max_chunk_size = max_chunk_size
        self.overlap_size = overlap_size

        db_path = db_path or str(self.vault_path / ".rag_index.db")
        self._db_path = str(Path(db_path).expanduser())
        # 确保数据库目录存在
        db_dir = Path(self._db_path).parent
        db_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._ensure_connection()

    # ------------------------------------------------------------------
    # 数据库管理
    # ------------------------------------------------------------------

    def _ensure_connection(self) -> sqlite3.Connection:
        """确保数据库连接已建立并建表。"""
        if self._conn is not None:
            return self._conn
        with self._lock:
            if self._conn is not None:
                return self._conn
            self._conn = sqlite3.connect(self._db_path, timeout=30, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(CHUNKS_TABLE_SQL)
            self._conn.executescript(CHUNKS_INDEX_SQL)
            self._conn.executescript(FILES_TABLE_SQL)
            self._conn.commit()
            logger.info("RagRetriever DB initialized at %s", self._db_path)
            return self._conn

    def _close(self):
        """关闭数据库连接。"""
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception as e:
                logger.warning("Error closing RAG DB: %s", e)
            finally:
                self._conn = None

    # ------------------------------------------------------------------
    # 分块策略
    # ------------------------------------------------------------------

    def chunk_text(self, text: str, source: str) -> List[Dict[str, str]]:
        """
        将 Markdown 文本按标题分割并分块。

        策略:
        1. 按 Markdown 标题 (#, ##, ###) 分割
        2. 每块最大 max_chunk_size 字符
        3. 相邻块重叠 overlap_size 字符

        Args:
            text: Markdown 文本
            source: 源文件路径

        Returns:
            分块列表,每块包含 {'heading': str, 'content': str, 'source': str}
        """
        if not text or not text.strip():
            return []

        # 按标题分割
        sections = self._split_by_headings(text)

        chunks: List[Dict[str, str]] = []
        for heading, body in sections:
            # 如果 body 很短,直接作为一块
            if len(body) <= self.max_chunk_size:
                chunks.append({
                    "heading": heading,
                    "content": body.strip(),
                    "source": source,
                })
            else:
                # 按最大尺寸 + 重叠拆分
                sub_chunks = self._split_with_overlap(body)
                for sub in sub_chunks:
                    chunks.append({
                        "heading": heading,
                        "content": sub,
                        "source": source,
                    })

        # 过滤空内容
        return [c for c in chunks if c["content"].strip()]

    def _split_by_headings(self, text: str) -> List[tuple]:
        """
        按 Markdown 标题分割文本。

        Returns:
            [(heading, body), ...] 列表
        """
        lines = text.split("\n")
        sections: List[tuple] = []
        current_heading = ""
        current_body_lines: List[str] = []

        heading_pattern = re.compile(r'^(#{1,6})\s+(.+)$')

        for line in lines:
            m = heading_pattern.match(line)
            if m:
                # 保存前一个 section
                if current_body_lines or current_heading:
                    body = "\n".join(current_body_lines).strip()
                    if body:
                        sections.append((current_heading, body))
                current_heading = f"{m.group(1)} {m.group(2)}"
                current_body_lines = []
            else:
                current_body_lines.append(line)

        # 最后一个 section
        if current_body_lines or current_heading:
            body = "\n".join(current_body_lines).strip()
            if body:
                sections.append((current_heading, body))

        # 如果没有找到标题,整个文本作为一块
        if not sections:
            sections.append(("", text.strip()))

        return sections

    def _split_with_overlap(self, text: str) -> List[str]:
        """
        将长文本按固定大小 + 重叠拆分。

        Args:
            text: 长文本

        Returns:
            拆分后的文本片段列表
        """
        chunks: List[str] = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = start + self.max_chunk_size
            if end >= text_len:
                chunks.append(text[start:])
                break
            chunks.append(text[start:end])
            start = end - self.overlap_size
            if start <= 0:
                start = end  # 防止死循环

        return chunks

    # ------------------------------------------------------------------
    # 索引构建
    # ------------------------------------------------------------------

    def index(self) -> int:
        """
        扫描 vault 中所有 .md 文件,提取文本分块,存入 SQLite。

        幂等操作: 先清空已有索引,再重新扫描。

        Returns:
            索引的分块总数
        """
        conn = self._ensure_connection()
        with self._lock:
            # 清空旧索引
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM vault_files")

            total_chunks = 0

            if not self.vault_path.exists():
                conn.commit()
                return 0

            md_files = sorted(self.vault_path.rglob("*.md"))
            for md_file in md_files:
                try:
                    text = md_file.read_text(encoding="utf-8")
                except Exception as e:
                    logger.warning("Failed to read %s: %s", md_file, e)
                    continue

                if not text.strip():
                    continue

                # 计算相对路径
                rel_path = str(md_file.relative_to(self.vault_path))
                mtime = md_file.stat().st_mtime

                chunks = self.chunk_text(text, rel_path)
                if not chunks:
                    continue

                for chunk in chunks:
                    conn.execute(
                        "INSERT INTO chunks (source, heading, content, file_mtime) "
                        "VALUES (?, ?, ?, ?)",
                        (rel_path, chunk["heading"], chunk["content"], mtime),
                    )
                    total_chunks += 1

                # 更新文件元数据
                conn.execute(
                    "INSERT OR REPLACE INTO vault_files (source, mtime, chunk_count) "
                    "VALUES (?, ?, ?)",
                    (rel_path, mtime, len(chunks)),
                )

            conn.commit()
            logger.info(
                "Indexed %d .md files, %d total chunks",
                len(md_files),
                total_chunks,
            )
            return total_chunks

    # ------------------------------------------------------------------
    # 增量操作
    # ------------------------------------------------------------------

    def add_file(self, path: str | Path) -> int:
        """
        增量添加单个文件到索引。

        Args:
            path: 文件路径 (字符串或 Path)

        Returns:
            添加的分块数
        """
        file_path = Path(path)
        if not file_path.exists():
            logger.warning("File not found: %s", file_path)
            return 0

        # 只索引 .md 文件
        if file_path.suffix.lower() != ".md":
            logger.debug("Skipping non-.md file: %s", file_path)
            return 0

        conn = self._ensure_connection()
        with self._lock:
            try:
                text = file_path.read_text(encoding="utf-8")
            except Exception as e:
                logger.warning("Failed to read %s: %s", file_path, e)
                return 0

            if not text.strip():
                return 0

            # 计算相对路径 (尝试相对于 vault)
            try:
                rel_path = str(file_path.relative_to(self.vault_path))
            except ValueError:
                rel_path = str(file_path)

            mtime = file_path.stat().st_mtime

            # 移除旧索引
            conn.execute("DELETE FROM chunks WHERE source = ?", (rel_path,))

            chunks = self.chunk_text(text, rel_path)
            if not chunks:
                conn.execute("DELETE FROM vault_files WHERE source = ?", (rel_path,))
                conn.commit()
                return 0

            for chunk in chunks:
                conn.execute(
                    "INSERT INTO chunks (source, heading, content, file_mtime) "
                    "VALUES (?, ?, ?, ?)",
                    (rel_path, chunk["heading"], chunk["content"], mtime),
                )

            conn.execute(
                "INSERT OR REPLACE INTO vault_files (source, mtime, chunk_count) "
                "VALUES (?, ?, ?)",
                (rel_path, mtime, len(chunks)),
            )
            conn.commit()
            logger.info("Added %d chunks from %s", len(chunks), rel_path)
            return len(chunks)

    def remove_file(self, path: str | Path) -> bool:
        """
        从索引中移除文件。

        支持多种路径匹配:
        - 绝对路径 (会转换为相对于 vault 的路径)
        - 相对路径 (直接匹配)
        - 文件名 (模糊匹配)

        Args:
            path: 文件路径 (字符串或 Path)

        Returns:
            是否成功移除
        """
        file_path = Path(path)
        conn = self._ensure_connection()

        # 尝试多种方式匹配
        candidates = []

        # 1. 直接路径
        candidates.append(str(file_path))

        # 2. 相对于 vault 的路径
        try:
            candidates.append(str(file_path.relative_to(self.vault_path)))
        except ValueError:
            pass

        # 3. 文件名 (用于模糊匹配)
        candidates.append(file_path.name)

        with self._lock:
            removed = False
            for candidate in candidates:
                if candidate == file_path.name and len(candidates) > 1:
                    # 模糊匹配: 按文件名结尾匹配
                    row = conn.execute(
                        "SELECT source FROM chunks WHERE source LIKE ? LIMIT 1",
                        (f"%{candidate}",),
                    ).fetchone()
                    if row:
                        conn.execute("DELETE FROM chunks WHERE source = ?", (row[0],))
                        conn.execute("DELETE FROM vault_files WHERE source = ?", (row[0],))
                        removed = True
                        logger.info("Removed chunks for %s (by filename)", candidate)
                        break
                else:
                    row = conn.execute(
                        "SELECT source FROM chunks WHERE source = ? LIMIT 1",
                        (candidate,),
                    ).fetchone()
                    if row:
                        conn.execute("DELETE FROM chunks WHERE source = ?", (candidate,))
                        conn.execute("DELETE FROM vault_files WHERE source = ?", (candidate,))
                        removed = True
                        logger.info("Removed chunks for %s", candidate)
                        break

            if removed:
                conn.commit()
            return removed

    # ------------------------------------------------------------------
    # 重建索引
    # ------------------------------------------------------------------

    def rebuild(self) -> int:
        """
        重建整个索引。等价于调用 index()。

        Returns:
            索引的分块总数
        """
        return self.index()

    # ------------------------------------------------------------------
    # 搜索
    # ------------------------------------------------------------------

    def search(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        关键词检索。

        使用 SQLite LIKE 做多关键词 OR 搜索,
        基于词频匹配度计算评分。

        Args:
            query: 搜索查询
            top_k: 返回结果数 (默认使用实例 top_k)

        Returns:
            匹配结果列表,每项包含:
            - score: float, 匹配分数 (越高越相关)
            - content: str, 分块内容
            - source: str, 源文件路径
            - heading: str, 所属标题
        """
        if not query or not query.strip():
            return []

        top_k = top_k or self.top_k
        conn = self._ensure_connection()

        # 提取关键词: 中文字符 + 英文单词
        keywords = re.findall(r'[\w\u4e00-\u9fff]{1,}', query)
        if not keywords:
            return []

        # 构建多关键词 OR 条件
        max_keywords = min(len(keywords), 50)
        conditions = []
        params: List[str] = []
        for kw in keywords[:max_keywords]:
            if len(kw) >= 1:
                conditions.append("content LIKE ?")
                params.append(f"%{kw}%")

        if not conditions:
            return []

        # 在锁内执行查询,确保多线程安全
        with self._lock:
            # 获取所有匹配的 chunks
            sql = (
                f"SELECT id, source, heading, content FROM chunks "
                f"WHERE {' OR '.join(conditions)} "
                f"LIMIT ?"
            )
            params.append(top_k * 3)  # 多取一些,用于评分排序

            rows = conn.execute(sql, params).fetchall()
            if not rows:
                return []

        # 计算每个结果的评分 (CPU 密集型,不需要锁)
        scored: List[Dict[str, Any]] = []
        for row_id, source, heading, content in rows:
            score = self._score_query(content, keywords)
            if score > 0:
                scored.append({
                    "score": round(score, 4),
                    "content": content,
                    "source": source,
                    "heading": heading,
                })

        # 按评分排序,取 top_k
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def _score_query(self, content: str, keywords: List[str]) -> float:
        """
        计算内容对关键词列表的匹配分数。

        评分因子:
        1. 匹配关键词数量 (越多越好)
        2. 关键词出现频率 (越频繁越好)
        3. 关键词在内容中的位置 (靠前越好)

        Args:
            content: 分块内容
            keywords: 关键词列表

        Returns:
            匹配分数 (>= 0)
        """
        if not keywords:
            return 0.0

        content_lower = content.lower()
        total_score = 0.0
        matched_keywords = 0

        for kw in keywords:
            kw_lower = kw.lower()
            if kw_lower not in content_lower:
                continue

            matched_keywords += 1
            # 词频得分
            freq = content_lower.count(kw_lower)
            total_score += freq

            # 位置加权: 关键词出现在内容开头加分
            first_pos = content_lower.find(kw_lower)
            if first_pos >= 0 and first_pos < 100:
                total_score += 2.0  # 靠前额外加分

            # 短关键词权重更高 (更精确匹配)
            if len(kw) > 2:
                total_score += len(kw) * 0.5

        if matched_keywords == 0:
            return 0.0

        # 归一化: 基于匹配关键词比例
        match_ratio = matched_keywords / len(keywords)
        total_score *= (0.5 + 0.5 * match_ratio)

        return total_score

    # ------------------------------------------------------------------
    # 混合检索: TF-IDF + 关键词
    # ------------------------------------------------------------------

    def build_tfidf_index(self) -> Dict[str, Dict[str, float]]:
        """
        构建 TF-IDF 索引 (内存中)。\

        Returns:
            {chunk_id: {term: tfidf_score}} 字典
        """
        conn = self._ensure_connection()
        with self._lock:
            rows = conn.execute(
                "SELECT id, content FROM chunks"
            ).fetchall()

        # 计算 IDF
        doc_freq: Dict[str, int] = {}
        n_docs = len(rows)
        if n_docs == 0:
            return {}

        for _, content in rows:
            terms = set(re.findall(r'[\w\u4e00-\u9fff]{2,}', content.lower()))
            for term in terms:
                doc_freq[term] = doc_freq.get(term, 0) + 1

        # 构建索引
        index: Dict[str, Dict[str, float]] = {}
        for chunk_id, content in rows:
            tf: Dict[str, int] = {}
            terms = re.findall(r'[\w\u4e00-\u9fff]{2,}', content.lower())
            for term in terms:
                tf[term] = tf.get(term, 0) + 1

            tfidf: Dict[str, float] = {}
            for term, count in tf.items():
                tf_val = 1 + math.log(count) if count > 0 else 0
                idf_val = math.log(n_docs / (1 + doc_freq.get(term, 0)))
                tfidf[term] = tf_val * idf_val

            index[str(chunk_id)] = tfidf

        logger.info("Built TF-IDF index for %d chunks", n_docs)
        return index

    def compute_tfidf_score(
        self, query: str, chunk_id: str, tfidf_index: Dict[str, Dict[str, float]]
    ) -> float:
        """
        计算查询与 chunk 的 TF-IDF 相似度 (点积)。\

        Args:
            query: 查询文本
            chunk_id: chunk 的 ID
            tfidf_index: TF-IDF 索引

        Returns:
            相似度分数 (>= 0)
        """
        query_terms = re.findall(r'[\w\u4e00-\u9fff]{2,}', query.lower())
        if not query_terms:
            return 0.0

        chunk_tfidf = tfidf_index.get(str(chunk_id), {})
        if not chunk_tfidf:
            return 0.0

        # 计算查询向量的 TF-IDF
        query_tf: Dict[str, int] = {}
        for term in query_terms:
            query_tf[term] = query_tf.get(term, 0) + 1

        score = 0.0
        for term, count in query_tf.items():
            if term in chunk_tfidf:
                query_tfidf = (1 + math.log(count)) * chunk_tfidf[term]
                score += query_tfidf * chunk_tfidf[term]

        return score

    def rerank_rrf(
        self,
        keyword_results: List[Dict[str, Any]],
        tfidf_results: List[Dict[str, Any]],
        k: int = RRF_K_DEFAULT,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        RRF (Reciprocal Rank Fusion) 重排序。\

        将关键词搜索结果和 TF-IDF 搜索结果按排名融合。\

        Args:
            keyword_results: 关键词搜索结果 (已按 score 排序)
            tfidf_results: TF-IDF 搜索结果 (已按 score 排序)
            k: RRF 常数
            top_k: 返回结果数

        Returns:
            融合后的结果列表
        """
        rrf_scores: Dict[str, float] = {}
        result_map: Dict[str, Dict[str, Any]] = {}

        # 收集所有结果
        for r in keyword_results:
            key = r["source"] + r["heading"] + r["content"][:50]
            result_map[key] = r
            rrf_scores[key] = rrf_scores.get(key, 0)

        for r in tfidf_results:
            key = r["source"] + r["heading"] + r["content"][:50]
            result_map[key] = r
            rrf_scores[key] = rrf_scores.get(key, 0)

        # 计算 RRF 分数
        final_scores: Dict[str, float] = {}
        for i, r in enumerate(keyword_results):
            key = r["source"] + r["heading"] + r["content"][:50]
            final_scores[key] = final_scores.get(key, 0) + 1.0 / (k + i + 1)

        for i, r in enumerate(tfidf_results):
            key = r["source"] + r["heading"] + r["content"][:50]
            final_scores[key] = final_scores.get(key, 0) + 1.0 / (k + i + 1)

        # 按 RRF 分数排序
        sorted_results = sorted(
            result_map.items(),
            key=lambda x: final_scores.get(x[0], 0),
            reverse=True,
        )

        # 构建最终结果
        final: List[Dict[str, Any]] = []
        for key, r in sorted_results[:top_k]:
            result = dict(r)
            result["rrf_score"] = round(final_scores.get(key, 0), 6)
            final.append(result)

        return final

    def hybrid_search(
        self,
        query: str,
        top_k: Optional[int] = None,
        alpha: float = HYBRID_ALPHA_DEFAULT,
    ) -> List[Dict[str, Any]]:
        """
        混合检索: 关键词 + TF-IDF + RRF 重排序。\

        Args:
            query: 搜索查询
            top_k: 返回结果数
            alpha: 关键词权重 (0=纯 TF-IDF, 1=纯关键词)

        Returns:
            混合搜索结果列表
        """
        if not query or not query.strip():
            return []

        top_k = top_k or self.top_k

        # 1. 关键词搜索
        keyword_results = self.search(query, top_k=top_k * 3)

        # 2. TF-IDF 搜索
        tfidf_index = self.build_tfidf_index()
        if not tfidf_index:
            return keyword_results[:top_k]

        conn = self._ensure_connection()
        with self._lock:
            all_chunks = conn.execute(
                "SELECT id, source, heading, content FROM chunks"
            ).fetchall()

        tfidf_scored: List[Dict[str, Any]] = []
        for chunk_id, source, heading, content in all_chunks:
            score = self.compute_tfidf_score(query, chunk_id, tfidf_index)
            if score > 0:
                tfidf_scored.append({
                    "score": round(score, 4),
                    "content": content,
                    "source": source,
                    "heading": heading,
                    "tfidf_score": round(score, 4),
                })

        tfidf_scored.sort(key=lambda x: x["score"], reverse=True)

        # 3. RRF 融合
        if alpha == 1.0:
            # 纯关键词
            return keyword_results[:top_k]
        elif alpha == 0.0:
            # 纯 TF-IDF
            return tfidf_scored[:top_k]
        else:
            # 混合
            return self.rerank_rrf(
                keyword_results, tfidf_scored,
                k=RRF_K_DEFAULT, top_k=top_k,
            )

    # ------------------------------------------------------------------
    # 关闭
    # ------------------------------------------------------------------

    def close(self):
        """关闭数据库连接。"""
        self._close()

    def __del__(self):
        """析构时关闭连接。"""
        self._close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self._close()
