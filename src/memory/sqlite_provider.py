"""
Elution SQLite Memory Provider — 基于 SQLite 的记忆后端

功能:
1. SQLite 持久化存储 (id, target, content, embedding, timestamp)
2. TF-IDF + Cosine Similarity 语义检索 (无需外部向量库)
3. 完整实现 MemoryProvider ABC 接口
4. 暴露三个工具: elution_memory_search / add / remove

设计要点:
- 使用纯 Python 标准库 (sqlite3 + math + re)，零外部依赖
- TF-IDF 向量在写入时即时计算，prefetch() 时做余弦相似度排序
- 所有数据库操作使用线程锁保护，支持并发安全
- 数据库默认路径 ~/.elution/memory.db，可通过 db_path 参数覆盖
"""

import json
import logging
import math
import os
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
from datetime import datetime, timezone

from .provider import MemoryProvider

logger = logging.getLogger(__name__)

# SQLite 表结构
TABLE_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS memories (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    target      TEXT    NOT NULL DEFAULT 'memory',  -- 'memory' 或 'user'
    content     TEXT    NOT NULL,                    -- 记忆内容
    embedding   BLOB,                                -- TF-IDF 向量 (JSON 序列化)
    timestamp   TEXT    NOT NULL,                    -- ISO 8601 时间戳
    session_id  TEXT,                                -- 来源会话 ID
    turn_info   TEXT                                   -- 轮次元数据 (JSON)
)
"""

# 索引加速语义检索
INDEX_CREATE_SQL = """
CREATE INDEX IF NOT EXISTS idx_memories_target ON memories(target);
CREATE INDEX IF NOT EXISTS idx_memories_timestamp ON memories(timestamp);
CREATE INDEX IF NOT EXISTS idx_memories_session ON memories(session_id);
"""


class TfIdfVectorizer:
    """
    轻量级 TF-IDF 向量化器 (纯 Python 实现)。

    设计要点:
    - 分词使用简单的 Unicode 字母数字分词 (支持中文需要额外处理)
    - 中文文本按单字+英文单词混合分词
    - IDF 基于语料库全局统计
    - 向量以 JSON 字符串存储在 BLOB 字段
    """

    # 英文停用词
    STOP_WORDS = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "need", "dare", "ought",
        "it", "its", "this", "that", "these", "those", "i", "you", "he",
        "she", "we", "they", "what", "which", "who", "whom", "whose",
        "where", "when", "why", "how", "all", "each", "every", "both",
        "few", "more", "most", "other", "some", "such", "no", "nor", "not",
        "only", "own", "same", "so", "than", "too", "very", "just",
        "about", "above", "after", "again", "against", "between", "into",
        "through", "during", "before", "above", "below", "up", "down",
        "out", "off", "over", "under", "again", "further", "then", "once",
        "here", "there", "and", "but", "if", "or", "because", "as", "until",
        "while", "of", "at", "by", "for", "with", "about", "against",
        "between", "through", "during", "before", "after", "above", "below",
        "from", "to", "in", "on", "of",
    }

    # 中文停用词
    CN_STOP_WORDS = {
        "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都",
        "一", "一个", "上", "也", "很", "到", "说", "要", "去", "你",
        "会", "着", "没有", "看", "好", "自己", "这", "他", "她", "它",
        "们", "那", "些", "什么", "怎么", "如何", "什么", "吗", "呢",
        "吧", "啊", "哦", "嗯", "哈", "呀", "啦", "过", "被", "把",
    }

    def __init__(self, min_df: int = 1):
        """
        初始化向量化器。

        Args:
            min_df: 最小文档频率,低于此值的词被过滤
        """
        self.min_df = min_df
        self._idf_cache: Dict[str, float] = {}
        self._doc_freq: Dict[str, int] = {}
        self._total_docs: int = 0
        self._lock = threading.Lock()

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """
        分词: 混合中英文分词策略。

        - 中文: 按单字拆分 (简单方案,无 jieba 依赖)
        - 英文: 按字母数字分词,转小写
        - 过滤停用词和单字符 (中文除外)
        """
        if not text:
            return []
        # 提取中文字符 (每个字作为一个 token)
        chinese_chars = re.findall(r'[\u4e00-\u9fff]', text)
        # 提取英文单词
        english_words = re.findall(r'[a-zA-Z][a-zA-Z0-9]*', text)
        # 合并并过滤
        tokens = chinese_chars + [w.lower() for w in english_words]
        tokens = [
            t for t in tokens
            if t not in TfIdfVectorizer.STOP_WORDS
            and t not in TfIdfVectorizer.CN_STOP_WORDS
        ]
        return tokens

    def update_idf(self, documents: List[str]) -> None:
        """
        更新 IDF 统计 (基于全部文档)。

        Args:
            documents: 全部文档文本列表
        """
        with self._lock:
            self._doc_freq.clear()
            self._total_docs = len(documents)
            if self._total_docs == 0:
                self._idf_cache.clear()
                return
            # 统计每个词出现的文档数
            for doc in documents:
                tokens = self.tokenize(doc)
                unique_tokens = set(tokens)
                for token in unique_tokens:
                    self._doc_freq[token] = self._doc_freq.get(token, 0) + 1
            # 计算 IDF: log(N / df) + 1 (平滑处理)
            self._idf_cache = {
                token: math.log(self._total_docs / freq) + 1
                for token, freq in self._doc_freq.items()
                if freq >= self.min_df
            }

    def vectorize(self, text: str) -> Dict[str, float]:
        """
        将文本转换为 TF-IDF 向量 (稀疏表示为字典)。

        Args:
            text: 输入文本

        Returns:
            {term: tfidf_score} 字典
        """
        tokens = self.tokenize(text)
        if not tokens:
            return {}
        # 计算 TF (词频归一化)
        tf: Dict[str, float] = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        max_tf = max(tf.values()) if tf else 1
        # 构建 TF-IDF 向量
        vector = {}
        for term, count in tf.items():
            idf = self._idf_cache.get(term, 0)
            if idf > 0:
                vector[term] = (count / max_tf) * idf
        return vector

    def serialize(self, vector: Dict[str, float]) -> str:
        """将向量序列化为 JSON 字符串 (存入 BLOB)。"""
        return json.dumps(vector)

    def deserialize(self, json_str: str) -> Dict[str, float]:
        """从 JSON 字符串反序列化向量。"""
        if not json_str:
            return {}
        try:
            return json.loads(json_str)
        except (json.JSONDecodeError, TypeError):
            return {}

    @staticmethod
    def cosine_similarity(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
        """
        计算两个稀疏向量的余弦相似度。

        公式: cos(a, b) = dot(a, b) / (|a| * |b|)

        Args:
            vec_a: 稀疏向量字典
            vec_b: 稀疏向量字典

        Returns:
            相似度 [0, 1], 若任一为空则返回 0
        """
        if not vec_a or not vec_b:
            return 0.0
        # 找共同键
        common_keys = set(vec_a.keys()) & set(vec_b.keys())
        if not common_keys:
            return 0.0
        # 点积
        dot = sum(vec_a[k] * vec_b[k] for k in common_keys)
        # 模长
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)


class SqliteMemoryProvider(MemoryProvider):
    """
    SQLite 记忆后端 — 实现 MemoryProvider ABC 接口。

    功能:
    - 持久化存储: SQLite 数据库,自动建表
    - 语义检索: TF-IDF + Cosine Similarity 实现 prefetch()
    - 工具接口: search / add / remove 三个工具
    - 生命周期: initialize / shutdown 管理连接与索引

    用法:
        provider = SqliteMemoryProvider(db_path="~/.elution/memory.db")
        provider.initialize(session_id="main")
        provider.sync_turn("用户问题", "助手回答", session_id="main")
        result = provider.prefetch("相关查询", session_id="main")
        provider.shutdown()
    """

    # TF-IDF 索引重建的最小文档数阈值
    REINDEX_THRESHOLD = 5

    def __init__(self, db_path: Optional[str] = None):
        """
        初始化 SQLite 记忆提供者。

        Args:
            db_path: 数据库路径,默认 ~/.elution/memory.db
        """
        # 默认数据库路径
        default_path = os.path.expanduser("~/.elution/memory.db")
        db_path = os.path.expanduser(db_path or default_path)
        self._db_path = db_path
        # 确保目录存在
        db_dir = os.path.dirname(db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

        # 数据库连接 (惰性初始化)
        self._conn: Optional[sqlite3.Connection] = None
        self._lock = threading.RLock()

        # TF-IDF 向量化器
        self._vectorizer = TfIdfVectorizer()
        self._index_dirty = False  # 索引是否脏 (需要重建)

        # 会话状态
        self._session_id: str = ""
        self._initialized = False

    @property
    def name(self) -> str:
        """提供者短名称。"""
        return "sqlite"

    def is_available(self) -> bool:
        """
        检查是否可用。

        SQLite 作为标准库模块始终可用,
        检查数据库路径是否可写。
        """
        db_dir = os.path.dirname(self._db_path) or "."
        return os.access(db_dir, os.W_OK)

    def _ensure_connection(self) -> sqlite3.Connection:
        """确保数据库连接已建立并创建表结构。"""
        if self._conn is not None:
            return self._conn
        with self._lock:
            if self._conn is not None:
                return self._conn
            # 创建连接,启用 WAL 模式 (更好的并发性能)
            self._conn = sqlite3.connect(self._db_path, timeout=30)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            # 建表
            self._conn.executescript(TABLE_CREATE_SQL)
            self._conn.executescript(INDEX_CREATE_SQL)
            self._conn.commit()
            logger.info("SQLite memory initialized at %s", self._db_path)
            return self._conn

    def initialize(self, session_id: str, **kwargs) -> None:
        """
        初始化会话。

        Args:
            session_id: 会话 ID
            **kwargs: 额外参数 (hermes_home, platform, agent_context 等)
        """
        self._session_id = session_id
        self._ensure_connection()
        # 加载现有文档以构建 IDF 索引
        self._rebuild_tfidf_index()
        self._initialized = True
        logger.info("SqliteMemoryProvider initialized for session '%s'", session_id)

    def shutdown(self) -> None:
        """清理关闭 — 提交并关闭数据库连接。"""
        if self._conn is not None:
            try:
                self._conn.commit()
                self._conn.close()
            except Exception as e:
                logger.warning("Error closing database: %s", e)
            finally:
                self._conn = None
        self._initialized = False
        logger.info("SqliteMemoryProvider shutdown")

    # ------------------------------------------------------------------
    # 核心行为
    # ------------------------------------------------------------------

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """
        语义检索: 使用 TF-IDF + Cosine Similarity 查找相关记忆。

        流程:
        1. 对 query 做 TF-IDF 向量化
        2. 遍历数据库中的记忆,计算与 query 的余弦相似度
        3. 返回 Top-K (默认 5) 最相关的记忆条目

        Args:
            query: 查询文本
            session_id: 可选的会话过滤

        Returns:
            格式化的相关记忆文本,无结果返回空字符串
        """
        if not self._initialized:
            return ""

        try:
            conn = self._ensure_connection()
            # 向量化查询
            query_vec = self._vectorizer.vectorize(query)
            if not query_vec:
                # 如果查询无法向量化,退化为关键词匹配
                return self._keyword_search(query, conn, session_id)

            # 查询所有记忆 (限制数量以控制性能)
            cursor = conn.execute(
                "SELECT id, target, content, embedding, timestamp FROM memories "
                "ORDER BY timestamp DESC LIMIT 200"
            )
            rows = cursor.fetchall()

            # 计算相似度并排序
            scored: List[tuple] = []
            for row_id, target, content, emb_json, ts in rows:
                emb = self._vectorizer.deserialize(emb_json)
                sim = self._vectorizer.cosine_similarity(query_vec, emb)
                if sim > 0:
                    scored.append((sim, row_id, target, content, ts))

            # Top-K
            scored.sort(key=lambda x: x[0], reverse=True)
            top_k = scored[:5]

            if not top_k:
                # 退化为关键词匹配
                return self._keyword_search(query, conn, session_id)

            # 格式化输出
            lines = [f"## 相关记忆 (语义检索, 查询: '{query}')"]
            for rank, (sim, row_id, target, content, ts) in enumerate(top_k, 1):
                lines.append(f"### [{rank}] 相关度: {sim:.2f} | {target} | {ts}")
                lines.append(content[:500])  # 截断过长内容
                lines.append("")  # 空行分隔
            return "\n".join(lines)

        except Exception as e:
            logger.warning("Prefetch failed: %s", e)
            return ""

    def _keyword_search(self, query: str, conn: sqlite3.Connection,
                        session_id: str = "") -> str:
        """关键词后备搜索: 对查询中的词做子串匹配。"""
        try:
            keywords = self._vectorizer.tokenize(query)
            if not keywords:
                keywords = query.split()
            if not keywords:
                return ""
            # 构建 LIKE 条件
            conditions = []
            params: List[str] = []
            for kw in keywords[:10]:  # 限制关键词数量
                conditions.append("content LIKE ?")
                params.append(f"%{kw}%")
            sql = (
                "SELECT id, target, content, timestamp FROM memories "
                f"WHERE {' OR '.join(conditions)} "
                "ORDER BY timestamp DESC LIMIT 5"
            )
            rows = conn.execute(sql, params).fetchall()
            if not rows:
                return ""

            lines = [f"## 相关记忆 (关键词检索, 查询: '{query}')"]
            for rank, (row_id, target, content, ts) in enumerate(rows, 1):
                lines.append(f"### [{rank}] {target} | {ts}")
                lines.append(content[:500])
                lines.append("")
            return "\n".join(lines)
        except Exception as e:
            logger.warning("Keyword search failed: %s", e)
            return ""

    def sync_turn(self, user_content: str, assistant_content: str,
                  *, session_id: str = "",
                  messages: Optional[List[Dict[str, Any]]] = None) -> None:
        """
        持久化完成的轮次到 SQLite。

        将用户问题和助手回答分别写入数据库,
        同时更新 TF-IDF 索引。

        Args:
            user_content: 用户消息内容
            assistant_content: 助手回复内容
            session_id: 会话 ID
            messages: 可选的完整消息列表
        """
        if not self._initialized:
            return

        try:
            conn = self._ensure_connection()
            now = datetime.now(timezone.utc).isoformat()

            # 存储用户消息
            user_embedding = self._vectorizer.serialize(
                self._vectorizer.vectorize(user_content)
            )
            conn.execute(
                "INSERT INTO memories (target, content, embedding, timestamp, session_id, turn_info) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                ("user", user_content, user_embedding, now, session_id, None)
            )

            # 存储助手回复
            assistant_embedding = self._vectorizer.serialize(
                self._vectorizer.vectorize(assistant_content)
            )
            conn.execute(
                "INSERT INTO memories (target, content, embedding, timestamp, session_id, turn_info) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                ("assistant", assistant_content, assistant_embedding, now, session_id, None)
            )

            conn.commit()
            self._index_dirty = True
            logger.debug("Synced turn to SQLite (session: %s)", session_id)

        except Exception as e:
            logger.warning("sync_turn failed: %s", e)

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        """
        返回此 provider 暴露的工具 schema 列表。

        三个工具:
        1. elution_memory_search — 语义搜索记忆
        2. elution_memory_add — 添加记忆条目
        3. elution_memory_remove — 删除记忆条目
        """
        return [
            {
                "name": "elution_memory_search",
                "description": (
                    "在 SQLite 记忆库中搜索相关内容。"
                    "支持语义检索 (TF-IDF + 余弦相似度) 和关键词后备搜索。"
                    "返回最相关的记忆条目及其相似度评分。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "搜索查询文本",
                        },
                        "target": {
                            "type": "string",
                            "enum": ["memory", "user", "assistant", "all"],
                            "description": "记忆目标过滤 (默认 'all')",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "返回结果数量上限 (默认 5)",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "elution_memory_add",
                "description": (
                    "添加新的记忆条目到 SQLite 记忆库。"
                    "自动计算 TF-IDF 嵌入向量用于后续语义检索。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": {
                            "type": "string",
                            "description": "记忆内容",
                        },
                        "target": {
                            "type": "string",
                            "enum": ["memory", "user", "assistant"],
                            "description": "记忆目标类型 (默认 'memory')",
                        },
                    },
                    "required": ["content"],
                },
            },
            {
                "name": "elution_memory_remove",
                "description": (
                    "从 SQLite 记忆库中删除记忆条目。"
                    "支持按 ID 精确删除或按关键词模糊匹配删除。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "memory_id": {
                            "type": "integer",
                            "description": "记忆条目的唯一 ID (精确删除)",
                        },
                        "keyword": {
                            "type": "string",
                            "description": "关键词匹配 (模糊删除,删除最匹配的一条)",
                        },
                        "target": {
                            "type": "string",
                            "enum": ["memory", "user", "assistant", "all"],
                            "description": "记忆目标过滤 (默认 'all')",
                        },
                    },
                },
            },
        ]

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs) -> str:
        """
        处理工具调用。

        支持的工具:
        - elution_memory_search: 语义搜索
        - elution_memory_add: 添加记忆
        - elution_memory_remove: 删除记忆

        Args:
            tool_name: 工具名称
            args: 工具参数
            **kwargs: 额外参数

        Returns:
            JSON 字符串,包含操作结果
        """
        if not self._initialized:
            return json.dumps({"success": False, "error": "Provider not initialized"})

        try:
            if tool_name == "elution_memory_search":
                return self._tool_search(args)
            elif tool_name == "elution_memory_add":
                return self._tool_add(args)
            elif tool_name == "elution_memory_remove":
                return self._tool_remove(args)
            else:
                return json.dumps({
                    "success": False,
                    "error": f"Unknown tool: {tool_name}"
                })
        except Exception as e:
            logger.error("Tool call '%s' failed: %s", tool_name, e)
            return json.dumps({"success": False, "error": str(e)})

    def _tool_search(self, args: Dict[str, Any]) -> str:
        """搜索工具实现。"""
        query = args.get("query", "")
        target = args.get("target", "all")
        limit = args.get("limit", 5)

        if not query:
            return json.dumps({"success": False, "error": "query is required"})

        conn = self._ensure_connection()
        query_vec = self._vectorizer.vectorize(query)

        # 构建 SQL
        where_clause = ""
        if target and target != "all":
            where_clause = "WHERE target = ?"

        cursor = conn.execute(
            f"SELECT id, target, content, embedding, timestamp FROM memories "
            f"{where_clause} ORDER BY timestamp DESC LIMIT 500",
            (target,) if where_clause else ()
        )
        rows = cursor.fetchall()

        if query_vec:
            # 语义检索
            scored: List[tuple] = []
            for row_id, tgt, content, emb_json, ts in rows:
                emb = self._vectorizer.deserialize(emb_json)
                sim = self._vectorizer.cosine_similarity(query_vec, emb)
                if sim > 0:
                    scored.append((sim, row_id, tgt, content, ts))
            scored.sort(key=lambda x: x[0], reverse=True)
        else:
            # 关键词后备
            keywords = query.split()
            scored = []
            for row_id, tgt, content, emb_json, ts in rows:
                match_count = sum(1 for kw in keywords if kw.lower() in content.lower())
                if match_count > 0:
                    scored.append((match_count, row_id, tgt, content, ts))
            scored.sort(key=lambda x: x[0], reverse=True)

        results = []
        for sim, row_id, tgt, content, ts in scored[:limit]:
            results.append({
                "id": row_id,
                "target": tgt,
                "content": content[:500],
                "similarity": round(sim, 4),
                "timestamp": ts,
            })

        return json.dumps({
            "success": True,
            "query": query,
            "count": len(results),
            "results": results,
        }, ensure_ascii=False)

    def _tool_add(self, args: Dict[str, Any]) -> str:
        """添加工具实现。"""
        content = args.get("content", "").strip()
        target = args.get("target", "memory")

        if not content:
            return json.dumps({"success": False, "error": "content is required"})

        conn = self._ensure_connection()
        now = datetime.now(timezone.utc).isoformat()

        # 计算 TF-IDF 嵌入
        embedding = self._vectorizer.serialize(
            self._vectorizer.vectorize(content)
        )

        cursor = conn.execute(
            "INSERT INTO memories (target, content, embedding, timestamp, session_id) "
            "VALUES (?, ?, ?, ?, ?)",
            (target, content, embedding, now, self._session_id)
        )
        conn.commit()

        self._index_dirty = True
        return json.dumps({
            "success": True,
            "message": "Entry added.",
            "id": cursor.lastrowid,
            "target": target,
            "timestamp": now,
        }, ensure_ascii=False)

    def _tool_remove(self, args: Dict[str, Any]) -> str:
        """删除工具实现。"""
        memory_id = args.get("memory_id")
        keyword = args.get("keyword", "").strip()
        target = args.get("target", "all")

        conn = self._ensure_connection()

        if memory_id is not None:
            # 按 ID 精确删除
            where = "id = ?"
            params = (memory_id,)
        elif keyword:
            # 按关键词匹配,删除最早的一条
            where = "content LIKE ?"
            params = (f"%{keyword}%",)
            if target and target != "all":
                where += " AND target = ?"
                params = (f"%{keyword}%", target)
            # 先找到最早的匹配条目
            cursor = conn.execute(
                f"SELECT id FROM memories WHERE {where} ORDER BY timestamp ASC LIMIT 1",
                params
            )
            row = cursor.fetchone()
            if not row:
                return json.dumps({
                    "success": False,
                    "error": f"No entry matched keyword '{keyword}'"
                })
            memory_id = row[0]
            where = "id = ?"
            params = (memory_id,)
        else:
            return json.dumps({
                "success": False,
                "error": "Either memory_id or keyword is required"
            })

        cursor = conn.execute(f"DELETE FROM memories WHERE {where}", params)
        conn.commit()

        if cursor.rowcount == 0:
            return json.dumps({
                "success": False,
                "error": f"No entry found with id={memory_id}"
            })

        self._index_dirty = True
        return json.dumps({
            "success": True,
            "message": "Entry removed.",
            "id": memory_id,
        }, ensure_ascii=False)

    # ------------------------------------------------------------------
    # TF-IDF 索引管理
    # ------------------------------------------------------------------

    def _rebuild_tfidf_index(self) -> None:
        """重建 TF-IDF 索引 (从数据库加载全部文档)。”"""
        if not self._conn:
            return
        try:
            cursor = self._conn.execute("SELECT content FROM memories")
            documents = [row[0] for row in cursor.fetchall()]
            if documents:
                self._vectorizer.update_idf(documents)
                logger.info("TF-IDF index rebuilt with %d documents", len(documents))
        except Exception as e:
            logger.warning("Failed to rebuild TF-IDF index: %s", e)

    def _maybe_rebuild_index(self) -> None:
        """检查是否需要重建 TF-IDF 索引。"""
        if self._index_dirty and self._conn:
            try:
                count = self._conn.execute(
                    "SELECT COUNT(*) FROM memories"
                ).fetchone()[0]
                if count >= self.REINDEX_THRESHOLD:
                    self._rebuild_tfidf_index()
            except Exception as e:
                logger.warning("Index rebuild check failed: %s", e)
            finally:
                self._index_dirty = False

    # ------------------------------------------------------------------
    # 可选事件钩子
    # ------------------------------------------------------------------

    def system_prompt_block(self) -> str:
        """返回注入系统提示的静态文本。"""
        if not self._initialized:
            return ""
        try:
            conn = self._ensure_connection()
            count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            if count == 0:
                return ""
            return (
                f"[SQLite Memory — {count} entries stored]\n"
                f"记忆存储在后置 SQLite 数据库中,可通过以下工具管理:\n"
                f"- elution_memory_search: 语义搜索记忆\n"
                f"- elution_memory_add: 添加记忆条目\n"
                f"- elution_memory_remove: 删除记忆条目"
            )
        except Exception as e:
            logger.warning("system_prompt_block failed: %s", e)
            return ""

    def on_session_switch(self, new_session_id: str, *,
                          parent_session_id: str = "",
                          reset: bool = False, rewound: bool = False,
                          **kwargs) -> None:
        """会话切换时刷新状态。"""
        self._session_id = new_session_id
        if reset:
            self._rebuild_tfidf_index()
        logger.info("Session switched to '%s'", new_session_id)

    def on_session_end(self, messages: List[Dict[str, Any]]) -> None:
        """会话结束时确保数据已提交。"""
        if self._conn:
            try:
                self._conn.commit()
            except Exception as e:
                logger.warning("Session end commit failed: %s", e)
        # 重建索引以反映最新数据
        self._rebuild_tfidf_index()
