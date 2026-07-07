"""Elution Session Search — 多会话记忆检索模块。

逆向分析来源: Hermes session_search.py (SessionSearch 类, ~400行)

核心设计:
1. 跨会话检索: 扫描 SessionManager 管理的所有会话目录
2. SQLite 全文索引: 将 history.jsonl 解析为结构化消息,建立 FTS5 风格索引
3. 四种操作:
   - discover(query, limit): 跨会话关键词搜索,返回匹配消息
   - scroll(session_id, around_message_id, window): 围绕指定消息的上下文窗口
   - read(session_id): 读取完整会话的消息列表
   - browse(): 浏览最近会话列表

用法:
    search = SessionSearch(sessions_dir="~/.elution/sessions")
    sessions = search.browse()
    results = search.discover("装饰器")
    messages = search.read(session_id)
    window = search.scroll(session_id, message_id, window=5)
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# SQLite 表结构 — 消息索引
MESSAGES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT    NOT NULL,
    seq         INTEGER NOT NULL,
    role        TEXT    NOT NULL,
    content     TEXT    NOT NULL DEFAULT '',
    timestamp   TEXT    NOT NULL DEFAULT ''
)
"""

SESSIONS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id      TEXT PRIMARY KEY,
    title           TEXT    NOT NULL DEFAULT '',
    tags            TEXT    NOT NULL DEFAULT '[]',
    turn_count      INTEGER NOT NULL DEFAULT 0,
    message_count   INTEGER NOT NULL DEFAULT 0,
    last_updated    TEXT    NOT NULL DEFAULT '',
    created_at      TEXT    NOT NULL DEFAULT ''
)
"""

INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, seq);
CREATE INDEX IF NOT EXISTS idx_messages_role ON messages(role);
"""


class SessionSearch:
    """多会话记忆检索器。

    将 SessionManager 管理的会话目录扫描并索引到 SQLite,
    提供跨会话的关键词搜索和会话浏览能力。

    Args:
        sessions_dir: 会话根目录 (SessionManager.sessions_dir)
        db_path: SQLite 索引数据库路径 (默认 <sessions_dir>/.search_index.db)
    """

    def __init__(
        self,
        sessions_dir: str | Path,
        db_path: Optional[str | Path] = None,
    ):
        self.sessions_dir = Path(sessions_dir)
        self._db_path = Path(
            db_path or str(self.sessions_dir / ".search_index.db")
        )
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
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
            self._conn = sqlite3.connect(str(self._db_path), timeout=30)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(MESSAGES_TABLE_SQL)
            self._conn.executescript(SESSIONS_TABLE_SQL)
            self._conn.executescript(INDEX_SQL)
            self._conn.commit()
            logger.info("SessionSearch DB initialized at %s", self._db_path)
            return self._conn

    def _close(self):
        """关闭数据库连接。"""
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception as e:
                logger.warning("Error closing search DB: %s", e)
            finally:
                self._conn = None

    # ------------------------------------------------------------------
    # 索引构建
    # ------------------------------------------------------------------

    def reindex(self) -> int:
        """
        重新索引所有会话。

        清空现有索引,重新扫描 sessions_dir 下的所有会话目录,
        将 metadata.json 和 history.jsonl 加载到 SQLite。

        Returns:
            索引的消息总数
        """
        conn = self._ensure_connection()
        with self._lock:
            # 清空旧索引
            conn.execute("DELETE FROM messages")
            conn.execute("DELETE FROM sessions")
            conn.execute("DELETE FROM sqlite_sequence WHERE name='messages'")

            total_messages = 0

            if not self.sessions_dir.exists():
                conn.commit()
                return 0

            for session_dir in sorted(self.sessions_dir.iterdir()):
                if not session_dir.is_dir():
                    continue
                session_id = session_dir.name

                # 跳过隐藏目录
                if session_id.startswith("."):
                    continue

                meta_file = session_dir / "metadata.json"
                history_file = session_dir / "history.jsonl"

                if not meta_file.exists():
                    continue

                # 加载元数据
                try:
                    meta_data = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception as e:
                    logger.warning("Failed to read metadata for %s: %s", session_id, e)
                    continue

                conn.execute(
                    "INSERT OR REPLACE INTO sessions "
                    "(session_id, title, tags, turn_count, message_count, last_updated, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        meta_data.get("session_id", session_id),
                        meta_data.get("title", ""),
                        json.dumps(meta_data.get("tags", []), ensure_ascii=False),
                        meta_data.get("turn_count", 0),
                        meta_data.get("message_count", 0),
                        meta_data.get("last_updated", ""),
                        meta_data.get("created_at", ""),
                    ),
                )

                # 加载历史消息
                if not history_file.exists():
                    conn.commit()
                    continue

                try:
                    lines = history_file.read_text(encoding="utf-8").strip().splitlines()
                except Exception as e:
                    logger.warning("Failed to read history for %s: %s", session_id, e)
                    continue

                seq = 0
                for line in lines:
                    if not line.strip():
                        continue
                    try:
                        turn = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    timestamp = turn.get("timestamp", "")

                    # 用户消息
                    user_content = turn.get("user", "")
                    if user_content:
                        conn.execute(
                            "INSERT INTO messages (session_id, seq, role, content, timestamp) "
                            "VALUES (?, ?, ?, ?, ?)",
                            (session_id, seq, "user", user_content, timestamp),
                        )
                        seq += 1

                    # 助手回复
                    assistant_content = turn.get("assistant", "")
                    if assistant_content:
                        conn.execute(
                            "INSERT INTO messages (session_id, seq, role, content, timestamp) "
                            "VALUES (?, ?, ?, ?, ?)",
                            (session_id, seq, "assistant", assistant_content, timestamp),
                        )
                        seq += 1

                total_messages += seq

            conn.commit()
            logger.info(
                "Reindexed %d sessions, %d total messages",
                self.sessions_dir.len() if hasattr(self.sessions_dir, 'len') else 0,
                total_messages,
            )
            return total_messages

    def _get_or_rebuild_index(self) -> int:
        """
        检查索引是否存在,不存在则构建。

        Returns:
            消息总数
        """
        conn = self._ensure_connection()
        count = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        if count == 0:
            return self.reindex()
        return count

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def browse(self, limit: int = 20) -> List[Dict[str, Any]]:
        """
        浏览最近会话列表。

        Args:
            limit: 最多返回的会话数 (默认 20)

        Returns:
            会话元数据列表,按 last_updated 倒序排列,每项包含:
            - session_id: 会话 ID
            - title: 会话标题
            - turn_count: 轮次数
            - message_count: 消息数
            - last_updated: 最后更新时间
            - created_at: 创建时间
            - tags: 标签列表
        """
        self._get_or_rebuild_index()
        conn = self._conn

        rows = conn.execute(
            "SELECT session_id, title, turn_count, message_count, "
            "last_updated, created_at, tags FROM sessions "
            "ORDER BY last_updated DESC LIMIT ?",
            (limit,),
        ).fetchall()

        results = []
        for row in rows:
            sid, title, turn_count, msg_count, last_updated, created_at, tags_json = row
            try:
                tags = json.loads(tags_json) if tags_json else []
            except (json.JSONDecodeError, TypeError):
                tags = []
            results.append({
                "session_id": sid,
                "title": title,
                "turn_count": turn_count,
                "message_count": msg_count,
                "last_updated": last_updated,
                "created_at": created_at,
                "tags": tags,
            })
        return results

    def read(self, session_id: str) -> List[Dict[str, Any]]:
        """
        读取完整会话消息。

        Args:
            session_id: 会话 ID

        Returns:
            消息列表,按 seq 排序,每条包含:
            - id: 消息在索引中的 ID
            - session_id: 会话 ID
            - role: 'user' 或 'assistant'
            - content: 消息内容
            - timestamp: 时间戳
        """
        if not session_id:
            return []
        self._get_or_rebuild_index()
        conn = self._conn

        rows = conn.execute(
            "SELECT id, session_id, role, content, timestamp FROM messages "
            "WHERE session_id = ? ORDER BY seq",
            (session_id,),
        ).fetchall()

        return [
            {
                "id": row[0],
                "session_id": row[1],
                "role": row[2],
                "content": row[3],
                "timestamp": row[4],
            }
            for row in rows
        ]

    def scroll(
        self,
        session_id: str,
        around_message_id: int,
        window: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        围绕指定消息的上下文窗口。

        返回包含指定消息及其前后消息的窗口,窗口大小由 window 控制。
        类似 Hermes session_search 的 scroll 工具。

        Args:
            session_id: 会话 ID
            around_message_id: 中心消息的 ID (来自 read() 或 discover() 的 id 字段)
            window: 窗口大小 (返回的消息数,默认 5)

        Returns:
            窗口内的消息列表,按 seq 排序。
            如果消息不存在,返回空列表。
        """
        if not session_id or window <= 0:
            return []

        self._get_or_rebuild_index()
        conn = self._conn

        # 查找目标消息的 seq
        row = conn.execute(
            "SELECT seq FROM messages "
            "WHERE session_id = ? AND id = ?",
            (session_id, around_message_id),
        ).fetchone()

        if row is None:
            return []

        target_seq = row[0]

        # 计算窗口边界 — 以 around_message_id 为中心,向两边扩展
        half = window // 2
        start_seq = max(0, target_seq - half)
        end_seq = start_seq + window - 1

        rows = conn.execute(
            "SELECT id, session_id, role, content, timestamp FROM messages "
            "WHERE session_id = ? AND seq >= ? AND seq <= ? "
            "ORDER BY seq",
            (session_id, start_seq, end_seq),
        ).fetchall()

        return [
            {
                "id": row[0],
                "session_id": row[1],
                "role": row[2],
                "content": row[3],
                "timestamp": row[4],
            }
            for row in rows
        ]

    def discover(
        self,
        query: str,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """
        FTS5 风格的关键词搜索。

        在全部会话消息中搜索匹配查询关键词的消息。
        使用 SQLite LIKE 做不区分大小写的子串匹配。
        支持多关键词 OR 搜索 (按空格拆分)。

        Args:
            query: 搜索查询 (空格分隔的关键词)
            limit: 最多返回结果数 (默认 20)

        Returns:
            匹配消息列表,每条包含:
            - id: 消息 ID
            - session_id: 来源会话
            - role: 'user' 或 'assistant'
            - content: 消息内容
            - timestamp: 时间戳
        """
        if not query:
            return []

        self._get_or_rebuild_index()
        conn = self._conn

        # 拆分关键词,过滤掉 SQL 特殊字符
        # 使用正则提取有意义的词 (字母数字+中文+下划线)
        keywords = re.findall(r'[\w\u4e00-\u9fff]+', query)
        if not keywords:
            return []

        # 构建 OR 条件 (LIKE 不区分大小写)
        # 限制关键词数量防止 SQL 注入
        conditions = []
        params: List[str] = []
        for kw in keywords[:20]:
            conditions.append("content LIKE ?")
            params.append(f"%{kw}%")

        sql = (
            "SELECT id, session_id, role, content, timestamp FROM messages "
            f"WHERE {' OR '.join(conditions)} "
            "ORDER BY seq DESC LIMIT ?"
        )
        params.append(limit)

        rows = conn.execute(sql, params).fetchall()

        return [
            {
                "id": row[0],
                "session_id": row[1],
                "role": row[2],
                "content": row[3],
                "timestamp": row[4],
            }
            for row in rows
        ]
