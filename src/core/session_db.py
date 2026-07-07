"""Elution SessionDB — 会话数据库模块。

对标 Hermes session_search 工具,实现基于 SQLite + FTS5 的会话存储与全文检索。

核心设计:
  SessionDB:       SQLite + FTS5 会话数据库,提供 CRUD 与全文搜索
  支持四种查询模式:
    - DISCOVERY:  FTS5 全文搜索,返回匹配的 sessions (含 snippet, bookend)
    - SCROLL:     窗口滚动,返回指定消息周围的上下文
    - READ:       完整 session dump (first 20 + last 10)
    - BROWSE:     按时间返回最近 sessions

数据库结构:
  sessions 表: 会话元数据 (id, title, source, created_at, updated_at, message_count, profile)
  messages 表: 消息记录 (id, session_id, role, content, created_at)
  messages_fts: FTS5 虚拟表,对 content + role 建全文索引
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


# ============================================================================
# 常量
# ============================================================================

# 滚动窗口默认大小
DEFAULT_SCROLL_WINDOW = 5

# 浏览默认数量
DEFAULT_BROWSE_LIMIT = 10

# 搜索默认数量
DEFAULT_SEARCH_LIMIT = 3

# READ 模式头部消息数
READ_HEAD_LIMIT = 20

# READ 模式尾部消息数
READ_TAIL_LIMIT = 10

# Bookend 前/后消息数
BOOKEND_COUNT = 3


# ============================================================================
# SessionDB
# ============================================================================

class SessionDB:
    """会话数据库

    使用 SQLite + FTS5 实现会话存储与全文检索。

    Args:
        db_path: 数据库路径。使用 ":memory:" 创建内存数据库。
    """

    def __init__(self, db_path: str = ":memory:"):
        """初始化会话数据库。

        Args:
            db_path: 数据库文件路径,默认为内存数据库。
        """
        self._db_path: str = db_path
        self._conn: Optional[sqlite3.Connection] = None
        self._connect()
        self.create_tables()

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _connect(self):
        """建立数据库连接。"""
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.row_factory = sqlite3.Row

    def _now(self) -> str:
        """返回当前 UTC ISO 时间戳。"""
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")

    def _row_to_dict(self, row: sqlite3.Row) -> dict:
        """将 sqlite3.Row 转为字典。"""
        return dict(row) if row else {}

    # ------------------------------------------------------------------
    # 表结构
    # ------------------------------------------------------------------

    def create_tables(self):
        """创建 sessions, messages 表和 FTS5 虚拟表。"""
        cursor = self._conn.cursor()

        # 会话元数据表
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                title TEXT DEFAULT '',
                source TEXT DEFAULT 'cli',
                created_at TIMESTAMP NOT NULL,
                updated_at TIMESTAMP NOT NULL,
                message_count INTEGER DEFAULT 0,
                profile TEXT DEFAULT 'default'
            )
        """)

        # 消息记录表
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(session_id)
                    ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL DEFAULT '',
                created_at TIMESTAMP NOT NULL
            )
        """)

        # FTS5 全文索引虚拟表
        cursor.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                content, role,
                content='messages',
                content_rowid='id'
            )
        """)

        # 触发器: 插入消息时自动更新 FTS5 索引
        cursor.execute("""
            CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages
            BEGIN
                INSERT INTO messages_fts(rowid, content, role)
                VALUES (NEW.id, NEW.content, NEW.role);
            END
        """)

        # 触发器: 更新消息时自动更新 FTS5 索引
        cursor.execute("""
            CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE ON messages
            BEGIN
                INSERT INTO messages_fts(messages_fts, rowid, content, role)
                VALUES ('delete', OLD.id, OLD.content, OLD.role);
                INSERT INTO messages_fts(rowid, content, role)
                VALUES (NEW.id, NEW.content, NEW.role);
            END
        """)

        # 触发器: 删除消息时自动移除 FTS5 索引
        cursor.execute("""
            CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages
            BEGIN
                INSERT INTO messages_fts(messages_fts, rowid, content, role)
                VALUES ('delete', OLD.id, OLD.content, OLD.role);
            END
        """)

        # 消息计数更新触发器: 插入后
        cursor.execute("""
            CREATE TRIGGER IF NOT EXISTS msg_count_ai AFTER INSERT ON messages
            BEGIN
                UPDATE sessions
                SET message_count = message_count + 1,
                    updated_at = NEW.created_at
                WHERE session_id = NEW.session_id;
            END
        """)

        # 消息计数更新触发器: 删除后
        cursor.execute("""
            CREATE TRIGGER IF NOT EXISTS msg_count_ad AFTER DELETE ON messages
            BEGIN
                UPDATE sessions
                SET message_count = message_count - 1,
                    updated_at = COALESCE((SELECT MAX(created_at) FROM messages
                                  WHERE session_id = OLD.session_id),
                                  (SELECT created_at FROM sessions WHERE session_id = OLD.session_id))
                WHERE session_id = OLD.session_id;
            END
        """)

        # 消息索引: 加速按 session 查询
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_session
            ON messages(session_id, id)
        """)

        # 会话索引: 加速按 profile 查询
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_sessions_profile
            ON sessions(profile)
        """)

        # 会话索引: 加速按更新时间排序
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_sessions_updated
            ON sessions(updated_at DESC)
        """)

        self._conn.commit()

    # ------------------------------------------------------------------
    # 基础 CRUD
    # ------------------------------------------------------------------

    def insert_session(
        self,
        session_id: str,
        title: str = "",
        source: str = "cli",
        profile: str = "default",
    ) -> str:
        """创建 session,返回 session_id。

        Args:
            session_id: 会话唯一标识
            title: 会话标题
            source: 来源 ('cli', 'telegram', 'discord', 'slack')
            profile: 配置文件名

        Returns:
            创建的 session_id
        """
        now = self._now()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO sessions
                (session_id, title, source, created_at, updated_at, message_count, profile)
            VALUES (?, ?, ?, ?, ?, 0, ?)
            """,
            (session_id, title, source, now, now, profile),
        )
        self._conn.commit()
        return session_id

    def insert_message(
        self, session_id: str, role: str, content: str
    ) -> int:
        """插入消息并自动更新 FTS5 索引,返回 message id。

        Args:
            session_id: 所属会话
            role: 消息角色 ('user', 'assistant', 'tool')
            content: 消息内容

        Returns:
            新消息的自增 id
        """
        now = self._now()
        cursor = self._conn.execute(
            """
            INSERT INTO messages (session_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (session_id, role, content, now),
        )
        self._conn.commit()
        return cursor.lastrowid

    # ------------------------------------------------------------------
    # DISCOVERY 模式 — FTS5 全文搜索
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        limit: int = 3,
        sort: str = "newest",
        profile: str | None = None,
    ) -> list[dict]:
        """FTS5 全文检索

        使用 FTS5 虚拟表进行全文搜索,返回匹配的 sessions 列表。
        每条结果包含: session_id, title, when, source, snippet,
        bookend_start (前 3 条消息), bookend_end (后 3 条消息),
        messages (命中消息 ±window 上下文), match_message_id,
        messages_before, messages_after。

        Args:
            query: FTS5 搜索查询字符串
            limit: 最大返回结果数
            sort: 排序方式 ('newest', 'oldest', 'relevance')
            profile: 可选,按 profile 过滤

        Returns:
            匹配的 sessions 列表
        """
        if not query.strip():
            return []

        # 决定排序方式
        if sort == "oldest":
            order_clause = "ORDER BY m.created_at ASC"
        else:
            # 'newest' 和 'relevance' 都按相关性排序,FTS5 rank 默认
            order_clause = "ORDER BY rank"

        # 构建 profile 过滤
        profile_filter = ""
        params: list[Any] = [query]

        if profile:
            profile_filter = "AND s.profile = ?"
            params.append(profile)

        params.append(limit)

        sql = f"""
            SELECT DISTINCT
                s.session_id,
                s.title,
                s.updated_at AS "when",
                s.source,
                m.id AS match_message_id,
                s.message_count
            FROM messages_fts
            JOIN messages m ON m.id = messages_fts.rowid
            JOIN sessions s ON s.session_id = m.session_id
            WHERE messages_fts MATCH ? {profile_filter}
            {order_clause}
            LIMIT ?
        """

        rows = self._conn.execute(sql, params).fetchall()

        results: list[dict] = []
        for row in rows:
            session_id = row["session_id"]
            match_msg_id = row["match_message_id"]
            session = self._build_search_result(session_id, match_msg_id)
            if session:
                results.append(session)

        return results

    def _build_search_result(
        self, session_id: str, match_message_id: int
    ) -> dict | None:
        """构建单条搜索结果的完整结构。

        Args:
            session_id: 会话 ID
            match_message_id: 命中消息的 ID

        Returns:
            搜索结果字典
        """
        # 获取会话元数据
        session_row = self._conn.execute(
            "SELECT * FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()

        if not session_row:
            return None

        s = self._row_to_dict(session_row)

        # 生成 FTS5 snippet
        snippet = self._get_snippet(session_id, match_message_id)

        # Bookend: 前 3 条 + 后 3 条
        bookend_start = self._get_bookend(session_id, "start", BOOKEND_COUNT)
        bookend_end = self._get_bookend(session_id, "end", BOOKEND_COUNT)

        # 命中消息上下文 ±5
        window = DEFAULT_SCROLL_WINDOW
        messages_before_list = self._conn.execute(
            """
            SELECT id, role, content, created_at FROM messages
            WHERE session_id = ? AND id < ?
            ORDER BY id DESC LIMIT ?
            """,
            (session_id, match_message_id, window),
        ).fetchall()
        # 反转回时间顺序
        messages_before_list = list(reversed(messages_before_list))

        messages_after_list = self._conn.execute(
            """
            SELECT id, role, content, created_at FROM messages
            WHERE session_id = ? AND id > ?
            ORDER BY id ASC LIMIT ?
            """,
            (session_id, match_message_id, window),
        ).fetchall()

        # 命中消息本身
        match_msg = self._conn.execute(
            "SELECT id, role, content, created_at FROM messages WHERE id = ?",
            (match_message_id,),
        ).fetchone()

        # 拼接完整上下文
        context_messages: list[dict] = []
        context_messages.extend([self._msg_to_dict(m) for m in messages_before_list])
        if match_msg:
            context_messages.append(self._msg_to_dict(match_msg))
        context_messages.extend([self._msg_to_dict(m) for m in messages_after_list])

        return {
            "session_id": session_id,
            "title": s["title"],
            "when": s["updated_at"],
            "source": s["source"],
            "snippet": snippet,
            "bookend_start": bookend_start,
            "bookend_end": bookend_end,
            "messages": context_messages,
            "match_message_id": match_message_id,
            "messages_before": len(messages_before_list),
            "messages_after": len(messages_after_list),
        }

    def _get_snippet(self, session_id: str, message_id: int) -> str:
        """获取 FTS5 高亮 snippet。

        Args:
            session_id: 会话 ID
            message_id: 消息 ID

        Returns:
            摘要字符串
        """
        msg = self._conn.execute(
            "SELECT content FROM messages WHERE id = ?",
            (message_id,),
        ).fetchone()
        if not msg:
            return ""
        content = msg["content"]
        # 截取前 120 字符作为 snippet
        if len(content) > 120:
            return content[:120].rstrip() + "..."
        return content

    def _get_bookend(
        self, session_id: str, direction: str, count: int
    ) -> list[dict]:
        """获取会话头尾消息 (bookend)。

        Args:
            session_id: 会话 ID
            direction: 'start' 取前 N 条, 'end' 取后 N 条
            count: 消息数量

        Returns:
            消息列表
        """
        order = "ASC" if direction == "start" else "DESC"
        rows = self._conn.execute(
            f"""
            SELECT id, role, content, created_at FROM messages
            WHERE session_id = ?
            ORDER BY id {order}
            LIMIT ?
            """,
            (session_id, count),
        ).fetchall()
        return [self._msg_to_dict(r) for r in rows]

    def _msg_to_dict(self, row: sqlite3.Row) -> dict:
        """将消息行转为字典。"""
        return {
            "id": row["id"],
            "role": row["role"],
            "content": row["content"],
            "when": row["created_at"],
        }

    # ------------------------------------------------------------------
    # SCROLL 模式 — 窗口滚动
    # ------------------------------------------------------------------

    def scroll(
        self,
        session_id: str,
        around_message_id: int,
        window: int = 5,
    ) -> dict:
        """窗口滚动

        返回指定消息周围 ±window 的消息列表。

        Args:
            session_id: 会话 ID
            around_message_id: 中心消息 ID
            window: 前后窗口大小

        Returns:
            滚动结果字典:
            {session_id, messages_before, messages_after, messages}
        """
        # 向前获取
        before = self._conn.execute(
            """
            SELECT id, role, content, created_at FROM messages
            WHERE session_id = ? AND id < ?
            ORDER BY id DESC LIMIT ?
            """,
            (session_id, around_message_id, window),
        ).fetchall()
        before = list(reversed(before))

        # 中心消息
        center = self._conn.execute(
            "SELECT id, role, content, created_at FROM messages WHERE id = ?",
            (around_message_id,),
        ).fetchone()

        # 向后获取
        after = self._conn.execute(
            """
            SELECT id, role, content, created_at FROM messages
            WHERE session_id = ? AND id > ?
            ORDER BY id ASC LIMIT ?
            """,
            (session_id, around_message_id, window),
        ).fetchall()

        # 拼接
        all_msgs: list[dict] = []
        all_msgs.extend([self._msg_to_dict(m) for m in before])
        if center:
            all_msgs.append(self._msg_to_dict(center))
        all_msgs.extend([self._msg_to_dict(m) for m in after])

        return {
            "session_id": session_id,
            "messages_before": len(before),
            "messages_after": len(after),
            "messages": all_msgs,
        }

    # ------------------------------------------------------------------
    # READ 模式 — 完整 session dump
    # ------------------------------------------------------------------

    def read_session(
        self, session_id: str, profile: str | None = None
    ) -> dict:
        """读取完整 session (first 20 + last 10)

        如果消息总数 <= 30,返回全部消息;否则返回前 20 + 后 10。

        Args:
            session_id: 会话 ID
            profile: 可选,校验 profile 是否匹配

        Returns:
            会话完整数据字典
        """
        # 获取会话元数据
        query = "SELECT * FROM sessions WHERE session_id = ?"
        params: list[Any] = [session_id]

        if profile:
            query += " AND profile = ?"
            params.append(profile)

        session_row = self._conn.execute(query, params).fetchone()
        if not session_row:
            return {"error": "session not found", "session_id": session_id}

        s = self._row_to_dict(session_row)
        total = s["message_count"]

        # 获取消息
        if total <= READ_HEAD_LIMIT + READ_TAIL_LIMIT:
            # 消息较少,直接返回全部
            rows = self._conn.execute(
                "SELECT id, role, content, created_at FROM messages "
                "WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        else:
            # 返回 first 20 + last 10
            head = self._conn.execute(
                "SELECT id, role, content, created_at FROM messages "
                "WHERE session_id = ? ORDER BY id ASC LIMIT ?",
                (session_id, READ_HEAD_LIMIT),
            ).fetchall()
            tail = self._conn.execute(
                "SELECT id, role, content, created_at FROM messages "
                "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, READ_TAIL_LIMIT),
            ).fetchall()
            tail = list(reversed(tail))
            rows = head + tail

        return {
            "session_id": session_id,
            "title": s["title"],
            "source": s["source"],
            "when_created": s["created_at"],
            "when_updated": s["updated_at"],
            "message_count": total,
            "profile": s["profile"],
            "messages": [self._msg_to_dict(r) for r in rows],
        }

    # ------------------------------------------------------------------
    # BROWSE 模式 — 最近 sessions
    # ------------------------------------------------------------------

    def browse(
        self, limit: int = 10, profile: str | None = None
    ) -> list[dict]:
        """按时间返回最近 sessions

        Args:
            limit: 最大返回数量
            profile: 可选,按 profile 过滤

        Returns:
            sessions 列表,按更新时间倒序
        """
        query = """
            SELECT session_id, title, source, created_at,
                   updated_at, message_count, profile
            FROM sessions
        """
        params: list[Any] = [limit]

        if profile:
            query += " WHERE profile = ?"
            params.insert(0, profile)

        query += " ORDER BY updated_at DESC LIMIT ?"

        rows = self._conn.execute(query, params).fetchall()
        return [
            {
                "session_id": r["session_id"],
                "title": r["title"],
                "when": r["updated_at"],
                "source": r["source"],
                "message_count": r["message_count"],
                "profile": r["profile"],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------

    def get_session_stats(self, session_id: str) -> dict:
        """获取 session 统计: 消息数、创建时间、最后更新时间。

        Args:
            session_id: 会话 ID

        Returns:
            统计字典,包含 session_id, message_count, created_at, updated_at, title
        """
        row = self._conn.execute(
            "SELECT session_id, title, message_count, created_at, updated_at "
            "FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()

        if not row:
            return {"error": "session not found", "session_id": session_id}

        return self._row_to_dict(row)

    def delete_session(self, session_id: str) -> bool:
        """删除 session 及所有消息。

        Args:
            session_id: 会话 ID

        Returns:
            True 表示成功删除, False 表示 session 不存在
        """
        # 先检查是否存在
        exists = self._conn.execute(
            "SELECT 1 FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()

        if not exists:
            return False

        # 删除消息 (触发外键 CASCADE + FTS5 删除触发器)
        self._conn.execute(
            "DELETE FROM messages WHERE session_id = ?",
            (session_id,),
        )

        # 删除 session
        self._conn.execute(
            "DELETE FROM sessions WHERE session_id = ?",
            (session_id,),
        )

        self._conn.commit()
        return True

    def count_sessions(self, profile: str | None = None) -> int:
        """统计 session 数量。

        Args:
            profile: 可选,按 profile 过滤

        Returns:
            session 总数
        """
        if profile:
            row = self._conn.execute(
                "SELECT COUNT(*) as cnt FROM sessions WHERE profile = ?",
                (profile,),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(*) as cnt FROM sessions"
            ).fetchone()

        return row["cnt"] if row else 0

    def close(self):
        """关闭数据库连接。"""
        if self._conn:
            self._conn.close()
            self._conn = None
