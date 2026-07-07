"""Elution SessionDB Tool — 会话数据库工具接口层。

对标 Hermes session_search 工具,作为 agent tool 暴露给模型调用。

核心设计:
1. 统一入口: execute(params) 接收查询参数,路由到四种模式
   - DISCOVERY:  有 query 参数 -> FTS5 全文搜索
   - SCROLL:     有 session_id + around_message_id -> 窗口滚动
   - READ:       仅有 session_id -> 完整 session dump
   - BROWSE:     无参数 -> 最近 sessions 列表
2. 标准化返回: 每种模式返回结构化的结果字典
3. 参数校验: 对各模式做参数完整性校验
4. 错误处理: 统一返回 {error, message} 格式

参数格式:
    params = {
        "query": "搜索关键词",           # DISCOVERY 模式需要
        "limit": 3,                    # 返回数量限制
        "sort": "newest",              # 排序方式 ('newest', 'oldest', 'relevance')
        "session_id": "sess_xxx",      # SCROLL/READ 模式需要
        "around_message_id": 123,      # SCROLL 模式需要
        "window": 5,                   # SCROLL 窗口大小
        "role_filter": "assistant",    # 可选,按角色过滤消息
        "profile": "default",          # 可选,按 profile 过滤
    }
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from .session_db import SessionDB

logger = logging.getLogger(__name__)


class SessionDBTool:
    """会话数据库工具 — 作为 agent tool 暴露给模型调用。

    使用方式:
        db = SessionDB(db_path="/path/to/sessions.db")
        tool = SessionDBTool(db)
        result = tool.execute({"query": "python 装饰器"})
        result = tool.execute({"session_id": "sess_xxx"})
        result = tool.execute({"session_id": "sess_xxx", "around_message_id": 5})
        result = tool.execute({})  # browse 模式

    Args:
        session_db: SessionDB 数据库实例
    """

    def __init__(self, session_db: SessionDB):
        """初始化 SessionDB 工具。

        Args:
            session_db: SessionDB 实例
        """
        self.db = session_db

    def execute(self, params: dict) -> dict:
        """执行 session 查询操作。

        根据参数自动路由到四种模式:
        - DISCOVERY:  有 query -> FTS5 搜索
        - SCROLL:     有 session_id + around_message_id -> 窗口滚动
        - READ:       仅有 session_id -> 完整 session
        - BROWSE:     无关键参数 -> 浏览最近 sessions

        Args:
            params: 查询参数字典

        Returns:
            查询结果字典
        """
        query = params.get("query")
        session_id = params.get("session_id")
        around_message_id = params.get("around_message_id")
        limit = params.get("limit", 3)
        sort = params.get("sort", "newest")
        window = params.get("window", 5)
        profile = params.get("profile")
        role_filter = params.get("role_filter")

        # --- DISCOVERY 模式: 有 query 参数 ---
        if query:
            return self._discover(
                query=query,
                limit=limit,
                sort=sort,
                profile=profile,
                role_filter=role_filter,
            )

        # --- SCROLL 模式: session_id + around_message_id ---
        if session_id and around_message_id is not None:
            return self._scroll(
                session_id=session_id,
                around_message_id=int(around_message_id),
                window=window,
                role_filter=role_filter,
            )

        # --- READ 模式: 仅有 session_id ---
        if session_id:
            return self._read(
                session_id=session_id,
                profile=profile,
                role_filter=role_filter,
            )

        # --- BROWSE 模式: 无关键参数 ---
        return self._browse(
            limit=limit,
            profile=profile,
        )

    def _discover(
        self,
        query: str,
        limit: int,
        sort: str,
        profile: Optional[str],
        role_filter: Optional[str],
    ) -> dict:
        """DISCOVERY 模式 — FTS5 全文搜索。

        Args:
            query: 搜索关键词
            limit: 结果数量
            sort: 排序方式
            profile: profile 过滤
            role_filter: 角色过滤

        Returns:
            {"mode": "discovery", "results": [...], "count": N}
        """
        results = self.db.search(query, limit=limit, sort=sort, profile=profile)

        # 应用角色过滤
        if role_filter:
            for r in results:
                r["messages"] = [
                    m for m in r["messages"] if m.get("role") == role_filter
                ]

        return {
            "mode": "discovery",
            "query": query,
            "results": results,
            "count": len(results),
        }

    def _scroll(
        self,
        session_id: str,
        around_message_id: int,
        window: int,
        role_filter: Optional[str],
    ) -> dict:
        """SCROLL 模式 — 窗口滚动。

        Args:
            session_id: 会话 ID
            around_message_id: 中心消息 ID
            window: 前后窗口大小
            role_filter: 角色过滤

        Returns:
            {"mode": "scroll", "session_id": "...", "messages": [...], ...}
        """
        result = self.db.scroll(session_id, around_message_id, window=window)

        # 应用角色过滤
        if role_filter:
            result["messages"] = [
                m for m in result["messages"] if m.get("role") == role_filter
            ]

        return {
            "mode": "scroll",
            "session_id": session_id,
            "around_message_id": around_message_id,
            "window": window,
            "messages_before": result["messages_before"],
            "messages_after": result["messages_after"],
            "messages": result["messages"],
        }

    def _read(
        self,
        session_id: str,
        profile: Optional[str],
        role_filter: Optional[str],
    ) -> dict:
        """READ 模式 — 完整 session dump。

        Args:
            session_id: 会话 ID
            profile: profile 过滤
            role_filter: 角色过滤

        Returns:
            {"mode": "read", "session_id": "...", "messages": [...], ...}
        """
        result = self.db.read_session(session_id, profile=profile)

        # 检查是否有错误
        if "error" in result:
            return {
                "mode": "read",
                "session_id": session_id,
                "error": result["error"],
            }

        # 应用角色过滤
        messages = result.get("messages", [])
        if role_filter:
            messages = [m for m in messages if m.get("role") == role_filter]

        return {
            "mode": "read",
            "session_id": session_id,
            "title": result.get("title", ""),
            "source": result.get("source", ""),
            "when_created": result.get("when_created", ""),
            "when_updated": result.get("when_updated", ""),
            "message_count": result.get("message_count", 0),
            "profile": result.get("profile", ""),
            "messages": messages,
        }

    def _browse(
        self,
        limit: int,
        profile: Optional[str],
    ) -> dict:
        """BROWSE 模式 — 浏览最近 sessions。

        Args:
            limit: 返回数量
            profile: profile 过滤

        Returns:
            {"mode": "browse", "sessions": [...], "count": N}
        """
        sessions = self.db.browse(limit=limit, profile=profile)
        return {
            "mode": "browse",
            "sessions": sessions,
            "count": len(sessions),
        }
