"""Elution 会话持久化模块 — 会话状态序列化/反序列化。

逆向自 Hermes session_store.py + conversation_session.py。

核心设计:
1. 会话状态快照: conversation_history + compressor_state + metadata
2. 磁盘持久化: JSON 格式,原子写入 (~ 后缀临时文件 → os.replace)
3. 会话目录结构: ~/.elution/sessions/<session_id>/
   - state.json — 当前状态快照
   - history.jsonl — 追加式历史记录 (每轮一行)
   - metadata.json — 会话元数据
4. 恢复策略:
   - 加载最近状态快照
   - 回放增量历史记录
   - 重建压缩器状态

用法:
    session = SessionManager()
    session_id = session.create(title="研究任务")
    session.save(session_id, agent_loop)
    # ... 下次启动
    agent_loop = SessionManager.resume(session_id, llm_client, config)
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# 会话目录结构
SESSION_DIR_DEFAULT = Path.home() / ".elution" / "sessions"

# 最大保存的历史消息数 (防止文件无限增长)
MAX_HISTORY_MESSAGES = 500

# 自动保存间隔 (轮次数)
AUTO_SAVE_INTERVAL = 10


class SessionMetadata:
    """会话元数据。

    Attributes:
        session_id: 会话唯一标识
        title: 会话标题
        created_at: 创建时间 (ISO 8601)
        last_updated: 最后更新时间 (ISO 8601)
        turn_count: 总轮次数
        message_count: 总消息数
        tags: 用户标签列表
        model_name: 使用的模型名称
    """

    def __init__(
        self,
        session_id: Optional[str] = None,
        title: str = "",
        tags: Optional[List[str]] = None,
        model_name: str = "",
    ):
        self.session_id = session_id or uuid.uuid4().hex[:16]
        self.title = title
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.last_updated = self.created_at
        self.turn_count = 0
        self.message_count = 0
        self.tags = tags or []
        self.model_name = model_name

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "title": self.title,
            "created_at": self.created_at,
            "last_updated": self.last_updated,
            "turn_count": self.turn_count,
            "message_count": self.message_count,
            "tags": self.tags,
            "model_name": self.model_name,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SessionMetadata":
        meta = cls(
            session_id=data.get("session_id", ""),
            title=data.get("title", ""),
            tags=data.get("tags", []),
            model_name=data.get("model_name", ""),
        )
        meta.created_at = data.get("created_at", meta.created_at)
        meta.last_updated = data.get("last_updated", meta.created_at)
        meta.turn_count = data.get("turn_count", 0)
        meta.message_count = data.get("message_count", 0)
        return meta

    def touch(self):
        self.last_updated = datetime.now(timezone.utc).isoformat()


class SessionState:
    """会话状态快照。

    包含恢复会话所需的全部数据:
    - conversation_history: 对话消息列表
    - compressor_summary: 压缩器摘要状态
    - compressor_count: 压缩次数
    - system_prompt: 系统提示缓存

    Attributes:
        history: 对话历史消息列表
        compressor_summary: 上一次的 LLM 摘要文本
        compressor_count: 已执行压缩次数
        system_prompt: 缓存的系统提示
        turn_count: 当前会话轮次数
    """

    def __init__(
        self,
        history: Optional[List[Dict[str, Any]]] = None,
        compressor_summary: str = "",
        compressor_count: int = 0,
        system_prompt: str = "",
        turn_count: int = 0,
    ):
        self.history = history or []
        self.compressor_summary = compressor_summary
        self.compressor_count = compressor_count
        self.system_prompt = system_prompt
        self.turn_count = turn_count

    def to_dict(self) -> Dict[str, Any]:
        return {
            "history": self.history,
            "compressor_summary": self.compressor_summary,
            "compressor_count": self.compressor_count,
            "system_prompt": self.system_prompt,
            "turn_count": self.turn_count,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SessionState":
        return cls(
            history=data.get("history", []),
            compressor_summary=data.get("compressor_summary", ""),
            compressor_count=data.get("compressor_count", 0),
            system_prompt=data.get("system_prompt", ""),
            turn_count=data.get("turn_count", 0),
        )

    def truncate_history(self, max_messages: int = MAX_HISTORY_MESSAGES):
        """截断历史消息,保留最近的 max_messages 条。"""
        if len(self.history) > max_messages:
            logger.info(
                "Truncating session history: %d -> %d messages",
                len(self.history),
                max_messages,
            )
            self.history = self.history[-max_messages:]


class SessionManager:
    """会话管理器 — 创建/保存/恢复/列出处会话。

    目录结构:
        ~/.elution/sessions/
        └── <session_id>/
            ├── state.json      — 当前状态快照 (JSON)
            ├── history.jsonl   — 追加式轮次日志 (每轮一行 JSON)
            └── metadata.json   — 会话元数据

    Args:
        sessions_dir: 会话根目录,默认 ~/.elution/sessions/
    """

    def __init__(self, sessions_dir: Optional[str | Path] = None):
        self.sessions_dir = Path(sessions_dir or SESSION_DIR_DEFAULT)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _session_path(self, session_id: str) -> Path:
        """获取会话目录路径。"""
        sp = self.sessions_dir / session_id
        sp.mkdir(parents=True, exist_ok=True)
        return sp

    def _state_path(self, session_id: str) -> Path:
        return self._session_path(session_id) / "state.json"

    def _history_path(self, session_id: str) -> Path:
        return self._session_path(session_id) / "history.jsonl"

    def _metadata_path(self, session_id: str) -> Path:
        return self._session_path(session_id) / "metadata.json"

    @staticmethod
    def _atomic_write_json(path: Path, data: Dict[str, Any]):
        """原子写入 JSON 文件。"""
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(str(tmp_path), str(path))

    # ------------------------------------------------------------------
    # 创建会话
    # ------------------------------------------------------------------

    def create(
        self,
        title: str = "",
        tags: Optional[List[str]] = None,
        model_name: str = "",
    ) -> str:
        """创建新会话,返回 session_id。

        Args:
            title: 会话标题
            tags: 标签列表
            model_name: 使用的模型名称

        Returns:
            会话 ID (16 位 hex)
        """
        with self._lock:
            session_id = uuid.uuid4().hex[:16]
            meta = SessionMetadata(
                session_id=session_id,
                title=title,
                tags=tags,
                model_name=model_name,
            )
            self._atomic_write_json(self._metadata_path(session_id), meta.to_dict())

            # 初始化空状态
            state = SessionState()
            self._atomic_write_json(self._state_path(session_id), state.to_dict())

            # 初始化空历史文件
            self._history_path(session_id).touch()

            logger.info("Created session %s: %s", session_id, title or "(untitled)")
            return session_id

    # ------------------------------------------------------------------
    # 保存状态
    # ------------------------------------------------------------------

    def save_state(
        self,
        session_id: str,
        state: SessionState,
        truncate: bool = True,
    ) -> None:
        """保存会话状态快照。

        Args:
            session_id: 会话 ID
            state: 会话状态
            truncate: 是否截断超出限制的历史消息
        """
        with self._lock:
            if truncate:
                state.truncate_history()
            self._atomic_write_json(self._state_path(session_id), state.to_dict())
            logger.debug("Saved state for session %s (%d messages)", session_id, len(state.history))

    def append_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_reply: str,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """追加一轮对话到历史日志。

        Args:
            session_id: 会话 ID
            user_message: 用户输入
            assistant_reply: 助手回复
            tool_calls: 本轮使用的工具调用列表 (可选)
        """
        with self._lock:
            turn_entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "user": user_message,
                "assistant": assistant_reply,
                "tool_calls": tool_calls or [],
            }
            history_file = self._history_path(session_id)
            with open(history_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(turn_entry, ensure_ascii=False) + "\n")

            # 更新元数据
            meta_path = self._metadata_path(session_id)
            if meta_path.exists():
                meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
                meta = SessionMetadata.from_dict(meta_data)
                meta.touch()
                meta.turn_count += 1
                meta.message_count += 2  # user + assistant
                self._atomic_write_json(meta_path, meta.to_dict())

    # ------------------------------------------------------------------
    # 恢复会话
    # ------------------------------------------------------------------

    def load_state(self, session_id: str) -> Optional[SessionState]:
        """加载会话状态快照。

        Args:
            session_id: 会话 ID

        Returns:
            会话状态,不存在则返回 None
        """
        state_file = self._state_path(session_id)
        if not state_file.exists():
            logger.warning("No state found for session %s", session_id)
            return None

        try:
            data = json.loads(state_file.read_text(encoding="utf-8"))
            return SessionState.from_dict(data)
        except Exception as e:
            logger.error("Failed to load state for session %s: %s", session_id, e)
            return None

    def load_metadata(self, session_id: str) -> Optional[SessionMetadata]:
        """加载会话元数据。

        Args:
            session_id: 会话 ID

        Returns:
            会话元数据,不存在则返回 None
        """
        meta_file = self._metadata_path(session_id)
        if not meta_file.exists():
            return None

        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            return SessionMetadata.from_dict(data)
        except Exception as e:
            logger.error("Failed to load metadata for session %s: %s", session_id, e)
            return None

    def load_history(
        self,
        session_id: str,
        last_n: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """加载会话历史日志。

        Args:
            session_id: 会话 ID
            last_n: 只加载最近 N 轮 (None = 全部)

        Returns:
            历史轮次列表
        """
        history_file = self._history_path(session_id)
        if not history_file.exists():
            return []

        try:
            lines = history_file.read_text(encoding="utf-8").strip().splitlines()
            entries = []
            for line in lines:
                if line.strip():
                    entries.append(json.loads(line))
            if last_n:
                entries = entries[-last_n:]
            return entries
        except Exception as e:
            logger.error("Failed to load history for session %s: %s", session_id, e)
            return []

    # ------------------------------------------------------------------
    # 会话恢复 → AgentLoop 集成
    # ------------------------------------------------------------------

    def resume_to_loop(
        self,
        session_id: str,
        agent_loop: Any,
    ) -> bool:
        """将会话状态恢复到 AgentLoop 实例。

        恢复内容:
        - conversation_history → agent_loop.conversation_history
        - compressor_summary → agent_loop.compressor._previous_summary
        - compressor_count → agent_loop.compressor.compression_count
        - system_prompt → agent_loop.system_prompt

        Args:
            session_id: 会话 ID
            agent_loop: AgentLoop 实例

        Returns:
            是否成功恢复
        """
        state = self.load_state(session_id)
        if state is None:
            return False

        # 恢复对话历史
        agent_loop.conversation_history = state.history

        # 恢复系统提示
        if state.system_prompt:
            agent_loop.system_prompt = state.system_prompt

        # 恢复压缩器状态
        if hasattr(agent_loop, "compressor") and agent_loop.compressor:
            agent_loop.compressor._previous_summary = state.compressor_summary
            agent_loop.compressor.compression_count = state.compressor_count

        logger.info(
            "Resumed session %s: %d messages, %d compressions",
            session_id,
            len(state.history),
            state.compressor_count,
        )
        return True

    def capture_from_loop(
        self,
        session_id: str,
        agent_loop: Any,
    ) -> SessionState:
        """从 AgentLoop 实例捕获当前状态。

        Args:
            session_id: 会话 ID
            agent_loop: AgentLoop 实例

        Returns:
            会话状态快照
        """
        compressor_summary = ""
        compressor_count = 0

        if hasattr(agent_loop, "compressor") and agent_loop.compressor:
            compressor_summary = getattr(agent_loop.compressor, "_previous_summary", "")
            compressor_count = getattr(agent_loop.compressor, "compression_count", 0)

        state = SessionState(
            history=list(agent_loop.conversation_history),
            compressor_summary=compressor_summary,
            compressor_count=compressor_count,
            system_prompt=agent_loop.system_prompt or "",
            turn_count=len(agent_loop.conversation_history),
        )
        return state

    def save_loop(
        self,
        session_id: str,
        agent_loop: Any,
    ) -> None:
        """保存 AgentLoop 当前状态到磁盘。

        Args:
            session_id: 会话 ID
            agent_loop: AgentLoop 实例
        """
        state = self.capture_from_loop(session_id, agent_loop)
        self.save_state(session_id, state)

    # ------------------------------------------------------------------
    # 会话管理
    # ------------------------------------------------------------------

    def list_sessions(
        self,
        sort_by: str = "last_updated",
        reverse: bool = True,
    ) -> List[Dict[str, Any]]:
        """列出所有会话。

        Args:
            sort_by: 排序字段 (last_updated / created_at / turn_count)
            reverse: 是否倒序 (最新在前)

        Returns:
            会话元数据列表
        """
        sessions = []
        for session_dir in self.sessions_dir.iterdir():
            if not session_dir.is_dir():
                continue
            meta_file = session_dir / "metadata.json"
            if meta_file.exists():
                try:
                    data = json.loads(meta_file.read_text(encoding="utf-8"))
                    sessions.append(data)
                except Exception:
                    continue

        # 排序
        if sort_by in ("last_updated", "created_at", "turn_count"):
            sessions.sort(key=lambda x: x.get(sort_by, ""), reverse=reverse)

        return sessions

    def get_recent_session(self) -> Optional[str]:
        """获取最近使用的会话 ID。

        Returns:
            最近会话 ID,不存在则返回 None
        """
        sessions = self.list_sessions(sort_by="last_updated", reverse=True)
        return sessions[0]["session_id"] if sessions else None

    def delete_session(self, session_id: str) -> bool:
        """删除会话及其所有文件。

        Args:
            session_id: 会话 ID

        Returns:
            是否成功删除
        """
        session_dir = self.sessions_dir / session_id
        if not session_dir.exists():
            return False

        try:
            import shutil
            shutil.rmtree(session_dir)
            logger.info("Deleted session %s", session_id)
            return True
        except Exception as e:
            logger.error("Failed to delete session %s: %s", session_id, e)
            return False

    def update_title(self, session_id: str, title: str) -> bool:
        """更新会话标题。

        Args:
            session_id: 会话 ID
            title: 新标题

        Returns:
            是否成功更新
        """
        meta_file = self._metadata_path(session_id)
        if not meta_file.exists():
            return False

        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            data["title"] = title
            data["last_updated"] = datetime.now(timezone.utc).isoformat()
            self._atomic_write_json(meta_file, data)
            return True
        except Exception as e:
            logger.error("Failed to update title for session %s: %s", session_id, e)
            return False

    def add_tag(self, session_id: str, tag: str) -> bool:
        """给会话添加标签。

        Args:
            session_id: 会话 ID
            tag: 标签

        Returns:
            是否成功添加
        """
        meta_file = self._metadata_path(session_id)
        if not meta_file.exists():
            return False

        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            if "tags" not in data:
                data["tags"] = []
            if tag not in data["tags"]:
                data["tags"].append(tag)
            data["last_updated"] = datetime.now(timezone.utc).isoformat()
            self._atomic_write_json(meta_file, data)
            return True
        except Exception as e:
            logger.error("Failed to add tag for session %s: %s", session_id, e)
            return False
