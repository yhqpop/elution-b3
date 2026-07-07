"""Elution Memory Manager — 记忆管理器适配层。

桥接 agent_loop ↔ memory_store，提供 agent_loop 期望的接口:
  - prefetch(user_message) → 检索相关记忆
  - sync(user_message, agent_reply) → 同步记忆
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from .memory_store import MemoryStore

logger = logging.getLogger(__name__)


class MemoryManager:
    """记忆管理器 — agent_loop 使用的接口。

    Args:
        memory_dir: 记忆存储目录
    """

    def __init__(self, memory_dir: Optional[str] = None):
        self.store = MemoryStore(
            memory_dir=memory_dir or str(Path.home() / ".elution" / "memory"),
        )

    def prefetch(self, user_message: str) -> Optional[str]:
        """检索与用户消息相关的记忆。

        Args:
            user_message: 用户输入

        Returns:
            相关记忆文本,无则返回 None
        """
        try:
            snapshot = self.store.get_snapshot()
            parts = []
            for target, content in snapshot.items():
                if content.strip():
                    parts.append(f"[{target}]\n{content}")
            if parts:
                return "\n\n".join(parts)
        except Exception as e:
            logger.warning("Memory prefetch failed: %s", e)
        return None

    def sync(self, user_message: str, agent_reply: str) -> None:
        """同步对话到长期记忆。

        策略：
        - 检测用户身份/偏好声明 → 写入 user 目标（跨会话持久化）
        - 其他对话 → 写入 memory 目标（会话记录）

        Args:
            user_message: 用户输入
            agent_reply: 智能体回复
        """
        try:
            # 检测用户身份/偏好声明模式
            identity_patterns = [
                "我叫", "我是", "我的名字", "我是一名", "我是一个",
                "my name is", "i am a", "i'm a", "i'm ",
                "我从事", "我工作于", "我的职业",
                "我偏好", "我喜欢", "我希望", "请记住",
                "i prefer", "i like", "remember", "please remember",
            ]
            user_lower = user_message.lower()
            is_identity = any(
                p.lower() in user_lower
                for p in identity_patterns
            )

            if is_identity:
                # 用户身份信息 → 写入 user 目标
                # 精简格式：只保留关键事实，不存完整对话
                content = f"{user_message.strip()}"
                if len(content) < len(user_message):
                    content = user_message.strip()[:200]
                result = self.store.add(target="user", content=content)
                if not result.get("success"):
                    # user 满了，尝试清理后重试
                    logger.warning("User memory full: %s", result.get("error", ""))
            else:
                # 普通对话 → 写入 memory 目标
                entry = f"Q: {user_message[:200]}\nA: {agent_reply[:500]}"
                self.store.add(target="memory", content=entry)
        except Exception as e:
            logger.warning("Memory sync failed: %s", e)

    def add(self, target: str, content: str) -> Dict[str, Any]:
        """添加记忆条目。"""
        return self.store.add(target=target, content=content)

    def replace(self, target: str, old_text: str, new_content: str) -> Dict[str, Any]:
        """替换记忆条目。"""
        return self.store.replace(target=target, old_text=old_text, new_content=new_content)

    def remove(self, target: str, old_text: str) -> Dict[str, Any]:
        """删除记忆条目。"""
        return self.store.remove(target=target, old_text=old_text)

    def get_usage(self) -> Dict[str, Dict[str, Any]]:
        """获取记忆使用统计。"""
        return self.store.get_usage()

    def get_snapshot(self) -> Dict[str, str]:
        """获取当前记忆快照。"""
        return self.store.get_snapshot()
