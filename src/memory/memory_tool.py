"""Elution Memory Tool — 记忆工具接口层.

对标 Hermes memory_tool,作为 agent tool 暴露给模型调用.

核心设计:
1. 统一入口: execute(params) 接收动作参数,路由到 add/replace/remove/batch
2. 标准化返回: {status, target, chars, limit, entries, message}
3. 满额策略: status="full" 时列出当前 entries,供模型决定删除哪些
4. 目标分离: "memory" (环境笔记) 和 "user" (用户画像) 独立存储

参数格式:
    params = {
        "action": "add" | "replace" | "remove" | "batch",
        "target": "memory" | "user",  # 默认 "memory"
        "content": "......",            # add/replace 必需
        "old_text": "...",            # replace/remove 必需
        "operations": [...],          # batch 必需
    }
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from .memory_store import MemoryStore, ENTRY_DELIMITER

logger = logging.getLogger(__name__)

# 默认字符限制
DEFAULT_MEMORY_LIMIT = 2200
DEFAULT_USER_LIMIT = 1375


class MemoryTool:
    """记忆工具 — 作为 agent tool 暴露给模型调用.

    使用方式:
        tool = MemoryTool(memory_dir="/path/to/memory")
        result = tool.execute({"action": "add", "target": "memory", "content": "新条目"})

    Args:
        memory_dir: 记忆文件存储目录,默认为 ~/.elution/memory
        limits: 自定义字符限制,如 {"memory": 2200, "user": 1375}
    """

    def __init__(self, memory_dir: Optional[str] = None, limits: Optional[Dict[str, int]] = None):
        """初始化记忆工具.

        Args:
            memory_dir: 记忆文件存储目录
            limits: 自定义字符限制字典
        """
        if limits is None:
            limits = {}

        memory_dir = memory_dir or str(Path.home() / ".elution" / "memory")

        self.store = MemoryStore(
            memory_dir=memory_dir,
            memory_char_limit=limits.get("memory", DEFAULT_MEMORY_LIMIT),
            user_char_limit=limits.get("user", DEFAULT_USER_LIMIT),
        )

    def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """执行记忆操作,支持单操作和批量操作.

        参数格式:
            - action (必需): "add" | "replace" | "remove" | "batch"
            - target (可选): "memory" | "user", 默认 "memory"
            - content: 条目内容 (add/replace 必需)
            - old_text: 唯一标识子串 (replace/remove 必需)
            - operations: 批量操作数组 (batch 必需)

        返回格式:
            {
                "status": "ok" | "error" | "full",
                "target": "memory" | "user",
                "chars": 当前字符数,
                "limit": 字符上限,
                "entries": [...],  # 仅在 full 状态时列出所有条目
                "message": 操作描述,
            }

        Args:
            params: 操作参数字典

        Returns:
            标准化操作结果
        """
        action = (params.get("action") or "").strip().lower()
        target = params.get("target", "memory")

        if target not in ("memory", "user"):
            return self._error_result(target, f"Invalid target '{target}'. Must be 'memory' or 'user'.")

        # 批量操作路径
        if action == "batch":
            operations = params.get("operations")
            if not isinstance(operations, list):
                operations = []
            return self._batch(target, operations)

        # 单操作路径
        if action == "add":
            return self._single_add(target, params.get("content", ""))
        elif action == "replace":
            return self._single_replace(target, params.get("old_text", ""), params.get("content", ""))
        elif action == "remove":
            return self._single_remove(target, params.get("old_text", ""))
        else:
            return self._error_result(target, f"Unknown action '{action}'. Use add/replace/remove/batch.")

    def _single_add(self, target: str, content: str) -> Dict[str, Any]:
        """单条添加操作.

        Args:
            target: 目标名称
            content: 条目内容

        Returns:
            标准化结果
        """
        result = self.store.add(target=target, content=content)
        return self._normalize(result, target, "Added entry")

    def _single_replace(self, target: str, old_text: str, content: str) -> Dict[str, Any]:
        """单条替换操作.

        Args:
            target: 目标名称
            old_text: 要查找的旧文本子串
            content: 新条目内容

        Returns:
            标准化结果
        """
        result = self.store.replace(target=target, old_text=old_text, new_content=content)
        return self._normalize(result, target, "Entry replaced")

    def _single_remove(self, target: str, old_text: str) -> Dict[str, Any]:
        """单条删除操作.

        Args:
            target: 目标名称
            old_text: 要查找的旧文本子串

        Returns:
            标准化结果
        """
        result = self.store.remove(target=target, old_text=old_text)
        return self._normalize(result, target, "Entry removed")

    def _batch(self, target: str, operations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """批量操作.

        原子性: 所有操作要么全部应用,要么全部回滚.
        预算: 只对最终结果做一次字符检查.

        Args:
            target: 目标名称
            operations: 操作列表 [{action, content?, old_text?}, ...]

        Returns:
            标准化结果
        """
        if not operations:
            return self._error_result(target, "operations list is empty.")

        result = self.store.batch_operations(target=target, operations=operations)
        return self._normalize(result, target, f"Batch applied ({len(operations)} ops)")

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------

    def _get_limit(self, target: str) -> int:
        """获取目标当前字符上限(实时读取,支持动态 set_limit).

        Args:
            target: 目标名称

        Returns:
            当前字符上限
        """
        return self.store._char_limit(target)

    def _get_chars(self, target: str, entries: List[str]) -> int:
        """计算条目列表的字符数.

        Args:
            target: 目标名称(保留参数,当前未使用)
            entries: 条目列表

        Returns:
            字符总数 (含分隔符)
        """
        if not entries:
            return 0
        return len(ENTRY_DELIMITER.join(entries))

    def _normalize(self, result: Dict[str, Any], target: str, success_message: str) -> Dict[str, Any]:
        """将 MemoryStore 的原始响应标准化为工具返回格式.

        标准化规则:
        1. success=True → status="ok" (使用标准化消息)
        2. 错误信息含 "exceed"/"limit" → status="full" (带 entries 列表)
        3. 其他失败 → status="error"

        Args:
            result: MemoryStore 原始响应
            target: 目标名称
            success_message: 成功时的标准化消息

        Returns:
            标准化结果字典
        """
        is_success = result.get("success", False)
        limit = self._get_limit(target)

        if is_success:
            entries = result.get("current_entries", [])
            return {
                "status": "ok",
                "target": target,
                "chars": self._get_chars(target, entries),
                "limit": limit,
                "message": success_message,
            }

        # 失败: 判断是 "满额" 还是 "错误"
        error_msg = result.get("error", "")
        current_entries = result.get("current_entries", [])
        chars = self.store._char_count(target)

        # 检测是否因为超限导致失败
        if "exceed" in error_msg.lower() or "limit" in error_msg.lower():
            # 满额: 返回 entries 列表供模型决定删除哪些
            return {
                "status": "full",
                "target": target,
                "chars": chars,
                "limit": limit,
                "entries": current_entries,
                "message": error_msg,
            }
        else:
            return self._error_result(target, error_msg)

    def _error_result(self, target: str, error: str) -> Dict[str, Any]:
        """构建错误结果.

        Args:
            target: 目标名称
            error: 错误描述

        Returns:
            错误结果字典
        """
        return {
            "status": "error",
            "target": target,
            "chars": self.store._char_count(target),
            "limit": self._get_limit(target),
            "message": error,
        }
