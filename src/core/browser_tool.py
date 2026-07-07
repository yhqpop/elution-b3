"""Elution 浏览器工具接口 — Browser Tool Interface.

封装 BrowserEngine 为标准工具接口,提供 execute(params) 统一入口.

与 Hermes browser_tool 对标,支持所有 SUPPORTED_ACTIONS 操作.

示例:
    tool = BrowserTool(headless=True, timeout=30)
    result = tool.execute({"action": "navigate", "url": "https://example.com"})
    session_id = result["session_id"]
    snap = tool.execute({"action": "snapshot", "task_id": session_id})
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from src.core.browser import BrowserEngine, SUPPORTED_ACTIONS

logger = logging.getLogger(__name__)

# ============================================================================
# 常量
# ============================================================================

TOOL_NAME: str = "browser"
"""工具名称."""

TOOL_DESCRIPTION: str = (
    "Browser automation tool — navigate, snapshot, click, type_text, "
    "screenshot, get_console, close. Supports headless Chrome via CDP "
    "or simulated mode for testing."
)
"""工具描述."""

TOOL_PARAMS: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": SUPPORTED_ACTIONS,
            "description": "Browser action to perform",
        },
        "url": {
            "type": "string",
            "description": "URL to navigate to (required for navigate)",
        },
        "task_id": {
            "type": "string",
            "description": "Session ID for most operations",
        },
        "selector": {
            "type": "string",
            "description": "Element selector (e.g. @e1, @e5)",
        },
        "text": {
            "type": "string",
            "description": "Text to type into element",
        },
    },
    "required": ["action"],
}
"""工具参数 JSON Schema."""


# ============================================================================
# 浏览器工具
# ============================================================================


class BrowserTool:
    """浏览器自动化工具.

    提供 execute(params) 统一入口,内部调用 BrowserEngine.

    Args:
        headless: 无头模式 (默认 True)
        timeout: 超时秒数 (默认 30)

    示例:
        tool = BrowserTool()
        r = tool.execute({"action": "navigate", "url": "https://example.com"})
        snap = tool.execute({"action": "snapshot", "task_id": r["session_id"]})
    """

    def __init__(self, headless: bool = True, timeout: int = 30) -> None:
        """初始化浏览器工具.

        Args:
            headless: 无头模式
            timeout: 超时秒数
        """
        self.engine = BrowserEngine(headless=headless, timeout=timeout)
        self.name = TOOL_NAME
        self.description = TOOL_DESCRIPTION

    def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """执行浏览器操作.

        Args:
            params: 操作参数字典,必须包含 action 字段

        Returns:
            操作结果字典

        Raises:
            ValueError: action 不支持或参数缺失
        """
        action = params.get("action")
        if not action:
            raise ValueError("'action' is required")
        if action not in SUPPORTED_ACTIONS:
            raise ValueError(f"不支持的操作: '{action}', 支持: {SUPPORTED_ACTIONS}")

        try:
            result = self._dispatch(action, params)
            logger.info("Browser action '%s' completed", action)
            return result
        except (KeyError, ValueError, RuntimeError) as e:
            logger.error("Browser action '%s' failed: %s", action, e)
            raise

    @property
    def schema(self) -> Dict[str, Any]:
        """返回工具 JSON Schema."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": TOOL_PARAMS,
        }

    def _dispatch(
        self, action: str, params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """分发操作到对应引擎方法.

        Args:
            action: 操作名称
            params: 完整参数

        Returns:
            操作结果

        Raises:
            ValueError: 参数缺失
        """
        task_id = params.get("task_id")

        if action == "navigate":
            url = params.get("url")
            if not url:
                raise ValueError("'url' is required for navigate")
            session = self.engine.navigate(url)
            return {
                "success": True,
                "session_id": session.session_id,
                "url": session.url,
                "title": session.title,
                "snapshot": session.snapshot,
            }

        elif action == "snapshot":
            if not task_id:
                raise ValueError("'task_id' is required for snapshot")
            snap = self.engine.snapshot(task_id)
            return {
                "success": True,
                "snapshot": snap,
                "session_id": task_id,
            }

        elif action == "click":
            if not task_id:
                raise ValueError("'task_id' is required for click")
            selector = params.get("selector")
            if not selector:
                raise ValueError("'selector' is required for click")
            result = self.engine.click(task_id, selector)
            return result

        elif action == "type_text":
            if not task_id:
                raise ValueError("'task_id' is required for type_text")
            selector = params.get("selector")
            if not selector:
                raise ValueError("'selector' is required for type_text")
            text = params.get("text")
            if text is None:
                raise ValueError("'text' is required for type_text")
            result = self.engine.type_text(task_id, selector, text)
            return result

        elif action == "screenshot":
            if not task_id:
                raise ValueError("'task_id' is required for screenshot")
            result = self.engine.screenshot(task_id)
            return result

        elif action == "get_console":
            if not task_id:
                raise ValueError("'task_id' is required for get_console")
            logs = self.engine.get_console(task_id)
            return {
                "success": True,
                "logs": logs,
                "session_id": task_id,
            }

        elif action == "close":
            if not task_id:
                raise ValueError("'task_id' is required for close")
            result = self.engine.close(task_id)
            return result

        elif action == "close_all":
            result = self.engine.close_all()
            return {
                "success": True,
                "closed_count": result["closed_count"],
                "session_ids": result["session_ids"],
            }

        else:
            raise ValueError(f"未知操作: {action}")
