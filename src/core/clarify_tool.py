"""Elution Clarify Tool — 用户交互工具接口层。

对标 Hermes clarify 工具,作为 agent tool 暴露给模型调用。

核心设计:
1. 统一入口: execute(params) 接收动作参数,路由到 ask/wait/list
   respond/cancel/status
2. 标准化返回: 每种 action 返回结构化的结果字典
3. 参数校验: 对 ask/respond 做参数完整性校验
4. 错误处理: 统一返回 {error, message} 格式

参数格式:
    params = {
        "action": "ask" | "wait" | "list" | "respond" | "cancel" | "status",
        "question": "...",            # ask 需要
        "choices": ["A", "B"],       # ask 可选 (最多 4 个)
        "timeout": 600,              # ask 可选
        "request_id": "...",         # wait/respond/cancel/status 需要
        "answer": "...",             # respond 需要
        "choice_index": 0,           # respond 可选
    }
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from .clarify import (
    ClarifyEngine,
    MODE_MULTIPLE_CHOICE,
    MODE_OPEN_ENDED,
)

logger = logging.getLogger(__name__)

# 支持的 action 列表
SUPPORTED_ACTIONS = ["ask", "wait", "list", "respond", "cancel", "status"]


class ClarifyTool:
    """Clarify Agent 工具。

    对接 Hermes clarify 接口:
    - action='ask': 发起交互请求
    - action='wait': 等待响应
    - action='list': 列出待处理请求
    - action='respond': 提交用户响应
    - action='cancel': 取消请求
    - action='status': 获取请求状态

    Args:
        engine: ClarifyEngine 实例

    返回格式示例:
        ask 返回:
            {"request_id": "abc123", "status": "pending",
             "question": "...", "mode": "multiple_choice|open_ended"}

        wait 返回 (有响应):
            {"request_id": "abc123", "status": "answered",
             "answer": "选项A", "choice_index": 0}

        wait 返回 (超时):
            {"request_id": "abc123", "status": "timeout", "answer": None}

        list 返回:
            {"pending": [{"request_id": "...", "question": "...",
              "mode": "..."}, ...]}
    """

    def __init__(self, engine: ClarifyEngine):
        """初始化 Clarify 工具。

        Args:
            engine: ClarifyEngine 实例
        """
        self.engine = engine

    def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """执行 clarify 操作。

        Args:
            params: 操作参数字典
                    action (必需): 操作类型
                    其他参数依 action 而定

        Returns:
            操作结果字典,格式依 action 而定

        Raises:
            ValueError: 参数校验失败
        """
        action = (params.get("action") or "").strip().lower()

        if not action:
            return self._error("缺少 action 参数")

        if action not in SUPPORTED_ACTIONS:
            return self._error(
                f"未知操作 '{action}'. "
                f"支持的操作: {', '.join(SUPPORTED_ACTIONS)}"
            )

        try:
            if action == "ask":
                return self._ask(params)
            elif action == "wait":
                return self._wait(params)
            elif action == "list":
                return self._list(params)
            elif action == "respond":
                return self._respond(params)
            elif action == "cancel":
                return self._cancel(params)
            elif action == "status":
                return self._status(params)
        except ValueError as e:
            return self._error(str(e))
        except Exception as e:
            logger.exception("ClarifyTool 执行异常: %s", e)
            return self._error(f"执行异常: {e}")

    def _ask(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """处理 ask 操作。

        Args:
            params: 包含 question 等参数

        Returns:
            ask 结果字典

        Raises:
            ValueError: 缺少 question 参数
        """
        question = params.get("question")
        if not question or not str(question).strip():
            raise ValueError("发起请求需要提供 question")

        choices = params.get("choices") or []
        timeout = params.get("timeout")
        request_id = params.get("request_id")

        request = self.engine.ask(
            question=str(question).strip(),
            choices=choices,
            timeout=timeout,
            request_id=request_id,
        )

        return {
            "request_id": request.request_id,
            "status": "pending",
            "question": request.question,
            "mode": request.mode(),
        }

    def _wait(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """处理 wait 操作。

        Args:
            params: 包含 request_id 和可选 timeout

        Returns:
            wait 结果字典

        Raises:
            ValueError: 缺少 request_id 参数
        """
        request_id = params.get("request_id")
        if not request_id:
            raise ValueError("等待响应需要提供 request_id")

        timeout = params.get("timeout")
        response = self.engine.wait(str(request_id), timeout=timeout)

        if response is None:
            return {
                "request_id": str(request_id),
                "status": "not_found",
                "answer": None,
            }

        return {
            "request_id": response.request_id,
            "status": response.status,
            "answer": response.answer if response.answer else None,
            "choice_index": response.choice_index,
        }

    def _list(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """处理 list 操作。

        Args:
            params: 无必需参数

        Returns:
            待处理请求列表
        """
        pending = self.engine.list_pending()
        return {"pending": pending}

    def _respond(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """处理 respond 操作。

        Args:
            params: 包含 request_id 和 answer

        Returns:
            respond 结果字典

        Raises:
            ValueError: 缺少 request_id 或 answer 参数
        """
        request_id = params.get("request_id")
        if not request_id:
            raise ValueError("提交响应需要提供 request_id")

        answer = params.get("answer")
        if answer is None:
            raise ValueError("提交响应需要提供 answer")

        choice_index = params.get("choice_index")
        response = self.engine.respond(str(request_id), str(answer), choice_index)

        return {
            "request_id": response.request_id,
            "status": response.status,
            "answer": response.answer,
            "choice_index": response.choice_index,
        }

    def _cancel(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """处理 cancel 操作。

        Args:
            params: 包含 request_id

        Returns:
            cancel 结果字典

        Raises:
            ValueError: 缺少 request_id 参数
        """
        request_id = params.get("request_id")
        if not request_id:
            raise ValueError("取消请求需要提供 request_id")

        response = self.engine.cancel(str(request_id))
        return {
            "request_id": response.request_id,
            "status": response.status,
        }

    def _status(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """处理 status 操作。

        Args:
            params: 包含 request_id

        Returns:
            请求状态字典

        Raises:
            ValueError: 缺少 request_id 参数
        """
        request_id = params.get("request_id")
        if not request_id:
            raise ValueError("查询状态需要提供 request_id")

        return self.engine.get_status(str(request_id))

    @staticmethod
    def _error(message: str) -> Dict[str, Any]:
        """构建错误结果。

        Args:
            message: 错误信息

        Returns:
            错误结果字典
        """
        return {
            "status": "error",
            "error": message,
        }
