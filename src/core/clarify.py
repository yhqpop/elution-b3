"""Elution Clarify 用户交互引擎模块。

对标 Hermes clarify 工具,实现用户交互决策系统。

核心设计:
  ClarifyRequest:   交互请求数据类,定义问题与选项
  ClarifyResponse:  交互响应数据类,记录用户回答与状态
  ClarifyEngine:    交互引擎,管理请求生命周期和 wait 机制

交互模式:
  1. Multiple choice — 最多 4 个选项 + 自动 'Other' 选项
  2. Open-ended — 无 choices,用户自由输入

超时机制:
  - 默认 600 秒超时
  - 使用 threading.Event 实现阻塞等待
  - timeout_check 定期清理过期请求
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)

# ============================================================================
# 常量
# ============================================================================

# 最大选项数 (Multiple choice 模式)
MAX_CHOICES = 4

# 默认超时秒数
DEFAULT_TIMEOUT = 600

# 自定义输入选项索引
CUSTOM_CHOICE_INDEX = -1

# 交互请求模式
MODE_MULTIPLE_CHOICE = "multiple_choice"
MODE_OPEN_ENDED = "open_ended"

# 请求状态
STATUS_PENDING = "pending"
STATUS_ANSWERED = "answered"
STATUS_TIMEOUT = "timeout"
STATUS_CANCELLED = "cancelled"


# ============================================================================
# 数据类
# ============================================================================

@dataclass
class ClarifyRequest:
    """交互请求定义。

    Attributes:
        question: 问题文本 (不要嵌入选项)
        choices: 选项列表 (空 = 开放问题)
        timeout: 超时秒数 (默认 600)
        request_id: 唯一请求 ID
        created_at: 创建时间
    """

    question: str
    choices: list[str] = field(default_factory=list)
    timeout: int = DEFAULT_TIMEOUT
    request_id: str = field(default_factory=lambda: uuid4().hex[:12])
    created_at: datetime = field(default_factory=datetime.now)

    def mode(self) -> str:
        """返回交互模式。

        Returns:
            'multiple_choice' 或 'open_ended'
        """
        return MODE_MULTIPLE_CHOICE if self.choices else MODE_OPEN_ENDED


@dataclass
class ClarifyResponse:
    """交互响应。

    Attributes:
        request_id: 对应的请求 ID
        status: 响应状态 ('answered', 'timeout', 'cancelled')
        answer: 用户回答文本
        choice_index: 选项索引 (-1 = 自定义输入 / 开放回答)
        response_time: 响应时间
    """

    request_id: str
    status: str
    answer: str = ""
    choice_index: int = CUSTOM_CHOICE_INDEX
    response_time: datetime = field(default_factory=datetime.now)


# ============================================================================
# 交互引擎
# ============================================================================

class ClarifyEngine:
    """用户交互引擎。

    支持两种模式:
    1. Multiple choice — 最多 4 个选项 + 自动 'Other' 选项
    2. Open-ended — 无 choices,用户自由输入

    Args:
        default_timeout: 默认超时秒数 (默认 600)
    """

    def __init__(self, default_timeout: int = DEFAULT_TIMEOUT):
        """初始化交互引擎。

        Args:
            default_timeout: 默认超时秒数
        """
        self.default_timeout = default_timeout
        self._pending: Dict[str, ClarifyRequest] = {}
        self._responses: Dict[str, ClarifyResponse] = {}
        self._lock = threading.Lock()
        self._events: Dict[str, threading.Event] = {}
        self._input_handlers: Dict[str, Callable] = {}

    def ask(
        self,
        question: str,
        choices: list[str] = None,
        timeout: int = None,
        request_id: str = None,
    ) -> ClarifyRequest:
        """发起交互请求。

        Args:
            question: 问题文本 (不要嵌入选项)
            choices: 选项列表 (最多 4 个)
            timeout: 超时秒数
            request_id: 自定义请求 ID

        Returns:
            ClarifyRequest 实例

        Raises:
            ValueError: 问题为空或选项超过限制
        """
        # 校验问题文本
        if not question or not question.strip():
            raise ValueError("问题文本不能为空")

        # 校验选项数量
        if choices:
            if len(choices) > MAX_CHOICES:
                raise ValueError(
                    f"选项数量不能超过 {MAX_CHOICES} 个, "
                    f"当前有 {len(choices)} 个"
                )

        # 使用默认超时
        actual_timeout = timeout if timeout is not None else self.default_timeout

        # 生成或使用自定义请求 ID
        actual_request_id = request_id if request_id else uuid4().hex[:12]

        # 创建请求
        request = ClarifyRequest(
            question=question,
            choices=choices if choices else [],
            timeout=actual_timeout,
            request_id=actual_request_id,
        )

        # 注册到 pending 列表并创建事件
        with self._lock:
            self._pending[actual_request_id] = request
            self._events[actual_request_id] = threading.Event()

        logger.info(
            "发起交互请求: id=%s, mode=%s, question=%s",
            actual_request_id,
            request.mode(),
            (question[:50] if len(question) > 50 else question),
        )

        return request

    def respond(
        self,
        request_id: str,
        answer: str,
        choice_index: int = None,
    ) -> ClarifyResponse:
        """提交用户响应。

        Args:
            request_id: 请求 ID
            answer: 用户回答文本
            choice_index: 选项索引 (0-based, None = 自定义)

        Returns:
            ClarifyResponse 实例

        Raises:
            ValueError: 请求不存在或已响应
        """
        with self._lock:
            # 先检查是否已有 answered 响应
            if request_id in self._responses:
                existing = self._responses[request_id]
                if existing.status == STATUS_ANSWERED:
                    raise ValueError(f"请求 {request_id} 已被响应, 拒绝重复响应")
                # timeout/cancelled 响应已存在，直接返回
                return existing

            # 检查请求是否存在
            if request_id not in self._pending:
                raise ValueError(f"请求不存在: {request_id}")

            # 获取请求以验证选择索引
            request = self._pending[request_id]

            # 校验选择索引
            actual_choice_index = CUSTOM_CHOICE_INDEX
            if choice_index is not None:
                if choice_index == CUSTOM_CHOICE_INDEX:
                    # 自定义输入 / 开放回答
                    actual_choice_index = CUSTOM_CHOICE_INDEX
                elif 0 <= choice_index < len(request.choices):
                    actual_choice_index = choice_index
                    # 自动填充 answer 为选择的选项文本
                    if not answer:
                        answer = request.choices[choice_index]
                elif choice_index == len(request.choices):
                    # 选择 'Other' 选项
                    actual_choice_index = CUSTOM_CHOICE_INDEX
                else:
                    raise ValueError(
                        f"选项索引 {choice_index} 超出范围 "
                        f"(0-{len(request.choices) - 1}, {CUSTOM_CHOICE_INDEX}=自定义)"
                    )

            # 构建响应
            response = ClarifyResponse(
                request_id=request_id,
                status=STATUS_ANSWERED,
                answer=answer if answer else "",
                choice_index=actual_choice_index,
                response_time=datetime.now(),
            )

            # 存储响应并清除 pending
            self._responses[request_id] = response
            del self._pending[request_id]

            # 触发事件以唤醒等待者
            event = self._events.get(request_id)
            if event:
                event.set()

        logger.info(
            "收到交互响应: id=%s, status=%s, choice_index=%d",
            request_id,
            STATUS_ANSWERED,
            actual_choice_index,
        )

        return response

    def wait(
        self,
        request_id: str,
        timeout: int = None,
    ) -> Optional[ClarifyResponse]:
        """阻塞等待响应。

        Args:
            request_id: 请求 ID
            timeout: 超时秒数 (None = 使用请求定义的超时)

        Returns:
            ClarifyResponse 或 None (超时/不存在)
        """
        with self._lock:
            # 检查请求是否存在
            if request_id not in self._pending and request_id not in self._responses:
                logger.warning("等待不存在的请求: %s", request_id)
                return None

            # 如果已有响应,直接返回
            if request_id in self._responses:
                return self._responses[request_id]

            # 获取超时时间
            actual_timeout = timeout
            if actual_timeout is None:
                actual_timeout = self._pending.get(request_id, ClarifyRequest("")).timeout

            # 零超时 = 快速失败
            if actual_timeout == 0:
                return None

            # 获取事件
            event = self._events.get(request_id)
            if not event:
                logger.warning("请求无关联事件: %s", request_id)
                return None

        # 在锁外等待 (避免死锁)
        logger.debug("阻塞等待响应: id=%s, timeout=%ds", request_id, actual_timeout)
        waited = event.wait(timeout=actual_timeout)

        with self._lock:
            # 检查是否有响应
            if request_id in self._responses:
                return self._responses[request_id]

            # 超时处理
            if not waited and request_id in self._pending:
                timeout_response = ClarifyResponse(
                    request_id=request_id,
                    status=STATUS_TIMEOUT,
                    answer="",
                    choice_index=CUSTOM_CHOICE_INDEX,
                    response_time=datetime.now(),
                )
                self._responses[request_id] = timeout_response
                del self._pending[request_id]

                logger.info("请求超时: id=%s", request_id)
                return timeout_response

            return None

    def cancel(self, request_id: str) -> ClarifyResponse:
        """取消请求。

        Args:
            request_id: 请求 ID

        Returns:
            ClarifyResponse 实例 (status='cancelled')

        Raises:
            ValueError: 请求不存在
        """
        with self._lock:
            # 检查请求是否存在
            if request_id not in self._pending:
                raise ValueError(f"请求不存在: {request_id}")

            # 构建取消响应
            response = ClarifyResponse(
                request_id=request_id,
                status=STATUS_CANCELLED,
                answer="",
                choice_index=CUSTOM_CHOICE_INDEX,
                response_time=datetime.now(),
            )

            # 存储响应并清除 pending
            self._responses[request_id] = response
            del self._pending[request_id]

            # 触发事件以唤醒等待者
            event = self._events.get(request_id)
            if event:
                event.set()

        logger.info("请求已取消: id=%s", request_id)
        return response

    def timeout_check(self) -> list[str]:
        """检查过期请求,清理并返回超时的 request_id 列表。

        Returns:
            超时的 request_id 列表
        """
        timed_out_ids: list[str] = []
        now = datetime.now()

        with self._lock:
            expired_ids = []
            for request_id, request in self._pending.items():
                age = (now - request.created_at).total_seconds()
                if age > request.timeout:
                    expired_ids.append(request_id)

            for request_id in expired_ids:
                timeout_response = ClarifyResponse(
                    request_id=request_id,
                    status=STATUS_TIMEOUT,
                    answer="",
                    choice_index=CUSTOM_CHOICE_INDEX,
                    response_time=datetime.now(),
                )
                self._responses[request_id] = timeout_response
                del self._pending[request_id]

                # 触发事件
                event = self._events.get(request_id)
                if event:
                    event.set()

                timed_out_ids.append(request_id)
                logger.info("自动清理过期请求: id=%s", request_id)

        return timed_out_ids

    def get_status(self, request_id: str) -> dict:
        """获取请求状态。

        Args:
            request_id: 请求 ID

        Returns:
            状态字典,包含 request_id, status, question, mode 等信息
        """
        with self._lock:
            if request_id in self._pending:
                request = self._pending[request_id]
                return {
                    "request_id": request_id,
                    "status": STATUS_PENDING,
                    "question": request.question,
                    "mode": request.mode(),
                    "choices": request.choices,
                    "timeout": request.timeout,
                    "created_at": request.created_at.isoformat(),
                }
            elif request_id in self._responses:
                response = self._responses[request_id]
                return {
                    "request_id": request_id,
                    "status": response.status,
                    "answer": response.answer,
                    "choice_index": response.choice_index,
                    "response_time": response.response_time.isoformat(),
                }
            else:
                return {
                    "request_id": request_id,
                    "status": "not_found",
                }

    def list_pending(self) -> list[dict]:
        """列出所有待处理请求。

        Returns:
            待处理请求列表,每个元素为状态字典
        """
        with self._lock:
            result = []
            for request_id, request in self._pending.items():
                result.append({
                    "request_id": request_id,
                    "question": request.question,
                    "mode": request.mode(),
                    "choices": request.choices,
                    "timeout": request.timeout,
                    "created_at": request.created_at.isoformat(),
                })
            return result

    def register_input_handler(
        self,
        name: str,
        handler: Callable[[str, list[str]], tuple[str, Optional[int]]],
    ) -> None:
        """注册输入回调函数。

        Args:
            name: handler 名称标识
            handler: 回调函数
                     签名: handler(question: str, choices: list[str])
                            -> tuple(answer: str, choice_index: Optional[int])
        """
        self._input_handlers[name] = handler
        logger.info("注册输入处理器: name=%s", name)

    def unregister_input_handler(self, name: str) -> None:
        """注销输入回调函数。

        Args:
            name: handler 名称标识
        """
        if name in self._input_handlers:
            del self._input_handlers[name]
            logger.info("注销输入处理器: name=%s", name)

    def auto_resolve(
        self,
        request_id: str,
        handler_name: str = None,
        handler: Callable = None,
    ) -> ClarifyResponse:
        """自动解析请求 (调用 handler 获取响应)。

        Args:
            request_id: 请求 ID
            handler_name: 已注册的 handler 名称
            handler: 直接传入 handler 函数 (优先于 handler_name)

        Returns:
            ClarifyResponse 实例

        Raises:
            ValueError: 请求不存在或 handler 未找到
        """
        with self._lock:
            if request_id not in self._pending:
                raise ValueError(f"请求不存在: {request_id}")

            request = self._pending[request_id]

        # 确定要使用的 handler
        actual_handler = handler
        if actual_handler is None:
            if handler_name:
                actual_handler = self._input_handlers.get(handler_name)
                if actual_handler is None:
                    raise ValueError(f"Handler 未找到: {handler_name}")
            else:
                raise ValueError("需要提供 handler_name 或 handler")

        # 调用 handler 获取回答
        answer, choice_index = actual_handler(request.question, request.choices)

        # 自动响应
        return self.respond(request_id, answer, choice_index)

    @property
    def pending_count(self) -> int:
        """获取待处理请求数量。

        Returns:
            待处理请求数量
        """
        with self._lock:
            return len(self._pending)

    @property
    def response_count(self) -> int:
        """获取已响应请求数量。

        Returns:
            已响应请求数量
        """
        with self._lock:
            return len(self._responses)
