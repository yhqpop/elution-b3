"""自然反馈队列 — 管理待通知的进化洞察，在合适的时机投递给用户。

设计理念：
  进化在后台思考，成果通过 InsightQueue 排队。
  队列不会打断用户对话，而是在对话间隙自然呈现。

投递策略：
  1. 按重要性排序，重要的优先
  2. 同类洞察合并（避免重复说同一件事）
  3. 在对话结束后检查队列，有内容才提示
  4. 支持最大堆积数，超出时丢弃低优先级的

使用方式：
  - 后台进化将 Insight 推入队列
  - REPL 循环在每轮对话后调用 peek() / pop_all() 获取待通知内容
  - 消息以自然语言形式呈现，不暴露系统细节
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Callable

from .insight_filter import Insight

logger = logging.getLogger(__name__)


# ============================================================================
# 反馈样式
# ============================================================================


@dataclass
class FeedbackStyle:
    """反馈消息的显示样式配置。

    Args:
        prefix: 消息前缀（如 "💡 "）
        suffix: 消息后缀
        max_length: 最大显示长度
        combine_threshold: 多少条以下合并为一条
    """
    prefix: str = "💡 "
    suffix: str = ""
    max_length: int = 100
    combine_threshold: int = 3


# ============================================================================
# 洞察队列
# ============================================================================


class InsightQueue:
    """进化洞察自然反馈队列。

    线程安全的队列，支持按重要性排序和同类合并。

    Args:
        max_size: 最大队列长度
        style: 反馈样式
        on_notify: 通知回调（可选）
    """

    def __init__(
        self,
        max_size: int = 10,
        style: Optional[FeedbackStyle] = None,
        on_notify: Optional[Callable[[str], None]] = None,
    ):
        self.max_size = max_size
        self.style = style or FeedbackStyle()
        self.on_notify = on_notify

        self._queue: List[Insight] = []
        self._lock = threading.Lock()
        self._last_pop_time: float = 0.0
        self._pop_cooldown: float = 5.0  # 弹出冷却，防止连续弹出

    @property
    def size(self) -> int:
        """当前队列长度。"""
        with self._lock:
            return len(self._queue)

    @property
    def is_empty(self) -> bool:
        """队列是否为空。"""
        with self._lock:
            return len(self._queue) == 0

    def push(self, insight: Insight) -> bool:
        """推入洞察到队列。

        Args:
            insight: 通过过滤的洞察

        Returns:
            是否成功推入
        """
        with self._lock:
            if len(self._queue) >= self.max_size:
                # 队列满了，替换最低重要性的
                if insight.importance > self._min_importance():
                    self._remove_lowest()
                else:
                    logger.debug("Insight queue full, dropping low-importance insight")
                    return False

            self._queue.append(insight)
            # 按重要性排序，重要的在前
            self._queue.sort(key=lambda x: x.importance, reverse=True)
            logger.debug("Insight pushed: %s (importance=%.2f)", insight.message[:30], insight.importance)
            return True

    def peek(self) -> Optional[str]:
        """查看最高优先级的洞察，不弹出。

        Returns:
            格式化的消息字符串，或 None
        """
        with self._lock:
            if not self._queue:
                return None
            return self._format_insight(self._queue[0])

    def pop(self) -> Optional[str]:
        """弹出最高优先级的洞察。

        Returns:
            格式化的消息字符串，或 None
        """
        with self._lock:
            if not self._queue:
                return None

            # 冷却检查
            if time.time() - self._last_pop_time < self._pop_cooldown:
                return None

            insight = self._queue.pop(0)
            self._last_pop_time = time.time()
            message = self._format_insight(insight)

            if self.on_notify:
                try:
                    self.on_notify(message)
                except Exception as e:
                    logger.warning("Insight notify callback failed: %s", e)

            return message

    def pop_all(self) -> List[str]:
        """弹出所有洞察并合并为自然语言消息。

        Returns:
            合并后的消息列表
        """
        with self._lock:
            if not self._queue:
                return []

            # 冷却检查
            if time.time() - self._last_pop_time < self._pop_cooldown:
                return []

            messages = []
            while self._queue:
                insight = self._queue.pop(0)
                msg = self._format_insight(insight)
                if msg:
                    messages.append(msg)

            if messages:
                self._last_pop_time = time.time()

            return messages

    def pop_combined(self) -> Optional[str]:
        """弹出所有洞察并合并为一条综合消息。

        Returns:
            合并后的消息，或 None
        """
        with self._lock:
            if not self._queue:
                return None

            if time.time() - self._last_pop_time < self._pop_cooldown:
                return None

            # 合并同类洞察
            grouped: Dict[str, List[Insight]] = {}
            for insight in self._queue:
                grouped.setdefault(insight.category, []).append(insight)

            parts = []
            for category, insights in grouped.items():
                if len(insights) <= self.style.combine_threshold:
                    # 少量，直接列出
                    for ins in insights:
                        msg = self._format_insight(ins)
                        if msg:
                            parts.append(msg)
                else:
                    # 大量，合并
                    best = max(insights, key=lambda x: x.importance)
                    msg = self._format_insight(best)
                    if msg:
                        parts.append(f"{msg}（共 {len(insights)} 处调整）")

            if not parts:
                return None

            self._queue.clear()
            self._last_pop_time = time.time()

            combined = "；".join(parts[:3])  # 最多合并 3 条
            if len(parts) > 3:
                combined += f"，等 {len(parts)} 处自我改进"

            return combined

    def clear(self) -> int:
        """清空队列。

        Returns:
            清除的洞察数
        """
        with self._lock:
            count = len(self._queue)
            self._queue.clear()
            return count

    def set_cooldown(self, seconds: float) -> None:
        """设置弹出冷却时间。"""
        self._pop_cooldown = seconds

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _min_importance(self) -> float:
        """获取队列中最低的重要性。"""
        if not self._queue:
            return 0.0
        return min(i.importance for i in self._queue)

    def _remove_lowest(self) -> None:
        """移除重要性最低的洞察。"""
        if self._queue:
            lowest_idx = self._queue.index(min(self._queue, key=lambda x: x.importance))
            self._queue.pop(lowest_idx)

    def _format_insight(self, insight: Insight) -> str:
        """格式化为显示消息。"""
        message = insight.message
        if len(message) > self.style.max_length:
            message = message[:self.style.max_length - 3] + "..."
        return f"{self.style.prefix}{message}{self.style.suffix}"
