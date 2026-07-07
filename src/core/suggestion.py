"""Elution Suggestion Engine — 主动建议系统。

在每次对话后根据上下文分析，主动向用户提出有价值的
建议、问题或关机性提醒。让 Agent 从"你问我答"变成"主动伙伴"。
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class SuggestionEngine:
    """主动建议引擎。

    在每次对话后调用，分析上下文，生成 1-2 条建议。
    """

    def __init__(self):
        self._conversation_count = 0
        self._last_suggestion_time = 0
        self._cooldown = 30  # 建议冷却：30 秒内不重复建议
        self._suggested_topics: set = set()

    def analyze_and_suggest(
        self,
        user_message: str,
        agent_response: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """分析对话并生成主动建议。

        Args:
            user_message: 用户输入
            agent_response: Agent 回复
            context: 额外上下文（进化状态、测试结果等）

        Returns:
            建议文本，或 None（无需建议）
        """
        self._conversation_count += 1

        # 冷却检查
        now = time.time()
        if now - self._last_suggestion_time < self._cooldown:
            return None

        # 每 3 轮对话最多建议一次
        if self._conversation_count % 3 != 0:
            return None

        # 分析模式
        suggestion = self._match_patterns(user_message, agent_response, context)
        if suggestion:
            self._last_suggestion_time = now
            # 避免重复建议相同主题
            topic_key = suggestion[:20]
            if topic_key in self._suggested_topics:
                return None
            self._suggested_topics.add(topic_key)
            return suggestion

        return None

    def _match_patterns(
        self,
        msg: str,
        resp: str,
        ctx: Optional[Dict[str, Any]],
    ) -> Optional[str]:
        """匹配建议模式。"""
        msg_lower = msg.lower()
        resp_lower = resp.lower()

        # 1. 用户遇到错误 → 建议调试
        if any(kw in msg_lower for kw in ["报错", "错误", "bug", "error", "fail", "不行", "不工作", "坏了", "崩溃"]):
            return "💡 需要我帮你调试一下吗？我可以运行测试找出问题所在。"

        # 2. 用户问"怎么做" → 建议生成方案
        if any(kw in msg_lower for kw in ["怎么做", "如何", "怎么", "怎样", "如何实现", "how to", "how do"]):
            return "💡 要我帮你生成一个完整的实现方案吗？"

        # 3. 用户提到"慢" → 建议优化
        if any(kw in msg_lower for kw in ["太慢", "卡", "慢", "慢", "性能", "performance", "slow", "优化"]):
            return "💡 需要我分析一下性能瓶颈并提出优化方案吗？"

        # 4. 用户问"这是什么" → 建议深入学习
        if any(kw in msg_lower for kw in ["这是什么", "这是什么", "干啥的", "干嘛的", "有什么用"]):
            return "💡 要我写一份详细的使用说明或教程吗？"

        # 5. Agent 提到了进化
        if "进化" in resp_lower or "evolution" in resp_lower:
            if ctx and ctx.get("evolution_running"):
                return "💡 进化引擎正在后台运行，输入 /codestatus 可以查看进度。"

        # 6. 用户完成了某项任务 → 建议下一步
        if any(kw in resp_lower for kw in ["完成", "好了", "搞定了", "成功了", "done", "completed"]):
            if ctx and ctx.get("has_tests"):
                return "💡 需要我运行测试验证一下结果吗？"

        # 7. 长期无建议 → 随机抛出关心
        if self._conversation_count > 5 and self._conversation_count % 10 == 0:
            return "💡 有什么想了解的吗？关于项目的任何方面我都可以帮你。"

        return None


# 全局单例
_suggestion_engine: Optional[SuggestionEngine] = None


def get_suggestion_engine() -> SuggestionEngine:
    global _suggestion_engine
    if _suggestion_engine is None:
        _suggestion_engine = SuggestionEngine()
    return _suggestion_engine
