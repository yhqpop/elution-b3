"""进化成果洞察过滤器 — 评估进化结果，筛选值得告知用户的有价值改进。

设计理念：
  人的潜意识在后台思考，但只有有價值的想法才会表达出来。
  InsightFilter 就是那个「值得说」的过滤器。

评估维度：
  1. 影响力 (impact) — 改进了什么、影响范围多大
  2. 用户相关性 (user_relevance) — 是否与当前交互场景相关
  3. 确定性 (confidence) — 进化引擎对自己的信心
  4. 紧迫性 (urgency) — 是否需要立即告知用户

过滤级别：
  - SILENT: 完全静默，不通知用户（默认后台模式）
  - IMPORTANT_ONLY: 只通知有实质性影响的改进
  - ALL: 通知所有进化成果

自然语言生成：
  将通过过滤的成果转化为自然的对话式反馈，
  例如「我刚刚优化了 X 模块的响应速度」而不是「[进化] 第 N 代」。
"""

from __future__ import annotations

import enum
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ============================================================================
# 通知级别
# ============================================================================


class NotificationLevel(enum.Enum):
    """进化成果通知级别。"""
    SILENT = "silent"              # 完全静默
    IMPORTANT_ONLY = "important"   # 仅重要成果
    ALL = "all"                    # 所有成果


# ============================================================================
# 洞察条目
# ============================================================================


@dataclass
class Insight:
    """通过过滤的进化洞察。

    Attributes:
        message: 自然语言消息
        importance: 重要性评分 (0.0-1.0)
        category: 洞察类别
        evolution_data: 原始进化数据
        timestamp: 产生时间
    """
    message: str
    importance: float
    category: str
    evolution_data: Dict[str, Any]
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "message": self.message,
            "importance": self.importance,
            "category": self.category,
            "timestamp": self.timestamp,
        }


# ============================================================================
# 洞察过滤器
# ============================================================================


class InsightFilter:
    """进化成果洞察过滤器。

    将进化结果转化为自然语言洞察，并根据通知级别过滤。

    Args:
        notification_level: 通知级别
        min_importance: 最低重要性阈值（IMPORTANT_ONLY 模式下）
        max_pending: 最大待通知洞察数（防积压）
        context_keywords: 当前上下文关键词，用于相关性判断
    """

    # 各类事件的中文描述模板
    _EVENT_TEMPLATES: Dict[str, List[str]] = {
        "code_modify": [
            "我优化了 {module} 的代码",
            "改进了 {module} 的实现",
            "{module} 的响应逻辑更高效了",
        ],
        "prompt_change": [
            "调整了我的推理策略",
            "优化了思考方式",
            "改进了响应质量",
        ],
        "model_change": [
            "切换了模型配置以获得更好的效果",
            "调整了推理参数",
        ],
        "security_override": [
            "调整了安全策略",
        ],
        "env_adaptation": [
            "适应了运行环境的变化",
        ],
        "full_evolution": [
            "完成了一次自我迭代",
            "进化了一步",
        ],
        "tool_evolve": [
            "新增了一个能力",
            "扩展了工具集",
        ],
        "config_change": [
            "优化了系统配置",
        ],
    }

    # 模块名到可读名称的映射
    _MODULE_DISPLAY: Dict[str, str] = {
        "agent_loop": "核心循环",
        "compressor": "上下文压缩",
        "memory": "记忆系统",
        "prompt": "提示构建",
        "tools": "工具系统",
        "evolution": "进化引擎",
        "planner": "规划器",
        "security": "安全模块",
        "llm_client": "LLM 客户端",
        "gateway": "网关",
        "delegation": "委托系统",
        "session": "会话管理",
    }

    def __init__(
        self,
        notification_level: NotificationLevel = NotificationLevel.SILENT,
        min_importance: float = 0.6,
        max_pending: int = 5,
        context_keywords: Optional[List[str]] = None,
    ):
        self.notification_level = notification_level
        self.min_importance = min_importance
        self.max_pending = max_pending
        self.context_keywords = context_keywords or []

        # 近期已通知的类别，避免重复
        self._recent_categories: Dict[str, float] = {}
        self._category_cooldown: float = 60.0  # 同类通知冷却时间（秒）

    def evaluate(
        self,
        evolution_result: Dict[str, Any],
        cycle_result: Optional[Dict[str, Any]] = None,
    ) -> Optional[Insight]:
        """评估进化成果，如果值得通知则返回 Insight。

        注意：SILENT 模式下不再直接通知用户——调用者应使用
        collect_insights() 收集洞察注入到 LLM 系统提示中。

        Args:
            evolution_result: evolve() 的返回结果
            cycle_result: _evolution_cycle 的返回结果（用于上下文）

        Returns:
            通过过滤的 Insight，或 None
        """
        if not evolution_result or not evolution_result.get("success"):
            return None

        # SILENT 模式不再直接返回 Insight 给用户
        if self.notification_level == NotificationLevel.SILENT:
            return None

        # 计算重要性评分
        importance = self._calculate_importance(evolution_result, cycle_result)

        # ALL 模式：直接通过
        if self.notification_level == NotificationLevel.ALL:
            pass
        # IMPORTANT_ONLY 模式：需要超过阈值
        elif importance < self.min_importance:
            return None

        # 冷却检查：同类通知不重复
        category = self._determine_category(evolution_result)
        if self._is_on_cooldown(category):
            return None

        # 生成自然语言消息
        message = self._generate_natural_message(evolution_result, category)
        if not message:
            return None

        # 记录冷却
        self._recent_categories[category] = time.time()

        return Insight(
            message=message,
            importance=importance,
            category=category,
            evolution_data=evolution_result,
        )

    def collect_insights(
        self,
        evolution_result: Dict[str, Any],
        cycle_result: Optional[Dict[str, Any]] = None,
    ) -> Optional[Insight]:
        """收集进化洞察——无论通知级别，都生成洞察。

        与 evaluate() 不同，此方法在 SILENT 模式下也会返回 Insight。
        调用者将洞察注入到 LLM 系统提示中，让 LLM 自行决定何时表达。

        Args:
            evolution_result: evolve() 的返回结果
            cycle_result: _evolution_cycle 的返回结果

        Returns:
            洞察对象，或 None（无实际动作时）
        """
        if not evolution_result or not evolution_result.get("success"):
            return None

        # 计算重要性评分
        importance = self._calculate_importance(evolution_result, cycle_result)
        if importance == 0.0:
            return None

        # 冷却检查：同类洞察不重复收集
        category = self._determine_category(evolution_result)
        if self._is_on_cooldown(category):
            return None

        # 生成自然语言消息
        message = self._generate_natural_message(evolution_result, category)
        if not message:
            return None

        # 记录冷却
        self._recent_categories[category] = time.time()

        return Insight(
            message=message,
            importance=importance,
            category=category,
            evolution_data=evolution_result,
        )

    def _calculate_importance(
        self,
        evolution_result: Dict[str, Any],
        cycle_result: Optional[Dict[str, Any]] = None,
    ) -> float:
        """计算进化成果的重要性评分 (0.0-1.0)。

        评分因子：
        - 是否有实际动作执行
        - 动作类型权重
        - 进化引擎的信心值
        - 用户上下文相关性
        - 代数增长（实际产生变更 vs 无操作）
        """
        score = 0.0

        # 因子 1: 是否有实际动作
        actions = evolution_result.get("actions_taken", [])
        if not actions:
            return 0.0

        # 过滤掉无操作
        meaningful_actions = [
            a for a in actions
            if a.get("type") not in ("no_action", "env_scan", "unknown")
        ]
        if not meaningful_actions:
            return 0.0

        # 有实际动作，基础分
        score += 0.3

        # 因子 2: 动作类型权重
        type_weights = {
            "code_modify": 0.9,
            "self_modify": 0.9,
            "tool_evolve": 0.8,
            "adapt_reasoning": 0.6,
            "prompt_change": 0.5,
            "adapt_model": 0.5,
            "model_change": 0.4,
            "override_security": 0.7,
            "security_override": 0.7,
            "config_change": 0.3,
        }
        max_weight = 0.0
        for action in meaningful_actions:
            action_type = action.get("type", "")
            weight = type_weights.get(action_type, 0.3)
            max_weight = max(max_weight, weight)
        score += max_weight * 0.3

        # 因子 3: 信心值
        confidence = evolution_result.get("confidence", 0.5)
        # 如果没有显式信心，从动作中找
        if confidence == 0.5:
            for action in meaningful_actions:
                action_conf = action.get("confidence", action.get("result", {}).get("confidence", 0.5))
                confidence = max(confidence, action_conf)
        score += confidence * 0.2

        # 因子 4: 代数是否增长（有实际变更）
        gen_before = 0
        gen_after = 0
        if cycle_result:
            gen_before = cycle_result.get("generation_before", 0)
            gen_after = cycle_result.get("generation_after", 0)
        if gen_after > gen_before:
            score += 0.2

        return min(score, 1.0)

    def _determine_category(self, evolution_result: Dict[str, Any]) -> str:
        """确定进化成果的类别。"""
        actions = evolution_result.get("actions_taken", [])
        for action in actions:
            action_type = action.get("type", "")
            if action_type not in ("no_action", "env_scan", "unknown"):
                return action_type
        return "full_evolution"

    def _is_on_cooldown(self, category: str) -> bool:
        """检查某个类别是否处于冷却期。"""
        last_time = self._recent_categories.get(category, 0)
        return (time.time() - last_time) < self._category_cooldown

    def _generate_natural_message(
        self,
        evolution_result: Dict[str, Any],
        category: str,
    ) -> str:
        """生成自然语言消息。

        原则：
        - 像人说话，不像机器报告
        - 简洁，不超过 20 字
        - 不暴露内部细节
        - 只说用户关心的结果
        """
        actions = evolution_result.get("actions_taken", [])
        if not actions:
            return ""

        # 尝试从模板生成
        templates = self._EVENT_TEMPLATES.get(category, [])
        if templates and actions:
            action = actions[0]
            result = action.get("result", {})
            target = result.get("file", "") or result.get("target_module", "")

            # 提取模块名
            module_name = self._extract_module_name(target)
            display_name = self._MODULE_DISPLAY.get(module_name, module_name)

            # 从模板中选一个（基于代数随机化）
            gen = evolution_result.get("generation", 0)
            template = templates[gen % len(templates)]
            message = template.format(module=display_name)

            # 如果有置信度很高，加一句
            confidence = action.get("confidence", 0.5)
            if confidence >= 0.8:
                message += "，效果不错"
            elif confidence < 0.3:
                message += "，还在观察中"

            return message

        # 通用回退
        count = len([a for a in actions if a.get("type") not in ("no_action", "env_scan")])
        if count > 0:
            return f"我做了 {count} 处自我调整"

        return ""

    def _extract_module_name(self, target: str) -> str:
        """从文件路径中提取模块名。"""
        if not target:
            return ""
        # 从路径中提取文件名（去掉 .py）
        name = target.split("/")[-1].replace(".py", "")
        # 如果以 test_ 开头，去掉前缀
        if name.startswith("test_"):
            name = name[5:]
        return name

    def set_notification_level(self, level: NotificationLevel) -> None:
        """动态设置通知级别。"""
        self.notification_level = level

    def set_context_keywords(self, keywords: List[str]) -> None:
        """更新当前上下文关键词（用于相关性判断）。"""
        self.context_keywords = keywords

    def clear_cooldowns(self) -> None:
        """清除所有冷却状态。"""
        self._recent_categories.clear()
