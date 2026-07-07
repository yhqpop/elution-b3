"""技能优先级评分器 — 智能排名与路由。

根据多维度信号对匹配的技能进行评分排序：
1. 触发词匹配得分 (精确度)
2. 分类权重 (domain relevance)
3. 使用频率衰减 (recent usage boosts)
4. 手动优先级 (priority field)
5. 上下文匹配度 (description/category 关键词)

逆向自 Hermes skill_view 工具逻辑 + prompt_builder 技能注入策略。

用法:
    ranker = SkillRanker()
    scores = ranker.rank(skills, query="deploy docker container")
    # 返回 [(skill, score), ...] 按分数降序
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .skill import Skill


# 默认分类权重 — 特定领域优先于通用
DEFAULT_CATEGORY_WEIGHTS: Dict[str, float] = {
    "devops": 1.5,
    "security": 1.4,
    "data-science": 1.3,
    "software-development": 1.2,
    "mlops": 1.2,
    "creative": 1.0,
    "general": 0.8,
}


@dataclass
class SkillScore:
    """单个技能的评分结果。

    Args:
        skill: 技能对象
        total_score: 综合得分
        trigger_score: 触发词匹配得分 (0-1.0)
        category_score: 分类权重得分 (0-1.0)
        usage_score: 使用频率得分 (0-1.0)
        priority_score: 手动优先级得分 (0-1.0)
        context_score: 上下文匹配得分 (0-1.0)
        rank: 排名 (1 = 最高)
    """

    skill: Skill
    total_score: float
    trigger_score: float = 0.0
    category_score: float = 0.0
    usage_score: float = 0.0
    priority_score: float = 0.0
    context_score: float = 0.0
    rank: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "skill_name": self.skill.name,
            "total_score": round(self.total_score, 4),
            "trigger_score": round(self.trigger_score, 4),
            "category_score": round(self.category_score, 4),
            "usage_score": round(self.usage_score, 4),
            "priority_score": round(self.priority_score, 4),
            "context_score": round(self.context_score, 4),
            "rank": self.rank,
        }


@dataclass
class RankerConfig:
    """评分器配置。

    Args:
        trigger_weight: 触发词匹配权重
        category_weight: 分类权重
        usage_weight: 使用频率权重
        priority_weight: 手动优先级权重
        context_weight: 上下文匹配权重
        category_weights: 分类权重映射
        decay_half_life: 使用频率衰减半衰期 (秒)
        top_n: 返回前 N 个
    """

    trigger_weight: float = 0.35
    category_weight: float = 0.20
    usage_weight: float = 0.15
    priority_weight: float = 0.20
    context_weight: float = 0.10
    category_weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_CATEGORY_WEIGHTS))
    decay_half_life: float = 86400.0  # 24 hours
    top_n: int = 5


class SkillRanker:
    """技能优先级评分器。

    Args:
        config: 评分配置
        usage_history: 使用历史 {skill_name: [timestamp, ...]}
    """

    def __init__(
        self,
        config: Optional[RankerConfig] = None,
        usage_history: Optional[Dict[str, List[float]]] = None,
    ):
        self.config = config or RankerConfig()
        self.usage_history: Dict[str, List[float]] = usage_history or {}

    def rank(
        self,
        skills: List[Skill],
        query: str,
        now: Optional[float] = None,
    ) -> List[SkillScore]:
        """对技能列表进行评分排序。

        Args:
            skills: 候选技能列表
            query: 用户查询文本
            now: 当前时间戳 (默认 time.time())

        Returns:
            按分数降序排列的 SkillScore 列表
        """
        if not skills:
            return []

        import time
        if now is None:
            now = time.time()

        scores: List[SkillScore] = []
        for skill in skills:
            s = self._score_skill(skill, query, now)
            scores.append(s)

        # 降序排序
        scores.sort(key=lambda x: x.total_score, reverse=True)

        # 分配排名
        for i, score in enumerate(scores):
            score.rank = i + 1

        # 返回前 N 个
        return scores[: self.config.top_n]

    def record_usage(self, skill_name: str, now: Optional[float] = None) -> None:
        """记录技能使用。

        Args:
            skill_name: 技能名称
            now: 时间戳 (默认 time.time())
        """
        import time
        if now is None:
            now = time.time()
        self.usage_history.setdefault(skill_name, []).append(now)

    def get_top_skill(
        self,
        skills: List[Skill],
        query: str,
        now: Optional[float] = None,
    ) -> Optional[SkillScore]:
        """获取最高分技能。

        Args:
            skills: 候选技能列表
            query: 用户查询
            now: 当前时间戳

        Returns:
            最高分 SkillScore, 无候选则 None
        """
        results = self.rank(skills, query, now=now)
        return results[0] if results else None

    # ------------------------------------------------------------------
    # 内部评分方法
    # ------------------------------------------------------------------

    def _score_skill(
        self,
        skill: Skill,
        query: str,
        now: float,
    ) -> SkillScore:
        """计算单个技能的各维度得分。"""
        trigger_score = self._calc_trigger_score(skill, query)
        category_score = self._calc_category_score(skill)
        usage_score = self._calc_usage_score(skill.name, now)
        priority_score = self._calc_priority_score(skill)
        context_score = self._calc_context_score(skill, query)

        total = (
            self.config.trigger_weight * trigger_score
            + self.config.category_weight * category_score
            + self.config.usage_weight * usage_score
            + self.config.priority_weight * priority_score
            + self.config.context_weight * context_score
        )

        return SkillScore(
            skill=skill,
            total_score=total,
            trigger_score=trigger_score,
            category_score=category_score,
            usage_score=usage_score,
            priority_score=priority_score,
            context_score=context_score,
        )

    def _calc_trigger_score(self, skill: Skill, query: str) -> float:
        """触发词匹配得分。

        精确匹配 (1.0) > 部分匹配 (0.5) > 无匹配 (0.0)
        多触发词命中可叠加 (上限 1.0)
        """
        if not skill.triggers or not query:
            return 0.0

        query_lower = query.lower()
        query_words = set(re.findall(r"\w+", query_lower))

        matched = 0
        for trigger in skill.triggers:
            trigger_lower = trigger.lower()
            # 精确单词匹配
            if trigger_lower in query_words:
                matched += 1.0
            # 子串匹配
            elif trigger_lower in query_lower:
                matched += 0.5
            # 触发词的单词与查询重叠
            else:
                trigger_words = set(re.findall(r"\w+", trigger_lower))
                if trigger_words & query_words:
                    overlap = len(trigger_words & query_words) / max(len(trigger_words), 1)
                    matched += 0.3 * overlap

        # 归一化到 [0, 1]
        if len(skill.triggers) > 1:
            return min(matched / len(skill.triggers), 1.0)
        return min(matched, 1.0)

    def _calc_category_score(self, skill: Skill) -> float:
        """分类权重得分。

        基于分类的预设权重,归一化到 [0, 1]。
        """
        if not skill.category:
            return 0.5  # 无分类取中值

        cat_lower = skill.category.lower()
        weight = self.config.category_weights.get(cat_lower, 1.0)

        # 将权重范围映射到 [0, 1] (假设权重范围 0.5-2.0)
        min_w = 0.5
        max_w = 2.0
        return (weight - min_w) / (max_w - min_w)

    def _calc_usage_score(self, skill_name: str, now: float) -> float:
        """使用频率衰减得分。

        基于指数衰减: score = sum(exp(-lambda * (now - t))) / normalizer
        半衰期 configurable。
        """
        timestamps = self.usage_history.get(skill_name, [])
        if not timestamps:
            return 0.0

        lambda_decay = math.log(2) / self.config.decay_half_life

        total = 0.0
        for ts in timestamps:
            age = now - ts
            if age < 0:
                age = 0
            total += math.exp(-lambda_decay * age)

        # 归一化: 假设 10 次使用达到满分
        return min(total / 10.0, 1.0)

    def _calc_priority_score(self, skill: Skill) -> float:
        """手动优先级得分。

        从 metadata 中读取 priority 字段 (1-10), 归一化到 [0, 1]。
        默认值为 5.0 (中等优先级)。
        """
        priority = skill.metadata.get("priority", 5.0)
        try:
            priority = float(priority)
        except (ValueError, TypeError):
            priority = 5.0

        return priority / 10.0

    def _calc_context_score(self, skill: Skill, query: str) -> float:
        """上下文匹配得分。

        检查 query 中的关键词是否在 skill 的 description/category/instructions 中出现。
        """
        if not query:
            return 0.0

        query_words = set(re.findall(r"\w+", query.lower()))
        if not query_words:
            return 0.0

        # 在 description 中查找
        desc_lower = (skill.description or "").lower()
        desc_matches = len(query_words & set(re.findall(r"\w+", desc_lower)))

        # 在 instructions 中查找 (采样前 500 字符)
        instr_preview = (skill.instructions or "")[:500].lower()
        instr_matches = len(query_words & set(re.findall(r"\w+", instr_preview)))

        # 综合
        total_matches = desc_matches + instr_matches
        max_possible = len(query_words) * 2  # 最多在 description 和 instructions 中都匹配

        if max_possible == 0:
            return 0.0

        return total_matches / max_possible

    # ------------------------------------------------------------------
    # 便捷方法
    # ------------------------------------------------------------------

    def rank_and_select(
        self,
        skills: List[Skill],
        query: str,
        min_score: float = 0.1,
        now: Optional[float] = None,
    ) -> List[Skill]:
        """评分并选择高于最低分的技能。

        Args:
            skills: 候选技能
            query: 用户查询
            min_score: 最低得分阈值
            now: 当前时间戳

        Returns:
            符合条件的技能列表 (按得分降序)
        """
        scores = self.rank(skills, query, now=now)
        return [s.skill for s in scores if s.total_score >= min_score]

    def get_score_breakdown(
        self,
        skill: Skill,
        query: str,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """获取单个技能的详细评分分解。

        Args:
            skill: 技能对象
            query: 用户查询
            now: 当前时间戳

        Returns:
            评分分解字典
        """
        import time
        if now is None:
            now = time.time()

        score = self._score_skill(skill, query, now)
        breakdown = score.to_dict()
        breakdown["config"] = {
            "trigger_weight": self.config.trigger_weight,
            "category_weight": self.config.category_weight,
            "usage_weight": self.config.usage_weight,
            "priority_weight": self.config.priority_weight,
            "context_weight": self.config.context_weight,
        }
        return breakdown