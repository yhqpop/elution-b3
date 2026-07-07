"""技能冲突解决器 — 检测与解决多技能冲突。

当多个技能对同一查询被匹配时，可能产生冲突：
1. 触发词重叠 (trigger overlap)
2. 分类重叠 (category overlap)
3. 指令冲突 (instruction conflict)

解决策略:
- FIRST: 第一个匹配的技能胜出
- LAST: 最后一个匹配的技能胜出
- HIGHEST_PRIORITY: metadata.priority 最高的胜出
- LOWEST_PRIORITY: metadata.priority 最低的胜出
- MERGE: 合并所有冲突技能的指令

逆向自 Hermes skill_view 冲突处理逻辑。

用法:
    # 检测冲突
    reports = ConflictResolver.detect_conflicts(skills)

    # 解决单个冲突
    result = ConflictResolver.resolve_conflict(skills, ConflictPolicy.FIRST)

    # 解决所有冲突
    results = ConflictResolver.resolve_all_conflicts(skills, ConflictPolicy.FIRST)

    # 过滤出无冲突的技能集
    filtered = ConflictResolver.filter_skills_by_conflict_policy(skills, policy)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from .skill import Skill

logger = logging.getLogger(__name__)


class ConflictType(str, Enum):
    """冲突类型。"""
    TRIGGER_OVERLAP = "trigger_overlap"
    CATEGORY_OVERLAP = "category_overlap"
    INSTRUCTION_CONFLICT = "instruction_conflict"
    OVERLAPPING_TRIGGERS = "overlapping_triggers"
    UNKNOWN = "unknown"


class ConflictSeverity(str, Enum):
    """冲突严重程度。"""
    INFO = "info"
    WARNING = "warning"
    HIGH = "high"
    CRITICAL = "critical"


class ConflictPolicy(str, Enum):
    """冲突解决策略。"""
    FIRST = "first"
    LAST = "last"
    HIGHEST_PRIORITY = "highest_priority"
    LOWEST_PRIORITY = "lowest_priority"
    MERGE = "merge"


class ConflictReason(str, Enum):
    """冲突解决原因。"""
    NO_CONFLICT = "no_conflict"
    FIRST_WINS = "first_wins"
    LAST_WINS = "last_wins"
    HIGHEST_PRIORITY = "highest_priority"
    LOWEST_PRIORITY = "lowest_priority"
    MERGED = "merged"


@dataclass
class ConflictReport:
    """冲突报告。

    Args:
        type: 冲突类型
        severity: 严重程度
        skills: 涉及的技能名称列表
        details: 冲突详情
    """
    type: ConflictType
    severity: ConflictSeverity
    skills: List[str]
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type.value,
            "severity": self.severity.value,
            "skills": self.skills,
            "details": self.details,
        }

    def __str__(self) -> str:
        return (
            f"[{self.severity.value.upper()}] {self.type.value} "
            f"involving: {', '.join(self.skills)}"
        )


@dataclass
class ConflictResult:
    """冲突解决结果。

    Args:
        has_conflict: 是否存在冲突
        selected: 选中的技能名称
        reason: 解决原因
        rejected: 被拒绝的技能名称列表
        report: 冲突报告
    """
    has_conflict: bool
    selected: Optional[str]
    reason: ConflictReason
    rejected: List[str] = field(default_factory=list)
    report: Optional[ConflictReport] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "has_conflict": self.has_conflict,
            "selected": self.selected,
            "reason": self.reason.value,
            "rejected": self.rejected,
            "report": self.report.to_dict() if self.report else None,
        }

    def __str__(self) -> str:
        if not self.has_conflict:
            return f"No conflict: {self.selected}"
        return f"Conflict resolved: {self.selected} wins ({self.reason.value})"


class ConflictResolver:
    """技能冲突解决器。

    提供冲突检测、解决和过滤功能。
    """

    @staticmethod
    def detect_conflicts(skills: List[Skill]) -> List[ConflictReport]:
        """检测技能列表中的冲突。

        Args:
            skills: 技能列表

        Returns:
            冲突报告列表
        """
        reports: List[ConflictReport] = []

        # 检测触发词重叠
        trigger_reports = ConflictResolver._detect_trigger_overlap(skills)
        reports.extend(trigger_reports)

        return reports

    @staticmethod
    def resolve_conflict(
        skills: List[Skill],
        policy: ConflictPolicy = ConflictPolicy.FIRST,
    ) -> ConflictResult:
        """解决技能冲突。

        Args:
            skills: 候选技能列表
            policy: 解决策略

        Returns:
            冲突解决结果
        """
        if not skills:
            return ConflictResult(
                has_conflict=False,
                selected=None,
                reason=ConflictReason.NO_CONFLICT,
            )

        if len(skills) == 1:
            return ConflictResult(
                has_conflict=False,
                selected=skills[0].name,
                reason=ConflictReason.NO_CONFLICT,
            )

        # 检测是否有冲突
        reports = ConflictResolver.detect_conflicts(skills)
        has_conflict = len(reports) > 0

        if not has_conflict:
            return ConflictResult(
                has_conflict=False,
                selected=skills[0].name,
                reason=ConflictReason.NO_CONFLICT,
            )

        # 根据策略选择胜者
        if policy == ConflictPolicy.FIRST:
            winner = skills[0]
            reason = ConflictReason.FIRST_WINS
        elif policy == ConflictPolicy.LAST:
            winner = skills[-1]
            reason = ConflictReason.LAST_WINS
        elif policy == ConflictPolicy.HIGHEST_PRIORITY:
            winner = ConflictResolver._highest_priority(skills)
            reason = ConflictReason.HIGHEST_PRIORITY
        elif policy == ConflictPolicy.LOWEST_PRIORITY:
            winner = ConflictResolver._lowest_priority(skills)
            reason = ConflictReason.LOWEST_PRIORITY
        else:
            winner = skills[0]
            reason = ConflictReason.FIRST_WINS

        rejected = [s.name for s in skills if s.name != winner.name]

        return ConflictResult(
            has_conflict=True,
            selected=winner.name,
            reason=reason,
            rejected=rejected,
            report=reports[0] if reports else None,
        )

    @staticmethod
    def resolve_all_conflicts(
        skills: List[Skill],
        policy: ConflictPolicy = ConflictPolicy.FIRST,
    ) -> List[ConflictResult]:
        """解决所有冲突。

        将所有技能按触发词分组,每组内解决冲突。

        Args:
            skills: 技能列表
            policy: 解决策略

        Returns:
            冲突解决结果列表 (仅包含有冲突的组)
        """
        # 按触发词分组
        trigger_groups: Dict[str, List[Skill]] = {}
        for skill in skills:
            for trigger in skill.triggers:
                trigger_lower = trigger.lower()
                trigger_groups.setdefault(trigger_lower, []).append(skill)

        results: List[ConflictResult] = []
        seen_groups: Set[frozenset] = set()

        for trigger, group in trigger_groups.items():
            if len(group) < 2:
                continue

            group_key = frozenset(s.name for s in group)
            if group_key in seen_groups:
                continue
            seen_groups.add(group_key)

            result = ConflictResolver.resolve_conflict(group, policy)
            if result.has_conflict:
                results.append(result)

        return results

    @staticmethod
    def filter_skills_by_conflict_policy(
        skills: List[Skill],
        policy: ConflictPolicy = ConflictPolicy.FIRST,
    ) -> List[Skill]:
        """根据冲突策略过滤技能列表。

        Args:
            skills: 技能列表
            policy: 冲突解决策略 (MERGE 时返回合并后的技能)

        Returns:
            无冲突的技能列表
        """
        if not skills:
            return []

        # 检测冲突
        conflicts = ConflictResolver.resolve_all_conflicts(skills, policy)
        if not conflicts:
            return skills

        # 收集所有被拒绝的技能
        rejected: Set[str] = set()
        for result in conflicts:
            rejected.update(result.rejected)

        # 返回未被拒绝的技能
        if policy == ConflictPolicy.MERGE:
            # 收集所有冲突组并合并
            winning_skills = [s for s in skills if s.name not in rejected]
            conflict_skills = [s for s in skills if s.name in rejected]
            if conflict_skills:
                # 将每个冲突组合并到对应的胜者
                for result in conflicts:
                    winner = next((s for s in winning_skills if s.name == result.selected), None)
                    if winner:
                        group_losers = [s for s in conflict_skills if s.name in result.rejected]
                        if group_losers:
                            merged = ConflictResolver.merge_skills([winner] + group_losers)
                            winning_skills = [s if s.name != winner.name else merged for s in winning_skills]
            return winning_skills
        else:
            return [s for s in skills if s.name not in rejected]

    @staticmethod
    def merge_skills(skills: List[Skill]) -> Skill:
        """合并多个技能为一个。

        Args:
            skills: 要合并的技能列表

        Returns:
            合并后的技能
        """
        if not skills:
            return Skill(name="empty")

        if len(skills) == 1:
            return skills[0]

        # 合并触发词
        all_triggers: List[str] = []
        seen_triggers: Set[str] = set()
        for skill in skills:
            for trigger in skill.triggers:
                if trigger not in seen_triggers:
                    all_triggers.append(trigger)
                    seen_triggers.add(trigger)

        # 合并指令
        instructions = "\n\n---\n\n".join(s.instructions for s in skills if s.instructions)

        # 合并描述
        descriptions = " | ".join(s.description for s in skills if s.description)

        # 使用第一个技能的分类
        category = skills[0].category

        # 合并元数据
        metadata = {}
        for skill in skills:
            metadata.update(skill.metadata)

        # 合并后的名称
        merged_name = "+".join(s.name for s in skills)

        return Skill(
            name=merged_name,
            description=descriptions,
            category=category,
            triggers=all_triggers,
            instructions=instructions,
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_trigger_overlap(skills: List[Skill]) -> List[ConflictReport]:
        """检测触发词重叠冲突。"""
        reports: List[ConflictReport] = []

        # 构建 trigger -> skills 映射
        trigger_map: Dict[str, List[Skill]] = {}
        for skill in skills:
            for trigger in skill.triggers:
                trigger_lower = trigger.lower()
                trigger_map.setdefault(trigger_lower, []).append(skill)

        # 检测重叠
        seen_pairs: Set[Tuple[str, str]] = set()
        for trigger_lower, group in trigger_map.items():
            if len(group) < 2:
                continue

            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    pair = tuple(sorted([group[i].name, group[j].name]))
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        reports.append(ConflictReport(
                            type=ConflictType.TRIGGER_OVERLAP,
                            severity=ConflictSeverity.WARNING,
                            skills=list(pair),
                            details={"trigger": trigger_lower, "overlap": [trigger_lower]},
                        ))

        return reports

    @staticmethod
    def _get_priority(skill: Skill) -> float:
        """获取技能优先级。"""
        priority = skill.metadata.get("priority", 5.0)
        try:
            return float(priority)
        except (ValueError, TypeError):
            return 5.0

    @staticmethod
    def _highest_priority(skills: List[Skill]) -> Skill:
        """返回优先级最高的技能。"""
        return max(skills, key=ConflictResolver._get_priority)

    @staticmethod
    def _lowest_priority(skills: List[Skill]) -> Skill:
        """返回优先级最低的技能。"""
        return min(skills, key=ConflictResolver._get_priority)
