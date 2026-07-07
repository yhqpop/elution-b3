"""Elution 技能注册表 — 技能索引与匹配。

提供:
  - register() / deregister() — 增删技能
  - list_skills() — 列出所有技能
  - find_by_trigger() — 按触发词匹配
  - find_by_category() — 按分类检索
  - build_context() — 构建匹配技能的 prompt 上下文
"""

import logging
from typing import Dict, List, Optional

from .skill import Skill

logger = logging.getLogger(__name__)


class SkillRegistry:
    """技能注册表。

    按名称索引,支持触发词和分类检索。

    Args:
        case_sensitive: 触发词匹配是否区分大小写 (默认 False)
    """

    def __init__(self, case_sensitive: bool = False):
        self._skills: Dict[str, Skill] = {}
        self._trigger_index: Dict[str, List[str]] = {}
        self._category_index: Dict[str, List[str]] = {}
        self.case_sensitive = case_sensitive

    def register(self, skill: Skill) -> None:
        """注册一个技能。

        如果同名技能已存在,则覆盖。

        Args:
            skill: 技能对象
        """
        # 移除旧的索引 (如果同名)
        if skill.name in self._skills:
            self._remove_trigger_index(skill.name)

        self._skills[skill.name] = skill

        # 构建触发词索引
        for trigger in skill.triggers:
            key = trigger if self.case_sensitive else trigger.lower()
            if key not in self._trigger_index:
                self._trigger_index[key] = []
            self._trigger_index[key].append(skill.name)

        # 构建分类索引
        if skill.category:
            cat = skill.category if self.case_sensitive else skill.category.lower()
            if cat not in self._category_index:
                self._category_index[cat] = []
            self._category_index[cat].append(skill.name)

        logger.debug("Registered skill: %s (triggers: %s, category: %s)",
                      skill.name, skill.triggers, skill.category)

    def deregister(self, name: str) -> bool:
        """移除一个技能。

        Args:
            name: 技能名称

        Returns:
            True 如果成功移除, False 如果不存在
        """
        if name not in self._skills:
            return False

        self._remove_trigger_index(name)
        self._skills.pop(name, None)

        # 清理分类索引
        for cat_list in self._category_index.values():
            if name in cat_list:
                cat_list.remove(name)

        logger.debug("Deregistered skill: %s", name)
        return True

    def get(self, name: str) -> Optional[Skill]:
        """按名称获取技能。

        Args:
            name: 技能名称

        Returns:
            技能对象,不存在则返回 None
        """
        return self._skills.get(name)

    def list_skills(self) -> List[Skill]:
        """列出所有已注册技能。

        Returns:
            技能列表
        """
        return list(self._skills.values())

    def list_names(self) -> List[str]:
        """列出所有已注册技能名称。

        Returns:
            名称列表
        """
        return list(self._skills.keys())

    def find_by_trigger(self, text: str) -> List[Skill]:
        """按触发词匹配技能。

        检查输入文本是否包含任何已注册触发词。

        Args:
            text: 用户输入文本

        Returns:
            匹配的技能列表 (去重)
        """
        search = text if self.case_sensitive else text.lower()
        matched_names = set()

        for trigger, skill_names in self._trigger_index.items():
            if trigger in search:
                matched_names.update(skill_names)

        return [
            self._skills[name]
            for name in matched_names
            if name in self._skills
        ]

    def find_by_category(self, category: str) -> List[Skill]:
        """按分类检索技能。

        Args:
            category: 分类名称

        Returns:
            匹配的技能列表
        """
        cat = category if self.case_sensitive else category.lower()
        names = self._category_index.get(cat, [])
        return [
            self._skills[name]
            for name in names
            if name in self._skills
        ]

    def build_context(self, query: str, max_skills: int = 3) -> str:
        """构建匹配技能的 prompt 上下文。

        优先使用触发词匹配,返回最多 max_skills 个技能的上下文。

        Args:
            query: 用户查询
            max_skills: 最大技能数

        Returns:
            技能上下文文本,无匹配则返回空字符串
        """
        from .skill import build_prompt_context

        matched = self.find_by_trigger(query)

        if not matched:
            return ""

        # 限制数量
        matched = matched[:max_skills]

        contexts = [
            build_prompt_context(skill, query)
            for skill in matched
        ]

        return "\n\n".join(contexts)

    @property
    def count(self) -> int:
        """已注册技能数量。"""
        return len(self._skills)

    def _remove_trigger_index(self, name: str) -> None:
        """从触发词索引中移除技能名称。"""
        keys_to_remove = []
        for key, skill_names in self._trigger_index.items():
            if name in skill_names:
                skill_names.remove(name)
                if not skill_names:
                    keys_to_remove.append(key)
        for key in keys_to_remove:
            del self._trigger_index[key]

    def __len__(self) -> int:
        return self.count

    def __contains__(self, name: str) -> bool:
        return name in self._skills

    def __repr__(self) -> str:
        return f"SkillRegistry(skills={self.count}, triggers={len(self._trigger_index)})"
