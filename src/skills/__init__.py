"""Elution 技能系统 — 可复用的能力模块。

技能结构:
  skills/
    <skill_name>/
      SKILL.md          # 技能定义 (YAML frontmatter + markdown)
      scripts/          # 可选脚本
      templates/        # 可选模板
      references/       # 可选参考文档

逆向参考: Hermes ~/.hermes/skills/ 架构
"""

from .skill import Skill
from .registry import SkillRegistry
from .loader import SkillLoader

__all__ = ["Skill", "SkillRegistry", "SkillLoader"]
