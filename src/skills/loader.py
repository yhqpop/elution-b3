"""Elution 技能加载器 — 从文件系统扫描并加载技能。

加载路径:
  skills_dir/
    <skill_name>/
      SKILL.md          # 技能定义 (必须)
      scripts/          # 可选脚本
      templates/        # 可选模板
      references/       # 可选参考文档

使用方式:
  loader = SkillLoader("/path/to/skills")
  skills = loader.load_all()
  # 或
  skill = loader.load("my-skill")
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

from .skill import Skill, parse_skill_md
from .registry import SkillRegistry

logger = logging.getLogger(__name__)


class SkillLoader:
    """技能加载器。

    Args:
        skills_dir: 技能目录路径
    """

    SKILL_FILE = "SKILL.md"

    def __init__(self, skills_dir: str):
        self.skills_dir = Path(skills_dir)

    @property
    def is_valid(self) -> bool:
        """技能目录是否存在且为目录。"""
        return self.skills_dir.exists() and self.skills_dir.is_dir()

    def discover(self) -> List[Dict]:
        """发现技能目录中的技能。

        扫描 skills_dir 下所有包含 SKILL.md 的子目录。

        Returns:
            技能信息列表 (name, path, category)
        """
        if not self.is_valid:
            logger.warning("Skills directory not found: %s", self.skills_dir)
            return []

        skills = []
        for sub_dir in sorted(self.skills_dir.iterdir()):
            if sub_dir.is_dir():
                skill_file = sub_dir / self.SKILL_FILE
                if skill_file.exists():
                    skills.append({
                        "name": sub_dir.name,
                        "path": str(skill_file),
                    })

        logger.info("Discovered %d skills in %s", len(skills), self.skills_dir)
        return skills

    def load(self, name: str) -> Optional[Skill]:
        """按名称加载单个技能。

        Args:
            name: 技能名称 (目录名)

        Returns:
            技能对象,不存在则返回 None
        """
        skill_file = self.skills_dir / name / self.SKILL_FILE

        if not skill_file.exists():
            logger.warning("Skill not found: %s (looked at %s)", name, skill_file)
            return None

        try:
            content = skill_file.read_text(encoding="utf-8")
            skill = parse_skill_md(content, str(skill_file))

            # 附加脚本/模板信息
            skill.metadata["has_scripts"] = (self.skills_dir / name / "scripts").is_dir()
            skill.metadata["has_templates"] = (self.skills_dir / name / "templates").is_dir()
            skill.metadata["has_references"] = (self.skills_dir / name / "references").is_dir()

            logger.info("Loaded skill: %s", skill.name)
            return skill

        except Exception as e:
            logger.error("Failed to load skill %s: %s", name, e)
            return None

    def load_all(self) -> List[Skill]:
        """加载目录中所有技能。

        Returns:
            技能列表
        """
        discovered = self.discover()
        skills = []

        for info in discovered:
            skill = self.load(info["name"])
            if skill is not None:
                skills.append(skill)

        logger.info("Loaded %d/%d skills", len(skills), len(discovered))
        return skills

    def load_into_registry(self, registry: SkillRegistry) -> int:
        """加载所有技能到注册表。

        Args:
            registry: 目标技能注册表

        Returns:
            成功加载的技能数量
        """
        skills = self.load_all()
        count = 0

        for skill in skills:
            registry.register(skill)
            count += 1

        return count

    def reload(self, name: str, registry: SkillRegistry) -> bool:
        """重新加载一个技能。

        Args:
            name: 技能名称
            registry: 技能注册表

        Returns:
            True 如果重新加载成功
        """
        # 先卸载旧版
        registry.deregister(name)

        # 重新加载
        skill = self.load(name)
        if skill is not None:
            registry.register(skill)
            return True

        return False
