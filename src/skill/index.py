"""技能索引 — 扫描、缓存、过滤技能目录。

核心设计：
1. 扫描所有 SKILL.md 文件
2. mtime+size 缓存 (避免重复扫描)
3. 按分类分组
4. 平台/环境过滤
5. 禁用列表支持
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from src.skill.parser import (
    SkillFile,
    is_discoverable,
    parse_frontmatter,
    skill_matches_environment,
    skill_matches_platform,
)

logger = logging.getLogger(__name__)


class SkillIndex:
    """技能索引管理器"""

    def __init__(
        self,
        skills_dirs: Optional[List[Path]] = None,
        disabled_skills: Optional[Set[str]] = None,
        platform: str = "linux",
        environments: Optional[List[str]] = None,
    ):
        self.skills_dirs = [Path(d) for d in (skills_dirs or [])]
        self.disabled_skills = disabled_skills or set()
        self.platform = platform
        self.environments = environments or []
        self._cache: Dict[str, SkillFile] = {}
        self._manifest: Dict[str, Tuple[float, int]] = {}

    def build_manifest(self, skills_dir: Path) -> Dict[str, Tuple[float, int]]:
        """构建目录内所有 SKILL.md 的 mtime/size manifest"""
        manifest = {}
        if not skills_dir.exists():
            return manifest

        for filename in ("SKILL.md", "DESCRIPTION.md"):
            for skill_path in skills_dir.rglob(filename):
                if not is_discoverable(skill_path):
                    continue
                try:
                    stat = skill_path.stat()
                    manifest[str(skill_path)] = (stat.st_mtime_ns, stat.st_size)
                except OSError:
                    pass

        return manifest

    def needs_rebuild(self, skills_dir: Path) -> bool:
        """检查是否需要重建缓存"""
        new_manifest = self.build_manifest(skills_dir)
        old_manifest = self._manifest.get(str(skills_dir), {})

        if set(new_manifest.keys()) != set(old_manifest.keys()):
            return True

        for path_str, (mtime, size) in new_manifest.items():
            old = old_manifest.get(path_str)
            if old != (mtime, size):
                return True

        return False

    def scan_dir(self, skills_dir: Path) -> List[SkillFile]:
        """扫描单个技能目录"""
        skills = []

        if not skills_dir.exists():
            logger.debug("技能目录不存在: %s", skills_dir)
            return skills

        for filename in ("SKILL.md", "DESCRIPTION.md"):
            for skill_path in skills_dir.rglob(filename):
                if not is_discoverable(skill_path):
                    continue

                path_str = str(skill_path)

                if self.needs_rebuild(skills_dir):
                    self._manifest[str(skills_dir)] = self.build_manifest(skills_dir)

                if path_str in self._cache:
                    skills.append(self._cache[path_str])
                    continue

                try:
                    skill = SkillFile.load(skill_path, skills_root=skills_dir)
                except Exception as e:
                    logger.warning("加载技能失败 %s: %s", skill_path, e)
                    continue

                # 平台过滤
                if not skill_matches_platform(skill.frontmatter, self.platform):
                    logger.debug("跳过不兼容平台: %s (需要 %s, 当前 %s)",
                               skill.name, skill.platforms, self.platform)
                    continue

                # 环境过滤
                if not skill_matches_environment(skill.frontmatter, self.environments):
                    logger.debug("跳过不相关环境: %s", skill.name)
                    continue

                # 禁用过滤
                if skill.name in self.disabled_skills:
                    logger.debug("跳过已禁用技能: %s", skill.name)
                    continue

                self._cache[path_str] = skill
                skills.append(skill)

        return skills

    def scan_all(self) -> List[SkillFile]:
        """扫描所有技能目录"""
        all_skills = []
        for skills_dir in self.skills_dirs:
            all_skills.extend(self.scan_dir(skills_dir))
        return all_skills

    def get_by_name(self, name: str) -> Optional[SkillFile]:
        """按名称查找技能"""
        for skill in self._cache.values():
            if skill.name == name:
                return skill
        return None

    def list_categories(self) -> Dict[str, List[str]]:
        """按分类列出技能"""
        categories: Dict[str, List[str]] = {}
        for skill in self._cache.values():
            cat = skill.category or "root"
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(skill.name)
        return categories

    def clear_cache(self):
        """清除缓存"""
        self._cache.clear()
        self._manifest.clear()

    def __len__(self):
        return len(self._cache)

    def __repr__(self):
        return f"SkillIndex(dirs={len(self.skills_dirs)}, skills={len(self._cache)})"