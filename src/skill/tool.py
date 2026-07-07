"""技能工具 — skill_view 和 skill_manage。

模拟 Hermes 的 skill_view 和 skill_manage 接口。

skill_view(name, file_path=None)
  - name: 技能名称
  - file_path: 可选的支持文件路径

skill_manage(action, name, ...)
  - action: create/patch/edit/delete/write_file/remove_file
  - name: 技能名称
  - content: 完整 SKILL.md 内容
  - old_string/new_string: patch 模式
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.skill.index import SkillIndex
from src.skill.parser import SkillFile, parse_frontmatter

logger = logging.getLogger(__name__)


class SkillTool:
    """技能查看与管理工具"""

    def __init__(self, skills_dirs: List[Path], index: SkillIndex):
        self.skills_dirs = [Path(d) for d in skills_dirs]
        self.index = index

    # ── skill_view ─────────────────────────────────────────────────────

    def skill_view(self, name: str, file_path: Optional[str] = None) -> Dict[str, Any]:
        """查看技能内容。

        Args:
            name: 技能名称
            file_path: 可选的支持文件路径 (如 references/api.md)

        Returns:
            包含技能元数据和内容的字典
        """
        skill = self._find_skill(name)
        if skill is None:
            return {
                "status": "not_found",
                "name": name,
                "message": f"技能 '{name}' 未找到",
            }

        if file_path:
            # 返回支持文件内容
            if file_path in skill.linked_files:
                file_abs = skill.linked_files[file_path]
                content = Path(file_abs).read_text(encoding="utf-8")
                return {
                    "status": "ok",
                    "name": skill.name,
                    "file_path": file_path,
                    "content": content,
                }
            else:
                available = list(skill.linked_files.keys())
                return {
                    "status": "file_not_found",
                    "name": skill.name,
                    "requested": file_path,
                    "available": available,
                }

        # 返回主 SKILL.md 内容
        return {
            "status": "ok",
            "name": skill.name,
            "version": skill.version,
            "category": skill.category,
            "description": skill.description,
            "platforms": skill.platforms,
            "environments": skill.environments,
            "tags": skill.tags,
            "author": skill.author,
            "triggers": skill.triggers,
            "body": skill.body,
            "linked_files": list(skill.linked_files.keys()),
            "path": str(skill.path),
        }

    # ── skill_manage ──────────────────────────────────────────────────

    def skill_manage(
        self,
        action: str,
        name: str,
        content: Optional[str] = None,
        old_string: Optional[str] = None,
        new_string: Optional[str] = None,
        category: Optional[str] = None,
        file_path: Optional[str] = None,
        file_content: Optional[str] = None,
        replace_all: bool = False,
    ) -> Dict[str, Any]:
        """管理技能 (创建/修改/删除)。

        Args:
            action: create/patch/edit/delete/write_file/remove_file
            name: 技能名称
            content: 完整 SKILL.md 内容
            old_string: patch 时的旧文本
            new_string: patch 时的新文本
            category: 分类 (create 时)
            file_path: 支持文件路径 (write_file/remove_file)
            file_content: 支持文件内容 (write_file)
            replace_all: patch 时是否替换所有匹配
        """
        if action == "create":
            return self._create_skill(name, content, category)
        elif action == "edit":
            return self._edit_skill(name, content)
        elif action == "patch":
            return self._patch_skill(name, old_string, new_string, replace_all, file_path)
        elif action == "delete":
            return self._delete_skill(name)
        elif action == "write_file":
            return self._write_support_file(name, file_path, file_content)
        elif action == "remove_file":
            return self._remove_support_file(name, file_path)
        else:
            return {
                "status": "error",
                "message": f"未知操作: {action}",
                "valid_actions": [
                    "create",
                    "edit",
                    "patch",
                    "delete",
                    "write_file",
                    "remove_file",
                ],
            }

    def _create_skill(
        self, name: str, content: Optional[str], category: Optional[str]
    ) -> Dict[str, Any]:
        """创建新技能"""
        if not content:
            return {"status": "error", "message": "创建技能需要提供 content"}

        if category:
            skill_dir = self.skills_dirs[0] / category / name
        else:
            skill_dir = self.skills_dirs[0] / name

        skill_dir.mkdir(parents=True, exist_ok=True)
        skill_path = skill_dir / "SKILL.md"

        if skill_path.exists():
            return {"status": "error", "message": f"技能 '{name}' 已存在"}

        skill_path.write_text(content, encoding="utf-8")

        # 重建索引
        self.index.clear_cache()
        self.index.scan_all()

        return {
            "status": "ok",
            "action": "create",
            "name": name,
            "path": str(skill_path),
            "category": category,
        }

    def _edit_skill(self, name: str, content: Optional[str]) -> Dict[str, Any]:
        """完整重写技能"""
        if not content:
            return {"status": "error", "message": "编辑技能需要提供 content"}

        skill = self._find_skill(name)
        if skill is None:
            return {"status": "not_found", "name": name}

        skill.path.write_text(content, encoding="utf-8")

        # 重建索引
        self.index.clear_cache()
        self.index.scan_all()

        return {
            "status": "ok",
            "action": "edit",
            "name": name,
            "path": str(skill.path),
        }

    def _patch_skill(
        self,
        name: str,
        old_string: Optional[str],
        new_string: Optional[str],
        replace_all: bool = False,
        file_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """补丁式修改技能"""
        if old_string is None:
            return {"status": "error", "message": "patch 需要提供 old_string"}
        if new_string is None:
            return {"status": "error", "message": "patch 需要提供 new_string"}

        skill = self._find_skill(name)
        if skill is None:
            return {"status": "not_found", "name": name}

        if file_path:
            if file_path not in skill.linked_files:
                return {
                    "status": "file_not_found",
                    "name": name,
                    "requested": file_path,
                }
            target_path = Path(skill.linked_files[file_path])
        else:
            target_path = skill.path

        current = target_path.read_text(encoding="utf-8")
        if old_string not in current:
            return {
                "status": "not_found",
                "message": f"old_string 未在 {target_path} 中找到",
            }

        if replace_all:
            new_content = current.replace(old_string, new_string)
        else:
            new_content = current.replace(old_string, new_string, 1)

        target_path.write_text(new_content, encoding="utf-8")

        # 重建索引
        self.index.clear_cache()
        self.index.scan_all()

        return {
            "status": "ok",
            "action": "patch",
            "name": name,
            "path": str(target_path),
            "replace_all": replace_all,
        }

    def _delete_skill(self, name: str) -> Dict[str, Any]:
        """删除技能"""
        import shutil

        skill = self._find_skill(name)
        if skill is None:
            return {"status": "not_found", "name": name}

        skill_dir = skill.path.parent
        shutil.rmtree(skill_dir, ignore_errors=True)

        # 重建索引
        self.index.clear_cache()
        self.index.scan_all()

        return {
            "status": "ok",
            "action": "delete",
            "name": name,
            "path": str(skill_dir),
        }

    def _write_support_file(
        self, name: str, file_path: Optional[str], file_content: Optional[str]
    ) -> Dict[str, Any]:
        """写入支持文件"""
        if not file_path:
            return {"status": "error", "message": "write_file 需要提供 file_path"}
        if file_content is None:
            return {"status": "error", "message": "write_file 需要提供 file_content"}

        skill = self._find_skill(name)
        if skill is None:
            return {"status": "not_found", "name": name}

        target = skill.path.parent / file_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(file_content, encoding="utf-8")

        self.index.clear_cache()
        self.index.scan_all()

        return {
            "status": "ok",
            "action": "write_file",
            "name": name,
            "path": str(target),
        }

    def _remove_support_file(
        self, name: str, file_path: Optional[str]
    ) -> Dict[str, Any]:
        """删除支持文件"""
        if not file_path:
            return {"status": "error", "message": "remove_file 需要提供 file_path"}

        skill = self._find_skill(name)
        if skill is None:
            return {"status": "not_found", "name": name}

        target = skill.path.parent / file_path
        if target.exists():
            target.unlink()
            self.index.clear_cache()
            self.index.scan_all()

        return {
            "status": "ok",
            "action": "remove_file",
            "name": name,
            "path": str(target),
        }

    # ── 内部方法 ──────────────────────────────────────────────────────

    def _find_skill(self, name: str) -> Optional[SkillFile]:
        """查找技能 (优先用索引，回退全扫描)"""
        skill = self.index.get_by_name(name)
        if skill:
            return skill

        # 回退：扫描所有目录
        for skills_dir in self.skills_dirs:
            for filename in ("SKILL.md",):
                for skill_path in skills_dir.rglob(filename):
                    if skill_path.parent.name == name:
                        return SkillFile.load(skill_path, skills_root=skills_dir)

        return None

    def list_skills(self) -> List[Dict[str, str]]:
        """列出所有技能 (名称 + 描述)"""
        skills = self.index.scan_all()
        return [
            {
                "name": s.name,
                "category": s.category or "",
                "description": s.description[:100],
            }
            for s in skills
        ]

    def build_available_skills_prompt(self) -> str:
        """构建 <available_skills> 提示块"""
        skills = self.index.scan_all()
        if not skills:
            return ""

        categories = {}
        for s in skills:
            cat = s.category or "root"
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(s)

        lines = ["<available_skills>"]
        for cat, cat_skills in sorted(categories.items()):
            for s in sorted(cat_skills, key=lambda x: x.name):
                desc = (s.description or "(no description)")[:120]
                lines.append(f"  {cat}:{s.name}: {desc}")

        lines.append("</available_skills>")
        return "\n".join(lines)
