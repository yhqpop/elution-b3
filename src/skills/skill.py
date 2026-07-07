"""Elution 技能定义 — 单个技能的数据结构与解析。

SKILL.md 格式:

  ---
  name: my-skill
  description: Brief description of what this skill does
  category: devops  # optional
  triggers:
    - "deploy"
    - "release"
  ---

  # Skill Name

  ## Overview
  What this skill does.

  ## Steps
  1. Step one
  2. Step two

  ## Pitfalls
  Common mistakes to avoid.
"""

import logging
import re
import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class Skill:
    """技能定义。

    Args:
        name: 技能名称 (唯一标识)
        description: 技能描述
        category: 分类 (可选)
        triggers: 触发关键词列表
        instructions: 完整指令文本 (SKILL.md body)
        metadata: 额外元数据
    """
    name: str
    description: str = ""
    category: str = ""
    triggers: List[str] = field(default_factory=list)
    instructions: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    source_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "triggers": self.triggers,
            "instructions": self.instructions,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Skill":
        """从字典创建技能 (用于持久化/反序列化)。"""
        return cls(
            name=data["name"],
            description=data.get("description", ""),
            category=data.get("category", ""),
            triggers=data.get("triggers", []),
            instructions=data.get("instructions", ""),
            metadata=data.get("metadata", {}),
        )


def parse_skill_md(content: str, source_path: Optional[str] = None) -> Skill:
    """解析 SKILL.md 文件内容。

    格式: YAML frontmatter (---包裹) + markdown body

    Args:
        content: SKILL.md 文件内容
        source_path: 源文件路径 (可选)

    Returns:
        解析后的 Skill 对象

    Raises:
        ValueError: frontmatter 解析失败或缺少 name 字段
    """
    # 提取 YAML frontmatter
    frontmatter = {}
    body = content

    # 匹配 --- 包裹的 frontmatter
    fm_pattern = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
    match = fm_pattern.match(content)

    if match:
        fm_text = match.group(1)
        body = content[match.end():]

        try:
            frontmatter = yaml.safe_load(fm_text) or {}
        except yaml.YAMLError as e:
            logger.warning("Failed to parse YAML frontmatter: %s", e)
            # 降级: 从原始文本提取 name 字段
            name_match = re.search(r"^name:\s*(.+)$", fm_text, re.MULTILINE)
            if name_match:
                frontmatter = {"name": name_match.group(1).strip()}
            frontmatter = frontmatter or {}

    # 必填字段
    name = frontmatter.get("name", "").strip()
    if not name:
        # 尝试从源路径推导
        if source_path:
            name = Path(source_path).parent.name
        else:
            # 最后兜底: 使用 "unnamed" 避免崩溃
            logger.warning("SKILL.md has no 'name' and no source_path — using 'unnamed'")
            name = "unnamed"

    # 可选字段
    description = frontmatter.get("description", "").strip()
    category = frontmatter.get("category", "").strip()
    triggers_raw = frontmatter.get("triggers", [])
    triggers = triggers_raw if isinstance(triggers_raw, list) else []

    # body 就是指令
    instructions = body.strip()

    # 额外元数据 (排除已处理的字段)
    reserved_keys = {"name", "description", "category", "triggers"}
    metadata = {k: v for k, v in frontmatter.items() if k not in reserved_keys}

    return Skill(
        name=name,
        description=description,
        category=category,
        triggers=triggers,
        instructions=instructions,
        metadata=metadata,
        source_path=source_path,
    )


def build_skill_md(skill: Skill) -> str:
    """将 Skill 对象序列化为 SKILL.md 格式。

    Args:
        skill: 技能对象

    Returns:
        SKILL.md 格式字符串
    """
    frontmatter = {
        "name": skill.name,
        "description": skill.description,
    }
    if skill.category:
        frontmatter["category"] = skill.category
    if skill.triggers:
        frontmatter["triggers"] = skill.triggers
    if skill.metadata:
        frontmatter.update(skill.metadata)

    fm_text = yaml.dump(frontmatter, default_flow_style=False, allow_unicode=True)

    return f"---\n{fm_text}---\n\n{skill.instructions}"


def build_prompt_context(skill: Skill, query: str = "") -> str:
    """构建技能指令的 prompt 上下文片段。

    Args:
        skill: 技能对象
        query: 用户查询 (用于注入上下文)

    Returns:
        可直接注入 prompt 的文本
    """
    lines = [f"[Skill: {skill.name}]"]
    if skill.description:
        lines.append(skill.description)
    if query:
        lines.append(f"\nContext: {query}")
    if skill.instructions:
        lines.append(f"\n{skill.instructions}")
    return "\n".join(lines)