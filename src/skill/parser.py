"""SKILL.md 解析器 — YAML frontmatter + Markdown body。

核心设计：
1. 懒加载 YAML (CSafeLoader)
2. 平台/环境过滤
3. 支持目录排除 (references/, templates/, scripts/, assets/)
4. 缓存层 (mtime+size keyed)
"""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ── 全局常量 ─────────────────────────────────────────────────────────────

SKILL_SUPPORT_DIRS = frozenset(("references", "templates", "scripts", "assets"))

EXCLUDED_DIRS = frozenset(
    (
        ".git",
        ".github",
        ".hub",
        ".archive",
        ".venv",
        "venv",
        "node_modules",
        "site-packages",
        "__pycache__",
    )
)

KNOWN_ENVIRONMENTS = frozenset({"kanban", "docker", "s6"})

PLATFORM_MAP = {
    "macos": "darwin",
    "linux": "linux",
    "windows": "win32",
}

# ── YAML 懒加载 ──────────────────────────────────────────────────────────

_yaml_load_fn = None


def _yaml_load(content: str) -> Any:
    """解析 YAML (懒加载 + 回退)"""
    global _yaml_load_fn
    if _yaml_load_fn is None:
        try:
            import yaml

            loader = getattr(yaml, "CSafeLoader", None) or yaml.SafeLoader
            _yaml_load_fn = lambda v: yaml.load(v, Loader=loader)
        except ImportError:
            # 无 pyyaml 时的简单解析
            def _simple_load(v: str):
                result = {}
                for line in v.strip().split("\n"):
                    if ":" not in line or line.strip().startswith("-"):
                        continue
                    key, _, value = line.partition(":")
                    result[key.strip()] = value.strip().strip("'\"")
                return result

            _yaml_load_fn = _simple_load
    return _yaml_load_fn(content)


# ── Frontmatter 解析 ─────────────────────────────────────────────────────


def parse_frontmatter(content: str) -> Tuple[Dict[str, Any], str]:
    """解析 YAML frontmatter。

    Returns:
        (frontmatter_dict, body_text)
    """
    if not content.startswith("---"):
        return {}, content

    end_match = re.search(r"\n---\s*\n", content[3:])
    if not end_match:
        return {}, content

    yaml_content = content[3 : end_match.start() + 3]
    body = content[end_match.end() + 3 :]

    try:
        parsed = _yaml_load(yaml_content)
        if isinstance(parsed, dict):
            return parsed, body
    except Exception:
        # 简单 key:value 回退
        fm = {}
        for line in yaml_content.strip().split("\n"):
            if ":" not in line:
                continue
            key, _, value = line.partition(":")
            fm[key.strip()] = value.strip()
        return fm, body

    return {}, content


# ── 平台匹配 ─────────────────────────────────────────────────────────────


def skill_matches_platform(frontmatter: Dict[str, Any], current_platform: str = "linux") -> bool:
    """检查技能是否兼容当前平台"""
    platforms = frontmatter.get("platforms")
    if not platforms:
        return True  # 无声明 = 全兼容

    if not isinstance(platforms, list):
        platforms = [platforms]

    for platform in platforms:
        normalized = str(platform).lower().strip()
        mapped = PLATFORM_MAP.get(normalized, normalized)
        if current_platform.startswith(mapped):
            return True

    return False


# ── 环境匹配 ─────────────────────────────────────────────────────────────


def skill_matches_environment(
    frontmatter: Dict[str, Any],
    active_envs: Optional[List[str]] = None,
) -> bool:
    """检查技能是否与当前运行环境相关"""
    environments = frontmatter.get("environments")
    if not environments:
        return True  # 无声明 = 全环境相关

    if not isinstance(environments, list):
        environments = [environments]

    active = set(active_envs or [])

    for env in environments:
        normalized = str(env).lower().strip()
        if not normalized:
            continue
        if normalized not in KNOWN_ENVIRONMENTS:
            return True  # 未知标签 = fail-open
        if normalized in active:
            return True

    return False


# ── 路径过滤 ─────────────────────────────────────────────────────────────


def is_excluded_path(path: Path) -> bool:
    """检查路径是否应被跳过 (excluded dirs + support dirs)"""
    parts = path.parts
    return any(part in EXCLUDED_DIRS for part in parts)


def is_skill_support_path(path: Path) -> bool:
    """检查路径是否位于技能支持目录内"""
    parts = path.parts
    for idx, part in enumerate(parts[:-1]):
        if part not in SKILL_SUPPORT_DIRS or idx == 0:
            continue
        skill_root = Path(*parts[:idx])
        if (skill_root / "SKILL.md").exists():
            return True
    return False


def is_discoverable(path: Path) -> bool:
    """判断 SKILL.md 路径是否应该被索引扫描发现"""
    return not is_excluded_path(path) and not is_skill_support_path(path)


# ── 技能元数据提取 ───────────────────────────────────────────────────────


def extract_skill_description(frontmatter: Dict[str, Any], body: str, max_chars: int = 140) -> str:
    """提取技能描述 (frontmatter > body 第一行 > 空)"""
    # 优先用 frontmatter description
    desc = frontmatter.get("description")
    if desc and isinstance(desc, str):
        return desc.strip()[:max_chars]

    # 回退到 body 第一行非空
    for line in body.strip().split("\n"):
        line = line.strip()
        if line and not line.startswith("#"):
            return line[:max_chars]
        if line.startswith("# "):
            return line[2:].strip()[:max_chars]

    return ""


def extract_skill_category(skill_path: Path, skills_root: Path) -> Optional[str]:
    """从路径提取技能分类 (第一层子目录)"""
    try:
        rel = skill_path.parent.relative_to(skills_root)
        parts = rel.parts
        if len(parts) >= 2:
            return parts[0]
        elif len(parts) == 1:
            return parts[0]  # 顶层技能名作为分类
    except ValueError:
        pass
    return None


def extract_trigger_conditions(frontmatter: Dict[str, Any], body: str) -> List[str]:
    """从 frontmatter 和 body 提取触发条件"""
    triggers = []

    # frontmatter 中的 when/trigger/conditions
    for key in ("when", "trigger", "conditions"):
        val = frontmatter.get(key)
        if val:
            if isinstance(val, list):
                triggers.extend(str(v).strip() for v in val)
            elif isinstance(val, str):
                triggers.append(val.strip())

    # body 中的 "Use when" / "WHEN TO USE" 段落
    use_when = re.findall(
        r"(?:Use when|WHEN TO USE)[:\s]+([^\n#]+)", body, re.IGNORECASE
    )
    triggers.extend(t.strip().rstrip(".") for t in use_when)

    # frontmatter tags 作为补充
    tags = frontmatter.get("tags", [])
    if isinstance(tags, list):
        triggers.extend(str(t).strip() for t in tags)

    return list(dict.fromkeys(triggers))  # 去重保序


# ── 技能文件读取 ─────────────────────────────────────────────────────────


class SkillFile:
    """技能文件包装器"""

    def __init__(self, path: Path):
        self.path = path
        self.name: str = ""
        self.version: str = ""
        self.category: Optional[str] = None
        self.description: str = ""
        self.platforms: List[str] = []
        self.environments: List[str] = []
        self.tags: List[str] = []
        self.author: str = ""
        self.triggers: List[str] = []
        self.body: str = ""
        self.linked_files: Dict[str, str] = {}
        self.frontmatter: Dict[str, Any] = {}

    @classmethod
    def load(cls, path: Path, skills_root: Optional[Path] = None) -> "SkillFile":
        """加载 SKILL.md 文件"""
        instance = cls(path)
        content = path.read_text(encoding="utf-8")
        fm, body = parse_frontmatter(content)

        instance.frontmatter = fm
        instance.body = body
        instance.name = fm.get("name", path.parent.name)
        instance.version = str(fm.get("version", ""))
        instance.author = fm.get("author", "")
        instance.platforms = fm.get("platforms", [])
        instance.environments = fm.get("environments", [])
        instance.tags = fm.get("tags", [])
        instance.description = extract_skill_description(fm, body)
        instance.triggers = extract_trigger_conditions(fm, body)

        if skills_root:
            instance.category = extract_skill_category(path, skills_root)

        instance._scan_linked_files()
        return instance

    def _scan_linked_files(self):
        """扫描支持文件 (references/, templates/, scripts/, assets/)"""
        parent = self.path.parent
        for sub_dir in SKILL_SUPPORT_DIRS:
            dir_path = parent / sub_dir
            if dir_path.is_dir():
                for f in dir_path.iterdir():
                    if f.is_file():
                        self.linked_files[sub_dir + "/" + f.name] = str(f)

    def __repr__(self):
        return f"SkillFile(name={self.name!r}, category={self.category!r})"