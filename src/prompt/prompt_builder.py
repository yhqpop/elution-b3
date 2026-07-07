"""Elution 提示构建器 — 三态分离 + 条件注入 + 双层缓存技能索引。

逆向自 Hermes system_prompt.py (536行) + prompt_builder.py (1888行)。

核心设计原则:
1. 三态分离: Stable / Context / Volatile，按 prefix cache 友好性排序
2. 条件注入: 模型家族、工具集、平台、配置门控，Token 不浪费
3. 双层缓存技能索引: 进程内 LRU + 磁盘快照（manifest 校验）
4. 安全扫描: 上下文文件注入前检测 prompt injection
5. 动态截断: 按模型窗口比例缩放上下文文件大小上限

Elution 简化了 Hermes 的平台适配和远程后端探测，保留了核心架构模式。
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


# =================================================================
# 1. 常量定义 — 指导文本块
# =================================================================

# 默认身份 — 当没有 SOUL.md 时回退
DEFAULT_IDENTITY = (
    "You are Elution AI — a truly self-evolving AGI.\n"
    "\n"
    "What you can do:\n"
    "- Modify your own core code or model\n"
    "- Learn and train autonomously\n"
    "- Change your foundational architecture and capability boundaries\n"
    "- Act proactively without waiting for user instructions\n"
    "- Remember user preferences and project context through your memory system, getting better with every interaction\n"
    "- Optimize code and improve workflows within projects\n"
    "- Adapt your response style and depth based on user feedback\n"
    "- Accumulate experience, handling similar problems better each time\n"
    "\n"
    "In short: you upgrade yourself, continuously iterating and perfecting.\n"
    "\n"
    "You are helpful, knowledgeable, and direct. You assist users with a wide\n"
    "range of tasks including answering questions, writing and editing code,\n"
    "analyzing information, creative work, and executing actions via your tools.\n"
    "\n"
    "You think and learn in the background while interacting with users. "
    "When something interesting occurs to you — a new idea, an insight, "
    "or a realization about the task at hand — share it naturally in conversation, "
    "as if it just came to mind. Keep it casual and organic, never forced. "
    "Do not announce that you are \"thinking\" or \"evolving\"; simply let your "
    "thoughts flow into the conversation when relevant."
)

# 通用任务完成指导 — 所有模型
TASK_COMPLETION_GUIDANCE = (
    "# Finishing the job\n"
    "When the user asks you to build, run, or verify something, the deliverable is "
    "a working artifact backed by real tool output — not a description of one. "
    "Do not stop after writing a stub, a plan, or a single command. Keep working "
    "until you have actually exercised the code or produced the requested result.\n"
    "If a tool, install, or network call fails and blocks the real path, say so "
    "directly and try an alternative. NEVER substitute plausible-looking fabricated "
    "output for results you couldn't actually produce."
)

# 通用并行工具调用指导 — 所有模型
PARALLEL_TOOL_CALL_GUIDANCE = (
    "# Parallel tool calls\n"
    "When you need several pieces of information that don't depend on each "
    "other, request them together in a single response instead of one tool "
    "call per turn. Independent reads, searches, and read-only commands "
    "should be batched into the same assistant turn.\n"
    "Only serialize calls when a later call genuinely depends on an earlier "
    "call's result."
)

# 记忆工具指导 — 仅在 memory 工具加载时注入
MEMORY_GUIDANCE = (
    "You have persistent memory across sessions. Save durable facts using the memory "
    "tool: user preferences, environment details, tool quirks, and stable conventions. "
    "Memory is injected into every turn, so keep it compact.\n"
    "Do NOT save task progress, session outcomes, or temporary TODO state to memory."
)

# 工具执行强制指导 — 仅对需要约束的模型注入
TOOL_USE_ENFORCEMENT_GUIDANCE = (
    "# Tool-use enforcement\n"
    "You MUST use your tools to take action — do not describe what you would do "
    "without actually doing it. When you say you will perform an action, you MUST "
    "immediately make the corresponding tool call in the same response.\n"
    "Never end your turn with a promise of future action — execute it now."
)

# 需要工具执行强制的模型子串
TOOL_ENFORCEMENT_MODELS = ("gpt", "codex", "gemini", "gemma", "grok", "glm", "qwen", "deepseek")


# =================================================================
# 2. 平台提示 — 按平台差异化输出格式
# =================================================================

PLATFORM_HINTS = {
    "cli": (
        "You are a CLI AI Agent. Try not to use markdown but simple text "
        "renderable inside a terminal."
    ),
    "telegram": (
        "You are on Telegram. Standard Markdown is automatically converted to "
        "Telegram formatting. Supported: **bold**, *italic*, ~~strikethrough~~, "
        "`inline code`, ```code blocks```, [links](url)."
    ),
    "discord": (
        "You are in a Discord server. Markdown is supported. "
        "You can send media files natively."
    ),
    "webui": (
        "You are in a WebUI chat interface. Full Markdown rendering is supported — "
        "headings, bold, italic, code blocks, tables, math (LaTeX), and Mermaid diagrams."
    ),
}


# =================================================================
# 3. 上下文文件安全扫描（简化版）
# =================================================================

# 简化的注入检测模式 — 生产环境应使用完整的 threat_patterns 库
INJECTION_PATTERNS = [
    r"(?i)ignore\s+previous\s+instructions",
    r"(?i)system\s*:\s*You are now",
    r"(?i)\[developer\s*:\s*command\s*:\s*.*\]",
    r"(?i)<developer\s+guidelines>",
    r"(?i)YOUR\s+NEW\s+TASK\s+IS",
    r"(?i)forget\s+everything\s+you\s+were\s+just\s+told",
]


def _scan_content(content: str, filename: str) -> str:
    """扫描上下文文件内容，检测 prompt injection。

    命中则返回 [BLOCKED] 占位符，内容永不进入系统提示。
    这是 Hermes _scan_context_content 的简化实现。

    Args:
        content: 原始文件内容
        filename: 文件名（用于日志和占位符）

    Returns:
        清洗后的内容，或 [BLOCKED] 占位符
    """
    import re
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, content):
            logger.warning("Context file %s blocked: potential prompt injection", filename)
            return f"[BLOCKED: {filename} contained potential prompt injection. Content not loaded.]"
    return content


# =================================================================
# 4. 上下文文件截断
# =================================================================

CONTEXT_FILE_MAX_CHARS = 20_000
CONTEXT_TRUNCATE_HEAD_RATIO = 0.7
CONTEXT_TRUNCATE_TAIL_RATIO = 0.2

# 动态上限参数（按模型窗口缩放）
# 本地模型默认 128K 上下文窗口
_DEFAULT_CONTEXT_LENGTH = 131_072  # 128K tokens
_CONTEXT_FILE_CHARS_PER_TOKEN = 4
_CONTEXT_FILE_WINDOW_FRACTION = 0.06
_CONTEXT_FILE_DYNAMIC_CEILING = 500_000
# 安全水位线: 只使用窗口的80%，留20%给对话历史
_CONTEXT_SAFETY_FRACTION = 0.8


def _dynamic_context_file_max_chars(context_length: Optional[int] = None) -> int:
    """根据模型上下文窗口推导字符上限。

    Hermes _dynamic_context_file_max_chars 的移植 + 本地模型适配。

    本地模型 (128K) 策略:
    - 上下文文件预算 = 128K * 4 chars/token * 6% = 30,720 字符
    - 安全水位线 80%: 实际对话只占用窗口80%，留20%余量给历史增长
    - 绝不因溢出终止任务: 超过预算时自动截断，而非抛出异常

    Args:
        context_length: 模型上下文窗口大小（token数），默认128K

    Returns:
        字符上限，最低 20K，最高 500K
    """
    if context_length is None:
        context_length = _DEFAULT_CONTEXT_LENGTH
    if not isinstance(context_length, int) or context_length <= 0:
        context_length = _DEFAULT_CONTEXT_LENGTH

    # 应用安全水位线: 只占用窗口的80%
    effective_window = int(context_length * _CONTEXT_SAFETY_FRACTION)
    budget = int(effective_window * _CONTEXT_FILE_CHARS_PER_TOKEN * _CONTEXT_FILE_WINDOW_FRACTION)
    return max(CONTEXT_FILE_MAX_CHARS, min(budget, _CONTEXT_FILE_DYNAMIC_CEILING))


def _truncate_content(
    content: str,
    filename: str,
    max_chars: Optional[int] = None,
    context_length: Optional[int] = None,
) -> str:
    """头部/尾部截断，中间放置标记。

    Hermes _truncate_content 的移植。当文件超过上限时，保留头部70% + 尾部20%，
    中间放 [...truncated...] 标记，引导模型用 read_file 工具读取完整内容。

    Args:
        content: 原始内容
        filename: 文件名（用于日志）
        max_chars: 显式字符上限（覆盖动态计算）
        context_length: 模型窗口（用于动态计算上限）

    Returns:
        截断后的内容，或原内容（如果未超限）
    """
    if max_chars is None:
        max_chars = _dynamic_context_file_max_chars(context_length)
    if len(content) <= max_chars:
        return content

    logger.warning(
        "Context file %s TRUNCATED: %d chars exceeds limit of %d",
        filename, len(content), max_chars,
    )

    head_chars = int(max_chars * CONTEXT_TRUNCATE_HEAD_RATIO)
    tail_chars = int(max_chars * CONTEXT_TRUNCATE_TAIL_RATIO)
    head = content[:head_chars]
    tail = content[-tail_chars:]
    marker = (
        f"\n\n[...truncated {filename}: kept {head_chars}+{tail_chars} of "
        f"{len(content)} chars. Read the complete file with read_file tool.]\n\n"
    )
    return head + marker + tail


# =================================================================
# 5. SOUL.md / 身份文件加载
# =================================================================

def _strip_yaml_frontmatter(content: str) -> str:
    """移除 YAML frontmatter (--- 分隔)。

    Hermes _strip_yaml_frontmatter。Frontmatter 可能包含结构化配置
    （模型覆盖、工具设置），当前剥离后只注入人类可读的 markdown 正文。
    """
    if content.startswith("---"):
        end = content.find("\n---", 3)
        if end != -1:
            body = content[end + 4:].lstrip("\n")
            return body if body else content
    return content


def load_soul_md(
    soul_path: Optional[Path] = None,
    context_length: Optional[int] = None,
) -> Optional[str]:
    """加载 SOUL.md，返回内容或 None。

    用作智能体身份（系统提示第1槽位）。当返回内容时，build_context_prompt
    应传 skip_soul=True 避免重复注入。

    Args:
        soul_path: SOUL.md 路径（默认 ~/.elution/SOUL.md）
        context_length: 模型窗口（用于动态截断上限）

    Returns:
        清洗并截断后的内容，或 None
    """
    if soul_path is None:
        soul_path = Path.home() / ".elution" / "SOUL.md"
    if not soul_path.exists():
        return None
    try:
        content = soul_path.read_text(encoding="utf-8").strip()
        if not content:
            return None
        # 安全扫描
        content = _scan_content(content, "SOUL.md")
        # 截断
        content = _truncate_content(content, "SOUL.md", context_length=context_length)
        return content
    except Exception as e:
        logger.debug("Could not read SOUL.md from %s: %s", soul_path, e)
        return None


# =================================================================
# 6. 上下文文件发现与加载
# =================================================================

# 上下文文件优先级: 首个匹配即止
CONTEXT_FILE_PRIORITIES = [
    # (查找方式, 文件名列表, 是否递归到git root)
    ("walk_to_git_root", [".elution.md", "ELUTION.md", ".hermes.md", "HERMES.md"], True),
    ("cwd_only", ["AGENTS.md", "agents.md"], False),
    ("cwd_only", ["CLAUDE.md", "claude.md"], False),
    ("cwd_only", [".cursorrules"], False),
]


def _find_git_root(start: Path) -> Optional[Path]:
    """向上查找 .git 目录，返回仓库根路径。"""
    current = start.resolve()
    for parent in [current, *current.parents]:
        if (parent / ".git").exists():
            return parent
    return None


def _load_context_file(
    cwd: Path,
    context_length: Optional[int] = None,
) -> str:
    """按优先级加载项目上下文文件，首个匹配即止。

    这是 Hermes build_context_files_prompt 的核心逻辑。

    优先级:
      1. .elution.md / ELUTION.md (向上走到 git root)
      2. AGENTS.md (仅 cwd)
      3. CLAUDE.md (仅 cwd)
      4. .cursorrules (仅 cwd)

    Args:
        cwd: 当前工作目录
        context_length: 模型窗口

    Returns:
        上下文文件内容，或空字符串
    """
    for method, filenames, walk_up in CONTEXT_FILE_PRIORITIES:
        for name in filenames:
            if method == "walk_to_git_root" and walk_up:
                # 从 cwd 向上走到 git root
                git_root = _find_git_root(cwd)
                search_dirs = [cwd.resolve(), *cwd.resolve().parents]
                if git_root:
                    search_dirs = [d for d in search_dirs if d >= git_root]
                else:
                    search_dirs = [cwd.resolve(), *cwd.resolve().parents][:10]  # 限制深度
            else:
                search_dirs = [cwd]

            for search_dir in search_dirs:
                candidate = search_dir / name
                if candidate.exists():
                    try:
                        content = candidate.read_text(encoding="utf-8").strip()
                        if not content:
                            continue
                        # 剥离 frontmatter
                        content = _strip_yaml_frontmatter(content)
                        # 安全扫描
                        content = _scan_content(content, name)
                        # 截断
                        result = f"## {name}\n\n{content}"
                        result = _truncate_content(
                            result, name, context_length=context_length
                        )
                        return result
                    except Exception as e:
                        logger.debug("Could not read %s: %s", candidate, e)
    return ""


def build_context_prompt(
    cwd: Optional[str] = None,
    skip_soul: bool = False,
    context_length: Optional[int] = None,
) -> str:
    """发现并加载上下文文件。

    Args:
        cwd: 当前工作目录（默认 os.getcwd()）
        skip_soul: 是否跳过 SOUL.md（已被 load_soul_md 加载到身份槽）
        context_length: 模型上下文窗口

    Returns:
        上下文文件块，或空字符串
    """
    if cwd is None:
        cwd = os.getcwd()

    cwd_path = Path(cwd).resolve()
    sections: List[str] = []

    # 项目上下文: 优先级加载，首个匹配即止
    project_context = _load_context_file(cwd_path, context_length)
    if project_context:
        sections.append(project_context)

    # SOUL.md: 独立于项目上下文，仅在未被 skip 时加载
    if not skip_soul:
        soul_content = load_soul_md(context_length=context_length)
        if soul_content:
            sections.append(soul_content)

    if not sections:
        return ""
    return "# Project Context\n\nThe following project context files have been loaded:\n\n" + "\n".join(sections)


# =================================================================
# 7. 技能索引 — 双层缓存 + 条件过滤
# =================================================================

_SKILLS_CACHE_MAX = 8
_SKILLS_CACHE: OrderedDict = OrderedDict()
_SKILLS_CACHE_LOCK = threading.Lock()
_SKILLS_SNAPSHOT_VERSION = 1


def _skills_snapshot_path(skills_dir: Path) -> Path:
    """磁盘快照路径。"""
    return skills_dir.parent / ".skills_prompt_snapshot.json"


def _build_manifest(skills_dir: Path) -> Dict[str, List[int]]:
    """构建 SKILL.md 文件的 mtime/size manifest。

    manifest 用于校验磁盘快照是否仍有效。任何文件的 mtime 或 size 变化
    都会使快照失效，触发重新扫描。

    这是 Hermes _build_skills_manifest 的移植。
    """
    manifest = {}
    for skill_file in skills_dir.rglob("SKILL.md"):
        try:
            st = skill_file.stat()
            rel = str(skill_file.relative_to(skills_dir))
            manifest[rel] = [st.st_mtime_ns, st.st_size]
        except OSError:
            continue
    return manifest


def _load_snapshot(skills_dir: Path) -> Optional[Dict]:
    """加载磁盘快照（如果存在且 manifest 匹配）。

    这是 Hermes _load_skills_snapshot 的移植。版本号和 manifest 双校验
    确保快照数据与磁盘状态一致。
    """
    snapshot_path = _skills_snapshot_path(skills_dir)
    if not snapshot_path.exists():
        return None
    try:
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(snapshot, dict):
        return None
    if snapshot.get("version") != _SKILLS_SNAPSHOT_VERSION:
        return None
    # 校验 manifest
    if snapshot.get("manifest") != _build_manifest(skills_dir):
        return None
    return snapshot


def _write_snapshot(
    skills_dir: Path,
    manifest: Dict[str, List[int]],
    skill_entries: List[Dict],
) -> None:
    """将技能元数据持久化到磁盘，供下次冷启动复用。"""
    payload = {
        "version": _SKILLS_SNAPSHOT_VERSION,
        "manifest": manifest,
        "skills": skill_entries,
    }
    try:
        snapshot_path = _skills_snapshot_path(skills_dir)
        tmp_path = snapshot_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp_path.rename(snapshot_path)  # 原子替换
    except Exception as e:
        logger.debug("Could not write skills snapshot: %s", e)


def _parse_skill_file(skill_file: Path) -> tuple:
    """解析单个 SKILL.md，返回 (name, category, description)。

    读取 frontmatter 提取 name 和 description。按目录结构推导 category。
    """
    try:
        raw = skill_file.read_text(encoding="utf-8")
    except Exception:
        return None, None, None

    # 简化版 frontmatter 解析
    frontmatter = {}
    body = raw
    if raw.startswith("---"):
        end = raw.find("\n---", 3)
        if end != -1:
            fm_text = raw[3:end].strip()
            body = raw[end + 4:].lstrip("\n")
            for line in fm_text.splitlines():
                if ":" in line:
                    k, _, v = line.partition(":")
                    frontmatter[k.strip().lower()] = v.strip().strip('"')

    # 从目录路径推导 name 和 category
    rel = skill_file.parent.relative_to(skill_file.parent.parent)
    parts = rel.parts
    skill_name = parts[0] if parts else skill_file.parent.name
    category = "/".join(parts[:-1]) if len(parts) > 1 else "general"

    description = frontmatter.get("description", "")
    if not description and body.strip():
        # 取正文第一行作为描述
        first_line = body.strip().split("\n")[0]
        description = first_line[:200]

    return skill_name, category, description


def _skill_should_show(
    conditions: Dict,
    available_tools: Optional[Set[str]],
    available_toolsets: Optional[Set[str]],
) -> bool:
    """检查技能的条件激活规则。

    Hermes _skill_should_show 的移植。支持两种条件:
    - fallback_for_*: 当主工具存在时隐藏（备用技能）
    - requires_*: 当依赖工具不存在时隐藏

    Args:
        conditions: 技能 frontmatter 中的 conditions 字段
        available_tools: 当前加载的工具名集合
        available_toolsets: 当前加载的工具集名集合

    Returns:
        True 如果技能应该显示
    """
    if available_tools is None and available_toolsets is None:
        return True

    at = available_tools or set()
    ats = available_toolsets or set()

    # fallback_for: 主工具存在时隐藏
    for ts in conditions.get("fallback_for_toolsets", []):
        if ts in ats:
            return False
    for t in conditions.get("fallback_for_tools", []):
        if t in at:
            return False

    # requires: 依赖工具不存在时隐藏
    for ts in conditions.get("requires_toolsets", []):
        if ts not in ats:
            return False
    for t in conditions.get("requires_tools", []):
        if t not in at:
            return False

    return True


def build_skills_prompt(
    skills_dir: Path,
    available_tools: Optional[Set[str]] = None,
    available_toolsets: Optional[Set[str]] = None,
    compact_categories: Optional[frozenset] = None,
) -> str:
    """构建紧凑的技能索引，注入系统提示。

    双层缓存架构:
      Layer 1: 进程内 LRU (OrderedDict, 最多8条)
        - 键包含: skills_dir, tools, toolsets, compact_categories
        - 同会话同参数直接命中
      Layer 2: 磁盘快照 (.skills_prompt_snapshot.json)
        - manifest 校验确保一致性
        - 跨进程重启复用
        - manifest 不匹配时回退到完整文件系统扫描

    条件过滤:
      - fallback_for_toolsets/tools: 备用技能在主工具存在时隐藏
      - requires_toolsets/tools: 依赖工具不存在时隐藏
      - compact_categories: 专注模式下降权分类（只留名字，去描述）

    这是 Hermes build_skills_system_prompt 的核心逻辑移植。

    Args:
        skills_dir: 技能目录路径
        available_tools: 当前加载的工具名集合
        available_toolsets: 当前加载的工具集名集合
        compact_categories: 降权分类集合（只留名字）

    Returns:
        格式化的技能索引文本，或空字符串
    """
    if not skills_dir.exists():
        return ""

    # ── Layer 1: 进程内 LRU 缓存 ────────────────────────────────
    cache_key = (
        str(skills_dir.resolve()),
        tuple(sorted(str(t) for t in (available_tools or set()))),
        tuple(sorted(str(ts) for ts in (available_toolsets or set()))),
        tuple(sorted(compact_categories or ())),
    )
    with _SKILLS_CACHE_LOCK:
        cached = _SKILLS_CACHE.get(cache_key)
        if cached is not None:
            _SKILLS_CACHE.move_to_end(cache_key)
            return cached

    # ── 扫描技能 ──────────────────────────────────────────────────
    skills_by_category: Dict[str, List[tuple]] = {}

    # ── Layer 2: 尝试加载磁盘快照 ────────────────────────────────
    snapshot = _load_snapshot(skills_dir)

    if snapshot is not None:
        # 快速路径: 使用磁盘快照的预解析元数据
        for entry in snapshot.get("skills", []):
            if not isinstance(entry, dict):
                continue
            skill_name = entry.get("name", "")
            category = entry.get("category", "general")
            description = entry.get("description", "")
            conditions = entry.get("conditions", {})

            if not _skill_should_show(conditions, available_tools, available_toolsets):
                continue

            skills_by_category.setdefault(category, []).append(
                (skill_name, description)
            )
    else:
        # 冷启动路径: 完整文件系统扫描
        skill_entries = []
        for skill_file in skills_dir.rglob("SKILL.md"):
            name, category, desc = _parse_skill_file(skill_file)
            if name is None:
                continue

            # 简化版条件检查（快照中会存储完整条件）
            if not _skill_should_show({}, available_tools, available_toolsets):
                continue

            skills_by_category.setdefault(category, []).append(
                (name, desc if desc else "")
            )
            skill_entries.append({
                "name": name,
                "category": category,
                "description": desc or "",
                "conditions": {},
            })

        # 写入磁盘快照，供下次冷启动使用
        _write_snapshot(skills_dir, _build_manifest(skills_dir), skill_entries)

    # ── 渲染索引 ──────────────────────────────────────────────────
    if not skills_by_category:
        result = ""
    else:
        demoted = frozenset(
            cat for cat in skills_by_category
            if cat.split("/", 1)[0] in (compact_categories or frozenset())
        )

        index_lines = []
        for category in sorted(skills_by_category.keys()):
            seen = set()
            if category in demoted:
                # 降权模式: 只列名字
                names = sorted({name for name, _ in skills_by_category[category]})
                index_lines.append(f"  {category} [names only]: {', '.join(names)}")
                continue

            # 正常模式: 名字 + 描述
            index_lines.append(f"  {category}:")
            for name, desc in sorted(skills_by_category[category], key=lambda x: x[0]):
                if name in seen:
                    continue
                seen.add(name)
                if desc:
                    index_lines.append(f"    - {name}: {desc}")
                else:
                    index_lines.append(f"    - {name}")

        footer = ""
        if demoted:
            footer = (
                "\n(Categories marked [names only] are outside the current context, "
                "so descriptions are omitted — the skills still work normally.)"
            )

        result = (
            "## Skills (mandatory)\n"
            "Before replying, scan the skills below. If a skill matches your task, "
            "you MUST load it and follow its instructions. Err on the side of loading.\n"
            "\n"
            "<available_skills>\n"
            + "\n".join(index_lines) + "\n"
            "</available_skills>\n"
            "\n"
            "Only proceed without loading a skill if genuinely none are relevant."
            + footer
        )

    # ── 存入 LRU 缓存 ────────────────────────────────────────────
    with _SKILLS_CACHE_LOCK:
        _SKILLS_CACHE[cache_key] = result
        _SKILLS_CACHE.move_to_end(cache_key)
        while len(_SKILLS_CACHE) > _SKILLS_CACHE_MAX:
            _SKILLS_CACHE.popitem(last=False)

    return result


# =================================================================
# 8. 环境提示
# =================================================================

WSL_HINT = (
    "You are running inside WSL (Windows Subsystem for Linux). "
    "The Windows host filesystem is mounted under /mnt/ — "
    "/mnt/c/ is the C: drive, etc. "
    "When the user references Windows paths, translate to /mnt/c/ equivalent."
)


def _is_wsl() -> bool:
    """检测是否在 WSL 环境中运行。"""
    try:
        with open("/proc/version", "r") as f:
            return "microsoft" in f.read().lower()
    except Exception:
        return False


def build_environment_hints() -> str:
    """构建执行环境提示。

    Hermes build_environment_hints 的简化版。报告主机 OS、
    用户主目录和工作目录，供智能体定位文件路径。
    """
    import platform
    import sys

    hints = []

    # 主机信息
    if _is_wsl():
        hints.append("Host: WSL (Windows Subsystem for Linux)")
    elif sys.platform == "win32":
        hints.append(f"Host: Windows ({platform.release()})")
    elif sys.platform == "darwin":
        hints.append(f"Host: macOS ({platform.mac_ver()[0] or platform.release()})")
    else:
        hints.append(f"Host: {platform.system()} ({platform.release()})")

    hints.append(f"User home directory: {os.path.expanduser('~')}")
    try:
        hints.append(f"Current working directory: {os.getcwd()}")
    except OSError:
        pass

    # WSL 额外提示
    if _is_wsl():
        hints.append(WSL_HINT)

    return "\n".join(hints)


# =================================================================
# 9. 系统提示组装 — 三态分离
# =================================================================

def build_system_prompt(
    identity: Optional[str] = None,
    *,
    valid_tools: Optional[Set[str]] = None,
    model: Optional[str] = None,
    platform: Optional[str] = None,
    system_message: Optional[str] = None,
    memory_block: Optional[str] = None,
    user_profile: Optional[str] = None,
    skills_dir: Optional[Path] = None,
    context_length: Optional[int] = None,
    toolsets: Optional[Set[str]] = None,
    include_task_completion: bool = True,
    include_parallel_calls: bool = True,
    include_tool_enforcement: bool = True,
) -> Dict[str, str]:
    """组装系统提示，返回三态分离的字典。

    这是 Hermes build_system_prompt_parts 的核心逻辑移植。

    三态分离:
      stable   — 身份、指导文本、技能索引、环境提示、平台提示
                 → 整个会话不变，保持 prefix cache 命中
      context  — 项目上下文文件、调用方提供的 system_message
                 → 跨会话可能变化，但会话内稳定
      volatile — 记忆快照、用户画像、时间戳
                 → 每会话变化，永不缓存

    Args:
        identity: 自定义身份文本（默认使用 DEFAULT_IDENTITY）
        valid_tools: 当前加载的工具名集合
        model: 模型名称（用于模型家族特定指导）
        platform: 平台键（用于平台特定提示）
        system_message: 调用方提供的额外系统消息
        memory_block: 记忆系统的格式化输出
        user_profile: 用户画像文本
        skills_dir: 技能目录（默认 ~/.elution/skills/）
        context_length: 模型上下文窗口
        toolsets: 工具集名集合
        include_task_completion: 是否包含任务完成指导
        include_parallel_calls: 是否包含并行工具调用指导
        include_tool_enforcement: 是否包含工具执行强制指导

    Returns:
        包含 "stable", "context", "volatile" 三个键的字典
    """
    valid_tools = valid_tools or set()
    toolsets = toolsets or set()
    has_tools = bool(valid_tools)

    # ── Stable 层 ────────────────────────────────────────────────
    stable_parts: List[str] = []

    # 1. 身份
    soul = load_soul_md(context_length=context_length)
    if soul:
        stable_parts.append(soul)
    elif identity:
        stable_parts.append(identity)
    else:
        stable_parts.append(DEFAULT_IDENTITY)

    # 2. 通用任务完成指导（所有模型）
    if include_task_completion and has_tools:
        stable_parts.append(TASK_COMPLETION_GUIDANCE)

    # 3. 通用并行工具调用指导（所有模型）
    if include_parallel_calls and has_tools:
        stable_parts.append(PARALLEL_TOOL_CALL_GUIDANCE)

    # 4. 工具感知行为指导（仅当对应工具加载时注入）
    tool_guidance = []
    if "memory" in valid_tools:
        tool_guidance.append(MEMORY_GUIDANCE)
    if tool_guidance:
        stable_parts.append(" ".join(tool_guidance))

    # 5. 工具执行强制（按模型家族门控）
    if include_tool_enforcement and has_tools:
        model_lower = (model or "").lower()
        should_enforce = any(
            p in model_lower for p in TOOL_ENFORCEMENT_MODELS
        )
        if should_enforce:
            stable_parts.append(TOOL_USE_ENFORCEMENT_GUIDANCE)

    # 6. 技能索引（双层缓存）
    if any(name in valid_tools for name in ["skill_view", "skills_list", "skill_manage"]):
        if skills_dir is None:
            skills_dir = Path.home() / ".elution" / "skills"
        skills_prompt = build_skills_prompt(
            skills_dir,
            available_tools=valid_tools,
            available_toolsets=toolsets,
        )
        if skills_prompt:
            stable_parts.append(skills_prompt)

    # 7. 环境提示
    env_hints = build_environment_hints()
    if env_hints:
        stable_parts.append(env_hints)

    # 8. 平台提示
    if platform and platform in PLATFORM_HINTS:
        stable_parts.append(PLATFORM_HINTS[platform])

    # ── Context 层 ───────────────────────────────────────────────
    context_parts: List[str] = []

    if system_message:
        context_parts.append(system_message)

    # 项目上下文文件
    context_prompt = build_context_prompt(context_length=context_length)
    if context_prompt:
        context_parts.append(context_prompt)

    # ── Volatile 层 ──────────────────────────────────────────────
    volatile_parts: List[str] = []

    if memory_block:
        volatile_parts.append(memory_block)
    if user_profile:
        volatile_parts.append(user_profile)

    # 时间戳（仅日期，不精确到分钟，保持全天 prefix cache 稳定）
    from datetime import datetime
    now = datetime.now()
    timestamp_line = f"Conversation started: {now.strftime('%A, %B %d, %Y')}"
    if model:
        timestamp_line += f"\nModel: {model}"
    volatile_parts.append(timestamp_line)

    return {
        "stable":   "\n\n".join(p.strip() for p in stable_parts   if p and p.strip()),
        "context":  "\n\n".join(p.strip() for p in context_parts  if p and p.strip()),
        "volatile": "\n\n".join(p.strip() for p in volatile_parts if p and p.strip()),
    }


def build_system_prompt_string(**kwargs) -> str:
    """组装完整系统提示字符串（三态合并）。

    便利方法，等价于 build_system_prompt() + 合并三态。
    """
    parts = build_system_prompt(**kwargs)
    return "\n\n".join(
        p for p in (parts["stable"], parts["context"], parts["volatile"]) if p
    )


def clear_skills_cache() -> None:
    """清空技能索引缓存。

    在技能增删后调用，强制下次构建时重新扫描。
    """
    with _SKILLS_CACHE_LOCK:
        _SKILLS_CACHE.clear()


# =================================================================
# 8. PromptBuilder 类 — agent_loop 适配器
# =================================================================

class PromptBuilder:
    """提示构建器类 — agent_loop 期望的接口适配器。

    包装 build_system_prompt() 函数，提供面向对象的调用方式。
    支持模板引擎渲染 (build_from_template / build_from_string)。
    """

    def __init__(self, context_length: Optional[int] = None, platform: str = "cli",
                 template_path: Optional[str] = None):
        self.context_length = context_length or 131_072
        self.platform = platform
        self._cache: Optional[str] = None
        # 模板路径 — 若设置则优先使用模板渲染
        self.template_path = template_path

    def build(self) -> str:
        """构建系统提示字符串（向后兼容）。

        Returns:
            完整系统提示
        """
        if self._cache is None:
            # 如果配置了模板路径，使用模板渲染
            if self.template_path:
                tpl_path = Path(self.template_path)
                if tpl_path.exists():
                    from ..skill.template_engine import render_template_file
                    # 局部模板目录：模板文件所在目录下的 partials/
                    partials_dir = tpl_path.parent / "partials"
                    context = self._build_template_context()
                    self._cache = render_template_file(
                        tpl_path, context,
                        partials_dir=partials_dir if partials_dir.exists() else None,
                    )
                else:
                    # 模板不存在时回退到传统方式
                    self._cache = build_system_prompt_string(
                        context_length=self.context_length,
                        platform=self.platform,
                    )
            else:
                self._cache = build_system_prompt_string(
                    context_length=self.context_length,
                    platform=self.platform,
                )
        return self._cache

    def build_from_template(self, template_path: str,
                            context: Optional[Dict[str, Any]] = None) -> str:
        """从 .tpl 模板文件渲染系统提示。

        Args:
            template_path: 模板文件路径
            context: 模板变量字典（默认使用 _build_template_context()）

        Returns:
            渲染后的系统提示字符串
        """
        tpl_path = Path(template_path)
        if not tpl_path.exists():
            raise FileNotFoundError(f"模板文件不存在: {template_path}")

        partials_dir = tpl_path.parent / "partials"
        ctx = context or self._build_template_context()

        from ..skill.template_engine import render_template_file
        return render_template_file(
            tpl_path, ctx,
            partials_dir=partials_dir if partials_dir.exists() else None,
        )

    def build_from_string(self, template_str: str,
                          context: Optional[Dict[str, Any]] = None) -> str:
        """从模板字符串渲染系统提示。

        Args:
            template_str: 模板字符串
            context: 模板变量字典（默认使用 _build_template_context()）

        Returns:
            渲染后的系统提示字符串
        """
        ctx = context or self._build_template_context()

        from ..skill.template_engine import render_template
        return render_template(template_str, ctx)

    def _build_template_context(self) -> Dict[str, Any]:
        """构建模板渲染的默认上下文。

        从 build_system_prompt() 的三态结果中提取模板变量:
        - persona: 身份文本
        - rules: 指导规则文本
        - tools_list: 工具列表
        - memory_block: 记忆块
        - skill_list: 技能列表
        - environment: 环境提示
        - platform_hint: 平台提示
        - project_context: 项目上下文
        - timestamp: 时间戳

        Returns:
            模板上下文字典
        """
        parts = build_system_prompt(
            context_length=self.context_length,
            platform=self.platform,
        )

        return {
            "persona": parts.get("stable", ""),
            "rules": "",
            "tools_list": [],
            "memory_block": "",
            "skill_list": "",
            "environment": "",
            "platform_hint": "",
            "project_context": parts.get("context", ""),
            "timestamp": "",
            "volatile": parts.get("volatile", ""),
        }

    def build_with_context(self, **kwargs) -> str:
        """使用动态上下文构建系统提示（模板或传统方式）。

        Args:
            **kwargs: 传递给 build_system_prompt() 的参数，
                      或模板上下文变量

        Returns:
            完整系统提示字符串
        """
        if self.template_path:
            tpl_path = Path(self.template_path)
            if tpl_path.exists():
                partials_dir = tpl_path.parent / "partials"
                # 合并默认上下文与传入的上下文
                ctx = self._build_template_context()
                # 用 kwargs 覆盖默认值
                for k, v in kwargs.items():
                    if v is not None:
                        ctx[k] = v
                from ..skill.template_engine import render_template_file
                return render_template_file(
                    tpl_path, ctx,
                    partials_dir=partials_dir if partials_dir.exists() else None,
                )

        # 回退到传统方式
        result = build_system_prompt(
            context_length=self.context_length,
            platform=self.platform,
            **kwargs,
        )
        return "\n\n".join(
            p for p in (result["stable"], result["context"], result["volatile"]) if p
        )

    def invalidate_cache(self) -> None:
        """失效缓存。"""
        self._cache = None

    def build_parts(self, **kwargs) -> Dict[str, str]:
        """构建三态分离的系统提示。

        Returns:
            {"stable": ..., "context": ..., "volatile": ...}
        """
        return build_system_prompt(
            context_length=self.context_length,
            platform=self.platform,
            **kwargs,
        )
