"""Elution 技能集成模块 — 技能系统 AgentLoop 深度集成。

将 L24 创建的 SkillRegistry/SkillLoader 与 AgentLoop 的 prompt 构建流程打通。

核心功能:
1. SkillContextInjector — 根据用户输入自动匹配技能,注入 prompt 上下文
2. SkillAutoLoader — AgentLoop 初始化时自动发现并加载技能
3. 技能缓存 — 避免重复解析,支持增量更新
4. 技能注入策略 — 触发词匹配 / 分类匹配 / 全量列表

逆向自 Hermes prompt_builder.py (技能索引) + skill_view 工具逻辑。

用法:
    # 在 AgentLoop 初始化时:
    skill_injector = SkillContextInjector(skills_dir="~/.elution/skills")
    agent_loop = AgentLoop(llm_client, config)
    agent_loop.attach_skill_injector(skill_injector)

    # 或手动使用:
    injector = SkillContextInjector(skills_dir="~/.elution/skills")
    injector.initialize()
    context = injector.get_context("我想部署一个Docker容器")
    # → 返回匹配的技能指令文本
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from ..skills.skill import Skill, build_prompt_context
from ..skills.registry import SkillRegistry
from ..skills.loader import SkillLoader

logger = logging.getLogger(__name__)


# 技能缓存过期时间 (秒) — 超过此时间重新扫描文件系统
SKILLS_CACHE_TTL = 60

# 最大注入技能数 — 避免 prompt 膨胀
MAX_INJECT_SKILLS = 5

# 单个技能注入最大字符数
MAX_SKILL_CHARS = 4096


class SkillContextInjector:
    """技能上下文注入器 — 根据用户输入匹配并注入技能指令。

    工作流程:
      1. 初始化时扫描 skills_dir,加载所有技能到注册表
      2. 每轮对话时,分析用户输入,匹配相关技能
      3. 将匹配的技能指令格式化为 prompt 上下文片段
      4. AgentLoop 将此片段注入到系统提示或用户消息前

    匹配策略 (优先级从高到低):
      1. 触发词匹配 (triggers) — 精确度最高
      2. 分类匹配 (category) — 当用户提到分类关键词时
      3. 模糊名称匹配 — 当用户提到技能名称时

    Args:
        skills_dir: 技能目录路径
        registry: 可选的外部注册表 (不提供则自动创建)
        max_skills: 最大注入技能数
        max_chars_per_skill: 单个技能最大字符数
        cache_ttl: 缓存过期秒数
    """

    def __init__(
        self,
        skills_dir: Optional[str] = None,
        registry: Optional[SkillRegistry] = None,
        max_skills: int = MAX_INJECT_SKILLS,
        max_chars_per_skill: int = MAX_SKILL_CHARS,
        cache_ttl: int = SKILLS_CACHE_TTL,
    ):
        self.skills_dir = Path(skills_dir or str(Path.home() / ".elution" / "skills"))
        self.registry = registry if registry is not None else SkillRegistry()
        self.loader = SkillLoader(str(self.skills_dir))
        self.max_skills = max_skills
        self.max_chars_per_skill = max_chars_per_skill
        self.cache_ttl = cache_ttl

        # 缓存状态
        self._last_scan: Optional[float] = None
        self._scan_manifest: Dict[str, str] = {}
        self._initialized = False

    def initialize(self) -> int:
        """初始化: 扫描文件系统,加载技能到注册表。

        使用 manifest 对比实现增量更新 — 只重新加载变更的技能。

        Returns:
            已加载/更新的技能数量
        """
        if not self.loader.is_valid:
            logger.warning("Skills directory not found: %s", self.skills_dir)
            return 0

        # 扫描当前文件系统状态
        current_manifest = self._scan_manifest_disk()

        # 首次初始化或 manifest 无变化时的快路
        if self._last_scan is not None and self._scan_manifest == current_manifest:
            logger.debug("Skills cache hit — no changes since last scan")
            self._initialized = True
            return 0

        # 计算距上次扫描的间隔
        elapsed = time.time() - (self._last_scan or 0)
        need_refresh = self._last_scan is None or elapsed >= self.cache_ttl

        if need_refresh:
            # 全量刷新: 先清空旧注册表再重新加载
            for old_name in list(self.registry.list_names()):
                self.registry.deregister(old_name)
            count = self.loader.load_into_registry(self.registry)
        else:
            # 增量更新 (在 TTL 内且有变更)
            self._incremental_update(self._scan_manifest, current_manifest)
            count = self.registry.count

        self._last_scan = time.time()
        self._scan_manifest = current_manifest
        self._initialized = True
        logger.info(
            "Skills initialized: %d skills loaded from %s",
            count,
            self.skills_dir,
        )
        return count

    def refresh(self) -> int:
        """强制刷新: 重新扫描文件系统并更新注册表。

        Returns:
            加载的技能数量
        """
        # 清空注册表
        for name in self.registry.list_names():
            self.registry.deregister(name)

        return self.initialize()

    def get_context(self, query: str, category_hint: Optional[str] = None) -> str:
        """根据用户查询获取匹配的技能上下文。

        Args:
            query: 用户输入文本
            category_hint: 可选的分类提示 (如 "devops", "creative")

        Returns:
            格式化的技能上下文文本,无匹配则返回空字符串
        """
        if not self._initialized:
            self.initialize()

        matched_skills: List[Skill] = []
        seen_names: Set[str] = set()

        # 1. 触发词匹配 (最高优先级)
        trigger_matches = self.registry.find_by_trigger(query)
        for skill in trigger_matches:
            if skill.name not in seen_names:
                matched_skills.append(skill)
                seen_names.add(skill.name)

        # 2. 分类匹配
        if category_hint:
            category_matches = self.registry.find_by_category(category_hint)
            for skill in category_matches:
                if skill.name not in seen_names:
                    matched_skills.append(skill)
                    seen_names.add(skill.name)

        # 3. 模糊名称匹配 — 查询中包含技能名
        if len(matched_skills) < self.max_skills:
            query_lower = query.lower()
            for skill in self.registry.list_skills():
                if skill.name not in seen_names and skill.name.lower() in query_lower:
                    matched_skills.append(skill)
                    seen_names.add(skill.name)

        if not matched_skills:
            return ""

        # 限制数量
        matched_skills = matched_skills[: self.max_skills]

        # 构建上下文
        context_parts = ["[Relevant Skills]"]
        for skill in matched_skills:
            skill_context = build_prompt_context(skill, query)
            # 截断超长技能
            if len(skill_context) > self.max_chars_per_skill:
                skill_context = (
                    skill_context[: self.max_chars_per_skill]
                    + "\n\n[Skill truncated — too long for injection.]"
                )
            context_parts.append(skill_context)

        return "\n\n---\n\n".join(context_parts)

    def get_skills_list(self) -> str:
        """获取所有可用技能的简要列表 (用于 prompt 中的技能索引)。

        Returns:
            格式化的技能列表文本
        """
        if not self._initialized:
            self.initialize()

        if self.registry.count == 0:
            return ""

        # 按分类分组
        by_category: Dict[str, List[Skill]] = {}
        for skill in self.registry.list_skills():
            cat = skill.category or "general"
            by_category.setdefault(cat, []).append(skill)

        lines = ["## Available Skills"]
        for cat in sorted(by_category.keys()):
            lines.append(f"\n### {cat}")
            for skill in sorted(by_category[cat], key=lambda s: s.name):
                desc = skill.description or "(no description)"
                lines.append(f"- **{skill.name}**: {desc}")

        return "\n".join(lines)

    def get_skill(self, name: str) -> Optional[Skill]:
        """按名称获取单个技能。

        Args:
            name: 技能名称

        Returns:
            技能对象,不存在则返回 None
        """
        if not self._initialized:
            self.initialize()
        return self.registry.get(name)

    def list_skill_names(self) -> List[str]:
        """列出所有已加载技能名称。"""
        if not self._initialized:
            self.initialize()
        return self.registry.list_names()

    @property
    def skill_count(self) -> int:
        """已加载技能数量。"""
        if not self._initialized:
            self.initialize()
        return self.registry.count

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _scan_manifest_disk(self) -> Dict[str, str]:
        """扫描文件系统,返回 {skill_name: SKILL.md hash} 字典。"""
        manifest = {}
        if not self.skills_dir.exists():
            return manifest

        for sub_dir in sorted(self.skills_dir.iterdir()):
            if sub_dir.is_dir():
                skill_file = sub_dir / "SKILL.md"
                if skill_file.exists():
                    try:
                        content = skill_file.read_text(encoding="utf-8")
                        # 简单 hash: 内容长度 + mtime
                        stat = skill_file.stat()
                        manifest[sub_dir.name] = f"{len(content)}:{stat.st_mtime}"
                    except OSError:
                        pass
        return manifest

    def _incremental_update(
        self,
        old_manifest: Dict[str, str],
        new_manifest: Dict[str, str],
    ) -> None:
        """对比新旧 manifest,增量更新注册表。"""
        old_names = set(old_manifest.keys())
        new_names = set(new_manifest.keys())

        # 新增的技能
        added = new_names - old_names
        for name in added:
            skill = self.loader.load(name)
            if skill:
                self.registry.register(skill)
                logger.debug("Incremental: added skill %s", name)

        # 变更的技能 (hash 不同)
        common = old_names & new_names
        for name in common:
            if old_manifest[name] != new_manifest[name]:
                self.loader.reload(name, self.registry)
                logger.debug("Incremental: updated skill %s", name)

        # 删除的技能
        removed = old_names - new_names
        for name in removed:
            self.registry.deregister(name)
            logger.debug("Incremental: removed skill %s", name)

        # 更新缓存
        self._last_scan = time.time()
        self._scan_manifest = new_manifest

    def get_stats(self) -> Dict[str, Any]:
        """获取技能集成统计信息。"""
        return {
            "skills_dir": str(self.skills_dir),
            "skill_count": self.registry.count,
            "initialized": self._initialized,
            "last_scan": (
                datetime.fromtimestamp(self._last_scan, tz=timezone.utc).isoformat()
                if self._last_scan
                else None
            ),
            "cache_ttl": self.cache_ttl,
            "max_skills": self.max_skills,
            "max_chars_per_skill": self.max_chars_per_skill,
            "skill_names": self.registry.list_names(),
        }


class SkillPromptMixin:
    """AgentLoop 的技能混入类 — 将技能注入集成到 prompt 构建中。

    使用方式:
        class AgentLoopWithSkills(SkillPromptMixin, AgentLoop):
            pass

    或直接调用 attach_skill_injector(agent_loop, injector)。
    """

    def inject_skill_context(self, user_message: str) -> str:
        """将匹配的技能和技能上下文注入到用户消息前。

        策略:
        - 如果匹配到技能,将技能指令作为上下文前缀
        - 未匹配时返回原始消息

        Args:
            user_message: 原始用户消息

        Returns:
            可能包含技能上下文的增强消息
        """
        injector = getattr(self, "_skill_injector", None)
        if injector is None:
            return user_message

        skill_context = injector.get_context(user_message)
        if not skill_context:
            return user_message

        # 将技能上下文添加到消息前
        return f"{skill_context}\n\n---\n\n[User Message]\n{user_message}"

    def get_skills_summary(self) -> Optional[str]:
        """获取所有技能的简要列表 (用于注入系统提示)。

        Returns:
            技能列表文本,无技能则返回 None
        """
        injector = getattr(self, "_skill_injector", None)
        if injector is None:
            return None
        return injector.get_skills_list()


def attach_skill_injector(agent_loop: Any, injector: SkillContextInjector) -> None:
    """将会技能注入器附加到 AgentLoop 实例。

    注入方式:
    1. 在 run() / run_stream() 中,用户消息先经过 injector 处理
    2. 系统提示中追加技能索引列表

    Args:
        agent_loop: AgentLoop 实例
        injector: 技能注入器
    """
    agent_loop._skill_injector = injector

    # 包装 run 方法以注入技能上下文
    original_run = agent_loop.run
    original_stream = agent_loop.run_stream

    async def wrapped_run(user_message: str) -> str:
        # 注入技能上下文
        enhanced = agent_loop.inject_skill_context(user_message)
        return await original_run(enhanced)

    async def wrapped_stream(user_message: str):
        enhanced = agent_loop.inject_skill_context(user_message)
        async for chunk in original_stream(enhanced):
            yield chunk

    agent_loop.run = wrapped_run
    agent_loop.run_stream = wrapped_stream

    logger.info(
        "Attached skill injector to AgentLoop (%d skills available)",
        injector.skill_count,
    )
