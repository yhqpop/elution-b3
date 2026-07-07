"""技能热加载 — 文件监控 + 自动重载。

功能:
- 监控技能目录的 add/modify/delete 事件
- Hash 变更检测,避免不必要的重载
- 自动更新 SkillRegistry
- 回调通知 (AgentLoop 可监听)

使用:
    reloader = SkillHotReloader(
        skills_dir="~/.hermes/skills",
        registry=registry,
        on_reload=callback,
    )
    reloader.scan()       # 初始扫描
    reloader.start()      # 启动文件监控
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .loader import SkillLoader
from .registry import SkillRegistry
from .skill import parse_skill_md

logger = logging.getLogger(__name__)


@dataclass
class HotReloadEvent:
    """技能热加载事件。"""
    skill_name: str
    event_type: str  # "added" | "modified" | "removed"
    old_description: str = ""
    new_description: str = ""
    timestamp: float = field(default_factory=time.time)

    def __str__(self) -> str:
        return f"HotReloadEvent({self.skill_name}: {self.event_type})"


class SkillHotReloader:
    """技能热加载器。

    监控技能目录,自动检测变更并更新注册表。

    Args:
        skills_dir: 技能目录路径
        registry: 目标技能注册表
        on_reload: 回调函数 (event -> None)
        interval: 轮询间隔 (秒, 默认 1.0)
    """

    def __init__(
        self,
        skills_dir: str,
        registry: Optional[SkillRegistry] = None,
        on_reload: Optional[Callable[[HotReloadEvent], None]] = None,
        interval: float = 1.0,
    ):
        self.skills_dir = Path(skills_dir).expanduser()
        self.registry = registry if registry is not None else SkillRegistry()
        self.on_reload = on_reload
        self.interval = interval

        self._hash_cache: Dict[str, str] = {}
        self._loader = SkillLoader(str(self.skills_dir))
        self._watch_task: Optional[asyncio.Task] = None
        self._running = False

    @property
    def is_running(self) -> bool:
        """监控是否运行中。"""
        return self._running

    def _compute_hash(self, path: Path) -> str:
        """计算文件内容 hash。"""
        try:
            content = path.read_bytes()
            return hashlib.sha256(content).hexdigest()
        except (OSError, IOError):
            return ""

    def _discover_skill_names(self) -> List[str]:
        """发现当前目录下所有技能名称。"""
        if not self.skills_dir.exists():
            return []
        names = []
        for sub_dir in self.skills_dir.iterdir():
            if sub_dir.is_dir() and (sub_dir / "SKILL.md").exists():
                names.append(sub_dir.name)
        return sorted(names)

    def _load_skill(self, name: str) -> Optional[Any]:
        """加载单个技能,解析失败或无效内容返回 None。"""
        skill_file = self.skills_dir / name / "SKILL.md"
        try:
            content = skill_file.read_text(encoding="utf-8")
            if not content.strip():
                logger.warning("Skill %s has empty SKILL.md", name)
                return None

            skill = parse_skill_md(content, str(skill_file))

            # 验证: 必须有非空指令体或有效 frontmatter 描述
            if not skill.instructions and not skill.description:
                logger.warning("Skill %s has no instructions or description", name)
                return None

            # 附加脚本/模板信息
            skill_dir = self.skills_dir / name
            skill.metadata["has_scripts"] = (skill_dir / "scripts").is_dir()
            skill.metadata["has_templates"] = (skill_dir / "templates").is_dir()
            skill.metadata["has_references"] = (skill_dir / "references").is_dir()

            return skill
        except Exception as e:
            logger.warning("Failed to load skill %s: %s", name, e)
            return None

    def scan(self) -> int:
        """初始扫描: 加载所有现有技能到注册表。

        Returns:
            加载的技能数量
        """
        logger.info("Scanning skills directory: %s", self.skills_dir)

        current_names = self._discover_skill_names()
        loaded = 0

        for name in current_names:
            skill = self._load_skill(name)
            if skill is not None:
                self.registry.register(skill)
                loaded += 1

                file_hash = self._compute_hash(self.skills_dir / name / "SKILL.md")
                self._hash_cache[name] = file_hash

                event = HotReloadEvent(
                    skill_name=name,
                    event_type="added",
                    new_description=skill.description,
                )
                if self.on_reload:
                    self.on_reload(event)

        logger.info("Scanned %d skills (%d loaded)", len(current_names), loaded)
        return loaded

    def check_for_changes(self) -> List[HotReloadEvent]:
        """手动检查变更并应用。

        Returns:
            变更事件列表
        """
        events: List[HotReloadEvent] = []
        current_names = set(self._discover_skill_names())
        cached_names = set(self._hash_cache.keys())

        # 新增的技能
        for name in current_names - cached_names:
            skill = self._load_skill(name)
            if skill is not None:
                self.registry.register(skill)
                file_hash = self._compute_hash(self.skills_dir / name / "SKILL.md")
                self._hash_cache[name] = file_hash

                event = HotReloadEvent(
                    skill_name=name,
                    event_type="added",
                    new_description=skill.description,
                )
                events.append(event)
                if self.on_reload:
                    self.on_reload(event)
                logger.info("Added skill: %s", name)

        # 删除的技能
        for name in cached_names - current_names:
            self.registry.deregister(name)
            del self._hash_cache[name]

            old_skill = self.registry.get(name)
            old_desc = "" if old_skill is None else old_skill.description

            event = HotReloadEvent(
                skill_name=name,
                event_type="removed",
                old_description=old_desc,
            )
            events.append(event)
            if self.on_reload:
                self.on_reload(event)
            logger.info("Removed skill: %s", name)

        # 修改的技能
        for name in current_names & cached_names:
            skill_file = self.skills_dir / name / "SKILL.md"
            current_hash = self._compute_hash(skill_file)

            if current_hash != self._hash_cache[name]:
                old_skill = self.registry.get(name)
                old_desc = old_skill.description if old_skill else ""

                # 先卸载旧版
                self.registry.deregister(name)

                # 重新加载
                new_skill = self._load_skill(name)
                if new_skill is not None:
                    self.registry.register(new_skill)
                    self._hash_cache[name] = current_hash

                    event = HotReloadEvent(
                        skill_name=name,
                        event_type="modified",
                        old_description=old_desc,
                        new_description=new_skill.description,
                    )
                    events.append(event)
                    if self.on_reload:
                        self.on_reload(event)
                    logger.info("Modified skill: %s", name)
                else:
                    # 新解析失败,恢复旧版本
                    if old_skill is not None:
                        self.registry.register(old_skill)
                        logger.warning(
                            "Failed to reload %s, kept old version", name
                        )

        return events

    async def _watch_loop(self) -> None:
        """后台监控循环。"""
        while self._running:
            try:
                changes = self.check_for_changes()
                if changes:
                    logger.info(
                        "Watch: detected %d change(s): %s",
                        len(changes),
                        ", ".join(f"{e.skill_name}:{e.event_type}" for e in changes),
                    )
            except Exception as e:
                logger.error("Watch error: %s", e)
            await asyncio.sleep(self.interval)

    def start(self, interval: Optional[float] = None) -> None:
        """启动文件监控。

        Args:
            interval: 轮询间隔 (秒), 覆盖构造时的值
        """
        if self._running:
            logger.warning("Hot-reload already running")
            return

        if interval is not None:
            self.interval = interval

        self._running = True
        loop = asyncio.new_event_loop()
        self._watch_task = loop.create_task(self._watch_loop())

        # 在独立线程中运行
        import threading

        def _run_loop():
            try:
                loop.run_forever()
            finally:
                loop.close()

        thread = threading.Thread(target=_run_loop, daemon=True, name="skill-hot-reload")
        thread.start()
        self._thread = thread

        logger.info("Started skill hot-reload (interval=%.1fs)", self.interval)

    def stop(self) -> None:
        """停止文件监控。"""
        if not self._running:
            return

        self._running = False
        if self._watch_task:
            self._watch_task.cancel()
        if hasattr(self, "_thread") and self._thread.is_alive():
            self._thread.join(timeout=2)

        logger.info("Stopped skill hot-reload")

    def __repr__(self) -> str:
        status = "running" if self._running else "stopped"
        return (
            f"SkillHotReloader(dir={self.skills_dir}, "
            f"skills={len(self._hash_cache)}, status={status})"
        )
