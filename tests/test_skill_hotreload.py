"""Skill Hot-Reload 测试套件。

测试覆盖:
- SkillHotReloader: 文件监控 + hash 变更检测
- 自动发现新技能
- 删除技能检测
- 内容变更重载
- 回调通知机制
- 与 SkillRegistry 集成
"""

import asyncio
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.skills.skill import Skill, parse_skill_md
from src.skills.registry import SkillRegistry
from src.skills.hotreload import SkillHotReloader, HotReloadEvent


def make_skill_md(name: str, description: str = "", triggers: List[str] = None, category: str = "") -> str:
    """生成 SKILL.md 内容。"""
    triggers_yaml = ""
    if triggers:
        triggers_yaml = "\n" + "\n".join(f"  - \"{t}\"" for t in triggers)
    cat_line = f"\ncategory: {category}" if category else ""
    return f"""---
name: {name}
description: {description}
triggers:{triggers_yaml}{cat_line}
---

# {name}

{description or "Instructions for {name}."}
"""


class TestSkillHotReloader:

   def setup_method(self):
        """创建临时技能目录。"""
        self.temp_dir = tempfile.mkdtemp(prefix="elution_skills_")
        self.registry = SkillRegistry()
        self.events: List[HotReloadEvent] = []

        def on_event(event: HotReloadEvent):
            self.events.append(event)

        self.reloader = SkillHotReloader(
            skills_dir=self.temp_dir,
            registry=self.registry,
            on_reload=on_event,
        )

   def teardown_method(self):
        """清理临时目录。"""
        self.reloader.stop()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

   # --- 基础功能 ---

   def test_initial_scan(self):
        """初始扫描加载现有技能。"""
        # 创建两个技能目录
        for name, desc in [("skill-a", "Skill A"), ("skill-b", "Skill B")]:
            skill_dir = Path(self.temp_dir) / name
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(make_skill_md(name, desc))

        self.reloader.scan()

        assert self.registry.count == 2
        assert "skill-a" in self.registry
        assert "skill-b" in self.registry

   def test_initial_scan_empty(self):
        """空目录扫描不报错。"""
        self.reloader.scan()
        assert self.registry.count == 0

   def test_initial_scan_ignores_bad_dirs(self):
        """忽略没有 SKILL.md 的目录。"""
        # 普通文件
        (Path(self.temp_dir) / "README.md").write_text("# Readme")
        # 没有 SKILL.md 的子目录
        (Path(self.temp_dir) / "empty_dir").mkdir()

        self.reloader.scan()
        assert self.registry.count == 0

   # --- 新增技能 ---

   def test_detect_new_skill(self):
        """检测新添加的技能。"""
        self.reloader.scan()

        # 添加新技能
        skill_dir = Path(self.temp_dir) / "new-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(make_skill_md("new-skill", "A new skill", ["deploy"]))

        changed = self.reloader.check_for_changes()

        assert len(changed) == 1
        assert changed[0].skill_name == "new-skill"
        assert changed[0].event_type == "added"
        assert self.registry.count == 1
        assert self.registry.get("new-skill") is not None

   def test_detect_new_skill_triggers(self):
        """新技能的触发词正确注册。"""
        self.reloader.scan()

        skill_dir = Path(self.temp_dir) / "deploy-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(make_skill_md("deploy-skill", "Deploy tool", ["deploy", "release"]))

        self.reloader.check_for_changes()

        skill = self.registry.get("deploy-skill")
        assert skill is not None
        assert "deploy" in skill.triggers
        assert "release" in skill.triggers
        assert self.registry.find_by_trigger("deploy now")

   # --- 修改技能 ---

   def test_detect_modified_skill(self):
        """检测内容变更并重新加载。"""
        # 初始技能
        skill_dir = Path(self.temp_dir) / "my-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(make_skill_md("my-skill", "Old description", ["old"]))

        self.reloader.scan()
        assert self.registry.get("my-skill").description == "Old description"

        # 修改内容
        (skill_dir / "SKILL.md").write_text(make_skill_md("my-skill", "New description", ["new"]))
        self.reloader.check_for_changes()

        skill = self.registry.get("my-skill")
        assert skill.description == "New description"
        assert "new" in skill.triggers
        assert "old" not in skill.triggers

   def test_no_change_skip(self):
        """内容未变更时跳过重载。"""
        skill_dir = Path(self.temp_dir) / "static-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(make_skill_md("static-skill", "Static"))

        self.reloader.scan()

        # 不调用 write_text, 只 touch 时间戳
        time.sleep(0.05)
        os.utime(skill_dir / "SKILL.md")

        changed = self.reloader.check_for_changes()
        assert len(changed) == 0

   def test_multiple_changes_at_once(self):
        """同时检测多个变更。"""
        self.reloader.scan()

        # 新增
        (Path(self.temp_dir) / "new1").mkdir()
        (Path(self.temp_dir) / "new1" / "SKILL.md").write_text(make_skill_md("new1", "One"))

        # 修改
        (Path(self.temp_dir) / "new2").mkdir()
        (Path(self.temp_dir) / "new2" / "SKILL.md").write_text(make_skill_md("new2", "Two"))
        self.reloader.scan()

        (Path(self.temp_dir) / "new2" / "SKILL.md").write_text(make_skill_md("new2", "Two modified"))

        # 新增第三个
        (Path(self.temp_dir) / "new3").mkdir()
        (Path(self.temp_dir) / "new3" / "SKILL.md").write_text(make_skill_md("new3", "Three"))

        changed = self.reloader.check_for_changes()
        assert len(changed) == 2  # new2 modified + new3 added
        assert self.registry.count == 3

   # --- 删除技能 ---

   def test_detect_deleted_skill(self):
        """检测删除的技能。"""
        skill_dir = Path(self.temp_dir) / "temp-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(make_skill_md("temp-skill", "Temporary"))

        self.reloader.scan()
        assert self.registry.count == 1

        shutil.rmtree(skill_dir)
        changed = self.reloader.check_for_changes()

        assert len(changed) == 1
        assert changed[0].skill_name == "temp-skill"
        assert changed[0].event_type == "removed"
        assert self.registry.count == 0
        assert self.registry.get("temp-skill") is None

   def test_detect_deleted_no_crash(self):
        """删除不存在的技能不报错。"""
        self.reloader.scan()

        # 创建有效技能然后删除
        fake_dir = Path(self.temp_dir) / "ghost"
        fake_dir.mkdir()
        (fake_dir / "SKILL.md").write_text(make_skill_md("ghost", "Ghost skill"))
        self.reloader.scan()

        shutil.rmtree(fake_dir)
        changed = self.reloader.check_for_changes()

        # 应该有 1 个 removed 事件
        assert len(changed) == 1
        assert changed[0].event_type == "removed"

   # --- 回调通知 ---

   def test_callback_on_scan(self):
        """初始扫描触发回调。"""
        skill_dir = Path(self.temp_dir) / "cb-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(make_skill_md("cb-skill", "Callback test"))

        self.reloader.scan()

        assert len(self.events) >= 1
        added_events = [e for e in self.events if e.event_type == "added" and e.skill_name == "cb-skill"]
        assert len(added_events) == 1

   def test_callback_on_change(self):
        """变更时触发回调。"""
        skill_dir = Path(self.temp_dir) / "cb-mod-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(make_skill_md("cb-mod-skill", "V1"))

        self.reloader.scan()
        self.events.clear()

        (skill_dir / "SKILL.md").write_text(make_skill_md("cb-mod-skill", "V2"))
        self.reloader.check_for_changes()

        modified_events = [e for e in self.events if e.event_type == "modified" and e.skill_name == "cb-mod-skill"]
        assert len(modified_events) == 1
        assert modified_events[0].old_description == "V1"
        assert modified_events[0].new_description == "V2"

   def test_callback_on_remove(self):
        """删除时触发回调。"""
        skill_dir = Path(self.temp_dir) / "cb-rm-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(make_skill_md("cb-rm-skill", "Will be removed"))

        self.reloader.scan()
        self.events.clear()

        shutil.rmtree(skill_dir)
        self.reloader.check_for_changes()

        removed_events = [e for e in self.events if e.event_type == "removed"]
        assert len(removed_events) == 1

   # --- Hash 缓存 ---

   def test_hash_cache_populated(self):
        """扫描后 hash 缓存正确。"""
        skill_dir = Path(self.temp_dir) / "hash-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(make_skill_md("hash-skill", "Hash test"))

        self.reloader.scan()

        assert len(self.reloader._hash_cache) == 1
        assert "hash-skill" in self.reloader._hash_cache

   def test_hash_changes_on_content_change(self):
        """内容变更导致 hash 变化。"""
        skill_dir = Path(self.temp_dir) / "hash-mod"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(make_skill_md("hash-mod", "Original"))

        self.reloader.scan()
        old_hash = self.reloader._hash_cache["hash-mod"]

        (skill_dir / "SKILL.md").write_text(make_skill_md("hash-mod", "Modified"))
        new_hash = self.reloader._compute_hash(skill_dir / "SKILL.md")

        assert old_hash != new_hash

   # --- 错误处理 ---

   def test_invalid_skill_file_ignored(self):
        """无效 SKILL.md (空文件) 被忽略,不崩溃。"""
        bad_dir = Path(self.temp_dir) / "bad-skill"
        bad_dir.mkdir()
        (bad_dir / "SKILL.md").write_text("")

        self.reloader.scan()
        assert self.registry.count == 0

   def test_parse_error_logged_not_crashed(self):
        """解析错误不中断扫描 — 坏技能跳过,好技能正常加载。"""
        # 坏技能 — 空文件
        bad_dir = Path(self.temp_dir) / "bad"
        bad_dir.mkdir()
        (bad_dir / "SKILL.md").write_text("")

        # 好技能
        good_dir = Path(self.temp_dir) / "good"
        good_dir.mkdir()
        (good_dir / "SKILL.md").write_text(make_skill_md("good", "Works fine"))

        self.reloader.scan()

        # 空文件被跳过,好技能正常加载
        assert self.registry.count == 1
        assert self.registry.get("good") is not None

   def test_reload_invalid_gracefully(self):
        """重载时内容变无效,恢复旧版本。"""
        skill_dir = Path(self.temp_dir) / "fail-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(make_skill_md("fail-skill", "Valid"))

        self.reloader.scan()
        assert self.registry.count == 1

        # 写入无效内容
        (skill_dir / "SKILL.md").write_text("")
        self.reloader.check_for_changes()

        # 旧版本应保留 (因为新解析失败)
        skill = self.registry.get("fail-skill")
        assert skill is not None
        assert skill.description == "Valid"

   # --- 文件监控 ---

   def test_start_stop(self):
        """start/stop 生命周期。"""
        self.reloader.start(interval=0.1)
        assert self.reloader.is_running
        self.reloader.stop()
        assert not self.reloader.is_running

   def test_watch_auto_detect(self):
        """文件监控自动检测新技能。"""
        self.events.clear()

        self.reloader.start(interval=0.05)
        try:
            # 添加新技能
            skill_dir = Path(self.temp_dir) / "watched-skill"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(make_skill_md("watched-skill", "Watched"))

            # 等待监控循环检测到
            time.sleep(0.3)

            assert self.registry.count == 1
            assert self.registry.get("watched-skill") is not None
        finally:
            self.reloader.stop()


class TestHotReloadEvent:

   def test_event_creation(self):
        """事件对象创建。"""
        event = HotReloadEvent(
            skill_name="test",
            event_type="added",
            old_description="old",
            new_description="new",
        )
        assert event.skill_name == "test"
        assert event.event_type == "added"
        assert event.old_description == "old"
        assert event.new_description == "new"
        assert event.timestamp > 0

   def test_event_str(self):
        """事件字符串表示。"""
        event = HotReloadEvent("test", "modified", "v1", "v2")
        assert "test" in str(event)
        assert "modified" in str(event)

   def test_event_types(self):
        """事件类型枚举。"""
        assert HotReloadEvent("s", "added", "", "").event_type == "added"
        assert HotReloadEvent("s", "modified", "", "").event_type == "modified"
        assert HotReloadEvent("s", "removed", "", "").event_type == "removed"


class TestIntegrationAutoReload:

   """端到端集成测试: 文件系统 → 监控 → 注册表 → 回调"""

   def setup_method(self):
        self.temp_dir = tempfile.mkdtemp(prefix="elution_e2e_")
        self.registry = SkillRegistry()
        self.events: List[HotReloadEvent] = []

        def on_event(event: HotReloadEvent):
            self.events.append(event)

        self.reloader = SkillHotReloader(
            skills_dir=self.temp_dir,
            registry=self.registry,
            on_reload=on_event,
        )

   def teardown_method(self):
        self.reloader.stop()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

   def test_full_lifecycle(self):
        """完整生命周期: 添加 → 修改 → 删除"""
        # 1. 初始扫描 — 空
        self.reloader.scan()
        assert self.registry.count == 0

        # 2. 添加技能
        skill_dir = Path(self.temp_dir) / "lifecycle-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(make_skill_md("lifecycle-skill", "V1", ["trigger-a"]))

        self.reloader.check_for_changes()
        assert self.registry.count == 1
        assert self.registry.find_by_trigger("trigger-a")

        # 3. 修改技能
        (skill_dir / "SKILL.md").write_text(make_skill_md("lifecycle-skill", "V2", ["trigger-b"]))
        self.reloader.check_for_changes()

        skill = self.registry.get("lifecycle-skill")
        assert skill.description == "V2"
        assert "trigger-b" in skill.triggers
        assert not self.registry.find_by_trigger("trigger-a")

        # 4. 删除技能
        shutil.rmtree(skill_dir)
        self.reloader.check_for_changes()
        assert self.registry.count == 0

   def test_concurrent_watch_and_manual(self):
        """监控循环 + 手动检查不冲突。"""
        self.reloader.start(interval=0.05)
        try:
            skill_dir = Path(self.temp_dir) / "conc-skill"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(make_skill_md("conc-skill", "Concurrent"))

            # 手动检查 + 监控循环同时运行
            self.reloader.check_for_changes()
            time.sleep(0.2)

            assert self.registry.count == 1
        finally:
            self.reloader.stop()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
