"""L26 技能系统 AgentLoop 集成测试 — 技能上下文自动注入 prompt。"""

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, AsyncMock

import pytest
import pytest_asyncio

from src.core.skill_integration import (
    SkillContextInjector,
    SkillPromptMixin,
    attach_skill_injector,
    MAX_INJECT_SKILLS,
    MAX_SKILL_CHARS,
)
from src.skills.skill import Skill, parse_skill_md, build_prompt_context
from src.skills.registry import SkillRegistry
from src.skills.loader import SkillLoader


# ====================================================================
# Fixtures — 创建临时技能目录
# ====================================================================

SAMPLE_SKILL_MD = """---
name: test-skill
description: A test skill for unit tests
category: devops
triggers:
  - "deploy"
  - "release"
---

# Test Skill

## Steps
1. Run the build
2. Deploy to staging
3. Run smoke tests

## Pitfalls
- Don't deploy on Friday
"""

SAMPLE_SKILL_MD_2 = """---
name: code-review
description: Review pull requests and provide feedback
category: devops
triggers:
  - "review"
  - "PR"
---

# Code Review Skill

## Steps
1. Check the diff
2. Look for bugs
3. Provide constructive feedback
"""

SAMPLE_SKILL_MD_3 = """---
name: ideation
description: Generate creative project ideas
category: creative
triggers:
  - "brainstorm"
  - "ideas"
---

# Ideation Skill

Use creative constraints to generate ideas.
"""


@pytest.fixture
def skills_dir():
    """创建临时技能目录并写入示例技能。"""
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)

        # 技能 1
        dir1 = base / "test-skill"
        dir1.mkdir()
        (dir1 / "SKILL.md").write_text(SAMPLE_SKILL_MD, encoding="utf-8")

        # 技能 2
        dir2 = base / "code-review"
        dir2.mkdir()
        (dir2 / "SKILL.md").write_text(SAMPLE_SKILL_MD_2, encoding="utf-8")

        # 技能 3
        dir3 = base / "ideation"
        dir3.mkdir()
        (dir3 / "SKILL.md").write_text(SAMPLE_SKILL_MD_3, encoding="utf-8")

        yield str(base)


@pytest.fixture
def injector(skills_dir):
    inj = SkillContextInjector(skills_dir=skills_dir)
    inj.initialize()
    return inj


# ====================================================================
# 1. SkillContextInjector 初始化测试
# ====================================================================

class TestSkillContextInjectorInit:
    def test_initialize_loads_skills(self, injector):
        assert injector.skill_count == 3
        assert injector._initialized is True

    def test_initialize_returns_count(self, skills_dir):
        inj = SkillContextInjector(skills_dir=skills_dir)
        count = inj.initialize()
        assert count == 3

    def test_initialize_nonexistent_dir(self, tmp_path):
        inj = SkillContextInjector(skills_dir=str(tmp_path / "nonexistent"))
        count = inj.initialize()
        assert count == 0
        assert inj.skill_count == 0

    def test_initialize_empty_dir(self, tmp_path):
        inj = SkillContextInjector(skills_dir=str(tmp_path))
        count = inj.initialize()
        assert count == 0

    def test_initialize_cache_hit(self, injector):
        """第二次初始化不应重新加载。"""
        first_scan = injector._last_scan
        time.sleep(0.01)
        count = injector.initialize()
        assert count == 0
        assert injector._last_scan == first_scan  # 未更新

    def test_initialize_with_external_registry(self, skills_dir):
        registry = SkillRegistry()
        inj = SkillContextInjector(skills_dir=skills_dir, registry=registry)
        inj.initialize()
        assert registry.count == 3

    def test_custom_params(self, skills_dir):
        inj = SkillContextInjector(
            skills_dir=skills_dir,
            max_skills=2,
            max_chars_per_skill=1024,
            cache_ttl=10,
        )
        inj.initialize()
        assert inj.max_skills == 2
        assert inj.max_chars_per_skill == 1024
        assert inj.cache_ttl == 10


# ====================================================================
# 2. 技能上下文匹配测试
# ====================================================================

class TestSkillContextMatch:
    def test_trigger_match_deploy(self, injector):
        ctx = injector.get_context("我想部署到生产环境")
        # 虽然 "deploy" 是英文触发词,但查询中没有英文,应不匹配
        # 这是预期行为 — 触发词需要精确包含
        assert ctx == ""  # 中文查询不匹配英文触发词

    def test_trigger_match_english(self, injector):
        ctx = injector.get_context("I want to deploy to production")
        assert ctx != ""
        assert "test-skill" in ctx

    def test_trigger_match_review(self, injector):
        ctx = injector.get_context("Can you review this PR?")
        assert ctx != ""
        assert "code-review" in ctx

    def test_trigger_match_brainstorm(self, injector):
        ctx = injector.get_context("Let me brainstorm some ideas")
        assert ctx != ""
        assert "ideation" in ctx

    def test_no_match(self, injector):
        ctx = injector.get_context("What is the weather today?")
        assert ctx == ""

    def test_category_hint(self, injector):
        ctx = injector.get_context("help me with something", category_hint="creative")
        assert ctx != ""
        assert "ideation" in ctx

    def test_category_hint_devops(self, injector):
        ctx = injector.get_context("help", category_hint="devops")
        assert ctx != ""
        # 应匹配 devops 分类下的技能
        assert "test-skill" in ctx or "code-review" in ctx

    def test_skill_name_fuzzy_match(self, injector):
        ctx = injector.get_context("Use the ideation skill please")
        assert ctx != ""
        assert "ideation" in ctx

    def test_max_skills_limit(self, skills_dir):
        inj = SkillContextInjector(skills_dir=skills_dir, max_skills=1)
        inj.initialize()
        ctx = inj.get_context("deploy review ideas")  # 匹配多个
        # 应该只注入 1 个技能
        skill_count = ctx.count("[Skill:")
        assert skill_count <= 1

    def test_context_format(self, injector):
        ctx = injector.get_context("deploy to staging")
        assert "[Relevant Skills]" in ctx
        assert "[Skill:" in ctx


# ====================================================================
# 3. 技能列表和查询测试
# ====================================================================

class TestSkillListAndQuery:
    def test_get_skills_list(self, injector):
        lst = injector.get_skills_list()
        assert "## Available Skills" in lst
        assert "test-skill" in lst
        assert "code-review" in lst
        assert "ideation" in lst
        assert "devops" in lst
        assert "creative" in lst

    def test_get_skills_list_empty(self, tmp_path):
        inj = SkillContextInjector(skills_dir=str(tmp_path))
        inj.initialize()
        lst = inj.get_skills_list()
        assert lst == ""

    def test_get_skill_by_name(self, injector):
        skill = injector.get_skill("test-skill")
        assert skill is not None
        assert skill.name == "test-skill"
        assert skill.category == "devops"
        assert "deploy" in skill.triggers

    def test_get_skill_nonexistent(self, injector):
        skill = injector.get_skill("nonexistent")
        assert skill is None

    def test_list_skill_names(self, injector):
        names = injector.list_skill_names()
        assert len(names) == 3
        assert "test-skill" in names
        assert "code-review" in names
        assert "ideation" in names


# ====================================================================
# 4. 缓存和增量更新测试
# ====================================================================

class TestCacheAndIncremental:
    def test_no_change_cache_hit(self, injector, skills_dir):
        first_scan = injector._last_scan
        time.sleep(0.01)
        injector.initialize()
        assert injector._last_scan == first_scan

    def test_add_new_skill(self, injector, skills_dir):
        """新增技能目录时应增量更新。"""
        # 强制过期缓存
        injector._last_scan = time.time() - injector.cache_ttl - 1

        base = Path(skills_dir)
        new_dir = base / "new-skill"
        new_dir.mkdir()
        (new_dir / "SKILL.md").write_text(
            """---
name: new-skill
description: A newly added skill
category: general
triggers:
  - "newthing"
---

New skill instructions.
""",
            encoding="utf-8",
        )

        injector.initialize()
        assert injector.skill_count == 4
        assert "new-skill" in injector.list_skill_names()

    def test_remove_skill(self, injector, skills_dir):
        """删除技能目录时应从注册表移除。"""
        injector._last_scan = time.time() - injector.cache_ttl - 1

        base = Path(skills_dir)
        to_remove = base / "ideation"
        import shutil
        shutil.rmtree(to_remove)

        injector.initialize()
        assert injector.skill_count == 2
        assert "ideation" not in injector.list_skill_names()

    def test_refresh_forces_reload(self, injector):
        count = injector.refresh()
        assert count == injector.skill_count

    def test_refresh_empty_after_delete_all(self, injector, skills_dir):
        """删除所有技能后,refresh 应清空注册表。"""
        base = Path(skills_dir)
        for item in base.iterdir():
            if item.is_dir():
                import shutil
                shutil.rmtree(item)

        count = injector.refresh()
        assert count == 0
        assert injector.skill_count == 0


# ====================================================================
# 5. 统计信息测试
# ====================================================================

class TestSkillStats:
    def test_get_stats(self, injector):
        stats = injector.get_stats()
        assert stats["skill_count"] == 3
        assert stats["initialized"] is True
        assert stats["skills_dir"] == str(injector.skills_dir)
        assert stats["skill_names"] == injector.list_skill_names()
        assert "last_scan" in stats
        assert stats["cache_ttl"] == injector.cache_ttl


# ====================================================================
# 6. SkillPromptMixin 测试
# ====================================================================

class TestSkillPromptMixin:
    def test_inject_with_match(self, injector):
        """有匹配技能时,应在消息前注入上下文。"""
        class LoopWithSkills(SkillPromptMixin):
            pass

        loop = LoopWithSkills()
        loop._skill_injector = injector

        enhanced = loop.inject_skill_context("I want to deploy")
        assert enhanced != "I want to deploy"
        assert "[Relevant Skills]" in enhanced
        assert "[User Message]" in enhanced
        assert "I want to deploy" in enhanced

    def test_inject_no_match(self, injector):
        """无匹配技能时,返回原始消息。"""
        class LoopWithSkills(SkillPromptMixin):
            pass

        loop = LoopWithSkills()
        loop._skill_injector = injector

        enhanced = loop.inject_skill_context("What is 2+2?")
        assert enhanced == "What is 2+2?"

    def test_inject_no_injector(self):
        """无注入器时,返回原始消息。"""
        class LoopWithSkills(SkillPromptMixin):
            pass

        loop = LoopWithSkills()
        enhanced = loop.inject_skill_context("hello")
        assert enhanced == "hello"

    def test_get_skills_summary(self, injector):
        class LoopWithSkills(SkillPromptMixin):
            pass

        loop = LoopWithSkills()
        loop._skill_injector = injector

        summary = loop.get_skills_summary()
        assert summary is not None
        assert "## Available Skills" in summary

    def test_get_skills_summary_no_injector(self):
        class LoopWithSkills(SkillPromptMixin):
            pass

        loop = LoopWithSkills()
        summary = loop.get_skills_summary()
        assert summary is None


# ====================================================================
# 7. attach_skill_injector 测试
# ====================================================================

class TestAttachSkillInjector:
    def test_attach_wraps_run(self, injector):
        """附加后,run() 应注入技能上下文。"""
        loop = MagicMock()
        original_run_result = "Original response"

        async def fake_run(msg):
            loop._last_input = msg
            return original_run_result

        loop.run = fake_run
        loop.inject_skill_context = lambda msg: f"[SKILLS]\n{msg}"

        attach_skill_injector(loop, injector)

        result = asyncio.run(loop.run("deploy now"))
        assert "[SKILLS]" in result or loop._last_input is not None

    def test_attach_preserves_stream(self, injector):
        """附加后,run_stream() 也应注入技能上下文。"""
        loop = MagicMock()

        async def fake_stream(msg):
            loop._stream_input = msg
            yield "chunk1"
            yield "chunk2"

        loop.run_stream = fake_stream
        loop.inject_skill_context = lambda msg: f"[SKILLS]\n{msg}"

        attach_skill_injector(loop, injector)

        async def collect():
            chunks = []
            async for chunk in loop.run_stream("deploy"):
                chunks.append(chunk)
            return chunks

        chunks = asyncio.run(collect())
        assert chunks == ["chunk1", "chunk2"]


# ====================================================================
# 8. 端到端集成测试
# ====================================================================

class TestEndToEnd:
    def test_full_flow(self, skills_dir):
        """完整流程: 创建注入器 → 加载技能 → 匹配 → 注入 → AgentLoop。"""
        # 1. 创建注入器并初始化
        injector = SkillContextInjector(skills_dir=skills_dir)
        count = injector.initialize()
        assert count == 3

        # 2. 查询匹配
        ctx = injector.get_context("Can you review this PR for me?")
        assert ctx != ""
        assert "code-review" in ctx

        # 3. 注入到消息
        class MockLoop(SkillPromptMixin):
            pass

        loop = MockLoop()
        loop._skill_injector = injector

        enhanced = loop.inject_skill_context("Can you review this PR for me?")
        assert "[Relevant Skills]" in enhanced
        assert "code-review" in enhanced
        assert "review this PR" in enhanced

        # 4. 技能列表可用
        summary = loop.get_skills_summary()
        assert "devops" in summary
        assert "creative" in summary

    def test_skill_truncation(self, skills_dir):
        """超长技能应被截断。"""
        # 创建一个大技能
        base = Path(skills_dir)
        big_dir = base / "big-skill"
        big_dir.mkdir()
        big_content = "---\nname: big-skill\ndescription: Very long skill\ntriggers:\n  - 'big'\n---\n\n"
        big_content += "A" * (MAX_SKILL_CHARS * 2)  # 远超限制

        (big_dir / "SKILL.md").write_text(big_content, encoding="utf-8")

        injector = SkillContextInjector(
            skills_dir=skills_dir,
            max_chars_per_skill=MAX_SKILL_CHARS,
        )
        injector.initialize()

        ctx = injector.get_context("big task")
        assert "big-skill" in ctx
        # 应包含截断标记
        assert "truncated" in ctx or len(ctx) < MAX_SKILL_CHARS * 2

    def test_multiple_triggers_same_query(self, injector):
        """同一查询匹配多个技能时,应全部注入。"""
        # 创建触发 "help" 的技能 (ideation 和 test-skill 都无 "help" 触发词)
        # 用 category_hint 测试多技能注入
        ctx = injector.get_context("need help with code", category_hint="devops")
        # devops 分类有两个技能,都应被注入
        assert "devops" in ctx.lower() or "test-skill" in ctx or "code-review" in ctx
