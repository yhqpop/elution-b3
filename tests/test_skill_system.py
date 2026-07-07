"""Elution 技能系统测试。

测试矩阵:
  1. Skill 数据结构和序列化
  2. parse_skill_md 解析 YAML frontmatter
  3. build_skill_md 序列化回 SKILL.md 格式
  4. build_prompt_context 构建 prompt 上下文
  5. SkillRegistry 注册/注销
  6. find_by_trigger 触发词匹配
  7. find_by_category 分类检索
  8. build_context 构建上下文
  9. SkillLoader 发现技能
  10. SkillLoader 加载单个技能
  11. SkillLoader 加载全部技能
  12. SkillLoader 加载到注册表
  13. SkillLoader 重新加载
  14. 端到端: 目录 → 加载 → 注册 → 匹配
  15. 错误处理: 缺失 SKILL.md
  16. 错误处理: 无效 YAML frontmatter
"""

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.skills.skill import Skill, parse_skill_md, build_skill_md, build_prompt_context
from src.skills.registry import SkillRegistry
from src.skills.loader import SkillLoader


# =============================================================================
# 1. Skill 数据结构与序列化
# =============================================================================

def test_skill_create_defaults():
    """Skill 创建默认值。"""
    skill = Skill(name="test-skill")
    assert skill.name == "test-skill"
    assert skill.description == ""
    assert skill.category == ""
    assert skill.triggers == []
    assert skill.instructions == ""
    assert skill.metadata == {}


def test_skill_with_all_fields():
    """Skill 创建含所有字段。"""
    skill = Skill(
        name="deploy-skill",
        description="Deploy applications",
        category="devops",
        triggers=["deploy", "release"],
        instructions="1. Build\n2. Test\n3. Deploy",
        metadata={"version": "1.0"},
        source_path="/test/path",
    )
    assert skill.name == "deploy-skill"
    assert skill.category == "devops"
    assert "deploy" in skill.triggers


def test_skill_to_dict_from_dict():
    """Skill 序列化/反序列化往返。"""
    original = Skill(
        name="round-trip",
        description="Test round trip",
        category="testing",
        triggers=["rt"],
        instructions="Round trip instructions",
        metadata={"key": "value"},
    )
    d = original.to_dict()
    restored = Skill.from_dict(d)

    assert restored.name == original.name
    assert restored.description == original.description
    assert restored.category == original.category
    assert restored.triggers == original.triggers
    assert restored.instructions == original.instructions
    assert restored.metadata == original.metadata


# =============================================================================
# 2-3. parse_skill_md 和 build_skill_md
# =============================================================================

def test_parse_skill_md_basic():
    """解析基本 SKILL.md (frontmatter + body)。"""
    content = """---
name: my-skill
description: A test skill
category: devops
triggers:
  - "deploy"
  - "release"
---

# My Skill

This is the skill instructions.
"""
    skill = parse_skill_md(content)

    assert skill.name == "my-skill"
    assert skill.description == "A test skill"
    assert skill.category == "devops"
    assert "deploy" in skill.triggers
    assert "release" in skill.triggers
    assert "skill instructions" in skill.instructions.lower()


def test_parse_skill_md_minimal():
    """解析最小 SKILL.md (只有 name)。"""
    content = """---
name: minimal
---

Just instructions.
"""
    skill = parse_skill_md(content)

    assert skill.name == "minimal"
    assert skill.description == ""
    assert skill.triggers == []


def test_parse_skill_md_no_frontmatter():
    """解析无 frontmatter 时,从 source_path 推导 name。"""
    content = "No frontmatter here, just instructions."

    # 没有 frontmatter 且没有 source_path → 使用 unnamed 兜底
    skill = parse_skill_md(content)
    assert skill.name == "unnamed"

    # 有 source_path → 从路径推导
    skill = parse_skill_md(content, source_path="/skills/my-skill/SKILL.md")
    assert skill.name == "my-skill"


def test_parse_skill_md_extra_metadata():
    """额外 frontmatter 字段存入 metadata。"""
    content = """---
name: meta-skill
version: 2.0
author: test
---

Instructions.
"""
    skill = parse_skill_md(content)

    assert skill.metadata.get("version") == 2.0
    assert skill.metadata.get("author") == "test"
    assert "version" not in [k for k in ["name", "description", "category", "triggers"]]


def test_build_skill_md_roundtrip():
    """build_skill_md → parse_skill_md 往返。"""
    original = Skill(
        name="round-trip",
        description="Test",
        category="dev",
        triggers=["build"],
        instructions="Some instructions here.",
        metadata={"version": "1.0"},
    )

    md_text = build_skill_md(original)
    restored = parse_skill_md(md_text)

    assert restored.name == original.name
    assert restored.description == original.description
    assert restored.category == original.category
    assert restored.triggers == original.triggers
    assert "instructions here" in restored.instructions.lower()


def test_parse_skill_md_invalid_yaml():
    """无效 YAML frontmatter 应降级处理。"""
    content = """---
name: broken
triggers: [invalid yaml {{{
---

Instructions.
"""
    skill = parse_skill_md(content)
    # 应该降级,不崩溃
    assert skill.name == "broken"


# =============================================================================
# 4. build_prompt_context
# =============================================================================

def test_build_prompt_context_basic():
    """构建基本 prompt 上下文。"""
    skill = Skill(
        name="example",
        description="Example skill",
        instructions="Do something.",
    )
    context = build_prompt_context(skill, query="deploy help")

    assert "[Skill: example]" in context
    assert "Example skill" in context
    assert "Do something." in context
    assert "deploy help" in context


def test_build_prompt_context_no_query():
    """无 query 时只输出技能信息。"""
    skill = Skill(name="simple", instructions="Steps here.")
    context = build_prompt_context(skill)

    assert "[Skill: simple]" in context
    assert "Context:" not in context


# =============================================================================
# 5-8. SkillRegistry
# =============================================================================

def test_registry_register_and_get():
    """注册并获取技能。"""
    registry = SkillRegistry()
    skill = Skill(name="test", description="Test skill", triggers=["t1"])
    registry.register(skill)

    assert registry.count == 1
    assert "test" in registry
    retrieved = registry.get("test")
    assert retrieved is not None
    assert retrieved.name == "test"


def test_registry_deregister():
    """注销技能。"""
    registry = SkillRegistry()
    registry.register(Skill(name="temp", triggers=["x"]))

    result = registry.deregister("temp")
    assert result is True
    assert registry.count == 0
    assert registry.get("temp") is None

    # 注销不存在的技能
    result = registry.deregister("nonexistent")
    assert result is False


def test_registry_list_skills():
    """列出所有技能。"""
    registry = SkillRegistry()
    registry.register(Skill(name="a", triggers=["t1"]))
    registry.register(Skill(name="b", triggers=["t2"]))

    names = registry.list_names()
    assert set(names) == {"a", "b"}

    skills = registry.list_skills()
    assert len(skills) == 2


def test_registry_overwrite():
    """同名技能覆盖。"""
    registry = SkillRegistry()
    registry.register(Skill(name="x", description="v1", triggers=["t"]))
    registry.register(Skill(name="x", description="v2", triggers=["t"]))

    assert registry.count == 1
    assert registry.get("x").description == "v2"


def test_find_by_trigger():
    """按触发词匹配。"""
    registry = SkillRegistry()
    registry.register(Skill(name="deploy", triggers=["deploy", "release"]))
    registry.register(Skill(name="debug", triggers=["debug", "fix"]))

    results = registry.find_by_trigger("How to deploy?")
    assert len(results) == 1
    assert results[0].name == "deploy"

    results = registry.find_by_trigger("Need to fix a bug")
    assert len(results) == 1
    assert results[0].name == "debug"


def test_find_by_trigger_case_insensitive():
    """触发词匹配不区分大小写。"""
    registry = SkillRegistry(case_sensitive=False)
    registry.register(Skill(name="build", triggers=["build", "compile"]))

    results = registry.find_by_trigger("How to BUILD?")
    assert len(results) == 1


def test_find_by_trigger_no_match():
    """无匹配返回空列表。"""
    registry = SkillRegistry()
    registry.register(Skill(name="deploy", triggers=["deploy"]))

    results = registry.find_by_trigger("How to cook pasta?")
    assert len(results) == 0


def test_find_by_category():
    """按分类检索。"""
    registry = SkillRegistry()
    registry.register(Skill(name="s1", category="devops"))
    registry.register(Skill(name="s2", category="devops"))
    registry.register(Skill(name="s3", category="data"))

    results = registry.find_by_category("devops")
    assert len(results) == 2

    results = registry.find_by_category("data")
    assert len(results) == 1


def test_build_context():
    """构建匹配技能上下文。"""
    registry = SkillRegistry()
    registry.register(Skill(
        name="deploy",
        description="Deploy apps",
        triggers=["deploy"],
        instructions="Run deploy.sh",
    ))
    registry.register(Skill(
        name="debug",
        description="Debug issues",
        triggers=["debug"],
        instructions="Use debugger",
    ))

    context = registry.build_context("deploy help")
    assert "[Skill: deploy]" in context
    assert "[Skill: debug]" not in context

    # max_skills 限制
    registry.register(Skill(name="release", triggers=["deploy", "release"],
                           instructions="Release steps"))
    context = registry.build_context("deploy help", max_skills=1)
    assert context.count("[Skill:") == 1


def test_registry_len_and_repr():
    """__len__ 和 __repr__。"""
    registry = SkillRegistry()
    assert len(registry) == 0
    registry.register(Skill(name="x"))
    assert len(registry) == 1
    assert "skills=1" in repr(registry)


# =============================================================================
# 9-13. SkillLoader
# =============================================================================

def test_loader_discover():
    """发现技能目录。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        # 创建技能目录
        (Path(tmpdir) / "skill-a").mkdir()
        (Path(tmpdir) / "skill-a" / "SKILL.md").write_text(
            "---\nname: skill-a\n---\nInstructions A"
        )
        (Path(tmpdir) / "skill-b").mkdir()
        (Path(tmpdir) / "skill-b" / "SKILL.md").write_text(
            "---\nname: skill-b\n---\nInstructions B"
        )
        # 没有 SKILL.md 的目录应被忽略
        (Path(tmpdir) / "not-a-skill").mkdir()

        loader = SkillLoader(tmpdir)
        discovered = loader.discover()

        assert len(discovered) == 2
        names = {d["name"] for d in discovered}
        assert "skill-a" in names
        assert "skill-b" in names


def test_loader_discover_empty():
    """空目录返回空列表。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        loader = SkillLoader(tmpdir)
        discovered = loader.discover()
        assert len(discovered) == 0


def test_loader_discover_invalid():
    """不存在的目录返回空列表。"""
    loader = SkillLoader("/nonexistent/path")
    assert loader.is_valid is False
    discovered = loader.discover()
    assert len(discovered) == 0


def test_loader_load_single():
    """加载单个技能。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        skill_dir = Path(tmpdir) / "test-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: loaded-skill\ndescription: Loaded test\ncategory: test\ntriggers:\n  - load\n---\n\nSteps for loading."
        )
        (skill_dir / "scripts").mkdir()
        (skill_dir / "templates").mkdir()

        loader = SkillLoader(tmpdir)
        skill = loader.load("test-skill")

        assert skill is not None
        assert skill.name == "loaded-skill"
        assert skill.description == "Loaded test"
        assert "load" in skill.triggers
        assert skill.metadata.get("has_scripts") is True
        assert skill.metadata.get("has_templates") is True


def test_loader_load_nonexistent():
    """加载不存在的技能返回 None。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        loader = SkillLoader(tmpdir)
        skill = loader.load("nonexistent")
        assert skill is None


def test_loader_load_all():
    """加载所有技能。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        for name in ["alpha", "beta", "gamma"]:
            skill_dir = Path(tmpdir) / name
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: {name}\n---\n{name} instructions."
            )

        loader = SkillLoader(tmpdir)
        skills = loader.load_all()

        assert len(skills) == 3
        names = {s.name for s in skills}
        assert names == {"alpha", "beta", "gamma"}


def test_loader_load_into_registry():
    """加载所有技能到注册表。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        for name in ["devops", "testing"]:
            skill_dir = Path(tmpdir) / name
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: {name}\ntriggers:\n  - {name}\n---\n{name} skill."
            )

        registry = SkillRegistry()
        loader = SkillLoader(tmpdir)
        count = loader.load_into_registry(registry)

        assert count == 2
        assert registry.count == 2
        assert "devops" in registry
        assert "testing" in registry


def test_loader_reload():
    """重新加载技能。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        skill_dir = Path(tmpdir) / "reloadable"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("---\nname: reloadable\n---\nVersion 1")

        registry = SkillRegistry()
        loader = SkillLoader(tmpdir)
        count = loader.load_into_registry(registry)
        assert count == 1
        assert "Version 1" in registry.get("reloadable").instructions

        # 修改 SKILL.md
        (skill_dir / "SKILL.md").write_text("---\nname: reloadable\n---\nVersion 2")

        # 重新加载
        result = loader.reload("reloadable", registry)
        assert result is True
        assert "Version 2" in registry.get("reloadable").instructions


# =============================================================================
# 14-16. 端到端与错误处理
# =============================================================================

def test_e2e_directory_to_match():
    """端到端: 目录 → 加载 → 注册 → 触发词匹配。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        # 创建两个技能
        for name, triggers in [("deploy", ["deploy", "release"]),
                                ("debug", ["debug", "fix"])]:
            skill_dir = Path(tmpdir) / name
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: {name}\ntriggers:\n  - {triggers[0]}\n  - {triggers[1]}\n---\n{title(name)} instructions."
            )

        registry = SkillRegistry()
        loader = SkillLoader(tmpdir)
        loader.load_into_registry(registry)

        # 触发匹配
        results = registry.find_by_trigger("I need to deploy my app")
        assert len(results) == 1
        assert results[0].name == "deploy"

        results = registry.find_by_trigger("fix this bug")
        assert len(results) == 1
        assert results[0].name == "debug"


def test_e2e_build_context_from_loaded():
    """端到端: 加载 → build_context 生成 prompt 片段。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        skill_dir = Path(tmpdir) / "helper"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: helper\ndescription: Help with tasks\ntriggers:\n  - help\n---\n\nAlways be concise."
        )

        registry = SkillRegistry()
        loader = SkillLoader(tmpdir)
        loader.load_into_registry(registry)

        context = registry.build_context("help me deploy")
        assert "[Skill: helper]" in context
        assert "Always be concise" in context


def test_parse_invalid_yaml_no_crash():
    """无效 YAML 不应崩溃。"""
    content = """---
name: safe
triggers: [broken yaml
---
Body text.
"""
    skill = parse_skill_md(content)
    # YAML 解析失败, name 仍然从有效部分获取
    assert skill.name == "safe"
    assert "Body text" in skill.instructions


def test_build_skill_md_empty_skill():
    """空技能也能序列化。"""
    skill = Skill(name="empty")
    md = build_skill_md(skill)
    assert "---" in md
    assert "name: empty" in md


# =============================================================================
# 辅助函数
# =============================================================================

def title(name: str) -> str:
    return name.capitalize()


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])