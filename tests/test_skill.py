"""技能系统测试 — parser + index + tool + template_engine。

覆盖:
- Frontmatter 解析
- 平台/环境匹配
- 技能索引扫描
- skill_view / skill_manage
- 模板引擎渲染
"""

import os
import sys
import tempfile
import shutil
from pathlib import Path

# 确保项目根目录在 sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))


def _make_skill_dir(name: str, content: str, base: Path) -> Path:
    """创建测试技能目录"""
    skill_dir = base / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")
    return skill_dir


# ========================================================================
# parser 测试
# ========================================================================

def test_parse_frontmatter_basic():
    """基础 frontmatter 解析"""
    from src.skill.parser import parse_frontmatter

    content = """---
name: test-skill
version: 1.0.0
description: "A test skill"
tags: [test, demo]
platforms: [linux, macos]
---

# Test Skill

This is the body.
"""
    fm, body = parse_frontmatter(content)
    assert fm["name"] == "test-skill"
    assert fm["version"] == "1.0.0"
    assert fm["description"] == "A test skill"
    assert fm["tags"] == ["test", "demo"]
    assert fm["platforms"] == ["linux", "macos"]
    assert "Test Skill" in body
    assert "This is the body" in body
    print("  test_parse_frontmatter_basic: PASSED")


def test_parse_frontmatter_empty():
    """无 frontmatter"""
    from src.skill.parser import parse_frontmatter

    content = "# No frontmatter\n\nJust body."
    fm, body = parse_frontmatter(content)
    assert fm == {}
    assert "# No frontmatter" in body
    print("  test_parse_frontmatter_empty: PASSED")


def test_skill_matches_platform():
    """平台匹配"""
    from src.skill.parser import skill_matches_platform

    # 无声明 = 全兼容
    assert skill_matches_platform({}, "linux")
    assert skill_matches_platform({}, "win32")

    # 精确匹配
    assert skill_matches_platform({"platforms": ["linux"]}, "linux")
    assert not skill_matches_platform({"platforms": ["macos"]}, "linux")
    assert skill_matches_platform({"platforms": ["linux", "macos"]}, "linux")
    assert skill_matches_platform({"platforms": ["linux", "macos"]}, "darwin")

    # windows
    assert skill_matches_platform({"platforms": ["windows"]}, "win32")
    print("  test_skill_matches_platform: PASSED")


def test_skill_matches_environment():
    """环境匹配"""
    from src.skill.parser import skill_matches_environment

    # 无声明 = 全匹配
    assert skill_matches_environment({})
    assert skill_matches_environment({}, active_envs=["kanban"])

    # 精确匹配
    assert skill_matches_environment({"environments": ["kanban"]}, active_envs=["kanban"])
    assert not skill_matches_environment({"environments": ["kanban"]}, active_envs=["docker"])
    assert skill_matches_environment({"environments": ["kanban", "docker"]}, active_envs=["docker"])

    # 未知标签 = fail-open
    assert skill_matches_environment({"environments": ["unknown_tag"]}, active_envs=[])
    print("  test_skill_matches_environment: PASSED")


def test_extract_skill_description():
    """描述提取"""
    from src.skill.parser import extract_skill_description

    # frontmatter description
    fm = {"description": "This is a test skill"}
    desc = extract_skill_description(fm, "body text")
    assert desc == "This is a test skill"

    # body 回退 (标题)
    fm2 = {}
    desc2 = extract_skill_description(fm2, "# My Skill\n\nBody text")
    assert desc2 == "My Skill"

    # body 回退 (首行非空)
    desc3 = extract_skill_description(fm2, "First line body\n\n# Title")
    assert desc3 == "First line body"
    print("  test_extract_skill_description: PASSED")


def test_extract_trigger_conditions():
    """触发条件提取"""
    from src.skill.parser import extract_trigger_conditions

    fm = {"when": "User asks for help", "tags": ["help", "support"]}
    body = "Use when debugging issues"
    triggers = extract_trigger_conditions(fm, body)
    assert "User asks for help" in triggers
    assert "debugging issues" in triggers
    assert "help" in triggers
    print("  test_extract_trigger_conditions: PASSED")


def test_is_discoverable():
    """路径发现规则"""
    from src.skill.parser import is_discoverable, EXCLUDED_DIRS
    from pathlib import Path as P

    # 正常路径
    assert is_discoverable(P("/skills/my-skill/SKILL.md"))

    # 排除目录
    assert not is_discoverable(P("/skills/.git/hooks/SKILL.md"))
    assert not is_discoverable(P("/skills/__pycache__/SKILL.md"))
    print("  test_is_discoverable: PASSED")


# ========================================================================
# SkillFile 测试
# ========================================================================

def test_skill_file_load():
    """SkillFile 加载"""
    from src.skill.parser import SkillFile

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        content = """---
name: file-test
version: 2.0.0
description: "Test file loading"
platforms: [linux]
tags: [file, test]
---

# File Test Skill

Steps to follow.
"""
        skill_dir = _make_skill_dir("file-test", content, base)

        # 创建支持文件
        ref_dir = skill_dir / "references"
        ref_dir.mkdir()
        (ref_dir / "api.md").write_text("# API Reference", encoding="utf-8")

        skill = SkillFile.load(skill_dir / "SKILL.md", skills_root=base)

        assert skill.name == "file-test"
        assert skill.version == "2.0.0"
        assert skill.description == "Test file loading"
        assert "file-test" == skill.category
        assert "references/api.md" in skill.linked_files
        print("  test_skill_file_load: PASSED")


# ========================================================================
# SkillIndex 测试
# ========================================================================

def test_skill_index_scan():
    """技能索引扫描"""
    from src.skill.index import SkillIndex

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)

        # 创建多个技能
        for name in ["skill-a", "skill-b", "skill-c"]:
            content = f"""---
name: {name}
description: "Skill {name.upper()}"
---

# {name}
"""
            _make_skill_dir(name, content, base)

        # 创建排除目录中的技能 (应该被跳过)
        excluded = base / "__pycache__" / "hidden-skill"
        excluded.mkdir(parents=True)
        (excluded / "SKILL.md").write_text("---\nname: hidden\n---\n", encoding="utf-8")

        index = SkillIndex(skills_dirs=[base])
        skills = index.scan_all()

        names = {s.name for s in skills}
        assert "skill-a" in names
        assert "skill-b" in names
        assert "skill-c" in names
        assert "hidden" not in names
        print("  test_skill_index_scan: PASSED")


def test_skill_index_disabled():
    """禁用技能过滤"""
    from src.skill.index import SkillIndex

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)

        for name in ["active", "disabled-one"]:
            content = f"""---
name: {name}
---
"""
            _make_skill_dir(name, content, base)

        index = SkillIndex(
            skills_dirs=[base],
            disabled_skills={"disabled-one"},
        )
        skills = index.scan_all()
        names = {s.name for s in skills}

        assert "active" in names
        assert "disabled-one" not in names
        print("  test_skill_index_disabled: PASSED")


def test_skill_index_get_by_name():
    """按名称查找"""
    from src.skill.index import SkillIndex

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        _make_skill_dir("findme", "---\nname: findme\n---\n", base)

        index = SkillIndex(skills_dirs=[base])
        index.scan_all()

        found = index.get_by_name("findme")
        assert found is not None
        assert found.name == "findme"

        not_found = index.get_by_name("missing")
        assert not_found is None
        print("  test_skill_index_get_by_name: PASSED")


def test_skill_index_categories():
    """分类分组"""
    from src.skill.index import SkillIndex

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)

        # 分类技能
        cat_dir = base / "devops" / "deploy-skill"
        cat_dir.mkdir(parents=True)
        (cat_dir / "SKILL.md").write_text(
            "---\nname: deploy-skill\ncategory: devops\n---\n", encoding="utf-8"
        )

        index = SkillIndex(skills_dirs=[base])
        index.scan_all()

        categories = index.list_categories()
        assert "devops" in categories
        assert "deploy-skill" in categories["devops"]
        print("  test_skill_index_categories: PASSED")


def test_skill_index_cache():
    """缓存机制"""
    from src.skill.index import SkillIndex
    import time

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        _make_skill_dir("cached", "---\nname: cached\n---\n", base)

        index = SkillIndex(skills_dirs=[base])
        index.scan_all()

        assert len(index) == 1
        assert not index.needs_rebuild(base)
        print("  test_skill_index_cache: PASSED")


# ========================================================================
# SkillTool 测试
# ========================================================================

def test_skill_view():
    """skill_view 基本功能"""
    from src.skill.index import SkillIndex
    from src.skill.tool import SkillTool

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        content = """---
name: view-test
version: 1.0
description: "View test skill"
---

# View Test

Body content here.
"""
        _make_skill_dir("view-test", content, base)

        index = SkillIndex(skills_dirs=[base])
        tool = SkillTool([base], index)

        result = tool.skill_view("view-test")
        assert result["status"] == "ok"
        assert result["name"] == "view-test"
        assert result["version"] == "1.0"
        assert result["description"] == "View test skill"
        print("  test_skill_view: PASSED")


def test_skill_view_not_found():
    """skill_view 找不到"""
    from src.skill.index import SkillIndex
    from src.skill.tool import SkillTool

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        index = SkillIndex(skills_dirs=[base])
        tool = SkillTool([base], index)

        result = tool.skill_view("nonexistent")
        assert result["status"] == "not_found"
        print("  test_skill_view_not_found: PASSED")


def test_skill_view_linked_file():
    """skill_view 查看支持文件"""
    from src.skill.index import SkillIndex
    from src.skill.tool import SkillTool

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        skill_dir = _make_skill_dir("linked", "---\nname: linked\n---\n", base)

        ref_dir = skill_dir / "templates"
        ref_dir.mkdir()
        (ref_dir / "config.yaml").write_text("key: value", encoding="utf-8")

        index = SkillIndex(skills_dirs=[base])
        tool = SkillTool([base], index)

        result = tool.skill_view("linked", file_path="templates/config.yaml")
        assert result["status"] == "ok"
        assert "key: value" in result["content"]
        print("  test_skill_view_linked_file: PASSED")


def test_skill_manage_create():
    """skill_manage create"""
    from src.skill.index import SkillIndex
    from src.skill.tool import SkillTool

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)

        index = SkillIndex(skills_dirs=[base])
        tool = SkillTool([base], index)

        content = """---
name: created-skill
description: "Created by test"
---

# Created Skill
"""
        result = tool.skill_manage("create", "created-skill", content=content)
        assert result["status"] == "ok"
        assert (base / "created-skill" / "SKILL.md").exists()

        # 重建索引后能找到
        index.clear_cache()
        index.scan_all()
        found = index.get_by_name("created-skill")
        assert found is not None
        print("  test_skill_manage_create: PASSED")


def test_skill_manage_create_with_category():
    """skill_manage create 带分类"""
    from src.skill.index import SkillIndex
    from src.skill.tool import SkillTool

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)

        index = SkillIndex(skills_dirs=[base])
        tool = SkillTool([base], index)

        result = tool.skill_manage(
            "create",
            "cat-skill",
            content="---\nname: cat-skill\n---\n",
            category="devops",
        )
        assert result["status"] == "ok"
        assert (base / "devops" / "cat-skill" / "SKILL.md").exists()
        print("  test_skill_manage_create_with_category: PASSED")


def test_skill_manage_patch():
    """skill_manage patch"""
    from src.skill.index import SkillIndex
    from src.skill.tool import SkillTool

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        _make_skill_dir(
            "patchable",
            "---\nname: patchable\n---\n\nOriginal body text here.\n",
            base,
        )

        index = SkillIndex(skills_dirs=[base])
        tool = SkillTool([base], index)

        result = tool.skill_manage(
            "patch",
            "patchable",
            old_string="Original body",
            new_string="Patched body",
        )
        assert result["status"] == "ok"

        content = (base / "patchable" / "SKILL.md").read_text(encoding="utf-8")
        assert "Patched body" in content
        assert "Original body" not in content
        print("  test_skill_manage_patch: PASSED")


def test_skill_manage_edit():
    """skill_manage edit (完整重写)"""
    from src.skill.index import SkillIndex
    from src.skill.tool import SkillTool

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        _make_skill_dir(
            "editable",
            "---\nname: editable\n---\n\nOld content.\n",
            base,
        )

        index = SkillIndex(skills_dirs=[base])
        tool = SkillTool([base], index)

        new_content = """---
name: editable
version: 2.0
---

# Completely new content
"""
        result = tool.skill_manage("edit", "editable", content=new_content)
        assert result["status"] == "ok"

        actual = (base / "editable" / "SKILL.md").read_text(encoding="utf-8")
        assert "Completely new" in actual
        assert "Old content" not in actual
        print("  test_skill_manage_edit: PASSED")


def test_skill_manage_delete():
    """skill_manage delete"""
    from src.skill.index import SkillIndex
    from src.skill.tool import SkillTool

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        skill_dir = _make_skill_dir(
            "deletable",
            "---\nname: deletable\n---\n",
            base,
        )

        index = SkillIndex(skills_dirs=[base])
        tool = SkillTool([base], index)

        result = tool.skill_manage("delete", "deletable")
        assert result["status"] == "ok"
        assert not skill_dir.exists()
        print("  test_skill_manage_delete: PASSED")


def test_skill_manage_write_support_file():
    """skill_manage write_file"""
    from src.skill.index import SkillIndex
    from src.skill.tool import SkillTool

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        _make_skill_dir("has-ref", "---\nname: has-ref\n---\n", base)

        index = SkillIndex(skills_dirs=[base])
        tool = SkillTool([base], index)

        result = tool.skill_manage(
            "write_file",
            "has-ref",
            file_path="references/data.json",
            file_content='{"key": "value"}',
        )
        assert result["status"] == "ok"
        assert (base / "has-ref" / "references" / "data.json").exists()
        print("  test_skill_manage_write_support_file: PASSED")


def test_skill_manage_remove_file():
    """skill_manage remove_file"""
    from src.skill.index import SkillIndex
    from src.skill.tool import SkillTool

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        skill_dir = _make_skill_dir("has-to-remove", "---\nname: has-to-remove\n---\n", base)

        ref_dir = skill_dir / "references"
        ref_dir.mkdir()
        (ref_dir / "old.md").write_text("old content", encoding="utf-8")

        index = SkillIndex(skills_dirs=[base])
        tool = SkillTool([base], index)

        result = tool.skill_manage("remove_file", "has-to-remove", file_path="references/old.md")
        assert result["status"] == "ok"
        assert not (ref_dir / "old.md").exists()
        print("  test_skill_manage_remove_file: PASSED")


def test_skill_list():
    """list_skills"""
    from src.skill.index import SkillIndex
    from src.skill.tool import SkillTool

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        for name in ["list-a", "list-b"]:
            _make_skill_dir(name, f"---\nname: {name}\ndescription: Desc {name}\n---\n", base)

        index = SkillIndex(skills_dirs=[base])
        tool = SkillTool([base], index)

        skills = tool.list_skills()
        names = [s["name"] for s in skills]
        assert "list-a" in names
        assert "list-b" in names
        print("  test_skill_list: PASSED")


def test_available_skills_prompt():
    """构建 available_skills 提示块"""
    from src.skill.index import SkillIndex
    from src.skill.tool import SkillTool

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        _make_skill_dir(
            "prompt-skill",
            "---\nname: prompt-skill\ndescription: \"A prompt skill\"\n---\n",
            base,
        )

        index = SkillIndex(skills_dirs=[base])
        tool = SkillTool([base], index)

        prompt = tool.build_available_skills_prompt()
        assert "<available_skills>" in prompt
        assert "</available_skills>" in prompt
        assert "prompt-skill" in prompt
        assert "A prompt skill" in prompt
        print("  test_available_skills_prompt: PASSED")


# ========================================================================
# Template Engine 测试
# ========================================================================

def test_template_simple_variable():
    """简单变量替换"""
    from src.skill.template_engine import render_template

    result = render_template(
        "Hello, {{name}}!",
        {"name": "World"},
    )
    assert result == "Hello, World!"
    print("  test_template_simple_variable: PASSED")


def test_template_nested_attribute():
    """嵌套属性访问"""
    from src.skill.template_engine import render_template

    result = render_template(
        "{{user.name}} is {{user.age}} years old",
        {"user": {"name": "Alice", "age": 30}},
    )
    assert result == "Alice is 30 years old"
    print("  test_template_nested_attribute: PASSED")


def test_template_default_value():
    """默认值过滤器"""
    from src.skill.template_engine import render_template

    result = render_template(
        "Name is {{name | default('Unknown')}}",
        {"name": ""},
    )
    assert result == "Name is Unknown"

    result2 = render_template(
        "Name is {{name | default('Unknown')}}",
        {"name": "Bob"},
    )
    assert result2 == "Name is Bob"
    print("  test_template_default_value: PASSED")


def test_template_if():
    """条件块"""
    from src.skill.template_engine import render_template

    result = render_template(
        "{% if enabled %}ON{% else %}OFF{% endif %}",
        {"enabled": True},
    )
    assert result == "ON"

    result2 = render_template(
        "{% if enabled %}ON{% else %}OFF{% endif %}",
        {"enabled": False},
    )
    assert result2 == "OFF"
    print("  test_template_if: PASSED")


def test_template_if_comparison():
    """条件比较"""
    from src.skill.template_engine import render_template

    result = render_template(
        "{% if mode == 'prod' %}Production{% else %}Development{% endif %}",
        {"mode": "prod"},
    )
    assert result == "Production"

    result2 = render_template(
        "{% if mode == 'prod' %}Production{% else %}Development{% endif %}",
        {"mode": "dev"},
    )
    assert result2 == "Development"
    print("  test_template_if_comparison: PASSED")


def test_template_if_in():
    """条件 in 检查"""
    from src.skill.template_engine import render_template

    result = render_template(
        "{% if 'terminal' in toolsets %}has terminal{% endif %}",
        {"toolsets": ["terminal", "file"]},
    )
    assert result == "has terminal"

    result2 = render_template(
        "{% if 'web' in toolsets %}has web{% endif %}",
        {"toolsets": ["terminal", "file"]},
    )
    assert result2 == ""
    print("  test_template_if_in: PASSED")


def test_template_if_and_or():
    """逻辑 and/or"""
    from src.skill.template_engine import render_template

    result = render_template(
        "{% if a and b %}both{% endif %}",
        {"a": True, "b": True},
    )
    assert result == "both"

    result2 = render_template(
        "{% if a or b %}either{% endif %}",
        {"a": False, "b": True},
    )
    assert result2 == "either"
    print("  test_template_if_and_or: PASSED")


def test_template_for():
    """循环"""
    from src.skill.template_engine import render_template

    result = render_template(
        "{% for item in items %}{{item}} {% endfor %}",
        {"items": ["a", "b", "c"]},
    )
    assert result == "a b c "
    print("  test_template_for: PASSED")


def test_template_for_dict():
    """字典循环"""
    from src.skill.template_engine import render_template

    result = render_template(
        "{% for key in keys %}[{{key}}] {% endfor %}",
        {"keys": ["name", "version", "tags"]},
    )
    assert result == "[name] [version] [tags] "
    print("  test_template_for_dict: PASSED")


def test_template_include():
    """局部模板包含"""
    from src.skill.template_engine import render_template

    result = render_template(
        "Header: {% include 'header' %} Footer: {% include 'footer' %}",
        {"site": "Elution"},
        partials={
            "header": "<!-- {{site}} Header -->",
            "footer": "<!-- {{site}} Footer -->",
        },
    )
    assert "Elution Header" in result
    assert "Elution Footer" in result
    print("  test_template_include: PASSED")


def test_template_raw():
    """raw 块 (跳过解析)"""
    from src.skill.template_engine import render_template

    result = render_template(
        "{% raw %}{{not_a_var}}{% endraw %}",
        {},
    )
    assert result == "{{not_a_var}}"
    print("  test_template_raw: PASSED")


def test_template_comment():
    """注释被移除"""
    from src.skill.template_engine import render_template

    result = render_template(
        "Hello {# this is a comment #} World",
        {},
    )
    assert result == "Hello  World"
    assert "comment" not in result
    print("  test_template_comment: PASSED")


def test_template_complex():
    """复杂模板组合"""
    from src.skill.template_engine import render_template

    template = """
# {{title}}
{% if description %}{{description}}{% endif %}

{% if items %}
## Items
{% for item in items %}- {{item}}
{% endfor %}{% endif %}

{% if enabled %}Status: Active{% else %}Status: Inactive{% endif %}
"""

    result = render_template(
        template,
        {
            "title": "My Skill",
            "description": "A great skill.",
            "items": ["step1", "step2", "step3"],
            "enabled": True,
        },
    )

    assert "My Skill" in result
    assert "A great skill" in result
    assert "- step1" in result
    assert "Status: Active" in result
    assert "Inactive" not in result
    print("  test_template_complex: PASSED")


def test_template_string_literal():
    """字符串字面量"""
    from src.skill.template_engine import render_template

    result = render_template(
        "{% if status == 'complete' %}Done{% endif %}",
        {"status": "complete"},
    )
    assert result == "Done"
    print("  test_template_string_literal: PASSED")


# ========================================================================
# 主测试运行器
# ========================================================================


def run_all_tests():
    print("\n" + "=" * 60)
    print("技能系统测试矩阵")
    print("=" * 60)

    tests = [
        # parser
        ("parser: frontmatter 基本", test_parse_frontmatter_basic),
        ("parser: frontmatter 空", test_parse_frontmatter_empty),
        ("parser: 平台匹配", test_skill_matches_platform),
        ("parser: 环境匹配", test_skill_matches_environment),
        ("parser: 描述提取", test_extract_skill_description),
        ("parser: 触发条件", test_extract_trigger_conditions),
        ("parser: 路径发现", test_is_discoverable),
        # SkillFile
        ("SkillFile: 加载", test_skill_file_load),
        # SkillIndex
        ("SkillIndex: 扫描", test_skill_index_scan),
        ("SkillIndex: 禁用过滤", test_skill_index_disabled),
        ("SkillIndex: 按名称查找", test_skill_index_get_by_name),
        ("SkillIndex: 分类分组", test_skill_index_categories),
        ("SkillIndex: 缓存", test_skill_index_cache),
        # SkillTool
        ("SkillTool: view 基本", test_skill_view),
        ("SkillTool: view 未找到", test_skill_view_not_found),
        ("SkillTool: view 支持文件", test_skill_view_linked_file),
        ("SkillTool: create", test_skill_manage_create),
        ("SkillTool: create 带分类", test_skill_manage_create_with_category),
        ("SkillTool: patch", test_skill_manage_patch),
        ("SkillTool: edit", test_skill_manage_edit),
        ("SkillTool: delete", test_skill_manage_delete),
        ("SkillTool: write_file", test_skill_manage_write_support_file),
        ("SkillTool: remove_file", test_skill_manage_remove_file),
        ("SkillTool: list", test_skill_list),
        ("SkillTool: available prompt", test_available_skills_prompt),
        # Template Engine
        ("Template: 简单变量", test_template_simple_variable),
        ("Template: 嵌套属性", test_template_nested_attribute),
        ("Template: 默认值", test_template_default_value),
        ("Template: if", test_template_if),
        ("Template: if 比较", test_template_if_comparison),
        ("Template: if in", test_template_if_in),
        ("Template: if and/or", test_template_if_and_or),
        ("Template: for", test_template_for),
        ("Template: for dict", test_template_for_dict),
        ("Template: include", test_template_include),
        ("Template: raw", test_template_raw),
        ("Template: comment", test_template_comment),
        ("Template: complex", test_template_complex),
        ("Template: string literal", test_template_string_literal),
    ]

    passed = 0
    failed = 0

    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  {name}: FAILED — {e}")
            failed += 1

    print("\n" + "=" * 60)
    total = passed + failed
    print(f"结果: {passed}/{total} 通过")
    if failed:
        print(f"失败: {failed}")
    print("=" * 60)
    return failed == 0


if __name__ == "__main__":
    ok = run_all_tests()
    sys.exit(0 if ok else 1)
