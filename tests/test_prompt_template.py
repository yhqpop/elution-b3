"""Elution Prompt Template 集成测试套件。

测试矩阵:
  1. TemplateEngine 基础: 变量替换、条件、循环、注释
  2. render_template_file: 文件渲染
  3. PromptBuilder 集成: build / build_from_template / build_from_string
"""

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.skill.template_engine import render_template, render_template_file


# =============================================================================
# 测试 1-6: 变量替换
# =============================================================================

def test_simple_var():
    """测试简单变量替换。"""
    result = render_template("Hello, {{name}}!", {"name": "Elution"})
    assert result == "Hello, Elution!"


def test_multiple_vars():
    """测试多个变量替换。"""
    tpl = "{{a}} + {{b}} = {{c}}"
    result = render_template(tpl, {"a": "1", "b": "2", "c": "3"})
    assert result == "1 + 2 = 3"


def test_missing_var():
    """测试缺失变量被替换为空字符串。"""
    result = render_template("Hello, {{name}}!", {})
    assert result == "Hello, !"


def test_var_with_pipe():
    """测试管道语法 — 变量存在时正常替换。"""
    tpl = "Hello, {{name|default:World}}!"
    result = render_template(tpl, {"name": "Elution"})
    assert result == "Hello, Elution!"


def test_var_missing_with_pipe():
    """测试管道语法不支持 — 缺失变量仍为空。"""
    tpl = "Hello, {{name|default:World}}!"
    result = render_template(tpl, {})
    assert result == "Hello, !"


def test_nested_var():
    """测试嵌套路径变量 (dict)。"""
    tpl = "{{config.model}}"
    result = render_template(tpl, {"config": {"model": "gpt-4"}})
    assert result == "gpt-4"


# =============================================================================
# 测试 7-9: 条件块
# =============================================================================

def test_if_true():
    """测试条件为真时渲染。"""
    tpl = "{% if show %}visible{% endif %}"
    result = render_template(tpl, {"show": True})
    assert result == "visible"


def test_if_false():
    """测试条件为假时跳过。"""
    tpl = "{% if show %}visible{% endif %}"
    result = render_template(tpl, {"show": False})
    assert result == ""


def test_if_else():
    """测试 if/else 分支。"""
    tpl = "{% if has_memory %}有记忆{% else %}无记忆{% endif %}"
    assert render_template(tpl, {"has_memory": True}) == "有记忆"
    assert render_template(tpl, {"has_memory": False}) == "无记忆"


# =============================================================================
# 测试 10-12: 循环块
# =============================================================================

def test_for_loop():
    """测试 for 循环。"""
    tpl = "{% for item in items %}{{item}} {% endfor %}"
    result = render_template(tpl, {"items": ["A", "B", "C"]})
    assert result.strip() == "A B C"


def test_for_loop_items():
    """测试 for 循环基本内容。"""
    tpl = "{% for item in items %}[{{item}}]{% endfor %}"
    result = render_template(tpl, {"items": ["X", "Y"]})
    assert "[X]" in result
    assert "[Y]" in result


def test_for_empty():
    """测试空列表循环。"""
    tpl = "{% for item in items %}{{item}}{% endfor %}"
    result = render_template(tpl, {"items": []})
    assert result == ""


# =============================================================================
# 测试 13-14: 注释
# =============================================================================

def test_comment_removed():
    """测试模板注释被移除。"""
    tpl = "before{# this is a comment #}after"
    result = render_template(tpl, {})
    assert result.strip() == "beforeafter"
    assert "# " not in result


def test_multiline_comment():
    """测试多行注释被移除。"""
    tpl = "line1\n{# comment\nstill comment #}\nline3"
    result = render_template(tpl, {})
    assert "comment" not in result
    assert "line1" in result
    assert "line3" in result


# =============================================================================
# 测试 15-18: render_template_file (需要 Path 对象)
# =============================================================================

def test_render_file():
    """测试从文件渲染模板。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tpl = Path(tmpdir) / "test.tpl"
        tpl.write_text("系统提示: {{model}} | 平台: {{platform}}")

        result = render_template_file(
            tpl,
            {"model": "gpt-4", "platform": "cli"},
        )
        assert "gpt-4" in result
        assert "cli" in result


def test_render_file_not_found():
    """测试文件不存在时抛出异常。"""
    try:
        render_template_file(Path("/nonexistent/path.tpl"), {})
        assert False, "应该抛出 FileNotFoundError"
    except FileNotFoundError:
        pass


def test_render_file_complex():
    """测试复杂模板文件渲染。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tpl = Path(tmpdir) / "complex.tpl"
        tpl.write_text(
            "=== 系统提示 ===\n"
            "模型: {{model}}\n"
            "{% if memory_block %}记忆:\n{{memory_block}}\n{% endif %}"
            "{% for tool in tools_list %}工具: {{tool}}\n{% endfor %}"
            "时间: {{timestamp}}"
        )

        result = render_template_file(tpl, {
            "model": "gpt-4",
            "memory_block": "用户偏好: 中文",
            "tools_list": ["search", "file", "terminal"],
            "timestamp": "2026-06-25",
        })

        assert "gpt-4" in result
        assert "用户偏好: 中文" in result
        assert "工具: search" in result
        assert "工具: file" in result
        assert "工具: terminal" in result
        assert "2026-06-25" in result


def test_render_file_condition_empty():
    """测试条件块为空字符串时不渲染。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tpl = Path(tmpdir) / "cond.tpl"
        tpl.write_text("开始{% if section %}\n[{{section}}]\n{% endif %}结束")

        result = render_template_file(tpl, {"section": ""})
        assert "[ ]" not in result
        assert "开始" in result
        assert "结束" in result


# =============================================================================
# 测试 19-20: include (需要 partials_dir)
# =============================================================================

def test_include():
    """测试 include 局部模板（key 是文件名不带扩展名）。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        partials = Path(tmpdir) / "partials"
        partials.mkdir()
        partial = partials / "header.tpl"
        partial.write_text("<header>{{title}}</header>")

        main = Path(tmpdir) / "main.tpl"
        main.write_text("{% include 'header' %}<body>content</body>")

        result = render_template_file(main, {"title": "Test"}, partials_dir=partials)
        assert "<header>Test</header>" in result
        assert "<body>content</body>" in result


def test_include_missing():
    """测试 include 不存在的文件不崩溃。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        main = Path(tmpdir) / "main.tpl"
        main.write_text("{% include 'missing.tpl' %}fallback")

        result = render_template_file(main, {}, partials_dir=Path(tmpdir))
        assert "fallback" in result


# =============================================================================
# 测试 21-25: PromptBuilder 集成
# =============================================================================

def test_prompt_builder_build():
    """测试 PromptBuilder.build() 向后兼容 (无模板)。"""
    from src.prompt.prompt_builder import PromptBuilder

    pb = PromptBuilder()
    result = pb.build()
    assert isinstance(result, str)
    assert len(result) > 0


def test_prompt_builder_build_parts():
    """测试 PromptBuilder.build_parts() 三态分离。"""
    from src.prompt.prompt_builder import PromptBuilder

    pb = PromptBuilder()
    parts = pb.build_parts()
    assert "stable" in parts
    assert "context" in parts
    assert "volatile" in parts


def test_prompt_builder_build_from_string():
    """测试 PromptBuilder.build_from_string()。"""
    from src.prompt.prompt_builder import PromptBuilder

    pb = PromptBuilder()
    result = pb.build_from_string("模型: {{model}}", {"model": "test-model"})
    assert "test-model" in result


def test_prompt_builder_invalidate_cache():
    """测试 PromptBuilder 缓存失效。"""
    from src.prompt.prompt_builder import PromptBuilder

    pb = PromptBuilder()
    result1 = pb.build()
    pb.invalidate_cache()
    result2 = pb.build()
    assert result1 == result2  # 内容相同但重新构建


def test_prompt_builder_context_length():
    """测试 PromptBuilder context_length 参数。"""
    from src.prompt.prompt_builder import PromptBuilder

    pb = PromptBuilder(context_length=4096)
    assert pb.context_length == 4096
    result = pb.build()
    assert isinstance(result, str)


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
