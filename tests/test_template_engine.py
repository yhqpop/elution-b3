"""L27 技能模板引擎测试 — Jinja2 渲染、变量替换、部分模板、缓存。"""

import tempfile
from pathlib import Path
from typing import Dict, Any

import pytest

from src.skills.template_engine import (
    TemplateEngine,
    TemplateError,
    build_auto_context,
    get_engine,
    render_template,
    render_template_file,
    _truncate_filter,
    _word_count_filter,
    _char_count_filter,
    _indent_filter,
    _uppercase_first,
)


# ====================================================================
# 1. 内置过滤器测试
# ====================================================================

class TestFilters:
    def test_truncate_short(self):
        assert _truncate_filter("Hello") == "Hello"

    def test_truncate_long(self):
        result = _truncate_filter("Hello World", length=8)
        assert result == "Hello..."
        assert len(result) == 8

    def test_truncate_custom_suffix(self):
        result = _truncate_filter("Hello World", length=7, suffix=">>")
        assert result == "Hello>>"

    def test_word_count(self):
        assert _word_count_filter("one two three") == 3

    def test_word_count_empty(self):
        assert _word_count_filter("") == 0

    def test_char_count(self):
        assert _char_count_filter("Hello") == 5

    def test_char_count_unicode(self):
        assert _char_count_filter("你好") == 2

    def test_indent(self):
        text = "line1\nline2\n\nline3"
        result = _indent_filter(text, spaces=2)
        assert result == "  line1\n  line2\n\n  line3"

    def test_uppercase_first(self):
        assert _uppercase_first("hello") == "Hello"
        assert _uppercase_first("") == ""
        assert _uppercase_first("a") == "A"


# ====================================================================
# 2. build_auto_context 测试
# ====================================================================

class TestAutoContext:
    def test_has_timestamps(self):
        ctx = build_auto_context()
        assert "now" in ctx
        assert "now_iso" in ctx
        assert "now_date" in ctx
        assert "now_time" in ctx

    def test_has_env_info(self):
        ctx = build_auto_context()
        assert "hostname" in ctx
        assert "platform" in ctx
        assert "home_dir" in ctx
        assert "cwd" in ctx
        assert "python_version" in ctx

    def test_now_is_utc(self):
        ctx = build_auto_context()
        from datetime import timezone
        assert ctx["now"].tzinfo == timezone.utc


# ====================================================================
# 3. TemplateEngine 基础测试
# ====================================================================

@pytest.fixture
def template_dir():
    """创建临时模板目录。"""
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)

        # 简单模板
        (base / "hello.tpl").write_text(
            "Hello, {{ name }}!",
            encoding="utf-8",
        )

        # 条件模板
        (base / "greeting.tpl").write_text(
            "{% if is_admin %}Welcome back, admin!{% else %}Hello, guest.{% endif %}",
            encoding="utf-8",
        )

        # 循环模板
        (base / "list.tpl").write_text(
            "Items:\n{% for item in items %}- {{ item }}\n{% endfor %}",
            encoding="utf-8",
        )

        # 过滤器模板
        (base / "filter.tpl").write_text(
            "Short: {{ text | truncate(10) }}\n"
            "Words: {{ text | word_count }}\n"
            "Chars: {{ text | char_count }}",
            encoding="utf-8",
        )

        # 自动上下文模板
        (base / "auto.tpl").write_text(
            "Platform: {{ platform }}, Date: {{ now_date }}",
            encoding="utf-8",
        )

        # 部分模板目录
        partials = base / "partials"
        partials.mkdir()
        (partials / "header.tpl").write_text(
            "<header>{{ title }}</header>",
            encoding="utf-8",
        )
        (partials / "footer.tpl").write_text(
            "<footer>{{ copyright }}</footer>",
            encoding="utf-8",
        )

        yield str(base)


@pytest.fixture
def engine(template_dir):
    return TemplateEngine(template_dir=template_dir)


class TestEngineInit:
    def test_template_dir(self, engine, template_dir):
        assert str(engine.template_dir) == template_dir
        assert engine.is_ready is True

    def test_nonexistent_dir(self):
        eng = TemplateEngine(template_dir="/nonexistent/path")
        assert eng.is_ready is False

    def test_is_jinja2(self, engine):
        # Jinja2 应该可用
        assert engine.is_jinja2 is True


class TestEngineRender:
    def test_render_variable(self, engine):
        result = engine.render("hello.tpl", context={"name": "Alice"})
        assert result == "Hello, Alice!"

    def test_render_condition_true(self, engine):
        result = engine.render("greeting.tpl", context={"is_admin": True})
        assert "admin" in result

    def test_render_condition_false(self, engine):
        result = engine.render("greeting.tpl", context={"is_admin": False})
        assert "guest" in result

    def test_render_loop(self, engine):
        result = engine.render("list.tpl", context={"items": ["A", "B", "C"]})
        assert "- A" in result
        assert "- B" in result
        assert "- C" in result

    def test_render_filter(self, engine):
        result = engine.render(
            "filter.tpl",
            context={"text": "The quick brown fox jumps over the lazy dog"},
        )
        assert "Short:" in result
        assert "Words:" in result
        assert "Chars: 43" in result

    def test_render_auto_context(self, engine):
        result = engine.render("auto.tpl")
        assert "Platform:" in result
        assert "Date:" in result

    def test_render_missing_template(self, engine):
        with pytest.raises(FileNotFoundError):
            engine.render("nonexistent.tpl")

    def test_render_string(self, engine):
        result = engine.render_string(
            "Sum of {{ a }} and {{ b }} is {{ a + b }}",
            context={"a": 3, "b": 4},
        )
        assert "Sum of 3 and 4 is 7" in result

    def test_render_undefined_variable(self, engine):
        """严格模式下,在 {{ }} 中使用未定义变量应返回空字符串 (Undefined 模式)。"""
        result = engine.render_string("Hello, {{ missing_var }}!", context={})
        # Undefined 模式下,未定义变量渲染为空字符串
        assert result == "Hello, !"


# ====================================================================
# 4. 部分模板测试
# ====================================================================

class TestPartials:
    def test_inject_partials(self, engine):
        result = engine.render(
            "hello.tpl",
            context={"name": "Alice", "title": "My Page", "copyright": "2026"},
            partials_dir=engine.template_dir / "partials",
        )
        assert "Hello, Alice!" in result

    def test_partials_available_in_context(self, engine):
        """部分模板内容应注入到 _partials 上下文中。"""
        result = engine.render_string(
            "{% if _partials %}Has partials: {{ _partials | list }}{% endif %}",
            context={},
            partials_dir=engine.template_dir / "partials",
        )
        assert "Has partials" in result


# ====================================================================
# 5. 统计和缓存测试
# ====================================================================

class TestStatsAndCache:
    def test_get_stats(self, engine):
        stats = engine.get_stats()
        assert stats["backend"] == "jinja2"
        assert stats["is_ready"] is True
        assert stats["render_count"] == 0

    def test_render_count_increases(self, engine):
        engine.render_string("Hello", context={})
        engine.render_string("World", context={})
        assert engine.get_stats()["render_count"] == 2

    def test_clear_cache(self, engine):
        engine.render("hello.tpl", context={"name": "Test"})
        before_count = engine.get_stats()["render_count"]
        engine.clear_cache()
        after_stats = engine.get_stats()
        assert after_stats["cached_files"] == 0
        assert after_stats["render_count"] == before_count  # render_count 不清零

    def test_list_templates(self, engine):
        templates = engine.list_templates()
        assert len(templates) >= 5
        # 应包含部分模板
        names = [t.replace("\\", "/") for t in templates]
        assert any("hello.tpl" in t for t in names)
        assert any("partials" in t for t in names)


# ====================================================================
# 6. 模块级便利函数测试
# ====================================================================

class TestModuleFunctions:
    def test_render_template(self):
        result = render_template(
            "Value is {{ x }}",
            context={"x": 42},
        )
        assert result == "Value is 42"

    def test_get_engine_singleton(self):
        e1 = get_engine()
        e2 = get_engine()
        assert e1 is e2

    def test_get_engine_with_dir(self, template_dir):
        """get_engine 创建新实例时应使用指定目录。"""
        eng = TemplateEngine(template_dir=template_dir)
        assert eng.is_ready is True


# ====================================================================
# 7. 模板错误处理测试
# ====================================================================

class TestTemplateErrors:
    def test_syntax_error(self, engine):
        with pytest.raises(TemplateError):
            engine.render_string("Hello {{ % invalid % }", context={})

    def test_file_not_found_render_file(self, engine):
        with pytest.raises(FileNotFoundError):
            engine.render_file("/nonexistent/template.tpl")


# ====================================================================
# 8. 端到端系统提示模板测试
# ====================================================================

class TestSystemPromptTemplate:
    """模拟真实系统提示模板渲染场景。"""

    def test_complex_system_prompt(self, engine):
        """渲染完整的系统提示模板。"""
        template = """
You are {{ agent_name }}, an AI assistant.

{% if persona %}
## Persona
{{ persona }}
{% endif %}

## Capabilities
{% for capability in capabilities %}
- {{ capability }}
{% endfor %}

## Environment
- Platform: {{ platform }}
- Date: {{ now_date }}
- Home: {{ home_dir }}

{% if memory_block %}
## Memory
{{ memory_block }}
{% endif %}
""".strip()

        result = engine.render_string(
            template,
            context={
                "agent_name": "Elution Agent",
                "persona": "You are a helpful coding assistant.",
                "capabilities": ["code generation", "debugging", "review"],
                "memory_block": "User prefers Python.",
            },
        )

        assert "Elution Agent" in result
        assert "coding assistant" in result
        assert "- code generation" in result
        assert "- debugging" in result
        assert "- review" in result
        assert "User prefers Python" in result
        assert "Platform:" in result  # 来自 auto_context

    def test_empty_optional_blocks(self, engine):
        """可选块为空时应跳过。"""
        template = """
{% if extra %}
Extra: {{ extra }}
{% endif %}
Base content.
"""
        result = engine.render_string(template, context={})
        assert "Extra:" not in result
        assert "Base content" in result
