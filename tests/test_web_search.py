"""Web Search Tool Test Suite (legacy) — 网络搜索与网页提取测试.

兼容旧版函数式 API,测试向后兼容性.
"""

import json
import sys

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.tools.web_search import (
    web_search_tool,
    web_search_tool_async,
)
from src.tools.web_fetch import (
    web_extract_tool,
    WebFetchTool,
)


def run_test(name, func):
    try:
        func()
        print(f"  ✓ {name}")
    except AssertionError as e:
        print(f"  ✗ {name}: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"  ✗ {name}: {type(e).__name__}: {e}")
        sys.exit(1)


# ============================================================================
# Test 1: web_search_tool 基本调用 (网络测试,可能失败)
# ============================================================================

def test_web_search_basic():
    result = web_search_tool({"query": "Python programming", "limit": 3})
    if isinstance(result, str):
        result = json.loads(result)
    # 可能成功或失败(取决于网络),主要检查不崩溃
    assert isinstance(result, dict), "Should return dict"
    print(f"  web_search returned: {type(result).__name__} with keys {list(result.keys())}")


# ============================================================================
# Test 2: web_search_tool 空查询错误
# ============================================================================

def test_web_search_empty_query():
    result = web_search_tool({"query": ""})
    assert isinstance(result, dict)
    assert "error" in result or "required" in json.dumps(result).lower()


# ============================================================================
# Test 3: web_extract_tool 空 URL 错误
# ============================================================================

def test_web_extract_empty_urls():
    result = web_extract_tool({"urls": []})
    assert isinstance(result, dict)
    assert "error" in result or "required" in json.dumps(result).lower()


# ============================================================================
# Test 4-14: HTML → 纯文本 提取测试 (使用 WebFetchTool)
# ============================================================================

def _extract(html_input):
    """辅助: 使用 BS4 提取纯文本."""
    tool = WebFetchTool()
    _, text = tool._extract_text_bs4(html_input, 50000)
    return text


def test_html_h1_extraction():
    html_input = "<h1>Main Title</h1><p>Paragraph</p>"
    text = _extract(html_input)
    assert "Main Title" in text
    assert "Paragraph" in text


def test_html_h2_extraction():
    html_input = "<h1>Chapter</h1><h2>Section</h2><h3>Subsection</h3>"
    text = _extract(html_input)
    assert "Chapter" in text
    assert "Section" in text
    assert "Subsection" in text


def test_html_link_extraction():
    html_input = '<a href="https://example.com">Click here</a>'
    text = _extract(html_input)
    assert "Click here" in text


def test_html_bold_italic_extraction():
    html_input = "<strong>bold</strong> and <em>italic</em>"
    text = _extract(html_input)
    assert "bold" in text
    assert "italic" in text


def test_html_list_extraction():
    html_input = "<ul><li>Item 1</li><li>Item 2</li><li>Item 3</li></ul>"
    text = _extract(html_input)
    assert "Item 1" in text
    assert "Item 2" in text
    assert "Item 3" in text


def test_html_code_extraction():
    html_input = "<pre><code>def foo():\n    pass</code></pre>"
    text = _extract(html_input)
    assert "def foo():" in text


def test_html_inline_code():
    html_input = "Use the <code>print()</code> function"
    text = _extract(html_input)
    assert "print()" in text


# ============================================================================
# Test 11: _extract_title 从 <title> 标签
# ============================================================================

def test_extract_title_tag():
    html_input = "<html><head><title>My Page Title</title></head></html>"
    tool = WebFetchTool()
    title, _ = tool._extract_text_bs4(html_input, 10000)
    assert title == "My Page Title"


# ============================================================================
# Test 12: _extract_title 从 og:title meta
# ============================================================================

def test_extract_og_title():
    html_input = (
        '<html><head>'
        '<meta property="og:title" content="OG Title Here">'
        "</head></html>"
    )
    tool = WebFetchTool()
    title, _ = tool._extract_text_bs4(html_input, 10000)
    assert title == "OG Title Here"


# ============================================================================
# Test 13: script/style 移除
# ============================================================================

def test_script_style_removed():
    html_input = (
        "<script>alert('xss')</script>"
        "<style>body { color: red; }</style>"
        "<p>Visible text</p>"
    )
    text = _extract(html_input)
    assert "alert" not in text
    assert "Visible text" in text


# ============================================================================
# Test 14: HTML 实体解码
# ============================================================================

def test_html_entities():
    html_input = "<p>&lt;div&gt; &amp; &quot;quotes&quot;</p>"
    text = _extract(html_input)
    assert "<div>" in text or "&lt;div&gt;" in text


# ============================================================================
# Test 15: 注册到 registry
# ============================================================================

def test_registry_web_tools():
    from src.tools.registry import ToolRegistry

    registry = ToolRegistry(auto_load=True)
    entry = registry.get_entry("web_search")
    assert entry is not None, "web_search should be registered"
    assert entry.toolset == "web"

    entry2 = registry.get_entry("web_extract")
    assert entry2 is not None, "web_extract should be registered"
    assert entry2.toolset == "web"


# ============================================================================
# Test 16: web_extract 字符串 URL (不是列表)
# ============================================================================

def test_web_extract_string_url():
    # 不真正发起网络请求,只测试参数处理逻辑
    result = web_extract_tool({"urls": "https://example.com"})
    if isinstance(result, str):
        result = json.loads(result)
    # 应该返回成功 (即使网络超时/失败)
    assert isinstance(result, dict)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("=== Web Search Tool Tests (Legacy) ===\n")

    tests = [
        ("web_search basic", test_web_search_basic),
        ("web_search empty query", test_web_search_empty_query),
        ("web_extract empty urls", test_web_extract_empty_urls),
        ("HTML h1 extraction", test_html_h1_extraction),
        ("HTML h2 extraction", test_html_h2_extraction),
        ("HTML link extraction", test_html_link_extraction),
        ("HTML bold/italic extraction", test_html_bold_italic_extraction),
        ("HTML list extraction", test_html_list_extraction),
        ("HTML code extraction", test_html_code_extraction),
        ("HTML inline code", test_html_inline_code),
        ("extract title tag", test_extract_title_tag),
        ("extract og:title", test_extract_og_title),
        ("script/style removed", test_script_style_removed),
        ("HTML entities", test_html_entities),
        ("registry web tools", test_registry_web_tools),
        ("web_extract string url", test_web_extract_string_url),
    ]

    passed = 0
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ✓ {name}")
            passed += 1
        except AssertionError as e:
            print(f"  ✗ {name}: {e}")
            failed += 1
        except Exception as e:
            print(f"  ✗ {name}: {type(e).__name__}: {e}")
            failed += 1

    print(f"\n{'=' * 40}")
    print(f"Results: {passed}/{passed + failed} passed")
    if failed:
        print(f"FAILED: {failed} test(s)")
        sys.exit(1)
    else:
        print("ALL TESTS PASSED ✓")
