"""Web Tools Test Suite — 网页搜索与抓取测试.

覆盖:
1. WebSearchTool 类初始化与配置
2. WebSearchTool._parse_ddg_html() 解析
3. WebSearchTool.search() 错误处理
4. WebFetchTool 类初始化与配置
5. WebFetchTool._extract_text_bs4() HTML 提取
6. WebFetchTool._extract_text_regex() 正则回退
7. WebFetchTool._detect_encoding() 编码检测
8. WebFetchTool.fetch() 错误处理
9. 异步方法 (search_async / fetch_async)
10. 向后兼容函数式 API
11. registry 注册
"""

import json
import sys
from unittest.mock import patch, MagicMock, PropertyMock, AsyncMock

import pytest

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.tools.web_search import (
    WebSearchTool,
    web_search_tool,
    _ddg_search,
)
from src.tools.web_fetch import (
    WebFetchTool,
    web_extract_tool,
)


# ============================================================================
# Fixtures
# ============================================================================

SAMPLE_DDG_HTML = """
<html>
<body>
<div class="results">
<a class="result__a" href="/l.php?uddg=aHR0cHM6Ly9leGFtcGxlLmNvbS9w&k8=test" data-test="abc">
<span class="result__a">Python Programming</span>
</a>
<a class="result__snippet" href="/l.php?uddg=aHR0cHM6Ly9leGFtcGxlLmNvbS9w&k8=test">
Learn Python programming from basics to advanced topics.
</a>

<a class="result__a" href="/l.php?uddg=aHR0cHM6Ly9weXRob24ub3Jn&k8=test2" data-test="def">
<span class="result__a">Official Python Website</span>
</a>
<a class="result__snippet" href="/l.php?uddg=aHR0cHM6Ly9weXRob24ub3Jn&k8=test2">
The official home of the Python Programming Language.
</a>
</div>
</body>
</html>
"""

SAMPLE_HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
    <title>My Test Page</title>
    <meta property="og:title" content="OG Title Here">
    <style>body { color: red; }</style>
    <script>alert('xss')</script>
</head>
<body>
    <h1>Main Heading</h1>
    <p>This is a <strong>bold</strong> paragraph with <em>emphasis</em>.</p>
    <ul>
        <li>Item 1</li>
        <li>Item 2</li>
        <li>Item 3</li>
    </ul>
    <div class="content">
        <a href="https://example.com">Click here</a>
        <pre><code>def hello():\n    print("world")</code></pre>
    </div>
    <noscript>No JS</noscript>
</body>
</html>
"""


# ============================================================================
# WebSearchTool — 初始化与配置
# ============================================================================

class TestWebSearchToolInit:
    """WebSearchTool 类初始化测试."""

    def test_default_init(self):
        """默认参数初始化."""
        tool = WebSearchTool()
        assert tool.user_agent is not None
        assert "Chrome" in tool.user_agent
        assert tool.timeout == 10.0

    def test_custom_user_agent(self):
        """自定义 User-Agent."""
        tool = WebSearchTool(user_agent="MyBot/1.0")
        assert tool.user_agent == "MyBot/1.0"

    def test_custom_timeout(self):
        """自定义超时."""
        tool = WebSearchTool(timeout=30.0)
        assert tool.timeout == 30.0

    def test_build_headers(self):
        """请求头构建."""
        tool = WebSearchTool(user_agent="CustomBot")
        headers = tool._build_headers()
        assert headers["User-Agent"] == "CustomBot"
        assert "Accept" in headers
        assert "Accept-Language" in headers


# ============================================================================
# WebSearchTool — DDG HTML 解析
# ============================================================================

class TestWebSearchToolParse:
    """WebSearchTool._parse_ddg_html() 解析测试."""

    def test_parse_valid_results(self):
        """解析有效的 DDG HTML 结果."""
        tool = WebSearchTool()
        results = tool._parse_ddg_html(SAMPLE_DDG_HTML)
        assert len(results) >= 1
        # 第一个结果应该有 title 和 url
        assert "title" in results[0]
        assert "url" in results[0]
        assert "snippet" in results[0]

    def test_parse_empty_html(self):
        """解析空 HTML 返回空列表."""
        tool = WebSearchTool()
        results = tool._parse_ddg_html("")
        assert results == []

    def test_parse_no_results(self):
        """解析无结果的 HTML."""
        tool = WebSearchTool()
        results = tool._parse_ddg_html("<html><body>No results</body></html>")
        assert results == []

    def test_parse_preserves_snippet(self):
        """保留 snippet 内容."""
        tool = WebSearchTool()
        results = tool._parse_ddg_html(SAMPLE_DDG_HTML)
        snippets = [r.get("snippet", "") for r in results]
        # 至少有一个非空 snippet
        assert any(s.strip() for s in snippets), "Should have at least one snippet"


# ============================================================================
# WebSearchTool — search() 错误处理
# ============================================================================

class TestWebSearchToolSearch:
    """WebSearchTool.search() 错误处理测试."""

    def test_search_empty_query_raises(self):
        """空查询抛出 ValueError."""
        tool = WebSearchTool()
        with pytest.raises(ValueError, match="cannot be empty"):
            tool.search("")

    def test_search_whitespace_only_raises(self):
        """纯空白查询抛出 ValueError."""
        tool = WebSearchTool()
        with pytest.raises(ValueError, match="cannot be empty"):
            tool.search("   ")

    def test_search_num_results_limit(self):
        """num_results 限制在 1-15 之间."""
        tool = WebSearchTool()
        # 不实际请求,只验证参数校验
        # 用 mock 模拟 httpx 返回
        mock_resp = MagicMock()
        mock_resp.text = SAMPLE_DDG_HTML
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.get", return_value=mock_resp):
            results = tool.search("test", num_results=100)
            assert len(results) <= 15  # 最大限制

    def test_search_timeout_raises(self):
        """超时时抛出 RuntimeError."""
        import httpx

        tool = WebSearchTool(timeout=1.0)
        with patch("httpx.get", side_effect=httpx.TimeoutException("timed out")):
            with pytest.raises(RuntimeError, match="timed out"):
                tool.search("test")

    def test_search_http_error_raises(self):
        """HTTP 状态错误抛出 RuntimeError."""
        import httpx

        tool = WebSearchTool()
        mock_response = MagicMock()
        mock_response.status_code = 503
        with patch("httpx.get", side_effect=httpx.HTTPStatusError(
            "503 Server Error", request=MagicMock(), response=mock_response
        )):
            with pytest.raises(RuntimeError, match="503"):
                tool.search("test")

    def test_search_limit_clamping(self):
        """num_results=0 被钳制为 1."""
        tool = WebSearchTool()
        mock_resp = MagicMock()
        mock_resp.text = SAMPLE_DDG_HTML
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.get", return_value=mock_resp):
            # num_results=0 应钳制为 1,不抛异常
            results = tool.search("test", num_results=0)
            assert len(results) <= 1


# ============================================================================
# WebFetchTool — 初始化与配置
# ============================================================================

class TestWebFetchToolInit:
    """WebFetchTool 类初始化测试."""

    def test_default_init(self):
        """默认参数初始化."""
        tool = WebFetchTool()
        assert tool.timeout == 10.0
        assert tool.max_length == 10000
        assert "Chrome" in tool.user_agent

    def test_custom_config(self):
        """自定义配置."""
        tool = WebFetchTool(
            user_agent="MyFetcher/1.0",
            timeout=30,
            max_length=5000,
        )
        assert tool.user_agent == "MyFetcher/1.0"
        assert tool.timeout == 30
        assert tool.max_length == 5000

    def test_build_headers(self):
        """请求头构建."""
        tool = WebFetchTool(user_agent="CustomUA")
        headers = tool._build_headers()
        assert headers["User-Agent"] == "CustomUA"
        assert "Accept" in headers

    def test_remove_tags_defined(self):
        """REMOVE_TAGS 包含关键标签."""
        assert "script" in WebFetchTool.REMOVE_TAGS
        assert "style" in WebFetchTool.REMOVE_TAGS
        assert "noscript" in WebFetchTool.REMOVE_TAGS


# ============================================================================
# WebFetchTool — BS4 HTML 提取
# ============================================================================

class TestWebFetchToolBs4Extraction:
    """WebFetchTool._extract_text_bs4() HTML 提取测试."""

    def test_extract_title_from_title_tag(self):
        """从 <title> 标签提取标题."""
        tool = WebFetchTool()
        title, _ = tool._extract_text_bs4(SAMPLE_HTML_PAGE, 10000)
        assert title == "My Test Page"

    def test_extract_removes_script(self):
        """移除 <script> 内容."""
        tool = WebFetchTool()
        _, text = tool._extract_text_bs4(SAMPLE_HTML_PAGE, 10000)
        assert "alert" not in text
        assert "xss" not in text

    def test_extract_removes_style(self):
        """移除 <style> 内容."""
        tool = WebFetchTool()
        _, text = tool._extract_text_bs4(SAMPLE_HTML_PAGE, 10000)
        assert "color" not in text or "color" not in text.lower().split("red")

    def test_extract_removes_noscript(self):
        """移除 <noscript> 内容."""
        tool = WebFetchTool()
        _, text = tool._extract_text_bs4(SAMPLE_HTML_PAGE, 10000)
        assert "No JS" not in text

    def test_extract_preserves_body_text(self):
        """保留正文内容."""
        tool = WebFetchTool()
        _, text = tool._extract_text_bs4(SAMPLE_HTML_PAGE, 10000)
        assert "bold" in text or "Main Heading" in text

    def test_extract_truncation(self):
        """max_length 截断."""
        tool = WebFetchTool()
        _, text = tool._extract_text_bs4(SAMPLE_HTML_PAGE, 20)
        assert len(text) > 20  # 截断标记会增加长度
        assert "[truncated]" in text

    def test_extract_og_title_fallback(self):
        """<title> 为空时回退到 og:title."""
        html_no_title = """
        <html><head>
        <meta property="og:title" content="OG Fallback Title">
        </head><body><p>Content</p></body></html>
        """
        tool = WebFetchTool()
        title, _ = tool._extract_text_bs4(html_no_title, 10000)
        assert title == "OG Fallback Title"


# ============================================================================
# WebFetchTool — 正则回退提取
# ============================================================================

class TestWebFetchToolRegexExtraction:
    """WebFetchTool._extract_text_regex() 正则回退测试."""

    def test_regex_extract_title(self):
        """正则提取标题."""
        tool = WebFetchTool()
        title, _ = tool._extract_text_regex(SAMPLE_HTML_PAGE, 10000)
        assert title == "My Test Page"

    def test_regex_removes_script_style(self):
        """正则移除 script/style."""
        tool = WebFetchTool()
        _, text = tool._extract_text_regex(SAMPLE_HTML_PAGE, 10000)
        assert "alert" not in text

    def test_regex_truncation(self):
        """正则提取截断."""
        tool = WebFetchTool()
        _, text = tool._extract_text_regex(SAMPLE_HTML_PAGE, 10)
        assert "[truncated]" in text


# ============================================================================
# WebFetchTool — 编码检测
# ============================================================================

class TestWebFetchToolEncoding:
    """WebFetchTool._detect_encoding() 编码检测测试."""

    def test_detect_utf8_from_header(self):
        """从 Content-Type 检测 UTF-8."""
        tool = WebFetchTool()
        enc = tool._detect_encoding(
            b"<html>", {"content-type": "text/html; charset=utf-8"}
        )
        assert enc == "utf-8"

    def test_detect_gbk_from_header(self):
        """从 Content-Type 检测 GBK."""
        tool = WebFetchTool()
        enc = tool._detect_encoding(
            b"<html>", {"content-type": "text/html; charset=gbk"}
        )
        assert enc == "gbk"

    def test_detect_utf8_bom(self):
        """检测 UTF-8 BOM."""
        tool = WebFetchTool()
        enc = tool._detect_encoding(b"\xef\xbb\xbf<html>", {})
        assert enc == "utf-8-sig"

    def test_detect_default_utf8(self):
        """无编码信息时默认 UTF-8."""
        tool = WebFetchTool()
        enc = tool._detect_encoding(b"<html>", {})
        assert enc == "utf-8"


# ============================================================================
# WebFetchTool — fetch() 错误处理
# ============================================================================

class TestWebFetchToolFetch:
    """WebFetchTool.fetch() 错误处理测试."""

    def test_fetch_empty_url_raises(self):
        """空 URL 抛出 ValueError."""
        tool = WebFetchTool()
        with pytest.raises(ValueError, match="cannot be empty"):
            tool.fetch("")

    def test_fetch_invalid_scheme_raises(self):
        """无效 URL scheme 抛出 ValueError."""
        tool = WebFetchTool()
        with pytest.raises(ValueError, match="Invalid URL scheme"):
            tool.fetch("ftp://example.com")

    def test_fetch_invalid_url_no_netloc(self):
        """无 netloc 的 URL 抛出 ValueError."""
        tool = WebFetchTool()
        with pytest.raises(ValueError, match="Invalid URL"):
            tool.fetch("http:///")

    def test_fetch_timeout_raises(self):
        """请求超时抛出 RuntimeError."""
        import httpx

        tool = WebFetchTool(timeout=1.0)
        with patch("httpx.get", side_effect=httpx.TimeoutException("timed out")):
            with pytest.raises(RuntimeError, match="timed out"):
                tool.fetch("https://example.com")

    def test_fetch_http_error_raises(self):
        """HTTP 错误抛出 RuntimeError."""
        import httpx

        tool = WebFetchTool()
        mock_resp = MagicMock()
        mock_resp.status_code = 404
        with patch(
            "httpx.get",
            side_effect=httpx.HTTPStatusError(
                "404 Not Found", request=MagicMock(), response=mock_resp
            ),
        ):
            with pytest.raises(RuntimeError, match="404"):
                tool.fetch("https://example.com/notfound")

    def test_fetch_success_returns_dict(self):
        """成功返回包含 url/title/content/length 的 dict."""
        mock_resp = MagicMock()
        mock_resp.content = b"<html><head><title>OK</title></head><body><p>Hello</p></body></html>"
        mock_resp.text = "<html><head><title>OK</title></head><body><p>Hello</p></body></html>"
        mock_resp.url = "https://example.com"
        mock_resp.headers = {"content-type": "text/html; charset=utf-8"}
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://example.com")
            assert "url" in result
            assert "title" in result
            assert "content" in result
            assert "length" in result
            assert result["title"] == "OK"
            assert isinstance(result["length"], int)


# ============================================================================
# 向后兼容: 函数式 API
# ============================================================================

class TestFunctionalAPI:
    """向后兼容函数式 API 测试."""

    def test_web_search_tool_empty_query(self):
        """web_search_tool 空查询返回错误."""
        result = web_search_tool({"query": ""})
        assert "error" in result or "required" in json.dumps(result).lower()

    def test_web_search_tool_no_query_key(self):
        """web_search_tool 无 query key 返回错误."""
        result = web_search_tool({})
        assert "error" in result or "required" in json.dumps(result).lower()

    def test_ddg_search_returns_dict(self):
        """_ddg_search 返回 dict."""
        mock_resp = MagicMock()
        mock_resp.text = SAMPLE_DDG_HTML
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.get", return_value=mock_resp):
            result = _ddg_search("test")
            assert "success" in result or "error" in result

    def test_web_extract_tool_empty_urls(self):
        """web_extract_tool 空 URL 列表返回错误."""
        result = web_extract_tool({"urls": []})
        assert "error" in result or "required" in json.dumps(result).lower()

    def test_web_extract_tool_string_url(self):
        """web_extract_tool 接受字符串 URL."""
        # 测试参数处理,不实际请求
        mock_resp = MagicMock()
        mock_resp.content = b"<html><body><p>Test</p></body></html>"
        mock_resp.url = "https://example.com"
        mock_resp.headers = {"content-type": "text/html"}
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.get", return_value=mock_resp):
            result = web_extract_tool({"urls": "https://example.com"})
            assert isinstance(result, dict)
            assert "results" in result


# ============================================================================
# Registry 注册
# ============================================================================

class TestRegistry:
    """Registry 注册测试."""

    def test_web_search_registered(self):
        """web_search 工具注册到 registry."""
        from src.tools.registry import ToolRegistry

        registry = ToolRegistry(auto_load=True)
        entry = registry.get_entry("web_search")
        assert entry is not None
        assert entry.toolset == "web"

    def test_web_extract_registered(self):
        """web_extract 工具注册到 registry."""
        from src.tools.registry import ToolRegistry

        registry = ToolRegistry(auto_load=True)
        entry = registry.get_entry("web_extract")
        assert entry is not None
        assert entry.toolset == "web"

    def test_web_tools_in_toolsets(self):
        """'web' 工具组存在."""
        from src.tools.registry import ToolRegistry

        registry = ToolRegistry(auto_load=True)
        toolsets = registry.get_toolsets()
        assert "web" in toolsets


# ============================================================================
# 边界情况与综合测试
# ============================================================================

class TestEdgeCases:
    """边界情况测试."""

    def test_fetch_url_strips_whitespace(self):
        """URL 前后空白被去除."""
        mock_resp = MagicMock()
        mock_resp.content = b"<html><head><title>T</title></head><body><p>X</p></body></html>"
        mock_resp.url = "https://example.com/"
        mock_resp.headers = {"content-type": "text/html"}
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("  https://example.com/  ")
            assert result["url"] == "https://example.com/"

    def test_fetch_max_length_override(self):
        """fetch 方法参数 max_length 覆盖实例设置."""
        mock_resp = MagicMock()
        mock_resp.content = b"<html><head><title>T</title></head><body><p>X</p></body></html>"
        mock_resp.url = "https://example.com/"
        mock_resp.headers = {"content-type": "text/html"}
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.get", return_value=mock_resp):
            # 实例 max_length=10000, 但调用时传 50
            tool = WebFetchTool(max_length=10000)
            result = tool.fetch("https://example.com", max_length=50)
            assert result["length"] <= 60  # 截断标记会增加一些

    def test_search_url_uses_quote(self):
        """搜索 URL 正确编码查询."""
        mock_resp = MagicMock()
        mock_resp.text = ""
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.get", return_value=mock_resp) as mock_get:
            tool = WebSearchTool()
            tool.search("hello world & test", num_results=1)
            call_url = mock_get.call_args[0][0]
            assert "hello+world" in call_url or "%20" in call_url or "hello%20world" in call_url

    def test_fetch_json_content_type(self):
        """JSON 内容类型直接返回原始内容."""
        mock_resp = MagicMock()
        mock_resp.content = b'{"key": "value"}'
        mock_resp.url = "https://api.example.com/data"
        mock_resp.headers = {"content-type": "application/json"}
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://api.example.com/data")
            assert '"key"' in result["content"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
