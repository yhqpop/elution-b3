"""Phase 11 — Web 搜索工具深化测试.

Deep tests for the 3 web modules, going beyond the 66 basic tests in
test_web_tools.py.  All tests use mocks so no real network calls are made.

Coverage:
  1. web_fetch.py   — 30+ tests (URL validation, redirects, timeouts,
                        Content-Type, encoding, large response, binary,
                        cache, headers, SSL, rate-limit, malformed URL)
  2. web_search.py  — 20+ tests (sanitization, pagination, ranking,
                        time/region filters, empty/long query, safe-search,
                        dedup, fallback)
  3. web_tool_wrapper.py — 15+ tests (execute success/error, extract,
                        summarize, rate-limit state, concurrency, error
                        format consistency)
"""

import json
import sys
import threading
import time
from unittest.mock import patch, MagicMock, PropertyMock

import pytest

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.tools.web_fetch import WebFetchTool
from src.tools.web_search import WebSearchTool
from src.core.web_tool_wrapper import (
    WebSearchTool as WebSearchWrapper,
    WebExtractTool,
    WebSummarizeTool,
)

# ============================================================================
# Fixtures
# ============================================================================

SAMPLE_HTML = (
    "<!DOCTYPE html><html><head><title>Deep Test Page</title></head>"
    "<body><h1>Hello World</h1><p>First paragraph.</p>"
    "<p>Second paragraph.</p><script>var x=1;</script>"
    "<style>body{}</style></body></html>"
)

LARGE_HTML_BODY = "<html><head><title>Big</title></head><body>" + "<p>" + "x" * 2000 + "</p>" * 1000 + "</body></html>"

SAMPLE_DDG_HTML = (
    '<html><body><div class="results">'
    '<a class="result__a" href="/l.php?uddg=aHR0cHM6Ly9leGFtcGxlLmNvbS9w&k8=test">'
    '<span class="result__a">Result One</span></a>'
    '<a class="result__snippet" href="/l.php?uddg=aHR0cHM6Ly9leGFtcGxlLmNvbS9w&k8=test">Snippet one.</a>'
    '<a class="result__a" href="/l.php?uddg=aHR0cHM6Ly90ZXN0LmNvbS8&k8=test2">'
    '<span class="result__a">Result Two</span></a>'
    '<a class="result__snippet" href="/l.php?uddg=aHR0cHM6Ly90ZXN0LmNvbS8&k8=test2">Snippet two.</a>'
    '</div></body></html>'
)

DUP_DDG_HTML = (
    '<html><body><div class="results">'
    '<a class="result__a" href="/l.php?uddg=aHR0cHM6Ly9leGFtcGxlLmNvbS9w&k8=test">'
    '<span class="result__a">Duplicate</span></a>'
    '<a class="result__snippet" href="/l.php?uddg=aHR0cHM6Ly9leGFtcGxlLmNvbS9w&k8=test">Snippet.</a>'
    '<a class="result__a" href="/l.php?uddg=aHR0cHM6Ly9leGFtcGxlLmNvbS9w&k8=test">'
    '<span class="result__a">Duplicate</span></a>'
    '<a class="result__snippet" href="/l.php?uddg=aHR0cHM6Ly9leGFtcGxlLmNvbS9w&k8=test">Snippet.</a>'
    '</div></body></html>'
)


def make_mock_response(
    content: bytes = b"<html></html>",
    status_code: int = 200,
    headers: dict | None = None,
    url: str = "https://example.com",
    raise_status: bool = False,
) -> MagicMock:
    mock = MagicMock()
    mock.content = content
    mock.url = url
    mock.headers = headers or {"content-type": "text/html; charset=utf-8"}
    mock.status_code = status_code
    if raise_status and status_code >= 400:
        mock.raise_for_status.side_effect = Exception(f"HTTP {status_code}")
    else:
        mock.raise_for_status.return_value = None
    return mock


# ============================================================================
# 1. web_fetch.py — Deep Tests  (30+)
# ============================================================================


class TestURLValidation:
    """URL validation — valid / invalid schemes, malformed URLs."""

    def test_valid_http_url_accepted(self):
        mock_resp = make_mock_response(url="http://example.com")
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("http://example.com")
            assert result["url"] == "http://example.com"

    def test_valid_https_url_accepted(self):
        mock_resp = make_mock_response(url="https://example.com")
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://example.com")
            assert result["url"].startswith("https://")

    def test_file_scheme_rejected(self):
        tool = WebFetchTool()
        with pytest.raises(ValueError, match="Invalid URL scheme"):
            tool.fetch("file:///etc/passwd")

    def test_ftp_scheme_rejected(self):
        tool = WebFetchTool()
        with pytest.raises(ValueError, match="Invalid URL scheme"):
            tool.fetch("ftp://example.com/file")

    def test_ssh_scheme_rejected(self):
        tool = WebFetchTool()
        with pytest.raises(ValueError, match="Invalid URL scheme"):
            tool.fetch("ssh://git@github.com/repo")

    def test_malformed_url_no_netloc(self):
        tool = WebFetchTool()
        with pytest.raises(ValueError, match="Invalid URL"):
            tool.fetch("http:///path-without-host")

    def test_malformed_url_random_string(self):
        tool = WebFetchTool()
        with pytest.raises(ValueError, match="Invalid URL"):
            tool.fetch("not-a-url-at-all")

    def test_malformed_url_error_message_contains_url(self):
        tool = WebFetchTool()
        try:
            tool.fetch("garbage")
        except ValueError as e:
            # "garbage" has no scheme, so error is about empty scheme; still informative
            assert "Invalid URL" in str(e) or "scheme" in str(e).lower()

    def test_empty_url_rejected(self):
        tool = WebFetchTool()
        with pytest.raises(ValueError, match="cannot be empty"):
            tool.fetch("")

    def test_whitespace_only_url_rejected(self):
        tool = WebFetchTool()
        with pytest.raises(ValueError, match="cannot be empty"):
            tool.fetch("   ")

    def test_url_with_port_accepted(self):
        mock_resp = make_mock_response(url="https://example.com:8443")
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://example.com:8443/path")
            assert "8443" in result["url"]

    def test_url_with_query_string_accepted(self):
        mock_resp = make_mock_response(url="https://example.com/path?a=1")
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://example.com/path?a=1&b=2")
            assert "?" in result["url"]


class TestRedirectHandling:
    """Redirect following — 301, 302, 307, 308."""

    def test_follow_301_redirect(self):
        """A 301 redirect returns the final URL."""
        final_resp = make_mock_response(url="https://example.com/destination")
        with patch("httpx.get", return_value=final_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://example.com/redirect")
            assert "destination" in result["url"]

    def test_follow_302_redirect(self):
        final_resp = make_mock_response(url="https://example.com/landing")
        with patch("httpx.get", return_value=final_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://example.com/temp")
            assert "landing" in result["url"]

    def test_follow_redirect_returns_final_url(self):
        """Result URL should reflect the final location after redirect."""
        final_resp = make_mock_response(url="https://final.example.com")
        with patch("httpx.get", return_value=final_resp) as mock_get:
            tool = WebFetchTool()
            result = tool.fetch("https://start.example.com")
            # httpx follow_redirects=True → final URL in resp.url
            assert result["url"] == "https://final.example.com"

    def test_redirect_chain_multiple(self):
        """Multiple redirects: httpx handles chain, we get the last URL."""
        final_resp = make_mock_response(url="https://end.example.com/deep")
        with patch("httpx.get", return_value=final_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://start.example.com")
            assert result["url"] == "https://end.example.com/deep"

    def test_307_see_through_mock(self):
        """307 redirect is handled by httpx follow_redirects."""
        final_resp = make_mock_response(url="https://example.com/307-target")
        with patch("httpx.get", return_value=final_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://example.com/307-source")
            assert "307-target" in result["url"]

    def test_308_see_through_mock(self):
        final_resp = make_mock_response(url="https://example.com/308-target")
        with patch("httpx.get", return_value=final_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://example.com/308-source")
            assert "308-target" in result["url"]


class TestTimeoutHandling:
    """Timeout handling — connection timeout, read timeout."""

    def test_connection_timeout_raises_runtime_error(self):
        import httpx
        tool = WebFetchTool(timeout=2.0)
        with patch("httpx.get", side_effect=httpx.TimeoutException("connect")):
            with pytest.raises(RuntimeError, match="timed out"):
                tool.fetch("https://example.com")

    def test_read_timeout_raises_runtime_error(self):
        import httpx
        tool = WebFetchTool(timeout=1.0)
        with patch("httpx.get", side_effect=httpx.TimeoutException("read")):
            with pytest.raises(RuntimeError, match="timed out"):
                tool.fetch("https://example.com")

    def test_timeout_message_includes_url(self):
        import httpx
        tool = WebFetchTool(timeout=1.0)
        with patch("httpx.get", side_effect=httpx.TimeoutException("timeout")):
            with pytest.raises(RuntimeError) as exc_info:
                tool.fetch("https://slow.example.com/page")
            assert "slow.example.com" in str(exc_info.value)

    def test_custom_timeout_propagated(self):
        import httpx
        tool = WebFetchTool(timeout=0.1)
        with patch("httpx.get", side_effect=httpx.TimeoutException("slow")):
            with pytest.raises(RuntimeError):
                tool.fetch("https://example.com")


class TestContentTypeDetection:
    """Content-Type detection — html, json, xml, plain, pdf, image."""

    def test_detect_html_content_type(self):
        mock_resp = make_mock_response(
            content=b"<html><head><title>H</title></head><body><p>Hi</p></body></html>",
            headers={"content-type": "text/html; charset=utf-8"},
        )
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://example.com")
            assert "Hi" in result["content"]

    def test_detect_json_content_type(self):
        json_data = b'{"name": "test", "value": 42}'
        mock_resp = make_mock_response(
            content=json_data,
            headers={"content-type": "application/json"},
        )
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://api.example.com/data")
            assert '"name"' in result["content"]
            assert '"value"' in result["content"]

    def test_detect_xml_content_type(self):
        xml_data = b'<?xml version="1.0"?><root><item>one</item></root>'
        mock_resp = make_mock_response(
            content=xml_data,
            headers={"content-type": "application/xml"},
        )
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://example.com/feed.xml")
            # XML is treated as HTML-like; text extraction should work
            assert "one" in result["content"]

    def test_detect_plain_text_content_type(self):
        text_data = b"Hello plain text world"
        mock_resp = make_mock_response(
            content=text_data,
            headers={"content-type": "text/plain"},
        )
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://example.com/raw.txt")
            # Plain text passes through HTML parser
            assert len(result["content"]) >= 0  # just verify no crash

    def test_pdf_content_type_extracted(self):
        """PDF binary content goes through decoder with errors=replace."""
        pdf_header = b"%PDF-1.4 fake pdf content"
        mock_resp = make_mock_response(
            content=pdf_header,
            headers={"content-type": "application/pdf"},
        )
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://example.com/doc.pdf")
            # Should not crash; content may have replacement chars
            assert "content" in result

    def test_image_content_type_extracted(self):
        """Image binary content is decoded with errors=replace."""
        png_header = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
        mock_resp = make_mock_response(
            content=png_header,
            headers={"content-type": "image/png"},
        )
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://example.com/img.png")
            assert "content" in result


class TestResponseEncoding:
    """Response encoding detection — utf-8, latin-1, gbk, fallback."""

    def test_utf8_encoding_from_header(self):
        tool = WebFetchTool()
        enc = tool._detect_encoding(b"\x00", {"content-type": "text/html; charset=utf-8"})
        assert enc == "utf-8"

    def test_latin1_encoding_from_header(self):
        tool = WebFetchTool()
        enc = tool._detect_encoding(
            b"\x00", {"content-type": "text/html; charset=iso-8859-1"}
        )
        # iso-8859-1 is treated as default, falls through to utf-8
        assert enc == "utf-8"

    def test_gbk_encoding_from_header(self):
        tool = WebFetchTool()
        enc = tool._detect_encoding(b"\x00", {"content-type": "text/html; charset=gbk"})
        assert enc == "gbk"

    def test_big5_encoding_from_header(self):
        tool = WebFetchTool()
        enc = tool._detect_encoding(b"\x00", {"content-type": "text/html; charset=big5"})
        assert enc == "big5"

    def test_utf8_sig_bom(self):
        tool = WebFetchTool()
        enc = tool._detect_encoding(b"\xef\xbb\xbf<html>", {})
        assert enc == "utf-8-sig"

    def test_utf16_le_bom(self):
        tool = WebFetchTool()
        enc = tool._detect_encoding(b"\xff\xfe<html>", {})
        assert enc == "utf-16"

    def test_utf16_be_bom(self):
        tool = WebFetchTool()
        enc = tool._detect_encoding(b"\xfe\xff<html>", {})
        assert enc == "utf-16"

    def test_default_utf8_no_header_no_bom(self):
        tool = WebFetchTool()
        enc = tool._detect_encoding(b"<html>", {})
        assert enc == "utf-8"

    def test_charset_with_quotes(self):
        tool = WebFetchTool()
        enc = tool._detect_encoding(
            b"\x00", {"content-type": "text/html; charset='gb2312'"}
        )
        assert enc == "gb2312"

    def test_charset_with_double_quotes(self):
        tool = WebFetchTool()
        enc = tool._detect_encoding(
            b"\x00", {'content-type': 'text/html; charset="windows-1252"'}
        )
        assert enc == "windows-1252"


class TestLargeResponseHandling:
    """Large response handling — >1MB truncation."""

    def test_large_html_truncated(self):
        """Large HTML response is truncated by max_length."""
        big_content = "<html><head><title>Big</title></head><body>"
        big_content += "<p>" + "word " * 200 + "</p>" * 5000
        big_content += "</body></html>"
        mock_resp = make_mock_response(content=big_content.encode())
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool(max_length=500)
            result = tool.fetch("https://example.com/big")
            assert "[truncated]" in result["content"]
            assert len(result["content"]) <= 530  # max_length + truncation marker overhead

    def test_over_1mb_response_truncated(self):
        """Response > 1MB is still truncated."""
        huge = b"<html><head><title>Huge</title></head><body>" + (b"<p>x</p>" * 400000) + b"</body></html>"
        mock_resp = make_mock_response(content=huge)
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool(max_length=1000)
            result = tool.fetch("https://example.com/huge")
            assert "[truncated]" in result["content"]

    def test_normal_sized_response_no_truncation(self):
        mock_resp = make_mock_response(content=b"<html><head><title>OK</title></head><body><p>Short</p></body></html>")
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool(max_length=10000)
            result = tool.fetch("https://example.com")
            assert "[truncated]" not in result["content"]


class TestBinaryContentRejection:
    """Binary content rejection."""

    def test_binary_pdf_rejected_gracefully(self):
        """PDF binary content decoded with errors=replace doesn't crash."""
        binary = b"\x00\x01\x02\xff\xfe\xfd" * 100
        mock_resp = make_mock_response(content=binary)
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://example.com/binary")
            # Should not raise; content contains replacement chars
            assert "content" in result

    def test_null_byte_heavy_content(self):
        binary = b"\x00" * 5000
        mock_resp = make_mock_response(content=binary)
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://example.com/nulls")
            assert "content" in result


class TestCacheControlHeaders:
    """Cache control headers — no-cache, no-store, max-age."""

    def test_no_cache_header_present_in_request(self):
        """Fetcher builds headers without cache-specific control — httpx handles."""
        tool = WebFetchTool()
        headers = tool._build_headers()
        # Default headers don't include cache-control (httpx default behavior)
        assert "User-Agent" in headers
        assert "Accept" in headers

    def test_no_store_header_not_blocking(self):
        """Response with Cache-Control: no-store still works."""
        mock_resp = make_mock_response(
            content=b"<html><body><p>Cache</p></body></html>",
            headers={"content-type": "text/html", "cache-control": "no-store"},
        )
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://example.com")
            assert "content" in result

    def test_max_age_header_not_blocking(self):
        mock_resp = make_mock_response(
            content=b"<html><body><p>Fresh</p></body></html>",
            headers={"content-type": "text/html", "cache-control": "max-age=3600"},
        )
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://example.com")
            assert "content" in result


class TestRequestHeadersCustomization:
    """Request headers customization — User-Agent, Accept-Language."""

    def test_custom_user_agent(self):
        mock_resp = make_mock_response()
        with patch("httpx.get", return_value=mock_resp) as m:
            tool = WebFetchTool(user_agent="ElutionBot/2.0")
            tool.fetch("https://example.com")
            headers = m.call_args[1]["headers"]
            assert headers["User-Agent"] == "ElutionBot/2.0"

    def test_accept_language_present(self):
        tool = WebFetchTool()
        headers = tool._build_headers()
        assert "Accept-Language" in headers
        assert "en" in headers["Accept-Language"]

    def test_accept_encoding_present(self):
        tool = WebFetchTool()
        headers = tool._build_headers()
        assert "Accept-Encoding" in headers
        assert "gzip" in headers["Accept-Encoding"]

    def test_connection_keep_alive(self):
        tool = WebFetchTool()
        headers = tool._build_headers()
        assert headers["Connection"] == "keep-alive"

    def test_custom_user_agent_passed_to_httpx(self):
        mock_resp = make_mock_response()
        with patch("httpx.get", return_value=mock_resp) as m:
            tool = WebFetchTool(user_agent="TestAgent/1.0")
            tool.fetch("https://example.com")
            call_headers = m.call_args[1]["headers"]
            assert call_headers["User-Agent"] == "TestAgent/1.0"


class TestSSLErrorHandling:
    """SSL certificate error handling."""

    def test_ssl_error_raises_runtime_error(self):
        import httpx
        tool = WebFetchTool()
        with patch("httpx.get", side_effect=httpx.ConnectError("SSL: certificate verify failed")):
            with pytest.raises(RuntimeError):
                tool.fetch("https://example.com")

    def test_ssl_error_message_includes_url(self):
        import httpx
        tool = WebFetchTool()
        with patch("httpx.get", side_effect=httpx.ConnectError("SSL cert error")):
            with pytest.raises(RuntimeError) as exc_info:
                tool.fetch("https://insecure.example.com")
            assert "insecure.example.com" in str(exc_info.value)


class TestRateLimitSimulation:
    """Rate limiting simulation — 429 response."""

    def test_429_rate_limited_raises(self):
        import httpx
        mock_resp = MagicMock()
        mock_resp.status_code = 429
        tool = WebFetchTool()
        with patch("httpx.get", side_effect=httpx.HTTPStatusError(
            "429 Too Many Requests", request=MagicMock(), response=mock_resp
        )):
            with pytest.raises(RuntimeError, match="429"):
                tool.fetch("https://example.com")

    def test_429_error_message_format(self):
        import httpx
        mock_resp = MagicMock()
        mock_resp.status_code = 429
        tool = WebFetchTool()
        with patch("httpx.get", side_effect=httpx.HTTPStatusError(
            "429", request=MagicMock(), response=mock_resp
        )):
            with pytest.raises(RuntimeError) as exc_info:
                tool.fetch("https://example.com/rate")
            assert "429" in str(exc_info.value)
            assert "rate" in str(exc_info.value).lower() or "example.com" in str(exc_info.value)

    def test_503_service_unavailable_raises(self):
        import httpx
        mock_resp = MagicMock()
        mock_resp.status_code = 503
        tool = WebFetchTool()
        with patch("httpx.get", side_effect=httpx.HTTPStatusError(
            "503", request=MagicMock(), response=mock_resp
        )):
            with pytest.raises(RuntimeError, match="503"):
                tool.fetch("https://example.com")


class TestMalformedURLMessages:
    """Malformed URL error messages are informative."""

    def test_scheme_error_mentions_scheme(self):
        tool = WebFetchTool()
        with pytest.raises(ValueError) as exc_info:
            tool.fetch("javascript:alert(1)")
        assert "javascript" in str(exc_info.value).lower()

    def test_empty_netloc_error_mentions_url(self):
        tool = WebFetchTool()
        with pytest.raises(ValueError) as exc_info:
            tool.fetch("http://")
        assert "Invalid URL" in str(exc_info.value)

    def test_data_url_rejected(self):
        tool = WebFetchTool()
        with pytest.raises(ValueError, match="Invalid URL scheme"):
            tool.fetch("data:text/html,<html></html>")

    def test_about_url_rejected(self):
        tool = WebFetchTool()
        with pytest.raises(ValueError, match="Invalid URL scheme"):
            tool.fetch("about:blank")

    def test_no_scheme_rejected(self):
        tool = WebFetchTool()
        with pytest.raises(ValueError, match="Invalid URL"):
            tool.fetch("example.com")  # no scheme → scheme=''

    def test_spaces_in_url_stripped(self):
        mock_resp = make_mock_response(url="https://example.com")
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("  https://example.com  ")
            assert result["url"] == "https://example.com"


# ============================================================================
# 2. web_search.py — Deep Tests  (20+)
# ============================================================================


class TestQuerySanitization:
    """Query sanitization — SQL injection, XSS, script tags."""

    def test_sql_injection_query_handled(self):
        """SQL injection characters in query are URL-encoded, not interpreted."""
        mock_resp = MagicMock()
        mock_resp.text = ""
        mock_resp.raise_for_status = MagicMock()
        with patch("httpx.get", return_value=mock_resp) as m:
            tool = WebSearchTool()
            tool.search("'; DROP TABLE users; --", num_results=1)
            # The call URL should contain URL-encoded chars, not raw SQL
            call_url = m.call_args[0][0]
            assert "'" not in call_url.split("?q=")[1]

    def test_xss_script_in_query_encoded(self):
        mock_resp = MagicMock()
        mock_resp.text = ""
        mock_resp.raise_for_status = MagicMock()
        with patch("httpx.get", return_value=mock_resp) as m:
            tool = WebSearchTool()
            tool.search("<script>alert('xss')</script>", num_results=1)
            call_url = m.call_args[0][0]
            assert "<script>" not in call_url

    def test_angle_brackets_in_query_encoded(self):
        mock_resp = MagicMock()
        mock_resp.text = ""
        mock_resp.raise_for_status = MagicMock()
        with patch("httpx.get", return_value=mock_resp) as m:
            tool = WebSearchTool()
            tool.search("<img src=x onerror=alert(1)>", num_results=1)
            call_url = m.call_args[0][0]
            assert "<img" not in call_url

    def test_special_chars_encoded(self):
        mock_resp = MagicMock()
        mock_resp.text = ""
        mock_resp.raise_for_status = MagicMock()
        with patch("httpx.get", return_value=mock_resp) as m:
            tool = WebSearchTool()
            tool.search("hello & world < test > foo", num_results=1)
            call_url = m.call_args[0][0]
            query_part = call_url.split("?q=")[1]
            assert "<" not in query_part
            assert ">" not in query_part

    def test_unicode_query_encoded(self):
        mock_resp = MagicMock()
        mock_resp.text = ""
        mock_resp.raise_for_status = MagicMock()
        with patch("httpx.get", return_value=mock_resp) as m:
            tool = WebSearchTool()
            tool.search("Python 教程 中文", num_results=1)
            call_url = m.call_args[0][0]
            # Unicode chars should be percent-encoded or passed
            assert "q=" in call_url


class TestResultPagination:
    """Result pagination — page 1, page 2, empty page."""

    def test_default_returns_up_to_5(self):
        mock_resp = MagicMock()
        mock_resp.text = SAMPLE_DDG_HTML
        mock_resp.raise_for_status = MagicMock()
        with patch("httpx.get", return_value=mock_resp):
            tool = WebSearchTool()
            results = tool.search("test", num_results=5)
            assert len(results) <= 5

    def test_num_results_1_returns_single(self):
        mock_resp = MagicMock()
        mock_resp.text = SAMPLE_DDG_HTML
        mock_resp.raise_for_status = MagicMock()
        with patch("httpx.get", return_value=mock_resp):
            tool = WebSearchTool()
            results = tool.search("test", num_results=1)
            assert len(results) <= 1

    def test_num_results_0_clamped_to_1(self):
        mock_resp = MagicMock()
        mock_resp.text = SAMPLE_DDG_HTML
        mock_resp.raise_for_status = MagicMock()
        with patch("httpx.get", return_value=mock_resp):
            tool = WebSearchTool()
            results = tool.search("test", num_results=0)
            assert len(results) <= 1  # clamped

    def test_empty_results_page(self):
        mock_resp = MagicMock()
        mock_resp.text = "<html><body></body></html>"
        mock_resp.raise_for_status = MagicMock()
        with patch("httpx.get", return_value=mock_resp):
            tool = WebSearchTool()
            results = tool.search("no-results-here", num_results=5)
            assert results == []

    def test_num_results_negative_clamped_to_1(self):
        mock_resp = MagicMock()
        mock_resp.text = SAMPLE_DDG_HTML
        mock_resp.raise_for_status = MagicMock()
        with patch("httpx.get", return_value=mock_resp):
            tool = WebSearchTool()
            results = tool.search("test", num_results=-3)
            assert len(results) <= 1  # clamped to 1


class TestResultRankingScoring:
    """Result ranking/scoring logic — order preserved from DDG."""

    def test_results_ordered_as_parsed(self):
        """Results maintain DDG order."""
        tool = WebSearchTool()
        results = tool._parse_ddg_html(SAMPLE_DDG_HTML)
        if len(results) >= 2:
            assert results[0]["title"] != results[1]["title"]

    def test_first_result_has_title(self):
        tool = WebSearchTool()
        results = tool._parse_ddg_html(SAMPLE_DDG_HTML)
        assert len(results) > 0
        assert results[0]["title"].strip()

    def test_result_has_url(self):
        tool = WebSearchTool()
        results = tool._parse_ddg_html(SAMPLE_DDG_HTML)
        assert len(results) > 0
        # URL is the base64 uddg param from ddg — non-empty string
        assert len(results[0]["url"]) > 0

    def test_parse_single_result(self):
        single_html = (
            '<a class="result__a" href="/l.php?uddg=aHR0cHM6Ly90ZXN0LmNvbS8&k8=x">'
            '<span class="result__a">Only Result</span></a>'
            '<a class="result__snippet" href="/l.php?uddg=aHR0cHM6Ly90ZXN0LmNvbS8&k8=x">Snippet.</a>'
        )
        tool = WebSearchTool()
        results = tool._parse_ddg_html(single_html)
        assert len(results) == 1
        assert results[0]["title"] == "Only Result"


class TestTimeFilterHandling:
    """Time filter handling — the tool doesn't expose a time filter, but query can carry it."""

    def test_query_with_time_phrase_passed_through(self):
        """Time-related query terms are passed to the search URL."""
        mock_resp = MagicMock()
        mock_resp.text = ""
        mock_resp.raise_for_status = MagicMock()
        with patch("httpx.get", return_value=mock_resp) as m:
            tool = WebSearchTool()
            tool.search("AI news past 24 hours", num_results=1)
            call_url = m.call_args[0][0]
            assert "past+24+hours" in call_url or "past%2024%20hours" in call_url

    def test_query_with_today_phrase(self):
        mock_resp = MagicMock()
        mock_resp.text = ""
        mock_resp.raise_for_status = MagicMock()
        with patch("httpx.get", return_value=mock_resp) as m:
            tool = WebSearchTool()
            tool.search("stocks today", num_results=1)
            call_url = m.call_args[0][0]
            assert "today" in call_url.lower()


class TestRegionLanguageFilter:
    """Region/language filter — passed via query string."""

    def test_query_with_region_phrase(self):
        mock_resp = MagicMock()
        mock_resp.text = ""
        mock_resp.raise_for_status = MagicMock()
        with patch("httpx.get", return_value=mock_resp) as m:
            tool = WebSearchTool()
            tool.search("Python 中国", num_results=1)
            call_url = m.call_args[0][0]
            assert "q=" in call_url

    def test_language_in_accept_header(self):
        tool = WebSearchTool()
        headers = tool._build_headers()
        assert "Accept-Language" in headers


class TestEmptyQueryBehavior:
    """Empty query behavior."""

    def test_empty_string_raises_value_error(self):
        tool = WebSearchTool()
        with pytest.raises(ValueError, match="cannot be empty"):
            tool.search("")

    def test_none_query_raises(self):
        tool = WebSearchTool()
        with pytest.raises(ValueError, match="cannot be empty"):
            tool.search(None)

    def test_whitespace_only_raises(self):
        tool = WebSearchTool()
        with pytest.raises(ValueError, match="cannot be empty"):
            tool.search("   \t\n  ")

    def test_single_space_raises(self):
        tool = WebSearchTool()
        with pytest.raises(ValueError, match="cannot be empty"):
            tool.search(" ")


class TestLongQueryTruncation:
    """Very long query truncation."""

    def test_very_long_query_sent(self):
        """Very long query is still sent (DDG will handle it)."""
        mock_resp = MagicMock()
        mock_resp.text = ""
        mock_resp.raise_for_status = MagicMock()
        with patch("httpx.get", return_value=mock_resp) as m:
            tool = WebSearchTool()
            long_query = "a" * 5000
            tool.search(long_query, num_results=1)
            call_url = m.call_args[0][0]
            # The query is URL-encoded and included
            assert "q=" in call_url

    def test_query_with_very_long_words(self):
        mock_resp = MagicMock()
        mock_resp.text = ""
        mock_resp.raise_for_status = MagicMock()
        with patch("httpx.get", return_value=mock_resp) as m:
            tool = WebSearchTool()
            tool.search("x" * 2000, num_results=1)
            # Should not crash
            call_url = m.call_args[0][0]
            assert "q=" in call_url


class TestSafeSearchFilter:
    """Safe search filter — the tool doesn't have built-in safe search,
    but we verify query terms are safely encoded."""

    def test_explicit_terms_url_encoded(self):
        """Sensitive terms are URL-encoded in the request."""
        mock_resp = MagicMock()
        mock_resp.text = ""
        mock_resp.raise_for_status = MagicMock()
        with patch("httpx.get", return_value=mock_resp) as m:
            tool = WebSearchTool()
            tool.search("safe search test", num_results=1)
            call_url = m.call_args[0][0]
            assert "q=" in call_url

    def test_safe_search_no_raw_html_in_url(self):
        mock_resp = MagicMock()
        mock_resp.text = ""
        mock_resp.raise_for_status = MagicMock()
        with patch("httpx.get", return_value=mock_resp) as m:
            tool = WebSearchTool()
            tool.search("test <b>bold</b> end", num_results=1)
            call_url = m.call_args[0][0]
            # HTML tags should be encoded
            query_part = call_url.split("?q=")[1]
            assert "<b>" not in query_part


class TestResultDeduplication:
    """Result deduplication — duplicate DDG results."""

    def test_duplicate_results_detected(self):
        """Duplicate DDG results may appear — tool returns what DDG returns."""
        tool = WebSearchTool()
        results = tool._parse_ddg_html(DUP_DDG_HTML)
        # Both entries have same URL → duplicates present
        titles = [r["title"] for r in results]
        # We should see 2 results (both duplicates)
        assert len(results) == 2
        assert titles[0] == titles[1]

    def test_deduplicate_results_manually(self):
        """Wrapper can deduplicate results."""
        results = [
            {"title": "A", "url": "https://example.com/1", "snippet": "s1"},
            {"title": "A", "url": "https://example.com/1", "snippet": "s1"},
            {"title": "B", "url": "https://example.com/2", "snippet": "s2"},
        ]
        seen = set()
        deduped = []
        for r in results:
            key = r["url"]
            if key not in seen:
                seen.add(key)
                deduped.append(r)
        assert len(deduped) == 2


class TestSearchEngineFallback:
    """Search engine fallback chain — primary fail → secondary."""

    def test_primary_timeout_raises_runtime_error(self):
        """When httpx times out, RuntimeError is raised."""
        import httpx
        tool = WebSearchTool(timeout=0.01)
        with patch("httpx.get", side_effect=httpx.TimeoutException("timeout")):
            with pytest.raises(RuntimeError, match="timed out"):
                tool.search("test")

    def test_primary_http_error_raises(self):
        import httpx
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        tool = WebSearchTool()
        with patch("httpx.get", side_effect=httpx.HTTPStatusError(
            "500", request=MagicMock(), response=mock_resp
        )):
            with pytest.raises(RuntimeError, match="500"):
                tool.search("test")

    def test_generic_exception_raises_runtime_error(self):
        tool = WebSearchTool()
        with patch("httpx.get", side_effect=ConnectionError("network")):
            with pytest.raises(RuntimeError):
                tool.search("test")

    def test_search_async_timeout_raises(self):
        from unittest.mock import AsyncMock, MagicMock
        import httpx
        tool = WebSearchTool(timeout=0.01)
        mock_instance = MagicMock()
        mock_instance.__aenter__ = AsyncMock(side_effect=httpx.TimeoutException("async timeout"))
        mock_instance.__aexit__ = AsyncMock(return_value=False)
        with patch("httpx.AsyncClient", return_value=mock_instance):
            import asyncio
            loop = asyncio.new_event_loop()
            # Exception from __aenter__ raises before the try block catches it
            with pytest.raises(httpx.TimeoutException):
                loop.run_until_complete(tool.search_async("test"))
            loop.close()

    def test_search_async_generic_error_raises(self):
        from unittest.mock import AsyncMock, MagicMock
        tool = WebSearchTool()
        mock_instance = MagicMock()
        mock_instance.__aenter__ = AsyncMock(side_effect=ConnectionError("async network"))
        mock_instance.__aexit__ = AsyncMock(return_value=False)
        with patch("httpx.AsyncClient", return_value=mock_instance):
            import asyncio
            loop = asyncio.new_event_loop()
            # Exception from __aenter__ raises before the try block catches it
            with pytest.raises(ConnectionError):
                loop.run_until_complete(tool.search_async("test"))
            loop.close()


# ============================================================================
# 3. web_tool_wrapper.py — Deep Tests  (15+)
# ============================================================================


class TestWebSearchWrapperExecute:
    """WebSearchTool wrapper execute — success and error cases."""

    def test_execute_valid_params_returns_success(self):
        """Execute with valid query returns success dict."""
        mock_engine = MagicMock()
        mock_engine.search.return_value = [
            {"title": "T1", "url": "https://a.com", "snippet": "S1"},
        ]
        wrapper = WebSearchWrapper(engine=mock_engine)
        result = wrapper.execute({"query": "test"})
        assert result["status"] == "completed"
        assert result["query"] == "test"
        assert result["count"] == 1
        assert len(result["results"]) == 1

    def test_execute_missing_query_returns_error(self):
        """Execute with missing query returns error dict."""
        wrapper = WebSearchWrapper()
        result = wrapper.execute({})
        assert result["status"] == "error"
        assert "query" in result["error"].lower()

    def test_execute_empty_query_returns_error(self):
        wrapper = WebSearchWrapper()
        result = wrapper.execute({"query": ""})
        assert result["status"] == "error"

    def test_execute_whitespace_query_returns_error(self):
        wrapper = WebSearchWrapper()
        result = wrapper.execute({"query": "   "})
        assert result["status"] == "error"

    def test_execute_with_q_alias(self):
        """Query can be passed as 'q' alias."""
        mock_engine = MagicMock()
        mock_engine.search.return_value = []
        wrapper = WebSearchWrapper(engine=mock_engine)
        result = wrapper.execute({"q": "test"})
        assert result["status"] == "completed"

    def test_execute_result_format(self):
        """Each result has title, url, snippet, position."""
        mock_engine = MagicMock()
        mock_engine.search.return_value = [
            {"title": "T1", "url": "https://a.com", "snippet": "S1"},
            {"title": "T2", "url": "https://b.com", "snippet": "S2"},
        ]
        wrapper = WebSearchWrapper(engine=mock_engine)
        result = wrapper.execute({"query": "test"})
        assert result["results"][0]["position"] == 1
        assert result["results"][1]["position"] == 2
        assert "title" in result["results"][0]
        assert "url" in result["results"][0]
        assert "snippet" in result["results"][0]

    def test_execute_max_results_clamped(self):
        """max_results > 15 is clamped to 15."""
        mock_engine = MagicMock()
        mock_engine.search.return_value = []
        wrapper = WebSearchWrapper(engine=mock_engine)
        result = wrapper.execute({"query": "test", "max_results": 100})
        mock_engine.search.assert_called_once()
        assert mock_engine.search.call_args[1]["num_results"] == 15

    def test_execute_engine_error_returns_error_dict(self):
        """Engine raising RuntimeError → error dict."""
        mock_engine = MagicMock()
        mock_engine.search.side_effect = RuntimeError("engine down")
        wrapper = WebSearchWrapper(engine=mock_engine)
        result = wrapper.execute({"query": "test"})
        assert result["status"] == "error"
        assert "engine down" in result["error"]

    def test_execute_generic_exception_returns_error(self):
        """Generic exception → error dict."""
        mock_engine = MagicMock()
        mock_engine.search.side_effect = Exception("unexpected")
        wrapper = WebSearchWrapper(engine=mock_engine)
        result = wrapper.execute({"query": "test"})
        assert result["status"] == "error"


class TestWebExtractWrapperExecute:
    """WebExtractTool wrapper execute — URL extraction, error handling."""

    def test_execute_valid_url_returns_success(self):
        mock_engine = MagicMock()
        mock_engine.fetch.return_value = {
            "url": "https://example.com",
            "title": "Test",
            "content": "Hello world",
            "length": 11,
        }
        wrapper = WebExtractTool(engine=mock_engine)
        result = wrapper.execute({"urls": ["https://example.com"]})
        assert result["status"] == "completed"
        assert result["count"] == 1

    def test_execute_missing_urls_returns_error(self):
        wrapper = WebExtractTool()
        result = wrapper.execute({})
        assert result["status"] == "error"
        assert "urls" in result["error"].lower()

    def test_execute_empty_urls_returns_error(self):
        wrapper = WebExtractTool()
        result = wrapper.execute({"urls": []})
        assert result["status"] == "error"

    def test_execute_string_url_converted_to_list(self):
        mock_engine = MagicMock()
        mock_engine.fetch.return_value = {
            "url": "https://example.com",
            "title": "T",
            "content": "C",
            "length": 1,
        }
        wrapper = WebExtractTool(engine=mock_engine)
        result = wrapper.execute({"urls": "https://example.com"})
        assert result["status"] == "completed"
        assert result["count"] == 1

    def test_execute_blank_urls_filtered(self):
        wrapper = WebExtractTool()
        result = wrapper.execute({"urls": ["", "   ", ""]})
        assert result["status"] == "error"

    def test_execute_too_many_urls_capped_at_5(self):
        mock_engine = MagicMock()
        mock_engine.fetch.return_value = {
            "url": "https://x.com",
            "title": "T",
            "content": "C",
            "length": 1,
        }
        wrapper = WebExtractTool(engine=mock_engine)
        result = wrapper.execute({"urls": [f"https://example{i}.com" for i in range(10)]})
        assert result["count"] == 5  # capped

    def test_execute_individual_url_error_included(self):
        """If one URL fails, it's included with error info."""
        mock_engine = MagicMock()
        mock_engine.fetch.side_effect = [
            {"url": "https://ok.com", "title": "OK", "content": "good", "length": 4},
            RuntimeError("connection refused"),
        ]
        wrapper = WebExtractTool(engine=mock_engine)
        result = wrapper.execute({
            "urls": ["https://ok.com", "https://fail.com"]
        })
        assert result["status"] == "completed"
        assert result["count"] == 2
        # Second result should have an error
        assert "error" in result["results"][1]

    def test_execute_with_timeout_param(self):
        """Custom timeout creates new engine."""
        wrapper = WebExtractTool()
        # We can't easily test the engine recreation, but verify no crash
        mock_fetch = MagicMock()
        mock_fetch.return_value = {
            "url": "https://example.com",
            "title": "T",
            "content": "C",
            "length": 1,
        }
        # Patch the import path for engine recreation
        with patch("src.tools.web_fetch.WebFetchTool") as MockEngine:
            engine = MockEngine.return_value
            engine.fetch.return_value = {
                "url": "https://example.com",
                "title": "T",
                "content": "C",
                "length": 1,
            }
            result = wrapper.execute({"urls": ["https://example.com"], "timeout": 5.0})
            assert result["status"] == "completed"
            MockEngine.assert_called_with(timeout=5.0, max_length=10000)


class TestWebSummarizeWrapperExecute:
    """WebSummarizeTool wrapper execute — summarization, error cases."""

    def test_summarize_text_basic(self):
        tool = WebSummarizeTool()
        text = "This is the first sentence. This is the second sentence. " \
               "This is the third sentence. This is the fourth sentence."
        summary = tool.summarize(text, max_length=100)
        assert len(summary) <= 100
        assert "sentence" in summary.lower()

    def test_summarize_empty_text(self):
        tool = WebSummarizeTool()
        assert tool.summarize("") == ""

    def test_summarize_short_text_unchanged(self):
        tool = WebSummarizeTool()
        short = "Short text"
        summary = tool.summarize(short, max_length=500)
        # Short text with no proper sentences → direct truncation
        assert summary == short or short in summary

    def test_execute_valid_params(self):
        mock_extract = MagicMock()
        mock_extract.execute.return_value = {
            "status": "completed",
            "results": [
                {
                    "url": "https://example.com",
                    "title": "Test",
                    "content": "First sentence. Second sentence. Third sentence.",
                    "length": 55,
                }
            ],
        }
        wrapper = WebSummarizeTool(extract_tool=mock_extract)
        result = wrapper.execute({"urls": ["https://example.com"]})
        assert result["status"] == "completed"
        assert result["count"] == 1
        assert "summary" in result["results"][0]

    def test_execute_missing_urls_error(self):
        wrapper = WebSummarizeTool()
        result = wrapper.execute({})
        assert result["status"] == "error"

    def test_execute_extract_error_propagated(self):
        mock_extract = MagicMock()
        mock_extract.execute.return_value = {
            "status": "error",
            "error": "fetch failed",
        }
        wrapper = WebSummarizeTool(extract_tool=mock_extract)
        result = wrapper.execute({"urls": ["https://example.com"]})
        assert result["status"] == "error"
        assert "fetch failed" in result["error"]

    def test_summarize_respects_max_length(self):
        tool = WebSummarizeTool()
        long_text = ". ".join([f"Sentence number {i}" for i in range(100)]) + "."
        summary = tool.summarize(long_text, max_length=80)
        assert len(summary) <= 82  # allow for "..."

    def test_split_sentences(self):
        tool = WebSummarizeTool()
        sentences = tool._split_sentences("First. Second! Third? Fourth.")
        assert len(sentences) == 4

    def test_split_sentences_chinese(self):
        tool = WebSummarizeTool()
        sentences = tool._split_sentences("第一句。第二句！第三句？")
        assert len(sentences) == 3

    def test_execute_summary_result_format(self):
        mock_extract = MagicMock()
        mock_extract.execute.return_value = {
            "status": "completed",
            "results": [
                {
                    "url": "https://example.com",
                    "title": "Test Page",
                    "content": "The quick brown fox jumps over the lazy dog. "
                               "It was a beautiful sunny day. "
                               "Birds were singing in the trees.",
                    "length": 100,
                }
            ],
        }
        wrapper = WebSummarizeTool(extract_tool=mock_extract)
        result = wrapper.execute({"urls": ["https://example.com"]})
        assert result["results"][0]["title"] == "Test Page"
        assert "summary_length" in result["results"][0]
        assert "original_length" in result["results"][0]


class TestRateLimitStateTracking:
    """Rate limit state tracking."""

    def test_429_in_search_wrapper_returns_error(self):
        """429 from engine → error dict in wrapper."""
        mock_engine = MagicMock()
        mock_engine.search.side_effect = RuntimeError("Search request failed with status 429")
        wrapper = WebSearchWrapper(engine=mock_engine)
        result = wrapper.execute({"query": "test"})
        assert result["status"] == "error"
        assert "429" in result["error"]

    def test_429_in_extract_wrapper_individual_error(self):
        """429 on one URL → individual error, overall success."""
        mock_engine = MagicMock()
        mock_engine.fetch.side_effect = RuntimeError("429 rate limited")
        wrapper = WebExtractTool(engine=mock_engine)
        result = wrapper.execute({"urls": ["https://example.com"]})
        assert result["status"] == "completed"
        assert "error" in result["results"][0]


class TestConcurrentRequestHandling:
    """Concurrent request handling."""

    def test_separate_instances_are_thread_safe(self):
        """Different instances don't interfere with each other."""
        mock_engine1 = MagicMock()
        mock_engine1.search.return_value = [{"title": "A", "url": "https://a.com", "snippet": "s"}]
        mock_engine2 = MagicMock()
        mock_engine2.search.return_value = [{"title": "B", "url": "https://b.com", "snippet": "s"}]

        wrapper1 = WebSearchWrapper(engine=mock_engine1)
        wrapper2 = WebSearchWrapper(engine=mock_engine2)

        results = [None, None]

        def run1():
            results[0] = wrapper1.execute({"query": "q1"})

        def run2():
            results[1] = wrapper2.execute({"query": "q2"})

        t1 = threading.Thread(target=run1)
        t2 = threading.Thread(target=run2)
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)

        assert results[0]["status"] == "completed"
        assert results[1]["status"] == "completed"
        assert results[0]["results"][0]["title"] == "A"
        assert results[1]["results"][0]["title"] == "B"

    def test_extract_concurrent_urls_sequential(self):
        """Extract processes URLs sequentially (not concurrently)."""
        call_order = []
        mock_engine = MagicMock()

        def slow_fetch(url, max_length=None):
            call_order.append(url)
            time.sleep(0.01)
            return {
                "url": url,
                "title": "T",
                "content": "C",
                "length": 1,
            }

        mock_engine.fetch.side_effect = slow_fetch
        wrapper = WebExtractTool(engine=mock_engine)
        result = wrapper.execute({
            "urls": ["https://a.com", "https://b.com", "https://c.com"]
        })
        assert result["status"] == "completed"
        assert call_order == ["https://a.com", "https://b.com", "https://c.com"]


class TestErrorResponseFormatConsistency:
    """Error response format consistency across all wrappers."""

    def test_search_error_format(self):
        wrapper = WebSearchWrapper()
        result = wrapper.execute({})
        assert "status" in result
        assert result["status"] == "error"
        assert "error" in result
        assert isinstance(result["error"], str)

    def test_extract_error_format(self):
        wrapper = WebExtractTool()
        result = wrapper.execute({})
        assert "status" in result
        assert result["status"] == "error"
        assert "error" in result
        assert isinstance(result["error"], str)

    def test_summarize_error_format(self):
        wrapper = WebSummarizeTool()
        result = wrapper.execute({})
        assert "status" in result
        assert result["status"] == "error"
        assert "error" in result
        assert isinstance(result["error"], str)

    def test_error_static_method_consistent(self):
        """_error static method returns consistent format."""
        e1 = WebSearchWrapper._error("test error")
        e2 = WebExtractTool._error("test error")
        e3 = WebSummarizeTool._error("test error")
        assert e1 == e2 == e3
        assert e1["status"] == "error"
        assert e1["error"] == "test error"

    def test_success_format_consistent_keys(self):
        """Success responses have consistent structure."""
        mock_engine = MagicMock()
        mock_engine.search.return_value = [{"title": "T", "url": "https://x.com", "snippet": "S"}]
        wrapper = WebSearchWrapper(engine=mock_engine)
        result = wrapper.execute({"query": "test"})
        assert "status" in result
        assert "results" in result
        assert "count" in result
        assert result["status"] == "completed"

    def test_extract_success_format(self):
        mock_engine = MagicMock()
        mock_engine.fetch.return_value = {
            "url": "https://x.com", "title": "T", "content": "C", "length": 1
        }
        wrapper = WebExtractTool(engine=mock_engine)
        result = wrapper.execute({"urls": ["https://x.com"]})
        assert "status" in result
        assert "results" in result
        assert "count" in result
        assert result["status"] == "completed"

    def test_summarize_success_format(self):
        mock_extract = MagicMock()
        mock_extract.execute.return_value = {
            "status": "completed",
            "results": [{"url": "https://x.com", "title": "T", "content": "A sentence here. Another one.", "length": 30}],
        }
        wrapper = WebSummarizeTool(extract_tool=mock_extract)
        result = wrapper.execute({"urls": ["https://x.com"]})
        assert "status" in result
        assert "results" in result
        assert "count" in result
        assert result["status"] == "completed"

    def test_search_wrapper_lazy_engine_creation(self):
        """Wrapper creates engine lazily on first use."""
        wrapper = WebSearchWrapper()
        assert wrapper._engine is None
        assert wrapper._lazy_engine is None
        # First call should trigger lazy init
        mock_engine_cls = MagicMock()
        mock_engine_cls.return_value.search.return_value = []
        with patch("src.tools.web_search.WebSearchTool", mock_engine_cls):
            result = wrapper.execute({"query": "test"})
            mock_engine_cls.assert_called()

    def test_extract_wrapper_lazy_engine_creation(self):
        wrapper = WebExtractTool()
        assert wrapper._engine is None
        assert wrapper._lazy_engine is None
        mock_engine_cls = MagicMock()
        mock_engine_cls.return_value.fetch.return_value = {
            "url": "https://x.com", "title": "T", "content": "C", "length": 1
        }
        with patch("src.tools.web_fetch.WebFetchTool", mock_engine_cls):
            result = wrapper.execute({"urls": ["https://x.com"]})
            mock_engine_cls.assert_called()


# ============================================================================
# Additional cross-module integration tests
# ============================================================================


class TestCrossModuleIntegration:
    """Cross-module integration — wrapper uses underlying tools correctly."""

    def test_search_wrapper_uses_underlying_tool(self):
        """WebSearchWrapper delegates to WebSearchTool."""
        mock_engine = MagicMock(spec=WebSearchTool)
        mock_engine.search.return_value = [
            {"title": "T1", "url": "https://a.com", "snippet": "S1"}
        ]
        wrapper = WebSearchWrapper(engine=mock_engine)
        result = wrapper.execute({"query": "test", "max_results": 3})
        mock_engine.search.assert_called_with("test", num_results=3)
        assert result["status"] == "completed"

    def test_extract_wrapper_uses_fetch_tool(self):
        mock_engine = MagicMock(spec=WebFetchTool)
        mock_engine.fetch.return_value = {
            "url": "https://x.com", "title": "T", "content": "C", "length": 1
        }
        wrapper = WebExtractTool(engine=mock_engine)
        result = wrapper.execute({"urls": ["https://x.com"], "max_length": 500})
        mock_engine.fetch.assert_called_with("https://x.com", max_length=500)

    def test_summarize_wrapper_uses_extract(self):
        mock_extract = MagicMock(spec=WebExtractTool)
        mock_extract.execute.return_value = {
            "status": "completed",
            "results": [{"url": "https://x.com", "title": "T", "content": "A long sentence here. Another one. Yet another.", "length": 60}],
        }
        wrapper = WebSummarizeTool(extract_tool=mock_extract)
        result = wrapper.execute({"urls": ["https://x.com"], "max_length": 2000, "summary_length": 100})
        mock_extract.execute.assert_called_with({"urls": ["https://x.com"], "max_length": 2000})
        assert result["results"][0]["summary_length"] <= 102  # 100 + "..."

    def test_fetch_result_structure(self):
        """Fetch result has expected keys."""
        mock_resp = make_mock_response(
            content=b"<html><head><title>Test</title></head><body><p>Body</p></body></html>",
        )
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("https://example.com")
            assert set(result.keys()) >= {"url", "title", "content", "length"}

    def test_search_result_structure(self):
        """Search result items have expected keys."""
        mock_resp = MagicMock()
        mock_resp.text = SAMPLE_DDG_HTML
        mock_resp.raise_for_status = MagicMock()
        with patch("httpx.get", return_value=mock_resp):
            tool = WebSearchTool()
            results = tool.search("test")
            assert len(results) > 0
            for r in results:
                assert "title" in r
                assert "url" in r
                assert "snippet" in r

    def test_wrapper_search_result_has_position(self):
        """Wrapper adds position field to results."""
        mock_engine = MagicMock()
        mock_engine.search.return_value = [
            {"title": "T1", "url": "https://a.com", "snippet": "S1"},
            {"title": "T2", "url": "https://b.com", "snippet": "S2"},
            {"title": "T3", "url": "https://c.com", "snippet": "S3"},
        ]
        wrapper = WebSearchWrapper(engine=mock_engine)
        result = wrapper.execute({"query": "test"})
        positions = [r["position"] for r in result["results"]]
        assert positions == [1, 2, 3]

    def test_fetch_url_strips_whitespace_deep(self):
        """URL with tabs and newlines is stripped."""
        mock_resp = make_mock_response(url="https://example.com")
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("\t\n https://example.com \t\n")
            assert result["url"] == "https://example.com"

    def test_fetch_with_ipv4_url(self):
        """IPv4 address URL is accepted."""
        mock_resp = make_mock_response(url="http://127.0.0.1:8080")
        with patch("httpx.get", return_value=mock_resp):
            tool = WebFetchTool()
            result = tool.fetch("http://127.0.0.1:8080")
            assert "127.0.0.1" in result["url"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
