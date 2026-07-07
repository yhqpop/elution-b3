"""Elution 视觉分析与网络工具集成测试套件.

覆盖:
1. TestVisionEngine (10+): 基本分析、URL 解析、本地文件、data URL、API 调用、模拟模式
2. TestVisionResolve (8+): HTTP URL、本地文件路径、base64 data URL、无效输入
3. TestVisionTool (10+): execute 格式、参数校验、返回结构
4. TestVisionHistory (6+): 历史记录、limit
5. TestWebSearchTool (10+): 搜索、max_results、空查询
6. TestWebExtractTool (8+): 提取 URL、批量提取
7. TestWebSummarizeTool (6+): 摘要、单 URL、多 URL
8. TestEdgeCases (6+): 无效 URL、超时、空响应
"""

import sys
import os
import base64
import tempfile
from datetime import datetime
from unittest.mock import patch, MagicMock, PropertyMock

import pytest

# 确保项目根目录在 path 中
sys.path.insert(0, str(__file__).replace("tests/test_vision.py", ""))

from src.core.vision import VisionEngine, VisionResult
from src.core.vision_tool import VisionTool
from src.core.web_tool_wrapper import (
    WebSearchTool,
    WebExtractTool,
    WebSummarizeTool,
)


# ============================================================================
# Fixtures
# ============================================================================

# 一个最小的 PNG 图片 (1x1 透明像素, base64 编码)
MINIMAL_PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+"
    "YpTaQAJAAD/G91jOAAAAABJRU5ErkJggg=="
)

MINIMAL_PNG_BYTES = base64.b64decode(MINIMAL_PNG_BASE64)

SAMPLE_HTML = """
<html>
<head><title>Test Page</title></head>
<body>
<h1>Main Heading</h1>
<p>This is a test paragraph with some content.</p>
<p>Another paragraph for testing extraction.</p>
</body>
</html>
"""


@pytest.fixture
def engine():
    """创建模拟模式的 VisionEngine."""
    return VisionEngine()


@pytest.fixture
def api_engine():
    """创建配置了 API 的 VisionEngine."""
    return VisionEngine(api_url="https://api.example.com/vision", api_key="test-key")


@pytest.fixture
def vision_tool(engine):
    """创建 VisionTool 实例."""
    return VisionTool(engine)


@pytest.fixture
def web_search_tool():
    """创建 WebSearchTool 实例."""
    return WebSearchTool()


@pytest.fixture
def web_extract_tool():
    """创建 WebExtractTool 实例."""
    return WebExtractTool()


@pytest.fixture
def web_summarize_tool():
    """创建 WebSummarizeTool 实例."""
    return WebSummarizeTool()


# ============================================================================
# 1. TestVisionEngine — 基本分析 (12 测试)
# ============================================================================


class TestVisionEngine:
    """视觉分析引擎基本测试."""

    def test_create_engine_default(self):
        """创建默认引擎(模拟模式)."""
        engine = VisionEngine()
        assert engine.api_url is None
        assert engine.api_key is None
        assert engine._history == []

    def test_create_engine_with_api(self):
        """创建带 API 配置的引擎."""
        engine = VisionEngine(
            api_url="https://api.example.com/vision",
            api_key="sk-test-123",
        )
        assert engine.api_url == "https://api.example.com/vision"
        assert engine.api_key == "sk-test-123"

    def test_analyze_basic(self):
        """基本分析返回 VisionResult."""
        engine = VisionEngine()
        # 使用 data URL 避免网络请求
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        result = engine.analyze(data_url)

        assert isinstance(result, VisionResult)
        assert result.image_url == data_url
        assert result.question == "请描述这张图片"
        assert len(result.description) > 0
        assert 0.0 <= result.confidence <= 1.0
        assert result.model == VisionEngine.MOCK_MODEL
        assert isinstance(result.analyzed_at, datetime)

    def test_analyze_with_question(self):
        """带问题的分析."""
        engine = VisionEngine()
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        result = engine.analyze(data_url, question="图中有什么文字?")

        assert result.question == "图中有什么文字?"
        assert "文字" in result.description or "示例" in result.description

    def test_analyze_text_question(self):
        """文字识别类问题返回对应结果."""
        engine = VisionEngine()
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        result = engine.analyze(data_url, question="提取图中的文字")

        assert "文字" in result.description or "示例" in result.description

    def test_analyze_color_question(self):
        """颜色分析类问题返回对应结果."""
        engine = VisionEngine()
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        result = engine.analyze(data_url, question="这张图的主要颜色是什么?")

        assert "颜色" in result.description or "蓝色" in result.description or "白色" in result.description

    def test_analyze_code_question(self):
        """代码识别类问题返回对应结果."""
        engine = VisionEngine()
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        result = engine.analyze(data_url, question="图中有什么代码?")

        assert "代码" in result.description or "变量" in result.description

    def test_analyze_chart_question(self):
        """图表识别类问题返回对应结果."""
        engine = VisionEngine()
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        result = engine.analyze(data_url, question="描述这个图表")

        assert "图表" in result.description or "数据" in result.description

    def test_analyze_empty_url_raises(self):
        """空 URL 抛出 ValueError."""
        engine = VisionEngine()
        with pytest.raises(ValueError, match="cannot be empty"):
            engine.analyze("")

    def test_analyze_whitespace_url_raises(self):
        """空白 URL 抛出 ValueError."""
        engine = VisionEngine()
        with pytest.raises(ValueError, match="cannot be empty"):
            engine.analyze("   ")

    def test_analyze_none_url_raises(self):
        """None URL 抛出 ValueError."""
        engine = VisionEngine()
        with pytest.raises(ValueError, match="cannot be empty"):
            engine.analyze(None)

    def test_analyze_result_has_timestamp(self):
        """分析结果包含时间戳."""
        engine = VisionEngine()
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        before = datetime.now()
        result = engine.analyze(data_url)
        after = datetime.now()

        assert before <= result.analyzed_at <= after


# ============================================================================
# 2. TestVisionResolve — 图片来源解析 (10 测试)
# ============================================================================


class TestVisionResolve:
    """图片来源解析测试."""

    def test_resolve_data_url_png(self):
        """解析 PNG data URL."""
        engine = VisionEngine()
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        data = engine._resolve_image(data_url)

        assert data == MINIMAL_PNG_BYTES
        assert len(data) > 0

    def test_resolve_data_url_jpg(self):
        """解析 JPEG data URL."""
        engine = VisionEngine()
        data_url = f"data:image/jpeg;base64,{MINIMAL_PNG_BASE64}"
        data = engine._resolve_image(data_url)

        assert data == MINIMAL_PNG_BYTES

    def test_resolve_data_url_invalid_base64(self):
        """解析无效的 base64 data URL 抛出异常."""
        engine = VisionEngine()
        data_url = "data:image/png;base64,not-valid-base64!!!"
        with pytest.raises((ValueError, RuntimeError)):
            engine._resolve_image(data_url)

    def test_resolve_data_url_missing_base64_marker(self):
        """解析缺少 ;base64, 标记的 data URL."""
        engine = VisionEngine()
        data_url = "data:image/png,abc123"
        with pytest.raises((ValueError, RuntimeError)):
            engine._resolve_image(data_url)

    def test_resolve_local_file_exists(self):
        """解析存在的本地文件."""
        engine = VisionEngine()
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(MINIMAL_PNG_BYTES)
            f.flush()
            temp_path = f.name

        try:
            data = engine._resolve_image(temp_path)
            assert data == MINIMAL_PNG_BYTES
        finally:
            os.unlink(temp_path)

    def test_resolve_local_file_not_found(self):
        """解析不存在的本地文件抛出异常."""
        engine = VisionEngine()
        with pytest.raises((ValueError, RuntimeError, FileNotFoundError)):
            engine._resolve_image("/nonexistent/path/image.png")

    def test_resolve_local_file_is_directory(self):
        """解析目录路径抛出异常."""
        engine = VisionEngine()
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises((ValueError, RuntimeError)):
                engine._resolve_image(tmpdir)

    def test_resolve_http_url_mock(self):
        """解析 HTTP URL (mock)."""
        engine = VisionEngine()
        mock_response = MagicMock()
        mock_response.content = MINIMAL_PNG_BYTES
        mock_response.raise_for_status = MagicMock()

        with patch("httpx.get", return_value=mock_response):
            data = engine._resolve_image("https://example.com/image.png")

        assert data == MINIMAL_PNG_BYTES

    def test_resolve_http_url_timeout(self):
        """解析 HTTP URL 超时."""
        import httpx

        engine = VisionEngine()
        with patch("httpx.get", side_effect=httpx.TimeoutException("timed out")):
            with pytest.raises(RuntimeError, match="timed out"):
                engine._resolve_image("https://example.com/slow.png")

    def test_resolve_http_url_redirect(self):
        """解析 HTTP URL (跟随重定向)."""
        engine = VisionEngine()
        mock_response = MagicMock()
        mock_response.content = MINIMAL_PNG_BYTES
        mock_response.raise_for_status = MagicMock()

        with patch("httpx.get", return_value=mock_response):
            data = engine._resolve_image("http://example.com/redirect.png")

        assert data == MINIMAL_PNG_BYTES


# ============================================================================
# 3. TestVisionTool — 工具接口 (12 测试)
# ============================================================================


class TestVisionTool:
    """视觉分析工具接口测试."""

    def test_execute_success_data_url(self):
        """成功执行分析(data URL)."""
        engine = VisionEngine()
        tool = VisionTool(engine)
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"

        result = tool.execute({"image_url": data_url})

        assert result["status"] == "completed"
        assert "description" in result
        assert "confidence" in result
        assert "image_url" in result
        assert result["image_url"] == data_url
        assert isinstance(result["model"], str)
        assert "analyzed_at" in result

    def test_execute_with_question(self):
        """带问题的执行."""
        engine = VisionEngine()
        tool = VisionTool(engine)
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"

        result = tool.execute({
            "image_url": data_url,
            "question": "描述这张图片",
        })

        assert result["status"] == "completed"
        assert result["question"] == "描述这张图片"

    def test_execute_missing_image_url(self):
        """缺少 image_url 参数返回错误."""
        engine = VisionEngine()
        tool = VisionTool(engine)
        result = tool.execute({})

        assert result["status"] == "error"
        assert "image_url" in result["error"]

    def test_execute_empty_image_url(self):
        """空 image_url 返回错误."""
        engine = VisionEngine()
        tool = VisionTool(engine)
        result = tool.execute({"image_url": ""})

        assert result["status"] == "error"
        assert "image_url" in result["error"]

    def test_execute_whitespace_image_url(self):
        """空白 image_url 返回错误."""
        engine = VisionEngine()
        tool = VisionTool(engine)
        result = tool.execute({"image_url": "   "})

        assert result["status"] == "error"

    def test_execute_none_image_url(self):
        """None image_url 返回错误."""
        engine = VisionEngine()
        tool = VisionTool(engine)
        result = tool.execute({"image_url": None})

        assert result["status"] == "error"

    def test_execute_returns_iso_timestamp(self):
        """返回 ISO 格式时间戳."""
        engine = VisionEngine()
        tool = VisionTool(engine)
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"

        result = tool.execute({"image_url": data_url})

        # 验证时间戳可以解析
        parsed = datetime.fromisoformat(result["analyzed_at"])
        assert isinstance(parsed, datetime)

    def test_execute_returns_confidence(self):
        """返回置信度值."""
        engine = VisionEngine()
        tool = VisionTool(engine)
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"

        result = tool.execute({"image_url": data_url})

        assert 0.0 <= result["confidence"] <= 1.0

    def test_execute_returns_mock_model(self):
        """模拟模式返回 mock 模型名."""
        engine = VisionEngine()
        tool = VisionTool(engine)
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"

        result = tool.execute({"image_url": data_url})

        assert result["model"] == VisionEngine.MOCK_MODEL

    def test_execute_http_url_mock(self):
        """HTTP URL 执行(mock)."""
        engine = VisionEngine()
        tool = VisionTool(engine)
        mock_response = MagicMock()
        mock_response.content = MINIMAL_PNG_BYTES
        mock_response.raise_for_status = MagicMock()

        with patch("httpx.get", return_value=mock_response):
            result = tool.execute({
                "image_url": "https://example.com/image.png",
            })

        assert result["status"] == "completed"

    def test_execute_local_file(self):
        """本地文件执行."""
        engine = VisionEngine()
        tool = VisionTool(engine)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(MINIMAL_PNG_BYTES)
            f.flush()
            temp_path = f.name

        try:
            result = tool.execute({"image_url": temp_path})
            assert result["status"] == "completed"
        finally:
            os.unlink(temp_path)

    def test_execute_description_not_empty(self):
        """分析描述不为空."""
        engine = VisionEngine()
        tool = VisionTool(engine)
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"

        result = tool.execute({"image_url": data_url})

        assert len(result["description"]) > 10


# ============================================================================
# 4. TestVisionHistory — 历史记录 (8 测试)
# ============================================================================


class TestVisionHistory:
    """视觉分析历史记录测试."""

    def test_history_empty_initial(self):
        """初始历史为空."""
        engine = VisionEngine()
        assert engine.get_history() == []

    def test_history_after_analyze(self):
        """分析后历史包含记录."""
        engine = VisionEngine()
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        engine.analyze(data_url)

        history = engine.get_history()
        assert len(history) == 1
        assert history[0].image_url == data_url

    def test_history_multiple_analyses(self):
        """多次分析后历史累积."""
        engine = VisionEngine()
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"

        engine.analyze(data_url, question="问题1")
        engine.analyze(data_url, question="问题2")
        engine.analyze(data_url, question="问题3")

        history = engine.get_history()
        assert len(history) == 3

    def test_history_newest_first(self):
        """历史按最新在前排序."""
        engine = VisionEngine()
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"

        engine.analyze(data_url, question="第一个")
        engine.analyze(data_url, question="最后一个")

        history = engine.get_history()
        assert history[0].question == "最后一个"
        assert history[1].question == "第一个"

    def test_history_limit(self):
        """历史限制返回数量."""
        engine = VisionEngine()
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"

        for i in range(10):
            engine.analyze(data_url, question=f"问题{i}")

        history = engine.get_history(limit=3)
        assert len(history) == 3

    def test_history_default_limit(self):
        """默认历史限制为 20."""
        engine = VisionEngine()
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"

        for i in range(25):
            engine.analyze(data_url, question=f"问题{i}")

        history = engine.get_history()
        assert len(history) == 20

    def test_history_limit_zero(self):
        """历史限制为零返回空列表."""
        engine = VisionEngine()
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        engine.analyze(data_url)

        history = engine.get_history(limit=0)
        assert history == []

    def test_clear_history(self):
        """清空历史记录."""
        engine = VisionEngine()
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        engine.analyze(data_url)
        engine.analyze(data_url)

        assert len(engine.get_history()) == 2

        engine.clear_history()
        assert engine.get_history() == []


# ============================================================================
# 5. TestWebSearchTool — 网络搜索工具 (12 测试)
# ============================================================================


class TestWebSearchToolWrapper:
    """WebSearchTool 包装器测试."""

    def test_create_default(self):
        """创建默认搜索工具."""
        tool = WebSearchTool()
        assert tool._engine is None
        assert tool._lazy_engine is None

    def test_create_with_engine(self):
        """带引擎创建搜索工具."""
        mock_engine = MagicMock()
        tool = WebSearchTool(engine=mock_engine)
        assert tool._engine == mock_engine

    def test_execute_missing_query(self):
        """缺少 query 参数返回错误."""
        tool = WebSearchTool()
        result = tool.execute({})

        assert result["status"] == "error"
        assert "query" in result["error"]

    def test_execute_empty_query(self):
        """空 query 参数返回错误."""
        tool = WebSearchTool()
        result = tool.execute({"query": ""})

        assert result["status"] == "error"

    def test_execute_whitespace_query(self):
        """空白 query 返回错误."""
        tool = WebSearchTool()
        result = tool.execute({"query": "   "})

        assert result["status"] == "error"

    def test_execute_with_q_alias(self):
        """使用 q 别名作为 query."""
        tool = WebSearchTool()
        mock_engine = MagicMock()
        mock_engine.search.return_value = [
            {"title": "Test", "url": "https://example.com", "snippet": "Test snippet"}
        ]
        tool = WebSearchTool(engine=mock_engine)

        result = tool.execute({"q": "test"})

        assert result["status"] == "completed"
        assert result["query"] == "test"

    def test_execute_success_format(self):
        """成功返回标准格式."""
        mock_engine = MagicMock()
        mock_engine.search.return_value = [
            {"title": "Result 1", "url": "https://a.com", "snippet": "Snippet 1"},
            {"title": "Result 2", "url": "https://b.com", "snippet": "Snippet 2"},
        ]
        tool = WebSearchTool(engine=mock_engine)

        result = tool.execute({"query": "test"})

        assert result["status"] == "completed"
        assert result["query"] == "test"
        assert result["count"] == 2
        assert len(result["results"]) == 2
        assert result["results"][0]["position"] == 1
        assert result["results"][1]["position"] == 2

    def test_execute_max_results_limit(self):
        """max_results 参数限制结果数量."""
        mock_engine = MagicMock()

        def mock_search(query, num_results=5):
            # 模拟引擎根据 num_results 限制返回
            all_results = [
                {"title": f"Result {i}", "url": f"https://{i}.com", "snippet": ""}
                for i in range(20)
            ]
            return all_results[:num_results]

        mock_engine.search.side_effect = mock_search
        tool = WebSearchTool(engine=mock_engine)

        result = tool.execute({"query": "test", "max_results": 3})

        assert result["count"] == 3
        assert len(result["results"]) == 3

    def test_execute_limit_clamping(self):
        """max_results 钳制在 1-15 之间."""
        mock_engine = MagicMock()
        mock_engine.search.return_value = [
            {"title": "R1", "url": "https://1.com", "snippet": ""},
        ]
        tool = WebSearchTool(engine=mock_engine)

        # max_results=100 应钳制为 15
        result = tool.execute({"query": "test", "max_results": 100})
        mock_engine.search.assert_called_with("test", num_results=15)

    def test_execute_error_handling(self):
        """引擎抛出异常返回错误格式."""
        mock_engine = MagicMock()
        mock_engine.search.side_effect = RuntimeError("network error")
        tool = WebSearchTool(engine=mock_engine)

        result = tool.execute({"query": "test"})

        assert result["status"] == "error"
        assert "network error" in result["error"]

    def test_search_convenience_method(self):
        """search() 便捷方法."""
        mock_engine = MagicMock()
        mock_engine.search.return_value = [
            {"title": "R1", "url": "https://1.com", "snippet": ""}
        ]
        tool = WebSearchTool(engine=mock_engine)

        results = tool.search("test", max_results=3)

        mock_engine.search.assert_called_with("test", num_results=3)
        assert results == [{"title": "R1", "url": "https://1.com", "snippet": ""}]

    def test_lazy_engine_initialization(self):
        """延迟初始化引擎."""
        tool = WebSearchTool()
        engine = tool._get_engine()

        assert engine is not None
        # 再次获取应返回同一个实例
        assert tool._get_engine() is engine


# ============================================================================
# 6. TestWebExtractTool — 网页提取工具 (10 测试)
# ============================================================================


class TestWebExtractToolWrapper:
    """WebExtractTool 包装器测试."""

    def test_create_default(self):
        """创建默认提取工具."""
        tool = WebExtractTool()
        assert tool._engine is None

    def test_execute_missing_urls(self):
        """缺少 urls 参数返回错误."""
        tool = WebExtractTool()
        result = tool.execute({})

        assert result["status"] == "error"
        assert "urls" in result["error"]

    def test_execute_empty_urls_list(self):
        """空 urls 列表返回错误."""
        tool = WebExtractTool()
        result = tool.execute({"urls": []})

        assert result["status"] == "error"

    def test_execute_string_url(self):
        """字符串 URL 自动转为列表."""
        mock_engine = MagicMock()
        mock_engine.fetch.return_value = {
            "url": "https://example.com",
            "title": "Example",
            "content": "Test content",
            "length": 12,
        }
        tool = WebExtractTool(engine=mock_engine)

        result = tool.execute({"urls": "https://example.com"})

        assert result["status"] == "completed"
        assert result["count"] == 1
        mock_engine.fetch.assert_called_once()

    def test_execute_multiple_urls(self):
        """多个 URL 批量提取."""
        mock_engine = MagicMock()
        mock_engine.fetch.return_value = {
            "url": "https://example.com",
            "title": "Example",
            "content": "Test content",
            "length": 12,
        }
        tool = WebExtractTool(engine=mock_engine)

        urls = [
            "https://example.com/1",
            "https://example.com/2",
            "https://example.com/3",
        ]
        result = tool.execute({"urls": urls})

        assert result["status"] == "completed"
        assert result["count"] == 3
        assert mock_engine.fetch.call_count == 3

    def test_execute_url_error_handling(self):
        """单个 URL 失败不影响其他."""
        mock_engine = MagicMock()

        def fetch_side_effect(url, **kwargs):
            if "fail" in url:
                raise RuntimeError("Connection failed")
            return {
                "url": url,
                "title": "OK",
                "content": "Content",
                "length": 7,
            }

        mock_engine.fetch.side_effect = fetch_side_effect
        tool = WebExtractTool(engine=mock_engine)

        result = tool.execute({
            "urls": ["https://ok.com", "https://fail.com", "https://ok2.com"]
        })

        assert result["status"] == "completed"
        assert result["count"] == 3
        # 失败的 URL 应该有 error 字段
        assert "error" in result["results"][1]

    def test_execute_max_five_urls(self):
        """最多处理 5 个 URL."""
        mock_engine = MagicMock()
        mock_engine.fetch.return_value = {
            "url": "https://example.com",
            "title": "Example",
            "content": "Content",
            "length": 7,
        }
        tool = WebExtractTool(engine=mock_engine)

        urls = [f"https://example.com/{i}" for i in range(10)]
        result = tool.execute({"urls": urls})

        assert result["count"] == 5
        assert mock_engine.fetch.call_count == 5

    def test_execute_with_max_length(self):
        """max_length 参数传递给引擎."""
        mock_engine = MagicMock()
        mock_engine.fetch.return_value = {
            "url": "https://example.com",
            "title": "Example",
            "content": "Content",
            "length": 7,
        }
        tool = WebExtractTool(engine=mock_engine)

        result = tool.execute({
            "urls": ["https://example.com"],
            "max_length": 500,
        })

        assert result["status"] == "completed"
        mock_engine.fetch.assert_called_with(
            "https://example.com", max_length=500
        )

    def test_execute_whitespace_urls_filtered(self):
        """空白 URL 被过滤."""
        tool = WebExtractTool()
        result = tool.execute({"urls": ["  ", ""]})

        assert result["status"] == "error"
        assert "为空" in result["error"]

    def test_extract_convenience_method(self):
        """extract() 便捷方法."""
        mock_engine = MagicMock()
        mock_engine.fetch.return_value = {
            "url": "https://example.com",
            "title": "Example",
            "content": "Content",
            "length": 7,
        }
        tool = WebExtractTool(engine=mock_engine)

        result = tool.extract("https://example.com")

        assert result["title"] == "Example"


# ============================================================================
# 7. TestWebSummarizeTool — 网页摘要工具 (8 测试)
# ============================================================================


class TestWebSummarizeToolWrapper:
    """WebSummarizeTool 包装器测试."""

    def test_create_default(self):
        """创建默认摘要工具."""
        tool = WebSummarizeTool()
        assert tool._extract_tool is None

    def test_execute_missing_urls(self):
        """缺少 urls 参数返回错误."""
        tool = WebSummarizeTool()
        result = tool.execute({})

        assert result["status"] == "error"
        assert "urls" in result["error"]

    def test_execute_empty_urls(self):
        """空 urls 返回错误."""
        tool = WebSummarizeTool()
        result = tool.execute({"urls": []})

        assert result["status"] == "error"

    def test_execute_string_url(self):
        """字符串 URL 自动转为列表."""
        mock_extract = MagicMock()
        mock_extract.execute.return_value = {
            "status": "completed",
            "results": [
                {
                    "url": "https://example.com",
                    "title": "Example",
                    "content": "This is a test. This is another sentence. And a third one.",
                    "length": 70,
                }
            ],
        }
        tool = WebSummarizeTool(extract_tool=mock_extract)

        result = tool.execute({"urls": "https://example.com"})

        assert result["status"] == "completed"
        assert result["count"] == 1
        assert "summary" in result["results"][0]

    def test_execute_multiple_urls(self):
        """多个 URL 批量摘要."""
        mock_extract = MagicMock()
        mock_extract.execute.return_value = {
            "status": "completed",
            "results": [
                {
                    "url": f"https://example{i}.com",
                    "title": f"Page {i}",
                    "content": f"Content for page {i}. This is more text for page {i}.",
                    "length": 50,
                }
                for i in range(3)
            ],
        }
        tool = WebSummarizeTool(extract_tool=mock_extract)

        result = tool.execute({"urls": ["https://example.com", "https://other.com"]})

        assert result["status"] == "completed"
        assert result["count"] == 3

    def test_execute_summary_length(self):
        """摘要长度受 max_length 控制."""
        text = ". ".join(f"This is sentence number {i}" for i in range(100))
        tool = WebSummarizeTool()

        summary = tool.summarize(text, max_length=50)

        assert len(summary) <= 55  # 加上省略号

    def test_execute_empty_text_summary(self):
        """空文本摘要返回空字符串."""
        tool = WebSummarizeTool()
        summary = tool.summarize("")

        assert summary == ""

    def test_execute_extract_error_propagates(self):
        """提取错误传递到结果."""
        mock_extract = MagicMock()
        mock_extract.execute.return_value = {
            "status": "completed",
            "results": [
                {
                    "url": "https://example.com",
                    "title": "Example",
                    "content": "",
                    "error": "Connection failed",
                }
            ],
        }
        tool = WebSummarizeTool(extract_tool=mock_extract)

        result = tool.execute({"urls": ["https://example.com"]})

        assert result["status"] == "completed"
        assert "error" in result["results"][0]


# ============================================================================
# 8. TestEdgeCases — 边界情况 (8 测试)
# ============================================================================


class TestEdgeCases:
    """边界情况测试."""

    def test_vision_invalid_data_url_format(self):
        """无效 data URL 格式处理."""
        engine = VisionEngine()
        tool = VisionTool(engine)

        result = tool.execute({"image_url": "data:invalid"})

        assert result["status"] == "error"

    def test_vision_http_timeout(self):
        """HTTP 请求超时处理."""
        import httpx

        engine = VisionEngine()
        tool = VisionTool(engine)

        with patch("httpx.get", side_effect=httpx.TimeoutException("timed out")):
            result = tool.execute({
                "image_url": "https://example.com/slow.png",
            })

        assert result["status"] == "error"

    def test_vision_http_error_status(self):
        """HTTP 错误状态码处理."""
        import httpx

        engine = VisionEngine()
        tool = VisionTool(engine)

        mock_response = MagicMock()
        mock_response.status_code = 404

        with patch(
            "httpx.get",
            side_effect=httpx.HTTPStatusError(
                "404 Not Found", request=MagicMock(), response=mock_response
            ),
        ):
            result = tool.execute({
                "image_url": "https://example.com/notfound.png",
            })

        assert result["status"] == "error"

    def test_web_search_engine_exception(self):
        """搜索引擎异常处理."""
        mock_engine = MagicMock()
        mock_engine.search.side_effect = Exception("Unexpected error")
        tool = WebSearchTool(engine=mock_engine)

        result = tool.execute({"query": "test"})

        assert result["status"] == "error"
        assert "搜索执行失败" in result["error"]

    def test_web_extract_all_fail(self):
        """所有 URL 都提取失败."""
        mock_engine = MagicMock()
        mock_engine.fetch.side_effect = RuntimeError("All failed")
        tool = WebExtractTool(engine=mock_engine)

        result = tool.execute({"urls": ["https://fail1.com", "https://fail2.com"]})

        assert result["status"] == "completed"
        assert result["count"] == 2
        assert all("error" in r for r in result["results"])

    def test_web_summarize_empty_content(self):
        """摘要内容为空时."""
        mock_extract = MagicMock()
        mock_extract.execute.return_value = {
            "status": "completed",
            "results": [
                {
                    "url": "https://example.com",
                    "title": "Empty Page",
                    "content": "",
                    "length": 0,
                }
            ],
        }
        tool = WebSummarizeTool(extract_tool=mock_extract)

        result = tool.execute({"urls": ["https://example.com"]})

        assert result["status"] == "completed"
        assert result["results"][0]["summary"] == ""

    def test_vision_api_fallback_to_mock(self):
        """API 引擎调用失败时回退到模拟模式."""
        engine = VisionEngine(
            api_url="https://api.example.com",
            api_key="test-key",
        )
        tool = VisionTool(engine)

        mock_api_response = MagicMock()
        mock_api_response.content = MINIMAL_PNG_BYTES
        mock_api_response.raise_for_status = MagicMock()

        mock_post_error = MagicMock()
        mock_post_error.raise_for_status.side_effect = Exception("API error")

        with patch("httpx.get", return_value=mock_api_response):
            with patch("httpx.post", return_value=mock_post_error):
                result = tool.execute({
                    "image_url": f"data:image/png;base64,{MINIMAL_PNG_BASE64}",
                })

        assert result["status"] == "completed"

    def test_summarize_split_sentences(self):
        """句子分割支持中英文."""
        tool = WebSummarizeTool()

        text = "这是第一句话。这是第二句话！This is English? Another one!"
        sentences = tool._split_sentences(text)

        assert len(sentences) >= 3
        assert any("第一" in s for s in sentences)
        assert any("English" in s for s in sentences)
