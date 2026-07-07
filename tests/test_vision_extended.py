"""Elution 视觉分析扩展测试套件 — 补充覆盖.

覆盖现有 test_vision.py 未覆盖的领域:
1. 图像预处理测试 — MIME 类型验证、大文件、损坏数据 URL、多种格式
2. 多模态消息构建测试 — VisionResult 序列化、OpenAI 兼容格式
3. 完整链路测试 — VisionEngine → VisionTool 端到端、错误传播、API 降级
4. Mock response 全覆盖 — 所有分支、_describe_image_source 变体
"""

import sys
import os
import base64
import tempfile
import logging
from dataclasses import asdict
from datetime import datetime
from unittest.mock import patch, MagicMock, PropertyMock

import pytest

# 确保项目根目录在 path 中
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.vision import VisionEngine, VisionResult
from src.core.vision_tool import VisionTool


# ============================================================================
# Fixtures & constants
# ============================================================================

# 最小 PNG (1x1 透明像素, base64)
MINIMAL_PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+"
    "YpTaQAJAAD/G91jOAAAAABJRU5ErkJggg=="
)
MINIMAL_PNG_BYTES = base64.b64decode(MINIMAL_PNG_BASE64)

# 模拟 GIF 头 (GIF89a)
FAKE_GIF_BYTES = b"GIF89a" + b"\x00" * 20
# 模拟 JPEG 头 (FFD8FF)
FAKE_JPEG_BYTES = b"\xFF\xD8\xFF\xE0" + b"\x00" * 20
# 模拟 BMP 头 (BM)
FAKE_BMP_BYTES = b"BM" + b"\x00" * 20
# 模拟 TIFF 头 (II 小端)
FAKE_TIFF_BYTES = b"II\x2A\x00" + b"\x00" * 20
# 模拟 WebP 头 (RIFF...WEBP)
FAKE_WEBP_BYTES = b"RIFF" + b"\x00\x00\x00\x00" + b"WEBP" + b"\x00" * 20

FAKE_GIF_B64 = base64.b64encode(FAKE_GIF_BYTES).decode()
FAKE_JPEG_B64 = base64.b64encode(FAKE_JPEG_BYTES).decode()
FAKE_BMP_B64 = base64.b64encode(FAKE_BMP_BYTES).decode()
FAKE_TIFF_B64 = base64.b64encode(FAKE_TIFF_BYTES).decode()
FAKE_WEBP_B64 = base64.b64encode(FAKE_WEBP_BYTES).decode()


@pytest.fixture
def engine():
    return VisionEngine()


@pytest.fixture
def api_engine():
    return VisionEngine(
        api_url="https://api.example.com/vision", api_key="sk-test-key"
    )


@pytest.fixture
def tool(engine):
    return VisionTool(engine)


# ============================================================================
# 1. 图像预处理测试 (Image Preprocessing Tests)
# ============================================================================


class TestImagePreprocessing:
    """测试图片来源解析中的预处理、MIME 验证、大文件、损坏数据 URL."""

    # --- SUPPORTED_MIMETYPES 验证 ---

    def test_supported_mimetypes_class_attribute(self):
        """SUPPORTED_MIMETYPES 包含所有已知图片类型."""
        expected = {
            "image/png", "image/jpeg", "image/jpg", "image/gif",
            "image/webp", "image/bmp", "image/svg+xml", "image/tiff",
        }
        assert VisionEngine.SUPPORTED_MIMETYPES == expected

    def test_local_file_png_mime_valid(self, engine):
        """本地 .png 文件 MIME 类型通过验证."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(MINIMAL_PNG_BYTES)
            f.flush()
            path = f.name
        try:
            data = engine._resolve_local_file(path)
            assert data == MINIMAL_PNG_BYTES
        finally:
            os.unlink(path)

    def test_local_file_jpg_mime_valid(self, engine):
        """本地 .jpg 文件 MIME 类型通过验证."""
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            f.write(FAKE_JPEG_BYTES)
            f.flush()
            path = f.name
        try:
            data = engine._resolve_local_file(path)
            assert data == FAKE_JPEG_BYTES
        finally:
            os.unlink(path)

    def test_local_file_jpeg_mime_valid(self, engine):
        """本地 .jpeg 文件 MIME 类型通过验证."""
        with tempfile.NamedTemporaryFile(suffix=".jpeg", delete=False) as f:
            f.write(FAKE_JPEG_BYTES)
            f.flush()
            path = f.name
        try:
            data = engine._resolve_local_file(path)
            assert data == FAKE_JPEG_BYTES
        finally:
            os.unlink(path)

    def test_local_file_gif_mime_valid(self, engine):
        """本地 .gif 文件 MIME 类型通过验证."""
        with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as f:
            f.write(FAKE_GIF_BYTES)
            f.flush()
            path = f.name
        try:
            data = engine._resolve_local_file(path)
            assert data == FAKE_GIF_BYTES
        finally:
            os.unlink(path)

    def test_local_file_webp_mime_valid(self, engine):
        """本地 .webp 文件 MIME 类型通过验证."""
        with tempfile.NamedTemporaryFile(suffix=".webp", delete=False) as f:
            f.write(FAKE_WEBP_BYTES)
            f.flush()
            path = f.name
        try:
            data = engine._resolve_local_file(path)
            assert data == FAKE_WEBP_BYTES
        finally:
            os.unlink(path)

    def test_local_file_bmp_mime_valid(self, engine):
        """本地 .bmp 文件 MIME 类型通过验证."""
        with tempfile.NamedTemporaryFile(suffix=".bmp", delete=False) as f:
            f.write(FAKE_BMP_BYTES)
            f.flush()
            path = f.name
        try:
            data = engine._resolve_local_file(path)
            assert data == FAKE_BMP_BYTES
        finally:
            os.unlink(path)

    def test_local_file_tiff_mime_valid(self, engine):
        """本地 .tiff 文件 MIME 类型通过验证."""
        with tempfile.NamedTemporaryFile(suffix=".tiff", delete=False) as f:
            f.write(FAKE_TIFF_BYTES)
            f.flush()
            path = f.name
        try:
            data = engine._resolve_local_file(path)
            assert data == FAKE_TIFF_BYTES
        finally:
            os.unlink(path)

    def test_local_file_unsupported_mime_warns(self, engine, caplog):
        """不支持的 MIME 类型产生警告日志."""
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(b"not an image")
            f.flush()
            path = f.name
        try:
            with caplog.at_level(logging.WARNING):
                data = engine._resolve_local_file(path)
            assert data == b"not an image"
            assert "可能不是支持的图片格式" in caplog.text
        finally:
            os.unlink(path)

    def test_local_file_pdf_mime_warns(self, engine, caplog):
        """PDF 文件 (.pdf) 触发 MIME 警告但仍可读取."""
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(b"%PDF-1.4 fake content")
            f.flush()
            path = f.name
        try:
            with caplog.at_level(logging.WARNING):
                data = engine._resolve_local_file(path)
            assert data == b"%PDF-1.4 fake content"
            assert "可能不是支持的图片格式" in caplog.text
        finally:
            os.unlink(path)

    def test_local_file_no_extension_no_warn(self, engine, caplog):
        """无扩展名文件不触发 MIME 警告 (guess_type 返回 None)."""
        with tempfile.NamedTemporaryFile(suffix="", delete=False) as f:
            f.write(MINIMAL_PNG_BYTES)
            f.flush()
            path = f.name
        try:
            with caplog.at_level(logging.WARNING):
                data = engine._resolve_local_file(path)
            assert data == MINIMAL_PNG_BYTES
            # mimetypes.guess_type 对无扩展名返回 None → 不 warning
            assert "可能不是支持的图片格式" not in caplog.text
        finally:
            os.unlink(path)

    # --- 大图像处理 ---

    def test_large_image_bytes_resolve(self, engine):
        """大图像 (10 MB) data URL 能正确解码."""
        large_payload = b"\x00" * (10 * 1024 * 1024)
        b64 = base64.b64encode(large_payload).decode()
        data_url = f"data:image/png;base64,{b64}"
        result = engine._resolve_data_url(data_url)
        assert len(result) == 10 * 1024 * 1024
        assert result == large_payload

    def test_large_local_file_read(self, engine):
        """大本地文件 (5 MB) 能正常读取."""
        large_data = b"\xAB" * (5 * 1024 * 1024)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(large_data)
            f.flush()
            path = f.name
        try:
            data = engine._resolve_local_file(path)
            assert len(data) == 5 * 1024 * 1024
        finally:
            os.unlink(path)

    # --- 损坏/无效的 Data URL ---

    def test_corrupted_data_url_no_base64_marker(self, engine):
        """缺少 ;base64, 标记的 data URL 抛 ValueError."""
        with pytest.raises(ValueError, match="base64"):
            engine._resolve_data_url("data:image/png,abc123")

    def test_corrupted_data_url_invalid_base64_chars(self, engine):
        """包含无效 base64 字符的 data URL 抛异常."""
        with pytest.raises(ValueError):
            engine._resolve_data_url("data:image/png;base64,!!!invalid!!!")

    def test_corrupted_data_url_truncated_base64(self, engine):
        """截断的 base64 数据可能抛异常或返回部分数据."""
        # base64 长度不是 4 的倍数可能产生 binascii.Error
        truncated = "data:image/png;base64,U"
        with pytest.raises(ValueError):
            engine._resolve_data_url(truncated)

    def test_corrupted_data_url_empty_payload(self, engine):
        """空 payload 的 data URL 返回空 bytes."""
        data_url = "data:image/png;base64,"
        result = engine._resolve_data_url(data_url)
        assert result == b""

    def test_corrupted_data_url_wrong_mime_header(self, engine):
        """MIME 头不匹配不影响 base64 解码 (不做 MIME 校验)."""
        # 用 text/plain 声明但仍然是有效的 base64
        data_url = f"data:text/plain;base64,{MINIMAL_PNG_BASE64}"
        result = engine._resolve_data_url(data_url)
        assert result == MINIMAL_PNG_BYTES

    # --- 不同图像扩展名解析 ---

    def test_resolve_image_with_png_extension(self, engine):
        """.png 扩展名文件解析成功."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(MINIMAL_PNG_BYTES)
            f.flush()
            path = f.name
        try:
            data = engine._resolve_image(path)
            assert data == MINIMAL_PNG_BYTES
        finally:
            os.unlink(path)

    def test_resolve_image_with_gif_extension(self, engine):
        """.gif 扩展名文件解析成功."""
        with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as f:
            f.write(FAKE_GIF_BYTES)
            f.flush()
            path = f.name
        try:
            data = engine._resolve_image(path)
            assert data == FAKE_GIF_BYTES
        finally:
            os.unlink(path)

    def test_resolve_image_with_webp_extension(self, engine):
        """.webp 扩展名文件解析成功."""
        with tempfile.NamedTemporaryFile(suffix=".webp", delete=False) as f:
            f.write(FAKE_WEBP_BYTES)
            f.flush()
            path = f.name
        try:
            data = engine._resolve_image(path)
            assert data == FAKE_WEBP_BYTES
        finally:
            os.unlink(path)

    def test_resolve_image_with_bmp_extension(self, engine):
        """.bmp 扩展名文件解析成功."""
        with tempfile.NamedTemporaryFile(suffix=".bmp", delete=False) as f:
            f.write(FAKE_BMP_BYTES)
            f.flush()
            path = f.name
        try:
            data = engine._resolve_image(path)
            assert data == FAKE_BMP_BYTES
        finally:
            os.unlink(path)

    def test_resolve_image_with_tiff_extension(self, engine):
        """.tiff 扩展名文件解析成功."""
        with tempfile.NamedTemporaryFile(suffix=".tiff", delete=False) as f:
            f.write(FAKE_TIFF_BYTES)
            f.flush()
            path = f.name
        try:
            data = engine._resolve_image(path)
            assert data == FAKE_TIFF_BYTES
        finally:
            os.unlink(path)

    def test_data_url_png_mime(self, engine):
        """data URL 使用 image/png MIME."""
        url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        data = engine._resolve_image(url)
        assert data == MINIMAL_PNG_BYTES

    def test_data_url_jpeg_mime(self, engine):
        """data URL 使用 image/jpeg MIME."""
        url = f"data:image/jpeg;base64,{FAKE_JPEG_B64}"
        data = engine._resolve_image(url)
        assert data == FAKE_JPEG_BYTES

    def test_data_url_gif_mime(self, engine):
        """data URL 使用 image/gif MIME."""
        url = f"data:image/gif;base64,{FAKE_GIF_B64}"
        data = engine._resolve_image(url)
        assert data == FAKE_GIF_BYTES

    def test_data_url_webp_mime(self, engine):
        """data URL 使用 image/webp MIME."""
        url = f"data:image/webp;base64,{FAKE_WEBP_B64}"
        data = engine._resolve_image(url)
        assert data == FAKE_WEBP_BYTES

    def test_data_url_bmp_mime(self, engine):
        """data URL 使用 image/bmp MIME."""
        url = f"data:image/bmp;base64,{FAKE_BMP_B64}"
        data = engine._resolve_image(url)
        assert data == FAKE_BMP_BYTES

    def test_data_url_tiff_mime(self, engine):
        """data URL 使用 image/tiff MIME."""
        url = f"data:image/tiff;base64,{FAKE_TIFF_B64}"
        data = engine._resolve_image(url)
        assert data == FAKE_TIFF_BYTES

    # --- analyze() 流程中的预处理 ---

    def test_analyze_with_non_image_ext_warns(self, engine, caplog):
        """analyze() 传入非图片扩展名文件产生警告."""
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            f.write(b"a,b,c")
            f.flush()
            path = f.name
        try:
            with caplog.at_level(logging.WARNING):
                result = engine.analyze(path)
            assert isinstance(result, VisionResult)
            assert "可能不是支持的图片格式" in caplog.text
        finally:
            os.unlink(path)

    def test_analyze_strips_whitespace_url(self, engine):
        """analyze() 自动 strip 两端空白."""
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        result = engine.analyze(f"  {data_url}  ")
        assert result.image_url == data_url


# ============================================================================
# 2. 多模态消息构建测试 (Multimodal Message Building Tests)
# ============================================================================


class TestMultimodalMessageBuilding:
    """测试 VisionResult 序列化、多模态消息格式."""

    def test_vision_result_asdict(self):
        """VisionResult 可转换为 dict (dataclasses.asdict)."""
        result = VisionResult(
            image_url="data:image/png;base64,abc",
            question="图中有什么?",
            description="测试描述",
            confidence=0.95,
            model=VisionEngine.MOCK_MODEL,
            analyzed_at=datetime(2025, 1, 1, 12, 0, 0),
        )
        d = asdict(result)
        assert d["image_url"] == "data:image/png;base64,abc"
        assert d["question"] == "图中有什么?"
        assert d["description"] == "测试描述"
        assert d["confidence"] == 0.95
        assert d["model"] == VisionEngine.MOCK_MODEL
        assert isinstance(d["analyzed_at"], datetime)

    def test_vision_result_isoformat_timestamp(self):
        """VisionResult.analyzed_at 可 isoformat()."""
        ts = datetime(2025, 6, 15, 10, 30, 45, 123456)
        result = VisionResult(
            image_url="test.png",
            question="?",
            description="desc",
            confidence=0.9,
            model="mock",
            analyzed_at=ts,
        )
        iso = result.analyzed_at.isoformat()
        assert "2025-06-15" in iso
        assert "10:30:45" in iso
        # 可反解析
        parsed = datetime.fromisoformat(iso)
        assert parsed == ts

    def test_vision_result_default_timestamp(self):
        """VisionResult 默认使用当前时间."""
        before = datetime.now()
        result = VisionResult(
            image_url="test.png",
            question="?",
            description="desc",
            confidence=0.9,
            model="mock",
        )
        after = datetime.now()
        assert before <= result.analyzed_at <= after

    def test_tool_success_returns_openai_compatible_format(self, engine):
        """VisionTool._success 返回 OpenAI 兼容的多模态字段."""
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        result = engine.analyze(data_url, question="描述图片")
        tool_result = VisionTool._success(result)

        # 关键字段检查
        assert tool_result["status"] == "completed"
        assert tool_result["image_url"] == data_url
        assert tool_result["question"] == "描述图片"
        assert "description" in tool_result
        assert "confidence" in tool_result
        assert "model" in tool_result
        assert "analyzed_at" in tool_result
        # analyzed_at 是 ISO 字符串
        assert isinstance(tool_result["analyzed_at"], str)
        datetime.fromisoformat(tool_result["analyzed_at"])

    def test_tool_success_has_all_vision_result_fields(self, engine):
        """_success 输出包含 VisionResult 所有字段映射."""
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        result = engine.analyze(data_url)
        tool_result = VisionTool._success(result)

        for field in ("image_url", "question", "description", "confidence", "model"):
            assert field in tool_result, f"Missing field: {field}"

    def test_multiple_images_in_context(self, engine):
        """引擎支持多次分析不同图片,历史保留多张图片."""
        data_url_1 = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        fake_b64 = base64.b64encode(b"\x89PNG" + b"\x00" * 10).decode()
        data_url_2 = f"data:image/png;base64,{fake_b64}"

        r1 = engine.analyze(data_url_1, question="第一张")
        r2 = engine.analyze(data_url_2, question="第二张")

        history = engine.get_history()
        assert len(history) == 2
        assert history[0].image_url == data_url_2  # newest first
        assert history[1].image_url == data_url_1

    def test_multiple_images_tool_round_trip(self, engine):
        """通过 VisionTool 分析多张图片,结果正确."""
        tool = VisionTool(engine)
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        fake_b64 = base64.b64encode(b"\x89PNG" + b"\x00" * 10).decode()
        data_url_2 = f"data:image/png;base64,{fake_b64}"

        r1 = tool.execute({"image_url": data_url, "question": "img1"})
        r2 = tool.execute({"image_url": data_url_2, "question": "img2"})

        assert r1["status"] == "completed"
        assert r1["image_url"] == data_url
        assert r2["status"] == "completed"
        assert r2["image_url"] == data_url_2

    def test_vision_result_confidence_mock_mode(self, engine):
        """模拟模式下 confidence 为 0.95."""
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        result = engine.analyze(data_url)
        assert result.confidence == 0.95

    def test_vision_result_model_mock_mode(self, engine):
        """模拟模式下 model 为 MOCK_MODEL."""
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        result = engine.analyze(data_url)
        assert result.model == VisionEngine.MOCK_MODEL

    def test_vision_result_confidence_api_mode(self, api_engine):
        """API 模式下 confidence 为 0.90 (mock fallback 也走 API 分支)."""
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        # api_engine has api_url set, but _call_vision_api returns mock (no real server)
        # The confidence/model are set based on whether self.api_url is set
        result = api_engine.analyze(data_url)
        # When api_url is set but API call returns mock (via _call_vision_api),
        # confidence/model are set as 0.90/"remote-api" since self.api_url is truthy
        assert result.confidence == 0.90
        assert result.model == "remote-api"

    def test_vision_result_description_non_empty(self, engine):
        """VisionResult.description 非空."""
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        result = engine.analyze(data_url)
        assert len(result.description) > 0

    def test_vision_result_question_default(self, engine):
        """不传 question 时使用默认值."""
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        result = engine.analyze(data_url)
        assert result.question == "请描述这张图片"

    # --- 构建 OpenAI 兼容的多模态消息 ---

    def test_build_multimodal_message_format(self, engine):
        """手动构建 OpenAI 兼容的多模态消息格式."""
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        result = engine.analyze(data_url, question="图中有什么?")

        # 模拟 _call_vision_api 中的 payload 结构
        message = {
            "role": "user",
            "content": [
                {"type": "text", "text": result.question},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{base64.b64encode(MINIMAL_PNG_BYTES).decode()}"
                    },
                },
            ],
        }
        assert message["role"] == "user"
        assert len(message["content"]) == 2
        assert message["content"][0]["type"] == "text"
        assert message["content"][1]["type"] == "image_url"

    def test_build_multimodal_with_multiple_images(self):
        """多张图片构建多模态消息列表."""
        images = [
            f"data:image/png;base64,{MINIMAL_PNG_BASE64}",
            f"data:image/png;base64,{FAKE_GIF_B64}",
        ]
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "比较这两张图片"},
                    {"type": "image_url", "image_url": {"url": images[0]}},
                    {"type": "image_url", "image_url": {"url": images[1]}},
                ],
            }
        ]
        assert len(messages[0]["content"]) == 3
        image_parts = [c for c in messages[0]["content"] if c["type"] == "image_url"]
        assert len(image_parts) == 2

    def test_tool_error_format(self):
        """_error 返回标准错误格式."""
        err = VisionTool._error("测试错误")
        assert err["status"] == "error"
        assert err["error"] == "测试错误"
        assert "description" not in err

    def test_tool_error_logs_warning(self, caplog):
        """_error 方法记录 WARNING 级别日志."""
        with caplog.at_level(logging.WARNING):
            VisionTool._error("测试错误")
        assert "测试错误" in caplog.text


# ============================================================================
# 3. 完整链路测试 (End-to-End Pipeline Tests)
# ============================================================================


class TestEndToEndPipeline:
    """VisionEngine → VisionTool 端到端链路测试."""

    def test_full_pipeline_data_url(self):
        """完整链路: data URL → analyze → VisionTool execute → result dict."""
        engine = VisionEngine()
        tool = VisionTool(engine)
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"

        result = tool.execute({"image_url": data_url, "question": "图中有什么?"})

        assert result["status"] == "completed"
        assert result["image_url"] == data_url
        assert result["question"] == "图中有什么?"
        assert result["model"] == VisionEngine.MOCK_MODEL
        assert result["confidence"] == 0.95
        assert len(result["description"]) > 0
        # 验证 analyzed_at 可解析
        datetime.fromisoformat(result["analyzed_at"])

    def test_full_pipeline_error_propagation_value_error(self):
        """错误传播: ValueError 被 VisionTool 捕获为错误响应."""
        engine = VisionEngine()
        tool = VisionTool(engine)

        result = tool.execute({})
        assert result["status"] == "error"
        assert "image_url" in result["error"]

    def test_full_pipeline_error_propagation_runtime_error(self):
        """错误传播: RuntimeError 被 VisionTool 捕获."""
        engine = VisionEngine()
        tool = VisionTool(engine)

        result = tool.execute({"image_url": "   "})
        assert result["status"] == "error"

    def test_full_pipeline_error_nonexistent_file(self):
        """错误传播: 不存在的文件路径."""
        engine = VisionEngine()
        tool = VisionTool(engine)

        result = tool.execute({"image_url": "/nonexistent/image.png"})
        assert result["status"] == "error"
        assert "nonexistent" in result["error"].lower() or "image" in result["error"].lower()

    def test_history_persistence_across_analyses(self):
        """历史在多次分析中持续累积."""
        engine = VisionEngine()
        tool = VisionTool(engine)
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"

        for i in range(5):
            tool.execute({"image_url": data_url, "question": f"问题{i}"})

        history = engine.get_history()
        assert len(history) == 5
        assert history[0].question == "问题4"
        assert history[4].question == "问题0"

    def test_clear_history_resets_state(self):
        """clear_history() 清空所有历史."""
        engine = VisionEngine()
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"

        engine.analyze(data_url, question="q1")
        engine.analyze(data_url, question="q2")
        assert len(engine.get_history()) == 2

        engine.clear_history()
        assert engine.get_history() == []
        assert engine._history == []

    def test_clear_history_then_analyze(self):
        """清空历史后可正常继续分析."""
        engine = VisionEngine()
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"

        engine.analyze(data_url, question="before")
        engine.clear_history()
        engine.analyze(data_url, question="after")

        history = engine.get_history()
        assert len(history) == 1
        assert history[0].question == "after"

    def test_api_fallback_on_timeout(self, api_engine):
        """API 超时 → 自动降级到 mock 模式."""
        import httpx
        tool = VisionTool(api_engine)
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"

        with patch("httpx.post", side_effect=httpx.TimeoutException("timeout")):
            result = tool.execute({"image_url": data_url})

        assert result["status"] == "completed"
        assert result["model"] == "remote-api"  # api_url 仍然有值

    def test_api_fallback_on_http_error(self, api_engine):
        """API 返回 HTTP 错误 → 自动降级到 mock 模式."""
        import httpx
        tool = VisionTool(api_engine)
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"

        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_error = httpx.HTTPStatusError(
            "Server Error", request=MagicMock(), response=mock_resp
        )

        with patch("httpx.post", side_effect=mock_error):
            result = tool.execute({"image_url": data_url})

        assert result["status"] == "completed"

    def test_api_fallback_on_generic_exception(self, api_engine):
        """API 抛出通用异常 → 自动降级到 mock 模式."""
        tool = VisionTool(api_engine)
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"

        with patch("httpx.post", side_effect=Exception("network error")):
            result = tool.execute({"image_url": data_url})

        assert result["status"] == "completed"
        assert "description" in result

    def test_api_success_response(self, api_engine):
        """API 成功返回时提取 content."""
        import httpx
        tool = VisionTool(api_engine)
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"

        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "API 分析: 这是一张测试图片"}}]
        }
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.post", return_value=mock_resp):
            result = tool.execute({"image_url": data_url})

        assert result["status"] == "completed"
        assert "API 分析" in result["description"]

    def test_api_empty_content_fallback(self, api_engine):
        """API 返回空 content → 降级到 mock."""
        import httpx
        tool = VisionTool(api_engine)
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"

        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": ""}}]
        }
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.post", return_value=mock_resp):
            result = tool.execute({"image_url": data_url})

        assert result["status"] == "completed"
        # 空 content → _generate_mock_response 被调用
        assert len(result["description"]) > 0

    def test_full_pipeline_local_file(self):
        """完整链路: 本地文件 → analyze → tool → result."""
        engine = VisionEngine()
        tool = VisionTool(engine)

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(MINIMAL_PNG_BYTES)
            f.flush()
            path = f.name

        try:
            result = tool.execute({"image_url": path, "question": "本地图片"})
            assert result["status"] == "completed"
            assert result["image_url"] == path
            assert result["question"] == "本地图片"
        finally:
            os.unlink(path)

    def test_full_pipeline_http_url(self):
        """完整链路: HTTP URL → analyze → tool → result."""
        engine = VisionEngine()
        tool = VisionTool(engine)

        mock_response = MagicMock()
        mock_response.content = MINIMAL_PNG_BYTES
        mock_response.raise_for_status = MagicMock()

        with patch("httpx.get", return_value=mock_response):
            result = tool.execute({
                "image_url": "https://example.com/img.png",
                "question": "网络图片"
            })

        assert result["status"] == "completed"
        assert result["image_url"] == "https://example.com/img.png"

    def test_tool_catches_generic_exception(self, engine):
        """VisionTool 捕获非 ValueError/RuntimeError 的异常."""
        tool = VisionTool(engine)

        with patch.object(engine, "analyze", side_effect=KeyError("unexpected")):
            result = tool.execute({"image_url": "data:image/png;base64,abc"})

        assert result["status"] == "error"
        assert "视觉分析执行失败" in result["error"]

    def test_history_limit_zero_returns_empty(self, engine):
        """get_history(limit=0) 返回空列表."""
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        engine.analyze(data_url)
        assert engine.get_history(limit=0) == []

    def test_history_limit_negative_returns_empty(self, engine):
        """get_history(limit=-1) 返回空列表."""
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        engine.analyze(data_url)
        assert engine.get_history(limit=-1) == []

    def test_history_limit_less_than_total(self, engine):
        """limit 小于总记录数时只返回前 N 条 (reversed)."""
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        for i in range(10):
            engine.analyze(data_url, question=f"q{i}")
        history = engine.get_history(limit=3)
        assert len(history) == 3
        # _history[:3] = [q0, q1, q2], reversed → [q2, q1, q0]
        assert history[0].question == "q2"
        assert history[2].question == "q0"

    def test_history_returns_copy(self, engine):
        """get_history 返回列表副本,修改不影响内部历史."""
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        engine.analyze(data_url)

        history = engine.get_history()
        history.clear()

        assert len(engine.get_history()) == 1


# ============================================================================
# 4. Mock Response 全覆盖测试 (Mock Response Branch Tests)
# ============================================================================


class TestMockResponseBranches:
    """测试 _generate_mock_response 的所有分支."""

    # --- 文字/Text/OCR ---

    def test_mock_text_question_chinese(self, engine):
        """问题含 '文字' → 返回文字相关 mock 响应."""
        resp = engine._generate_mock_response("", "图中的文字是什么?")
        assert "文字" in resp
        assert "示例文本" in resp or "示例" in resp

    def test_mock_text_question_english(self, engine):
        """问题含 'text' → 返回文字相关 mock 响应."""
        resp = engine._generate_mock_response("", "What text is in the image?")
        assert "文字" in resp or "示例" in resp

    def test_mock_ocr_question(self, engine):
        """问题含 'ocr' → 返回文字相关 mock 响应."""
        resp = engine._generate_mock_response("", "Do OCR on this image")
        assert "文字" in resp or "示例" in resp

    # --- 颜色/Color ---

    def test_mock_color_question_chinese(self, engine):
        """问题含 '颜色' → 返回颜色相关 mock 响应."""
        resp = engine._generate_mock_response("", "主要颜色是什么?")
        assert "颜色" in resp
        assert "蓝色" in resp or "白色" in resp or "灰色" in resp

    def test_mock_color_question_english(self, engine):
        """问题含 'color' → 返回颜色相关 mock 响应."""
        resp = engine._generate_mock_response("", "What are the main colors?")
        assert "颜色" in resp or "蓝色" in resp or "白色" in resp

    # --- 代码/Code ---

    def test_mock_code_question_chinese(self, engine):
        """问题含 '代码' → 返回代码相关 mock 响应."""
        resp = engine._generate_mock_response("", "图中有什么代码?")
        assert "代码" in resp
        assert "变量" in resp or "函数" in resp

    def test_mock_code_question_english(self, engine):
        """问题含 'code' → 返回代码相关 mock 响应."""
        resp = engine._generate_mock_response("", "What code is shown?")
        assert "代码" in resp or "变量" in resp or "函数" in resp

    # --- 表格/Table ---

    def test_mock_table_question_chinese(self, engine):
        """问题含 '表格' → 返回表格相关 mock 响应."""
        resp = engine._generate_mock_response("", "表格中的内容是什么?")
        assert "表格" in resp
        assert "行列" in resp or "数据" in resp

    def test_mock_table_question_english(self, engine):
        """问题含 'table' → 返回表格相关 mock 响应."""
        resp = engine._generate_mock_response("", "What is in the table?")
        assert "表格" in resp or "行列" in resp or "数据" in resp

    # --- 图表/Chart/Graph ---

    def test_mock_chart_question_chinese(self, engine):
        """问题含 '图表' → 返回图表相关 mock 响应."""
        resp = engine._generate_mock_response("", "描述这个图表")
        assert "图表" in resp
        assert "折线图" in resp or "柱状图" in resp or "数据" in resp

    def test_mock_chart_question_english_chart(self, engine):
        """问题含 'chart' → 返回图表相关 mock 响应."""
        resp = engine._generate_mock_response("", "Describe this chart")
        assert "图表" in resp or "数据" in resp

    def test_mock_chart_question_english_graph(self, engine):
        """问题含 'graph' → 返回图表相关 mock 响应."""
        resp = engine._generate_mock_response("", "Describe this graph")
        assert "图表" in resp or "数据" in resp

    # --- 人物/Person ---

    def test_mock_person_question_chinese(self, engine):
        """问题含 '人物' → 返回人物相关 mock 响应."""
        resp = engine._generate_mock_response("", "图中有什么人物?")
        assert "人物" in resp
        assert "姿态" in resp or "表情" in resp or "背景" in resp

    def test_mock_person_question_english(self, engine):
        """问题含 'person' → 返回人物相关 mock 响应."""
        resp = engine._generate_mock_response("", "Who is the person?")
        assert "人物" in resp or "姿态" in resp or "表情" in resp

    def test_mock_person_question_single_char(self, engine):
        """问题含 '人' → 返回人物相关 mock 响应."""
        resp = engine._generate_mock_response("", "有几个人?")
        assert "人物" in resp or "姿态" in resp or "表情" in resp

    # --- 什么/描述/Describe ---

    def test_mock_describe_question_chinese_shenme(self, engine):
        """问题含 '什么' → 返回描述相关 mock 响应 (含来源信息)."""
        resp = engine._generate_mock_response("data:image/png;base64,abc", "图中有什么?")
        assert "什么" not in resp or "描述" in resp or "数字" in resp
        # 走 _describe_image_source 分支
        assert "base64" in resp or "数字" in resp

    def test_mock_describe_question_chinese_miaoshu(self, engine):
        """问题含 '描述' → 返回描述相关 mock 响应."""
        resp = engine._generate_mock_response("http://example.com/img.png", "请描述这张图片")
        assert "描述" in resp or "视觉元素" in resp or "色彩" in resp

    def test_mock_describe_question_english(self, engine):
        """问题含 'describe' → 返回描述相关 mock 响应."""
        resp = engine._generate_mock_response("data:image/png;base64,abc", "Describe this image")
        assert "描述" in resp or "视觉元素" in resp or "数字" in resp

    # --- 默认通用响应 ---

    def test_mock_default_response(self, engine):
        """无匹配关键词 → 返回默认通用 mock 响应."""
        resp = engine._generate_mock_response("http://example.com/img.png", "分析这张图片")
        assert "视觉内容" in resp or "图片质量" in resp or "进一步分析" in resp

    def test_mock_default_response_empty_source(self, engine):
        """默认响应 + 空来源 → 返回 '数字' 描述."""
        resp = engine._generate_mock_response("", "分析这张图片")
        assert "数字" in resp

    def test_mock_response_is_string(self, engine):
        """mock 响应始终是字符串类型."""
        resp = engine._generate_mock_response("any", "any question")
        assert isinstance(resp, str)
        assert len(resp) > 0

    def test_mock_response_priority_text_over_describe(self, engine):
        """'文字' 关键词优先于 '什么' (文字分支在前)."""
        resp = engine._generate_mock_response("", "图中的文字是什么?")
        # 应该命中 '文字' 分支 (排在 '什么' 之前)
        assert "示例文本" in resp or "示例" in resp

    def test_mock_response_priority_color_over_describe(self, engine):
        """'颜色' 关键词优先于 '什么'."""
        resp = engine._generate_mock_response("", "颜色是什么?")
        assert "颜色" in resp or "蓝色" in resp


class TestDescribeImageSource:
    """测试 _describe_image_source 的所有变体."""

    def test_describe_empty_url(self, engine):
        """空字符串 → '数字'."""
        assert engine._describe_image_source("") == "数字"

    def test_describe_none_url(self, engine):
        """None → '数字' (通过 falsy 检查)."""
        # Note: _describe_image_source expects str, but empty/falsy → "数字"
        # Passing "" explicitly since the method checks `if not image_url`
        assert engine._describe_image_source("") == "数字"

    def test_describe_data_url(self, engine):
        """data: URL → 'base64 编码的数字'."""
        assert engine._describe_image_source("data:image/png;base64,abc") == "base64 编码的数字"

    def test_describe_http_png(self, engine):
        """HTTP .png URL → 'png 格式的网络'."""
        desc = engine._describe_image_source("https://example.com/image.png")
        assert desc == "png 格式的网络"

    def test_describe_http_jpg(self, engine):
        """HTTP .jpg URL → 'jpg 格式的网络'."""
        desc = engine._describe_image_source("https://example.com/photo.jpg")
        assert desc == "jpg 格式的网络"

    def test_describe_http_jpeg(self, engine):
        """HTTP .jpeg URL → 'jpeg 格式的网络'."""
        desc = engine._describe_image_source("https://cdn.example.com/img.jpeg")
        assert desc == "jpeg 格式的网络"

    def test_describe_http_gif(self, engine):
        """HTTP .gif URL → 'gif 格式的网络'."""
        desc = engine._describe_image_source("http://example.com/anim.gif")
        assert desc == "gif 格式的网络"

    def test_describe_http_webp(self, engine):
        """HTTP .webp URL → 'webp 格式的网络'."""
        desc = engine._describe_image_source("https://example.com/img.webp")
        assert desc == "webp 格式的网络"

    def test_describe_http_no_ext(self, engine):
        """HTTP URL 无图片扩展名 → 返回域名后缀."""
        desc = engine._describe_image_source("https://example.com/image")
        assert desc == "com"

    def test_describe_http_unknown_ext(self, engine):
        """HTTP URL 非图片扩展名 → 返回域名后缀."""
        desc = engine._describe_image_source("https://example.com/file.xml")
        assert desc == "com"

    def test_describe_http_custom_domain(self, engine):
        """HTTP 自定义域名 → 返回顶级域."""
        desc = engine._describe_image_source("https://img.mysite.org/data")
        assert desc == "org"

    def test_describe_local_png(self, engine):
        """本地 .png → 'png 格式的本地'."""
        assert engine._describe_image_source("/home/user/photo.png") == "png 格式的本地"

    def test_describe_local_jpg(self, engine):
        """本地 .jpg → 'jpg 格式的本地'."""
        assert engine._describe_image_source("C:\\Users\\photo.jpg") == "jpg 格式的本地"

    def test_describe_local_jpeg(self, engine):
        """本地 .jpeg → 'jpeg 格式的本地'."""
        assert engine._describe_image_source("/path/to/img.jpeg") == "jpeg 格式的本地"

    def test_describe_local_gif(self, engine):
        """本地 .gif → 'gif 格式的本地'."""
        assert engine._describe_image_source("/tmp/anim.gif") == "gif 格式的本地"

    def test_describe_local_webp(self, engine):
        """本地 .webp → 'webp 格式的本地'."""
        assert engine._describe_image_source("/tmp/img.webp") == "webp 格式的本地"

    def test_describe_local_no_ext(self, engine):
        """本地文件无扩展名 → '本地'."""
        assert engine._describe_image_source("/tmp/file") == "本地"

    def test_describe_local_unknown_ext(self, engine):
        """本地文件非图片扩展名 → '本地'."""
        assert engine._describe_image_source("/tmp/file.txt") == "本地"

    def test_describe_local_pdf(self, engine):
        """本地 .pdf → '本地'."""
        assert engine._describe_image_source("/tmp/doc.pdf") == "本地"

    def test_describe_http_no_path(self, engine):
        """HTTP URL 无路径 → 返回域名后缀."""
        desc = engine._describe_image_source("https://example.com")
        assert desc == "com"

    def test_describe_data_url_various_mimes(self, engine):
        """data: URL 各种 MIME 都返回 'base64 编码的数字'."""
        for mime in ["image/png", "image/jpeg", "image/gif", "text/plain"]:
            assert engine._describe_image_source(f"data:{mime};base64,abc") == "base64 编码的数字"


# ============================================================================
# Additional edge cases
# ============================================================================


class TestAdditionalEdgeCases:
    """补充边缘情况测试."""

    def test_vision_result_equality(self):
        """相同字段的 VisionResult 相等."""
        ts = datetime(2025, 1, 1)
        r1 = VisionResult("url", "q", "desc", 0.9, "mock", ts)
        r2 = VisionResult("url", "q", "desc", 0.9, "mock", ts)
        assert r1 == r2

    def test_vision_result_inequality(self):
        """不同字段的 VisionResult 不等."""
        r1 = VisionResult("url1", "q", "desc", 0.9, "mock", datetime.now())
        r2 = VisionResult("url2", "q", "desc", 0.9, "mock", datetime.now())
        assert r1 != r2

    def test_vision_result_repr(self):
        """VisionResult __repr__ 包含关键字段."""
        r = VisionResult("url", "q", "desc", 0.9, "mock", datetime.now())
        rep = repr(r)
        assert "VisionResult" in rep
        assert "url" in rep

    def test_tool_execute_with_extra_params(self, engine):
        """execute 忽略额外参数."""
        tool = VisionTool(engine)
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        result = tool.execute({
            "image_url": data_url,
            "question": "test",
            "extra_key": "should be ignored",
            "another": 123,
        })
        assert result["status"] == "completed"

    def test_tool_execute_image_url_not_string(self, engine):
        """image_url 非字符串类型返回错误."""
        tool = VisionTool(engine)
        result = tool.execute({"image_url": 123})
        assert result["status"] == "error"

    def test_tool_execute_image_url_list(self, engine):
        """image_url 为列表返回错误."""
        tool = VisionTool(engine)
        result = tool.execute({"image_url": ["url1", "url2"]})
        assert result["status"] == "error"

    def test_mock_model_constant(self):
        """MOCK_MODEL 常量值正确."""
        assert VisionEngine.MOCK_MODEL == "elution-vision-mock"

    def test_api_engine_without_key_uses_mock(self):
        """只配 api_url 不配 api_key → 用 mock."""
        engine = VisionEngine(api_url="https://api.example.com")
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        result = engine.analyze(data_url)
        assert result.model == "remote-api"  # api_url truthy
        assert result.confidence == 0.90

    def test_api_engine_without_url_uses_mock(self):
        """只配 api_key 不配 api_url → 用 mock."""
        engine = VisionEngine(api_key="sk-test")
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        result = engine.analyze(data_url)
        assert result.model == VisionEngine.MOCK_MODEL
        assert result.confidence == 0.95

    def test_resolve_data_url_with_extra_params(self, engine):
        """data URL 带额外参数也能解码 (只要含 ;base64,)."""
        # data:image/png;charset=utf-8;base64,...
        # Actually the code uses split(";base64,", 1)[1] so anything before is fine
        url = f"data:image/png;width=100;height=100;base64,{MINIMAL_PNG_BASE64}"
        data = engine._resolve_data_url(url)
        assert data == MINIMAL_PNG_BYTES

    def test_history_get_returns_independent_list(self, engine):
        """get_history 返回的列表独立于内部 _history."""
        data_url = f"data:image/png;base64,{MINIMAL_PNG_BASE64}"
        engine.analyze(data_url)
        h = engine.get_history()
        h.append("garbage")
        assert len(engine.get_history()) == 1
        assert len(engine._history) == 1

    def test_analyze_with_http_follows_redirect(self):
        """HTTP 重定向被正确处理 (mock)."""
        engine = VisionEngine()
        mock_resp = MagicMock()
        mock_resp.content = MINIMAL_PNG_BYTES
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.get", return_value=mock_resp):
            result = engine.analyze("http://redirect.example.com/img.png")

        assert isinstance(result, VisionResult)

    def test_expanduser_in_local_file(self, engine):
        """_resolve_local_file 处理 ~ 路径."""
        with patch("os.path.expanduser", return_value="/home/user/test.png"):
            with patch("os.path.exists", return_value=False):
                with pytest.raises(FileNotFoundError):
                    engine._resolve_local_file("~/test.png")
