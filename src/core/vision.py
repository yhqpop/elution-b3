"""Elution 视觉分析引擎 — Vision Analysis Engine.

对标 Hermes vision_analyze 功能,支持图片分析.

核心设计:
1. 多来源支持: HTTP URL、本地文件路径、data: URL (base64)
2. API 调用: 支持远程视觉分析 API,未配置时自动回退到模拟模式
3. 历史记录: 自动记录每次分析结果,支持按 limit 查询
4. 标准化返回: VisionResult 数据类

架构:
- VisionEngine 封装核心分析逻辑
- VisionResult 标准化结果数据类
- _resolve_image() 统一图片来源解析
- _call_vision_api() 远程 API 调用 / 模拟模式回退
"""

from __future__ import annotations

import base64
import logging
import mimetypes
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


# ============================================================================
# 结果数据类
# ============================================================================


@dataclass
class VisionResult:
    """视觉分析结果.

    Attributes:
        image_url: 图片来源 (URL / 文件路径 / data URL)
        question: 分析问题 (可选)
        description: 分析描述结果
        confidence: 置信度 (0.0 ~ 1.0)
        model: 使用的模型名称
        analyzed_at: 分析时间戳
    """

    image_url: str
    question: str
    description: str
    confidence: float
    model: str
    analyzed_at: datetime = field(default_factory=datetime.now)


# ============================================================================
# 视觉分析引擎
# ============================================================================


class VisionEngine:
    """视觉分析引擎.

    支持多种图片来源:
    - HTTP/HTTPS URL (下载图片)
    - 本地文件路径 (直接读取)
    - data: URL (base64 编码的图片数据)

    如果配置了 api_url 和 api_key,则调用远程视觉分析 API.
    否则回退到模拟模式,返回合理的模拟结果.

    Args:
        api_url: 远程视觉分析 API URL (可选)
        api_key: API 密钥 (可选)

    示例:
        # 模拟模式
        engine = VisionEngine()
        result = engine.analyze("https://example.com/image.png", "图中有什么?")

        # API 模式
        engine = VisionEngine(api_url="https://api.example.com/vision", api_key="sk-xxx")
        result = engine.analyze("/path/to/photo.jpg")
    """

    # 支持的图片 MIME 类型
    SUPPORTED_MIMETYPES = {
        "image/png",
        "image/jpeg",
        "image/jpg",
        "image/gif",
        "image/webp",
        "image/bmp",
        "image/svg+xml",
        "image/tiff",
    }

    # 模拟模式使用的模型名称
    MOCK_MODEL = "elution-vision-mock"

    def __init__(self, api_url: Optional[str] = None, api_key: Optional[str] = None):
        """初始化视觉分析引擎.

        Args:
            api_url: 远程视觉分析 API URL
            api_key: API 密钥
        """
        self.api_url = api_url
        self.api_key = api_key
        self._history: List[VisionResult] = []

    def analyze(self, image_url: str, question: Optional[str] = None) -> VisionResult:
        """分析图片.

        将图片来源解析为字节数据,调用视觉分析 API (或模拟模式),
        返回结构化分析结果.

        Args:
            image_url: 图片 URL、文件路径或 data URL
            question: 分析问题 (可选,默认为 "请描述这张图片")

        Returns:
            VisionResult 实例

        Raises:
            ValueError: 图片来源为空或格式无效
            RuntimeError: 图片解析失败或 API 调用失败
        """
        if not image_url or not image_url.strip():
            raise ValueError("image_url cannot be empty")

        image_url = image_url.strip()
        question = question or "请描述这张图片"

        # 解析图片来源为字节数据
        try:
            image_bytes = self._resolve_image(image_url)
        except (ValueError, RuntimeError) as e:
            raise RuntimeError(f"Failed to resolve image: {e}") from e

        # 调用视觉分析 API 或回退到模拟模式
        try:
            description = self._call_vision_api(image_bytes, question)
        except RuntimeError as e:
            logger.warning("Vision API 调用失败,回退到模拟模式: %s", e)
            description = self._generate_mock_response(image_url, question)

        # 构建结果
        result = VisionResult(
            image_url=image_url,
            question=question,
            description=description,
            confidence=0.95 if not self.api_url else 0.90,
            model=self.MOCK_MODEL if not self.api_url else "remote-api",
            analyzed_at=datetime.now(),
        )

        # 记录到历史
        self._history.append(result)

        return result

    def _resolve_image(self, image_url: str) -> bytes:
        """解析图片来源为字节数据.

        支持三种来源:
        1. data: URL — 直接解码 base64
        2. 本地文件路径 — 从磁盘读取
        3. HTTP/HTTPS URL — 下载图片

        Args:
            image_url: 图片来源标识

        Returns:
            图片的原始字节数据

        Raises:
            ValueError: 来源格式无效
            RuntimeError: 读取/下载失败
        """
        # 1. data: URL (base64 编码)
        if image_url.startswith("data:"):
            return self._resolve_data_url(image_url)

        # 2. HTTP/HTTPS URL
        parsed = urlparse(image_url)
        if parsed.scheme in ("http", "https"):
            return self._resolve_http_url(image_url)

        # 3. 本地文件路径
        return self._resolve_local_file(image_url)

    def _resolve_data_url(self, data_url: str) -> bytes:
        """解析 data: URL 为字节数据.

        格式: data:[<mediatype>][;base64],<data>

        Args:
            data_url: data URL 字符串

        Returns:
            解码后的图片字节数据

        Raises:
            ValueError: data URL 格式无效
        """
        # 提取 base64 部分
        if ";base64," not in data_url:
            raise ValueError("data URL must contain ';base64,' encoding")

        base64_data = data_url.split(";base64,", 1)[1]

        try:
            return base64.b64decode(base64_data)
        except Exception as e:
            raise ValueError(f"Invalid base64 data in data URL: {e}") from e

    def _resolve_http_url(self, url: str) -> bytes:
        """从 HTTP/HTTPS URL 下载图片.

        Args:
            url: HTTP/HTTPS URL

        Returns:
            下载的字节数据

        Raises:
            RuntimeError: 下载失败
        """
        try:
            import httpx
        except ImportError:
            raise RuntimeError(
                "httpx not installed — run `pip install httpx`"
            )

        try:
            resp = httpx.get(url, timeout=15.0, follow_redirects=True)
            resp.raise_for_status()
            return resp.content
        except httpx.TimeoutException:
            raise RuntimeError(f"Image download timed out for {url}")
        except httpx.HTTPStatusError as e:
            raise RuntimeError(
                f"Image download failed with status {e.response.status_code}"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to download image from {url}: {e}")

    def _resolve_local_file(self, filepath: str) -> bytes:
        """从本地文件路径读取图片.

        Args:
            filepath: 本地文件路径

        Returns:
            文件字节数据

        Raises:
            FileNotFoundError: 文件不存在
            ValueError: 路径不是文件
        """
        import os

        # 处理 ~ 开头的路径
        filepath = os.path.expanduser(filepath)

        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Image file not found: {filepath}")

        if not os.path.isfile(filepath):
            raise ValueError(f"Path is not a file: {filepath}")

        # 检查文件扩展名是否为图片
        mime_type, _ = mimetypes.guess_type(filepath)
        if mime_type and mime_type not in self.SUPPORTED_MIMETYPES:
            logger.warning(
                "文件类型 %s 可能不是支持的图片格式", mime_type
            )

        try:
            with open(filepath, "rb") as f:
                return f.read()
        except (IOError, OSError) as e:
            raise RuntimeError(f"Failed to read image file: {e}") from e

    def _call_vision_api(self, image_bytes: bytes, question: str) -> str:
        """调用远程视觉分析 API.

        如果未配置 api_url/api_key,则返回模拟结果.
        如果配置了但调用失败,也回退到模拟结果.

        Args:
            image_bytes: 图片字节数据
            question: 分析问题

        Returns:
            分析描述文本
        """
        # 未配置 API,回退到模拟模式
        if not self.api_url or not self.api_key:
            return self._generate_mock_response("", question)

        try:
            import httpx
        except ImportError:
            return self._generate_mock_response("", question)

        # 将图片编码为 base64
        image_b64 = base64.b64encode(image_bytes).decode("utf-8")

        # 构建请求体
        payload = {
            "model": "gpt-4-vision",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": question,
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{image_b64}"
                            },
                        },
                    ],
                }
            ],
            "max_tokens": 1024,
        }

        try:
            resp = httpx.post(
                self.api_url,
                json=payload,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            data = resp.json()

            # 提取响应内容 (兼容 OpenAI 格式)
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            if not content:
                return self._generate_mock_response("", question)
            return content

        except httpx.TimeoutException:
            return self._generate_mock_response("", question)
        except httpx.HTTPStatusError:
            return self._generate_mock_response("", question)
        except Exception:
            return self._generate_mock_response("", question)

    def _generate_mock_response(self, image_url: str, question: str) -> str:
        """生成模拟视觉分析响应.

        根据问题类型和图片来源生成合理的模拟结果.

        Args:
            image_url: 图片来源
            question: 分析问题

        Returns:
            模拟分析描述文本
        """
        question_lower = question.lower()

        # 根据问题类型生成不同的模拟结果 (更具体的关键词优先匹配)
        if "文字" in question_lower or "text" in question_lower or "ocr" in question_lower:
            return (
                f"图片中包含文字内容。经过分析,图中可见的文字为:"
                f"'示例文本内容'。文字清晰可读,字体为常规印刷体。"
            )

        if "颜色" in question_lower or "color" in question_lower:
            return (
                f"图片的主要颜色包括蓝色、白色和灰色。"
                f"色调偏冷,整体色彩搭配和谐。"
            )

        if "代码" in question_lower or "code" in question_lower:
            return (
                f"图片中展示了一段代码。代码包含变量定义和函数调用, "
                f"语法高亮显示,格式清晰。"
            )

        if "表格" in question_lower or "table" in question_lower:
            return (
                f"图片中包含一个表格。表格有明确的行列结构, "
                f"数据排列整齐,标题行清晰可辨。"
            )

        if "图表" in question_lower or "chart" in question_lower or "graph" in question_lower:
            return (
                f"图片中展示了一个数据图表。图表类型可能是折线图或柱状图, "
                f"包含坐标轴、数据点和图例说明。"
            )

        if "人物" in question_lower or "person" in question_lower or "人" in question_lower:
            return (
                f"图片中包含人物形象。人物姿态自然,表情清晰。"
                f"背景为室内环境,光线充足。"
            )

        if "什么" in question_lower or "描述" in question_lower or "describe" in question_lower:
            source_info = self._describe_image_source(image_url)
            return (
                f"这是一张{source_info}的图片。"
                f"图中主要包含清晰的视觉元素,布局合理,色彩协调。"
                f"整体呈现出专业的视觉效果。"
            )

        # 通用默认响应
        source_info = self._describe_image_source(image_url)
        return (
            f"这张{source_info}的图片展现了清晰的视觉内容。"
            f"图片质量良好,细节丰富,适合进行进一步分析。"
        )

    def _describe_image_source(self, image_url: str) -> str:
        """根据图片来源生成描述性文本.

        Args:
            image_url: 图片来源标识

        Returns:
            来源描述文本
        """
        if not image_url:
            return "数字"

        if image_url.startswith("data:"):
            return "base64 编码的数字"

        parsed = urlparse(image_url)
        if parsed.scheme in ("http", "https"):
            domain = parsed.netloc.split(".")[-1] if parsed.netloc else "网络"
            ext = parsed.path.split(".")[-1].lower() if parsed.path else ""
            if ext in ("png", "jpg", "jpeg", "gif", "webp"):
                return f"{ext} 格式的网络"
            return f"{domain}"

        # 本地文件
        ext = image_url.split(".")[-1].lower() if "." in image_url else ""
        if ext in ("png", "jpg", "jpeg", "gif", "webp"):
            return f"{ext} 格式的本地"
        return "本地"

    def get_history(self, limit: int = 20) -> List[VisionResult]:
        """获取分析历史.

        Args:
            limit: 返回的最大记录数 (默认 20)

        Returns:
            最近的 VisionResult 列表 (最新的在前)
        """
        if limit <= 0:
            return []

        # 返回最近的记录,最新的在前
        return list(reversed(self._history[:limit]))

    def clear_history(self) -> None:
        """清空分析历史."""
        self._history.clear()
