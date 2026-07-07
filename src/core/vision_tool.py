"""Elution 视觉分析工具接口层 — Vision Tool.

对标 Hermes vision_analyze 工具,作为 agent tool 暴露给模型调用.

核心设计:
1. 统一入口: execute(params) 接收视觉分析参数,路由到 VisionEngine
2. 标准化返回: 对接 Hermes vision_analyze 返回格式
3. 参数校验: 对 image_url 做参数完整性校验
4. 错误处理: 统一返回 {error, message} 格式

参数格式:
    params = {
        "image_url": "https://example.com/image.png",  # 必需
        "question": "图中有什么?",                      # 可选
    }

返回格式:
    成功:
        {
            "status": "completed",
            "description": "分析结果描述...",
            "confidence": 0.95,
            "image_url": "https://example.com/image.png",
            "question": "图中有什么?",
            "model": "elution-vision-mock",
            "analyzed_at": "2024-01-01T00:00:00",
        }

    错误:
        {
            "status": "error",
            "error": "错误描述",
        }
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from .vision import VisionEngine

logger = logging.getLogger(__name__)


class VisionTool:
    """视觉分析 Agent 工具.

    对接 Hermes vision_analyze 接口,作为 agent tool 暴露给模型调用.

    Args:
        engine: VisionEngine 视觉分析引擎实例

    示例:
        engine = VisionEngine(api_url="https://api.example.com/vision")
        tool = VisionTool(engine)

        # 基本分析
        result = tool.execute({"image_url": "https://example.com/photo.png"})

        # 带问题分析
        result = tool.execute({
            "image_url": "/path/to/image.jpg",
            "question": "这张图片中有哪些文字?",
        })
    """

    def __init__(self, engine: VisionEngine):
        """初始化视觉分析工具.

        Args:
            engine: VisionEngine 实例
        """
        self.engine = engine

    def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """执行视觉分析.

        Args:
            params: 分析参数字典
                   image_url: 图片 URL、文件路径或 data URL (必需)
                   question: 分析问题 (可选)

        Returns:
            分析结果字典:
            成功: {"status": "completed", "description": "...", ...}
            错误: {"status": "error", "error": "..."}
        """
        image_url = params.get("image_url")
        question = params.get("question")

        # 参数校验: image_url 必需
        if not image_url:
            return self._error("缺少必需参数: 'image_url'")

        if not isinstance(image_url, str) or not image_url.strip():
            return self._error("'image_url' 不能为空字符串")

        # 执行分析
        try:
            result = self.engine.analyze(image_url.strip(), question)
            return self._success(result)
        except (ValueError, RuntimeError) as e:
            return self._error(str(e))
        except Exception as e:
            logger.error("VisionTool 执行异常: %s", e, exc_info=True)
            return self._error(f"视觉分析执行失败: {e}")

    @staticmethod
    def _success(result) -> Dict[str, Any]:
        """构建成功结果.

        Args:
            result: VisionResult 实例

        Returns:
            成功结果字典
        """
        return {
            "status": "completed",
            "description": result.description,
            "confidence": result.confidence,
            "image_url": result.image_url,
            "question": result.question,
            "model": result.model,
            "analyzed_at": result.analyzed_at.isoformat(),
        }

    @staticmethod
    def _error(message: str) -> Dict[str, Any]:
        """构建错误结果.

        Args:
            message: 错误信息

        Returns:
            错误结果字典
        """
        logger.warning("VisionTool 错误: %s", message)
        return {
            "status": "error",
            "error": message,
        }
