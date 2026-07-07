"""Elution TTS 工具接口层 — TTS Tool.

对标 Hermes TTS 工具,作为 agent tool 暴露给模型调用.

核心设计:
1. 统一入口: execute(params) 接收 TTS 参数,路由到 TTSEngine
2. 动作分发: "synthesize" 合成语音, "list_voices" 列出可用语音
3. 标准化返回: 对接 Hermes TTS 返回格式
4. 参数校验: 对 text/voice/format 做参数完整性校验
5. 错误处理: 统一返回 {error, message} 格式

参数格式 (synthesize):
    params = {
        "action": "synthesize",
        "text": "你好世界",
        "voice": "zh-CN-XiaoxiaoNeural",  # 可选
        "speed": 1.0,                       # 可选
        "format": "mp3",                    # 可选
    }

参数格式 (list_voices):
    params = {
        "action": "list_voices",
        "language": "zh-CN",  # 可选
    }

返回格式 (synthesize 成功):
    {
        "status": "completed",
        "audio_path": "/tmp/tts_xxx.mp3",
        "duration": 1.5,
        "format": "mp3",
        "cached": false,
        ...
    }

返回格式 (list_voices 成功):
    {
        "status": "completed",
        "voices": [...],
    }

返回格式 (错误):
    {
        "status": "error",
        "error": "错误描述",
    }
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from .tts import TTSEngine, SynthesisResult, SUPPORTED_FORMATS

logger = logging.getLogger(__name__)

# ============================================================================
# 工具 Schema
# ============================================================================

TTS_TOOL_SCHEMA: Dict[str, Any] = {
    "name": "tts",
    "description": "文本转语音合成工具。支持文字转语音、列出可用语音。",
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["synthesize", "list_voices"],
                "description": "动作类型: synthesize(合成语音) 或 list_voices(列出语音)",
            },
            "text": {
                "type": "string",
                "description": "要合成的文本 (synthesize 动作时必需)",
            },
            "voice": {
                "type": "string",
                "description": "语音名称,如 'zh-CN-XiaoxiaoNeural'",
            },
            "speed": {
                "type": "number",
                "minimum": 0.1,
                "maximum": 10.0,
                "description": "语速倍率,默认 1.0",
            },
            "format": {
                "type": "string",
                "enum": SUPPORTED_FORMATS,
                "description": "输出音频格式",
            },
            "language": {
                "type": "string",
                "description": "语音语言过滤,如 'zh-CN' (list_voices 动作时使用)",
            },
        },
        "required": ["action"],
    },
}


# ============================================================================
# TTS 工具
# ============================================================================


class TTSTool:
    """TTS Agent 工具.

    封装 TTSEngine,作为 agent tool 暴露给模型调用.

    Args:
        engine: TTSEngine 实例,默认创建 mock 后端引擎

    示例:
        tool = TTSTool()
        result = tool.execute({"action": "synthesize", "text": "你好世界"})
        voices = tool.execute({"action": "list_voices"})
    """

    def __init__(self, engine: TTSEngine | None = None):
        """初始化 TTS 工具.

        Args:
            engine: TTSEngine 实例,默认使用 mock 后端
        """
        self.engine = engine or TTSEngine(backend="mock")

    def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """执行 TTS 操作.

        Args:
            params: 参数字典,必须包含 "action" 字段

        Returns:
            操作结果字典
        """
        action = params.get("action")

        # 校验 action 必需
        if not action:
            return self._error("缺少必需参数: 'action'")

        # 路由分发
        if action == "synthesize":
            return self._synthesize(params)
        elif action == "list_voices":
            return self._list_voices(params)
        else:
            return self._error(f"未知的动作: '{action}', 支持: synthesize, list_voices")

    def _synthesize(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """执行语音合成.

        Args:
            params: 参数字典

        Returns:
            合成结果字典
        """
        text = params.get("text")

        # 校验 text 必需
        if not text:
            return self._error("缺少必需参数: 'text'")

        if not isinstance(text, str) or not text.strip():
            return self._error("'text' 不能为空字符串")

        voice = params.get("voice")
        speed = params.get("speed", 1.0)
        fmt = params.get("format", "mp3")

        try:
            result: SynthesisResult = self.engine.synthesize(
                text=text,
                voice=voice,
                speed=float(speed),
                format=fmt,
            )
            return self._success(result)
        except ValueError as e:
            return self._error(str(e))
        except RuntimeError as e:
            return self._error(str(e))
        except Exception as e:
            logger.error("TTS 合成异常: %s", e, exc_info=True)
            return self._error(f"TTS 合成失败: {e}")

    def _list_voices(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """列出可用语音.

        Args:
            params: 参数字典

        Returns:
            语音列表结果字典
        """
        language = params.get("language")

        try:
            voices = self.engine.list_voices(language=language)
            return {
                "status": "completed",
                "voices": voices,
                "count": len(voices),
            }
        except Exception as e:
            logger.error("列出语音异常: %s", e, exc_info=True)
            return self._error(f"列出语音失败: {e}")

    @staticmethod
    def _success(result: SynthesisResult) -> Dict[str, Any]:
        """构建成功结果.

        Args:
            result: SynthesisResult 实例

        Returns:
            成功结果字典
        """
        return {
            "status": "completed",
            "audio_path": result.audio_path,
            "duration": result.duration,
            "format": result.format,
            "cached": result.cached,
            "speed": result.speed,
            "voice": result.voice,
            "synthesized_at": result.synthesized_at.isoformat(),
        }

    @staticmethod
    def _error(message: str) -> Dict[str, Any]:
        """构建错误结果.

        Args:
            message: 错误信息

        Returns:
            错误结果字典
        """
        logger.warning("TTSTool 错误: %s", message)
        return {
            "status": "error",
            "error": message,
        }
