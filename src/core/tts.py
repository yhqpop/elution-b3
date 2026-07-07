"""Elution 文本转语音引擎 — Text-to-Speech Engine.

对标 Hermes TTS 功能,支持文字转语音合成.

核心设计:
1. 多后端支持: mock(模拟)、edge(Edge TTS)、chat(ChatTTS)
2. 缓存机制: 基于 text+voice 的磁盘缓存,避免重复合成
3. 标准化返回: SynthesisResult 数据类
4. 默认回退: mock 后端始终可用,无需外部依赖

架构:
- SynthesisResult 封装合成结果
- TTSEngine 封装核心合成逻辑与缓存
- Backend 枚举标识后端类型
- 常量: DEFAULT_VOICE, DEFAULT_SPEED, SUPPORTED_FORMATS, MAX_TEXT_LENGTH
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ============================================================================
# 常量
# ============================================================================

DEFAULT_VOICE: str = "zh-CN-XiaoxiaoNeural"
DEFAULT_SPEED: float = 1.0
SUPPORTED_FORMATS: List[str] = ["mp3", "wav", "ogg"]
MAX_TEXT_LENGTH: int = 5000

# 内置模拟语音列表 (覆盖多语言)
_KNOWN_VOICES: List[Dict[str, str]] = [
    {"name": "zh-CN-XiaoxiaoNeural", "language": "zh-CN", "gender": "Female"},
    {"name": "zh-CN-YunxiNeural", "language": "zh-CN", "gender": "Male"},
    {"name": "zh-CN-YunyangNeural", "language": "zh-CN", "gender": "Male"},
    {"name": "zh-CN-XiaoyiNeural", "language": "zh-CN", "gender": "Female"},
    {"name": "zh-CN-YunjianNeural", "language": "zh-CN", "gender": "Male"},
    {"name": "en-US-JennyNeural", "language": "en-US", "gender": "Female"},
    {"name": "en-US-GuyNeural", "language": "en-US", "gender": "Male"},
    {"name": "en-US-AriaNeural", "language": "en-US", "gender": "Female"},
    {"name": "en-GB-SoniaNeural", "language": "en-GB", "gender": "Female"},
    {"name": "ja-JP-NanamiNeural", "language": "ja-JP", "gender": "Female"},
    {"name": "ja-JP-KeitaNeural", "language": "ja-JP", "gender": "Male"},
    {"name": "ko-KO-SunHiNeural", "language": "ko-KO", "gender": "Female"},
    {"name": "fr-FR-DeniseNeural", "language": "fr-FR", "gender": "Female"},
    {"name": "de-DE-KatjaNeural", "language": "de-DE", "gender": "Female"},
    {"name": "es-ES-ElviraNeural", "language": "es-ES", "gender": "Female"},
    {"name": "it-IT-ElsaNeural", "language": "it-IT", "gender": "Female"},
    {"name": "ru-RU-SvetlanaNeural", "language": "ru-RU", "gender": "Female"},
    {"name": "pt-BR-FranciscaNeural", "language": "pt-BR", "gender": "Female"},
]


# ============================================================================
# 后端枚举
# ============================================================================


class Backend(str, Enum):
    """TTS 后端类型."""

    MOCK = "mock"
    EDGE = "edge"
    CHAT = "chat"


# ============================================================================
# 结果数据类
# ============================================================================


@dataclass
class SynthesisResult:
    """TTS 合成结果.

    Attributes:
        text: 原始输入文本
        voice: 使用的语音名称
        audio_path: 生成的音频文件路径
        duration: 音频时长 (秒)
        format: 音频格式 (mp3/wav/ogg)
        cached: 是否来自缓存
        speed: 语速倍率
        synthesized_at: 合成时间戳
    """

    text: str
    voice: str
    audio_path: str
    duration: float = 0.0
    format: str = "mp3"
    cached: bool = False
    speed: float = DEFAULT_SPEED
    synthesized_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典."""
        return {
            "text": self.text,
            "voice": self.voice,
            "audio_path": self.audio_path,
            "duration": self.duration,
            "format": self.format,
            "cached": self.cached,
            "speed": self.speed,
            "synthesized_at": self.synthesized_at.isoformat(),
        }


# ============================================================================
# TTS 引擎
# ============================================================================


class TTSEngine:
    """文本转语音引擎.

    支持三种后端:
    - mock: 模拟模式,生成占位音频文件,始终可用
    - edge: Edge TTS (需要 edge-tts 包)
    - chat: ChatTTS (需要 chat-tts 包)

    支持基于 text+voice 的磁盘缓存,避免重复合成.

    Args:
        backend: 后端类型 (mock/edge/chat),默认 mock
        cache_dir: 缓存目录,默认 None (使用系统临时目录)
        default_voice: 默认语音,默认 "zh-CN-XiaoxiaoNeural"

    示例:
        engine = TTSEngine(backend="mock")
        result = engine.synthesize("你好世界", voice="zh-CN-YunxiNeural")
        print(result.audio_path)
    """

    def __init__(
        self,
        backend: str = "mock",
        cache_dir: Optional[str] = None,
        default_voice: str = DEFAULT_VOICE,
    ):
        """初始化 TTS 引擎.

        Args:
            backend: 后端类型 (mock/edge/chat)
            cache_dir: 缓存目录路径
            default_voice: 默认语音名称
        """
        self.backend = Backend(backend.lower())
        self.default_voice = default_voice
        self.cache_dir = cache_dir
        self._cache: Dict[str, SynthesisResult] = {}

    def synthesize(
        self,
        text: str,
        voice: Optional[str] = None,
        speed: float = DEFAULT_SPEED,
        format: str = "mp3",
    ) -> SynthesisResult:
        """将文本合成为语音.

        流程:
        1. 参数校验 (文本长度、格式、语速)
        2. 检查缓存
        3. 调用对应后端合成
        4. 缓存结果并返回

        Args:
            text: 要合成的文本
            voice: 语音名称,默认为 engine.default_voice
            speed: 语速倍率 (0.5~3.0),默认 1.0
            format: 输出格式 (mp3/wav/ogg),默认 mp3

        Returns:
            SynthesisResult 实例

        Raises:
            ValueError: 参数校验失败
            RuntimeError: 合成失败
        """
        # 参数校验
        text = self._validate_text(text)
        voice = voice or self.default_voice
        format = format.lower() if format else "mp3"
        if format not in SUPPORTED_FORMATS:
            raise ValueError(
                f"不支持的音频格式: '{format}', 支持的格式: {SUPPORTED_FORMATS}"
            )
        if speed < 0.1 or speed > 10.0:
            raise ValueError(f"语速必须在 0.1 到 10.0 之间,当前值: {speed}")

        # 检查缓存 (缓存键包含 text + voice + speed，不同语速产生不同音频)
        cache_key = f"{text}|{voice}|{speed}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            # 返回缓存结果时标记 cached=True
            return self._replace_cached(cached, True)

        # 根据后端合成
        try:
            result = self._synthesize_backend(text, voice, speed, format)
        except RuntimeError as e:
            logger.error("TTS 合成失败: %s", e)
            raise

        # 写入缓存
        self._cache[cache_key] = result
        return result

    def list_voices(self, language: Optional[str] = None) -> List[Dict[str, str]]:
        """列出可用语音.

        Args:
            language: 语言过滤 (如 "zh-CN"),None 表示返回全部

        Returns:
            语音列表,每个元素为 {"name": ..., "language": ..., "gender": ...}
        """
        if language is None:
            return list(_KNOWN_VOICES)
        return [v for v in _KNOWN_VOICES if v["language"] == language]

    def get_cached(self, text: str, voice: str, speed: float = DEFAULT_SPEED) -> Optional[SynthesisResult]:
        """检查缓存中是否有该文本+语音的合成结果.

        Args:
            text: 输入文本
            voice: 语音名称
            speed: 语速倍率

        Returns:
            缓存的 SynthesisResult,或 None
        """
        key = f"{text}|{voice}|{speed}"
        return self._cache.get(key)

    def clear_cache(self) -> int:
        """清空内存缓存.

        Returns:
            清除了多少条缓存记录
        """
        count = len(self._cache)
        self._cache.clear()
        return count

    def _cache_path(self, text: str, voice: str) -> str:
        """生成缓存文件路径.

        Args:
            text: 输入文本
            voice: 语音名称

        Returns:
            缓存文件的完整路径
        """
        cache_key = self._cache_key(text, voice)
        digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:16]
        base = self.cache_dir or tempfile.gettempdir()
        os.makedirs(base, exist_ok=True)
        return os.path.join(base, f"tts_{digest}.mp3")

    def _cache_key(self, text: str, voice: str) -> str:
        """生成缓存键.

        Args:
            text: 输入文本
            voice: 语音名称

        Returns:
            缓存键字符串
        """
        return f"{text}|{voice}"

    def _make_cache_key(self, text: str, voice: str, speed: float = 1.0) -> str:
        """生成完整缓存键（含语速）."""
        return f"{text}|{voice}|{speed}"

    def _replace_cached(self, result: SynthesisResult, cached: bool) -> SynthesisResult:
        """返回 SynthesisResult 副本，仅更新 cached 字段."""
        return result.__class__(
            text=result.text,
            voice=result.voice,
            audio_path=result.audio_path,
            duration=result.duration,
            format=result.format,
            cached=cached,
            speed=result.speed,
            synthesized_at=result.synthesized_at,
        )

    def _validate_text(self, text: str) -> str:
        """校验输入文本.

        Args:
            text: 原始文本

        Returns:
            校验并清理后的文本

        Raises:
            ValueError: 文本为空或过长
        """
        if text is None:
            raise ValueError("文本不能为 None")
        if not isinstance(text, str):
            raise ValueError(f"文本必须是字符串,当前类型: {type(text).__name__}")
        text = text.strip()
        if not text:
            raise ValueError("文本不能为空")
        if len(text) > MAX_TEXT_LENGTH:
            raise ValueError(
                f"文本过长 ({len(text)} 字符),最大支持 {MAX_TEXT_LENGTH} 字符"
            )
        return text

    def _synthesize_backend(
        self, text: str, voice: str, speed: float, format: str
    ) -> SynthesisResult:
        """根据后端类型执行合成.

        Args:
            text: 输入文本
            voice: 语音名称
            speed: 语速倍率
            format: 输出格式

        Returns:
            SynthesisResult 实例

        Raises:
            RuntimeError: 后端不可用时抛出
        """
        if self.backend == Backend.MOCK:
            return self._simulate_synthesize(text, voice, speed, format)
        elif self.backend == Backend.EDGE:
            return self._edge_synthesize(text, voice, speed, format)
        elif self.backend == Backend.CHAT:
            return self._chat_synthesize(text, voice, speed, format)
        else:
            raise RuntimeError(f"未知后端: {self.backend}")

    def _simulate_synthesize(
        self, text: str, voice: str, speed: float, format: str
    ) -> SynthesisResult:
        """模拟合成: 创建占位音频文件.

        根据文本长度估算时长,写入一个最小的合法音频文件.

        Args:
            text: 输入文本
            voice: 语音名称
            speed: 语速倍率
            format: 输出格式

        Returns:
            SynthesisResult 实例
        """
        # 估算时长: 中文约 4 字/秒,英文约 3 字/秒,受语速影响
        estimated_chars = len(text)
        base_rate = 4.0 if any("\u4e00" <= c <= "\u9fff" for c in text) else 3.0
        duration = estimated_chars / (base_rate * speed) if speed > 0 else 0.0

        # 创建缓存文件
        cache_path = self._cache_path(text, voice)
        ext = format
        # 如果缓存路径后缀与请求格式不一致,重命名
        if not cache_path.endswith(f".{ext}"):
            cache_path = cache_path.rsplit(".", 1)[0] + f".{ext}"

        # 写入一个最小合法文件
        if ext == "wav":
            cache_path = self._write_minimal_wav(cache_path)
        elif ext == "ogg":
            cache_path = self._write_minimal_ogg(cache_path)
        else:
            # mp3: 写入 ID3 帧头作为占位
            with open(cache_path, "wb") as f:
                f.write(b"ID3")  # minimal ID3 header

        return SynthesisResult(
            text=text,
            voice=voice,
            audio_path=cache_path,
            duration=round(duration, 3),
            format=ext,
            cached=False,
            speed=speed,
            synthesized_at=datetime.now(),
        )

    def _write_minimal_wav(self, path: str) -> str:
        """写入最小合法 WAV 文件.

        创建 1 声道 8000Hz 8-bit 单声道 PCM WAV.
        """
        import struct

        sample_rate = 8000
        num_samples = max(1, sample_rate)  # 1 秒
        amplitude = 0

        with open(path, "wb") as f:
            # RIFF header
            f.write(b"RIFF")
            file_size = 36 + num_samples
            f.write(struct.pack("<I", file_size))
            f.write(b"WAVE")
            # fmt chunk
            f.write(b"fmt ")
            f.write(struct.pack("<I", 16))  # chunk size
            f.write(struct.pack("<H", 1))   # PCM
            f.write(struct.pack("<H", 1))   # mono
            f.write(struct.pack("<I", sample_rate))
            f.write(struct.pack("<I", sample_rate))  # byte rate
            f.write(struct.pack("<H", 1))   # block align
            f.write(struct.pack("<H", 8))   # bits per sample
            # data chunk
            f.write(b"data")
            f.write(struct.pack("<I", num_samples))
            for _ in range(num_samples):
                f.write(struct.pack("b", amplitude))

        return path

    def _write_minimal_ogg(self, path: str) -> str:
        """写入最小合法 OGG 文件头."""
        with open(path, "wb") as f:
            f.write(b"OggS")  # OGG capture pattern
            f.write(b"\x00")  # version
            f.write(b"\x00")  # header type
            f.write(b"\x00" * 8)  # granule position
        return path

    def _edge_synthesize(
        self, text: str, voice: str, speed: float, format: str
    ) -> SynthesisResult:
        """Edge TTS 后端合成.

        需要 edge-tts 包: pip install edge-tts
        """
        try:
            import edge_tts
        except ImportError:
            raise RuntimeError(
                "edge-tts not installed — run `pip install edge-tts`"
            )

        cache_path = self._cache_path(text, voice)
        ext = format
        if not cache_path.endswith(f".{ext}"):
            cache_path = cache_path.rsplit(".", 1)[0] + f".{ext}"

        # 计算语速偏移百分比
        rate_offset = int((speed - 1.0) * 100)
        rate_str = f"+{rate_offset}%Rate" if rate_offset >= 0 else f"{rate_offset}%Rate"

        try:
            communicate = edge_tts.Communicate(
                text, voice, rate=rate_str
            )
            communicate.save(cache_path).result()
        except Exception as e:
            raise RuntimeError(f"Edge TTS 合成失败: {e}") from e

        # 估算时长
        estimated_chars = len(text)
        base_rate = 4.0 if any("\u4e00" <= c <= "\u9fff" for c in text) else 3.0
        duration = estimated_chars / (base_rate * speed)

        return SynthesisResult(
            text=text,
            voice=voice,
            audio_path=cache_path,
            duration=round(duration, 3),
            format=ext,
            cached=False,
            speed=speed,
            synthesized_at=datetime.now(),
        )

    def _chat_synthesize(
        self, text: str, voice: str, speed: float, format: str
    ) -> SynthesisResult:
        """ChatTTS 后端合成.

        需要 chat-tts 包: pip install ChatTTS
        """
        try:
            import ChatTTS
        except ImportError:
            raise RuntimeError(
                "ChatTTS not installed — run `pip install ChatTTS`"
            )

        cache_path = self._cache_path(text, voice)
        ext = format
        if not cache_path.endswith(f".{ext}"):
            cache_path = cache_path.rsplit(".", 1)[0] + f".{ext}"

        try:
            chat = ChatTTS.Chat()
            chat.load()
            wav_data = chat.infer(text, split_text=True)
            import soundfile as sf
            sf.write(cache_path, wav_data[0], 24000)
        except Exception as e:
            raise RuntimeError(f"ChatTTS 合成失败: {e}") from e

        estimated_chars = len(text)
        base_rate = 4.0
        duration = estimated_chars / (base_rate * speed)

        return SynthesisResult(
            text=text,
            voice=voice,
            audio_path=cache_path,
            duration=round(duration, 3),
            format=ext,
            cached=False,
            speed=speed,
            synthesized_at=datetime.now(),
        )
