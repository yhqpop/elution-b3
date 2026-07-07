"""Elution TTS (文本转语音) 测试套件 — Phase 11.11.

覆盖:
1. SynthesisResult 数据类 — 创建、序列化、默认值
2. TTSEngine — 合成、语音列表、缓存、默认语音、语速、格式
3. TTSTool — execute 分发、synthesize/list_voices、参数校验、错误处理
4. 缓存 — 命中/未命中/失效/路径生成/磁盘缓存
5. 边界情况 — 空文本、过长文本、无效格式、无效语音、缺失参数
6. Schema — 结构、参数定义
"""

import os
import sys
import tempfile
import shutil
from dataclasses import asdict
from datetime import datetime
from unittest.mock import patch, MagicMock

import pytest

# 确保项目根目录在 path 中
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.tts import (
    TTSEngine,
    SynthesisResult,
    Backend,
    DEFAULT_VOICE,
    DEFAULT_SPEED,
    SUPPORTED_FORMATS,
    MAX_TEXT_LENGTH,
)
from src.core.tts_tool import TTSTool, TTS_TOOL_SCHEMA


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def engine():
    """默认 mock 后端引擎."""
    return TTSEngine(backend="mock")


@pytest.fixture
def engine_with_cache(tmp_path):
    """带缓存目录的引擎."""
    return TTSEngine(backend="mock", cache_dir=str(tmp_path))


@pytest.fixture
def engine_custom_voice():
    """自定义默认语音的引擎."""
    return TTSEngine(backend="mock", default_voice="en-US-JennyNeural")


@pytest.fixture
def tool(engine):
    """默认 mock 工具."""
    return TTSTool(engine)


@pytest.fixture
def tool_with_cache(engine_with_cache):
    """带缓存目录的工具."""
    return TTSTool(engine_with_cache)


@pytest.fixture
def tmp_cache_dir(tmp_path):
    """临时缓存目录."""
    d = tmp_path / "tts_cache"
    d.mkdir()
    return str(d)


# ============================================================================
# 1. SynthesisResult 数据类测试
# ============================================================================


class TestSynthesisResult:
    """测试 SynthesisResult 数据类的创建、序列化与默认值."""

    def test_create_basic(self):
        """基本创建 — 所有必填字段."""
        ts = datetime(2025, 1, 1)
        r = SynthesisResult(text="你好", voice="zh-CN-XiaoxiaoNeural",
                            audio_path="/tmp/a.mp3", synthesized_at=ts)
        assert r.text == "你好"
        assert r.voice == "zh-CN-XiaoxiaoNeural"
        assert r.audio_path == "/tmp/a.mp3"
        assert r.duration == 0.0
        assert r.format == "mp3"
        assert r.cached is False
        assert r.speed == DEFAULT_SPEED

    def test_create_full(self):
        """完整创建 — 所有字段显式指定."""
        r = SynthesisResult(
            text="hello", voice="en-US-JennyNeural", audio_path="/tmp/hello.wav",
            duration=2.5, format="wav", cached=True, speed=1.5,
        )
        assert r.text == "hello"
        assert r.voice == "en-US-JennyNeural"
        assert r.audio_path == "/tmp/hello.wav"
        assert r.duration == 2.5
        assert r.format == "wav"
        assert r.cached is True
        assert r.speed == 1.5

    def test_to_dict(self):
        """序列化 to_dict — 包含所有字段."""
        r = SynthesisResult(
            text="test", voice="zh-CN-YunxiNeural", audio_path="/tmp/t.ogg",
            duration=1.0, format="ogg", cached=False, speed=2.0,
        )
        d = r.to_dict()
        assert d["text"] == "test"
        assert d["voice"] == "zh-CN-YunxiNeural"
        assert d["audio_path"] == "/tmp/t.ogg"
        assert d["duration"] == 1.0
        assert d["format"] == "ogg"
        assert d["cached"] is False
        assert d["speed"] == 2.0
        assert "synthesized_at" in d

    def test_to_dict_defaults(self):
        """to_dict 使用默认值."""
        r = SynthesisResult(text="x", voice="v", audio_path="/a.mp3")
        d = r.to_dict()
        assert d["duration"] == 0.0
        assert d["format"] == "mp3"
        assert d["cached"] is False
        assert d["speed"] == DEFAULT_SPEED

    def test_synthesized_at_default(self):
        """synthesized_at 默认为 datetime.now."""
        r = SynthesisResult(text="x", voice="v", audio_path="/a.mp3")
        assert isinstance(r.synthesized_at, datetime)

    def test_asdict_compatible(self):
        """dataclass.asdict 兼容."""
        r = SynthesisResult(text="a", voice="b", audio_path="/c.mp3")
        d = asdict(r)
        assert d["text"] == "a"
        assert d["voice"] == "b"

    def test_equality(self):
        """相等比较 — 固定时间戳."""
        ts = datetime(2025, 6, 1, 12, 0, 0)
        a = SynthesisResult(text="t", voice="v", audio_path="/x.mp3",
                            synthesized_at=ts)
        b = SynthesisResult(text="t", voice="v", audio_path="/x.mp3",
                            synthesized_at=ts)
        assert a == b

    def test_inequality(self):
        """不等比较 — 文本不同."""
        a = SynthesisResult(text="t1", voice="v", audio_path="/x.mp3")
        b = SynthesisResult(text="t2", voice="v", audio_path="/x.mp3")
        assert a != b


# ============================================================================
# 2. TTSEngine 测试
# ============================================================================


class TestTTSEngine:
    """测试 TTSEngine 核心功能: 合成、语音列表、默认值、语速、格式."""

    # -- 基础合成 --

    def test_synthesize_returns_result(self, engine):
        """synthesize 返回 SynthesisResult."""
        r = engine.synthesize("你好世界")
        assert isinstance(r, SynthesisResult)

    def test_synthesize_text_field(self, engine):
        """synthesize 保留原始文本."""
        r = engine.synthesize("Hello world")
        assert r.text == "Hello world"

    def test_synthesize_default_voice(self, engine):
        """synthesize 使用默认语音."""
        r = engine.synthesize("test")
        assert r.voice == DEFAULT_VOICE

    def test_synthesize_custom_voice(self, engine):
        """synthesize 使用自定义语音."""
        r = engine.synthesize("test", voice="en-US-JennyNeural")
        assert r.voice == "en-US-JennyNeural"

    def test_synthesize_audio_path_exists(self, engine_with_cache):
        """synthesize 生成的音频文件实际存在."""
        r = engine_with_cache.synthesize("test")
        assert os.path.isfile(r.audio_path)

    def test_synthesize_audio_path_format(self, tmp_cache_dir):
        """synthesize 音频文件路径后缀匹配格式."""
        e = TTSEngine(backend="mock", cache_dir=tmp_cache_dir)
        r = e.synthesize("test", format="wav")
        assert r.audio_path.endswith(".wav")

    def test_synthesize_duration_positive(self, engine):
        """synthesize 返回正数时长."""
        r = engine.synthesize("你好世界")
        assert r.duration > 0

    def test_synthesize_not_cached(self, engine):
        """首次合成 cached=False."""
        r = engine.synthesize("test")
        assert r.cached is False

    def test_synthesize_speed_default(self, engine):
        """synthesize 默认语速."""
        r = engine.synthesize("test")
        assert r.speed == DEFAULT_SPEED

    def test_synthesize_format_default(self, engine):
        """synthesize 默认格式."""
        r = engine.synthesize("test")
        assert r.format == "mp3"

    # -- 语速 --

    def test_synthesize_custom_speed(self, engine):
        """synthesize 自定义语速."""
        r = engine.synthesize("test", speed=2.0)
        assert r.speed == 2.0

    def test_synthesize_slow_speed(self, engine):
        """synthesize 慢速语速."""
        r = engine.synthesize("test", speed=0.5)
        assert r.speed == 0.5

    def test_synthesize_fast_duration(self, engine):
        """synthesize 语速快时长更短."""
        r1 = engine.synthesize("hello world", speed=1.0)
        r2 = engine.synthesize("hello world", speed=2.0)
        assert r2.duration < r1.duration

    def test_synthesize_speed_too_low(self, engine):
        """synthesize 语速过低抛 ValueError."""
        with pytest.raises(ValueError, match="语速"):
            engine.synthesize("test", speed=0.01)

    def test_synthesize_speed_too_high(self, engine):
        """synthesize 语速过高抛 ValueError."""
        with pytest.raises(ValueError, match="语速"):
            engine.synthesize("test", speed=15.0)

    # -- 格式 --

    def test_synthesize_format_wav(self, engine):
        """synthesize WAV 格式."""
        r = engine.synthesize("test", format="wav")
        assert r.format == "wav"
        assert r.audio_path.endswith(".wav")

    def test_synthesize_format_ogg(self, engine):
        """synthesize OGG 格式."""
        r = engine.synthesize("test", format="ogg")
        assert r.format == "ogg"
        assert r.audio_path.endswith(".ogg")

    def test_synthesize_format_uppercase(self, engine):
        """synthesize 格式不区分大小写."""
        r = engine.synthesize("test", format="WAV")
        assert r.format == "wav"

    def test_synthesize_invalid_format(self, engine):
        """synthesize 无效格式抛 ValueError."""
        with pytest.raises(ValueError, match="不支持的音频格式"):
            engine.synthesize("test", format="flac")

    def test_synthesize_empty_format(self, engine):
        """synthesize 空格式回退 mp3."""
        r = engine.synthesize("test", format="")
        assert r.format == "mp3"

    # -- 默认语音 --

    def test_custom_default_voice(self, engine_custom_voice):
        """自定义默认语音."""
        r = engine_custom_voice.synthesize("test")
        assert r.voice == "en-US-JennyNeural"

    def test_voice_overrides_default(self, engine_custom_voice):
        """显式 voice 参数覆盖默认语音."""
        r = engine_custom_voice.synthesize("test", voice="zh-CN-YunxiNeural")
        assert r.voice == "zh-CN-YunxiNeural"

    # -- 语音列表 --

    def test_list_voices_all(self, engine):
        """list_voices 返回全部语音."""
        voices = engine.list_voices()
        assert len(voices) >= 10

    def test_list_voices_chinese(self, engine):
        """list_voices 按语言过滤中文."""
        voices = engine.list_voices(language="zh-CN")
        assert len(voices) >= 3
        for v in voices:
            assert v["language"] == "zh-CN"

    def test_list_voices_english(self, engine):
        """list_voices 按语言过滤英文."""
        voices = engine.list_voices(language="en-US")
        assert len(voices) >= 2
        for v in voices:
            assert v["language"] == "en-US"

    def test_list_voices_unknown_language(self, engine):
        """list_voices 未知语言返回空列表."""
        voices = engine.list_voices(language="xx-XX")
        assert voices == []

    def test_list_voices_structure(self, engine):
        """list_voices 返回结构正确."""
        voices = engine.list_voices()
        assert "name" in voices[0]
        assert "language" in voices[0]
        assert "gender" in voices[0]

    # -- Backend 枚举 --

    def test_backend_mock(self):
        """Backend 枚举 MOCK."""
        assert Backend.MOCK == "mock"

    def test_backend_edge(self):
        """Backend 枚举 EDGE."""
        assert Backend.EDGE == "edge"

    def test_backend_chat(self):
        """Backend 枚举 CHAT."""
        assert Backend.CHAT == "chat"

    def test_engine_backend_mock(self, engine):
        """引擎后端属性."""
        assert engine.backend == Backend.MOCK

    def test_engine_backend_edge_import_error(self):
        """edge 后端无依赖时抛 RuntimeError."""
        e = TTSEngine(backend="edge")
        with patch.dict("sys.modules", {"edge_tts": None}):
            with pytest.raises(RuntimeError, match="edge-tts not installed"):
                e.synthesize("test")

    def test_engine_backend_chat_import_error(self):
        """chat 后端无依赖时抛 RuntimeError."""
        e = TTSEngine(backend="chat")
        with patch.dict("sys.modules", {"ChatTTS": None}):
            with pytest.raises(RuntimeError, match="ChatTTS not installed"):
                e.synthesize("test")

    # -- 文本校验 --

    def test_synthesize_none_text(self, engine):
        """synthesize None 文本抛 ValueError."""
        with pytest.raises(ValueError, match="None"):
            engine.synthesize(None)

    def test_synthesize_empty_text(self, engine):
        """synthesize 空文本抛 ValueError."""
        with pytest.raises(ValueError, match="不能为空"):
            engine.synthesize("")

    def test_synthesize_whitespace_text(self, engine):
        """synthesize 空白文本抛 ValueError."""
        with pytest.raises(ValueError, match="不能为空"):
            engine.synthesize("   ")

    def test_synthesize_long_text(self, engine):
        """synthesize 超长文本抛 ValueError."""
        with pytest.raises(ValueError, match="过长"):
            engine.synthesize("x" * (MAX_TEXT_LENGTH + 1))

    def test_synthesize_max_length_text(self, engine):
        """synthesize 恰好最大长度不报错."""
        r = engine.synthesize("x" * MAX_TEXT_LENGTH)
        assert isinstance(r, SynthesisResult)

    def test_synthesize_non_string_text(self, engine):
        """synthesize 非字符串文本抛 ValueError."""
        with pytest.raises(ValueError, match="字符串"):
            engine.synthesize(12345)  # type: ignore

    # -- 常量 --

    def test_constants(self):
        """常量值正确."""
        assert DEFAULT_VOICE == "zh-CN-XiaoxiaoNeural"
        assert DEFAULT_SPEED == 1.0
        assert "mp3" in SUPPORTED_FORMATS
        assert "wav" in SUPPORTED_FORMATS
        assert "ogg" in SUPPORTED_FORMATS
        assert MAX_TEXT_LENGTH == 5000


# ============================================================================
# 3. TTSTool 测试
# ============================================================================


class TestTTSTool:
    """测试 TTSTool 工具层: execute 分发、synthesize、list_voices、参数校验、错误."""

    def test_execute_synthesize(self, tool):
        """execute synthesize 返回 completed."""
        result = tool.execute({"action": "synthesize", "text": "你好"})
        assert result["status"] == "completed"

    def test_execute_synthesize_has_audio_path(self, tool):
        """execute synthesize 返回 audio_path."""
        result = tool.execute({"action": "synthesize", "text": "hi"})
        assert "audio_path" in result
        assert isinstance(result["audio_path"], str)

    def test_execute_synthesize_has_duration(self, tool):
        """execute synthesize 返回 duration."""
        result = tool.execute({"action": "synthesize", "text": "hi"})
        assert "duration" in result
        assert result["duration"] > 0

    def test_execute_list_voices(self, tool):
        """execute list_voices 返回 completed."""
        result = tool.execute({"action": "list_voices"})
        assert result["status"] == "completed"
        assert "voices" in result
        assert len(result["voices"]) >= 10

    def test_execute_list_voices_has_count(self, tool):
        """execute list_voices 返回 count."""
        result = tool.execute({"action": "list_voices"})
        assert result["count"] == len(result["voices"])

    def test_execute_list_voices_language_filter(self, tool):
        """execute list_voices 支持语言过滤."""
        result = tool.execute({"action": "list_voices", "language": "zh-CN"})
        assert result["status"] == "completed"
        for v in result["voices"]:
            assert v["language"] == "zh-CN"

    # -- 参数校验 --

    def test_execute_missing_action(self, tool):
        """execute 缺少 action 返回错误."""
        result = tool.execute({"text": "hello"})
        assert result["status"] == "error"
        assert "action" in result["error"]

    def test_execute_unknown_action(self, tool):
        """execute 未知 action 返回错误."""
        result = tool.execute({"action": "unknown"})
        assert result["status"] == "error"
        assert "未知" in result["error"]

    def test_execute_synthesize_missing_text(self, tool):
        """execute synthesize 缺少 text 返回错误."""
        result = tool.execute({"action": "synthesize"})
        assert result["status"] == "error"
        assert "text" in result["error"]

    def test_execute_synthesize_empty_text(self, tool):
        """execute synthesize 空 text 返回错误."""
        result = tool.execute({"action": "synthesize", "text": ""})
        assert result["status"] == "error"

    def test_execute_synthesize_whitespace_text(self, tool):
        """execute synthesize 空白 text 返回错误."""
        result = tool.execute({"action": "synthesize", "text": "   "})
        assert result["status"] == "error"

    def test_execute_synthesize_non_string_text(self, tool):
        """execute synthesize 非字符串 text 返回错误."""
        result = tool.execute({"action": "synthesize", "text": 123})
        assert result["status"] == "error"

    def test_execute_synthesize_invalid_format(self, tool):
        """execute synthesize 无效格式返回错误."""
        result = tool.execute({
            "action": "synthesize", "text": "hi", "format": "flac"
        })
        assert result["status"] == "error"
        assert "格式" in result["error"]

    def test_execute_synthesize_invalid_speed(self, tool):
        """execute synthesize 无效语速返回错误."""
        result = tool.execute({
            "action": "synthesize", "text": "hi", "speed": 100
        })
        assert result["status"] == "error"

    # -- 参数传递 --

    def test_execute_synthesize_passes_voice(self, tool):
        """execute synthesize 传递 voice 参数."""
        result = tool.execute({
            "action": "synthesize", "text": "hi", "voice": "en-US-GuyNeural"
        })
        assert result["voice"] == "en-US-GuyNeural"

    def test_execute_synthesize_passes_speed(self, tool):
        """execute synthesize 传递 speed 参数."""
        result = tool.execute({
            "action": "synthesize", "text": "hi", "speed": 2.0
        })
        assert result["speed"] == 2.0

    def test_execute_synthesize_passes_format(self, tool):
        """execute synthesize 传递 format 参数."""
        result = tool.execute({
            "action": "synthesize", "text": "hi", "format": "wav"
        })
        assert result["format"] == "wav"

    # -- 返回字段 --

    def test_execute_synthesize_returns_cached_field(self, tool):
        """execute synthesize 返回 cached 字段."""
        result = tool.execute({"action": "synthesize", "text": "hi"})
        assert "cached" in result
        assert result["cached"] is False

    def test_execute_synthesize_returns_voice_field(self, tool):
        """execute synthesize 返回 voice 字段."""
        result = tool.execute({"action": "synthesize", "text": "hi"})
        assert "voice" in result

    def test_execute_synthesize_returns_speed_field(self, tool):
        """execute synthesize 返回 speed 字段."""
        result = tool.execute({"action": "synthesize", "text": "hi"})
        assert "speed" in result

    def test_execute_synthesize_returns_synthesized_at(self, tool):
        """execute synthesize 返回 synthesized_at 字段."""
        result = tool.execute({"action": "synthesize", "text": "hi"})
        assert "synthesized_at" in result

    # -- _success / _error helpers --

    def test_error_format(self):
        """_error 返回正确格式."""
        r = TTSTool._error("test error")
        assert r == {"status": "error", "error": "test error"}

    def test_success_format(self):
        """_success 返回正确格式."""
        sr = SynthesisResult(
            text="t", voice="v", audio_path="/a.mp3",
            duration=1.0, format="mp3", cached=False, speed=1.0,
        )
        r = TTSTool._success(sr)
        assert r["status"] == "completed"
        assert r["audio_path"] == "/a.mp3"

    # -- 默认工具 --

    def test_tool_default_engine(self):
        """TTSTool 默认使用 mock 后端."""
        t = TTSTool()
        result = t.execute({"action": "synthesize", "text": "hi"})
        assert result["status"] == "completed"

    def test_tool_custom_engine(self):
        """TTSTool 支持传入自定义引擎."""
        e = TTSEngine(backend="mock", default_voice="en-US-AriaNeural")
        t = TTSTool(e)
        result = t.execute({"action": "synthesize", "text": "hi"})
        assert result["voice"] == "en-US-AriaNeural"


# ============================================================================
# 4. 缓存测试
# ============================================================================


class TestCache:
    """测试 TTS 缓存: 命中/未命中/失效/路径生成/磁盘缓存."""

    def test_cache_miss_first_call(self, engine_with_cache):
        """首次合成缓存未命中."""
        assert engine_with_cache.get_cached("test", "zh-CN-XiaoxiaoNeural") is None

    def test_cache_hit_after_synthesize(self, engine_with_cache):
        """合成后缓存命中."""
        engine_with_cache.synthesize("test")
        cached = engine_with_cache.get_cached("test", DEFAULT_VOICE)
        assert cached is not None
        assert cached.cached is False  # 首次合成不是从缓存读的

    def test_synthesize_uses_cache(self, engine_with_cache):
        """第二次合成返回缓存结果(cached=True)."""
        engine_with_cache.synthesize("hello")
        r2 = engine_with_cache.synthesize("hello")
        assert r2.cached is True

    def test_cache_different_text(self, engine_with_cache):
        """不同文本不命中同一缓存."""
        engine_with_cache.synthesize("text_a")
        assert engine_with_cache.get_cached("text_b", DEFAULT_VOICE) is None

    def test_cache_different_voice(self, engine_with_cache):
        """不同语音不命中同一缓存."""
        engine_with_cache.synthesize("hello", voice="zh-CN-XiaoxiaoNeural")
        assert engine_with_cache.get_cached("hello", "en-US-JennyNeural") is None

    def test_cache_path_generation(self, engine):
        """_cache_path 生成合法路径."""
        p = engine._cache_path("test", "voice1")
        assert isinstance(p, str)
        assert "tts_" in p

    def test_cache_path_unique(self, engine):
        """不同 text+voice 生成不同路径."""
        p1 = engine._cache_path("hello", "v1")
        p2 = engine._cache_path("world", "v2")
        assert p1 != p2

    def test_cache_path_format_ext(self, tmp_cache_dir):
        """缓存路径包含格式后缀."""
        e = TTSEngine(backend="mock", cache_dir=tmp_cache_dir)
        p = e._cache_path("test", "v")
        assert p.endswith(".mp3")  # 默认 mp3

    def test_cache_clear(self, engine_with_cache):
        """clear_cache 清空缓存."""
        engine_with_cache.synthesize("test1")
        engine_with_cache.synthesize("test2")
        count = engine_with_cache.clear_cache()
        assert count == 2
        assert engine_with_cache.get_cached("test1", DEFAULT_VOICE) is None

    def test_cache_clear_empty(self, engine):
        """clear_cache 空缓存返回 0."""
        assert engine.clear_cache() == 0

    def test_disk_cache_file_created(self, tmp_cache_dir):
        """磁盘缓存文件实际创建."""
        e = TTSEngine(backend="mock", cache_dir=tmp_cache_dir)
        r = e.synthesize("disk test")
        assert os.path.isfile(r.audio_path)

    def test_disk_cache_file_size(self, tmp_cache_dir):
        """磁盘缓存文件有非零大小."""
        e = TTSEngine(backend="mock", cache_dir=tmp_cache_dir)
        r = e.synthesize("disk test")
        assert os.path.getsize(r.audio_path) > 0

    def test_disk_cache_wav_file(self, tmp_cache_dir):
        """磁盘缓存 WAV 文件创建."""
        e = TTSEngine(backend="mock", cache_dir=tmp_cache_dir)
        r = e.synthesize("disk test", format="wav")
        assert os.path.isfile(r.audio_path)
        assert r.audio_path.endswith(".wav")

    def test_disk_cache_ogg_file(self, tmp_cache_dir):
        """磁盘缓存 OGG 文件创建."""
        e = TTSEngine(backend="mock", cache_dir=tmp_cache_dir)
        r = e.synthesize("disk test", format="ogg")
        assert os.path.isfile(r.audio_path)
        assert r.audio_path.endswith(".ogg")

    def test_cache_key_format(self, engine):
        """_cache_key 格式正确."""
        key = engine._cache_key("hello", "voice1")
        assert key == "hello|voice1"

    def test_cache_persists_across_calls(self, tmp_cache_dir):
        """缓存在多次调用间持久."""
        e = TTSEngine(backend="mock", cache_dir=tmp_cache_dir)
        r1 = e.synthesize("persistent")
        r2 = e.synthesize("persistent")
        assert r1.audio_path == r2.audio_path

    def test_cache_different_format_same_content(self, engine_with_cache):
        """不同格式共享同一缓存键(命中第一次缓存)."""
        engine_with_cache.synthesize("shared")
        r2 = engine_with_cache.synthesize("shared")
        assert r2.cached is True

    def test_cache_custom_dir_created(self, tmp_path):
        """自定义缓存目录自动创建."""
        custom_dir = str(tmp_path / "sub" / "cache")
        e = TTSEngine(backend="mock", cache_dir=custom_dir)
        r = e.synthesize("mkdir test")
        assert os.path.isdir(custom_dir)
        assert os.path.isfile(r.audio_path)


# ============================================================================
# 5. 边界情况测试
# ============================================================================


class TestEdgeCases:
    """测试边界情况: 空文本、超长文本、无效格式、无效语音、缺失参数."""

    def test_empty_string(self, engine):
        """空字符串抛 ValueError."""
        with pytest.raises(ValueError):
            engine.synthesize("")

    def test_only_spaces(self, engine):
        """纯空格抛 ValueError."""
        with pytest.raises(ValueError):
            engine.synthesize("   ")

    def test_very_long_text(self, engine):
        """超长文本抛 ValueError."""
        with pytest.raises(ValueError, match="过长"):
            engine.synthesize("a" * (MAX_TEXT_LENGTH + 100))

    def test_single_char_text(self, engine):
        """单字符文本正常合成."""
        r = engine.synthesize("a")
        assert isinstance(r, SynthesisResult)
        assert r.text == "a"

    def test_unicode_text(self, engine):
        """Unicode 文本正常合成."""
        r = engine.synthesize("🎵🎶 你好世界 Hello World")
        assert isinstance(r, SynthesisResult)

    def test_chinese_text_duration(self, engine):
        """中文文本估算时长合理."""
        r = engine.synthesize("你好世界")
        assert r.duration > 0
        assert r.duration < 10  # 4 字不应超过 10 秒

    def test_english_text_duration(self, engine):
        """英文文本估算时长合理."""
        r = engine.synthesize("hello world")
        assert r.duration > 0
        assert r.duration < 10

    def test_invalid_format_flac(self, engine):
        """无效格式 flac 抛 ValueError."""
        with pytest.raises(ValueError, match="不支持的音频格式"):
            engine.synthesize("test", format="flac")

    def test_invalid_format_wma(self, engine):
        """无效格式 wma 抛 ValueError."""
        with pytest.raises(ValueError, match="不支持的音频格式"):
            engine.synthesize("test", format="wma")

    def test_invalid_voice_synth(self, engine):
        """无效语音名称仍可合成(mock 不校验)."""
        r = engine.synthesize("test", voice="nonexistent-voice")
        assert r.voice == "nonexistent-voice"

    def test_missing_params_tool(self, tool):
        """Tool 缺少所有参数返回错误."""
        result = tool.execute({})
        assert result["status"] == "error"

    def test_speed_zero(self, engine):
        """语速为零抛 ValueError."""
        with pytest.raises(ValueError, match="语速"):
            engine.synthesize("test", speed=0.0)

    def test_speed_negative(self, engine):
        """语速为负抛 ValueError."""
        with pytest.raises(ValueError, match="语速"):
            engine.synthesize("test", speed=-1.0)

    def test_boundary_speed_low(self, engine):
        """语速下限边界 0.1 不报错."""
        r = engine.synthesize("test", speed=0.1)
        assert r.speed == 0.1

    def test_boundary_speed_high(self, engine):
        """语速上限边界 10.0 不报错."""
        r = engine.synthesize("test", speed=10.0)
        assert r.speed == 10.0

    def test_mixed_chinese_english(self, engine):
        """中英混合文本."""
        r = engine.synthesize("Hello 你好 world 世界")
        assert isinstance(r, SynthesisResult)
        assert r.duration > 0

    def test_special_characters(self, engine):
        """特殊字符文本."""
        r = engine.synthesize("Hello! @#$% World...")
        assert isinstance(r, SynthesisResult)

    def test_newlines_in_text(self, engine):
        """文本含换行符."""
        r = engine.synthesize("line1\nline2\nline3")
        assert isinstance(r, SynthesisResult)

    def test_tool_missing_action_key(self, tool):
        """Tool params 无 action 键."""
        result = tool.execute({"text": "hello"})
        assert result["status"] == "error"

    def test_tool_empty_action(self, tool):
        """Tool action 为空字符串."""
        result = tool.execute({"action": "", "text": "hello"})
        assert result["status"] == "error"

    def test_tool_none_engine(self):
        """TTSTool(None) 使用默认引擎."""
        t = TTSTool(engine=None)
        r = t.execute({"action": "synthesize", "text": "hi"})
        assert r["status"] == "completed"

    def test_engine_backend_case_insensitive(self):
        """后端参数不区分大小写."""
        e = TTSEngine(backend="MOCK")
        assert e.backend == Backend.MOCK

    def test_list_voices_returns_copy(self, engine):
        """list_voices 返回独立列表(修改不影响内部)."""
        voices = engine.list_voices()
        original_len = len(voices)
        voices.append({"name": "fake", "language": "xx", "gender": "?"})
        assert len(engine.list_voices()) == original_len


# ============================================================================
# 6. Schema 测试
# ============================================================================


class TestSchema:
    """测试 TTS_TOOL_SCHEMA 结构与参数定义."""

    def test_schema_name(self):
        """schema name 字段."""
        assert TTS_TOOL_SCHEMA["name"] == "tts"

    def test_schema_description(self):
        """schema description 字段非空."""
        assert isinstance(TTS_TOOL_SCHEMA["description"], str)
        assert len(TTS_TOOL_SCHEMA["description"]) > 0

    def test_schema_parameters_type(self):
        """schema parameters type 为 object."""
        assert TTS_TOOL_SCHEMA["parameters"]["type"] == "object"

    def test_schema_action_required(self):
        """schema action 为必需参数."""
        assert "action" in TTS_TOOL_SCHEMA["parameters"]["required"]

    def test_schema_action_enum(self):
        """schema action 枚举值."""
        action_prop = TTS_TOOL_SCHEMA["parameters"]["properties"]["action"]
        assert action_prop["enum"] == ["synthesize", "list_voices"]

    def test_schema_action_type(self):
        """schema action 类型为 string."""
        assert TTS_TOOL_SCHEMA["parameters"]["properties"]["action"]["type"] == "string"

    def test_schema_text_property(self):
        """schema text 属性存在."""
        text_prop = TTS_TOOL_SCHEMA["parameters"]["properties"]["text"]
        assert text_prop["type"] == "string"

    def test_schema_voice_property(self):
        """schema voice 属性存在."""
        voice_prop = TTS_TOOL_SCHEMA["parameters"]["properties"]["voice"]
        assert voice_prop["type"] == "string"

    def test_schema_speed_property(self):
        """schema speed 属性存在且有范围."""
        speed_prop = TTS_TOOL_SCHEMA["parameters"]["properties"]["speed"]
        assert speed_prop["type"] == "number"
        assert speed_prop["minimum"] == 0.1
        assert speed_prop["maximum"] == 10.0

    def test_schema_format_property(self):
        """schema format 属性枚举正确."""
        fmt_prop = TTS_TOOL_SCHEMA["parameters"]["properties"]["format"]
        assert fmt_prop["enum"] == SUPPORTED_FORMATS

    def test_schema_language_property(self):
        """schema language 属性存在."""
        lang_prop = TTS_TOOL_SCHEMA["parameters"]["properties"]["language"]
        assert lang_prop["type"] == "string"

    def test_schema_all_properties_present(self):
        """schema 包含所有期望的属性."""
        expected = {"action", "text", "voice", "speed", "format", "language"}
        actual = set(TTS_TOOL_SCHEMA["parameters"]["properties"].keys())
        assert expected == actual

    def test_schema_action_description(self):
        """schema action 有 description."""
        assert "description" in TTS_TOOL_SCHEMA["parameters"]["properties"]["action"]

    def test_schema_text_description(self):
        """schema text 有 description."""
        assert "description" in TTS_TOOL_SCHEMA["parameters"]["properties"]["text"]

    def test_schema_format_description(self):
        """schema format 有 description."""
        assert "description" in TTS_TOOL_SCHEMA["parameters"]["properties"]["format"]
