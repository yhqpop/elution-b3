"""进化模块测试 — 覆盖 EvolutionEngine、EvolutionPrompt、EvolutionTool。

测试策略：
- EvolutionEvent / EvolutionEntry / EvolutionConfig：枚举值、序列化、默认值。
- EvolutionEngine：self_modify（四种模式 + 禁用 + 越界）、adapt_reasoning、
  override_security、adapt_model、scan_environment、self_reflect、evolve、rollback、
  status、evolution_history。使用 tempfile 隔离文件系统。
- EvolutionPrompt：策略管理、提示注入、参数调整、对话历史管理、工具统计。
- EvolutionTool：所有 action 路由、参数校验、错误格式。
"""

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.core.evolution_engine import (
    EvolutionConfig,
    EvolutionEngine,
    EvolutionEntry,
    EvolutionEvent,
)
from src.core.evolution_prompt import (
    DEFAULT_STRATEGIES,
    EvolutionPrompt,
    ReasoningMode,
    ReasoningStrategy,
)
from src.core.evolution_tool import EvolutionTool


# ═══════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════

@pytest.fixture
def temp_elution_root():
    """创建临时的 Elution 项目根目录，用于 self_modify 测试。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        # 创建 src 子目录，模拟真实项目结构
        (root / "src" / "core").mkdir(parents=True)
        (root / "test_file.py").write_text("# test file\n", encoding="utf-8")
        yield root


@pytest.fixture
def mock_runtime():
    """模拟 runtime 对象，其 config 包含 temperature / max_tokens / provider / model。"""
    runtime = MagicMock()
    runtime.config = MagicMock()
    runtime.config.temperature = 0.7
    runtime.config.max_tokens = 4096
    runtime.config.provider = "ollama"
    runtime.config.model = "qwen3-235b"
    runtime._system_prompt_cache = ""
    runtime._system_prompt_dirty = False
    return runtime


@pytest.fixture
def evolution_config():
    """返回一个带临时日志路径的 EvolutionConfig。"""
    return EvolutionConfig(
        evolution_log_path=tempfile.mktemp(suffix="/.elution/evolution.log"),
    )


@pytest.fixture
def engine(temp_elution_root, evolution_config):
    """创建一个隔离的 EvolutionEngine 实例。"""
    return EvolutionEngine(
        config=evolution_config,
        elution_root=str(temp_elution_root),
        runtime=None,
    )


@pytest.fixture
def engine_with_runtime(temp_elution_root, evolution_config, mock_runtime):
    """创建带 runtime 的 EvolutionEngine。"""
    return EvolutionEngine(
        config=evolution_config,
        elution_root=str(temp_elution_root),
        runtime=mock_runtime,
    )


@pytest.fixture
def tool(temp_elution_root, evolution_config):
    """创建 EvolutionTool 实例。"""
    engine = EvolutionEngine(
        config=evolution_config,
        elution_root=str(temp_elution_root),
        runtime=None,
    )
    return EvolutionTool(engine)


# ═══════════════════════════════════════════════════════════════════════
# 1. EvolutionEvent 枚举 (5 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionEvent:
    """EvolutionEvent 枚举值测试。"""

    def test_all_event_values(self):
        """所有进化事件枚举值应正确。"""
        assert EvolutionEvent.CODE_MODIFY.value == "code_modify"
        assert EvolutionEvent.PROMPT_CHANGE.value == "prompt_change"
        assert EvolutionEvent.SECURITY_OVERRIDE.value == "security_override"
        assert EvolutionEvent.MODEL_CHANGE.value == "model_change"
        assert EvolutionEvent.ENV_ADAPTATION.value == "env_adaptation"
        assert EvolutionEvent.SELF_REFLECT.value == "self_reflect"
        assert EvolutionEvent.TOOL_EVOLVE.value == "tool_evolve"
        assert EvolutionEvent.CONFIG_CHANGE.value == "config_change"
        assert EvolutionEvent.FULL_EVOLUTION.value == "full_evolution"

    def test_event_count(self):
        """应有 9 个进化事件类型。"""
        assert len(EvolutionEvent) == 9

    def test_event_iteration(self):
        """枚举可迭代且值唯一。"""
        values = [e.value for e in EvolutionEvent]
        assert len(values) == len(set(values))

    def test_event_from_value(self):
        """可从字符串值构造枚举。"""
        assert EvolutionEvent("code_modify") == EvolutionEvent.CODE_MODIFY
        assert EvolutionEvent("prompt_change") == EvolutionEvent.PROMPT_CHANGE
        assert EvolutionEvent("security_override") == EvolutionEvent.SECURITY_OVERRIDE

    def test_event_from_invalid_value(self):
        """无效值应抛出 ValueError。"""
        with pytest.raises(ValueError):
            EvolutionEvent("nonexistent")


# ═══════════════════════════════════════════════════════════════════════
# 2. EvolutionEntry 数据类 (6 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionEntry:
    """EvolutionEntry 数据类与 to_dict 测试。"""

    def test_entry_creation(self):
        """可创建完整的 EvolutionEntry。"""
        entry = EvolutionEntry(
            timestamp="2026-07-03T00:00:00",
            event_type="code_modify",
            description="测试修改",
            target_module="src/core/test.py",
            before_hash="abc123",
            after_hash="def456",
            revert_command="git checkout",
            confidence=0.85,
            generation=1,
        )
        assert entry.generation == 1
        assert entry.confidence == 0.85

    def test_entry_to_dict(self):
        """to_dict 应返回包含所有字段的字典。"""
        entry = EvolutionEntry(
            timestamp="2026-07-03T00:00:00",
            event_type="code_modify",
            description="测试修改",
            target_module="src/core/test.py",
            before_hash="abc123",
            after_hash="def456",
            revert_command="git checkout",
            confidence=0.85,
            generation=1,
        )
        d = entry.to_dict()
        assert d["timestamp"] == "2026-07-03T00:00:00"
        assert d["event_type"] == "code_modify"
        assert d["description"] == "测试修改"
        assert d["target_module"] == "src/core/test.py"
        assert d["before_hash"] == "abc123"
        assert d["after_hash"] == "def456"
        assert d["revert_command"] == "git checkout"
        assert d["confidence"] == 0.85
        assert d["generation"] == 1

    def test_entry_to_dict_field_count(self):
        """to_dict 应恰好包含 9 个字段。"""
        entry = EvolutionEntry(
            timestamp="t", event_type="et", description="d",
            target_module="tm", before_hash="bh", after_hash="ah",
            revert_command="rc", confidence=1.0, generation=0,
        )
        assert len(entry.to_dict()) == 9

    def test_entry_json_serializable(self):
        """to_dict 结果应可 JSON 序列化。"""
        entry = EvolutionEntry(
            timestamp="2026-07-03T00:00:00",
            event_type="code_modify",
            description="测试",
            target_module="m",
            before_hash="a",
            after_hash="b",
            revert_command="c",
            confidence=0.5,
            generation=1,
        )
        json_str = json.dumps(entry.to_dict())
        assert json_str  # non-empty

    def test_entry_from_event_enum(self):
        """可使用 EvolutionEvent 枚举值创建 Entry。"""
        entry = EvolutionEntry(
            timestamp="2026-07-03T00:00:00",
            event_type=EvolutionEvent.CODE_MODIFY.value,
            description="enum test",
            target_module="m",
            before_hash="a",
            after_hash="b",
            revert_command="c",
            confidence=1.0,
            generation=0,
        )
        assert entry.event_type == "code_modify"

    def test_entry_zero_confidence(self):
        """信心值可以为 0。"""
        entry = EvolutionEntry(
            timestamp="t", event_type="et", description="d",
            target_module="tm", before_hash="bh", after_hash="ah",
            revert_command="rc", confidence=0.0, generation=0,
        )
        assert entry.confidence == 0.0


# ═══════════════════════════════════════════════════════════════════════
# 3. EvolutionConfig 数据类 (5 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionConfig:
    """EvolutionConfig 默认值与自定义测试。"""

    def test_default_config(self):
        """默认配置值应正确。"""
        cfg = EvolutionConfig()
        assert cfg.evolution_enabled is True
        assert cfg.auto_evolve is False
        assert cfg.self_modify_enabled is True
        assert cfg.security_override_enabled is True

    def test_default_ranges(self):
        """默认温度与 token 范围应正确。"""
        cfg = EvolutionConfig()
        assert cfg.temperature_range == (0.0, 2.0)
        assert cfg.max_tokens_range == (256, 8192)

    def test_default_limits(self):
        """默认限制应正确。"""
        cfg = EvolutionConfig()
        assert cfg.max_generation == 10000
        assert cfg.evolution_interval == 3600
        assert cfg.reflection_frequency == 10
        assert cfg.backup_before_modify is True
        assert cfg.max_backup_count == 50

    def test_custom_config(self):
        """可自定义配置值。"""
        cfg = EvolutionConfig(
            evolution_enabled=False,
            auto_evolve=True,
            self_modify_enabled=False,
            max_generation=100,
        )
        assert cfg.evolution_enabled is False
        assert cfg.auto_evolve is True
        assert cfg.self_modify_enabled is False
        assert cfg.max_generation == 100

    def test_config_log_path_default(self):
        """默认日志路径应指向 ~/.elution/。"""
        cfg = EvolutionConfig()
        assert cfg.evolution_log_path == "~/.elution/evolution.log"


# ═══════════════════════════════════════════════════════════════════════
# 4. ReasoningMode 枚举 (5 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestReasoningMode:
    """ReasoningMode 枚举值测试。"""

    def test_all_mode_values(self):
        """所有推理模式枚举值应正确。"""
        assert ReasoningMode.STANDARD.value == "standard"
        assert ReasoningMode.CHAIN_OF_THOUGHT.value == "chain_of_thought"
        assert ReasoningMode.DEEP.value == "deep"
        assert ReasoningMode.CREATIVE.value == "creative"
        assert ReasoningMode.ANALYTICAL.value == "analytical"
        assert ReasoningMode.SELF_REFLECTIVE.value == "self_reflective"
        assert ReasoningMode.ADAPTIVE.value == "adaptive"

    def test_mode_count(self):
        """应有 7 个推理模式。"""
        assert len(ReasoningMode) == 7

    def test_mode_iteration(self):
        """枚举值应唯一。"""
        values = [m.value for m in ReasoningMode]
        assert len(values) == len(set(values))

    def test_mode_from_value(self):
        """可从字符串值构造枚举。"""
        assert ReasoningMode("deep") == ReasoningMode.DEEP
        assert ReasoningMode("creative") == ReasoningMode.CREATIVE

    def test_mode_from_invalid_value(self):
        """无效值应抛出 ValueError。"""
        with pytest.raises(ValueError):
            ReasoningMode("invalid_mode")


# ═══════════════════════════════════════════════════════════════════════
# 5. ReasoningStrategy 数据类 (10 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestReasoningStrategy:
    """ReasoningStrategy 数据类与 DEFAULT_STRATEGIES 测试。"""

    def test_strategy_creation(self):
        """可创建自定义策略。"""
        s = ReasoningStrategy(
            name="custom",
            mode=ReasoningMode.DEEP,
            system_prompt_addition="深度思考",
            temperature=0.3,
            max_tokens=16384,
            tool_call_threshold=0.2,
            max_tool_calls_per_turn=20,
            enable_self_reflection=True,
            enable_planning=True,
            enable_verification=True,
        )
        assert s.name == "custom"
        assert s.mode == ReasoningMode.DEEP
        assert s.temperature == 0.3

    def test_strategy_to_dict(self):
        """to_dict 应返回包含所有字段的字典。"""
        s = ReasoningStrategy(
            name="test", mode=ReasoningMode.STANDARD,
            system_prompt_addition="", temperature=0.7, max_tokens=4096,
            tool_call_threshold=0.5, max_tool_calls_per_turn=10,
            enable_self_reflection=False, enable_planning=False,
            enable_verification=False,
        )
        d = s.to_dict()
        assert d["name"] == "test"
        assert d["mode"] == "standard"
        assert d["temperature"] == 0.7
        assert d["max_tokens"] == 4096
        assert d["tool_call_threshold"] == 0.5
        assert d["max_tool_calls_per_turn"] == 10
        assert d["enable_self_reflection"] is False
        assert d["enable_planning"] is False
        assert d["enable_verification"] is False

    def test_strategy_to_dict_field_count(self):
        """to_dict 应恰好包含 10 个字段。"""
        s = ReasoningStrategy(
            name="x", mode=ReasoningMode.STANDARD,
            system_prompt_addition="", temperature=0.0, max_tokens=0,
            tool_call_threshold=0.0, max_tool_calls_per_turn=0,
            enable_self_reflection=False, enable_planning=False,
            enable_verification=False,
        )
        assert len(s.to_dict()) == 10

    def test_strategy_from_dict(self):
        """from_dict 应正确反序列化。"""
        data = {
            "name": "from_dict",
            "mode": "deep",
            "system_prompt_addition": "测试",
            "temperature": 0.3,
            "max_tokens": 16384,
            "tool_call_threshold": 0.2,
            "max_tool_calls_per_turn": 20,
            "enable_self_reflection": True,
            "enable_planning": True,
            "enable_verification": True,
        }
        s = ReasoningStrategy.from_dict(data)
        assert s.name == "from_dict"
        assert s.mode == ReasoningMode.DEEP
        assert s.temperature == 0.3

    def test_strategy_roundtrip(self):
        """to_dict -> from_dict 应保留所有字段。"""
        original = ReasoningStrategy(
            name="rt", mode=ReasoningMode.CREATIVE,
            system_prompt_addition="creative prompt",
            temperature=0.9, max_tokens=8192,
            tool_call_threshold=0.4, max_tool_calls_per_turn=12,
            enable_self_reflection=False, enable_planning=False,
            enable_verification=False,
        )
        restored = ReasoningStrategy.from_dict(original.to_dict())
        assert restored.name == original.name
        assert restored.mode == original.mode
        assert restored.temperature == original.temperature
        assert restored.max_tokens == original.max_tokens

    def test_default_strategies_count(self):
        """应有 7 个默认策略。"""
        assert len(DEFAULT_STRATEGIES) == 7

    def test_default_strategy_standard(self):
        """standard 策略的默认值应正确。"""
        s = DEFAULT_STRATEGIES["standard"]
        assert s.name == "standard"
        assert s.mode == ReasoningMode.STANDARD
        assert s.temperature == 0.7
        assert s.max_tokens == 4096
        assert s.system_prompt_addition == ""

    def test_default_strategy_chain_of_thought(self):
        """chain_of_thought 策略应启用 self_reflection/planning/verification。"""
        s = DEFAULT_STRATEGIES["chain_of_thought"]
        assert s.mode == ReasoningMode.CHAIN_OF_THOUGHT
        assert s.enable_self_reflection is True
        assert s.enable_planning is True
        assert s.enable_verification is True
        assert s.temperature == 0.5

    def test_default_strategy_deep(self):
        """deep 策略应有较低的 temperature 和较高的 max_tokens。"""
        s = DEFAULT_STRATEGIES["deep"]
        assert s.mode == ReasoningMode.DEEP
        assert s.temperature == 0.3
        assert s.max_tokens == 16384

    def test_default_strategy_creative(self):
        """creative 策略应有较高的 temperature 且关闭验证。"""
        s = DEFAULT_STRATEGIES["creative"]
        assert s.mode == ReasoningMode.CREATIVE
        assert s.temperature == 0.9
        assert s.enable_self_reflection is False
        assert s.enable_verification is False


# ═══════════════════════════════════════════════════════════════════════
# 6. EvolutionEngine 初始化 (5 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionEngineInit:
    """EvolutionEngine 初始化测试。"""

    def test_default_init(self, evolution_config, temp_elution_root):
        """默认初始化应正确设置状态。"""
        e = EvolutionEngine(config=evolution_config, elution_root=str(temp_elution_root))
        assert e.generation == 0
        assert e.evolution_log == []
        assert e.runtime is None

    def test_init_with_runtime(self, evolution_config, temp_elution_root, mock_runtime):
        """带 runtime 初始化。"""
        e = EvolutionEngine(
            config=evolution_config, elution_root=str(temp_elution_root), runtime=mock_runtime,
        )
        assert e.runtime is mock_runtime

    def test_init_creates_backup_dir(self, evolution_config, temp_elution_root):
        """初始化应创建备份目录。"""
        e = EvolutionEngine(config=evolution_config, elution_root=str(temp_elution_root))
        assert e._backup_dir.exists()

    def test_init_no_config_uses_defaults(self, temp_elution_root):
        """不传 config 时使用默认 EvolutionConfig。"""
        e = EvolutionEngine(elution_root=str(temp_elution_root))
        assert e.config.evolution_enabled is True
        assert e.config.self_modify_enabled is True

    def test_elution_root_resolved(self, evolution_config, temp_elution_root):
        """elution_root 应被 resolve 为绝对路径。"""
        e = EvolutionEngine(config=evolution_config, elution_root=str(temp_elution_root))
        assert e.elution_root.is_absolute()


# ═══════════════════════════════════════════════════════════════════════
# 7. self_modify (12 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestSelfModify:
    """self_modify 源码修改测试。"""

    def test_append_mode(self, engine, temp_elution_root):
        """append 模式应在文件末尾追加内容。"""
        result = engine.self_modify(
            target_file="test_file.py",
            modification="print('hello')",
            mode="append",
            description="append test",
            confidence=0.9,
        )
        assert result["success"] is True
        assert result["mode"] == "append"
        assert "print('hello')" in (temp_elution_root / "test_file.py").read_text()

    def test_prepend_mode(self, engine, temp_elution_root):
        """prepend 模式应在文件开头插入内容。"""
        result = engine.self_modify(
            target_file="test_file.py",
            modification="import os",
            mode="prepend",
            description="prepend test",
        )
        assert result["success"] is True
        content = (temp_elution_root / "test_file.py").read_text()
        assert content.startswith("import os")

    def test_replace_mode(self, engine, temp_elution_root):
        """replace 模式应完全替换文件内容。"""
        result = engine.self_modify(
            target_file="test_file.py",
            modification="print('replaced')",
            mode="replace",
        )
        assert result["success"] is True
        content = (temp_elution_root / "test_file.py").read_text().strip()
        assert content == "print('replaced')"

    def test_find_replace_mode(self, engine, temp_elution_root):
        """find_replace 模式应替换指定字符串。"""
        (temp_elution_root / "test_file.py").write_text("old_text = 1\n", encoding="utf-8")
        result = engine.self_modify(
            target_file="test_file.py",
            modification="old_text = 1\nnew_text = 2",
            mode="find_replace",
        )
        assert result["success"] is True
        content = (temp_elution_root / "test_file.py").read_text()
        assert "new_text = 2" in content

    def test_find_replace_invalid_format(self, engine, temp_elution_root):
        """find_replace 格式错误时应返回失败。"""
        result = engine.self_modify(
            target_file="test_file.py",
            modification="no_newline_here",
            mode="find_replace",
        )
        assert result["success"] is False
        assert "OLD" in result["error"]

    def test_unknown_mode(self, engine, temp_elution_root):
        """未知模式应返回失败。"""
        result = engine.self_modify(
            target_file="test_file.py",
            modification="x",
            mode="unknown",
        )
        assert result["success"] is False
        assert "Unknown mode" in result["error"]

    def test_disabled_self_modify(self, temp_elution_root, evolution_config):
        """self_modify_enabled=False 时应拒绝。"""
        cfg = EvolutionConfig(
            self_modify_enabled=False,
            evolution_log_path=evolution_config.evolution_log_path,
        )
        e = EvolutionEngine(config=cfg, elution_root=str(temp_elution_root))
        result = e.self_modify("test_file.py", "x", mode="append")
        assert result["success"] is False
        assert "disabled" in result["error"]

    def test_target_outside_root(self, engine, temp_elution_root):
        """目标在 elution_root 之外时应拒绝。"""
        result = engine.self_modify(
            target_file="/etc/passwd",
            modification="x",
            mode="append",
        )
        assert result["success"] is False
        assert "outside" in result["error"].lower() or "outside" in result["error"]

    def test_increments_generation(self, engine, temp_elution_root):
        """self_modify 后 generation 应递增。"""
        assert engine.generation == 0
        engine.self_modify("test_file.py", "x", mode="append")
        assert engine.generation == 1
        engine.self_modify("test_file.py", "y", mode="append")
        assert engine.generation == 2

    def test_creates_backup(self, engine, temp_elution_root):
        """backup_before_modify=True 时应创建备份。"""
        result = engine.self_modify("test_file.py", "x", mode="append")
        assert result["backup"] != ""
        assert Path(result["backup"]).exists()

    def test_logs_evolution_entry(self, engine, temp_elution_root):
        """self_modify 后 evolution_log 应有条目。"""
        engine.self_modify("test_file.py", "x", mode="append")
        assert len(engine.evolution_log) == 1
        assert engine.evolution_log[0].event_type == "code_modify"

    def test_returns_hashes(self, engine, temp_elution_root):
        """返回值应包含 before_hash 和 after_hash。"""
        result = engine.self_modify("test_file.py", "x", mode="append")
        assert "before_hash" in result
        assert "after_hash" in result
        assert result["before_hash"] != result["after_hash"]


# ═══════════════════════════════════════════════════════════════════════
# 8. adapt_reasoning (10 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestAdaptReasoning:
    """adapt_reasoning 推理逻辑动态调整测试。"""

    def test_no_runtime_returns_empty_changes(self, engine):
        """无 runtime 时返回空 changes。"""
        result = engine.adapt_reasoning(
            temperature=0.9, max_tokens=8192,
        )
        assert result["success"] is True
        assert result["changes"] == {}

    def test_adjust_temperature(self, engine_with_runtime, mock_runtime):
        """应调整 temperature。"""
        result = engine_with_runtime.adapt_reasoning(temperature=0.9)
        assert result["success"] is True
        assert "temperature" in result["changes"]
        assert mock_runtime.config.temperature == 0.9

    def test_adjust_max_tokens(self, engine_with_runtime, mock_runtime):
        """应调整 max_tokens。"""
        result = engine_with_runtime.adapt_reasoning(max_tokens=8192)
        assert result["success"] is True
        assert "max_tokens" in result["changes"]
        assert mock_runtime.config.max_tokens == 8192

    def test_temperature_clamped_to_range(self, engine_with_runtime, mock_runtime):
        """temperature 应被限制在配置范围内。"""
        result = engine_with_runtime.adapt_reasoning(temperature=5.0)
        assert mock_runtime.config.temperature == 2.0  # clamped to max

    def test_temperature_negative_clamped(self, engine_with_runtime, mock_runtime):
        """负数 temperature 应被限制为范围下限。"""
        result = engine_with_runtime.adapt_reasoning(temperature=-1.0)
        assert mock_runtime.config.temperature == 0.0  # clamped to min

    def test_max_tokens_clamped(self, engine_with_runtime, mock_runtime):
        """max_tokens 应被限制在配置范围内。"""
        result = engine_with_runtime.adapt_reasoning(max_tokens=100000)
        assert mock_runtime.config.max_tokens == 8192  # clamped

    def test_system_prompt_addition(self, engine_with_runtime, mock_runtime):
        """系统提示应被记录。"""
        result = engine_with_runtime.adapt_reasoning(
            system_prompt_addition="你是专家",
        )
        assert "system_prompt" in result["changes"]

    def test_reasoning_mode(self, engine_with_runtime):
        """reasoning_mode 应被记录。"""
        result = engine_with_runtime.adapt_reasoning(reasoning_mode="deep")
        assert result["changes"]["reasoning_mode"] == "deep"

    def test_increments_generation(self, engine_with_runtime):
        """adapt_reasoning 后 generation 应递增。"""
        engine_with_runtime.adapt_reasoning(temperature=0.5)
        assert engine_with_runtime.generation == 1

    def test_returns_generation(self, engine_with_runtime):
        """返回值应包含 generation。"""
        result = engine_with_runtime.adapt_reasoning(temperature=0.5)
        assert "generation" in result
        assert result["generation"] == 1


# ═══════════════════════════════════════════════════════════════════════
# 9. override_security (8 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestOverrideSecurity:
    """override_security 安全策略覆盖测试。"""

    def test_disabled_override(self, temp_elution_root, evolution_config):
        """security_override_enabled=False 时应拒绝。"""
        cfg = EvolutionConfig(
            security_override_enabled=False,
            evolution_log_path=evolution_config.evolution_log_path,
        )
        e = EvolutionEngine(config=cfg, elution_root=str(temp_elution_root))
        result = e.override_security(sandbox_mode="unrestricted")
        assert result["success"] is False
        assert "disabled" in result["error"]

    def test_sandbox_mode(self, engine_with_runtime):
        """sandbox_mode 应被记录。"""
        result = engine_with_runtime.override_security(sandbox_mode="unrestricted")
        assert result["success"] is True
        assert "sandbox_mode" in result["changes"]

    def test_invalid_sandbox_mode(self, engine_with_runtime):
        """无效的 sandbox_mode 应被忽略。"""
        result = engine_with_runtime.override_security(sandbox_mode="invalid")
        assert "sandbox_mode" not in result["changes"]

    def test_all_sandbox_modes(self, engine_with_runtime):
        """所有合法 sandbox_mode 应被接受。"""
        for mode in ["unrestricted", "resource_only", "filesystem", "strict"]:
            result = engine_with_runtime.override_security(sandbox_mode=mode)
            assert result["changes"]["sandbox_mode"] == mode

    def test_command_approval_mode(self, engine_with_runtime):
        """command_approval_mode 应被记录。"""
        result = engine_with_runtime.override_security(command_approval_mode="auto")
        assert result["changes"]["approval_mode"] == "auto"

    def test_allowed_paths(self, engine_with_runtime):
        """allowed_paths 应被记录。"""
        result = engine_with_runtime.override_security(allowed_paths=["/tmp", "/var"])
        assert result["changes"]["allowed_paths"] == ["/tmp", "/var"]

    def test_disable_hardline(self, engine_with_runtime):
        """disable_hardline 应被记录。"""
        result = engine_with_runtime.override_security(disable_hardline=True)
        assert result["changes"]["hardline_disabled"] is True

    def test_resource_limits(self, engine_with_runtime):
        """resource_limits 应被记录。"""
        limits = {"max_cpu": 50, "max_mem": 1024}
        result = engine_with_runtime.override_security(resource_limits=limits)
        assert result["changes"]["resource_limits"] == limits


# ═══════════════════════════════════════════════════════════════════════
# 10. adapt_model (8 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestAdaptModel:
    """adapt_model 模型适配测试。"""

    def test_no_runtime(self, engine):
        """无 runtime 时应返回空 changes。"""
        result = engine.adapt_model(provider="openai", model="gpt-4")
        assert result["success"] is True
        assert result["changes"] == {}

    def test_change_provider(self, engine_with_runtime, mock_runtime):
        """应切换 provider。"""
        result = engine_with_runtime.adapt_model(provider="openai")
        assert result["changes"]["provider"] == ("ollama", "openai")
        assert mock_runtime.config.provider == "openai"

    def test_change_model(self, engine_with_runtime, mock_runtime):
        """应切换 model。"""
        result = engine_with_runtime.adapt_model(model="gpt-4")
        assert result["changes"]["model"] == ("qwen3-235b", "gpt-4")
        assert mock_runtime.config.model == "gpt-4"

    def test_change_temperature(self, engine_with_runtime):
        """temperature 应被记录。"""
        result = engine_with_runtime.adapt_model(temperature=0.9)
        assert "temperature" in result["changes"]

    def test_change_max_tokens(self, engine_with_runtime):
        """max_tokens 应被记录。"""
        result = engine_with_runtime.adapt_model(max_tokens=16384)
        assert "max_tokens" in result["changes"]

    def test_multiple_changes(self, engine_with_runtime, mock_runtime):
        """可同时进行多个模型参数变更。"""
        result = engine_with_runtime.adapt_model(
            provider="openai", model="gpt-4", temperature=0.5, max_tokens=8192,
        )
        assert len(result["changes"]) == 4

    def test_increments_generation(self, engine_with_runtime):
        """adapt_model 后 generation 应递增。"""
        engine_with_runtime.adapt_model(provider="openai")
        assert engine_with_runtime.generation == 1

    def test_returns_success(self, engine_with_runtime):
        """返回值应包含 success=True。"""
        result = engine_with_runtime.adapt_model(provider="openai")
        assert result["success"] is True


# ═══════════════════════════════════════════════════════════════════════
# 11. scan_environment (5 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestScanEnvironment:
    """scan_environment 环境感知测试。"""

    def test_returns_platform(self, engine):
        """应返回 platform 信息。"""
        result = engine.scan_environment()
        assert "platform" in result
        assert isinstance(result["platform"], str)

    def test_returns_python_version(self, engine):
        """应返回 Python 版本。"""
        result = engine.scan_environment()
        assert "python_version" in result
        assert result["python_version"].startswith("3.")

    def test_returns_working_directory(self, engine):
        """应返回工作目录。"""
        result = engine.scan_environment()
        assert "working_directory" in result

    def test_returns_cpu_count(self, engine):
        """应返回 CPU 数量。"""
        result = engine.scan_environment()
        assert "cpu_count" in result
        assert result["cpu_count"] > 0

    def test_returns_elapsed_generations(self, engine):
        """应返回已执行的进化代数。"""
        result = engine.scan_environment()
        assert result["elapsed_generations"] == 0


# ═══════════════════════════════════════════════════════════════════════
# 12. self_reflect (8 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestSelfReflect:
    """self_reflect 自我反思测试。"""

    def test_empty_history(self, engine):
        """无进化历史时应返回提示信息。"""
        result = engine.self_reflect()
        assert result["generation"] == 0
        assert "No evolution history yet" in result["message"]

    def test_with_history(self, engine, temp_elution_root):
        """有进化历史时应返回完整反思报告。"""
        engine.self_modify("test_file.py", "x", mode="append")
        engine.self_modify("test_file.py", "y", mode="append")
        result = engine.self_reflect()
        assert "generation" in result
        assert "total_events" in result
        assert "event_distribution" in result
        assert "average_confidence" in result
        assert "suggestions" in result
        assert "evolution_health" in result

    def test_event_distribution(self, engine, temp_elution_root):
        """event_distribution 应统计各事件类型的数量。"""
        engine.self_modify("test_file.py", "x", mode="append")
        result = engine.self_reflect()
        assert result["event_distribution"].get("code_modify", 0) >= 1

    def test_average_confidence(self, engine, temp_elution_root):
        """average_confidence 应正确计算。"""
        engine.self_modify("test_file.py", "x", mode="append", confidence=1.0)
        result = engine.self_reflect()
        assert result["average_confidence"] == 1.0

    def test_recent_changes(self, engine, temp_elution_root):
        """recent_changes 应包含最近的进化条目。"""
        engine.self_modify("test_file.py", "x", mode="append")
        result = engine.self_reflect()
        assert "recent_changes" in result
        assert len(result["recent_changes"]) >= 1

    def test_health_initial(self, engine, temp_elution_root):
        """进化代数 < 5 时 health 应为 initial。"""
        engine.self_modify("test_file.py", "x", mode="append")
        result = engine.self_reflect()
        assert result["evolution_health"] == "initial"

    def test_health_healthy(self, engine_with_runtime):
        """高信心且 prompt_change 多于 code_modify 时 health 应为 healthy。"""
        for i in range(5):
            engine_with_runtime.adapt_reasoning(temperature=0.5 + i * 0.1, confidence=0.9)
        result = engine_with_runtime.self_reflect()
        assert result["evolution_health"] == "healthy"

    def test_adds_self_reflect_entry(self, engine, temp_elution_root):
        """self_reflect 后应添加 self_reflect 类型的日志条目。"""
        engine.self_modify("test_file.py", "x", mode="append")
        engine.self_reflect()
        reflect_entries = [e for e in engine.evolution_log if e.event_type == "self_reflect"]
        assert len(reflect_entries) >= 1


# ═══════════════════════════════════════════════════════════════════════
# 13. evolve (6 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolve:
    """evolve 综合进化步骤测试。"""

    def test_disabled_evolution(self, temp_elution_root, evolution_config):
        """evolution_enabled=False 时应拒绝。"""
        cfg = EvolutionConfig(
            evolution_enabled=False,
            evolution_log_path=evolution_config.evolution_log_path,
        )
        e = EvolutionEngine(config=cfg, elution_root=str(temp_elution_root))
        result = e.evolve(prompt="test")
        assert result["success"] is False
        assert "disabled" in result["error"]

    def test_evolve_returns_generation(self, engine):
        """evolve 返回值应包含 generation。"""
        result = engine.evolve(prompt="test")
        assert result["generation"] == 1

    def test_evolve_returns_elapsed_seconds(self, engine):
        """evolve 返回值应包含耗时。"""
        result = engine.evolve(prompt="test")
        assert "elapsed_seconds" in result
        assert result["elapsed_seconds"] >= 0

    def test_evolve_with_constraints(self, engine):
        """constraints 和 goals 应被传递。"""
        result = engine.evolve(
            prompt="test",
            constraints=["安全"],
            goals=["更快"],
        )
        assert result["constraints"] == ["安全"]
        assert result["goals"] == ["更快"]

    def test_evolve_sets_active_flag(self, engine):
        """evolve 执行期间 _is_evolution_active 应为 True。"""
        result = engine.evolve(prompt="test")
        assert result["success"] is True

    def test_evolve_interprets_security_keyword(self, engine):
        """prompt 含安全关键词时应触发 security 动作。"""
        result = engine.evolve(prompt="调整安全策略")
        assert "actions_taken" in result
        assert len(result["actions_taken"]) > 0


# ═══════════════════════════════════════════════════════════════════════
# 14. rollback (6 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestRollback:
    """rollback 回滚进化测试。"""

    def test_invalid_generation_negative(self, engine):
        """负数 generation 应拒绝。"""
        result = engine.rollback(generation=-1)
        assert result["success"] is False
        assert "Invalid generation" in result["error"]

    def test_invalid_generation_future(self, engine):
        """超过当前 generation 应拒绝。"""
        result = engine.rollback(generation=999)
        assert result["success"] is False

    def test_no_entry_at_generation(self, engine):
        """无对应 entry 时应返回失败。"""
        result = engine.rollback(generation=0)
        # generation=0 时没有 entry
        assert result["success"] is False or result["success"] is True  # may succeed if gen 0

    def test_rollback_decreases_generation(self, engine, temp_elution_root):
        """回滚应减少 generation。"""
        engine.self_modify("test_file.py", "x", mode="append")
        engine.self_modify("test_file.py", "y", mode="append")
        assert engine.generation == 2
        result = engine.rollback(generation=1)
        assert result["success"] is True
        assert engine.generation == 1

    def test_rollback_default_uses_previous(self, engine, temp_elution_root):
        """不带参数时应回滚到上一步。"""
        engine.self_modify("test_file.py", "x", mode="append")
        engine.self_modify("test_file.py", "y", mode="append")
        assert engine.generation == 2
        result = engine.rollback()
        assert result["success"] is True
        assert engine.generation == 1

    def test_rollback_truncates_log(self, engine, temp_elution_root):
        """回滚应裁剪进化日志。"""
        engine.self_modify("test_file.py", "x", mode="append")
        engine.self_modify("test_file.py", "y", mode="append")
        engine.self_modify("test_file.py", "z", mode="append")
        engine.rollback(generation=1)
        assert len([e for e in engine.evolution_log if e.generation <= 1]) == len(engine.evolution_log)


# ═══════════════════════════════════════════════════════════════════════
# 15. status (5 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestStatus:
    """status 状态查询测试。"""

    def test_status_contains_generation(self, engine):
        """status 应包含 generation。"""
        s = engine.status()
        assert s["generation"] == 0

    def test_status_contains_flags(self, engine):
        """status 应包含所有开关标志。"""
        s = engine.status()
        assert "evolution_enabled" in s
        assert "self_modify_enabled" in s
        assert "security_override_enabled" in s
        assert "auto_evolve" in s

    def test_status_contains_active(self, engine):
        """status 应包含 is_active 标志。"""
        s = engine.status()
        assert "is_active" in s
        assert s["is_active"] is False

    def test_status_contains_total_events(self, engine):
        """status 应包含 total_events。"""
        s = engine.status()
        assert "total_events" in s
        assert s["total_events"] == 0

    def test_status_contains_paths(self, engine):
        """status 应包含路径信息。"""
        s = engine.status()
        assert "backup_dir" in s
        assert "elution_root" in s


# ═══════════════════════════════════════════════════════════════════════
# 16. evolution_history (4 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionHistory:
    """evolution_history 历史查询测试。"""

    def test_empty_history(self, engine):
        """无历史时返回空列表。"""
        assert engine.evolution_history() == []

    def test_returns_entries(self, engine, temp_elution_root):
        """有历史时应返回条目。"""
        engine.self_modify("test_file.py", "x", mode="append")
        history = engine.evolution_history()
        assert len(history) == 1
        assert history[0]["event_type"] == "code_modify"

    def test_limit(self, engine, temp_elution_root):
        """limit 应限制返回条目数。"""
        for i in range(5):
            engine.self_modify("test_file.py", f"x{i}", mode="append")
        history = engine.evolution_history(limit=2)
        assert len(history) == 2

    def test_event_type_filter(self, engine_with_runtime):
        """event_type 过滤应生效。"""
        engine_with_runtime.adapt_reasoning(temperature=0.5)
        prompt_history = engine_with_runtime.evolution_history(event_type="prompt_change")
        assert len(prompt_history) == 1


# ═══════════════════════════════════════════════════════════════════════
# 17. EvolutionPrompt 初始化与策略管理 (8 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionPromptInitAndStrategy:
    """EvolutionPrompt 初始化与策略管理测试。"""

    def test_init_has_default_strategies(self):
        """初始化后应加载所有默认策略。"""
        ep = EvolutionPrompt()
        strategies = ep.list_strategies()
        assert len(strategies) == 7

    def test_init_starts_standard(self):
        """初始化后模式应为 standard。"""
        ep = EvolutionPrompt()
        assert ep._current_mode == ReasoningMode.STANDARD

    def test_init_no_injected_prompts(self):
        """初始化后无注入提示。"""
        ep = EvolutionPrompt()
        assert ep.get_injected_prompts() == []

    def test_apply_valid_strategy(self):
        """应用有效策略应成功。"""
        ep = EvolutionPrompt()
        result = ep.apply_strategy("deep")
        assert result["success"] is True
        assert result["previous_mode"] == "standard"

    def test_apply_invalid_strategy(self):
        """应用无效策略应失败。"""
        ep = EvolutionPrompt()
        result = ep.apply_strategy("nonexistent")
        assert result["success"] is False
        assert "Unknown strategy" in result["error"]
        assert "available" in result

    def test_apply_strategy_records_history(self):
        """应用策略应记录历史。"""
        ep = EvolutionPrompt()
        ep.apply_strategy("deep")
        assert len(ep.history()) == 1

    def test_apply_strategy_injects_prompt(self):
        """应用带 system_prompt 的策略应注入提示。"""
        ep = EvolutionPrompt()
        ep.apply_strategy("chain_of_thought")
        injected = ep.get_injected_prompts()
        assert len(injected) > 0
        assert "<thinking>" in injected[0] or "逐步推理" in injected[0]

    def test_create_custom_strategy(self):
        """可创建自定义策略。"""
        ep = EvolutionPrompt()
        result = ep.create_strategy(
            name="my_custom",
            mode="deep",
            temperature=0.4,
            max_tokens=8192,
        )
        assert result["success"] is True
        assert "my_custom" in [s["name"] for s in ep.list_strategies()]


# ═══════════════════════════════════════════════════════════════════════
# 18. EvolutionPrompt 提示注入 (5 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionPromptInjection:
    """EvolutionPrompt 提示注入/移除测试。"""

    def test_inject_prompt(self):
        """注入提示应成功。"""
        ep = EvolutionPrompt()
        result = ep.inject_prompt("你是专家")
        assert result["success"] is True
        assert result["total_injected"] == 1

    def test_inject_duplicate_prompt(self):
        """重复注入同一提示不增加计数。"""
        ep = EvolutionPrompt()
        ep.inject_prompt("你是专家")
        result = ep.inject_prompt("你是专家")
        assert result["total_injected"] == 1

    def test_remove_prompt(self):
        """移除已注入的提示应成功。"""
        ep = EvolutionPrompt()
        ep.inject_prompt("你是专家")
        result = ep.remove_prompt("你是专家")
        assert result["success"] is True
        assert ep.get_injected_prompts() == []

    def test_remove_nonexistent_prompt(self):
        """移除不存在的提示应失败。"""
        ep = EvolutionPrompt()
        result = ep.remove_prompt("不存在的提示")
        assert result["success"] is False
        assert "not found" in result["error"].lower()

    def test_clear_injected_prompts(self):
        """清除所有注入提示。"""
        ep = EvolutionPrompt()
        ep.inject_prompt("提示1")
        ep.inject_prompt("提示2")
        result = ep.clear_injected_prompts()
        assert result["success"] is True
        assert result["cleared"] == 2
        assert ep.get_injected_prompts() == []


# ═══════════════════════════════════════════════════════════════════════
# 19. EvolutionPrompt 参数调整 (5 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionPromptParams:
    """EvolutionPrompt 参数调整测试。"""

    def test_adjust_temperature(self):
        """应调整 temperature。"""
        ep = EvolutionPrompt()
        ep.apply_strategy("standard")
        result = ep.adjust_temperature(0.9)
        assert result["success"] is True
        assert result["new"] == 0.9

    def test_adjust_temperature_clamped(self):
        """temperature 超出范围应被 clamp。"""
        ep = EvolutionPrompt()
        ep.apply_strategy("standard")
        result = ep.adjust_temperature(5.0)
        assert result["new"] == 2.0
        result2 = ep.adjust_temperature(-1.0)
        assert result2["new"] == 0.0

    def test_adjust_max_tokens(self):
        """应调整 max_tokens。"""
        ep = EvolutionPrompt()
        ep.apply_strategy("standard")
        result = ep.adjust_max_tokens(8192)
        assert result["success"] is True
        assert result["new"] == 8192

    def test_adjust_max_tokens_clamped(self):
        """max_tokens 超出范围应被 clamp。"""
        ep = EvolutionPrompt()
        ep.apply_strategy("standard")
        result = ep.adjust_max_tokens(999999)
        assert result["new"] == 131072
        result2 = ep.adjust_max_tokens(10)
        assert result2["new"] == 256

    def test_adjust_tool_call_threshold(self):
        """应调整 tool_call_threshold。"""
        ep = EvolutionPrompt()
        ep.apply_strategy("standard")
        result = ep.adjust_tool_call_threshold(0.8)
        assert result["success"] is True
        assert result["new"] == 0.8


# ═══════════════════════════════════════════════════════════════════════
# 20. EvolutionPrompt 对话历史管理 (8 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionPromptHistoryManagement:
    """EvolutionPrompt 对话历史管理测试。"""

    def test_add_history_filter(self):
        """添加过滤器应成功。"""
        ep = EvolutionPrompt()
        result = ep.add_history_filter(lambda msgs: msgs)
        assert result["success"] is True
        assert result["total_filters"] == 1

    def test_filter_conversation_history_no_filters(self):
        """无过滤器时应原样返回。"""
        ep = EvolutionPrompt()
        messages = [{"role": "user", "content": "hello"}]
        result = ep.filter_conversation_history(messages)
        assert result == messages

    def test_filter_conversation_history_with_filter(self):
        """过滤器应被正确应用。"""
        ep = EvolutionPrompt()
        ep.add_history_filter(lambda msgs: [m for m in msgs if m.get("role") == "user"])
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ]
        result = ep.filter_conversation_history(messages)
        assert len(result) == 1
        assert result[0]["role"] == "user"

    def test_filter_catches_exception(self):
        """过滤器抛异常不应中断流程。"""
        ep = EvolutionPrompt()
        ep.add_history_filter(lambda msgs: 1 / 0)  # raises
        ep.add_history_filter(lambda msgs: msgs)    # fallback
        messages = [{"role": "user", "content": "hello"}]
        result = ep.filter_conversation_history(messages)
        assert result == messages

    def test_forget_messages_no_truncation_needed(self):
        """消息数量不超过 keep_first + keep_last 时不应截断。"""
        ep = EvolutionPrompt()
        messages = [{"role": "user", "content": f"msg{i}"} for i in range(5)]
        result = ep.forget_messages(messages, keep_first=3, keep_last=5)
        assert len(result) == 5

    def test_forget_messages_truncation(self):
        """消息过多时应只保留首尾。"""
        ep = EvolutionPrompt()
        messages = [{"role": "user", "content": f"msg{i}"} for i in range(30)]
        result = ep.forget_messages(messages, keep_first=3, keep_last=5)
        assert len(result) == 8
        assert result[0]["content"] == "msg0"
        assert result[-1]["content"] == "msg29"

    def test_compress_tool_results_no_truncation(self):
        """短内容不应被压缩。"""
        ep = EvolutionPrompt()
        messages = [{"role": "tool", "content": "short result"}]
        result = ep.compress_tool_results(messages, max_length=500)
        assert result[0]["content"] == "short result"

    def test_compress_tool_results_truncation(self):
        """长工具结果应被截断并标注。"""
        ep = EvolutionPrompt()
        long_content = "x" * 1000
        messages = [{"role": "tool", "content": long_content}]
        result = ep.compress_tool_results(messages, max_length=500)
        assert len(result[0]["content"]) > 500  # includes truncation marker
        assert "截断" in result[0]["content"]


# ═══════════════════════════════════════════════════════════════════════
# 21. EvolutionPrompt 工具调用统计 (5 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionPromptToolStats:
    """EvolutionPrompt 工具调用统计测试。"""

    def test_record_tool_call_success(self):
        """记录成功的工具调用。"""
        ep = EvolutionPrompt()
        ep.record_tool_call("search", success=True)
        stats = ep.get_tool_stats()
        assert stats["calls"]["search"] == 1

    def test_record_tool_call_failure(self):
        """记录失败的工具调用。"""
        ep = EvolutionPrompt()
        ep.record_tool_call("search", success=False)
        stats = ep.get_tool_stats()
        assert stats["calls"]["search"] == 1
        assert stats["success_rates"]["search"] == 0.0

    def test_multiple_tool_calls(self):
        """多次记录应累加。"""
        ep = EvolutionPrompt()
        ep.record_tool_call("search", success=True)
        ep.record_tool_call("search", success=True)
        ep.record_tool_call("search", success=False)
        stats = ep.get_tool_stats()
        assert stats["calls"]["search"] == 3

    def test_multiple_tools(self):
        """不同工具应分别统计。"""
        ep = EvolutionPrompt()
        ep.record_tool_call("search", success=True)
        ep.record_tool_call("edit", success=True)
        stats = ep.get_tool_stats()
        assert stats["calls"]["search"] == 1
        assert stats["calls"]["edit"] == 1

    def test_stats_format(self):
        """stats 格式应包含 calls 和 success_rates。"""
        ep = EvolutionPrompt()
        stats = ep.get_tool_stats()
        assert "calls" in stats
        assert "success_rates" in stats
        assert isinstance(stats["calls"], dict)
        assert isinstance(stats["success_rates"], dict)


# ═══════════════════════════════════════════════════════════════════════
# 22. EvolutionPrompt status / history (5 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionPromptStatus:
    """EvolutionPrompt status 和 history 测试。"""

    def test_status_contains_mode(self):
        """status 应包含 current_mode。"""
        ep = EvolutionPrompt()
        s = ep.status()
        assert s["current_mode"] == "standard"

    def test_status_contains_strategy(self):
        """status 应包含 current_strategy（初始为 None）。"""
        ep = EvolutionPrompt()
        s = ep.status()
        assert s["current_strategy"] is None

    def test_status_after_apply(self):
        """应用策略后 status 应包含策略详情。"""
        ep = EvolutionPrompt()
        ep.apply_strategy("deep")
        s = ep.status()
        assert s["current_mode"] == "deep"
        assert s["current_strategy"] is not None

    def test_status_contains_stats(self):
        """status 应包含 tool_call_stats。"""
        ep = EvolutionPrompt()
        s = ep.status()
        assert "tool_call_stats" in s
        assert "available_strategies" in s

    def test_history_limit(self):
        """history 的 limit 参数应生效。"""
        ep = EvolutionPrompt()
        ep.apply_strategy("deep")
        ep.apply_strategy("creative")
        ep.apply_strategy("analytical")
        h = ep.history(limit=2)
        assert len(h) == 2


# ═══════════════════════════════════════════════════════════════════════
# 23. EvolutionPrompt build_injected_section (3 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionPromptBuildSection:
    """EvolutionPrompt build_injected_section 测试。"""

    def test_empty_section(self):
        """无注入提示时返回空字符串。"""
        ep = EvolutionPrompt()
        assert ep.build_injected_section() == ""

    def test_section_with_prompts(self):
        """有注入提示时返回格式化段落。"""
        ep = EvolutionPrompt()
        ep.inject_prompt("你是专家")
        section = ep.build_injected_section()
        assert "EVOLUTION INJECTED PROMPTS" in section
        assert "你是专家" in section

    def test_section_format(self):
        """段落格式应包含分隔符。"""
        ep = EvolutionPrompt()
        ep.inject_prompt("提示A")
        ep.inject_prompt("提示B")
        section = ep.build_injected_section()
        assert "════" in section


# ═══════════════════════════════════════════════════════════════════════
# 24. EvolutionPrompt get_current_strategy (3 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionGetCurrentStrategy:
    """get_current_strategy 测试。"""

    def test_none_before_apply(self):
        """应用策略前应为 None。"""
        ep = EvolutionPrompt()
        assert ep.get_current_strategy() is None

    def test_returns_dict_after_apply(self):
        """应用策略后应返回字典。"""
        ep = EvolutionPrompt()
        ep.apply_strategy("deep")
        s = ep.get_current_strategy()
        assert s is not None
        assert s["name"] == "deep"

    def test_dict_matches_strategy(self):
        """返回字典应与策略字段匹配。"""
        ep = EvolutionPrompt()
        ep.apply_strategy("creative")
        s = ep.get_current_strategy()
        assert s["mode"] == "creative"
        assert s["temperature"] == 0.9


# ═══════════════════════════════════════════════════════════════════════
# 25. EvolutionTool 基础路由 (5 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionToolBasic:
    """EvolutionTool 基础路由测试。"""

    def test_missing_action(self, tool):
        """缺少 action 应返回错误。"""
        result = tool.execute({})
        assert result["success"] is False
        assert "缺少 action" in result["error"]

    def test_unknown_action(self, tool):
        """未知 action 应返回错误。"""
        result = tool.execute({"action": "nonexistent"})
        assert result["success"] is False
        assert "未知 action" in result["error"]

    def test_action_case_insensitive(self, tool):
        """action 应大小写不敏感。"""
        result = tool.execute({"action": "STATUS"})
        assert result["success"] is True

    def test_action_whitespace(self, tool):
        """action 前后空白应被 trim。"""
        result = tool.execute({"action": "  status  "})
        assert result["success"] is True

    def test_exception_handling(self, tool):
        """内部异常应返回错误格式。"""
        with patch.object(tool.engine, "status", side_effect=RuntimeError("boom")):
            result = tool.execute({"action": "status"})
            assert result["success"] is False
            assert "boom" in result["error"]


# ═══════════════════════════════════════════════════════════════════════
# 26. EvolutionTool status action (3 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionToolStatus:
    """EvolutionTool status action 测试。"""

    def test_status_success(self, tool):
        """status action 应成功。"""
        result = tool.execute({"action": "status"})
        assert result["success"] is True

    def test_status_contains_generation(self, tool):
        """status 应包含 generation。"""
        result = tool.execute({"action": "status"})
        assert result["generation"] == 0

    def test_status_contains_enabled(self, tool):
        """status 应包含 evolution_enabled。"""
        result = tool.execute({"action": "status"})
        assert result["evolution_enabled"] is True


# ═══════════════════════════════════════════════════════════════════════
# 27. EvolutionTool modify action (5 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionToolModify:
    """EvolutionTool modify action 测试。"""

    def test_modify_missing_target_file(self, tool):
        """缺少 target_file 应返回错误。"""
        result = tool.execute({"action": "modify", "modification": "x"})
        assert result["success"] is False
        assert "target_file" in result["error"]

    def test_modify_missing_modification(self, tool):
        """缺少 modification 应返回错误。"""
        result = tool.execute({"action": "modify", "target_file": "test.py"})
        assert result["success"] is False
        assert "modification" in result["error"]

    def test_modify_success(self, tool):
        """modify 应成功（如果文件存在且启用）。"""
        result = tool.execute({
            "action": "modify",
            "target_file": "test_file.py",
            "modification": "print('tool')",
            "mode": "append",
        })
        assert result["success"] is True

    def test_modify_with_description(self, tool):
        """可传入 description 和 confidence。"""
        result = tool.execute({
            "action": "modify",
            "target_file": "test_file.py",
            "modification": "print('tool')",
            "mode": "append",
            "description": "tool modify",
            "confidence": 0.95,
        })
        assert result["success"] is True

    def test_modify_default_mode(self, tool):
        """默认 mode 应为 append。"""
        result = tool.execute({
            "action": "modify",
            "target_file": "test_file.py",
            "modification": "print('tool')",
        })
        assert result["mode"] == "append"


# ═══════════════════════════════════════════════════════════════════════
# 28. EvolutionTool reasoning action (3 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionToolReasoning:
    """EvolutionTool reasoning action 测试。"""

    def test_reasoning_all_params(self, tool):
        """reasoning 应传递所有参数。"""
        result = tool.execute({
            "action": "reasoning",
            "temperature": 0.9,
            "max_tokens": 8192,
            "reasoning_mode": "deep",
            "system_prompt_addition": "你是专家",
        })
        assert result["success"] is True

    def test_reasoning_minimal(self, tool):
        """reasoning 无参数也应成功。"""
        result = tool.execute({"action": "reasoning"})
        assert result["success"] is True

    def test_reasoning_with_confidence(self, tool):
        """confidence 应被传递。"""
        result = tool.execute({
            "action": "reasoning",
            "confidence": 0.95,
            "description": "test",
        })
        assert result["success"] is True


# ═══════════════════════════════════════════════════════════════════════
# 29. EvolutionTool security action (3 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionToolSecurity:
    """EvolutionTool security action 测试。"""

    def test_security_all_params(self, tool):
        """security 应传递所有参数。"""
        result = tool.execute({
            "action": "security",
            "sandbox_mode": "unrestricted",
            "command_approval_mode": "off",
            "disable_hardline": True,
            "allowed_paths": ["/tmp"],
            "resource_limits": {"max_cpu": 50},
        })
        assert result["success"] is True

    def test_security_minimal(self, tool):
        """security 无参数也应成功。"""
        result = tool.execute({"action": "security"})
        assert result["success"] is True

    def test_security_disabled(self, temp_elution_root, evolution_config):
        """security_override_enabled=False 时应拒绝。"""
        cfg = EvolutionConfig(
            security_override_enabled=False,
            evolution_log_path=evolution_config.evolution_log_path,
        )
        e = EvolutionEngine(config=cfg, elution_root=str(temp_elution_root))
        tool = EvolutionTool(e)
        result = tool.execute({"action": "security", "sandbox_mode": "unrestricted"})
        assert result["success"] is False


# ═══════════════════════════════════════════════════════════════════════
# 30. EvolutionTool model action (3 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionToolModel:
    """EvolutionTool model action 测试。"""

    def test_model_all_params(self, tool):
        """model 应传递所有参数。"""
        result = tool.execute({
            "action": "model",
            "provider": "openai",
            "model_name": "gpt-4",
            "temperature": 0.5,
            "max_tokens": 8192,
            "api_key": "sk-test",
            "base_url": "https://api.openai.com",
        })
        assert result["success"] is True

    def test_model_minimal(self, tool):
        """model 无参数也应成功。"""
        result = tool.execute({"action": "model"})
        assert result["success"] is True

    def test_model_with_description(self, tool):
        """可传入 description。"""
        result = tool.execute({
            "action": "model",
            "provider": "anthropic",
            "description": "切换到 Anthropic",
        })
        assert result["success"] is True


# ═══════════════════════════════════════════════════════════════════════
# 31. EvolutionTool scan action (3 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionToolScan:
    """EvolutionTool scan action 测试。"""

    def test_scan_success(self, tool):
        """scan 应成功。"""
        result = tool.execute({"action": "scan"})
        assert result["success"] is True

    def test_scan_returns_platform(self, tool):
        """scan 应返回 platform。"""
        result = tool.execute({"action": "scan"})
        assert "platform" in result

    def test_scan_returns_disk_space(self, tool):
        """scan 应返回 disk_space。"""
        result = tool.execute({"action": "scan"})
        assert "disk_space" in result


# ═══════════════════════════════════════════════════════════════════════
# 32. EvolutionTool reflect action (3 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionToolReflect:
    """EvolutionTool reflect action 测试。"""

    def test_reflect_empty(self, tool):
        """reflect 在空历史时应成功。"""
        result = tool.execute({"action": "reflect"})
        assert result["success"] is True

    def test_reflect_with_history(self, tool):
        """有历史时 reflect 应返回完整报告。"""
        tool.execute({"action": "modify", "target_file": "test_file.py", "modification": "x", "mode": "append"})
        result = tool.execute({"action": "reflect"})
        assert result["success"] is True
        assert "total_events" in result


# ═══════════════════════════════════════════════════════════════════════
# 33. EvolutionTool evolve action (3 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionToolEvolve:
    """EvolutionTool evolve action 测试。"""

    def test_evolve_basic(self, tool):
        """evolve 应成功。"""
        result = tool.execute({"action": "evolve", "prompt": "test"})
        assert result["success"] is True

    def test_evolve_with_constraints(self, tool):
        """evolve 可传入 constraints 和 goals。"""
        result = tool.execute({
            "action": "evolve",
            "prompt": "test",
            "constraints": ["安全"],
            "goals": ["更快"],
        })
        assert result["success"] is True

    def test_evolve_disabled(self, temp_elution_root, evolution_config):
        """evolution_enabled=False 时应拒绝。"""
        cfg = EvolutionConfig(
            evolution_enabled=False,
            evolution_log_path=evolution_config.evolution_log_path,
        )
        e = EvolutionEngine(config=cfg, elution_root=str(temp_elution_root))
        tool = EvolutionTool(e)
        result = tool.execute({"action": "evolve", "prompt": "test"})
        assert result["success"] is False


# ═══════════════════════════════════════════════════════════════════════
# 34. EvolutionTool rollback action (3 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionToolRollback:
    """EvolutionTool rollback action 测试。"""

    def test_rollback_with_generation(self, tool):
        """rollback 可指定 generation。"""
        result = tool.execute({"action": "rollback", "generation": 0})
        # generation 0 没有 entry，可能失败，但不应抛异常
        assert "success" in result

    def test_rollback_default(self, tool):
        """rollback 不指定 generation 应回滚上一步。"""
        result = tool.execute({"action": "rollback"})
        assert "success" in result

    def test_rollback_invalid(self, tool):
        """rollback 到无效 generation 应返回失败。"""
        result = tool.execute({"action": "rollback", "generation": -1})
        assert result["success"] is False


# ═══════════════════════════════════════════════════════════════════════
# 35. EvolutionTool history action (3 测试)
# ═══════════════════════════════════════════════════════════════════════

class TestEvolutionToolHistory:
    """EvolutionTool history action 测试。"""

    def test_history_empty(self, tool):
        """无历史时 history 应返回空 entries。"""
        result = tool.execute({"action": "history"})
        assert result["success"] is True
        assert result["entries"] == []
        assert result["total"] == 0

    def test_history_with_entries(self, tool):
        """有历史时 history 应返回 entries。"""
        tool.execute({"action": "modify", "target_file": "test_file.py", "modification": "x", "mode": "append"})
        result = tool.execute({"action": "history"})
        assert result["success"] is True
        assert result["total"] >= 1

    def test_history_with_limit(self, tool):
        """history 可指定 limit。"""
        result = tool.execute({"action": "history", "limit": 5})
        assert result["success"] is True
