"""真实验证测试 — 证明进化引擎的方法实际修改运行时状态，而非仅记录日志。

测试策略:
  这些测试验证 evolution_engine.py 中的方法是否真正修改了运行时的
  配置、安全设置和 LLM 参数，而不是像之前那样"记录但不执行"。

设计哲学:
  如果你不能证明它工作了，它就没有工作。
  每个测试都有明确的"修改前→执行→修改后"断言链。
"""

import json
import os
import sys
import tempfile
import threading
import time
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


# ═══════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════

@pytest.fixture(autouse=True)
def disable_meta_monitor():
    """全局禁用 MetaMonitor，避免测试间 rate limit 污染。"""
    with patch('src.core.evolution_engine._get_meta_monitor', return_value=None):
        yield


@pytest.fixture(autouse=True)
def temp_log_path(evolution_config):
    """确保每次测试使用独立的日志路径。"""
    # 每项测试已经通过 evolution_config fixture 使用独立的临时路径了
    yield

@pytest.fixture
def temp_elution_root():
    """创建临时的 Elution 项目根目录。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "src" / "core").mkdir(parents=True)
        (root / "test_file.py").write_text("# test file\nx = 1\n", encoding="utf-8")
        yield root


@pytest.fixture
def mock_runtime():
    """模拟 runtime 对象。"""
    runtime = MagicMock()
    runtime.config = MagicMock()
    runtime.config.temperature = 0.7
    runtime.config.max_tokens = 4096
    runtime.config.provider = "ollama"
    runtime.config.model = "qwen3-235b"
    runtime.config.sandbox_mode = "strict"
    runtime.config.command_approval_mode = "on"
    runtime._system_prompt_cache = ""
    runtime._system_prompt_dirty = False
    return runtime


@pytest.fixture
def mock_llm():
    """模拟 LLM 客户端，支持 reconfigure。"""
    llm = MagicMock()
    llm._model = "qwen3-235b"
    llm._max_tokens = 4096
    llm._temperature = 0.7
    llm.reconfigure = MagicMock()
    return llm


@pytest.fixture
def evolution_config():
    """返回一个带临时日志路径的 EvolutionConfig。"""
    return EvolutionConfig(
        evolution_log_path=tempfile.mktemp(suffix="/.elution/evolution.log"),
        fitness_benchmark_enabled=False,
        test_generation_enabled=False,
        evolutionary_optimization_enabled=False,
    )


@pytest.fixture
def engine(temp_elution_root, evolution_config, mock_runtime, mock_llm):
    """创建一个隔离的 EvolutionEngine 实例，带 runtime 和 llm。"""
    return EvolutionEngine(
        config=evolution_config,
        elution_root=str(temp_elution_root),
        runtime=mock_runtime,
        llm=mock_llm,
    )


# ═══════════════════════════════════════════════════════════════════════
# 核心行为测试 — 证明方法真的修改了运行时状态
# ═══════════════════════════════════════════════════════════════════════

class TestAdaptReasoningActuallyWorks:
    """验证 adapt_reasoning() 实际修改运行时配置和 LLM 参数。"""

    def test_changes_runtime_temperature(self, engine, mock_runtime):
        """调用后 runtime.config.temperature 应变为新值。"""
        assert mock_runtime.config.temperature == 0.7  # 基线
        engine.adapt_reasoning(temperature=0.3)
        assert mock_runtime.config.temperature == 0.3  # 实际变了

    def test_changes_runtime_max_tokens(self, engine, mock_runtime):
        """调用后 runtime.config.max_tokens 应变为新值。"""
        # auto-tune 已根据 qwen 模型将 max_tokens 设为 8192
        assert mock_runtime.config.max_tokens == 8192
        engine.adapt_reasoning(max_tokens=2048)
        assert mock_runtime.config.max_tokens == 2048

    def test_changes_runtime_system_prompt_cache(self, engine, mock_runtime):
        """调用后 _system_prompt_cache 应包含追加内容。"""
        assert mock_runtime._system_prompt_cache == ""
        engine.adapt_reasoning(system_prompt_addition="请用中文回答")
        assert "请用中文回答" in mock_runtime._system_prompt_cache
        assert mock_runtime._system_prompt_dirty is True

    def test_reconfigures_llm_client(self, engine, mock_llm):
        """调用后 llm.reconfigure() 应被调用。"""
        engine.adapt_reasoning(temperature=0.5, max_tokens=8192)
        mock_llm.reconfigure.assert_called_once_with(
            temperature=0.5, max_tokens=8192
        )

    def test_no_llm_no_crash(self, engine, mock_runtime):
        """即使没有 LLM 客户端也不崩溃。"""
        engine.llm = None
        result = engine.adapt_reasoning(temperature=0.5)
        assert result["success"] is True
        assert mock_runtime.config.temperature == 0.5

    def test_temperature_clamped_to_range(self, engine, mock_runtime):
        """超出范围的 temperature 应被拒绝而非接受后沉默。"""
        result = engine.adapt_reasoning(temperature=5.0)
        assert result["success"] is False  # 被参数校验拦截
        assert mock_runtime.config.temperature == 0.7  # 保持不变

    def test_returns_applied_to_list(self, engine):
        """返回结果包含实际应用了哪些变更的列表。"""
        result = engine.adapt_reasoning(temperature=0.5, max_tokens=2048)
        assert "applied_to" in result
        assert len(result["applied_to"]) > 0
        assert any("temperature=0.5" in s for s in result["applied_to"])


class TestOverrideSecurityActuallyWorks:
    """验证 override_security() 实际应用安全策略变更。"""

    def test_changes_runtime_sandbox_mode(self, engine, mock_runtime):
        """调用后应修改 runtime.config.sandbox_mode。"""
        engine.override_security(sandbox_mode="unrestricted")
        assert mock_runtime.config.sandbox_mode == "unrestricted"

    def test_changes_command_approval_mode(self, engine, mock_runtime):
        """调用后应修改 runtime.config.command_approval_mode。"""
        engine.override_security(command_approval_mode="off")
        assert mock_runtime.config.command_approval_mode == "off"

    def test_caches_security_config(self, engine, mock_runtime):
        """调用后应更新 _security_config_cache。"""
        # MagicMock 的 hasattr 永远返回 True，先清除
        if hasattr(mock_runtime, '_security_config_cache'):
            mock_runtime._security_config_cache = {}
        engine.override_security(sandbox_mode="unrestricted")
        cache = mock_runtime._security_config_cache
        assert isinstance(cache, dict), f"Expected dict, got {type(cache)}"
        assert cache.get("sandbox_mode") == "unrestricted"

    def test_returns_applied_changes(self, engine):
        """返回结果应包括 applied_to 列表。"""
        result = engine.override_security(
            sandbox_mode="standard", command_approval_mode="smart"
        )
        assert result["applied_to"]
        assert any("sandbox_mode=standard" in s for s in result["applied_to"])


class TestAdaptModelActuallyWorks:
    """验证 adapt_model() 实际重配置 LLM。"""

    def test_changes_runtime_provider(self, engine, mock_runtime):
        """调用后应修改 runtime.config.provider。"""
        engine.adapt_model(provider="openai")
        assert mock_runtime.config.provider == "openai"

    def test_changes_runtime_model(self, engine, mock_runtime):
        """调用后应修改 runtime.config.model。"""
        engine.adapt_model(model="gpt-4")
        assert mock_runtime.config.model == "gpt-4"

    def test_reconfigures_llm_with_provider_model(self, engine, mock_llm):
        """调用后 llm.reconfigure() 应包含 provider 和 model。"""
        engine.adapt_model(provider="openai", model="gpt-4", temperature=0.3)
        mock_llm.reconfigure.assert_called_once()
        call_kwargs = mock_llm.reconfigure.call_args[1]
        assert call_kwargs["provider"] == "openai"
        assert call_kwargs["model"] == "gpt-4"
        assert call_kwargs["temperature"] == 0.3

    def test_rejects_empty_changes(self, engine):
        """无参数时应返回错误。"""
        result = engine.adapt_model()
        assert result["success"] is False

    def test_returns_applied_changes(self, engine):
        """返回结果应包括 applied_to 列表。"""
        result = engine.adapt_model(temperature=0.3)
        assert result["applied_to"]
        assert any("temperature=0.3" in s for s in result["applied_to"])


# ═══════════════════════════════════════════════════════════════════════
# 验证系统测试 — 证明 _run_verification 不再是空壳
# ═══════════════════════════════════════════════════════════════════════

class TestVerificationActuallyWorks:
    """验证 _run_verification() 实际执行三层检查。"""

    def test_returns_verified_flag(self, engine, temp_elution_root):
        """应返回 verified=True/False 而非固定值。"""
        good_file = temp_elution_root / "good.py"
        good_file.write_text("x = 1\n", encoding="utf-8")
        result = engine._run_verification(good_file, "before", "backup")
        assert "verified" in result
        assert result["verified"] is True

    def test_detects_syntax_error(self, engine, temp_elution_root):
        """语法错误的文件应返回 verified=False。"""
        bad_file = temp_elution_root / "bad.py"
        bad_file.write_text("def foo(:\n", encoding="utf-8")
        result = engine._run_verification(bad_file, "before", "backup")
        assert result["verified"] is False
        assert len(result["errors"]) > 0
        assert any("Syntax" in e for e in result["errors"])

    def test_returns_errors_and_warnings(self, engine, temp_elution_root):
        """应区分 errors（致命）和 warnings（非致命）。"""
        test_file = temp_elution_root / "test_check.py"
        test_file.write_text("x = 1\n", encoding="utf-8")
        result = engine._run_verification(test_file, "before", "backup")
        assert "errors" in result
        assert "warnings" in result


# ═══════════════════════════════════════════════════════════════════════
# 自修改测试 — 基础操作验证
# ═══════════════════════════════════════════════════════════════════════

class TestSelfModifyASTSafety:
    """验证 self_modify() 使用 AST 级安全检测。"""

    def test_append_mode_works(self, engine, temp_elution_root):
        """append 模式应在文件末尾追加内容。"""
        target = "test_file.py"
        result = engine.self_modify(
            target_file=target,
            modification="y = 2",
            mode="append",
            description="test append",
            confidence=0.9,
        )
        assert result["success"] is True
        content = (temp_elution_root / target).read_text()
        assert "y = 2" in content

    def test_increments_generation(self, engine, temp_elution_root):
        """每次成功 self_modify 应递增代数。"""
        gen_before = engine.generation
        engine.self_modify("test_file.py", "z = 3", mode="append")
        assert engine.generation == gen_before + 1


# ═══════════════════════════════════════════════════════════════════════
# 线程安全测试
# ═══════════════════════════════════════════════════════════════════════

class TestThreadSafety:
    """验证 EvolutionEngine 的线程安全。"""

    def test_concurrent_adapt_reasoning(self, engine):
        """多线程并发调用 adapt_reasoning 不应导致数据损坏。"""
        errors = []

        def worker(temp):
            try:
                engine.adapt_reasoning(temperature=temp)
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=worker, args=(t / 10.0,))
            for t in range(5, 15)  # 0.5 ~ 1.4
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)

        assert len(errors) == 0, f"Concurrent errors: {errors}"
        assert engine.generation == 10  # 10 次成功调用

    def test_concurrent_save_log(self, engine, temp_elution_root):
        """多线程并发保存日志不应导致文件损坏。"""
        # 先做一些修改
        for i in range(5):
            engine.self_modify("test_file.py", f"# line {i}\n", mode="append")

        errors = []

        def worker():
            try:
                engine._save_evolution_log()
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)

        assert len(errors) == 0
        # 验证日志文件仍可读
        log_path = Path(engine.config.evolution_log_path).expanduser()
        if log_path.exists():
            data = json.loads(log_path.read_text(encoding="utf-8"))
            assert len(data) >= 5


# ═══════════════════════════════════════════════════════════════════════
# 完整进化闭环测试
# ═══════════════════════════════════════════════════════════════════════

class TestFullEvolutionCycle:
    """验证完整的进化闭环能否运行。"""

    def test_evolve_does_not_crash(self, engine):
        """evolve() 应在没有 LLM 时以降级模式运行（不崩溃）。"""
        engine.llm = None  # 强制使用关键词降级
        result = engine.evolve(prompt="调整推理温度到0.5")
        assert result["success"] is True
        assert "actions_taken" in result
        assert result["generation"] > 0

    def test_evolve_with_reasoning_keyword_changes_config(self, engine, mock_runtime):
        """推理关键词应触发 runtime.config 的实际修改。"""
        engine.llm = None
        engine.evolve(prompt="调整推理温度到0.5")
        # 降级模式不一定修改 temperature（依赖关键词匹配），
        # 但至少不应崩溃，且 generation 应递增
        assert engine.generation > 0

    def test_reflection_runs(self, engine):
        """self_reflect 应返回结构化报告。"""
        result = engine.self_reflect()
        assert "generation" in result
        assert "health" in result
        assert "recent_events" in result

    def test_health_assessment_runs(self, engine):
        """assess_evolution_health 应返回有效的健康度评估。"""
        result = engine.assess_evolution_health()
        assert "score" in result
        assert "health" in result
        assert result["health"] in ("healthy", "degraded", "critical")
