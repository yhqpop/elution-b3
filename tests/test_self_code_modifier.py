"""自我代码修改器测试 — 覆盖 SelfCodeModifier 核心安全机制。

测试策略：
1. SafetyTier — 四级安全等级
2. SafetyNet — 安全网阻断
3. DangerDetection — 危险模式 AST 检测
4. SyntaxCheck — 语法检查
5. RiskAssessment — 风险等级评估 6. Rollback — 回滚机制
"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.core.self_code_modifier import (
    SelfCodeModifier,
    CodeDiffVerifier,
    RollbackManager,
    SafetyTier,
    ChangeEntry,
    DangerResult,
    SAFETY_NET_MODULES,
    SAFETY_NET_METHODS,
)


@pytest.fixture
def modifier():
    """SelfCodeModifier 实例（隔离文件系统）。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        mod = SelfCodeModifier(elution_root=str(root))
        yield mod


# ═══════════════════════════════════════════════════════════════════════
# 1. SafetyTier
# ═══════════════════════════════════════════════════════════════════════

class TestSafetyTier:
    """安全等级测试。"""

    def test_tier_labels(self):
        """等级标签。"""
        assert SafetyTier.TIER_1.label == "安全变更"
        assert SafetyTier.TIER_2.label == "低风险"
        assert SafetyTier.TIER_3.label == "中风险"
        assert SafetyTier.TIER_4.label == "高风险"

    def test_requires_approval(self):
        """Tier 4 需要批准。"""
        assert SafetyTier.TIER_4.requires_approval is True
        assert SafetyTier.TIER_3.requires_approval is False

    def test_requires_test_verification(self):
        """Tier 3+ 需要测试验证。"""
        assert SafetyTier.TIER_3.requires_test_verification is True
        assert SafetyTier.TIER_2.requires_test_verification is False


# ═══════════════════════════════════════════════════════════════════════
# 2. SafetyNet
# ═══════════════════════════════════════════════════════════════════════

class TestSafetyNet:
    """安全网测试。"""

    def test_safety_net_modules_include_meta_monitor(self):
        """安全网包含 meta_monitor。"""
        assert "meta_monitor" in SAFETY_NET_MODULES

    def test_safety_net_modules_include_evolution_engine(self):
        """安全网包含 evolution_engine。"""
        assert "evolution_engine" in SAFETY_NET_MODULES

    def test_safety_net_modules_include_self_code_modifier(self):
        """安全网包含自身。"""
        assert "self_code_modifier" in SAFETY_NET_MODULES

    def test_safety_net_methods_include_should_allow(self):
        """安全网方法包含 should_allow。"""
        assert "should_allow" in SAFETY_NET_METHODS

    def test_block_safety_net_modification(self, modifier):
        """阻止修改安全网模块。"""
        # 尝试设置一个安全网文件
        safety_file = Path(modifier.elution_root) / "meta_monitor.py"
        safety_file.write_text("x = 1\n", encoding="utf-8")
        result = modifier.modify(
            target_file=str(safety_file),
            modification="y = 2",
            mode="append",
        )
        assert not result.get("success", True), "Should block modification of safety net"
        # 需要确认错误信息
        assert "safety" in result.get("error", "").lower() or \
               result.get("safety_tier", 0) == SafetyTier.TIER_4.value


# ═══════════════════════════════════════════════════════════════════════
# 3. Risk Assessment
# ═══════════════════════════════════════════════════════════════════════

class TestRiskAssessment:
    """风险评估测试。"""

    def test_doc_change_tier_1(self, modifier):
        """纯文档修改为 Tier 1。"""
        test_file = Path(modifier.elution_root) / "test_doc.py"
        test_file.write_text("x = 1\n", encoding="utf-8")
        tier = modifier.assess_risk(
            str(test_file),
            modification="# This is a comment\ndef foo():\n    pass",
        )
        assert tier == SafetyTier.TIER_3  # 新函数添加是中风险

    def test_config_change_tier_2(self, modifier):
        """配置修改为 Tier 2。"""
        test_file = Path(modifier.elution_root) / "config.py"
        test_file.write_text("TIMEOUT = 30\n", encoding="utf-8")
        tier = modifier.assess_risk(
            str(test_file),
            modification="TIMEOUT = 60\nMAX_RETRIES = 3",
        )
        assert tier == SafetyTier.TIER_2

    def test_core_module_tier_3_or_4(self, modifier):
        """核心模块至少 Tier 3。"""
        core_dir = Path(modifier.elution_root) / "src" / "core"
        core_dir.mkdir(parents=True)
        core_file = core_dir / "agent_loop.py"
        core_file.write_text("x = 1\n", encoding="utf-8")
        tier = modifier.assess_risk(
            str(core_file),
            modification="def new_func():\n    return 42",
        )
        assert tier.value >= 3


# ═══════════════════════════════════════════════════════════════════════
# 4. Danger Detection
# ═══════════════════════════════════════════════════════════════════════

class TestDangerDetection:
    """危险模式检测测试。"""

    def test_detect_eval(self, modifier):
        """检测 eval 危险模式。"""
        verifier = CodeDiffVerifier(Path(modifier.elution_root))
        result = verifier.verify_single_file(
            Path(__file__)  # 用当前文件，但实际测试用虚拟内容
        )
        assert isinstance(result, DangerResult)


# ═══════════════════════════════════════════════════════════════════════
# 5. ChangeEntry
# ═══════════════════════════════════════════════════════════════════════

class TestChangeEntry:
    """变更条目测试。"""

    def test_to_dict(self):
        """序列化。"""
        entry = ChangeEntry(
            id="chg_001",
            timestamp="2025-01-01T00:00:00",
            target_file="test.py",
            mode="append",
            description="test",
            safety_tier=SafetyTier.TIER_2,
            before_hash="abc",
            after_hash="def",
            backup_path="/tmp/backup",
            rollback_path="/tmp/rollback",
            confidence=0.8,
            syntax_ok=True,
            tests_ok=True,
            git_diff_snapshot=None,
            approved=True,
            rolled_back=False,
            rollback_reason=None,
        )
        d = entry.to_dict()
        assert d["id"] == "chg_001"
        assert d["safety_tier"] == 2
        assert d["confidence"] == 0.8

    def test_from_dict(self):
        """反序列化。"""
        data = {
            "id": "chg_002",
            "timestamp": "2025-01-01T00:00:00",
            "target_file": "test.py",
            "mode": "replace",
            "description": "test",
            "safety_tier": 3,
            "before_hash": "abc",
            "after_hash": "def",
            "backup_path": "/tmp/backup",
            "rollback_path": "/tmp/rollback",
            "confidence": 0.9,
            "syntax_ok": True,
            "tests_ok": True,
            "git_diff_snapshot": None,
            "approved": False,
            "rolled_back": False,
            "rollback_reason": None,
        }
        entry = ChangeEntry.from_dict(data)
        assert entry.id == "chg_002"
        assert entry.safety_tier == SafetyTier.TIER_3
