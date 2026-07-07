"""权重适配器测试 — 覆盖 WeightAdapter（模型层权重管理）核心功能。
"""

import pytest

from src.core.weight_adapter import WeightAdapter, ModelConfig, FineTuneConfig, InferenceEngine


class TestWeightAdapter:
    """权重适配器测试。"""

    def test_init(self):
        """初始化，默认有模型库。"""
        adapter = WeightAdapter()
        assert adapter is not None
        assert len(adapter._models) > 0

    def test_default_model_exists(self):
        """存在名为 'default' 的默认模型。"""
        adapter = WeightAdapter()
        assert "default" in adapter._models
        assert adapter._models["default"].name == "default"

    def test_switch_provider(self):
        """切换 provider。"""
        adapter = WeightAdapter()
        # 直接访问内部状态验证
        result = adapter.switch_provider("ollama", "qwen2.5-72b")
        assert result is not None

    def test_adjust_parameters(self):
        """调整参数。"""
        adapter = WeightAdapter()
        result = adapter.adjust_parameters(temperature=0.9)
        assert result is not None


class TestModelConfig:
    """模型配置测试。"""

    def test_default_values(self):
        """默认值合理性。"""
        config = ModelConfig(
            name="test-model",
            provider="ollama",
            engine=InferenceEngine.OLLAMA,
            base_url="http://localhost:11434",
        )
        assert config.temperature == 0.7
        assert config.max_tokens == 4096

    def test_to_dict_masks_api_key(self):
        """序列化时对 API key 脱敏。"""
        config = ModelConfig(
            name="gpt-4",
            provider="openai",
            engine=InferenceEngine.API,
            base_url="https://api.openai.com",
            api_key="sk-secret-12345",
        )
        d = config.to_dict()
        assert d["api_key"] == "***"
        assert "secret" not in d["api_key"]


class TestFineTuneConfig:
    """微调配置测试。"""

    def test_default_values(self):
        """默认 LoRA 参数合理性。"""
        config = FineTuneConfig(
            base_model="qwen2.5-7b",
            method="lora",
        )
        assert config.lora_rank == 8
        assert config.lora_alpha == 16
        assert config.epochs == 3
