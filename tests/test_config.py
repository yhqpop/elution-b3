"""Elution 配置管理测试。

测试矩阵:
  1. deep_merge 深度合并逻辑
  2. expand_env_vars 环境变量展开
  3. load_yaml_config YAML 文件加载
  4. load_env_config 环境变量加载
  5. build_config 优先级链
  6. ElutionConfig 类型安全接口
"""

import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.config import (
    DEFAULT_CONFIG,
    build_config,
    deep_merge,
    expand_env_vars,
    get_provider_config,
    load_env_config,
    load_yaml_config,
    ElutionConfig,
)


# =============================================================================
# deep_merge
# =============================================================================

class TestDeepMerge:
    """深度合并测试。"""

    def test_flat_merge(self):
        """平层合并：override 覆盖 base。"""
        base = {"a": 1, "b": 2}
        override = {"b": 3, "c": 4}
        result = deep_merge(base, override)
        assert result == {"a": 1, "b": 3, "c": 4}

    def test_nested_merge(self):
        """嵌套字典递归合并。"""
        base = {"db": {"host": "localhost", "port": 5432}}
        override = {"db": {"port": 3306, "name": "test"}}
        result = deep_merge(base, override)
        assert result == {"db": {"host": "localhost", "port": 3306, "name": "test"}}

    def test_deep_nested(self):
        """深层嵌套合并。"""
        base = {"a": {"b": {"c": 1, "d": 2}}}
        override = {"a": {"b": {"d": 3, "e": 4}}}
        result = deep_merge(base, override)
        assert result == {"a": {"b": {"c": 1, "d": 3, "e": 4}}}

    def test_empty_override(self):
        """空 override 不改变 base。"""
        base = {"a": 1}
        result = deep_merge(base, {})
        assert result == base

    def test_non_dict_override(self):
        """非 dict 值直接覆盖。"""
        base = {"a": {"b": 1}}
        override = {"a": "string"}
        result = deep_merge(base, override)
        assert result == {"a": "string"}


# =============================================================================
# expand_env_vars
# =============================================================================

class TestExpandEnvVars:
    """环境变量展开测试。"""

    def test_bracket_format(self, monkeypatch):
        """${VAR} 格式展开。"""
        monkeypatch.setenv("TEST_VAR", "hello")
        result = expand_env_vars("prefix_${TEST_VAR}_suffix")
        assert result == "prefix_hello_suffix"

    def test_plain_format(self, monkeypatch):
        """$VAR 格式展开。"""
        monkeypatch.setenv("MY_KEY", "sk-123")
        result = expand_env_vars("$MY_KEY")
        assert result == "sk-123"

    def test_missing_var(self):
        """未设置的环境变量展开为空。"""
        result = expand_env_vars("${NONEXISTENT_VAR_XYZ}")
        assert result == ""

    def test_dict_expand(self, monkeypatch):
        """字典值递归展开。"""
        monkeypatch.setenv("DB_PASS", "secret")
        data = {"db": {"password": "${DB_PASS}"}}
        result = expand_env_vars(data)
        assert result == {"db": {"password": "secret"}}

    def test_list_expand(self, monkeypatch):
        """列表值递归展开。"""
        monkeypatch.setenv("ITEM", "x")
        data = ["${ITEM}", "y"]
        result = expand_env_vars(data)
        assert result == ["x", "y"]

    def test_no_vars(self):
        """不含变量时原样返回。"""
        assert expand_env_vars("plain_string") == "plain_string"
        assert expand_env_vars(123) == 123


# =============================================================================
# load_yaml_config
# =============================================================================

class TestLoadYamlConfig:
    """YAML 文件加载测试。"""

    def test_load_valid_yaml(self):
        """加载有效的 YAML 文件。"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("default_provider: ollama\n")
            f.write("agent:\n  max_turns: 5\n")
            f.flush()
            config = load_yaml_config(f.name)
        os.unlink(f.name)
        assert config["default_provider"] == "ollama"
        assert config["agent"]["max_turns"] == 5

    def test_missing_file(self):
        """文件不存在时返回空字典。"""
        config = load_yaml_config("/nonexistent/path/config.yaml")
        assert config == {}

    def test_invalid_yaml(self):
        """无效 YAML 返回空字典。"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(": : invalid: yaml: [")
            f.flush()
            config = load_yaml_config(f.name)
        os.unlink(f.name)
        assert config == {}

    def test_empty_file(self):
        """空 YAML 文件返回空字典。"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("# only comments\n")
            f.flush()
            config = load_yaml_config(f.name)
        os.unlink(f.name)
        assert config == {}


# =============================================================================
# load_env_config
# =============================================================================

class TestLoadEnvConfig:
    """环境变量加载测试。"""

    def test_api_key_from_env(self, monkeypatch):
        """ELUTION_API_KEY 应当被加载。"""
        monkeypatch.setenv("ELUTION_API_KEY", "sk-test-key")
        monkeypatch.delenv("ELUTION_BASE_URL", raising=False)
        monkeypatch.delenv("ELUTION_MODEL", raising=False)
        config = load_env_config()
        assert "openai" in config.get("providers", {})
        assert config["providers"]["openai"]["api_key"] == "sk-test-key"

    def test_provider_from_env(self, monkeypatch):
        """ELUTION_PROVIDER 应当设置默认 provider。"""
        monkeypatch.setenv("ELUTION_PROVIDER", "ollama")
        monkeypatch.delenv("ELUTION_API_KEY", raising=False)
        config = load_env_config()
        assert config["default_provider"] == "ollama"

    def test_model_from_env(self, monkeypatch):
        """ELUTION_MODEL 应当被加载。"""
        monkeypatch.setenv("ELUTION_MODEL", "llama-3.1")
        monkeypatch.delenv("ELUTION_API_KEY", raising=False)
        config = load_env_config()
        assert config["providers"]["openai"]["model"] == "llama-3.1"

    def test_no_env_vars(self, monkeypatch):
        """无环境变量时返回空字典。"""
        monkeypatch.delenv("ELUTION_API_KEY", raising=False)
        monkeypatch.delenv("ELUTION_PROVIDER", raising=False)
        monkeypatch.delenv("ELUTION_MODEL", raising=False)
        monkeypatch.delenv("ELUTION_BASE_URL", raising=False)
        monkeypatch.delenv("ELUTION_MAX_TURNS", raising=False)
        monkeypatch.delenv("ELUTION_TEMPERATURE", raising=False)
        monkeypatch.delenv("ELUTION_CONTEXT_LENGTH", raising=False)
        monkeypatch.delenv("ELUTION_TIMEOUT", raising=False)
        config = load_env_config()
        assert config == {}


# =============================================================================
# build_config
# =============================================================================

class TestBuildConfig:
    """配置优先级链测试。"""

    def test_defaults(self):
        """无外部配置时返回默认值。"""
        config = build_config()
        assert config["default_provider"] == "openai"
        assert config["agent"]["max_turns"] == 10
        assert config["agent"]["temperature"] == 0.7

    def test_yaml_overrides_defaults(self):
        """YAML 配置覆盖默认值。"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("default_provider: ollama\n")
            f.write("agent:\n  max_turns: 5\n")
            f.flush()
            config = build_config(config_path=f.name)
        os.unlink(f.name)
        assert config["default_provider"] == "ollama"
        assert config["agent"]["max_turns"] == 5
        assert config["agent"]["temperature"] == 0.7  # 默认值保留

    def test_cli_overrides_yaml(self):
        """CLI 参数覆盖 YAML 配置。"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("default_provider: ollama\n")
            f.write("agent:\n  max_turns: 5\n")
            f.flush()
            cli = {"default_provider": "openai", "agent": {"max_tokens": 8192}}
            config = build_config(config_path=f.name, cli_overrides=cli)
        os.unlink(f.name)
        assert config["default_provider"] == "openai"
        assert config["agent"]["max_turns"] == 5  # YAML 值保留
        assert config["agent"]["max_tokens"] == 8192  # CLI 覆盖

    def test_env_overrides_yaml(self, monkeypatch):
        """环境变量覆盖 YAML 配置。"""
        monkeypatch.setenv("ELUTION_PROVIDER", "openrouter")
        monkeypatch.setenv("ELUTION_API_KEY", "sk-or-test")
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("default_provider: ollama\n")
            f.flush()
            config = build_config(config_path=f.name)
        os.unlink(f.name)
        assert config["default_provider"] == "openrouter"
        assert config["providers"]["openrouter"]["api_key"] == "sk-or-test"


# =============================================================================
# get_provider_config
# =============================================================================

class TestGetProviderConfig:
    """Provider 配置获取测试。"""

    def test_default_provider(self):
        """默认获取 default_provider。"""
        config = build_config()
        prov = get_provider_config(config)
        assert prov["base_url"] == "https://api.openai.com/v1"
        assert prov["model"] == "gpt-4o"

    def test_specific_provider(self):
        """指定 provider 名称。"""
        config = build_config()
        prov = get_provider_config(config, "ollama")
        assert prov["base_url"] == "http://localhost:11434/v1"
        assert prov["model"] == "qwen2.5"

    def test_unknown_provider(self):
        """不存在的 provider 返回空配置。"""
        config = build_config()
        prov = get_provider_config(config, "unknown")
        assert prov["api_key"] == ""
        assert prov["base_url"] == ""


# =============================================================================
# ElutionConfig
# =============================================================================

class TestElutionConfig:
    """ElutionConfig 类测试。"""

    def test_load_defaults(self):
        """加载默认配置。"""
        cfg = ElutionConfig.load()
        assert cfg.default_provider == "openai"
        assert cfg.max_turns == 10
        assert cfg.temperature == 0.7
        assert cfg.context_length == 131072
        assert cfg.max_tokens == 4096
        assert cfg.timeout == 120

    def test_properties(self):
        """属性访问接口。"""
        cfg = ElutionConfig.load()
        assert cfg.api_key == ""
        assert cfg.compression_enabled is True
        assert cfg.compression_threshold == 0.7
        assert "memory.db" in cfg.memory_db_path

    def test_get_agent_config(self):
        """获取 agent 配置字典。"""
        cfg = ElutionConfig.load()
        agent = cfg.get_agent_config()
        assert "max_turns" in agent
        assert "temperature" in agent

    def test_to_dict(self):
        """to_dict 返回原始配置。"""
        cfg = ElutionConfig.load()
        d = cfg.to_dict()
        assert "providers" in d
        assert "agent" in d

    def test_custom_config_path(self):
        """自定义配置文件路径。"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("default_provider: ollama\n")
            f.write("agent:\n  max_turns: 3\n")
            f.flush()
            cfg = ElutionConfig.load(config_path=f.name)
        os.unlink(f.name)
        assert cfg.default_provider == "ollama"
        assert cfg.max_turns == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
