"""Elution 配置管理模块。

支持多层配置优先级:
  1. 默认值 (硬编码)
  2. YAML 配置文件 (~/.elution/config.yaml 或 --config 指定)
  3. 环境变量 (ELUTION_API_KEY, ELUTION_MODEL 等)
  4. 命令行参数 (--api-key, --model 等)

配置结构:
  providers:
    openai:
      api_key: "sk-xxx"
      base_url: "https://api.openai.com/v1"
      model: "gpt-4o"
    ollama:
      base_url: "http://localhost:11434/v1"
      model: "qwen2.5"
    openrouter:
      api_key: "sk-or-xxx"
      model: "anthropic/claude-sonnet-4"
  default_provider: "openai"
  agent:
    max_turns: 10
    context_length: 131072
    temperature: 0.7
    max_tokens: 16384
  compression:
    enabled: true
    threshold: 0.7
    protect_last_n: 10
    summary_length: 8192
  memory:
    db_path: "~/.elution/memory.db"
    max_results: 5
    similarity_threshold: 0.3
"""

import os
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)


# 默认配置
DEFAULT_CONFIG: Dict[str, Any] = {
    "providers": {
        "openai": {
            "api_key": "",
            "base_url": "https://api.openai.com/v1",
            "model": "gpt-4o",
        },
        "ollama": {
            "api_key": "",
            "base_url": "http://localhost:11434/v1",
            "model": "qwen2.5",
        },
        "openrouter": {
            "api_key": "",
            "base_url": "https://openrouter.ai/api/v1",
            "model": "anthropic/claude-sonnet-4",
        },
    },
    "default_provider": "openai",
    "agent": {
        "max_turns": 10,
        "context_length": 131072,
        "temperature": 0.7,
        "max_tokens": 16384,
        "timeout": 120,
    },
    "compression": {
        "enabled": True,
        "threshold": 0.7,
        "protect_last_n": 10,
        "summary_length": 8192,
    },
    "llm": {
        "no_proxy": True,
    },
    "memory": {
        "db_path": "~/.elution/memory.db",
        "max_results": 5,
        "similarity_threshold": 0.3,
    },
    "evolution": {
        "enabled": True,
        "auto_evolve": True,
        "self_modify_enabled": True,
        "security_override_enabled": True,
        "max_generation": 10000,
        "evolution_interval": 3600,
        "reflection_frequency": 10,
        "evolution_log_path": "~/.elution/evolution.log",
        "backup_before_modify": True,
        "max_backup_count": 50,
        "temperature_range": [0.0, 2.0],
        "max_tokens_range": [512, 32768],
        "elution_root": "",
    },
    "feedback_loop": {
        "enabled": True,
        "project": "default",
        "style_update_threshold": 3,
        "experience_store_path": "~/.elution/experience.json",
    },
    "self_code_modifier": {
        "enabled": True,
        "elution_root": "",
        "max_rollback_count": 10,
        "test_timeout": 30,
        "cooldown_minutes": 30,
        "safety_tier_default": 2,
    },
    "self_learning": {
        "enabled": True,
        "learning_rate": 0.1,
        "history_size": 500,
        "strategy_test_threshold": 5,
    },
    "arch_adapter": {
        "enabled": True,
        "mode": "standard",
        "auto_adapt": True,
        "adapt_interval": 300,
    },
    "memory_evolution": {
        "enabled": True,
        "budget": 15000,
        "ttl_days": 30,
        "feedback_threshold": 3,
    },
}


def deep_merge(base: Dict, override: Dict) -> Dict:
    """深度合并两个字典。

    override 的值覆盖 base，嵌套字典递归合并。

    Args:
        base: 基础配置
        override: 覆盖配置

    Returns:
        合并后的配置字典
    """
    result = base.copy()
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def expand_env_vars(value: Any) -> Any:
    """展开字符串中的环境变量引用。

    支持 ${VAR} 和 $VAR 两种格式。

    Args:
        value: 可能包含环境变量引用的值

    Returns:
        展开后的值
    """
    if isinstance(value, str):
        # 展开 ${VAR} 格式
        def replace_var(match):
            var_name = match.group(1) or match.group(2)
            return os.environ.get(var_name, "")

        import re
        result = re.sub(r"\$\{([^}]+)\}|\$([A-Z_]+)", replace_var, value)
        return result
    elif isinstance(value, dict):
        return {k: expand_env_vars(v) for k, v in value.items()}
    elif isinstance(value, list):
        return [expand_env_vars(item) for item in value]
    return value


def load_yaml_config(config_path: str) -> Dict[str, Any]:
    """从 YAML 文件加载配置。

    Args:
        config_path: YAML 配置文件路径

    Returns:
        配置字典，文件不存在时返回空字典
    """
    path = Path(config_path).expanduser()
    if not path.exists():
        logger.warning("Config file not found: %s", config_path)
        return {}

    try:
        with open(path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        logger.info("Loaded config from %s", path)
        return config
    except yaml.YAMLError as e:
        logger.error("Failed to parse config %s: %s", path, e)
        return {}
    except OSError as e:
        logger.error("Failed to read config %s: %s", path, e)
        return {}


def load_env_config() -> Dict[str, Any]:
    """从环境变量加载配置。

    环境变量映射:
      ELUTION_API_KEY → providers[default_provider].api_key
      ELUTION_BASE_URL → providers[default_provider].base_url
      ELUTION_MODEL → providers[default_provider].model
      ELUTION_PROVIDER → default_provider
      ELUTION_MAX_TURNS → agent.max_turns
      ELUTION_TEMPERATURE → agent.temperature
      ELUTION_CONTEXT_LENGTH → agent.context_length
      ELUTION_TIMEOUT → agent.timeout
      ELUTION_EVOLUTION_ENABLED → evolution.enabled
      ELUTION_EVOLUTION_AUTO_EVOLVE → evolution.auto_evolve
      ELUTION_EVOLUTION_INTERVAL → evolution.evolution_interval
      ELUTION_EVOLUTION_REFLECTION_FREQ → evolution.reflection_frequency
      ELUTION_EVOLUTION_MAX_GEN → evolution.max_generation

    Returns:
        环境变量配置字典（无环境变量时返回空字典）
    """
    env_config = {}

    # 只在环境变量真正设置时才使用
    if "ELUTION_PROVIDER" in os.environ:
        env_config["default_provider"] = os.environ["ELUTION_PROVIDER"]

    provider = env_config.get("default_provider", "openai")

    provider_config = {}
    if "ELUTION_API_KEY" in os.environ:
        provider_config["api_key"] = os.environ["ELUTION_API_KEY"]
    if "ELUTION_BASE_URL" in os.environ:
        provider_config["base_url"] = os.environ["ELUTION_BASE_URL"]
    if "ELUTION_MODEL" in os.environ:
        provider_config["model"] = os.environ["ELUTION_MODEL"]

    if provider_config:
        env_config["providers"] = {provider: provider_config}

    agent_config = {}
    if "ELUTION_MAX_TURNS" in os.environ:
        agent_config["max_turns"] = int(os.environ["ELUTION_MAX_TURNS"])
    if "ELUTION_TEMPERATURE" in os.environ:
        agent_config["temperature"] = float(os.environ["ELUTION_TEMPERATURE"])
    if "ELUTION_CONTEXT_LENGTH" in os.environ:
        agent_config["context_length"] = int(os.environ["ELUTION_CONTEXT_LENGTH"])
    if "ELUTION_TIMEOUT" in os.environ:
        agent_config["timeout"] = int(os.environ["ELUTION_TIMEOUT"])

    if agent_config:
        env_config["agent"] = agent_config

    evolution_config = {}
    if "ELUTION_EVOLUTION_ENABLED" in os.environ:
        val = os.environ["ELUTION_EVOLUTION_ENABLED"].lower()
        evolution_config["enabled"] = val in ("true", "1", "yes")
    if "ELUTION_EVOLUTION_AUTO_EVOLVE" in os.environ:
        val = os.environ["ELUTION_EVOLUTION_AUTO_EVOLVE"].lower()
        evolution_config["auto_evolve"] = val in ("true", "1", "yes")
    if "ELUTION_EVOLUTION_INTERVAL" in os.environ:
        evolution_config["evolution_interval"] = int(os.environ["ELUTION_EVOLUTION_INTERVAL"])
    if "ELUTION_EVOLUTION_REFLECTION_FREQ" in os.environ:
        evolution_config["reflection_frequency"] = int(os.environ["ELUTION_EVOLUTION_REFLECTION_FREQ"])
    if "ELUTION_EVOLUTION_MAX_GEN" in os.environ:
        evolution_config["max_generation"] = int(os.environ["ELUTION_EVOLUTION_MAX_GEN"])

    if evolution_config:
        env_config["evolution"] = evolution_config

    return env_config


def build_config(
    config_path: Optional[str] = None,
    cli_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """构建完整配置。

    优先级: CLI 参数 > 环境变量 > YAML 文件 > 默认值

    Args:
        config_path: YAML 配置文件路径 (默认 ~/.elution/config.yaml)
        cli_overrides: 命令行参数覆盖字典

    Returns:
        合并后的完整配置
    """
    # 1. 默认值
    config = DEFAULT_CONFIG.copy()

    # 2. YAML 文件
    if config_path is None:
        config_path = os.path.expanduser("~/.elution/config.yaml")

    yaml_config = load_yaml_config(config_path)
    config = deep_merge(config, yaml_config)

    # 3. 环境变量
    env_config = load_env_config()
    config = deep_merge(config, env_config)

    # 4. CLI 覆盖
    if cli_overrides:
        config = deep_merge(config, cli_overrides)

    # 5. 展开环境变量引用
    config = expand_env_vars(config)

    return config


def get_provider_config(
    config: Dict[str, Any],
    provider_name: Optional[str] = None,
) -> Dict[str, Any]:
    """获取指定 provider 的配置。

    Args:
        config: 完整配置字典
        provider_name: provider 名称 (默认使用 default_provider)

    Returns:
        provider 配置字典 {api_key, base_url, model}
    """
    if provider_name is None:
        provider_name = config.get("default_provider", "openai")

    providers = config.get("providers", {})
    provider_cfg = providers.get(provider_name, {})

    return {
        "api_key": provider_cfg.get("api_key", ""),
        "base_url": provider_cfg.get("base_url", ""),
        "model": provider_cfg.get("model", ""),
    }


class ElutionConfig:
    """配置管理器。

    提供类型安全的配置访问接口。

    Usage:
        config = ElutionConfig.load()
        print(config.api_key)       # "sk-xxx"
        print(config.model)         # "gpt-4o"
        print(config.max_turns)     # 10
    """

    def __init__(self, config_dict: Dict[str, Any]):
        self._config = config_dict

    @classmethod
    def load(
        cls,
        config_path: Optional[str] = None,
        cli_overrides: Optional[Dict[str, Any]] = None,
    ) -> "ElutionConfig":
        """加载配置。"""
        config_dict = build_config(config_path, cli_overrides)
        return cls(config_dict)

    @property
    def providers(self) -> Dict[str, Any]:
        """所有 provider 配置。"""
        return self._config.get("providers", {})

    @property
    def default_provider(self) -> str:
        """默认 provider 名称。"""
        return self._config.get("default_provider", "openai")

    @property
    def api_key(self) -> str:
        """默认 provider 的 API key。"""
        return get_provider_config(self._config).get("api_key", "")

    @property
    def base_url(self) -> str:
        """默认 provider 的 base URL。"""
        return get_provider_config(self._config).get("base_url", "")

    @property
    def model(self) -> str:
        """默认 provider 的模型名称。"""
        return get_provider_config(self._config).get("model", "")

    @property
    def max_turns(self) -> int:
        """最大工具调用轮次。"""
        return self._config.get("agent", {}).get("max_turns", 10)

    @property
    def context_length(self) -> int:
        """上下文窗口大小。"""
        return self._config.get("agent", {}).get("context_length", 131072)

    @property
    def temperature(self) -> float:
        """采样温度。"""
        return self._config.get("agent", {}).get("temperature", 0.7)

    @property
    def max_tokens(self) -> int:
        """最大输出 token 数。"""
        return self._config.get("agent", {}).get("max_tokens", 16384)

    @property
    def timeout(self) -> int:
        """请求超时秒数。"""
        return self._config.get("agent", {}).get("timeout", 120)

    @property
    def compression_enabled(self) -> bool:
        """是否启用压缩。"""
        return self._config.get("compression", {}).get("enabled", True)

    @property
    def compression_threshold(self) -> float:
        """压缩触发阈值。"""
        return self._config.get("compression", {}).get("threshold", 0.7)

    @property
    def memory_db_path(self) -> str:
        """记忆数据库路径。"""
        path = self._config.get("memory", {}).get("db_path", "~/.elution/memory.db")
        return os.path.expanduser(path)

    def get_agent_config(self) -> Dict[str, Any]:
        """获取 agent 配置字典。"""
        return self._config.get("agent", {})

    def to_dict(self) -> Dict[str, Any]:
        """返回原始配置字典。"""
        return self._config

    # ------------------------------------------------------------------
    # 进化配置属性
    # ------------------------------------------------------------------

    @property
    def evolution_enabled(self) -> bool:
        """是否启用进化引擎。"""
        return self._config.get("evolution", {}).get("enabled", False)

    @property
    def evolution_auto_evolve(self) -> bool:
        """是否自动触发进化循环。"""
        return self._config.get("evolution", {}).get("auto_evolve", False)

    @property
    def evolution_self_modify_enabled(self) -> bool:
        """是否允许修改自身源码。"""
        return self._config.get("evolution", {}).get("self_modify_enabled", True)

    @property
    def evolution_security_override_enabled(self) -> bool:
        """是否允许覆盖安全策略。"""
        return self._config.get("evolution", {}).get("security_override_enabled", True)

    @property
    def evolution_max_generation(self) -> int:
        """最大进化代数。"""
        return self._config.get("evolution", {}).get("max_generation", 10000)

    @property
    def evolution_interval(self) -> int:
        """自动进化间隔（秒）。"""
        return self._config.get("evolution", {}).get("evolution_interval", 3600)

    @property
    def evolution_reflection_frequency(self) -> int:
        """每 N 次进化后自我反思。"""
        return self._config.get("evolution", {}).get("reflection_frequency", 10)

    @property
    def evolution_log_path(self) -> str:
        """进化日志路径。"""
        path = self._config.get("evolution", {}).get(
            "evolution_log_path", "~/.elution/evolution.log"
        )
        return os.path.expanduser(path)

    @property
    def evolution_backup_before_modify(self) -> bool:
        """修改前是否自动备份。"""
        return self._config.get("evolution", {}).get("backup_before_modify", True)

    @property
    def evolution_max_backup_count(self) -> int:
        """最大备份数。"""
        return self._config.get("evolution", {}).get("max_backup_count", 50)

    @property
    def evolution_elution_root(self) -> str:
        """Elution 项目根目录。"""
        return self._config.get("evolution", {}).get("elution_root", "")

    def get_evolution_config(self) -> Dict[str, Any]:
        """获取进化配置字典。"""
        return self._config.get("evolution", {})

    # ------------------------------------------------------------------
    # 新模块配置属性
    # ------------------------------------------------------------------

    @property
    def feedback_loop_enabled(self) -> bool:
        """反馈循环是否启用。"""
        return self._config.get("feedback_loop", {}).get("enabled", True)

    @property
    def feedback_project(self) -> str:
        return self._config.get("feedback_loop", {}).get("project", "default")

    @property
    def self_code_modifier_enabled(self) -> bool:
        """自我代码修改器是否启用。"""
        return self._config.get("self_code_modifier", {}).get("enabled", True)

    @property
    def self_code_modifier_elution_root(self) -> str:
        return self._config.get("self_code_modifier", {}).get("elution_root", "")

    @property
    def self_code_modifier_max_rollback(self) -> int:
        return self._config.get("self_code_modifier", {}).get("max_rollback_count", 10)

    @property
    def self_code_modifier_test_timeout(self) -> int:
        return self._config.get("self_code_modifier", {}).get("test_timeout", 30)

    @property
    def self_code_modifier_cooldown(self) -> int:
        return self._config.get("self_code_modifier", {}).get("cooldown_minutes", 30)

    @property
    def self_learning_enabled(self) -> bool:
        """自学习引擎是否启用。"""
        return self._config.get("self_learning", {}).get("enabled", True)

    @property
    def self_learning_rate(self) -> float:
        return self._config.get("self_learning", {}).get("learning_rate", 0.1)

    @property
    def self_learning_history_size(self) -> int:
        return self._config.get("self_learning", {}).get("history_size", 500)

    @property
    def arch_adapter_enabled(self) -> bool:
        """架构适配器是否启用。"""
        return self._config.get("arch_adapter", {}).get("enabled", True)

    @property
    def arch_adapter_mode(self) -> str:
        return self._config.get("arch_adapter", {}).get("mode", "standard")

    @property
    def arch_adapter_auto_adapt(self) -> bool:
        return self._config.get("arch_adapter", {}).get("auto_adapt", True)

    @property
    def memory_evolution_enabled(self) -> bool:
        """记忆进化系统是否启用。"""
        return self._config.get("memory_evolution", {}).get("enabled", True)

    @property
    def memory_evolution_budget(self) -> int:
        return self._config.get("memory_evolution", {}).get("budget", 15000)

    def get_feedback_loop_config(self) -> Dict[str, Any]:
        return self._config.get("feedback_loop", {})

    def get_self_code_modifier_config(self) -> Dict[str, Any]:
        return self._config.get("self_code_modifier", {})

    def get_self_learning_config(self) -> Dict[str, Any]:
        return self._config.get("self_learning", {})

    def get_arch_adapter_config(self) -> Dict[str, Any]:
        return self._config.get("arch_adapter", {})

    def get_memory_evolution_config(self) -> Dict[str, Any]:
        return self._config.get("memory_evolution", {})
