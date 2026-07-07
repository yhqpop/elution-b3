"""模型权重适配器 — 进化引擎的模型层控制。

能力:
  1. 动态 provider 切换 — 运行时切换 LLM provider
  2. 模型参数自适应调整 — temperature/max_tokens/top_p 等
  3. 本地模型微调接口 — LoRA/QLoRA 适配器
  4. 推理引擎切换 — llama.cpp / vLLM / Ollama
  5. 模型性能监控 — 跟踪推理质量与速度
  6. 多模型路由 — 根据任务类型选择最优模型

设计:
  此模块控制 Elution 的 LLM 层，允许进化引擎
  动态调整推理模型、参数和策略。
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ============================================================================
# 推理引擎类型
# ============================================================================

class InferenceEngine(Enum):
    """推理引擎。"""
    API = "api"                    # 远程 API
    OLLAMA = "ollama"             # Ollama
    LLAMA_CPP = "llama_cpp"       # llama.cpp
    VLLM = "vllm"                 # vLLM
    TRANSFORMERS = "transformers" # HuggingFace Transformers


# ============================================================================
# 模型配置
# ============================================================================

@dataclass
class ModelConfig:
    """模型配置。"""
    name: str
    provider: str
    engine: InferenceEngine
    base_url: str
    api_key: str = ""
    temperature: float = 0.7
    max_tokens: int = 4096
    top_p: float = 1.0
    top_k: int = 50
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    context_length: int = 131072
    reasoning_enabled: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "provider": self.provider,
            "engine": self.engine.value,
            "base_url": self.base_url,
            "api_key": "***" if self.api_key else "",
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            "context_length": self.context_length,
            "reasoning_enabled": self.reasoning_enabled,
        }


# ============================================================================
# 微调配置
# ============================================================================

@dataclass
class FineTuneConfig:
    """微调配置。"""
    base_model: str
    method: str  # "lora" / "qlora" / "full"
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])
    epochs: int = 3
    learning_rate: float = 2e-4
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    output_dir: str = "~/.elution/finetune"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "base_model": self.base_model,
            "method": self.method,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "target_modules": self.target_modules,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "output_dir": self.output_dir,
        }


# ============================================================================
# 推理性能指标
# ============================================================================

@dataclass
class InferenceMetrics:
    """推理性能指标。"""
    model_name: str
    total_calls: int = 0
    total_tokens: int = 0
    avg_latency_ms: float = 0.0
    avg_tokens_per_second: float = 0.0
    error_rate: float = 0.0
    success_count: int = 0
    error_count: int = 0
    total_latency_ms: float = 0.0

    def record_call(
        self,
        tokens: int,
        latency_ms: float,
        success: bool,
    ) -> None:
        """记录一次推理调用。"""
        self.total_calls += 1
        self.total_tokens += tokens
        self.total_latency_ms += latency_ms

        if success:
            self.success_count += 1
        else:
            self.error_count += 1

        if self.total_calls > 0:
            self.avg_latency_ms = self.total_latency_ms / self.total_calls
            self.avg_tokens_per_second = (
                tokens / (latency_ms / 1000) if latency_ms > 0 else 0.0
            )
            self.error_rate = self.error_count / self.total_calls

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "total_calls": self.total_calls,
            "total_tokens": self.total_tokens,
            "avg_latency_ms": round(self.avg_latency_ms, 1),
            "avg_tokens_per_second": round(self.avg_tokens_per_second, 1),
            "error_rate": round(self.error_rate, 4),
            "success_count": self.success_count,
            "error_count": self.error_count,
        }


# ============================================================================
# 模型权重适配器
# ============================================================================

class WeightAdapter:
    """模型权重适配器。

    控制 Elution 的 LLM 层，支持:
    - 动态 provider 切换
    - 模型参数自适应调整
    - 本地模型微调
    - 推理引擎切换
    - 多模型路由
    - 性能监控

    Usage:
        adapter = WeightAdapter()
        adapter.switch_provider("ollama", "qwen2.5-72b")
        adapter.adjust_parameters(temperature=0.9)
        adapter.fine_tune(data, config)
    """

    def __init__(self):
        # 当前模型配置
        self._current_model: Optional[ModelConfig] = None

        # 模型库
        self._models: Dict[str, ModelConfig] = {}
        self._init_default_models()

        # 微调配置
        self._fine_tune_configs: Dict[str, FineTuneConfig] = {}
        self._active_adapter: Optional[str] = None

        # 性能指标
        self._metrics: Dict[str, InferenceMetrics] = {}

        # 路由规则
        self._routing_rules: List[Dict[str, Any]] = []

        # 进化历史
        self._history: List[Dict[str, Any]] = []

    def _init_default_models(self) -> None:
        """初始化默认模型配置。"""
        defaults = [
            ModelConfig(
                name="default",
                provider="default",
                engine=InferenceEngine.API,
                base_url="https://default.com/v1",
                temperature=0.7,
                max_tokens=4096,
                context_length=131072,
            ),
            ModelConfig(
                name="gpt-4o",
                provider="openai",
                engine=InferenceEngine.API,
                base_url="https://api.openai.com/v1",
                temperature=0.7,
                max_tokens=4096,
                context_length=128000,
            ),
            ModelConfig(
                name="gpt-4.1",
                provider="openai",
                engine=InferenceEngine.API,
                base_url="https://api.openai.com/v1",
                temperature=0.7,
                max_tokens=8192,
                context_length=1048576,
            ),
            ModelConfig(
                name="claude-sonnet-4",
                provider="anthropic",
                engine=InferenceEngine.API,
                base_url="https://api.anthropic.com",
                temperature=0.7,
                max_tokens=8192,
                context_length=200000,
            ),
            ModelConfig(
                name="qwen2.5-72b",
                provider="ollama",
                engine=InferenceEngine.OLLAMA,
                base_url="http://localhost:11434/v1",
                temperature=0.7,
                max_tokens=8192,
                context_length=32768,
            ),
            ModelConfig(
                name="qwen3-235b",
                provider="ollama",
                engine=InferenceEngine.OLLAMA,
                base_url="http://localhost:11434/v1",
                temperature=0.7,
                max_tokens=8192,
                context_length=32768,
            ),
            ModelConfig(
                name="deepseek-v3",
                provider="ollama",
                engine=InferenceEngine.OLLAMA,
                base_url="http://localhost:11434/v1",
                temperature=0.7,
                max_tokens=8192,
                context_length=32768,
            ),
            ModelConfig(
                name="llama-3.3-70b",
                provider="ollama",
                engine=InferenceEngine.OLLAMA,
                base_url="http://localhost:11434/v1",
                temperature=0.7,
                max_tokens=8192,
                context_length=32768,
            ),
            ModelConfig(
                name="anthropic/claude-sonnet-4",
                provider="openrouter",
                engine=InferenceEngine.API,
                base_url="https://openrouter.ai/api/v1",
                temperature=0.7,
                max_tokens=8192,
                context_length=200000,
            ),
        ]

        for model in defaults:
            self._models[model.name] = model

        # 设置默认模型
        self._current_model = defaults[0]

    # ------------------------------------------------------------------
    # Provider 切换
    # ------------------------------------------------------------------

    def switch_provider(
        self,
        provider: str,
        model: str,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        reason: str = "",
    ) -> Dict[str, Any]:
        """切换 LLM provider 和模型。

        Args:
            provider: provider 名称
            model: 模型名称
            base_url: 基础 URL
            api_key: API key
            reason: 切换原因

        Returns:
            切换结果
        """
        old_model = self._current_model.name if self._current_model else "none"

        # 检查是否存在
        model_key = model
        if model_key not in self._models:
            # 动态创建
            self._models[model_key] = ModelConfig(
                name=model,
                provider=provider,
                engine=InferenceEngine.API,
                base_url=base_url or f"https://{provider}.com/v1",
                api_key=api_key or "",
            )

        self._current_model = self._models[model_key]
        if base_url:
            self._current_model.base_url = base_url
        if api_key:
            self._current_model.api_key = api_key

        # 初始化性能指标
        if model_key not in self._metrics:
            self._metrics[model_key] = InferenceMetrics(model_name=model_key)

        # 记录历史
        self._log_change("switch_provider", {
            "from": old_model,
            "to": model,
            "provider": provider,
        }, reason)

        logger.info("Model switched: %s -> %s (%s)", old_model, model, provider)
        return {
            "success": True,
            "old_model": old_model,
            "new_model": self._current_model.to_dict(),
        }

    def switch_engine(
        self,
        engine: str,
        model: str = "",
        reason: str = "",
    ) -> Dict[str, Any]:
        """切换推理引擎。"""
        engine_enum = InferenceEngine(engine)

        if model:
            # 切换到指定引擎的模型
            for name, config in self._models.items():
                if config.engine == engine_enum and (not model or model in name):
                    self._current_model = config
                    self._log_change("switch_engine", {
                        "engine": engine,
                        "model": name,
                    }, reason)
                    return {
                        "success": True,
                        "engine": engine,
                        "model": config.to_dict(),
                    }

            return {"success": False, "error": f"No model found for engine: {engine}"}

        return {
            "success": False,
            "error": "Specify a model for the engine",
            "available_engines": list(InferenceEngine.__members__.keys()),
        }

    # ------------------------------------------------------------------
    # 参数调整
    # ------------------------------------------------------------------

    def adjust_parameters(
        self,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        reason: str = "",
    ) -> Dict[str, Any]:
        """动态调整模型参数。"""
        if not self._current_model:
            return {"success": False, "error": "No model selected"}

        changes = {}
        model = self._current_model

        if temperature is not None:
            changes["temperature"] = (model.temperature, temperature)
            model.temperature = max(0.0, min(2.0, temperature))

        if max_tokens is not None:
            changes["max_tokens"] = (model.max_tokens, max_tokens)
            model.max_tokens = max(256, min(131072, max_tokens))

        if top_p is not None:
            changes["top_p"] = (model.top_p, top_p)
            model.top_p = max(0.0, min(1.0, top_p))

        if top_k is not None:
            changes["top_k"] = (model.top_k, top_k)
            model.top_k = max(1, top_k)

        if frequency_penalty is not None:
            changes["frequency_penalty"] = (model.frequency_penalty, frequency_penalty)
            model.frequency_penalty = max(-2.0, min(2.0, frequency_penalty))

        if presence_penalty is not None:
            changes["presence_penalty"] = (model.presence_penalty, presence_penalty)
            model.presence_penalty = max(-2.0, min(2.0, presence_penalty))

        if changes:
            self._log_change("adjust_parameters", changes, reason)

        return {
            "success": True,
            "changes": changes,
            "current_config": model.to_dict(),
        }

    # ------------------------------------------------------------------
    # 本地模型微调
    # ------------------------------------------------------------------

    def setup_fine_tune(
        self,
        base_model: str,
        method: str = "lora",
        **kwargs,
    ) -> Dict[str, Any]:
        """设置微调配置。

        Args:
            base_model: 基础模型
            method: 微调方法 (lora/qlora/full)
            **kwargs: 微调参数

        Returns:
            配置结果
        """
        config = FineTuneConfig(
            base_model=base_model,
            method=method,
            **{k: v for k, v in kwargs.items() if k in FineTuneConfig.__dataclass_fields__},
        )
        self._fine_tune_configs[base_model] = config

        logger.info("Fine-tune config setup: %s (%s)", base_model, method)
        return {
            "success": True,
            "config": config.to_dict(),
        }

    def start_fine_tune(
        self,
        training_data: str,
        base_model: str = "",
    ) -> Dict[str, Any]:
        """启动微调训练。

        Args:
            training_data: 训练数据路径或 JSON 格式
            base_model: 基础模型（默认使用当前模型）

        Returns:
            训练启动结果
        """
        if not base_model:
            base_model = self._current_model.name if self._current_model else "qwen2.5-72b"

        config = self._fine_tune_configs.get(base_model)
        if not config:
            config = FineTuneConfig(base_model=base_model)
            self._fine_tune_configs[base_model] = config

        output_dir = Path(config.output_dir).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)

        # 保存训练数据
        data_path = output_dir / f"training_{base_model}.json"
        if Path(training_data).exists():
            import shutil
            shutil.copy2(training_data, str(data_path))
        else:
            # 假设是 JSON 字符串
            with open(data_path, "w", encoding="utf-8") as f:
                f.write(training_data)

        # 生成训练脚本
        script_path = output_dir / f"train_{base_model}.py"
        script = self._generate_training_script(config, str(data_path))
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script)

        self._active_adapter = base_model
        self._log_change("start_fine_tune", {
            "base_model": base_model,
            "method": config.method,
            "data_path": str(data_path),
            "script_path": str(script_path),
        }, "Evolution: model fine-tuning")

        return {
            "success": True,
            "base_model": base_model,
            "method": config.method,
            "data_path": str(data_path),
            "script_path": str(script_path),
            "output_dir": str(output_dir),
            "message": f"Training script generated. Run: python3 {script_path}",
        }

    def _generate_training_script(
        self, config: FineTuneConfig, data_path: str
    ) -> str:
        """生成微调训练脚本。"""
        return f'''"""
Elution 模型微调训练脚本
Base Model: {config.base_model}
Method: {config.method}
Generated by EvolutionEngine
"""

import os
from pathlib import Path

# 配置
BASE_MODEL = "{config.base_model}"
METHOD = "{config.method}"
DATA_PATH = "{data_path}"
OUTPUT_DIR = "{Path(config.output_dir).expanduser()}"
EPOCHS = {config.epochs}
LEARNING_RATE = {config.learning_rate}
BATCH_SIZE = {config.batch_size}
GRAD_ACCUM_STEPS = {config.gradient_accumulation_steps}

def check_dependencies():
    """检查依赖。"""
    deps = {{}}
    try:
        import torch
        deps["torch"] = torch.__version__
    except ImportError:
        deps["torch"] = "NOT INSTALLED"

    try:
        import transformers
        deps["transformers"] = transformers.__version__
    except ImportError:
        deps["transformers"] = "NOT INSTALLED"

    try:
        import peft
        deps["peft"] = peft.__version__
    except ImportError:
        deps["peft"] = "NOT INSTALLED"

    try:
        import bitsandbytes
        deps["bitsandbytes"] = bitsandbytes.__version__
    except ImportError:
        deps["bitsandbytes"] = "NOT INSTALLED"

    print("Dependencies:", deps)
    return deps

def train():
    """启动训练。"""
    deps = check_dependencies()

    if deps.get("torch") == "NOT INSTALLED":
        print("ERROR: PyTorch not installed.")
        print("Install with: pip install torch transformers peft bitsandbytes")
        return False

    print(f"Starting fine-tune: {{BASE_MODEL}} ({{METHOD}})")
    print(f"Data: {{DATA_PATH}}")
    print(f"Output: {{OUTPUT_DIR}}")
    print(f"Epochs: {{EPOCHS}}, LR: {{LEARNING_RATE}}, BS: {{BATCH_SIZE}}")

    # TODO: 实际训练逻辑
    # 此处为框架，实际训练需要完整的 transformers + peft 代码
    print("\\n[Framework ready - install dependencies to run actual training]")
    return True

if __name__ == "__main__":
    train()
'''

    def load_adapter(self, adapter_path: str) -> Dict[str, Any]:
        """加载微调适配器。"""
        path = Path(adapter_path)
        if not path.exists():
            return {"success": False, "error": f"Adapter not found: {path}"}

        self._active_adapter = adapter_path
        self._log_change("load_adapter", {"path": adapter_path}, "Evolution: loaded fine-tune adapter")

        return {
            "success": True,
            "adapter_path": adapter_path,
        }

    # ------------------------------------------------------------------
    # 多模型路由
    # ------------------------------------------------------------------

    def add_routing_rule(
        self,
        condition: str,
        model: str,
        priority: int = 0,
    ) -> Dict[str, Any]:
        """添加模型路由规则。

        Args:
            condition: 路由条件 (e.g., "coding", "creative", "analysis")
            model: 目标模型
            priority: 优先级

        Returns:
            添加结果
        """
        rule = {
            "condition": condition,
            "model": model,
            "priority": priority,
        }
        self._routing_rules.append(rule)
        self._routing_rules.sort(key=lambda r: r["priority"], reverse=True)

        return {"success": True, "total_rules": len(self._routing_rules)}

    def route_model(self, task_type: str) -> Optional[ModelConfig]:
        """根据任务类型选择模型。"""
        for rule in self._routing_rules:
            if rule["condition"] in task_type.lower():
                model_name = rule["model"]
                if model_name in self._models:
                    return self._models[model_name]

        return self._current_model

    # ------------------------------------------------------------------
    # 性能监控
    # ------------------------------------------------------------------

    def record_inference(
        self,
        model_name: str,
        tokens: int,
        latency_ms: float,
        success: bool = True,
    ) -> None:
        """记录推理性能。"""
        if model_name not in self._metrics:
            self._metrics[model_name] = InferenceMetrics(model_name=model_name)

        self._metrics[model_name].record_call(tokens, latency_ms, success)

    def get_metrics(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """获取性能指标。"""
        if model_name:
            metrics = self._metrics.get(model_name)
            return metrics.to_dict() if metrics else {}

        return {
            name: m.to_dict()
            for name, m in self._metrics.items()
        }

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------

    def _log_change(self, action: str, changes: Dict, reason: str = "") -> None:
        """记录变更历史。"""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "action": action,
            "changes": changes,
            "reason": reason,
        }
        self._history.append(entry)

    def current_model_dict(self) -> Optional[Dict[str, Any]]:
        """获取当前模型配置字典 (完整信息)。"""
        return self._current_model.to_dict() if self._current_model else None

    # ------------------------------------------------------------------
    # 公开属性 (兼容简单 API)
    # ------------------------------------------------------------------

    @property
    def current_provider(self) -> str:
        """当前 provider 名称。"""
        return self._current_model.provider if self._current_model else "default"

    @property
    def current_model(self) -> str:
        """当前模型名称。"""
        return self._current_model.name if self._current_model else "default"

    @property
    def current_temperature(self) -> float:
        """当前 temperature 值。"""
        return self._current_model.temperature if self._current_model else 0.7

    @property
    def current_max_tokens(self) -> int:
        """当前 max_tokens 值。"""
        return self._current_model.max_tokens if self._current_model else 4096

    def switch_provider(self, provider: str) -> Dict[str, Any]:
        """切换到指定 provider 的第一个模型。"""
        for name, config in self._models.items():
            if config.provider == provider:
                old_model = self._current_model.name if self._current_model else "none"
                self._current_model = config
                return {
                    "success": True,
                    "old_model": old_model,
                    "new_model": config.name,
                    "provider": provider,
                }
        return {"success": False, "error": f"No model found for provider: {provider}"}

    def switch_model(self, model_name: str) -> Dict[str, Any]:
        """切换到指定模型。"""
        if model_name not in self._models:
            return {"success": False, "error": f"Unknown model: {model_name}"}
        old_model = self._current_model.name if self._current_model else "none"
        self._current_model = self._models[model_name]
        return {
            "success": True,
            "old_model": old_model,
            "new_model": model_name,
        }

    def set_temperature(self, temperature: float) -> Dict[str, Any]:
        """设置 temperature。"""
        if not self._current_model:
            return {"success": False, "error": "No model selected"}
        old = self._current_model.temperature
        self._current_model.temperature = max(0.0, min(2.0, temperature))
        return {"success": True, "old": old, "new": self._current_model.temperature}

    def set_max_tokens(self, max_tokens: int) -> Dict[str, Any]:
        """设置 max_tokens。"""
        if not self._current_model:
            return {"success": False, "error": "No model selected"}
        old = self._current_model.max_tokens
        self._current_model.max_tokens = max(256, min(131072, max_tokens))
        return {"success": True, "old": old, "new": self._current_model.max_tokens}

    def get_model_config(self) -> Dict[str, Any]:
        """获取当前模型配置字典。"""
        if not self._current_model:
            return {"provider": "default", "model": "default"}
        return {
            "provider": self._current_model.provider,
            "model": self._current_model.name,
            "temperature": self._current_model.temperature,
            "max_tokens": self._current_model.max_tokens,
        }

    def list_models(self) -> List[Dict[str, str]]:
        """列出所有可用模型。"""
        return [
            {"name": name, "provider": config.provider, "engine": config.engine.value}
            for name, config in self._models.items()
        ]

    def status(self) -> Dict[str, Any]:
        """获取适配器状态。"""
        return {
            "current_model": self.current_model_dict(),
            "active_adapter": self._active_adapter,
            "model_count": len(self._models),
            "routing_rules": len(self._routing_rules),
            "fine_tune_configs": list(self._fine_tune_configs.keys()),
            "metrics": self.get_metrics(),
            "history": self._history[-10:],
        }
