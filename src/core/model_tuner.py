"""Elution Model Tuner — 模型能力探测与参数自动调优。

探测当前 LLM 的实际能力限制（上下文窗口、max_tokens等），
自动校验并调整系统配置以适配模型。
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# 已知模型的上下文窗口（模型名关键词 → 上下文长度）
KNOWN_CONTEXT_WINDOWS: Dict[str, int] = {
    "gpt-4": 8192,
    "gpt-4-32k": 32768,
    "gpt-4o": 128000,
    "gpt-4o-mini": 128000,
    "claude": 200000,
    "gemini": 1048576,
    "qwen": 131072,
    "qwen2": 131072,
    "qwen3": 131072,
    "deepseek": 65536,
    "llama": 8192,
    "llama3": 8192,
    "mistral": 32768,
    "codestral": 256000,
    "command-r": 131072,
}

# 已知模型的最大输出 token（模型名关键词 → max_tokens）
KNOWN_MAX_OUTPUT: Dict[str, int] = {
    "gpt-4o": 16384,
    "qwen": 8192,
    "qwen2": 8192,
    "qwen3": 8192,
    "claude": 8192,
    "deepseek": 8192,
    "llama": 4096,
}

# 安全边界（无论如何不超过这些值）
MAX_SAFE_CONTEXT = 131072
MAX_SAFE_OUTPUT = 16384


def detect_model_capabilities(
    model_name: str,
    llm_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """探测模型的实际能力限制。

    Args:
        model_name: 模型名称
        llm_client: LLM 客户端（可选，用于 API 探测）

    Returns:
        {context_window, max_output, provider, model_family}
    """
    model_lower = model_name.lower()

    # 1. 尝试从已知模型映射表匹配
    context_window = 4096  # 最低安全默认值
    max_output = 2048

    for keyword, ctx in KNOWN_CONTEXT_WINDOWS.items():
        if keyword in model_lower:
            context_window = ctx
            break

    for keyword, out in KNOWN_MAX_OUTPUT.items():
        if keyword in model_lower:
            max_output = out
            break

    # 2. 尝试通过 API 探测（仅对 Ollama 端点，避免无用请求）
    if llm_client:
        try:
            api_base = getattr(llm_client, '_base_url', '')
            if api_base and ("ollama" in api_base.lower() or "11434" in api_base):
                show_url = api_base.replace('/v1', '').replace('/v1/', '') + '/api/show'
                import httpx
                resp = httpx.post(show_url, json={"model": model_name}, timeout=5)
                if resp.status_code == 200:
                    data = resp.json()
                    if "context_length" in data:
                        context_window = min(int(data["context_length"]), MAX_SAFE_CONTEXT)
                    if "max_tokens" in data:
                        max_output = min(int(data["max_tokens"]), MAX_SAFE_OUTPUT)
        except Exception:
            pass

    # 3. 模型族识别
    model_family = "unknown"
    for family in ["gpt", "claude", "gemini", "qwen", "deepseek", "llama", "mistral"]:
        if family in model_lower:
            model_family = family
            break

    return {
        "model_name": model_name,
        "model_family": model_family,
        "context_window": min(context_window, MAX_SAFE_CONTEXT),
        "max_output": min(max_output, MAX_SAFE_OUTPUT),
        "provider": getattr(llm_client, '_base_url', 'unknown'),
    }


def tune_config_for_model(
    config: Dict[str, Any],
    capabilities: Dict[str, Any],
) -> Dict[str, Any]:
    """根据模型能力自动调整配置参数。

    Args:
        config: 当前配置字典
        capabilities: 模型能力字典

    Returns:
        调整后的配置 + 变更说明
    """
    changes = {}
    ctx = capabilities.get("context_window", 4096)
    max_out = capabilities.get("max_output", 2048)

    # context_length：不超过模型上限的 80%
    recommended_ctx = int(ctx * 0.8)
    current_ctx = config.get("context_length", 131072)
    if current_ctx > ctx:
        changes["context_length"] = (current_ctx, recommended_ctx)
        config["context_length"] = recommended_ctx

    # max_tokens：不超过模型输出上限
    current_max = config.get("max_tokens", 4096)
    if current_max > max_out:
        new_max = min(current_max, max_out)
        changes["max_tokens"] = (current_max, new_max)
        config["max_tokens"] = new_max

    # max_turns：根据上下文窗口调整
    current_turns = config.get("max_turns", 5)
    if ctx >= 32000 and current_turns < 8:
        new_turns = min(current_turns + 3, 8)
        changes["max_turns"] = (current_turns, new_turns)
        config["max_turns"] = new_turns
    elif ctx < 8000 and current_turns > 3:
        new_turns = max(current_turns - 2, 3)
        changes["max_turns"] = (current_turns, new_turns)
        config["max_turns"] = new_turns

    # temperature：根据模型族推荐
    family = capabilities.get("model_family", "unknown")
    current_temp = config.get("temperature", 0.7)
    if family in ("qwen", "deepseek") and current_temp > 0.8:
        changes["temperature"] = (current_temp, 0.7)
        config["temperature"] = 0.7

    return {
        "config": config,
        "changes": changes,
        "model": capabilities.get("model_name", "unknown"),
        "detected_context": ctx,
        "detected_max_output": max_out,
    }
