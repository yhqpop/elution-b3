"""Elution LLM 客户端模块。

提供统一的 LLM 调用抽象层，支持 OpenAI 兼容 API。

逆向自 Hermes agent/transports/ 架构:
  - ProviderTransport ABC 统一各厂商 API 差异
  - 每种 API 模式 (chat_completions, anthropic_messages) 对应一个 Transport
  - 统一 NormalizedResponse 结构

Elution 简化版:
  - LLMClient ABC 定义统一接口
  - OpenAIClient 实现 OpenAI 兼容 API (OpenRouter, Ollama, NVIDIA, Qwen 等)
  - 支持流式输出 (SSE)
  - 支持工具调用 (Function Calling)
"""

from .base import LLMClient, LLMResponse, ToolCall
from .openai_client import OpenAIClient

__all__ = ["LLMClient", "LLMResponse", "ToolCall", "OpenAIClient"]
