---
title: "第17讲 真实 LLM 客户端模块"
date: 2026-06-25
tags: [elution, note, lesson-17]
---

# 第17讲 真实 LLM 客户端模块

## 学习目标

逆向 Hermes 的 LLM 传输层架构，构建 Elution 的统一 LLM 客户端抽象层。

## Hermes 架构分析

### 传输层模式

Hermes 使用 **ProviderTransport ABC** 模式统一各厂商 API 差异:

```
ProviderTransport (ABC)
  ├── ChatCompletionsTransport  # OpenAI 兼容 (~16 个提供商)
  ├── AnthropicTransport        # Anthropic Messages API
  └── (其他厂商适配器)
```

每个 Transport 实现:
- `convert_messages()`: 消息格式转换
- `convert_tools()`: 工具 schema 转换
- `build_kwargs()`: 构建 API 请求参数
- `normalize_response()`: 标准化响应为 NormalizedResponse

### 关键设计点

1. **消息清洗**: 移除 Hermes 内部标记 (_prefixed keys)、厂商特定字段
2. **Provider Profile**: 每个已知提供商有独立 profile 文件管理 quirks
3. **重试策略**: 指数退避，区分可重试 (429/5xx) 和不可重试 (400/401) 错误
4. **流式输出**: SSE 流式，逐 chunk 返回

## Elution 简化实现

### LLMClient ABC

```python
class LLMClient(abc.ABC):
    async def chat(system, messages, tools) -> LLMResponse: ...
    async def stream_chat(system, messages, tools) -> AsyncIterator[str]: ...
    async def summarize(text, target_length) -> Optional[str]: ...
    @property
    def model_name(self) -> str: ...
    def is_available(self) -> bool: ...
```

### OpenAIClient 关键特性

- 支持所有 OpenAI 兼容 API (OpenRouter, Ollama, NVIDIA, Qwen, DeepSeek, Kimi 等)
- 自动重试: 指数退避 (2^attempt 秒)，最多 3 次
- 工具调用: OpenAI Function Calling 格式
- 流式输出: SSE 逐 chunk yield
- Token 统计: prompt/completion/total/cached
- 摘要模式: 低温度 (0.1) 确保稳定性

### CLI 集成

新增参数:
- `--api-key`: API 密钥 (或 OPENAI_API_KEY 环境变量)
- `--base-url`: API 基础 URL (支持 Ollama 本地部署)
- `--max-tokens`: 最大输出 token
- `--temperature`: 采样温度

使用示例:
```bash
# OpenAI 官方
python main.py --model gpt-4o --api-key sk-xxx --prompt "你好"

# Ollama 本地
python main.py --model qwen2.5-coder:32b --base-url http://localhost:11434/v1 --api-key ollama --prompt "你好"

# OpenRouter
python main.py --model qwen/qwen2.5-coder-32b --base-url https://openrouter.ai/api/v1 --api-key sk-or-xxx --prompt "你好"
```

## 经验教训

1. **_http_client() 不能是 async def**: `async with` 需要对象本身支持上下文管理协议，不是协程
2. **LLMResponse 需要兼容 dict**: AgentLoop 直接 `response["content"]` 和 `response.get("tool_calls")`
3. **pytest-asyncio 需要 asyncio_mode = "auto"**: 在 pyproject.toml 配置
4. **摘要功能不能阻塞事件循环**: 使用低温度 + 独立的 chat 调用

## 下一步

- Phase 3b: 多 Agent 协调器集成真实 LLM
- Phase 3c: 上下文管理增强 (window size 自适应)
