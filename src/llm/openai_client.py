"""OpenAI 兼容 LLM 客户端。

逆向自 Hermes agent/transports/chat_completions.py 和
agent/auxiliary_client.py。

支持所有 OpenAI Chat Completions API 格式的提供商:
  - OpenAI (官方)
  - OpenRouter (聚合网关)
  - Ollama (本地部署)
  - NVIDIA NIM
  - Qwen (通义千问)
  - DeepSeek
  - Kimi (月之暗面)
  - xAI (Grok)
  - LM Studio
  - 任何 OpenAI API 兼容服务

关键设计:
  - 使用 httpx 异步 HTTP 客户端
  - 自动重试 + 指数退避
  - 支持流式输出 (SSE)
  - 支持工具调用 (Function Calling)
  - 统一的响应标准化
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, AsyncIterator, Dict, List, Optional

from .base import LLMClient, LLMResponse, ToolCall, Usage

logger = logging.getLogger(__name__)

# 默认超时 (秒)
DEFAULT_TIMEOUT = 120.0

# 最大重试次数
MAX_RETRIES = 3

# 指数退避基础延迟 (秒)
BACKOFF_BASE = 2.0


class OpenAIClient(LLMClient):
    """OpenAI 兼容 API 客户端。

    Args:
        model: 模型名称 (如 "gpt-4o", "qwen/qwen2.5-coder-32b")
        api_key: API 密钥 (可通过 OPENAI_API_KEY 环境变量获取)
        base_url: API 基础 URL (默认 https://api.openai.com/v1)
        max_tokens: 最大输出 token 数
        temperature: 采样温度 (0.0-2.0)
        timeout: 请求超时 (秒)
        max_retries: 最大重试次数
    """

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: float = 0.7,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = MAX_RETRIES,
        no_proxy: bool = True,
    ):
        self._model = model
        self._api_key = api_key
        self._base_url = base_url
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._timeout = timeout
        self._max_retries = max_retries
        self._no_proxy = no_proxy

    @property
    def model_name(self) -> str:
        return self._model

    def is_available(self) -> bool:
        """检查 API key 是否已设置。"""
        return bool(self._api_key)

    def reconfigure(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """动态重新配置 OpenAI 客户端。"""
        changes = {}
        if model is not None:
            changes["model"] = (self._model, model)
            self._model = model
        if api_key is not None:
            changes["api_key"] = ("***", "***")
            self._api_key = api_key
        if base_url is not None:
            changes["base_url"] = (self._base_url, base_url)
            self._base_url = base_url
        if max_tokens is not None:
            changes["max_tokens"] = (self._max_tokens, max_tokens)
            self._max_tokens = max_tokens
        if temperature is not None:
            changes["temperature"] = (self._temperature, temperature)
            self._temperature = temperature
        return {"success": True, "changes": changes}

    def _http_client(self):
        """惰性导入 httpx，避免无网络环境报错。

        返回 httpx.AsyncClient (异步上下文管理器)，不能是 async def
        因为 async with 需要的是对象本身，不是协程。
        """
        import httpx
        logger.debug("HTTP client: base_url=%s, trust_env=%s, no_proxy=%s",
                     self._base_url, not self._no_proxy, self._no_proxy)

        headers = {
            "Content-Type": "application/json",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        return httpx.AsyncClient(
            base_url=self._base_url or "https://api.openai.com/v1",
            headers=headers,
            timeout=self._timeout,
            trust_env=not self._no_proxy,
        )

    @staticmethod
    def _sanitize_string(text: str) -> str:
        """清理字符串中的 Unicode surrogate 字符。

        Surrogate 字符 (U+D800..U+DFFF) 是 UTF-16 的中间表示，
        不能直接编码为 UTF-8。常见来源：LLM 响应解析、工具返回结果。
        """
        if not text:
            return text
        # encode 用 surrogatepass 允许 surrogate 通过，decode 用 replace 替换
        return text.encode("utf-8", "surrogatepass").decode("utf-8", "replace")

    def _sanitize_message(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        """递归清理消息中的 surrogate 字符，并修复 tool_calls arguments。

        修复两个常见问题:
        1. Unicode surrogate 字符 (U+D800..U+DFFF) — 不能编码为 UTF-8
        2. 损坏的 JSON arguments — LLM 生成的引号未转义导致 Ollama 解析失败
        """
        if msg.get("content") is not None:
            msg["content"] = self._sanitize_string(str(msg["content"]))
        # 清理 tool_call_id (tool role 消息)
        if msg.get("tool_call_id"):
            msg["tool_call_id"] = self._sanitize_string(str(msg["tool_call_id"]))
        # 清理 tool_calls arguments (assistant role 消息)
        if msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                if isinstance(tc, dict):
                    func = tc.get("function", {})
                    if isinstance(func, dict) and func.get("arguments"):
                        args_raw = self._sanitize_string(str(func["arguments"]))
                        func["arguments"] = self._repair_json_args(args_raw)
        return msg

    @staticmethod
    def _repair_json_args(args_raw: str) -> str:
        """修复 LLM 生成的损坏 JSON arguments。

        常见问题:
        1. arguments 本身就是代码/文本，不是 JSON 对象
        2. 引号嵌套错误导致 JSON 解析失败
        3. arguments 包含多行字符串但缺少正确转义

        策略:
        - 先尝试直接解析
        - 失败时尝试提取合法的 JSON 对象部分
        - 最后兜底: 将整个内容作为 content 字段的值包装成 JSON 对象
        """
        # 尝试 1: 直接解析
        try:
            parsed = json.loads(args_raw)
            return json.dumps(parsed, ensure_ascii=False)
        except (json.JSONDecodeError, TypeError):
            pass

        # 尝试 2: 看起来像 JSON 对象但引号有问题
        # 如果以 { 开头，尝试修复为合法 JSON
        stripped = args_raw.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                # 尝试用宽松方式解析
                parsed = json.loads(args_raw)
                return json.dumps(parsed, ensure_ascii=False)
            except (json.JSONDecodeError, TypeError):
                pass

            # 提取第一个键值对作为 content
            # 常见情况: LLM 把整个代码块当 arguments，而不是 JSON
            # 例如: {"content": "```python\n..."} 但内部引号未转义
            # 策略: 找到第一个键，将其值作为 content 字段
            import re
            # 尝试匹配 {"key": "value"} 模式
            match = re.match(r'\{\s*"(\w+)"\s*:\s*', stripped)
            if match:
                key = match.group(1)
                # 提取剩余内容作为 value
                rest = stripped[len(match.group(0)):-1]  # 去掉 { 和 }
                # 将 rest 作为 value 的安全字符串
                safe_value = json.dumps(rest, ensure_ascii=False)
                return json.dumps({key: safe_value}, ensure_ascii=False)

        # 兜底: 包装成 {"content": "..."} 格式
        safe_content = json.dumps(args_raw, ensure_ascii=False)
        return json.dumps({"content": safe_content}, ensure_ascii=False)

    def _build_messages(
        self,
        system: Optional[str] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """构建消息列表。

        如果提供 system 参数，将其作为 system role 消息插入到消息列表开头。
        同时清理所有消息中的 Unicode surrogate 字符，防止 JSON 序列化失败。
        """
        msg_list = list(messages) if messages else []
        # 清理所有消息中的 surrogate 字符
        msg_list = [self._sanitize_message(m) for m in msg_list]
        if system:
            # 检查是否已有 system 消息
            has_system = any(m.get("role") == "system" for m in msg_list)
            if not has_system:
                msg_list.insert(0, {"role": "system", "content": system})
        return msg_list

    def _build_payload(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        stream: bool = False,
    ) -> Dict[str, Any]:
        """构建 API 请求体。"""
        payload = {
            "model": self._model,
            "messages": messages,
            "stream": stream,
        }

        if self._max_tokens:
            payload["max_tokens"] = self._max_tokens

        payload["temperature"] = self._temperature

        if tools:
            payload["tools"] = tools

        return payload

    async def chat(
        self,
        system: Optional[str] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> LLMResponse:
        """发送非流式聊天请求。

        支持自动重试 (指数退避)。
        """
        msg_list = self._build_messages(system, messages)
        payload = self._build_payload(msg_list, tools, stream=False)

        last_error = None
        for attempt in range(self._max_retries + 1):
            async with self._http_client() as client:
                try:
                    response = await client.post("/chat/completions", json=payload)
                    response.raise_for_status()
                    data = response.json()

                    return self._parse_response(data)

                except Exception as e:
                    last_error = e
                    error_msg = str(e).lower()

                    # 不重试的情况: 400 参数错误、401 认证失败
                    if any(code in error_msg for code in ["400", "401"]):
                        logger.error("Non-retryable error: %s", e)
                        break

                    # 重试情况: 429 频率限制、5xx 服务器错误、网络错误
                    if attempt < self._max_retries:
                        wait_time = BACKOFF_BASE ** (attempt + 1)
                        logger.warning(
                            "Attempt %d/%d failed: %s — retrying in %.1fs",
                            attempt + 1,
                            self._max_retries,
                            e,
                            wait_time,
                        )
                        await asyncio.sleep(wait_time)
                    else:
                        logger.error(
                            "All %d retries failed. Last error: %s",
                            self._max_retries,
                            e,
                        )

        raise RuntimeError(f"LLM API 调用失败: {last_error}")

    async def stream_chat(
        self,
        system: Optional[str] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncIterator[str]:
        """发送流式聊天请求。

        注意: 流式模式下不支持工具调用 (工具调用需要完整响应)。
        如果同时提供了 tools 参数，将降级为非流式模式。
        """
        if tools:
            # 降级为非流式
            response = await self.chat(system, messages, tools)
            if response.content:
                yield response.content
            return

        msg_list = self._build_messages(system, messages)
        payload = self._build_payload(msg_list, tools=None, stream=True)

        async with self._http_client() as client:
            async with client.stream("POST", "/chat/completions", json=payload) as response:
                response.raise_for_status()

                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue

                    data_str = line[6:].strip()
                    if data_str == "[DONE]":
                        break

                    try:
                        data = json.loads(data_str)
                        content = data.get("choices", [{}])[0].get("delta", {}).get("content", "")
                        if content:
                            yield content
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue

    def _parse_response(self, data: Dict[str, Any]) -> LLMResponse:
        """解析 API 响应为标准化 LLMResponse。

        逆向自 Hermes chat_completions.py normalize_response。
        """
        choice = data.get("choices", [{}])[0]
        message = choice.get("message", {})

        content = message.get("content")
        finish_reason = choice.get("finish_reason", "stop")

        # 解析工具调用
        tool_calls = None
        raw_tool_calls = message.get("tool_calls")
        if raw_tool_calls:
            tool_calls = [
                ToolCall(
                    id=tc.get("id", ""),
                    name=tc.get("function", {}).get("name", ""),
                    arguments=tc.get("function", {}).get("arguments", "{}"),
                )
                for tc in raw_tool_calls
            ]

        # 解析 token 使用量
        usage_data = data.get("usage", {})
        usage = None
        if usage_data:
            usage = Usage(
                prompt_tokens=usage_data.get("prompt_tokens", 0),
                completion_tokens=usage_data.get("completion_tokens", 0),
                total_tokens=usage_data.get("total_tokens", 0),
                cached_tokens=usage_data.get("prompt_tokens_details", {}).get("cached_tokens", 0),
            )

        # 厂商特定数据
        provider_data = {}
        # 提取 reasoning 内容 (部分模型支持)
        reasoning_content = message.get("reasoning_content")
        if reasoning_content:
            provider_data["reasoning"] = reasoning_content

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            provider_data=provider_data if provider_data else None,
        )

    async def summarize(
        self,
        text: str,
        target_length: Optional[int] = None,
    ) -> Optional[str]:
        """摘要文本 (用于上下文压缩)。

        使用低温度确保摘要稳定。
        """
        original_temp = self._temperature
        original_max = self._max_tokens

        try:
            self._temperature = 0.1
            if target_length:
                self._max_tokens = max(target_length, 256)

            prompt = (
                f"请将以下内容精简为关键要点，保留核心信息，去除冗余:\n\n"
                f"---\n{text[:15000]}\n---"
            )
            response = await self.chat(
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content if response.content else None
        except Exception as e:
            logger.warning("LLM summarize failed: %s", e)
            return None
        finally:
            self._temperature = original_temp
            self._max_tokens = original_max


# 需要导入 asyncio
import asyncio