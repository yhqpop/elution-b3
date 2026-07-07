"""LLM 客户端抽象基类。

逆向自 Hermes agent/transports/base.py ProviderTransport 和
agent/transports/types.py NormalizedResponse。

核心设计:
  - 统一的 chat() 接口，返回标准化响应
  - 统一的 summarize() 接口用于上下文压缩
  - 支持同步和异步两种模式
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional


@dataclass
class ToolCall:
    """工具调用结构。

    逆向自 Hermes NormalizedResponse.ToolCall。

    Attributes:
        id: 工具调用唯一标识
        name: 工具名称
        arguments: JSON 字符串参数
    """
    id: str
    name: str
    arguments: str


@dataclass
class Usage:
    """Token 使用统计。

    Attributes:
        prompt_tokens: 输入 token 数
        completion_tokens: 输出 token 数
        total_tokens: 总 token 数
        cached_tokens: 缓存读取 token 数 (可选)
    """
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0


@dataclass
class LLMResponse:
    """标准化 LLM 响应。

    逆向自 Hermes NormalizedResponse。

    兼容 dict 访问 (AgentLoop 直接取 response["content"])。

    Attributes:
        content: 文本内容
        tool_calls: 工具调用列表 (None 表示无工具调用)
        finish_reason: 终止原因 (stop / tool_calls / length)
        usage: Token 使用统计
        provider_data: 厂商特定数据 (reasoning 等)
    """
    content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None
    finish_reason: str = "stop"
    usage: Optional[Usage] = None
    provider_data: Optional[Dict[str, Any]] = None

    def get(self, key: str, default: Any = None) -> Any:
        """兼容 dict.get() 接口。"""
        return getattr(self, key, default)

    def __getitem__(self, key: str) -> Any:
        """兼容 dict[key] 接口。"""
        return getattr(self, key, None)


class LLMClient(abc.ABC):
    """LLM 客户端抽象基类。

    定义统一的 LLM 调用接口。所有 LLM 提供商适配器必须实现此接口。

    逆向自 Hermes ProviderTransport ABC + agent_runtime_helpers。

    Args:
        model: 模型名称
        api_key: API 密钥
        base_url: API 基础 URL
        max_tokens: 最大输出 token 数
        temperature: 采样温度
    """

    @abc.abstractmethod
    async def chat(
        self,
        system: Optional[str] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> LLMResponse:
        """发送聊天请求。

        Args:
            system: 系统提示词
            messages: 对话消息列表 [{"role": "user", "content": "..."}]
            tools: 工具定义列表 (OpenAI Function Calling 格式)

        Returns:
            LLMResponse 标准化响应

        Raises:
            RuntimeError: 当 API 调用失败时
        """
        ...

    @abc.abstractmethod
    async def stream_chat(
        self,
        system: Optional[str] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncIterator[str]:
        """流式发送聊天请求。

        Args:
            system: 系统提示词
            messages: 对话消息列表
            tools: 工具定义列表

        Yields:
            每个生成的文本片段 (str)
        """
        ...

    async def summarize(
        self,
        text: str,
        target_length: Optional[int] = None,
    ) -> Optional[str]:
        """摘要文本 (用于上下文压缩)。

        Args:
            text: 待摘要的文本
            target_length: 目标摘要长度 (token)

        Returns:
            摘要文本，失败返回 None
        """
        prompt = (
            f"请将以下内容精简为关键要点，保留核心信息:\n\n"
            f"---\n{text}\n---"
        )
        try:
            response = await self.chat(messages=[{"role": "user", "content": prompt}])
            if response and response.content:
                return response.content
        except Exception:
            pass
        return None

    @property
    @abc.abstractmethod
    def model_name(self) -> str:
        """返回当前模型名称。"""
        ...

    @abc.abstractmethod
    def is_available(self) -> bool:
        """检查客户端是否可用 (API key 已设置等)。"""
        ...

    def reconfigure(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """动态重新配置 LLM 客户端。

        子类可以覆写此方法以支持热更新配置。
        默认实现在 OpenAIClient 等具体类中。
        """
        return {"success": False, "error": "reconfigure not implemented"}


class MockLLMClient(LLMClient):
    """模拟 LLM 客户端 (用于测试)。

    预设响应列表，按调用顺序返回。
    """

    def __init__(
        self,
        responses: Optional[List[Dict[str, Any]]] = None,
        model_name: str = "mock",
        loop_on_exhaust: bool = False,
    ):
        self._responses = responses or [
            {"content": "这是模拟响应。", "finish_reason": "stop"}
        ]
        self._index = 0
        self._model_name = model_name
        self._loop_on_exhaust = loop_on_exhaust
        self._call_history: List[Dict[str, Any]] = []

    async def chat(
        self,
        system: Optional[str] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> LLMResponse:
        """返回预设响应。"""
        self._call_history.append({
            "system": system,
            "messages": messages,
            "tools": tools,
        })

        if self._index >= len(self._responses):
            # 响应耗尽: 返回空响应而非无限循环，避免测试挂起
            return LLMResponse(
                content="[MockLLM: 预设响应已耗尽]",
                finish_reason="stop",
                usage=Usage(prompt_tokens=0, completion_tokens=1, total_tokens=1),
            )

        resp_data = self._responses[self._index]
        self._index += 1

        tool_calls = None
        if "tool_calls" in resp_data:
            tool_calls = [
                ToolCall(
                    id=tc.get("id", f"call_{self._index}"),
                    name=tc["name"],
                    arguments=tc["arguments"] if isinstance(tc["arguments"], str) else str(tc["arguments"]),
                )
                for tc in resp_data["tool_calls"]
            ]

        return LLMResponse(
            content=resp_data.get("content"),
            tool_calls=tool_calls,
            finish_reason=resp_data.get("finish_reason", "stop"),
            usage=Usage(
                prompt_tokens=resp_data.get("prompt_tokens", 10),
                completion_tokens=resp_data.get("completion_tokens", 20),
                total_tokens=resp_data.get("total_tokens", 30),
            ),
        )

    async def stream_chat(
        self,
        system: Optional[str] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncIterator[str]:
        """流式返回预设响应的文本片段。"""
        chat_resp = await self.chat(system, messages, tools)
        if chat_resp.content:
            # 按字符逐字 yield (模拟流式)
            for char in chat_resp.content:
                yield char

    @property
    def model_name(self) -> str:
        return self._model_name

    def is_available(self) -> bool:
        return True

    def get_call_count(self) -> int:
        """返回调用次数。"""
        return len(self._call_history)

    def get_last_call(self) -> Optional[Dict[str, Any]]:
        """返回最后一次调用参数。"""
        return self._call_history[-1] if self._call_history else None

    def reset(self) -> None:
        """重置调用计数。"""
        self._index = 0
        self._call_history = []


__all__ = ["LLMClient", "LLMResponse", "ToolCall", "Usage", "MockLLMClient"]
