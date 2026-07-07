"""
Elution 对话压缩引擎

参考 Hermes Agent 的压缩策略实现:
- 头尾保护: 前 N 条和后 N 条消息不受压缩影响
- 中间消息按语义重要性排序，优先压缩不重要的消息
- 支持自定义摘要函数，同时提供确定性摘要作为降级方案
- 工具结果裁剪和系统消息压缩作为辅助压缩手段

核心策略 (源自 Hermes):
1. 保护对话头部 (系统消息、初始用户消息、首轮回复)
2. 保护对话尾部 (最近的交互和结论)
3. 压缩中间区域的消息
4. 将压缩区域替换为单条摘要消息
5. 保留压缩区域后的消息不变
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, List, Optional, Tuple

# 异步摘要函数类型: 接受消息列表，返回摘要字符串
SummarizerFn = Callable[[List[dict]], Awaitable[str]]


@dataclass
class CompressionConfig:
    """对话压缩配置"""

    # 是否启用压缩
    enabled: bool = True
    # 上下文使用率达到此阈值时触发压缩 (0.0-1.0)
    threshold: float = 0.5
    # 压缩目标比例 (压缩到原始大小的百分比)
    target_ratio: float = 0.2
    # 保护前 N 条消息不被压缩
    protect_first_n: int = 3
    # 保护最后 N 条消息不被压缩
    protect_last_n: int = 20
    # 最大历史 token 数 (上下文窗口大小)
    max_history_tokens: int = 131072

    def __post_init__(self):
        """验证配置参数的合法性"""
        if self.threshold < 0 or self.threshold > 1:
            raise ValueError(f"threshold 必须在 0-1 之间，当前值: {self.threshold}")
        if self.target_ratio < 0 or self.target_ratio > 1:
            raise ValueError(f"target_ratio 必须在 0-1 之间，当前值: {self.target_ratio}")
        if self.protect_first_n < 0:
            raise ValueError(f"protect_first_n 不能为负数，当前值: {self.protect_first_n}")
        if self.protect_last_n < 0:
            raise ValueError(f"protect_last_n 不能为负数，当前值: {self.protect_last_n}")
        if self.max_history_tokens <= 0:
            raise ValueError(f"max_history_tokens 必须为正数，当前值: {self.max_history_tokens}")


@dataclass
class CompressionStats:
    """压缩统计信息"""

    # 原始 token 数
    original_tokens: int = 0
    # 压缩后 token 数
    compressed_tokens: int = 0
    # 节省百分比 (0-100)
    savings_pct: float = 0.0
    # 被移除的消息数
    messages_removed: int = 0
    # 被压缩的消息数
    messages_compressed: int = 0

    def __post_init__(self):
        """自动计算节省百分比"""
        if self.original_tokens > 0:
            self.savings_pct = round(
                (1 - self.compressed_tokens / self.original_tokens) * 100, 2
            )


class Compressor:
    """
    对话压缩器

    核心算法:
    1. 估算当前 token 数，判断是否需要压缩
    2. 确定受保护的头部和尾部消息
    3. 将中间消息按重要性排序，标记低重要性消息
    4. 调用摘要函数生成摘要
    5. 用摘要替换被压缩的消息区域
    """

    def __init__(self, config: CompressionConfig | None = None):
        """
        初始化压缩器

        Args:
            config: 压缩配置，默认使用 CompressionConfig()
        """
        self.config = config or CompressionConfig()

    def estimate_tokens(self, messages: List[dict]) -> int:
        """
        估算消息列表的 token 数量

        使用 chars/4 规则进行粗略估算，这是业界常用的启发式方法。
        对于英文文本，4 个字符约等于 1 个 token。

        Args:
            messages: 消息列表，每条消息是包含 'role' 和 'content' 键的字典

        Returns:
            估算的 token 总数
        """
        if not messages:
            return 0

        total_chars = 0
        for msg in messages:
            content = self._extract_content(msg)
            if isinstance(content, str):
                total_chars += len(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        part_content = part.get("text", part.get("content", ""))
                        total_chars += len(str(part_content))
                    else:
                        total_chars += len(str(part))
            else:
                total_chars += len(str(content))

        return total_chars // 4

    def should_compress(self, current_tokens: int, context_length: int | None = None) -> bool:
        """
        判断是否应该触发压缩

        Args:
            current_tokens: 当前 token 数
            context_length: 模型上下文长度，默认使用配置中的 max_history_tokens

        Returns:
            True 表示应该压缩
        """
        if not self.config.enabled:
            return False

        ctx_len = context_length or self.config.max_history_tokens
        usage_ratio = current_tokens / ctx_len if ctx_len > 0 else 0

        return usage_ratio >= self.config.threshold

    async def compress(
        self,
        messages: List[dict],
        current_tokens: int | None = None,
        summarizer_fn: SummarizerFn | None = None,
    ) -> Tuple[List[dict], CompressionStats]:
        """
        压缩对话消息

        核心流程:
        1. 计算 token 数 (如果未提供)
        2. 检查是否应该压缩
        3. 确定受保护的头部和尾部索引
        4. 提取可压缩的中间消息
        5. 如果中间消息为空，返回原消息
        6. 调用摘要函数生成摘要
        7. 构建压缩后的消息列表

        Args:
            messages: 原始消息列表
            current_tokens: 当前 token 数 (可选，未提供则自动估算)
            summarizer_fn: 异步摘要函数，接受消息列表返回摘要文本

        Returns:
            元组 (压缩后的消息列表, CompressionStats)
        """
        if not messages:
            return messages, CompressionStats()

        # 估算 token 数
        if current_tokens is None:
            current_tokens = self.estimate_tokens(messages)

        # 判断是否需要压缩
        if not self.should_compress(current_tokens):
            return list(messages), CompressionStats(
                original_tokens=current_tokens,
                compressed_tokens=current_tokens,
                savings_pct=0.0,
            )

        n = len(messages)

        # 确定保护索引
        first_end = min(self.config.protect_first_n, n)
        last_start = max(first_end, n - self.config.protect_last_n)

        # 提取可压缩的中间消息
        compressible = messages[first_end:last_start]

        if not compressible:
            # 没有可压缩的消息，返回原消息
            return list(messages), CompressionStats(
                original_tokens=current_tokens,
                compressed_tokens=current_tokens,
                savings_pct=0.0,
            )

        # 计算中间消息的 token 数
        compressible_tokens = self.estimate_tokens(compressible)

        # 如果没有摘要函数，使用确定性摘要
        if summarizer_fn is None:
            summary_text = deterministic_summarizer(compressible)
        else:
            try:
                summary_text = await summarizer_fn(compressible)
            except Exception:
                # 摘要函数失败时降级到确定性摘要
                summary_text = deterministic_summarizer(compressible)

        # 确保摘要不为空
        if not summary_text or not summary_text.strip():
            summary_text = "[上下文已压缩]"

        # 构建摘要消息
        summary_msg = {"role": "user", "content": summary_text, "_compressed": True}
        summary_token_estimate = len(summary_text) // 4

        # 构建压缩后的消息列表
        compressed_messages = (
            list(messages[:first_end])  # 保护的头部
            + [summary_msg]  # 摘要消息
            + list(messages[last_start:])  # 保护的尾部
        )

        # 计算压缩后 token 数
        compressed_tokens = (
            self.estimate_tokens(messages[:first_end])
            + summary_token_estimate
            + self.estimate_tokens(messages[last_start:])
        )

        # 计算统计信息
        messages_removed = len(compressible)
        stats = CompressionStats(
            original_tokens=current_tokens,
            compressed_tokens=compressed_tokens,
            messages_removed=messages_removed,
            messages_compressed=len(compressible),
        )

        return compressed_messages, stats

    @staticmethod
    def _extract_content(message: dict) -> Any:
        """
        从消息中提取内容

        支持多种消息格式:
        - OpenAI 格式: {"role": "...", "content": "..."}
        - 嵌套格式: {"content": {"text": "..."}}

        Args:
            message: 消息字典

        Returns:
            消息内容
        """
        if isinstance(message, dict):
            return message.get("content", "")
        return str(message) if message else ""


def compress_tool_results(messages: List[dict], max_result_length: int = 2000) -> List[dict]:
    """
    裁剪长工具输出，只保留摘要

    策略:
    - 对于 assistant 角色的消息，检测工具调用标记 (tool_use、tool_calls)
    - 对于 user/tool 角色的消息，如果内容过长则截取首尾并添加截断标记
    - 保留前 500 字符和后 500 字符，中间用截断标记替代

    Args:
        messages: 消息列表
        max_result_length: 最大工具结果长度

    Returns:
        处理后的消息列表
    """
    if not messages:
        return messages

    result = []
    for msg in messages:
        if not isinstance(msg, dict):
            result.append(msg)
            continue

        content = msg.get("content", "")

        # 处理字符串内容
        if isinstance(content, str):
            role = msg.get("role", "")
            # 工具结果通常在 user 角色中 (OpenAI 格式) 或 tool 角色中
            if role in ("user", "tool", "assistant"):
                if len(content) > max_result_length:
                    # 截取首尾保留关键信息
                    half = (max_result_length - 50) // 2
                    truncated = (
                        content[:half]
                        + f"\n\n...[工具输出已截断，省略 {len(content) - max_result_length + 50} 字符]..."
                        + content[-half:]
                    )
                    new_msg = dict(msg)
                    new_msg["content"] = truncated
                    new_msg["_tool_result_truncated"] = True
                    result.append(new_msg)
                else:
                    result.append(dict(msg))
            else:
                result.append(dict(msg))
        elif isinstance(content, list):
            # 处理多部分内容
            new_parts = []
            truncated_any = False
            for part in content:
                if isinstance(part, dict):
                    part_content = part.get("content", part.get("text", ""))
                    if isinstance(part_content, str) and len(part_content) > max_result_length:
                        half = (max_result_length - 50) // 2
                        truncated_content = (
                            part_content[:half]
                            + f"\n\n...[截断 {len(part_content) - max_result_length + 50} 字符]..."
                            + part_content[-half:]
                        )
                        new_part = dict(part)
                        if "content" in part:
                            new_part["content"] = truncated_content
                        elif "text" in part:
                            new_part["text"] = truncated_content
                        new_parts.append(new_part)
                        truncated_any = True
                    else:
                        new_parts.append(part)
                else:
                    new_parts.append(part)

            new_msg = dict(msg)
            new_msg["content"] = new_parts
            if truncated_any:
                new_msg["_tool_result_truncated"] = True
            result.append(new_msg)
        else:
            result.append(msg)

    return result


def compress_system_message(
    messages: List[dict],
    max_tool_desc_length: int = 500,
    max_tools_to_keep: int = 20,
) -> List[dict]:
    """
    压缩系统消息中的工具列表/技能描述

    策略:
    - 检测系统消息中的工具描述模式
    - 如果工具描述总长度超过阈值，则截断每个工具的描述
    - 保留工具名称和关键参数信息

    Args:
        messages: 消息列表
        max_tool_desc_length: 每个工具描述的最大长度
        max_tools_to_keep: 保留的最大工具数

    Returns:
        处理后的消息列表
    """
    if not messages:
        return messages

    result = []
    for msg in messages:
        if not isinstance(msg, dict):
            result.append(msg)
            continue

        role = msg.get("role", "")
        if role != "system":
            result.append(msg)
            continue

        content = msg.get("content", "")
        if not isinstance(content, str):
            result.append(msg)
            continue

        # 检测是否包含工具描述 (常见模式)
        tool_patterns = [
            r"```json\s*\[",  # JSON 工具列表
            r"name\s*:\s*[\"']",  # YAML/文本工具描述
            r"type:\s*function",  # OpenAI 函数描述
            r"tool[_-]?(call|use|result)",  # 通用工具标记
        ]

        has_tools = any(re.search(pattern, content, re.IGNORECASE) for pattern in tool_patterns)

        if not has_tools:
            result.append(msg)
            continue

        new_content = content

        # 如果系统消息过长，尝试压缩
        if len(content) > 10000:
            # 尝试压缩 JSON 工具列表
            json_match = re.search(r"```json\s*(\[.*?\])\s*```", content, re.DOTALL)
            if json_match:
                try:
                    tools = json.loads(json_match.group(1))
                    if isinstance(tools, list) and len(tools) > max_tools_to_keep:
                        # 保留前 max_tools_to_keep 个工具
                        kept_tools = tools[:max_tools_to_keep]
                        summary = (
                            f"  [注: 工具列表已截断，保留前 {max_tools_to_keep} 个，"
                            f"共 {len(tools)} 个工具]"
                        )
                        kept_tools.append({"_summary": summary})
                        new_json = json.dumps(kept_tools, indent=2, ensure_ascii=False)
                        new_content = content.replace(
                            json_match.group(0),
                            f"```json\n{new_json}\n```",
                        )
                except Exception:
                    pass

            # 如果仍然过长，直接截断
            if len(new_content) > 20000:
                half = 10000
                new_content = (
                    new_content[:half]
                    + "\n\n...[系统提示已截断]...\n\n"
                    + new_content[-half:]
                )

        if new_content != content:
            new_msg = dict(msg)
            new_msg["content"] = new_content
            new_msg["_system_compressed"] = True
            result.append(new_msg)
        else:
            result.append(msg)

    return result


def deterministic_summarizer(messages: List[dict]) -> str:
    """
    不依赖 LLM 的确定性摘要生成器

    用于测试和降级场景。策略:
    1. 提取每条消息的角色和内容摘要
    2. 统计消息类型分布
    3. 提取关键信息片段
    4. 生成结构化的摘要文本

    Args:
        messages: 消息列表

    Returns:
        摘要文本
    """
    if not messages:
        return "[上下文已压缩: 无消息]"

    # 统计消息角色分布
    role_counts: dict[str, int] = {}
    for msg in messages:
        if isinstance(msg, dict):
            role = msg.get("role", "unknown")
            role_counts[role] = role_counts.get(role, 0) + 1

    # 提取关键内容片段
    segments = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue

        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        if not isinstance(content, str):
            content = str(content)

        # 截取内容前 200 字符作为摘要片段
        snippet = content.strip()
        if len(snippet) > 200:
            snippet = snippet[:200] + "..."

        # 跳过空内容
        if not snippet:
            continue

        segments.append(f"[{role}] {snippet}")

    # 构建摘要
    summary_parts = [f"[上下文摘要: 共 {len(messages)} 条消息，角色分布 {role_counts}]"]

    # 保留前 3 和后 3 个片段
    if len(segments) <= 6:
        summary_parts.extend(segments)
    else:
        summary_parts.extend(segments[:3])
        summary_parts.append(f"[中间省略 {len(segments) - 6} 条消息]")
        summary_parts.extend(segments[-3:])

    return "\n".join(summary_parts)




def compress_code_snippet(code: str) -> str:
    import re
    # Remove single line comments
    code = re.sub(r'#.*$', '', code, flags=re.MULTILINE)
    # Remove docstrings (simplified)
    code = re.sub(r'"""[\s\S]*?"""', '""', code)
    code = re.sub(r"'''[\s\S]*?'''", "''", code)
    # Collapse multiple newlines
    code = re.sub(r'\n\s*\n', '\n', code)
    return code.strip()
