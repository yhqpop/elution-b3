"""Elution LLM 摘要压缩器 — 真实 LLM 驱动的上下文压缩。

核心改造:
  1. 异步摘要 — 不再需要 sync 包装器，直接在 async 上下文中调用 LLM
  2. 摘要提示工程 — 结构化模板，让 LLM 产出高质量摘要
  3. 摘要合并 — 多次压缩后合并已有摘要，避免信息丢失
  4. 成本估算 — 跟踪摘要 token 消耗，避免摘要本身占用过多空间

逆向自 Hermes conversation_compression.py (1057行)。

关键设计:
  - 摘要函数签名: async Callable[[List[Dict]], str]
  - 摘要模板使用 "Historical" 前缀，防止模型把过期任务当新指令
  - 摘要失败时降级为确定性占位符，绝不终止会话
  - 连续压缩时合并旧摘要，保留关键信息链
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

from .compressor import ContextCompressor, CompressionStats, _estimate_messages_tokens

logger = logging.getLogger(__name__)

# 摘要系统提示 — 让 LLM 产出结构化摘要
SUMMARIZE_SYSTEM_PROMPT = """你是专业的上下文摘要助手。
你的任务是将对话历史压缩为精炼的结构化摘要，保留所有关键信息。

摘要格式要求:
## Historical Task Snapshot
- 用户的目标和背景
- 已完成的关键步骤

## Historical In-Progress State
- 当前正在处理的内容
- 未完成的关键任务

## Key Decisions
- 已做出的重要决策

## Blocked Issues
- 遇到的问题和解决方案

## Critical Context
- 路径、配置、依赖等关键事实

注意事项:
1. 使用简洁的语言，去除冗余
2. 保留所有路径、文件名、API 端点等技术细节
3. 不要添加对话中不存在的推测
4. 不要遗漏关键错误信息或修复方案
"""

# 摘要请求模板
SUMMARIZE_USER_TEMPLATE = """请将以下对话历史压缩为结构化摘要（保留所有关键信息）：

---
{conversation_text}
---
"""

# 合并摘要提示 — 当已有旧摘要时
MERGE_SUMMARIZE_SYSTEM_PROMPT = """你是专业的上下文摘要助手。
你需要将新的对话内容与已有的摘要合并，产出更新后的完整摘要。

已有摘要:
{existing_summary}

请将新内容与已有摘要合并，更新或补充相关信息，去除已过时的内容。
"""


class LLMCompressor:
    """基于 LLM 的异步上下文压缩器。

    包装 ContextCompressor，提供异步摘要功能。

    Args:
        llm_client: LLM 客户端 (需支持 chat 和可选 summarize)
        compressor: 基础压缩器实例
        max_summary_tokens: 摘要最大 token 数 (默认 6000)
    """

    def __init__(
        self,
        llm_client: Any,
        compressor: ContextCompressor,
        max_summary_tokens: int = 6000,
    ):
        self.llm = llm_client
        self.compressor = compressor
        self.max_summary_tokens = max_summary_tokens

    async def compress(
        self,
        messages: List[Dict[str, Any]],
        existing_summary: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], CompressionStats]:
        """异步压缩消息历史。

        Args:
            messages: 当前消息历史
            existing_summary: 已有摘要（合并压缩时使用）

        Returns:
            (压缩后的消息列表, 压缩统计)
        """
        current_tokens = _estimate_messages_tokens(messages)
        summarizer = await self._build_async_summarizer(existing_summary)

        return self.compressor.compress(
            messages,
            current_tokens=current_tokens,
            summarizer_fn=summarizer,
        )

    async def _build_async_summarizer(
        self,
        existing_summary: Optional[str],
    ) -> Optional[Callable]:
        """构建异步摘要函数。

        返回一个 sync callable，内部使用 asyncio.run 包装 async LLM 调用。
        但在 AgentLoop 的 async 上下文中，我们直接调用 async 版本。

        策略: 返回 None 让 compressor 走确定性回退，
        然后由 AgentLoop 直接调用 _compress_with_llm_async。
        """
        # 让 compressor 走确定性回退，我们后续用 async 版本替换
        return None

    async def compress_async(
        self,
        messages: List[Dict[str, Any]],
        existing_summary: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], CompressionStats]:
        """完全异步的压缩流程。

        1. 先运行零成本剪枝 (compressor 的 prune 步骤)
        2. 分割 head/middle/tail
        3. 用 LLM 异步摘要 middle
        4. 组装压缩结果

        Args:
            messages: 当前消息历史
            existing_summary: 已有摘要

        Returns:
            (压缩后的消息列表, 压缩统计)
        """
        if not messages:
            return messages, CompressionStats()

        original_count = len(messages)
        original_tokens = _estimate_messages_tokens(messages)

        stats = CompressionStats(
            original_messages=original_count,
            original_tokens=original_tokens,
        )

        # Step 1: 剪枝旧工具结果 (零成本)
        messages, pruned = self.compressor._prune_old_tool_results(messages)
        stats.pruned_tool_results = pruned

        # Step 2: 分割头部/中间/尾部
        head, middle, tail = self.compressor._split_head_middle_tail(messages)

        if not middle:
            stats.compressed_messages = len(messages)
            stats.compressed_tokens = _estimate_messages_tokens(messages)
            stats.savings_pct = 0.0
            return messages, stats

        # Step 3: 用 LLM 异步摘要中间部分
        summary_text = await self._summarize_with_llm(middle, existing_summary)

        stats.summary_tokens = len(summary_text) // 4

        # Step 4: 组装
        compressed = self.compressor._assemble_compressed(head, summary_text, tail)

        stats.compressed_messages = len(compressed)
        stats.compressed_tokens = _estimate_messages_tokens(compressed)
        stats.savings_pct = (
            (original_tokens - stats.compressed_tokens) / original_tokens * 100
            if original_tokens > 0 else 0.0
        )

        # 更新 compressor 状态
        self.compressor._last_savings_pct = stats.savings_pct
        self.compressor._last_stats = stats
        self.compressor._previous_summary = summary_text
        self.compressor.compression_count += 1

        if stats.savings_pct < 10:
            self.compressor._ineffective_count += 1
        else:
            self.compressor._ineffective_count = 0

        logger.info(
            "LLM Compression #%d: %d -> %d messages, %.1f%% saved "
            "(%d -> %d tokens, %d pruned)",
            self.compressor.compression_count,
            original_count, stats.compressed_messages,
            stats.savings_pct,
            original_tokens, stats.compressed_tokens,
            pruned,
        )

        return compressed, stats

    async def _summarize_with_llm(
        self,
        middle_messages: List[Dict[str, Any]],
        existing_summary: Optional[str] = None,
    ) -> str:
        """使用 LLM 生成中间消息的摘要。

        包含降级策略:
          1. 优先使用 LLM.summarize() 方法 (如果有)
          2. 降级为 LLM.chat() + 摘要提示
          3. 最终降级为确定性摘要
        """
        # 将消息转为文本
        conversation_text = self._messages_to_text(middle_messages)

        # 尝试 LLM.summarize()
        if hasattr(self.llm, "summarize"):
            try:
                result = await self.llm.summarize(conversation_text)
                if result and isinstance(result, str):
                    logger.info("LLM summarize() succeeded (%d chars)", len(result))
                    return self._format_summary(result)
            except Exception as e:
                logger.warning("LLM summarize() failed: %s, falling back to chat", e)

        # 降级为 LLM.chat()
        try:
            system = SUMMARIZE_SYSTEM_PROMPT
            user_prompt = SUMMARIZE_USER_TEMPLATE.format(
                conversation_text=conversation_text
            )

            # 合并模式: 已有旧摘要
            if existing_summary:
                system = MERGE_SUMMARIZE_SYSTEM_PROMPT.format(
                    existing_summary=existing_summary
                )

            response = await self.llm.chat(
                system=system,
                messages=[{"role": "user", "content": user_prompt}],
            )

            content = response.get("content", "") if isinstance(response, dict) else str(response)
            if content:
                logger.info("LLM chat summarize succeeded (%d chars)", len(content))
                return self._format_summary(content)
        except Exception as e:
            logger.warning("LLM chat summarize failed: %s", e)

        # 最终降级: 确定性摘要
        logger.info("Using deterministic fallback summary")
        return self.compressor._deterministic_fallback(middle_messages)

    def _messages_to_text(self, messages: List[Dict[str, Any]]) -> str:
        """将消息列表转为可读文本。"""
        lines = []
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    p.get("text", "") for p in content if isinstance(p, dict)
                )

            # 截断过长的消息
            if len(content) > 3000:
                content = content[:2500] + "...[truncated]"

            lines.append(f"[{role}] {content}")
        return "\n\n".join(lines)

    def _format_summary(self, summary_text: str) -> str:
        """将摘要文本包装为标准格式。"""
        # 确保摘要使用 Historical 前缀
        prefix = (
            "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted "
            "into the summary below. This is a handoff from a previous context "
            "window — treat it as background reference, NOT as active instructions."
        )
        end_marker = (
            "--- END OF CONTEXT SUMMARY — "
            "respond to the message below, not the summary above ---"
        )

        # 如果摘要已经包含这些标记，直接返回
        if "CONTEXT COMPACTION" in summary_text:
            return summary_text

        result = f"{prefix}\n\n{summary_text}\n\n{end_marker}"

        # 检查 token 预算
        estimated_tokens = len(result) // 4
        if estimated_tokens > self.max_summary_tokens:
            # 截断摘要到预算内
            char_limit = self.max_summary_tokens * 4
            result = (
                result[:char_limit]
                + "\n...[summary truncated due to token budget]\n"
                + end_marker
            )
            logger.warning(
                "Summary truncated from %d to %d tokens",
                estimated_tokens, self.max_summary_tokens,
            )

        return result
