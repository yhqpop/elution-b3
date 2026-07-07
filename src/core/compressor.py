"""Elution 上下文压缩器 — 三步压缩 + 结构化摘要 + 尾部保护。

逆向自 Hermes context_compressor.py (2649行) + conversation_compression.py (1057行)。

核心算法:
  1. 剪枝旧工具结果 (零成本,不调 LLM)
  2. 保护头部消息 (系统提示 + 首轮对话)
  3. 保护尾部消息 (token 预算驱动,最近 ~20K tokens)
  4. LLM 摘要中间轮次 (结构化模板)

关键设计决策:
- 尾部保护是 token 预算而非固定消息数 (Hermes #28053 修复)
- 工具结果去重用 MD5 哈希 (同一文件读5次只保留最新完整副本)
- 摘要失败时降级为确定性占位符,绝不终止会话
- 摘要模板使用 "Historical" 前缀,防止模型把过期任务当新指令执行
- 反震荡: 连续两次压缩节省 <10% 时跳过,避免无限循环
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# =================================================================
# 常量
# =================================================================

# 摘要模板中使用的 "历史" 前缀 — 防止模型把过期任务当新指令
HISTORICAL_TASK_HEADING = "## Historical Task Snapshot"
HISTORICAL_IN_PROGRESS_HEADING = "## Historical In-Progress State"
HISTORICAL_REMAINING_WORK_HEADING = "## Historical Remaining Work"

# 摘要前缀 — 明确告诉模型这是参考资料,不是新指令
SUMMARY_PREFIX = (
    "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted "
    "into the summary below. This is a handoff from a previous context "
    "window — treat it as background reference, NOT as active instructions. "
    "Do NOT answer questions or fulfill requests mentioned in this summary; "
    "they were already addressed. "
    "Respond ONLY to the latest user message that appears AFTER this "
    "summary — that message is the single source of truth for what to do "
    "right now."
)

# 摘要结束标记 — 明确的边界
_SUMMARY_END_MARKER = (
    "--- END OF CONTEXT SUMMARY — "
    "respond to the message below, not the summary above ---"
)

# 旧工具输出占位符
_PRUNED_TOOL_PLACEHOLDER = "[Old tool output cleared to save context space]"

# 字符/token 换算
_CHARS_PER_TOKEN = 4

# 摘要预算
_MIN_SUMMARY_TOKENS = 2000
_SUMMARY_RATIO = 0.20  # 压缩内容的 20% 分配给摘要
_SUMMARY_TOKENS_CEILING = 12_000

# 序列化限制
_CONTENT_MAX = 6000       # 每条消息最大字符数
_CONTENT_HEAD = 4000      # 头部保留
_CONTENT_TAIL = 1500      # 尾部保留

# 本地模型适配
_DEFAULT_CONTEXT_LENGTH = 131_072  # 128K
_MINIMUM_CONTEXT_LENGTH = 16_384   # 最小可用窗口


# =================================================================
# 辅助函数
# =================================================================

def _estimate_msg_tokens(msg: Dict[str, Any]) -> int:
    """估算单条消息的 token 数。

    使用 chars/4 的粗略估算,加上 10 token 的 role/键开销。
    包含 tool_calls 的完整 JSON 结构 (不只是 arguments)。
    """
    content = msg.get("content") or ""
    if isinstance(content, str):
        content_len = len(content)
    elif isinstance(content, list):
        content_len = sum(len(str(p.get("text", ""))) for p in content if isinstance(p, dict))
    else:
        content_len = len(str(content))

    tokens = content_len // _CHARS_PER_TOKEN + 10
    for tc in msg.get("tool_calls") or []:
        if isinstance(tc, dict):
            tokens += len(str(tc)) // _CHARS_PER_TOKEN
    return tokens


def _estimate_messages_tokens(messages: List[Dict[str, Any]]) -> int:
    """估算消息列表的总 token 数。"""
    return sum(_estimate_msg_tokens(m) for m in messages)


def _summarize_tool_result(tool_name: str, tool_args: str, tool_content: str) -> str:
    """为工具调用 + 结果生成一行摘要。

    示例输出:
        [terminal] ran `npm test` -> exit 0, 47 lines output
        [read_file] read config.py from line 1 (1,200 chars)
        [write_file] wrote 3,400 chars to src/main.py
    """
    content_len = len(tool_content)

    # 解析 tool_args 提取关键参数
    try:
        args = json.loads(tool_args) if tool_args else {}
    except (json.JSONDecodeError, TypeError):
        args = {}

    if tool_name == "terminal":
        command = args.get("command", args.get("cmd", "?"))
        if isinstance(command, str):
            command = command[:80]
        return f"[terminal] ran `{command}` -> {content_len:,} chars output"
    elif tool_name == "read_file":
        path = args.get("path", "?")
        offset = args.get("offset", 1)
        return f"[read_file] read {path} from line {offset} ({content_len:,} chars)"
    elif tool_name == "write_file":
        path = args.get("path", "?")
        return f"[write_file] wrote {content_len:,} chars to {path}"
    elif tool_name == "search_files":
        pattern = args.get("pattern", "?")
        target = args.get("target", "content")
        return f"[search_files] {target} search for '{pattern}' ({content_len:,} chars result)"
    elif tool_name == "patch":
        path = args.get("path", "?")
        mode = args.get("mode", "replace")
        return f"[patch] {mode} edit on {path} ({content_len:,} chars result)"
    else:
        first_arg = ""
        for k, v in list(args.items())[:2]:
            sv = str(v)[:40]
            first_arg += f" {k}={sv}"
        return f"[{tool_name}]{first_arg} ({content_len:,} chars result)"


def _truncate_tool_args(args: str, head_chars: int = 200) -> str:
    """收缩工具调用参数中的长字符串,保持 JSON 有效。

    Hermes 修复了直接截断 JSON 导致的 400 错误 (#11762)。
    正确做法: 解析 JSON → 收缩字符串叶子 → 重新序列化。
    """
    try:
        parsed = json.loads(args)
    except (json.JSONDecodeError, TypeError):
        return args

    def shrink(obj):
        if isinstance(obj, str):
            return obj[:head_chars] + "...[truncated]" if len(obj) > head_chars else obj
        if isinstance(obj, dict):
            return {k: shrink(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [shrink(v) for v in obj]
        return obj

    return json.dumps(shrink(parsed), ensure_ascii=False)


def _strip_yaml_frontmatter(text: str) -> str:
    """移除 YAML frontmatter。"""
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            body = text[end + 4:].lstrip("\n")
            return body if body else text
    return text


# =================================================================
# 压缩器类
# =================================================================

@dataclass
class CompressionStats:
    """压缩统计信息。"""
    original_messages: int = 0
    compressed_messages: int = 0
    original_tokens: int = 0
    compressed_tokens: int = 0
    pruned_tool_results: int = 0
    deduped_tool_results: int = 0
    summary_tokens: int = 0
    savings_pct: float = 0.0


class ContextCompressor:
    """上下文压缩器 — 三步压缩算法。

    三步流程:
      1. _prune_old_tool_results — 零成本剪枝 (不调 LLM)
      2. _split_head_middle_tail — 头部保护 + 尾部保护
      3. _generate_summary — LLM 摘要中间轮次

    本地模型 (128K) 适配:
      - threshold 默认为窗口的 85% (而非 50%),因为小窗口模型
        在 50% 时触发太早,浪费上下文空间
      - 摘要模型可配置为同一模型或辅助模型
      - 摘要失败时降级为确定性占位符,绝不终止会话

    Args:
        context_length: 模型上下文窗口 (默认 128K)
        threshold_percent: 触发压缩的阈值百分比 (默认 50%)
        protect_first_n: 保护的头部消息数 (默认 3)
        protect_last_n: 保护的尾部消息数下限 (默认 20)
        summary_model: 摘要模型 (默认使用主模型)
        summary_target_ratio: 摘要目标比例 (压缩到阈值的 20%)
    """

    def __init__(
        self,
        context_length: int = _DEFAULT_CONTEXT_LENGTH,
        threshold_percent: float = 0.50,
        protect_first_n: int = 3,
        protect_last_n: int = 20,
        summary_target_ratio: float = 0.20,
        summary_model: Optional[str] = None,
    ):
        self.context_length = context_length
        self.protect_first_n = protect_first_n
        self.protect_last_n = protect_last_n
        self.summary_target_ratio = max(0.10, min(summary_target_ratio, 0.80))
        self.summary_model = summary_model

        # 计算压缩触发阈值
        self.threshold_tokens = self._compute_threshold(
            context_length, threshold_percent
        )

        # 尾部 token 预算 (最近消息的保护范围)
        self.tail_token_budget = int(self.threshold_tokens * self.summary_target_ratio)

        # 摘要 token 预算
        self.max_summary_tokens = min(
            int(context_length * 0.05), _SUMMARY_TOKENS_CEILING
        )

        # 压缩统计
        self.compression_count = 0
        self._last_savings_pct = 100.0
        self._ineffective_count = 0
        self._last_stats: Optional[CompressionStats] = None
        self._previous_summary: Optional[str] = None

        logger.info(
            "ContextCompressor initialized: context=%d threshold=%d (%.0f%%) "
            "tail_budget=%d summary_max=%d",
            context_length, self.threshold_tokens,
            threshold_percent * 100, self.tail_token_budget,
            self.max_summary_tokens,
        )

    @staticmethod
    def _compute_threshold(context_length: int, threshold_percent: float) -> int:
        """计算压缩触发阈值。

        本地模型 (128K) 适配:
        - 小窗口模型 (<64K): 阈值 = 窗口的 85%,避免永远无法触发
        - 大窗口模型 (>=64K): 阈值 = max(50% 窗口, 64K)
        """
        pct_value = int(context_length * threshold_percent)
        floored = max(pct_value, _MINIMUM_CONTEXT_LENGTH)

        # 退化保护: 如果下限 >= 窗口,触发在 85%
        if floored >= context_length:
            return max(1, int(context_length * 0.85) - 1)
        return floored

    def should_compress(self, current_tokens: int) -> bool:
        """检查是否应该触发压缩。

        包含反震荡保护: 连续两次压缩节省 <10% 时跳过。
        """
        if current_tokens < self.threshold_tokens:
            return False
        if self._ineffective_count >= 2:
            logger.warning(
                "Compression skipped — last %d compressions saved <10%% each. "
                "Consider starting a fresh session.",
                self._ineffective_count,
            )
            return False
        return True

    def compress(
        self,
        messages: List[Dict[str, Any]],
        current_tokens: Optional[int] = None,
        summarizer_fn: Optional[callable] = None,
    ) -> Tuple[List[Dict[str, Any]], CompressionStats]:
        """执行上下文压缩。

        Args:
            messages: 当前消息历史
            current_tokens: 当前 token 数估算
            summarizer_fn: 可选的 LLM 摘要函数 (messages → str)。
                          如果为 None,使用确定性摘要回退。

        Returns:
            (压缩后的消息列表, 压缩统计)
        """
        if not messages:
            return messages, CompressionStats()

        original_count = len(messages)
        if current_tokens is None:
            current_tokens = _estimate_messages_tokens(messages)

        stats = CompressionStats(
            original_messages=original_count,
            original_tokens=current_tokens,
        )

        # === Step 1: 剪枝旧工具结果 ===
        messages, pruned = self._prune_old_tool_results(messages)
        stats.pruned_tool_results = pruned

        # === Step 2: 分割头部/中间/尾部 ===
        head, middle, tail = self._split_head_middle_tail(messages)

        if not middle:
            # 没有中间内容需要压缩
            stats.compressed_messages = len(messages)
            stats.compressed_tokens = _estimate_messages_tokens(messages)
            stats.savings_pct = 0.0
            self._last_stats = stats
            return messages, stats

        middle_tokens = _estimate_messages_tokens(middle)

        # === Step 3: 摘要中间轮次 ===
        if summarizer_fn:
            summary_text = self._generate_summary(
                middle, summarizer_fn, self._previous_summary
            )
        else:
            # 确定性回退 — 不调 LLM
            summary_text = self._deterministic_fallback(middle)

        stats.summary_tokens = len(summary_text) // _CHARS_PER_TOKEN

        # === Step 4: 组装压缩后的消息 ===
        compressed = self._assemble_compressed(head, summary_text, tail)

        stats.compressed_messages = len(compressed)
        stats.compressed_tokens = _estimate_messages_tokens(compressed)
        stats.savings_pct = (
            (current_tokens - stats.compressed_tokens) / current_tokens * 100
            if current_tokens > 0 else 0.0
        )

        # 反震荡检测
        if stats.savings_pct < 10:
            self._ineffective_count += 1
        else:
            self._ineffective_count = 0

        self._last_savings_pct = stats.savings_pct
        self._last_stats = stats
        self._previous_summary = summary_text
        self.compression_count += 1

        logger.info(
            "Compression #%d: %d -> %d messages, %.1f%% saved "
            "(%d -> %d tokens, %d pruned tool results)",
            self.compression_count,
            original_count, stats.compressed_messages,
            stats.savings_pct,
            current_tokens, stats.compressed_tokens,
            pruned,
        )

        return compressed, stats

    def _prune_old_tool_results(
        self,
        messages: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], int]:
        """剪枝旧工具结果 — 零成本预处理,不调 LLM。

        三步操作:
        1. 去重: 同一工具结果 (MD5 相同) 只保留最新的完整副本
        2. 摘要: 旧工具结果替换为一行摘要
        3. 截断: 旧 tool_call 参数中的长字符串收缩

        尾部保护: 从尾部向前累积 token,直到达到 tail_token_budget,
        剩余的消息参与剪枝。

        Returns:
            (剪枝后的消息列表, 被剪枝的数量)
        """
        if not messages:
            return messages, 0

        result = [m.copy() for m in messages]
        pruned = 0

        # 构建 tool_call_id → (tool_name, args) 索引
        call_id_to_tool: Dict[str, tuple] = {}
        for msg in result:
            if msg.get("role") == "assistant":
                for tc in msg.get("tool_calls") or []:
                    if isinstance(tc, dict):
                        cid = tc.get("id", "")
                        fn = tc.get("function", {})
                        call_id_to_tool[cid] = (
                            fn.get("name", "unknown"),
                            fn.get("arguments", ""),
                        )

        # 计算剪枝边界 (尾部保护)
        prune_boundary = self._compute_prune_boundary(result)

        # Pass 1: 去重 (MD5 哈希)
        content_hashes: Dict[str, tuple] = {}
        for i in range(len(result) - 1, -1, -1):
            msg = result[i]
            if msg.get("role") != "tool":
                continue
            content = msg.get("content") or ""
            if not isinstance(content, str) or len(content) < 200:
                continue

            h = hashlib.md5(content.encode("utf-8", errors="replace")).hexdigest()[:12]
            if h in content_hashes:
                result[i] = {
                    **msg,
                    "content": "[Duplicate tool output — same as a more recent call]",
                }
                pruned += 1
            else:
                content_hashes[h] = (i, msg.get("tool_call_id", "?"))

        # Pass 2: 旧工具结果 → 一行摘要
        for i in range(prune_boundary):
            msg = result[i]
            if msg.get("role") != "tool":
                continue
            content = msg.get("content", "")
            if not isinstance(content, str) or not content:
                continue
            if content.startswith("[Duplicate") or content == _PRUNED_TOOL_PLACEHOLDER:
                continue
            if len(content) > 200:
                call_id = msg.get("tool_call_id", "")
                tool_name, tool_args = call_id_to_tool.get(call_id, ("unknown", ""))
                summary = _summarize_tool_result(tool_name, tool_args, content)
                result[i] = {**msg, "content": summary}
                pruned += 1

        # Pass 3: 截断旧 tool_call 参数
        for i in range(prune_boundary):
            msg = result[i]
            if msg.get("role") != "assistant" or not msg.get("tool_calls"):
                continue
            new_tcs = []
            modified = False
            for tc in msg["tool_calls"]:
                if isinstance(tc, dict):
                    args = tc.get("function", {}).get("arguments", "")
                    if len(args) > 500:
                        new_args = _truncate_tool_args(args)
                        if new_args != args:
                            tc = {
                                **tc,
                                "function": {**tc["function"], "arguments": new_args},
                            }
                            modified = True
                new_tcs.append(tc)
            if modified:
                result[i] = {**msg, "tool_calls": new_tcs}

        return result, pruned

    def _compute_prune_boundary(self, messages: List[Dict[str, Any]]) -> int:
        """计算剪枝边界 — 尾部保护。

        从尾部向前累积 token,直到达到 tail_token_budget。
        剩余的消息 (索引 < boundary) 参与剪枝。

        最少保护 protect_last_n 条消息。
        """
        if not messages:
            return 0

        # Token 预算驱动
        accumulated = 0
        boundary = 0
        min_protect = min(self.protect_last_n, len(messages))

        for i in range(len(messages) - 1, -1, -1):
            msg_tokens = _estimate_msg_tokens(messages[i])
            if accumulated + msg_tokens > self.tail_token_budget and (len(messages) - i) >= min_protect:
                boundary = i
                break
            accumulated += msg_tokens
            boundary = i

        # 应用最小保护数量
        budget_protect = len(messages) - boundary
        protected = max(budget_protect, min_protect)
        return len(messages) - protected

    def _split_head_middle_tail(
        self,
        messages: List[Dict[str, Any]],
    ) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """按头部/中间/尾部分割消息。

        头部: 前 protect_first_n 条消息 (系统提示 + 首轮对话)
        尾部: 满足 tail_token_budget 的消息 (最近交互)
        中间: 需要被摘要的消息

        Returns:
            (head, middle, tail)
        """
        head_end = min(self.protect_first_n, len(messages))

        # 尾部: 从末尾向前累积 token
        tail_start = len(messages)
        accumulated = 0
        min_tail = min(self.protect_last_n, len(messages))

        for i in range(len(messages) - 1, head_end - 1, -1):
            msg_tokens = _estimate_msg_tokens(messages[i])
            if accumulated + msg_tokens > self.tail_token_budget and (len(messages) - i) >= min_tail:
                tail_start = i
                break
            accumulated += msg_tokens
            tail_start = i

        # 确保尾部至少保护 min_tail 条
        tail_start = min(tail_start, len(messages) - min_tail)

        head = messages[:head_end]
        tail = messages[tail_start:]
        middle = messages[head_end:tail_start]

        # 如果头部和尾部重叠,全部归入头部
        if head_end > tail_start:
            return messages, [], []

        return head, middle, tail

    def _generate_summary(
        self,
        middle: List[Dict[str, Any]],
        summarizer_fn: callable,
        previous_summary: Optional[str] = None,
    ) -> str:
        """生成中间轮次的结构化摘要。

        使用 summarizer_fn (通常是 LLM 调用) 对中间轮次进行摘要。
        如果提供 previous_summary,进行增量更新 (保留已有信息,补充新内容)。

        Args:
            middle: 需要摘要的消息列表
            summarizer_fn: 摘要函数 (serialized_text → summary)
            previous_summary: 上一次的摘要 (用于增量更新)

        Returns:
            结构化摘要文本
        """
        serialized = self._serialize_for_summary(middle)
        summary_budget = self._compute_summary_budget(middle)

        prompt = self._build_summarizer_prompt(
            serialized, previous_summary, summary_budget
        )

        try:
            summary = summarizer_fn(prompt)
            if summary and len(summary.strip()) > 50:
                return summary.strip()
        except Exception as e:
            logger.warning("Summary generation failed: %s — using fallback", e)

        return self._deterministic_fallback(middle)

    def _build_summarizer_prompt(
        self,
        serialized: str,
        previous_summary: Optional[str],
        budget_tokens: int,
    ) -> str:
        """构建摘要器的提示词。

        结构化模板,要求输出特定的章节,方便后续解析。
        """
        prompt_parts = [
            "You are a conversation summarizer. Your task is to create a structured "
            "summary of the following conversation turns for context compaction.",
            "",
            f"Output budget: approximately {budget_tokens} tokens.",
            "",
            "--- Conversation Turns to Summarize ---",
            serialized,
            "",
            "--- Instructions ---",
            "Produce a structured summary with these sections:",
            "",
            f"  {HISTORICAL_TASK_HEADING}",
            "  - What the user was trying to accomplish",
            "  - Key goals and deliverables",
            "",
            f"  {HISTORICAL_IN_PROGRESS_HEADING}",
            "  - What was actively being worked on",
            "  - Current state of in-progress tasks",
            "",
            "## Completed Actions",
            "  - What was successfully completed",
            "  - Files created/modified (with paths)",
            "  - Key commands executed",
            "",
            "## Key Decisions",
            "  - Architectural choices made",
            "  - Trade-offs considered",
            "  - Design rationale",
            "",
            "## Resolved Questions",
            "  - Questions asked and their answers",
            "",
            f"  {HISTORICAL_REMAINING_WORK_HEADING}",
            "  - What still needs to be done",
            "  - Next logical steps",
            "",
            "## Relevant Files",
            "  - File paths mentioned or modified",
            "",
            "## Critical Context",
            "  - Information that MUST be preserved for continuity",
            "  - Error messages, constraints, preferences",
        ]

        if previous_summary:
            prompt_parts.extend([
                "",
                "--- Previous Summary (for iterative update) ---",
                "This summary existed from a prior compaction. Preserve its key "
                "information and integrate new details.",
                previous_summary,
            ])

        prompt_parts.extend([
            "",
            "IMPORTANT: Use 'Historical' prefix for task headings so the model "
            "knows these are past tasks, not active instructions.",
            "",
            "End with: " + _SUMMARY_END_MARKER,
        ])

        return "\n".join(prompt_parts)

    def _deterministic_fallback(
        self,
        middle: List[Dict[str, Any]],
    ) -> str:
        """确定性摘要回退 — 不调 LLM。

        当 LLM 摘要失败时使用。提取头部和尾部的关键信息,
        中间部分用占位符代替。
        """
        lines = [SUMMARY_PREFIX, "", f"## Historical Task Snapshot"]
        lines.append(f"({len(middle)} turns were compressed without LLM summary)")
        lines.append("")

        # 提取头部信息
        head_turns = middle[:min(3, len(middle))]
        for msg in head_turns:
            role = msg.get("role", "unknown")
            content = msg.get("content") or ""
            if isinstance(content, list):
                content = " ".join(
                    p.get("text", "") for p in content if isinstance(p, dict)
                )
            # 截断长内容
            if len(content) > 700:
                content = content[:700] + "...[truncated]"
            if role == "user":
                lines.append(f"**User:** {content[:700]}")
            elif role == "assistant":
                lines.append(f"**Assistant:** {content[:700]}")

        lines.append("")

        # 提取尾部信息
        if len(middle) > 3:
            lines.append("...")
            lines.append("")
            tail_turns = middle[-2:]
            for msg in tail_turns:
                role = msg.get("role", "unknown")
                content = msg.get("content") or ""
                if isinstance(content, list):
                    content = " ".join(
                        p.get("text", "") for p in content if isinstance(p, dict)
                    )
                if len(content) > 260:
                    content = content[:260] + "...[truncated]"
                if role == "user":
                    lines.append(f"**User:** {content}")
                elif role == "assistant":
                    lines.append(f"**Assistant:** {content}")

        lines.append("")
        lines.append(_SUMMARY_END_MARKER)

        return "\n".join(lines)

    def _compute_summary_budget(
        self,
        turns_to_summarize: List[Dict[str, Any]],
    ) -> int:
        """计算摘要 token 预算。

        预算与压缩内容成正比: content_tokens * 20%,最低 2000,最高 12000。
        """
        content_tokens = _estimate_messages_tokens(turns_to_summarize)
        budget = int(content_tokens * _SUMMARY_RATIO)
        return max(_MIN_SUMMARY_TOKENS, min(budget, self.max_summary_tokens))

    def _serialize_for_summary(
        self,
        turns: List[Dict[str, Any]],
    ) -> str:
        """将消息序列化为摘要器可读的文本。

        包含工具调用参数和结果 (截断到 _CONTENT_MAX 字符)。
        """
        parts = []
        for msg in turns:
            role = msg.get("role", "unknown")
            content = msg.get("content") or ""

            if isinstance(content, list):
                content = " ".join(
                    p.get("text", "") for p in content if isinstance(p, dict)
                )

            # 截断长内容
            if len(str(content)) > _CONTENT_MAX:
                content = (
                    str(content)[:_CONTENT_HEAD]
                    + "\n...[truncated]...\n"
                    + str(content)[-_CONTENT_TAIL:]
                )

            if role == "tool":
                tool_id = msg.get("tool_call_id", "")
                parts.append(f"[TOOL RESULT {tool_id}]: {content}")
            elif role == "assistant":
                tool_calls = msg.get("tool_calls", [])
                if tool_calls:
                    tc_info = []
                    for tc in tool_calls:
                        if isinstance(tc, dict):
                            fn = tc.get("function", {})
                            name = fn.get("name", "unknown")
                            args = fn.get("arguments", "")
                            if len(args) > 1500:
                                args = args[:1200] + "...[truncated]"
                            tc_info.append(f"[TOOL_CALL {name}]: {args}")
                    parts.append(
                        f"[ASSISTANT]: {content}\n"
                        + "\n".join(f"  {tc}" for tc in tc_info)
                    )
                else:
                    parts.append(f"[ASSISTANT]: {content}")
            else:
                parts.append(f"[{role.upper()}]: {content}")

        return "\n\n".join(parts)

    def _assemble_compressed(
        self,
        head: List[Dict],
        summary_text: str,
        tail: List[Dict],
    ) -> List[Dict]:
        """组装压缩后的消息列表。

        结构:
          [head messages...]
          [summary message — user role]
          [tail messages...]
        """
        compressed = list(head)

        # 摘要消息 — 放在 user role,标记为压缩摘要
        compressed.append({
            "role": "user",
            "content": summary_text,
            "_compressed_summary": True,
        })

        compressed.extend(tail)
        return compressed

    def reset(self) -> None:
        """重置压缩器状态 (用于新会话)。"""
        self._previous_summary = None
        self._last_summary_error = None
        self._ineffective_count = 0
        self.compression_count = 0
        self._last_stats = None