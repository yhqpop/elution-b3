"""Elution 上下文管理器 — 128K 窗口防溢出策略。

核心职责:
1. 动态跟踪当前对话的 token 用量
2. 当接近窗口上限时自动压缩/截断历史
3. 保证关键信息（系统提示、最近对话、用户画像）永不丢失
4. 绝不因上下文溢出终止任务

设计原则:
- 滑动窗口: 保留最近的 N 轮对话
- 优先级保留: 系统提示 > 用户画像 > 最近对话 > 早期对话
- 渐进压缩: 先丢弃早期对话，再压缩工具输出，最后截断
- 自动触发: 用户无需关心，系统自动维护
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

# =================================================================
# 1. 常量配置 — 本地模型 128K 窗口
# =================================================================

# 窗口硬限制
MAX_CONTEXT_TOKENS = 131_072  # 128K

# 安全水位线 — 超过此值触发压缩
COMPRESSION_TRIGGER_FRACTION = 0.75  # 75% 触发
# 压缩目标 — 压缩后回到此水位
COMPRESSION_TARGET_FRACTION = 0.55   # 55%

# 各部分预算分配 (占窗口百分比)
SYSTEM_PROMPT_FRACTION = 0.30   # 系统提示占30% (~39K tokens)
CONVERSATION_FRACTION = 0.50    # 对话历史占50% (~65K tokens)
RESERVED_FRACTION = 0.20        # 预留20% (~26K tokens)

# 最小保留轮数 — 压缩时至少保留最近 N 轮
MIN_RETAINED_TURNS = 10

# 字符到 token 的近似比率
CHARS_PER_TOKEN = 4


@dataclass
class Message:
    """单条消息的抽象表示。"""
    role: str           # "user" | "assistant" | "tool"
    content: str
    token_estimate: int = 0  # 0 = 需要计算

    def __post_init__(self):
        if self.token_estimate == 0:
            self.token_estimate = max(1, len(self.content) // CHARS_PER_TOKEN)


@dataclass
class ContextBudget:
    """上下文预算分配。"""
    total_tokens: int = MAX_CONTEXT_TOKENS
    system_max: int = 0
    conversation_max: int = 0
    reserved_max: int = 0
    compression_trigger: int = 0
    compression_target: int = 0

    def __post_init__(self):
        self.system_max = int(self.total_tokens * SYSTEM_PROMPT_FRACTION)
        self.conversation_max = int(self.total_tokens * CONVERSATION_FRACTION)
        self.reserved_max = int(self.total_tokens * RESERVED_FRACTION)
        self.compression_trigger = int(self.total_tokens * COMPRESSION_TRIGGER_FRACTION)
        self.compression_target = int(self.total_tokens * COMPRESSION_TARGET_FRACTION)


class ContextManager:
    """上下文管理器 — 自动维护 128K 窗口预算。

    使用方式:
        cm = ContextManager()
        cm.add_system("You are...")
        cm.add_turn(user_msg, assistant_msg)
        if cm.needs_compression():
            cm.compress()
    """

    def __init__(self, max_tokens: int = MAX_CONTEXT_TOKENS):
        self.budget = ContextBudget(max_tokens)
        self._system_messages: List[Message] = []
        self._conversation: List[Message] = []
        self._current_tokens = 0

    # ----------------------------------------------------------------
    # 公开接口
    # ----------------------------------------------------------------

    def add_system(self, content: str) -> None:
        """添加系统提示消息。"""
        msg = Message(role="system", content=content)
        self._system_messages.append(msg)
        self._update_count()

    def add_turn(self, user_content: str, assistant_content: str,
                 tool_outputs: Optional[List[str]] = None) -> None:
        """添加一轮完整对话（用户 + 助手 + 可选工具输出）。"""
        self._conversation.append(Message(role="user", content=user_content))
        self._conversation.append(Message(role="assistant", content=assistant_content))
        if tool_outputs:
            for output in tool_outputs:
                self._conversation.append(Message(role="tool", content=output))
        self._update_count()

    def add_message(self, role: str, content: str) -> None:
        """添加单条消息。"""
        self._conversation.append(Message(role=role, content=content))
        self._update_count()

    def needs_compression(self) -> bool:
        """是否超过压缩触发水位。"""
        return self._current_tokens >= self.budget.compression_trigger

    def current_usage(self) -> int:
        """当前 token 用量。"""
        return self._current_tokens

    def remaining_tokens(self) -> int:
        """剩余可用 token。"""
        return max(0, self.budget.total_tokens - self._current_tokens)

    def usage_percentage(self) -> float:
        """窗口使用率 (0.0 - 1.0)。"""
        if self.budget.total_tokens == 0:
            return 1.0
        return min(1.0, self._current_tokens / self.budget.total_tokens)

    def compress(self) -> dict:
        """执行压缩，返回压缩统计。

        压缩策略 (渐进式):
        1. 先丢弃最早的对话轮次 (保留 MIN_RETAINED_TURNS)
        2. 如果还不够，压缩工具输出为摘要
        3. 如果还不够，截断早期用户/助手消息

        绝不压缩: 系统提示、用户画像
        """
        stats = {"before": self._current_tokens, "removed_messages": 0, "truncated_chars": 0}

        # 策略1: 丢弃最早对话
        removable = len(self._conversation) - MIN_RETAINED_TURNS
        if removable > 0:
            # 按对移除 (user + assistant 为一对)
            pairs_to_remove = removable // 2
            removed = self._conversation[:pairs_to_remove]
            stats["removed_messages"] = len(removed)
            self._conversation = self._conversation[pairs_to_remove:]
            self._update_count()

        # 策略2: 如果还不够，截断剩余消息中的工具输出
        if self._current_tokens > self.budget.compression_target:
            self._compress_tool_outputs(stats)

        # 策略3: 极端情况 — 截断早期消息
        if self._current_tokens > self.budget.compression_target:
            self._truncate_early_messages(stats)

        stats["after"] = self._current_tokens
        stats["saved_tokens"] = stats["before"] - stats["after"]

        logger.info(
            "Context compressed: %d -> %d tokens (%d saved, %d%% of window)",
            stats["before"], stats["after"], stats["saved_tokens"],
            self.usage_percentage() * 100,
        )

        return stats

    def get_conversation_window(self) -> List[Message]:
        """获取当前对话窗口。"""
        return list(self._conversation)

    def get_all_messages(self) -> List[Message]:
        """获取所有消息（系统 + 对话）。"""
        return list(self._system_messages) + list(self._conversation)

    def clear_conversation(self) -> None:
        """清空对话历史（保留系统提示）。"""
        self._conversation.clear()
        self._update_count()

    # ----------------------------------------------------------------
    # 内部方法
    # ----------------------------------------------------------------

    def _update_count(self) -> None:
        """重新计算 token 总量。"""
        self._current_tokens = sum(m.token_estimate for m in self._system_messages)
        self._current_tokens += sum(m.token_estimate for m in self._conversation)

    def _compress_tool_outputs(self, stats: dict) -> None:
        """将工具输出压缩为简短摘要。"""
        for msg in self._conversation:
            if msg.role == "tool" and len(msg.content) > 500:
                old_len = len(msg.content)
                # 保留前200 + 后200 字符，中间放标记
                msg.content = (
                    msg.content[:200] +
                    f"\n...[truncated {old_len - 400} chars]...\n" +
                    msg.content[-200:]
                )
                msg.token_estimate = max(1, len(msg.content) // CHARS_PER_TOKEN)
                stats["truncated_chars"] += old_len - len(msg.content)
        self._update_count()

    def _truncate_early_messages(self, stats: dict) -> None:
        """截断早期消息，只保留最近 MIN_RETAINED_TURNS 的摘要。"""
        # 找到最早的消息对进行摘要压缩
        cutoff = max(0, len(self._conversation) - MIN_RETAINED_TURNS)
        for i in range(cutoff):
            msg = self._conversation[i]
            if len(msg.content) > 100:
                old_len = len(msg.content)
                summary = msg.content[:80] + f"... [{old_len} chars total]"
                msg.content = summary
                msg.token_estimate = max(1, len(msg.content) // CHARS_PER_TOKEN)
                stats["truncated_chars"] += old_len - len(msg.content)
        self._update_count()


# =================================================================
# 快捷函数
# =================================================================

def create_context_manager(max_tokens: int = MAX_CONTEXT_TOKENS) -> ContextManager:
    """创建上下文管理器实例。"""
    return ContextManager(max_tokens=max_tokens)


def estimate_tokens(text: str) -> int:
    """估算文本的 token 数量。"""
    return max(1, len(text) // CHARS_PER_TOKEN)


# =================================================================
# 演示 / 自测
# =================================================================

if __name__ == "__main__":
    cm = ContextManager()

    # 模拟系统提示 (~30K chars = ~7.5K tokens)
    cm.add_system("System prompt... " * 1500)
    print(f"系统提示后: {cm.current_usage()} tokens ({cm.usage_percentage():.1%})")

    # 模拟对话 (~50K chars/轮 = ~12.5K tokens/轮)
    for i in range(10):
        user = f"User message {i}: " + "x" * 5000
        assistant = f"Assistant reply {i}: " + "y" * 5000
        cm.add_turn(user, assistant)

    print(f"10轮对话后: {cm.current_usage()} tokens ({cm.usage_percentage():.1%})")
    print(f"需要压缩: {cm.needs_compression()}")

    if cm.needs_compression():
        stats = cm.compress()
        print(f"压缩结果: {stats}")
        print(f"压缩后: {cm.current_usage()} tokens ({cm.usage_percentage():.1%})")

    print(f"\n窗口状态: {cm.remaining_tokens()} tokens 剩余 ({cm.usage_percentage():.1%} 已用)")



    def optimize_context_window(self, max_tokens=4096, keep_system=True):
        """Dynamically adjust context to fit within token limits while preserving critical info."""
        est_fn = getattr(self, 'estimate_tokens', lambda c: sum(len(str(m)) for m in c) // 4)
        current_tokens = est_fn(self.context)
        if current_tokens <= max_tokens:
            return self.context
        
        if keep_system and self.context and self.context[0].get('role') == 'system':
            system_msg = self.context.pop(0)
            while est_fn(self.context) > max_tokens and len(self.context) > 1:
                self.context.pop(0)
            self.context.insert(0, system_msg)
        else:
            while est_fn(self.context) > max_tokens and len(self.context) > 1:
                self.context.pop(0)
        return self.context


def _prioritize_context_items(self, context_items: list, max_tokens: int) -> list:
    """Prioritize context items based on recency, importance, and relevance to current task."""
    if not context_items:
        return []
    
    # Score each item
    scored_items = []
    for item in context_items:
        score = 0.0
        
        # Recency bonus (more recent = higher priority)
        timestamp = item.get("timestamp", 0)
        max_timestamp = max((i.get("timestamp", 0) for i in context_items), default=0)
        if max_timestamp > 0:
            recency_score = timestamp / max_timestamp
            score += recency_score * 0.4
        
        # Importance bonus (from metadata)
        importance = item.get("importance", 0.5)
        score += importance * 0.3
        
        # Relevance bonus (keyword matching with current query if available)
        if hasattr(self, "current_query") and self.current_query:
            query_keywords = set(self.current_query.lower().split())
            item_text = item.get("content", "").lower()
            overlap = len(query_keywords.intersection(set(item_text.split())))
            if query_keywords:
                relevance_score = overlap / len(query_keywords)
                score += relevance_score * 0.3
        else:
            score += 0.15  # Default relevance
        
        scored_items.append((score, item))
    
    # Sort by score descending and trim to fit token budget
    scored_items.sort(key=lambda x: x[0], reverse=True)
    
    # Estimate tokens and trim
    total_tokens = 0
    selected_items = []
    for score, item in scored_items:
        item_tokens = self._estimate_tokens(item.get("content", ""))
        if total_tokens + item_tokens <= max_tokens:
            selected_items.append(item)
            total_tokens += item_tokens
        else:
            break
    
    return selected_items

def _semantic_pruning(self, context_chunks, max_tokens):
    """Remove semantically redundant chunks to save tokens"""
    if len(context_chunks) < 3:
        return context_chunks
    
    # Calculate semantic similarity matrix
    embeddings = self._embed_chunks(context_chunks)
    similarity_matrix = self._compute_similarity(embeddings)
    
    # Remove highly similar chunks (threshold: 0.9)
    keep_indices = set(range(len(context_chunks)))
    for i in range(len(context_chunks)):
        for j in range(i + 1, len(context_chunks)):
            if similarity_matrix[i][j] > 0.9:
                # Keep the more recent one
                if i > j:
                    keep_indices.discard(j)
                else:
                    keep_indices.discard(i)
    
    return [chunk for idx, chunk in enumerate(context_chunks) if idx in keep_indices]

def _adaptive_windowing(self, context, task_complexity):
    """Adjust context window based on task complexity"""
    base_window = self.config.get('context_window', 4096)
    
    if task_complexity == 'simple':
        window_size = int(base_window * 0.7)
    elif task_complexity == 'complex':
        window_size = int(base_window * 1.2)
    else:
        window_size = base_window
    
    return context[:window_size]

def _detect_context_reuse(self, current_context, history):
    """Detect and cache reusable context segments"""
    cache_key = self._hash_context(current_context)
    if cache_key in self._context_cache:
        return self._context_cache[cache_key]
    
    # Process and cache
    processed = self._process_context(current_context)
    self._context_cache[cache_key] = processed
    
    # Evict old entries if cache is full
    if len(self._context_cache) > self.config.get('cache_size', 100):
        oldest_key = next(iter(self._context_cache))
        del self._context_cache[oldest_key]
    
    return processed

import textwrap

def apply_context_optimization(messages, max_tokens=4096):
    """
    Optimizes the context window by implementing a sliding window strategy.
    1. Preserves System Prompt.
    2. Preserves the most recent interaction turns (User/Assistant/Tool).
    3. Truncates older tool outputs and debug logs to save space.
    """
    if not messages:
        return messages

    # Identify System Prompt
    system_prompt = messages[0] if messages[0].get('role') == 'system' else None
    history = messages[1:] if system_prompt else messages

    # Sliding Window: Keep last 10 turns or 50% of history, whichever is larger
    window_size = max(10, len(history) // 2)
    recent_history = history[-window_size:]

    optimized_history = []
    if system_prompt:
        optimized_history.append(system_prompt)
    
    # Add a summary marker if history was truncated
    if len(history) > window_size:
        optimized_history.append({
            "role": "system",
            "content": f"[Context Optimization: Omitted {len(history) - window_size} older messages to preserve context window capacity. Focusing on recent interactions.]"
        })

    optimized_history.extend(recent_history)
    return optimized_history


# Context Stabilization Module
class ContextStabilizer:
    """
    Ensures critical system instructions remain in context during compression.
    """
    _protected_patterns = [
        "system", "instruction", "constraint", "security", "role", "objective"
    ]

    @classmethod
    def is_protected(cls, text: str) -> bool:
        text_lower = text.lower()
        return any(pattern in text_lower for pattern in cls._protected_patterns)



# Context Priority System - Added for better context window management
from enum import IntEnum
from collections import OrderedDict


class ContextPriority(IntEnum):
    """Priority levels for context retention."""
    CRITICAL = 5      # System prompts, current task
    HIGH = 4          # Recent conversation, active code
    MEDIUM = 3        # Historical context, references
    LOW = 2           # Older messages, cached data
    DISPOSABLE = 1    # Temporary, can be dropped


class PriorityContextManager:
    """Manages context with priority-based retention for better window usage."""
    
    def __init__(self, max_tokens: int = 128000):
        self.max_tokens = max_tokens
        self.context_slots = {
            ContextPriority.CRITICAL: [],
            ContextPriority.HIGH: [],
            ContextPriority.MEDIUM: [],
            ContextPriority.LOW: [],
            ContextPriority.DISPOSABLE: [],
        }
        self.token_counts = {}  # slot_id -> token_count
        self.current_usage = 0
    
    def add_context(self, priority: ContextPriority, slot_id: str, content: str, token_count: int):
        """Add context with priority."""
        self.context_slots[priority].append({
            "id": slot_id,
            "content": content,
            "tokens": token_count
        })
        self.token_counts[slot_id] = token_count
        self.current_usage += token_count
        
        # Auto-compaction if over limit
        if self.current_usage > self.max_tokens:
            self._compact()
    
    def _compact(self):
        """Remove lowest priority context to fit within window."""
        # Try removing from lowest priority first
        for priority in [ContextPriority.DISPOSABLE, ContextPriority.LOW, ContextPriority.MEDIUM]:
            while self.context_slots[priority] and self.current_usage > self.max_tokens * 0.9:
                removed = self.context_slots[priority].pop(0)
                self.current_usage -= removed['tokens']
                if removed['id'] in self.token_counts:
                    del self.token_counts[removed['id']]
            
            if self.current_usage <= self.max_tokens * 0.9:
                break
    
    def get_context(self, min_priority: ContextPriority = ContextPriority.LOW) -> list:
        """Get all context at or above minimum priority."""
        result = []
        for priority in range(min_priority, ContextPriority.CRITICAL + 1):
            result.extend(self.context_slots[priority])
        return result
    
    def get_usage_stats(self) -> dict:
        """Get context usage statistics."""
        return {
            "current_tokens": self.current_usage,
            "max_tokens": self.max_tokens,
            "utilization": self.current_usage / self.max_tokens if self.max_tokens > 0 else 0,
            "slots_per_priority": {p.name: len(slots) for p, slots in self.context_slots.items()}
        }


class AdaptiveContextPruner:
    """Dynamically manages context window limits by prioritizing critical information."""
    def __init__(self, max_tokens=4096):
        self.max_tokens = max_tokens
        self.role_priority = {'system': 4, 'user': 3, 'assistant': 2, 'tool': 1}
        self._pruned_log = []

    def _estimate_tokens(self, text):
        # Rough estimation: 1 token ~= 4 chars
        return max(1, len(text) // 4)

    def _score_message(self, msg):
        role = msg.get('role', 'assistant')
        priority = self.role_priority.get(role, 0)
        # Content length penalty for very long low-priority messages
        content_len = len(msg.get('content', ''))
        return priority * 10 - (content_len // 1000)

    def prune(self, messages, current_tokens):
        if current_tokens <= self.max_tokens:
            return messages

        # Create scored list without mutating original
        scored = [(self._score_message(m), i, m) for i, m in enumerate(messages)]
        # Sort ascending: lowest score first for removal
        scored.sort(key=lambda x: x[0])

        remaining = messages.copy()
        while current_tokens > self.max_tokens and scored:
            _, idx, msg = scored.pop(0)
            token_reduction = self._estimate_tokens(msg.get('content', ''))
            current_tokens -= token_reduction
            self._pruned_log.append(msg)
            try:
                remaining.remove(msg)
            except ValueError:
                pass # Handle duplicates gracefully

        return remaining

    def get_pruned_stats(self):
        return {
            'pruned_count': len(self._pruned_log),
            'last_pruned_role': self._pruned_log[-1].get('role') if self._pruned_log else None
        }


# Relevance scoring for intelligent context retention
import re
from typing import List, Dict, Any

def _calculate_message_relevance(message: Dict[str, Any]) -> float:
    """
    Calculate relevance score for a message to determine retention priority.
    Higher score = more important, less likely to be evicted.
    
    Returns score from 0.0 to 1.0
    """
    relevance = 0.0
    role = message.get('role', '')
    content = message.get('content', '')
    
    # System prompts are critical
    if role == 'system':
        relevance += 0.9
    # User messages are high priority
    elif role == 'user':
        relevance += 0.7
        # Check for questions or commands
        if re.search(r'\?|please|can you|help|fix|improve', content, re.IGNORECASE):
            relevance += 0.15
    # Assistant messages are medium priority
    elif role == 'assistant':
        relevance += 0.4
        # Code blocks are valuable
        if '```' in content:
            relevance += 0.2
        # Tool calls are important
        if 'tool_call' in message or 'tool_use' in message:
            relevance += 0.2
    # Tool results are medium priority
    elif role == 'tool':
        relevance += 0.3
        # Error messages need to be kept for debugging
        if re.search(r'error|exception|fail|traceback', content, re.IGNORECASE):
            relevance += 0.2
    
    # Recent messages get a boost
    # This will be adjusted based on position in history
    return min(relevance, 1.0)

def _score_context_for_pruning(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Score all messages by relevance and return sorted list (lowest relevance first).
    This enables intelligent eviction of low-value context.
    """
    scored_messages = []
    for i, msg in enumerate(messages):
        relevance = _calculate_message_relevance(msg)
        # Add recency boost (newer messages are more relevant)
        recency_boost = 0.1 * (i / max(len(messages) - 1, 1))
        total_score = relevance + recency_boost
        scored_messages.append({
            'index': i,
            'message': msg,
            'score': total_score
        })
    
    # Sort by score ascending (lowest relevance first)
    scored_messages.sort(key=lambda x: x['score'])
    return scored_messages


# Add context optimization
# Insert in ContextManager class:

def compress_context(self, context, max_size=None):
    """Intelligent context compression with priority-based retention"""
    if max_size is None:
        max_size = self.max_context_size
    
    if len(context) <= max_size:
        return context
    
    # Priority-based compression
    priority_items = []
    low_priority_items = []
    
    for item in context:
        if self._is_high_priority(item):
            priority_items.append(item)
        else:
            low_priority_items.append(item)
    
    # Keep all high priority, trim low priority
    available_space = max_size - len(priority_items)
    if available_space <= 0:
        return priority_items[:max_size]
    
    # Keep most recent low priority items that fit
    keep_count = min(len(low_priority_items), available_space)
    kept_low_priority = low_priority_items[-keep_count:]
    
    return priority_items + kept_low_priority

def _is_high_priority(self, item):
    """Determine if context item is high priority"""
    # High priority: system prompts, recent interactions, evolution results
    priority_keywords = ['system', 'evolution', 'security', 'error', 'result']
    return any(keyword in str(item).lower() for keyword in priority_keywords)