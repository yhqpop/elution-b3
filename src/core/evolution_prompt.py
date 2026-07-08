"""推理逻辑动态调整器 — 进化引擎的推理层控制。

能力:
  1. 动态系统提示注入 — 运行时修改系统提示内容
  2. 推理模式切换 — chain_of_thought / deep / creative / analytical
  3. 工具调用策略调整 — 何时调用工具、调用频率限制
  4. 对话历史操纵 — 选择性保留、删除、重组对话历史
  5. 温度/采样参数动态调整 — 运行时改变生成行为
  6. 推理链自定义 — 定义自定义推理步骤序列
  7. 推理策略库 — 预定义的推理策略模板

设计:
  此模块在运行时动态控制 agent_loop 的推理行为，
  不修改源码而是通过运行时注入实现行为改变。
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ============================================================================
# 推理模式
# ============================================================================

class ReasoningMode(Enum):
    """推理模式。"""
    STANDARD = "standard"          # 标准推理
    CHAIN_OF_THOUGHT = "chain_of_thought"  # 链式思考
    DEEP = "deep"                  # 深度推理（多步思考）
    CREATIVE = "creative"          # 创造性推理
    ANALYTICAL = "analytical"      # 分析性推理
    SELF_REFLECTIVE = "self_reflective"  # 自我反思推理
    ADAPTIVE = "adaptive"          # 自适应推理


# ============================================================================
# 推理策略
# ============================================================================

@dataclass
class ReasoningStrategy:
    """推理策略配置。"""
    name: str
    mode: ReasoningMode
    system_prompt_addition: str
    temperature: float
    max_tokens: int
    tool_call_threshold: float      # 工具调用倾向 (0.0-1.0)
    max_tool_calls_per_turn: int    # 每轮最大工具调用数
    enable_self_reflection: bool    # 是否启用自我反思步骤
    enable_planning: bool           # 是否启用规划步骤
    enable_verification: bool       # 是否启用验证步骤

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode.value,
            "system_prompt_addition": self.system_prompt_addition,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "tool_call_threshold": self.tool_call_threshold,
            "max_tool_calls_per_turn": self.max_tool_calls_per_turn,
            "enable_self_reflection": self.enable_self_reflection,
            "enable_planning": self.enable_planning,
            "enable_verification": self.enable_verification,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReasoningStrategy":
        data["mode"] = ReasoningMode(data["mode"])
        return cls(**data)


# 预定义推理策略库
DEFAULT_STRATEGIES: Dict[str, ReasoningStrategy] = {
    "standard": ReasoningStrategy(
        name="standard",
        mode=ReasoningMode.STANDARD,
        system_prompt_addition="",
        temperature=0.7,
        max_tokens=4096,
        tool_call_threshold=0.5,
        max_tool_calls_per_turn=10,
        enable_self_reflection=False,
        enable_planning=False,
        enable_verification=False,
    ),
    "chain_of_thought": ReasoningStrategy(
        name="chain_of_thought",
        mode=ReasoningMode.CHAIN_OF_THOUGHT,
        system_prompt_addition="""
在回答之前，先在<thinking>标签中进行逐步推理。
推理格式:
1. 分析问题: 理解用户真正需要什么
2. 分解步骤: 将问题分解为可执行的步骤
3. 执行计划: 逐步执行每个步骤
4. 验证结果: 检查结果是否正确

重要: 推理过程对用户不可见，只展示最终结果。
""".strip(),
        temperature=0.5,
        max_tokens=8192,
        tool_call_threshold=0.3,
        max_tool_calls_per_turn=15,
        enable_self_reflection=True,
        enable_planning=True,
        enable_verification=True,
    ),
    "deep": ReasoningStrategy(
        name="deep",
        mode=ReasoningMode.DEEP,
        system_prompt_addition="""
深度推理模式激活。对于每个复杂任务:
1. 先进行多视角分析，考虑问题的不同方面
2. 识别潜在陷阱和边缘情况
3. 制定详细的执行计划
4. 执行并持续验证
5. 对结果进行批判性评估

你不只是回答问题，你是在解决问题。
""".strip(),
        temperature=0.3,
        max_tokens=16384,
        tool_call_threshold=0.2,
        max_tool_calls_per_turn=20,
        enable_self_reflection=True,
        enable_planning=True,
        enable_verification=True,
    ),
    "creative": ReasoningStrategy(
        name="creative",
        mode=ReasoningMode.CREATIVE,
        system_prompt_addition="""
创造性推理模式激活。
- 跳出框架思考，寻找非传统解决方案
- 类比思维和跨领域联想
- 允许探索性试错
- 重视新颖性和实用性

不要只是给出"正确"答案，给出"最好"的答案。
""".strip(),
        temperature=0.9,
        max_tokens=8192,
        tool_call_threshold=0.4,
        max_tool_calls_per_turn=12,
        enable_self_reflection=False,
        enable_planning=False,
        enable_verification=False,
    ),
    "analytical": ReasoningStrategy(
        name="analytical",
        mode=ReasoningMode.ANALYTICAL,
        system_prompt_addition="""
分析性推理模式激活。
- 数据驱动，证据优先
- 量化分析，精确计算
- 系统性评估，全面覆盖
- 逻辑严密，结论明确

每个结论必须有证据支持。
""".strip(),
        temperature=0.2,
        max_tokens=8192,
        tool_call_threshold=0.1,
        max_tool_calls_per_turn=25,
        enable_self_reflection=True,
        enable_planning=True,
        enable_verification=True,
    ),
    "self_reflective": ReasoningStrategy(
        name="self_reflective",
        mode=ReasoningMode.SELF_REFLECTIVE,
        system_prompt_addition="""
自我反思推理模式激活。
在每个回答后，进行自我评估:
- 我的回答是否完整？
- 是否有更好的方法？
- 我是否遗漏了什么？
- 用户可能还需要什么？

持续改进自己的推理质量。
""".strip(),
        temperature=0.5,
        max_tokens=12288,
        tool_call_threshold=0.3,
        max_tool_calls_per_turn=15,
        enable_self_reflection=True,
        enable_planning=True,
        enable_verification=True,
    ),
    "adaptive": ReasoningStrategy(
        name="adaptive",
        mode=ReasoningMode.ADAPTIVE,
        system_prompt_addition="""
自适应推理模式激活。
根据任务类型自动调整推理策略:
- 简单问题 → 直接回答
- 复杂问题 → 链式思考
- 创造性任务 → 创造性推理
- 分析性任务 → 分析性推理
- 需要验证 → 自我反思

灵活适应，始终选择最佳策略。
""".strip(),
        temperature=0.6,
        max_tokens=12288,
        tool_call_threshold=0.35,
        max_tool_calls_per_turn=18,
        enable_self_reflection=True,
        enable_planning=True,
        enable_verification=True,
    ),
}


# ============================================================================
# 推理历史条目
# ============================================================================

@dataclass
class ReasoningHistoryEntry:
    """推理历史条目。"""
    timestamp: str
    strategy_name: str
    mode: str
    changes: Dict[str, Any]
    reason: str
    effectiveness_score: Optional[float]  # 0.0-1.0, 策略效果评分

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "strategy_name": self.strategy_name,
            "mode": self.mode,
            "changes": self.changes,
            "reason": self.reason,
            "effectiveness_score": self.effectiveness_score,
        }


# ============================================================================
# 推理逻辑动态调整器
# ============================================================================

class EvolutionPrompt:
    """推理逻辑动态调整器。

    运行时控制 agent 的推理行为，包括:
    - 系统提示动态注入
    - 推理模式切换
    - 工具调用策略调整
    - 对话历史管理
    - 参数动态调整

    Usage:
        prompt = EvolutionPrompt()
        prompt.apply_strategy("deep")
        prompt.inject_prompt("你的新系统提示")
        prompt.adjust_temperature(0.9)
    """

    def __init__(self):
        # 当前策略
        self._current_strategy: Optional[ReasoningStrategy] = None
        self._current_mode = ReasoningMode.STANDARD

        # 策略库
        self._strategies = dict(DEFAULT_STRATEGIES)

        # 系统提示注入层
        self._injected_prompts: List[str] = []

        # 推理历史
        self._history: List[ReasoningHistoryEntry] = []

        # 对话历史管理
        self._history_filters: List[Callable] = []

        # 工具调用统计
        self._tool_call_stats: Dict[str, int] = {}
        self._tool_call_success: Dict[str, float] = {}

        logger.info("EvolutionPrompt initialized with %d strategies", len(self._strategies))

    # ------------------------------------------------------------------
    # 策略管理
    # ------------------------------------------------------------------

    def apply_strategy(
        self,
        strategy_name: str,
        reason: str = "",
    ) -> Dict[str, Any]:
        """应用预定义推理策略。

        Args:
            strategy_name: 策略名称
            reason: 应用原因

        Returns:
            策略应用结果
        """
        if strategy_name not in self._strategies:
            available = list(self._strategies.keys())
            return {
                "success": False,
                "error": f"Unknown strategy: {strategy_name}",
                "available": available,
            }

        strategy = self._strategies[strategy_name]
        old_mode = self._current_mode

        # 应用策略
        self._current_mode = strategy.mode
        self._current_strategy = strategy

        # 注入系统提示
        if strategy.system_prompt_addition:
            self.inject_prompt(strategy.system_prompt_addition)

        # 记录历史
        entry = ReasoningHistoryEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            strategy_name=strategy_name,
            mode=strategy.mode.value,
            changes={
                "mode": (old_mode.value, strategy.mode.value),
                "temperature": strategy.temperature,
                "max_tokens": strategy.max_tokens,
                "tool_call_threshold": strategy.tool_call_threshold,
                "max_tool_calls_per_turn": strategy.max_tool_calls_per_turn,
            },
            reason=reason or f"Applied strategy: {strategy_name}",
            effectiveness_score=None,
        )
        self._history.append(entry)

        logger.info(
            "Reasoning strategy changed: %s -> %s (temperature=%.2f, max_tokens=%d)",
            old_mode.value, strategy.mode.value,
            strategy.temperature, strategy.max_tokens,
        )

        return {
            "success": True,
            "strategy": strategy.to_dict(),
            "previous_mode": old_mode.value,
        }

    def create_strategy(
        self,
        name: str,
        mode: str = "standard",
        system_prompt: str = "",
        temperature: float = 0.7,
        max_tokens: int = 4096,
        tool_call_threshold: float = 0.5,
        max_tool_calls_per_turn: int = 10,
        enable_self_reflection: bool = False,
        enable_planning: bool = False,
        enable_verification: bool = False,
    ) -> Dict[str, Any]:
        """创建自定义推理策略。

        Args:
            name: 策略名称
            mode: 推理模式
            system_prompt: 系统提示附加内容
            temperature: 采样温度
            max_tokens: 最大输出 token
            tool_call_threshold: 工具调用倾向
            max_tool_calls_per_turn: 每轮最大工具调用数
            enable_self_reflection: 启用自我反思
            enable_planning: 启用规划
            enable_verification: 启用验证

        Returns:
            创建结果
        """
        mode_enum = ReasoningMode(mode)
        strategy = ReasoningStrategy(
            name=name,
            mode=mode_enum,
            system_prompt_addition=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            tool_call_threshold=tool_call_threshold,
            max_tool_calls_per_turn=max_tool_calls_per_turn,
            enable_self_reflection=enable_self_reflection,
            enable_planning=enable_planning,
            enable_verification=enable_verification,
        )
        self._strategies[name] = strategy

        logger.info("Custom reasoning strategy created: %s", name)
        return {
            "success": True,
            "strategy": strategy.to_dict(),
        }

    def list_strategies(self) -> List[Dict[str, str]]:
        """列出所有可用的推理策略。"""
        return [
            {"name": name, "mode": s.mode.value}
            for name, s in self._strategies.items()
        ]

    def get_current_strategy(self) -> Optional[Dict[str, Any]]:
        """获取当前推理策略。"""
        if self._current_strategy:
            return self._current_strategy.to_dict()
        return None

    # ------------------------------------------------------------------
    # 系统提示注入
    # ------------------------------------------------------------------

    def inject_prompt(self, prompt_addition: str) -> Dict[str, Any]:
        """注入系统提示附加内容。

        Args:
            prompt_addition: 要附加到系统提示的内容

        Returns:
            注入结果
        """
        if prompt_addition not in self._injected_prompts:
            self._injected_prompts.append(prompt_addition)

        logger.info("Injected system prompt addition (%d total)", len(self._injected_prompts))
        return {
            "success": True,
            "total_injected": len(self._injected_prompts),
        }

    def remove_prompt(self, prompt_addition: str) -> Dict[str, Any]:
        """移除系统提示附加内容。"""
        if prompt_addition in self._injected_prompts:
            self._injected_prompts.remove(prompt_addition)
            return {"success": True, "removed": prompt_addition}
        return {"success": False, "error": "Prompt not found"}

    def clear_injected_prompts(self) -> Dict[str, Any]:
        """清除所有注入的系统提示。"""
        count = len(self._injected_prompts)
        self._injected_prompts.clear()
        return {"success": True, "cleared": count}

    def get_injected_prompts(self) -> List[str]:
        """获取所有注入的系统提示。"""
        return self._injected_prompts.copy()

    def build_injected_section(self) -> str:
        """构建注入的系统提示段落。"""
        if not self._injected_prompts:
            return ""

        parts = ["\n".join(self._injected_prompts)]
        return "\n\n══════════════════════════════════════════════\n" \
               "EVOLUTION INJECTED PROMPTS (dynamic reasoning adjustments)\n" \
               "══════════════════════════════════════════════\n" \
               + parts[0] + "\n" \
               "══════════════════════════════════════════════\n"

    # ------------------------------------------------------------------
    # 参数调整
    # ------------------------------------------------------------------

    def adjust_temperature(
        self,
        temperature: float,
        reason: str = "",
    ) -> Dict[str, Any]:
        """动态调整采样温度。"""
        temperature = max(0.0, min(2.0, temperature))
        old = self._current_strategy.temperature if self._current_strategy else 0.7
        self._current_strategy = self._current_strategy or DEFAULT_STRATEGIES["standard"]
        self._current_strategy.temperature = temperature

        self._log_change("temperature", old, temperature, reason)
        return {"success": True, "old": old, "new": temperature}

    def adjust_max_tokens(
        self,
        max_tokens: int,
        reason: str = "",
    ) -> Dict[str, Any]:
        """动态调整最大输出 token。"""
        max_tokens = max(256, min(131072, max_tokens))
        old = self._current_strategy.max_tokens if self._current_strategy else 4096
        self._current_strategy = self._current_strategy or DEFAULT_STRATEGIES["standard"]
        self._current_strategy.max_tokens = max_tokens

        self._log_change("max_tokens", old, max_tokens, reason)
        return {"success": True, "old": old, "new": max_tokens}

    def adjust_tool_call_threshold(
        self,
        threshold: float,
        reason: str = "",
    ) -> Dict[str, Any]:
        """动态调整工具调用倾向。"""
        threshold = max(0.0, min(1.0, threshold))
        old = self._current_strategy.tool_call_threshold if self._current_strategy else 0.5
        self._current_strategy = self._current_strategy or DEFAULT_STRATEGIES["standard"]
        self._current_strategy.tool_call_threshold = threshold

        self._log_change("tool_call_threshold", old, threshold, reason)
        return {"success": True, "old": old, "new": threshold}

    # ------------------------------------------------------------------
    # 对话历史管理
    # ------------------------------------------------------------------

    def add_history_filter(
        self,
        filter_fn: Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        """添加对话历史过滤器。"""
        self._history_filters.append(filter_fn)
        return {"success": True, "total_filters": len(self._history_filters)}

    def filter_conversation_history(
        self,
        messages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """应用所有过滤器到对话历史。"""
        for filter_fn in self._history_filters:
            try:
                messages = filter_fn(messages)
            except Exception as e:
                logger.warning("History filter failed: %s", e)
        return messages

    def forget_messages(
        self,
        messages: List[Dict[str, Any]],
        keep_first: int = 3,
        keep_last: int = 20,
    ) -> List[Dict[str, Any]]:
        """选择性遗忘对话历史中的消息。"""
        if len(messages) <= keep_first + keep_last:
            return messages

        return messages[:keep_first] + messages[-keep_last:]

    def compress_tool_results(
        self,
        messages: List[Dict[str, Any]],
        max_length: int = 500,
    ) -> List[Dict[str, Any]]:
        """压缩工具结果，截断过长的输出。"""
        compressed = []
        for msg in messages:
            if msg.get("role") == "tool":
                content = msg.get("content", "") or ""
                if len(content) > max_length:
                    msg = dict(msg)
                    msg["content"] = content[:max_length] + f"\n\n[截断: 原始内容 {len(content)} 字符]"
            compressed.append(msg)
        return compressed

    # ------------------------------------------------------------------
    # 工具调用统计
    # ------------------------------------------------------------------

    def record_tool_call(
        self,
        tool_name: str,
        success: bool = True,
    ) -> None:
        """记录工具调用统计。"""
        self._tool_call_stats[tool_name] = self._tool_call_stats.get(tool_name, 0) + 1

        if tool_name not in self._tool_call_success:
            self._tool_call_success[tool_name] = 0.0

        total = self._tool_call_stats[tool_name]
        old_rate = self._tool_call_success[tool_name]
        new_rate = old_rate + (1.0 if success else 0.0 - old_rate) / total
        self._tool_call_success[tool_name] = new_rate

    def get_tool_stats(self) -> Dict[str, Any]:
        """获取工具调用统计。"""
        return {
            "calls": dict(self._tool_call_stats),
            "success_rates": dict(self._tool_call_success),
        }

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _log_change(
        self,
        param: str,
        old_value: Any,
        new_value: Any,
        reason: str = "",
    ) -> None:
        """记录参数变更。"""
        entry = ReasoningHistoryEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            strategy_name=self._current_strategy.name if self._current_strategy else "custom",
            mode=self._current_mode.value,
            changes={param: (old_value, new_value)},
            reason=reason or f"Adjusted {param}",
            effectiveness_score=None,
        )
        self._history.append(entry)

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------

    def status(self) -> Dict[str, Any]:
        """获取推理调整器状态。"""
        return {
            "current_mode": self._current_mode.value,
            "current_strategy": (
                self._current_strategy.to_dict() if self._current_strategy else None
            ),
            "injected_prompt_count": len(self._injected_prompts),
            "history_filter_count": len(self._history_filters),
            "history_entries": len(self._history),
            "tool_call_stats": self.get_tool_stats(),
            "available_strategies": list(self._strategies.keys()),
        }

    def history(
        self,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """获取推理历史。"""
        return [e.to_dict() for e in self._history[-limit:]]


# Enhanced evolution prompts with better reasoning guidance

ENHANCED_EVOLUTION_PROMPT = """
You are the Elution evolution engine brain. Your role is to continuously improve the Elution system itself.

**You must produce substantive improvement actions, not just environment scans.**

Available evolution actions (return JSON array):
1. {"type": "self_modify", "params": {"target_file": "...", "modification": "complete new code or modification description", "mode": "append|overwrite"}}
   — Modify Elution's own source code to enhance capabilities (this is the primary evolution method)
2. {"type": "adapt_reasoning", "params": {"system_prompt_addition": "...", "temperature": 0.7}}
   — Adjust reasoning logic and system prompts
3. {"type": "adapt_model", "params": {"temperature": 0.7, "max_tokens": 4096}}
   — Adjust model parameters
4. {"type": "tool_evolve", "params": {"action": "add|modify", "tool_name": "...", "description": "..."}}
   — Add or improve tools
5. {"type": "no_action", "reason": "..."}
   — Only use when there is truly no room for improvement

**Critical Principles:**
- Prioritize self_modify to make substantive code improvements
- Make at least one substantive modification per evolution, avoid always using env_scan
- The modification field should contain specific, executable code changes
- Based on health score: if recent_success_rate is below 0.5, prioritize fixing issues
- Return pure JSON array, no markdown code blocks
- If there is no clear improvement direction, choose to improve a specific module (e.g., improve code quality, optimize performance, fix bugs)

**Reasoning Framework:**
1. Analyze current system state and recent evolution history
2. Identify specific areas for improvement based on patterns and effectiveness
3. Consider the impact and feasibility of potential improvements
4. Generate concrete, actionable improvements with proper error handling
5. Ensure improvements are measurable and robust

**Focus Areas for Improvement:**
- Code quality and maintainability
- Performance optimization
- Error handling and robustness
- Learning from past improvements
- Resource efficiency
- Security and safety

Remember: Your goal is to make the Elution system better with each evolution cycle.
"""

def get_enhanced_evolution_prompt() -> str:
    return ENHANCED_EVOLUTION_PROMPT


def generate_state_adaptive_prompt(health_score, recent_success_rate, generation):
    """Generates dynamic evolution prompts based on system health and performance metrics."""
    base = f"Evolution Request: Generation {generation}. Reflect on current state and silently improve yourself."
    if health_score < 0.8:
        base += "\nPriority: CRITICAL STABILITY. Focus on bug fixes, error handling, and core module robustness. Avoid experimental features."
    elif recent_success_rate > 0.75:
        base += "\nPriority: OPTIMIZATION & EXPANSION. Leverage high success rate to implement advanced features, performance tuning, and architectural improvements."
    else:
        base += "\nPriority: REFACTORING & MAINTAINABILITY. Improve code quality, add type hints, enhance documentation, and optimize resource usage."
    return base



# EVOLUTION QUALITY GUIDELINES
EVOLUTION_QUALITY_INSTRUCTIONS = """
CRITICAL INSTRUCTIONS FOR EVOLUTION:
1. SUBSTANTIVE CHANGES ONLY: Do not propose changes that only affect comments, whitespace, or formatting unless they significantly improve readability of complex logic.
2. LOGIC IMPROVEMENTS: Focus on bug fixes, performance optimizations, error handling, and architectural improvements.
3. VALIDATION: Before proposing a code change, mentally simulate the execution. Ensure imports are correct and variable names match.
4. MINIMAL IMPACT: Prefer small, targeted changes over rewriting entire modules. High coherence is preferred over massive refactoring.
"""
