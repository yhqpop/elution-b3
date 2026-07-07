"""执行预算控制器 — per-turn / per-session 执行资源限额。

逆向分析来源: Hermes tool_result_storage.py (budget enforcement),
              tool_guardrails.py (per-turn limits),
              config.yaml (execution 段)

核心设计模式:
1. 三级预算:
   - per_command: 单次命令最大执行时间/输出大小
   - per_turn: 单轮对话所有命令的聚合预算
   - per_session: 整个会话的总预算

2. 工具级差异化限额:
   - 不同工具使用不同的预算权重 (terminal=1, execute_code=2, web_search=0.5)
   - 权重用于公平分配

3. 预算耗尽策略:
   - soft: 警告但不阻止
   - hard: 阻止执行
   - auto: 首次警告, 再次硬阻止

4. 预算恢复:
   - turn 结束自动重置 turn 预算
   - session 结束重置所有预算
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


# ============================================================================
# 预算耗尽策略
# ============================================================================

class BudgetExhaustionPolicy(Enum):
    """预算耗尽时的处理策略。"""
    SOFT = "soft"  # 警告但不阻止
    HARD = "hard"  # 硬阻止
    AUTO = "auto"  # 首次警告, 再次硬阻止


# ============================================================================
# 预算状态
# ============================================================================

class BudgetStatus(Enum):
    """预算使用状态。"""
    OK = "ok"  # 正常
    WARNING = "warning"  # 接近上限 (>= 80%)
    EXHAUSTED = "exhausted"  # 已耗尽
    BLOCKED = "blocked"  # 被策略阻止


# ============================================================================
# 工具权重配置
# ============================================================================

# 默认工具权重: 资源消耗程度
DEFAULT_TOOL_WEIGHTS: Dict[str, float] = {
    "terminal": 1.0,
    "execute_code": 2.0,
    "write_file": 0.1,
    "read_file": 0.05,
    "patch": 0.1,
    "search_files": 0.2,
    "web_search": 0.5,
    "web_extract": 0.5,
    "browser_navigate": 1.0,
    "browser_click": 0.3,
    "browser_screenshot": 0.8,
    "send_message": 0.05,
    "memory": 0.05,
    "skill_manage": 0.1,
    "delegate_task": 3.0,
    "cronjob": 0.1,
    "process": 0.1,
}


# ============================================================================
# 预算配置
# ============================================================================

@dataclass
class PerCommandBudget:
    """单次命令/工具调用的预算限制。

    Attributes:
        max_duration_seconds: 最大执行时间 (秒), 0 = 不限制
        max_output_chars: 最大输出字符数, 0 = 不限制
        max_tool_calls: 单次最大工具调用数 (批量场景), 0 = 不限制
    """

    max_duration_seconds: float = 300.0
    max_output_chars: int = 100_000
    max_tool_calls: int = 0

    def check_duration(self, duration_seconds: float) -> BudgetStatus:
        """检查单次执行时间。"""
        if self.max_duration_seconds <= 0:
            return BudgetStatus.OK
        ratio = duration_seconds / self.max_duration_seconds
        if ratio >= 1.0:
            return BudgetStatus.EXHAUSTED
        if ratio >= 0.8:
            return BudgetStatus.WARNING
        return BudgetStatus.OK

    def check_output(self, output_chars: int) -> BudgetStatus:
        """检查单次输出大小。"""
        if self.max_output_chars <= 0:
            return BudgetStatus.OK
        ratio = output_chars / self.max_output_chars
        if ratio >= 1.0:
            return BudgetStatus.EXHAUSTED
        if ratio >= 0.8:
            return BudgetStatus.WARNING
        return BudgetStatus.OK


@dataclass
class PerTurnBudget:
    """单轮对话的聚合预算。

    Attributes:
        max_total_duration_seconds: 单轮总执行时间, 0 = 不限制
        max_total_output_chars: 单轮总输出字符数, 0 = 不限制
        max_tool_calls: 单轮最大工具调用次数, 0 = 不限制
        max_weighted_score: 单轮最大加权分数, 0 = 不限制
    """

    max_total_duration_seconds: float = 600.0
    max_total_output_chars: int = 500_000
    max_tool_calls: int = 20
    max_weighted_score: float = 30.0

    def reset(self) -> None:
        """重置为初始值 (在 turn 结束时调用)。"""
        # 数据已在 ExecutionBudgetTracker 中追踪, 这里只是标记
        pass


@dataclass
class PerSessionBudget:
    """整个会话的总预算。

    Attributes:
        max_total_duration_seconds: 会话总执行时间, 0 = 不限制
        max_total_output_chars: 会话总输出字符数, 0 = 不限制
        max_tool_calls: 会话最大工具调用次数, 0 = 不限制
    """

    max_total_duration_seconds: float = 0
    max_total_output_chars: int = 0
    max_tool_calls: int = 0


@dataclass
class ExecutionBudgetConfig:
    """执行预算完整配置。

    Attributes:
        per_command: 单次命令预算
        per_turn: 单轮预算
        per_session: 会话预算
        tool_weights: 工具权重映射
        exhaustion_policy: 预算耗尽策略
        warning_threshold: 警告阈值 (0-1), 默认 0.8
    """

    per_command: PerCommandBudget = field(default_factory=PerCommandBudget)
    per_turn: PerTurnBudget = field(default_factory=PerTurnBudget)
    per_session: PerSessionBudget = field(default_factory=PerSessionBudget)
    tool_weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_TOOL_WEIGHTS))
    exhaustion_policy: BudgetExhaustionPolicy = BudgetExhaustionPolicy.AUTO
    warning_threshold: float = 0.8


# ============================================================================
# 预算记录
# ============================================================================

@dataclass
class BudgetRecord:
    """单次执行的预算记录。

    Attributes:
        tool_name: 工具名称
        duration_seconds: 执行耗时
        output_chars: 输出字符数
        weighted_score: 加权分数
        timestamp: 时间戳
        status: 预算状态
        blocked: 是否被阻止
    """

    tool_name: str
    duration_seconds: float
    output_chars: int
    weighted_score: float
    timestamp: float
    status: BudgetStatus
    blocked: bool = False


# ============================================================================
# 预算决策
# ============================================================================

@dataclass
class BudgetDecision:
    """预算控制器返回的决策。

    Attributes:
        allowed: 是否允许执行
        status: 预算状态
        tool_name: 涉及的工具
        remaining_calls: 剩余调用次数 (per turn)
        remaining_duration: 剩余时间 (秒, per turn)
        warning_message: 警告消息 (如果有)
    """

    allowed: bool
    status: BudgetStatus
    tool_name: str
    remaining_calls: int
    remaining_duration: float
    warning_message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            "allowed": self.allowed,
            "status": self.status.value,
            "tool_name": self.tool_name,
            "remaining_calls": self.remaining_calls,
            "remaining_duration": self.remaining_duration,
            "warning_message": self.warning_message,
        }


# ============================================================================
# 预算追踪器
# ============================================================================

class ExecutionBudgetTracker:
    """执行预算追踪器。

    追踪 per-turn 和 per-session 预算使用情况,
    在每次工具调用前检查是否还有预算。

    Usage:
        config = ExecutionBudgetConfig()
        tracker = ExecutionBudgetTracker(config)

        # 检查是否可以执行
        decision = tracker.before_call("terminal")
        if decision.allowed:
            result = run_tool("terminal", command)
            tracker.after_call("terminal", result.duration, len(result.output))

        # Turn 结束
        tracker.end_turn()
    """

    def __init__(self, config: Optional[ExecutionBudgetConfig] = None):
        self.config = config or ExecutionBudgetConfig()
        self._reset_turn()
        self._session_records: List[BudgetRecord] = []
        self._session_total_duration: float = 0.0
        self._session_total_chars: int = 0
        self._session_call_count: int = 0
        self._warning_issued: bool = False  # AUTO 策略标记

    def _reset_turn(self) -> None:
        """重置单轮预算计数器。"""
        self._turn_total_duration: float = 0.0
        self._turn_total_chars: int = 0
        self._turn_call_count: int = 0
        self._turn_weighted_score: float = 0.0
        self._turn_records: List[BudgetRecord] = []

    def before_call(self, tool_name: str) -> BudgetDecision:
        """工具调用前预算检查。

        Args:
            tool_name: 工具名称

        Returns:
            BudgetDecision 决策结果
        """
        turn_budget = self.config.per_turn

        # 检查 per-turn 调用次数
        remaining_calls = 0
        if turn_budget.max_tool_calls > 0:
            remaining_calls = turn_budget.max_tool_calls - self._turn_call_count
            if remaining_calls <= 0:
                return self._make_decision(
                    tool_name, False, BudgetStatus.BLOCKED, 0, 0,
                    "单轮工具调用次数已达上限"
                )

        # 检查 per-turn 总时间
        remaining_duration = 0.0
        if turn_budget.max_total_duration_seconds > 0:
            remaining_duration = (
                turn_budget.max_total_duration_seconds - self._turn_total_duration
            )
            if remaining_duration <= 0:
                return self._make_decision(
                    tool_name, False, BudgetStatus.BLOCKED, 0, 0,
                    "单轮执行时间已达上限"
                )

        # 检查 per-session 预算
        if self._check_session_limits():
            return self._make_decision(
                tool_name, False, BudgetStatus.BLOCKED, 0, 0,
                "会话执行预算已耗尽"
            )

        # 预算状态评估
        status = self._assess_status()

        # 构建决策
        if status == BudgetStatus.EXHAUSTED:
            if self.config.exhaustion_policy == BudgetExhaustionPolicy.SOFT:
                return self._make_decision(
                    tool_name, True, status, remaining_calls, remaining_duration,
                    "单轮预算已耗尽, 但策略允许继续 (SOFT)"
                )
            elif self.config.exhaustion_policy == BudgetExhaustionPolicy.AUTO:
                if self._warning_issued:
                    return self._make_decision(
                        tool_name, False, BudgetStatus.BLOCKED, 0, 0,
                        "单轮预算已耗尽, 二次阻止 (AUTO)"
                    )
                self._warning_issued = True
                return self._make_decision(
                    tool_name, True, status, remaining_calls, remaining_duration,
                    "警告: 单轮预算已耗尽, 下次调用将被阻止 (AUTO)"
                )
            else:  # HARD
                return self._make_decision(
                    tool_name, False, BudgetStatus.BLOCKED, 0, 0,
                    "单轮预算已耗尽 (HARD)"
                )

        warning_msg = ""
        if status == BudgetStatus.WARNING:
            warning_msg = "单轮预算使用超过 80%, 接近上限"

        return self._make_decision(
            tool_name, True, status, remaining_calls, remaining_duration,
            warning_msg
        )

    def after_call(
        self,
        tool_name: str,
        duration_seconds: float,
        output_chars: int,
    ) -> BudgetRecord:
        """工具调用后记录预算消耗。

        Args:
            tool_name: 工具名称
            duration_seconds: 执行耗时 (秒)
            output_chars: 输出字符数

        Returns:
            BudgetRecord 本次记录
        """
        # 计算加权分数
        weight = self.config.tool_weights.get(tool_name, 1.0)
        weighted_score = weight

        # 单轮记录
        self._turn_total_duration += duration_seconds
        self._turn_total_chars += output_chars
        self._turn_call_count += 1
        self._turn_weighted_score += weighted_score

        # 会话记录
        self._session_total_duration += duration_seconds
        self._session_total_chars += output_chars
        self._session_call_count += 1

        # 检查 per-turn weighted score
        if self.config.per_turn.max_weighted_score > 0:
            if self._turn_weighted_score >= self.config.per_turn.max_weighted_score:
                status = BudgetStatus.EXHAUSTED
            elif self._turn_weighted_score / self.config.per_turn.max_weighted_score >= self.config.warning_threshold:
                status = BudgetStatus.WARNING
            else:
                status = BudgetStatus.OK
        else:
            status = self._assess_status()

        record = BudgetRecord(
            tool_name=tool_name,
            duration_seconds=duration_seconds,
            output_chars=output_chars,
            weighted_score=weighted_score,
            timestamp=time.monotonic(),
            status=status,
            blocked=False,
        )

        self._turn_records.append(record)
        self._session_records.append(record)

        return record

    def end_turn(self) -> Dict[str, Any]:
        """结束当前轮次, 返回本轮摘要, 重置计数器。

        Returns:
            本轮预算摘要字典
        """
        summary = {
            "total_duration_seconds": self._turn_total_duration,
            "total_output_chars": self._turn_total_chars,
            "total_calls": self._turn_call_count,
            "total_weighted_score": self._turn_weighted_score,
            "record_count": len(self._turn_records),
        }

        logger.info(
            "Turn 结束: %d 次调用, %.2fs, %d chars, weighted=%.1f",
            self._turn_call_count,
            self._turn_total_duration,
            self._turn_total_chars,
            self._turn_weighted_score,
        )

        self._reset_turn()
        self._warning_issued = False

        return summary

    def reset_session(self) -> None:
        """重置整个会话预算。"""
        self._session_records.clear()
        self._session_total_duration = 0.0
        self._session_total_chars = 0
        self._session_call_count = 0
        self._reset_turn()
        self._warning_issued = False

    def _check_session_limits(self) -> bool:
        """检查会话级预算是否耗尽。

        Returns:
            True 如果已达到会话限制
        """
        session = self.config.per_session

        if (
            session.max_total_duration_seconds > 0
            and self._session_total_duration >= session.max_total_duration_seconds
        ):
            return True

        if (
            session.max_total_output_chars > 0
            and self._session_total_chars >= session.max_total_output_chars
        ):
            return True

        if (
            session.max_tool_calls > 0
            and self._session_call_count >= session.max_tool_calls
        ):
            return True

        return False

    def _assess_status(self) -> BudgetStatus:
        """评估当前预算使用状态。

        Returns:
            当前状态
        """
        turn = self.config.per_turn
        threshold = self.config.warning_threshold

        # 检查调用次数
        if turn.max_tool_calls > 0:
            call_ratio = self._turn_call_count / turn.max_tool_calls
            if call_ratio >= 1.0:
                return BudgetStatus.EXHAUSTED
            if call_ratio >= threshold:
                return BudgetStatus.WARNING

        # 检查总时间
        if turn.max_total_duration_seconds > 0:
            duration_ratio = (
                self._turn_total_duration / turn.max_total_duration_seconds
            )
            if duration_ratio >= 1.0:
                return BudgetStatus.EXHAUSTED
            if duration_ratio >= threshold:
                return BudgetStatus.WARNING

        # 检查加权分数
        if turn.max_weighted_score > 0:
            score_ratio = self._turn_weighted_score / turn.max_weighted_score
            if score_ratio >= 1.0:
                return BudgetStatus.EXHAUSTED
            if score_ratio >= threshold:
                return BudgetStatus.WARNING

        return BudgetStatus.OK

    def _make_decision(
        self,
        tool_name: str,
        allowed: bool,
        status: BudgetStatus,
        remaining_calls: int,
        remaining_duration: float,
        warning_message: str = "",
    ) -> BudgetDecision:
        """构建预算决策。"""
        return BudgetDecision(
            allowed=allowed,
            status=status,
            tool_name=tool_name,
            remaining_calls=remaining_calls,
            remaining_duration=remaining_duration,
            warning_message=warning_message,
        )

    @property
    def turn_usage(self) -> Dict[str, Any]:
        """当前轮次使用摘要。"""
        turn = self.config.per_turn
        return {
            "calls": self._turn_call_count,
            "calls_limit": turn.max_tool_calls,
            "duration_seconds": self._turn_total_duration,
            "duration_limit": turn.max_total_duration_seconds,
            "output_chars": self._turn_total_chars,
            "output_limit": turn.max_total_output_chars,
            "weighted_score": self._turn_weighted_score,
            "weighted_limit": turn.max_weighted_score,
        }

    @property
    def session_usage(self) -> Dict[str, Any]:
        """当前会话使用摘要。"""
        session = self.config.per_session
        return {
            "calls": self._session_call_count,
            "calls_limit": session.max_tool_calls,
            "duration_seconds": self._session_total_duration,
            "duration_limit": session.max_total_duration_seconds,
            "output_chars": self._session_total_chars,
            "output_limit": session.max_total_output_chars,
        }

    @property
    def recent_records(self) -> List[BudgetRecord]:
        """当前轮次的预算记录列表。"""
        return list(self._turn_records)

    @property
    def all_records(self) -> List[BudgetRecord]:
        """整个会话的所有预算记录。"""
        return list(self._session_records)


# ============================================================================
# 便捷函数
# ============================================================================

def create_budget_tracker(
    turn_calls: int = 20,
    turn_duration: float = 600.0,
    turn_output: int = 500_000,
    session_calls: int = 0,
    policy: str = "auto",
) -> ExecutionBudgetTracker:
    """创建预算追踪器的便捷函数。

    Args:
        turn_calls: 单轮最大工具调用次数
        turn_duration: 单轮最大总执行时间 (秒)
        turn_output: 单轮最大总输出字符数
        session_calls: 会话最大调用次数 (0 = 不限制)
        policy: 耗尽策略 ("soft" / "hard" / "auto")

    Returns:
        配置好的 ExecutionBudgetTracker
    """
    config = ExecutionBudgetConfig(
        per_turn=PerTurnBudget(max_tool_calls=turn_calls),
        per_session=PerSessionBudget(max_tool_calls=session_calls),
        exhaustion_policy=BudgetExhaustionPolicy(policy),
    )
    return ExecutionBudgetTracker(config=config)
