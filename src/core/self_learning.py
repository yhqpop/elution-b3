"""自学习与训练模块 — Elution 的持续进化引擎。

能力:
  1. 自我学习引擎 — 监控性能指标、识别改进点、生成训练任务、调整推理策略
  2. 策略优化器 — 维护推理策略集、A/B 测试、按任务类型选择最优策略、持久化数据
  3. 知识整合器 — 定期审查对话历史、提取洞察、整合重复知识、生成经验教训
  4. 训练调度器 — 在空闲时间调度训练任务、轻量训练、评估结果、动态调整优先级

设计:
  此模块是 Elution 自进化能力的基础，通过持续监控、分析和调整，
  使 agent 能够在运行中不断优化自身性能。所有组件都是线程安全的，
  支持长时间运行和增量学习。
"""

from __future__ import annotations

import json
import logging
import random
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ============================================================================
# 常量与路径
# ============================================================================

ELUTION_DIR = Path.home() / ".elution"
STRATEGIES_PATH = ELUTION_DIR / "strategies.json"
LEARNINGS_PATH = ELUTION_DIR / "learnings.json"
TRAINING_PATH = ELUTION_DIR / "training_state.json"

# 任务类型枚举
TASK_TYPE_CODING = "coding"
TASK_TYPE_ANALYSIS = "analysis"
TASK_TYPE_CREATIVE = "creative"
TASK_TYPE_QA = "qa"
TASK_TYPE_REVIEW = "review"
TASK_TYPE_PLANNING = "planning"
TASK_TYPE_OTHER = "other"

# 策略名称
STRATEGY_CHAIN_OF_THOUGHT = "chain_of_thought"
STRATEGY_BRIEF = "brief_reasoning"
STRATEGY_STEP_BY_STEP = "step_by_step"
STRATEGY_TOOL_HEAVY = "tool_heavy"
STRATEGY_DIRECT = "direct"

# ============================================================================
# 任务类型
# ============================================================================

class TaskType(Enum):
    """任务类型。"""
    CODING = "coding"
    ANALYSIS = "analysis"
    CREATIVE = "creative"
    QA = "qa"
    REVIEW = "review"
    PLANNING = "planning"
    OTHER = "other"

# ============================================================================
# 策略名称
# ============================================================================

class ReasoningStrategy(Enum):
    """推理策略。"""
    CHAIN_OF_THOUGHT = "chain_of_thought"     # 链式思考
    BRIEF = "brief_reasoning"                 # 简洁推理
    STEP_BY_STEP = "step_by_step"             # 逐步推理
    TOOL_HEAVY = "tool_heavy"                 # 工具驱动
    DIRECT = "direct"                         # 直接回答

# ============================================================================
# 性能指标数据结构
# ============================================================================

@dataclass
class PerformanceMetrics:
    """性能指标快照。"""
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    response_accuracy: float = 0.0              # 回答准确率 (0.0-1.0)
    tool_success_rate: float = 0.0             # 工具调用成功率 (0.0-1.0)
    user_satisfaction: float = 0.0             # 用户满意度 (0.0-1.0)
    task_type: str = ""
    strategy_used: str = ""
    response_time_ms: float = 0.0              # 响应时间 (ms)
    tokens_used: int = 0                       # 使用的 token 数
    is_success: bool = True                    # 任务是否成功

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "response_accuracy": self.response_accuracy,
            "tool_success_rate": self.tool_success_rate,
            "user_satisfaction": self.user_satisfaction,
            "task_type": self.task_type,
            "strategy_used": self.strategy_used,
            "response_time_ms": self.response_time_ms,
            "tokens_used": self.tokens_used,
            "is_success": self.is_success,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PerformanceMetrics":
        return cls(**data)

# ============================================================================
# 改进领域
# ============================================================================

@dataclass
class ImprovementArea:
    """需要改进的领域。"""
    area: str
    severity: float                           # 严重程度 (0.0-1.0)
    evidence: str                             # 支持证据
    suggested_action: str                     # 建议行动
    confidence: float = 0.5                   # 置信度 (0.0-1.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "area": self.area,
            "severity": self.severity,
            "evidence": self.evidence,
            "suggested_action": self.suggested_action,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ImprovementArea":
        return cls(**data)

# ============================================================================
# 训练任务
# ============================================================================

@dataclass
class TrainingTask:
    """训练任务。"""
    task_id: str
    skill: str
    prompt: str
    expected_outcome: str
    priority: int = 0                         # 优先级 (越高越优先)
    max_attempts: int = 3                     # 最大尝试次数
    status: str = "pending"                   # pending | running | completed | failed
    score: float = 0.0                        # 训练评分 (0.0-1.0)
    attempts: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "skill": self.skill,
            "prompt": self.prompt,
            "expected_outcome": self.expected_outcome,
            "priority": self.priority,
            "max_attempts": self.max_attempts,
            "status": self.status,
            "score": self.score,
            "attempts": self.attempts,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingTask":
        return cls(**data)

# ============================================================================
# 经验教训
# ============================================================================

@dataclass
class LessonLearned:
    """经验教训条目。"""
    lesson_id: str
    category: str
    content: str
    source: str                               # 来源 (e.g., "conversation", "training")
    timestamp: str
    relevance: float = 1.0                    # 相关性 (0.0-1.0)
    times_applied: int = 0                    # 应用次数

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lesson_id": self.lesson_id,
            "category": self.category,
            "content": self.content,
            "source": self.source,
            "timestamp": self.timestamp,
            "relevance": self.relevance,
            "times_applied": self.times_applied,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LessonLearned":
        return cls(**data)

# ============================================================================
# 策略表现记录
# ============================================================================

@dataclass
class StrategyRecord:
    """策略表现记录。"""
    strategy: str
    task_type: str
    success_count: int = 0
    fail_count: int = 0
    avg_accuracy: float = 0.0
    avg_time_ms: float = 0.0
    total_score: float = 0.0
    sample_count: int = 0
    last_updated: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def success_rate(self) -> float:
        """成功率。"""
        total = self.success_count + self.fail_count
        return self.success_count / total if total > 0 else 0.0

    @property
    def avg_score(self) -> float:
        """平均评分。"""
        return self.total_score / self.sample_count if self.sample_count > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy,
            "task_type": self.task_type,
            "success_count": self.success_count,
            "fail_count": self.fail_count,
            "avg_accuracy": self.avg_accuracy,
            "avg_time_ms": self.avg_time_ms,
            "total_score": self.total_score,
            "sample_count": self.sample_count,
            "success_rate": self.success_rate,
            "avg_score": self.avg_score,
            "last_updated": self.last_updated,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StrategyRecord":
        # 忽略计算字段
        data.pop("success_rate", None)
        data.pop("avg_score", None)
        return cls(**data)

# ============================================================================
# 空闲检测
# ============================================================================

class IdleDetector:
    """空闲检测器 — 判断 agent 当前是否处于空闲状态。"""

    def __init__(self, idle_threshold_seconds: float = 30.0):
        self._idle_threshold = idle_threshold_seconds
        self._last_activity_time: float = time.monotonic()
        self._lock = threading.Lock()

    def record_activity(self) -> None:
        """记录一次用户活动。"""
        with self._lock:
            self._last_activity_time = time.monotonic()

    @property
    def is_idle(self) -> bool:
        """当前是否空闲。"""
        with self._lock:
            elapsed = time.monotonic() - self._last_activity_time
            return elapsed >= self._idle_threshold

# ============================================================================
# 1. SelfLearningEngine — 自我学习引擎
# ============================================================================

class SelfLearningEngine:
    """自我学习引擎。

    监控 agent 性能指标，识别改进领域，生成针对性训练任务，
    并根据历史表现动态调整推理策略。

    线程安全: 所有公共方法均通过锁保护内部状态。

    Usage:
        engine = SelfLearningEngine(learning_rate=0.1)
        engine.record_metric(metrics)
        engine.record_feedback(task_type, strategy, accuracy, time_ms, success)
        improvements = engine.analyze()
        tasks = engine.generate_training_tasks(improvements)
        adjustment = engine.adjust_strategy(task_type)
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        history_size: int = 500,
        min_data_points: int = 10,
    ):
        """初始化自我学习引擎。

        Args:
            learning_rate: 学习率 (0.0-1.0)，控制行为调整的激进程度。
                          值越大调整越激进，越小越保守。
            history_size: 保留的性能历史最大长度。
            min_data_points: 进行统计分析所需的最小数据点数量。
        """
        self._learning_rate = max(0.0, min(1.0, learning_rate))
        self._history_size = history_size
        self._min_data_points = min_data_points

        # 性能历史
        self._metrics_history: List[PerformanceMetrics] = []

        # 策略表现统计 — key: (task_type, strategy)
        self._strategy_stats: Dict[Tuple[str, str], Dict[str, Any]] = defaultdict(
            lambda: {
                "accuracy_sum": 0.0,
                "time_sum": 0.0,
                "success": 0,
                "total": 0,
                "score_sum": 0.0,
            }
        )

        # 任务类型统计
        self._task_type_stats: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {
                "success": 0,
                "total": 0,
                "accuracy_sum": 0.0,
            }
        )

        # 当前推荐策略 — key: task_type
        self._recommended_strategies: Dict[str, str] = {}

        # 锁
        self._lock = threading.RLock()

        logger.info(
            "SelfLearningEngine initialized: learning_rate=%.3f, history_size=%d, min_data=%d",
            self._learning_rate, self._history_size, self._min_data_points,
        )

    # ------------------------------------------------------------------
    # 属性访问
    # ------------------------------------------------------------------

    @property
    def learning_rate(self) -> float:
        """学习率。"""
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, value: float) -> None:
        """设置学习率 (0.0-1.0)。"""
        with self._lock:
            self._learning_rate = max(0.0, min(1.0, float(value)))
            logger.info("Learning rate adjusted to %.3f", self._learning_rate)

    # ------------------------------------------------------------------
    # 记录指标
    # ------------------------------------------------------------------

    def record_metric(self, metrics: PerformanceMetrics) -> None:
        """记录一次性能指标快照。

        Args:
            metrics: 性能指标快照。
        """
        with self._lock:
            self._metrics_history.append(metrics)
            if len(self._metrics_history) > self._history_size:
                self._metrics_history.pop(0)

    def record_feedback(
        self,
        task_type: str,
        strategy: str,
        accuracy: float,
        time_ms: float,
        is_success: bool,
    ) -> None:
        """记录一次反馈 (策略执行效果)。

        Args:
            task_type: 任务类型。
            strategy: 使用的推理策略。
            accuracy: 回答准确率 (0.0-1.0)。
            time_ms: 响应时间 (ms)。
            is_success: 任务是否成功。
        """
        with self._lock:
            key = (task_type, strategy)
            stats = self._strategy_stats[key]
            stats["accuracy_sum"] += accuracy
            stats["time_sum"] += time_ms
            stats["total"] += 1
            if is_success:
                stats["success"] += 1
            stats["score_sum"] += accuracy

            # 更新任务类型统计
            t_stats = self._task_type_stats[task_type]
            t_stats["total"] += 1
            if is_success:
                t_stats["success"] += 1
            t_stats["accuracy_sum"] += accuracy

    # ------------------------------------------------------------------
    # 分析改进领域
    # ------------------------------------------------------------------

    def analyze(self) -> List[ImprovementArea]:
        """分析当前性能并识别需要改进的领域。

        Returns:
            按严重程度排序的改进领域列表。
        """
        with self._lock:
            improvements: List[ImprovementArea] = []

            if len(self._metrics_history) < self._min_data_points:
                return improvements

            # 1. 计算整体准确率趋势
            recent = self._metrics_history[-self._min_data_points:]
            avg_accuracy = sum(m.response_accuracy for m in recent) / len(recent)
            avg_satisfaction = sum(m.user_satisfaction for m in recent) / len(recent)
            avg_tool_rate = sum(m.tool_success_rate for m in recent) / len(recent)

            # 2. 按任务类型分析
            for task_type, stats in self._task_type_stats.items():
                if stats["total"] < 5:
                    continue
                type_success_rate = stats["success"] / stats["total"]
                type_avg_accuracy = stats["accuracy_sum"] / stats["total"]

                if type_success_rate < 0.7:
                    improvements.append(ImprovementArea(
                        area=f"{task_type} task success rate",
                        severity=min(1.0, 1.0 - type_success_rate),
                        evidence=f"Success rate: {type_success_rate:.2f} over {stats['total']} tasks",
                        suggested_action=f"Increase focus on {task_type} training tasks",
                        confidence=min(1.0, stats["total"] / 20.0),
                    ))

                if type_avg_accuracy < 0.6:
                    improvements.append(ImprovementArea(
                        area=f"{task_type} answer accuracy",
                        severity=min(1.0, 1.0 - type_avg_accuracy),
                        evidence=f"Avg accuracy: {type_avg_accuracy:.2f} for {task_type}",
                        suggested_action=f"Use more detailed reasoning for {task_type} tasks",
                        confidence=min(1.0, stats["total"] / 15.0),
                    ))

            # 3. 工具调用成功率
            if avg_tool_rate < 0.8:
                improvements.append(ImprovementArea(
                    area="tool call success rate",
                    severity=min(1.0, 1.0 - avg_tool_rate),
                    evidence=f"Avg tool success rate: {avg_tool_rate:.2f}",
                    suggested_action="Improve tool selection and argument validation",
                    confidence=0.8,
                ))

            # 4. 用户满意度
            if avg_satisfaction < 0.7:
                improvements.append(ImprovementArea(
                    area="user satisfaction",
                    severity=min(1.0, 1.0 - avg_satisfaction),
                    evidence=f"Avg satisfaction: {avg_satisfaction:.2f}",
                    suggested_action="Adjust response style and detail level",
                    confidence=0.7,
                ))

            # 5. 策略效率分析
            for key, stats in self._strategy_stats.items():
                task_type, strategy = key
                if stats["total"] < 5:
                    continue
                success_rate = stats["success"] / stats["total"]
                avg_time = stats["time_sum"] / stats["total"]

                # 如果策略表现差但耗时多，说明效率低
                if success_rate < 0.6 and avg_time > 5000:
                    improvements.append(ImprovementArea(
                        area=f"strategy efficiency: {strategy} for {task_type}",
                        severity=min(1.0, 1.0 - success_rate),
                        evidence=f"Success rate: {success_rate:.2f}, avg time: {avg_time:.0f}ms",
                        suggested_action=f"Consider switching strategy for {task_type} tasks",
                        confidence=min(1.0, stats["total"] / 10.0),
                    ))

            improvements.sort(key=lambda x: x.severity, reverse=True)
            return improvements

    # ------------------------------------------------------------------
    # 生成训练任务
    # ------------------------------------------------------------------

    def generate_training_tasks(
        self,
        improvements: Optional[List[ImprovementArea]] = None,
        max_tasks: int = 5,
    ) -> List[TrainingTask]:
        """根据分析结果生成针对性的训练任务。

        Args:
            improvements: 改进领域列表，为 None 时重新分析。
            max_tasks: 最大生成任务数。

        Returns:
            训练任务列表。
        """
        if improvements is None:
            improvements = self.analyze()

        tasks: List[TrainingTask] = []
        seen_skills: set = set()

        # 训练提示模板
        training_templates: Dict[str, Dict[str, str]] = {
            "coding": {
                "prompt": (
                    "Practice coding: Write a Python function that reverses a "
                    "doubly linked list in place with O(1) space complexity. "
                    "Include type hints, docstring, and a unit test."
                ),
                "expected": "Correct, well-documented code with proper edge case handling",
            },
            "code review": {
                "prompt": (
                    "Practice code review: Review the following Python snippet for "
                    "bugs, performance issues, and style violations: "
                    "def process(items): result = []; for i in range(len(items)): "
                    "result.append(items[i] * 2); return result"
                ),
                "expected": "Identify at least 3 issues (inefficiency, style, clarity)",
            },
            "analysis": {
                "prompt": (
                    "Practice analysis: Analyze the trade-offs between SQL and NoSQL "
                    "databases for a high-traffic e-commerce platform with complex "
                    "product relationships."
                ),
                "expected": "Structured analysis covering at least 5 dimensions",
            },
            "creative": {
                "prompt": (
                    "Practice creative writing: Design a novel authentication system "
                    "that combines behavioral biometrics with context awareness."
                ),
                "expected": "Innovative, technically sound, and practical design",
            },
            "qa": {
                "prompt": (
                    "Practice Q&A: Answer in detail — what is the CAP theorem, "
                    "and how do modern distributed systems handle the trade-offs?"
                ),
                "expected": "Accurate, comprehensive answer with real-world examples",
            },
            "review": {
                "prompt": (
                    "Practice review: Review the following API design for RESTful "
                    "conventions and identify improvements: "
                    "GET /users/1/posts/5/comments (nested resources)"
                ),
                "expected": "Constructive feedback with specific improvements",
            },
            "planning": {
                "prompt": (
                    "Practice planning: Create a deployment plan for a microservices "
                    "application with zero-downtime requirements and rollback capability."
                ),
                "expected": "Detailed, actionable plan with risk mitigation",
            },
        }

        for imp in improvements[:max_tasks]:
            skill = self._map_improvement_to_skill(imp.area)
            if skill in seen_skills:
                continue
            seen_skills.add(skill)

            # 优先使用匹配的技能模板
            template = training_templates.get(skill, training_templates.get("qa"))
            task = TrainingTask(
                task_id=f"train_{skill}_{int(time.time() * 1000) % 1000000}",
                skill=skill,
                prompt=f"[PRIORITY: {imp.severity:.0%}] {template['prompt']}\n\n"
                       f"Context: You need improvement in: {imp.evidence}",
                expected_outcome=template["expected"],
                priority=int(imp.severity * 10),
            )
            tasks.append(task)

        # 如果任务不足，补充通用训练
        while len(tasks) < max_tasks:
            skill = random.choice(list(training_templates.keys()))
            if skill not in seen_skills:
                seen_skills.add(skill)
                template = training_templates[skill]
                task = TrainingTask(
                    task_id=f"train_{skill}_{int(time.time() * 1000) % 1000000}",
                    skill=skill,
                    prompt=f"[MAINTENANCE] {template['prompt']}",
                    expected_outcome=template["expected"],
                    priority=1,
                )
                tasks.append(task)

        # 按优先级排序
        tasks.sort(key=lambda t: t.priority, reverse=True)
        return tasks

    def _map_improvement_to_skill(self, area: str) -> str:
        """将改进领域映射到技能关键词。"""
        area_lower = area.lower()
        if "coding" in area_lower:
            return "coding"
        if "review" in area_lower:
            return "code review"
        if "analysis" in area_lower:
            return "analysis"
        if "creative" in area_lower:
            return "creative"
        if "tool" in area_lower:
            return "coding"
        if "satisfaction" in area_lower:
            return "qa"
        if "planning" in area_lower:
            return "planning"
        return "qa"

    # ------------------------------------------------------------------
    # 策略调整
    # ------------------------------------------------------------------

    def adjust_strategy(
        self,
        task_type: str,
        current_strategy: Optional[str] = None,
    ) -> Dict[str, Any]:
        """根据历史表现调整推理策略。

        如果当前策略表现不佳且其他策略表现更好，则建议切换。
        调整幅度受 learning_rate 控制。

        Args:
            task_type: 任务类型。
            current_strategy: 当前使用的策略 (可选)。

        Returns:
            策略调整建议，包含推荐策略、置信度和理由。
        """
        with self._lock:
            key_prefix = task_type

            # 收集该任务类型的策略表现
            candidates: Dict[str, Dict[str, float]] = {}

            for (tt, strategy), stats in self._strategy_stats.items():
                if tt != task_type or stats["total"] < 3:
                    continue
                success_rate = stats["success"] / stats["total"]
                avg_time = stats["time_sum"] / stats["total"]
                # 综合评分: 准确率优先，时间作为次要因素
                composite_score = success_rate * 0.8 + max(0.0, 1.0 - avg_time / 30000) * 0.2
                candidates[strategy] = {
                    "success_rate": success_rate,
                    "avg_time_ms": avg_time,
                    "composite_score": composite_score,
                    "total": stats["total"],
                }

            if not candidates:
                return {
                    "recommendation": "insufficient_data",
                    "suggested_strategy": current_strategy or "standard",
                    "confidence": 0.0,
                    "reason": "Not enough data for this task type",
                }

            # 排序
            best_strategy = max(candidates, key=lambda s: candidates[s]["composite_score"])
            best_score = candidates[best_strategy]["composite_score"]

            # 如果当前策略不是最优，计算切换置信度
            if current_strategy and current_strategy != best_strategy:
                current_score = candidates.get(current_strategy, {}).get(
                    "composite_score", best_score
                )
                delta = best_score - current_score
                # 置信度受学习率和数据量影响
                confidence = min(1.0, delta * self._learning_rate * 5.0)

                if confidence > 0.3:
                    reason = (
                        f"Strategy '{best_strategy}' has better composite score "
                        f"({best_score:.3f}) than '{current_strategy}' ({current_score:.3f})"
                    )
                    return {
                        "recommendation": "switch",
                        "suggested_strategy": best_strategy,
                        "current_strategy": current_strategy,
                        "confidence": confidence,
                        "reason": reason,
                        "candidates": {
                            k: {"score": round(v["composite_score"], 4),
                                "success_rate": round(v["success_rate"], 4),
                                "avg_time_ms": round(v["avg_time_ms"], 1)}
                            for k, v in candidates.items()
                        },
                    }

            # 当前策略就是最优或数据不足
            return {
                "recommendation": "keep",
                "suggested_strategy": current_strategy or best_strategy,
                "confidence": best_score,
                "reason": f"Strategy '{best_strategy}' is currently optimal for {task_type}",
                "candidates": {
                    k: {"score": round(v["composite_score"], 4),
                        "success_rate": round(v["success_rate"], 4),
                        "avg_time_ms": round(v["avg_time_ms"], 1)}
                    for k, v in candidates.items()
                },
            }

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------

    def status(self) -> Dict[str, Any]:
        """获取引擎状态。"""
        with self._lock:
            if not self._metrics_history:
                return {
                    "learning_rate": self._learning_rate,
                    "history_size": len(self._metrics_history),
                    "strategy_stats": {},
                    "task_type_stats": {},
                }

            recent = self._metrics_history[-min(10, len(self._metrics_history)):]
            avg_accuracy = sum(m.response_accuracy for m in recent) / len(recent)
            avg_satisfaction = sum(m.user_satisfaction for m in recent) / len(recent)
            avg_tool_rate = sum(m.tool_success_rate for m in recent) / len(recent)

            return {
                "learning_rate": self._learning_rate,
                "history_size": len(self._metrics_history),
                "avg_accuracy": round(avg_accuracy, 4),
                "avg_satisfaction": round(avg_satisfaction, 4),
                "avg_tool_success_rate": round(avg_tool_rate, 4),
                "strategy_stats": {
                    f"{k[0]}_{k[1]}": {
                        "success_rate": round(v["success"] / v["total"], 4) if v["total"] > 0 else 0,
                        "total": v["total"],
                        "avg_time_ms": round(v["time_sum"] / v["total"], 1) if v["total"] > 0 else 0,
                    }
                    for k, v in self._strategy_stats.items()
                },
                "task_type_stats": {
                    k: {
                        "success_rate": round(v["success"] / v["total"], 4) if v["total"] > 0 else 0,
                        "total": v["total"],
                    }
                    for k, v in self._task_type_stats.items()
                },
            }

    def get_recent_metrics(
        self,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """获取最近的性能指标。"""
        with self._lock:
            return [m.to_dict() for m in self._metrics_history[-limit:]]

# ============================================================================
# 2. StrategyOptimizer — 策略优化器
# ============================================================================

class StrategyOptimizer:
    """策略优化器。

    维护一套推理策略，对每种策略进行 A/B 测试，按任务类型追踪最优策略，
    并将表现数据持久化到 ~/.elution/strategies.json。

    线程安全: 所有状态变更均通过锁保护。

    Usage:
        optimizer = StrategyOptimizer()
        best = optimizer.get_best_strategy("coding")
        optimizer.record_result("coding", "chain_of_thought", accuracy=0.95, time_ms=3200)
        optimizer.run_ab_test("analysis", strategies=["brief", "step_by_step"])
    """

    def __init__(
        self,
        persistence_path: Optional[str] = None,
    ):
        """初始化策略优化器。

        Args:
            persistence_path: 持久化文件路径，默认为 ~/.elution/strategies.json。
        """
        self._persistence_path = Path(persistence_path or STRATEGIES_PATH)

        # 策略表现记录 — key: (strategy, task_type)
        self._records: Dict[Tuple[str, str], StrategyRecord] = {}

        # A/B 测试队列 — key: task_type
        self._ab_tests: Dict[str, Dict[str, Any]] = {}

        # 锁
        self._lock = threading.RLock()

        # 初始化策略库
        self._init_strategies()

        # 加载持久化数据
        self._load_persistence()

        logger.info("StrategyOptimizer initialized with %d records", len(self._records))

    def _init_strategies(self) -> None:
        """初始化策略库。"""
        # 预定义策略
        strategies = {
            STRATEGY_CHAIN_OF_THOUGHT: {
                "description": "链式思考：先推理再回答，适合复杂任务",
                "temperature": 0.5,
                "max_tokens": 8192,
                "tool_threshold": 0.3,
                "self_reflection": True,
                "planning": True,
                "verification": True,
            },
            STRATEGY_BRIEF: {
                "description": "简洁推理：快速直接回答，适合简单任务",
                "temperature": 0.7,
                "max_tokens": 4096,
                "tool_threshold": 0.5,
                "self_reflection": False,
                "planning": False,
                "verification": False,
            },
            STRATEGY_STEP_BY_STEP: {
                "description": "逐步推理：按步骤分解并执行",
                "temperature": 0.4,
                "max_tokens": 12288,
                "tool_threshold": 0.35,
                "self_reflection": True,
                "planning": True,
                "verification": True,
            },
            STRATEGY_TOOL_HEAVY: {
                "description": "工具驱动：优先使用工具获取信息",
                "temperature": 0.3,
                "max_tokens": 8192,
                "tool_threshold": 0.9,
                "self_reflection": False,
                "planning": True,
                "verification": True,
            },
            STRATEGY_DIRECT: {
                "description": "直接回答：不经过推理，直接给出答案",
                "temperature": 0.7,
                "max_tokens": 2048,
                "tool_threshold": 0.1,
                "self_reflection": False,
                "planning": False,
                "verification": False,
            },
        }

        self._strategies = strategies
        # 为每种策略和任务类型组合创建记录
        for strategy in strategies:
            for task_type in TaskType:
                key = (strategy, task_type.value)
                if key not in self._records:
                    self._records[key] = StrategyRecord(
                        strategy=strategy,
                        task_type=task_type.value,
                    )

    # ------------------------------------------------------------------
    # 策略查询
    # ------------------------------------------------------------------

    def get_best_strategy(self, task_type: str) -> Optional[str]:
        """获取指定任务类型的最佳策略。

        Args:
            task_type: 任务类型。

        Returns:
            最佳策略名称，若没有足够数据则返回 None。
        """
        with self._lock:
            candidates = self._get_strategy_candidates(task_type)
            if not candidates:
                return None

            # 按综合评分排序
            best = max(
                candidates,
                key=lambda r: r.avg_score * 0.6 + r.success_rate * 0.4,
            )
            return best.strategy

    def get_strategy_config(self, strategy: str) -> Optional[Dict[str, Any]]:
        """获取策略配置。

        Args:
            strategy: 策略名称。

        Returns:
            策略配置字典，或 None。
        """
        return self._strategies.get(strategy)

    def list_strategies(self) -> List[Dict[str, Any]]:
        """列出所有策略及其描述。"""
        return [
            {"name": k, **v}
            for k, v in self._strategies.items()
        ]

    # ------------------------------------------------------------------
    # 记录结果
    # ------------------------------------------------------------------

    def record_result(
        self,
        task_type: str,
        strategy: str,
        accuracy: float,
        time_ms: float,
        is_success: bool = True,
    ) -> None:
        """记录一次策略执行结果。

        Args:
            task_type: 任务类型。
            strategy: 使用的策略。
            accuracy: 准确率 (0.0-1.0)。
            time_ms: 耗时 (ms)。
            is_success: 是否成功。
        """
        with self._lock:
            key = (strategy, task_type)
            if key not in self._records:
                self._records[key] = StrategyRecord(
                    strategy=strategy,
                    task_type=task_type,
                )

            record = self._records[key]
            record.sample_count += 1
            record.total_score += accuracy
            record.avg_time_ms = (
                (record.avg_time_ms * (record.sample_count - 1) + time_ms) / record.sample_count
            )
            record.avg_accuracy = (
                (record.avg_accuracy * (record.sample_count - 1) + accuracy) / record.sample_count
            )

            if is_success:
                record.success_count += 1
            else:
                record.fail_count += 1

            record.last_updated = datetime.now(timezone.utc).isoformat()

            # 检查 A/B 测试
            self._update_ab_test(task_type, strategy, accuracy, is_success)

    # ------------------------------------------------------------------
    # A/B 测试
    # ------------------------------------------------------------------

    def start_ab_test(
        self,
        task_type: str,
        strategies: List[str],
        min_samples: int = 5,
    ) -> Dict[str, Any]:
        """启动 A/B 测试。

        在指定的任务类型上交替使用不同策略，收集足够样本后进行对比。

        Args:
            task_type: 任务类型。
            strategies: 要测试的策略列表 (2-N 个)。
            min_samples: 每种策略的最小样本数。

        Returns:
            测试结果或测试状态。
        """
        if len(strategies) < 2:
            return {"success": False, "error": "At least 2 strategies required for A/B test"}

        with self._lock:
            # 重置该任务类型的策略记录
            for strategy in strategies:
                key = (strategy, task_type)
                if key in self._records:
                    self._records[key] = StrategyRecord(
                        strategy=strategy,
                        task_type=task_type,
                    )

            self._ab_tests[task_type] = {
                "strategies": strategies,
                "min_samples": min_samples,
                "current_index": 0,
                "status": "running",
                "started_at": datetime.now(timezone.utc).isoformat(),
            }

            logger.info("A/B test started for %s with strategies: %s", task_type, strategies)
            return {
                "success": True,
                "task_type": task_type,
                "strategies": strategies,
                "min_samples": min_samples,
                "status": "running",
            }

    def get_next_ab_strategy(self, task_type: str) -> Optional[str]:
        """获取 A/B 测试中的下一个策略。

        轮流返回待测试的策略，实现交替测试。

        Args:
            task_type: 任务类型。

        Returns:
            下一个要测试的策略，或 None。
        """
        with self._lock:
            test = self._ab_tests.get(task_type)
            if not test or test["status"] != "running":
                return None

            strategies = test["strategies"]
            idx = test["current_index"] % len(strategies)
            test["current_index"] += 1

            # 检查是否达到最小样本数
            for strategy in strategies:
                key = (strategy, task_type)
                record = self._records.get(key)
                if not record or record.sample_count < test["min_samples"]:
                    break
            else:
                # 所有策略都达到最小样本数，完成 A/B 测试
                result = self._evaluate_ab_test(task_type, strategies)
                test["status"] = "completed"
                test["result"] = result
                logger.info("A/B test completed for %s: %s", task_type, result)
                return result["best_strategy"]

            return strategies[idx]

    def _update_ab_test(
        self,
        task_type: str,
        strategy: str,
        accuracy: float,
        is_success: bool,
    ) -> None:
        """A/B 测试内部更新 (需在锁内调用)。"""
        test = self._ab_tests.get(task_type)
        if not test or test["status"] != "running":
            return

        # 检查是否所有策略都达到样本要求
        for s in test["strategies"]:
            key = (s, task_type)
            record = self._records.get(key)
            if not record or record.sample_count < test["min_samples"]:
                return

        # 全部达到要求，评估
        result = self._evaluate_ab_test(task_type, test["strategies"])
        test["status"] = "completed"
        test["result"] = result
        logger.info("A/B test completed for %s: %s", task_type, result)

    def _evaluate_ab_test(
        self,
        task_type: str,
        strategies: List[str],
    ) -> Dict[str, Any]:
        """评估 A/B 测试结果。

        Args:
            task_type: 任务类型。
            strategies: 参与测试的策略列表。

        Returns:
            评估结果。
        """
        results = []
        for strategy in strategies:
            key = (strategy, task_type)
            record = self._records.get(key)
            if not record:
                continue

            # 综合评分: 准确率 * 0.6 + 成功率 * 0.3 + 速度 * 0.1
            speed_score = max(0.0, 1.0 - record.avg_time_ms / 30000)
            composite = record.avg_accuracy * 0.6 + record.success_rate * 0.3 + speed_score * 0.1

            results.append({
                "strategy": strategy,
                "accuracy": round(record.avg_accuracy, 4),
                "success_rate": round(record.success_rate, 4),
                "avg_time_ms": round(record.avg_time_ms, 1),
                "composite_score": round(composite, 4),
                "samples": record.sample_count,
            })

        if not results:
            return {"best_strategy": "unknown", "results": []}

        best = max(results, key=lambda r: r["composite_score"])
        return {
            "best_strategy": best["strategy"],
            "results": results,
        }

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    def persist(self) -> Dict[str, Any]:
        """持久化策略表现数据。"""
        with self._lock:
            data = {
                "records": {
                    f"{k[0]}_{k[1]}": v.to_dict()
                    for k, v in self._records.items()
                },
                "ab_tests": {
                    k: {kk: vv for kk, vv in v.items() if kk != "status"}
                    for k, v in self._ab_tests.items()
                },
                "last_saved": datetime.now(timezone.utc).isoformat(),
            }

            self._persistence_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._persistence_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            logger.info("Strategy data persisted to %s", self._persistence_path)
            return {"success": True, "path": str(self._persistence_path)}

    def _load_persistence(self) -> None:
        """从文件加载持久化数据。"""
        if not self._persistence_path.exists():
            logger.info("No persistence file found at %s", self._persistence_path)
            return

        try:
            with open(self._persistence_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # 加载记录
            records_data = data.get("records", {})
            for key_str, record_data in records_data.items():
                if "_" in key_str:
                    parts = key_str.rsplit("_", 1)
                    if len(parts) == 2:
                        strategy, task_type = parts[0], parts[1]
                        key = (strategy, task_type)
                        self._records[key] = StrategyRecord.from_dict(record_data)

            logger.info(
                "Loaded %d strategy records from %s",
                len(records_data), self._persistence_path,
            )
        except Exception as e:
            logger.error("Failed to load strategy persistence: %s", e)

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _get_strategy_candidates(self, task_type: str) -> List[StrategyRecord]:
        """获取指定任务类型的所有策略候选人 (需在锁内调用)。"""
        return [
            r for r in self._records.values()
            if r.task_type == task_type and r.sample_count >= 3
        ]

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------

    def status(self) -> Dict[str, Any]:
        """获取优化器状态。"""
        with self._lock:
            return {
                "total_records": len(self._records),
                "ab_tests": {
                    k: {
                        "strategies": v["strategies"],
                        "status": v["status"],
                    }
                    for k, v in self._ab_tests.items()
                },
                "best_strategies": {
                    task_type: self.get_best_strategy(task_type)
                    for task_type in TaskType
                },
            }

# ============================================================================
# 3. KnowledgeConsolidator — 知识整合器
# ============================================================================

class KnowledgeConsolidator:
    """知识整合器。

    定期审查对话历史，提取关键洞察和模式，整合重复知识以避免重新学习，
    生成"经验教训"条目反馈到系统提示。支持按时间周期 (daily/weekly) 调度整合。

    线程安全: 所有状态变更均通过锁保护。

    Usage:
        consolidator = KnowledgeConsolidator(
            consolidation_interval=timedelta(hours=24)
        )
        consolidator.add_conversation(messages, metadata)
        lessons = consolidator.consolidate()
        prompt_section = consolidator.build_prompt_section()
    """

    def __init__(
        self,
        consolidation_interval: Optional[timedelta] = None,
        max_lessons: int = 100,
        min_lesson_relevance: float = 0.3,
    ):
        """初始化知识整合器。

        Args:
            consolidation_interval: 整合周期，默认为每天一次。
            max_lessons: 最大经验教训数量，超出时会清理低相关性条目。
            min_lesson_relevance: 最小相关性阈值，低于此值的教训会被清理。
        """
        self._consolidation_interval = consolidation_interval or timedelta(hours=24)
        self._max_lessons = max_lessons
        self._min_lesson_relevance = min_lesson_relevance

        # 对话历史 (仅保留关键信息)
        self._conversation_summary: List[Dict[str, Any]] = []

        # 知识条目 (key: normalized topic)
        self._knowledge_entries: Dict[str, Dict[str, Any]] = {}

        # 经验教训
        self._lessons: List[LessonLearned] = []

        # 整合时间
        self._last_consolidation: Optional[datetime] = None
        self._consolidation_count: int = 0

        # 锁
        self._lock = threading.RLock()

        logger.info(
            "KnowledgeConsolidator initialized: interval=%s, max_lessons=%d",
            self._consolidation_interval, max_lessons,
        )

    # ------------------------------------------------------------------
    # 对话管理
    # ------------------------------------------------------------------

    def add_conversation(
        self,
        messages: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """添加对话记录用于分析。

        Args:
            messages: 对话消息列表。
            metadata: 附加元数据 (e.g., 任务类型、使用的策略、满意度)。
        """
        with self._lock:
            summary = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "message_count": len(messages),
                "metadata": metadata or {},
                "topics": self._extract_topics(messages),
                "patterns": self._extract_patterns(messages),
            }
            self._conversation_summary.append(summary)

            # 保持历史大小合理
            if len(self._conversation_summary) > 500:
                self._conversation_summary = self._conversation_summary[-400:]

    def add_insight(self, topic: str, insight: str, source: str = "manual") -> None:
        """手动添加洞察。

        Args:
            topic: 主题 (e.g., "python_type_hints", "code_review_checklist")。
            insight: 洞察内容。
            source: 来源。
        """
        with self._lock:
            normalized = self._normalize_topic(topic)
            if normalized in self._knowledge_entries:
                entry = self._knowledge_entries[normalized]
                entry["count"] += 1
                entry["relevance"] = min(1.0, entry["relevance"] + 0.1)
                entry["last_seen"] = datetime.now(timezone.utc).isoformat()
                # 追加新洞察
                entry["insights"].append(insight)
            else:
                self._knowledge_entries[normalized] = {
                    "topic": normalized,
                    "original_topics": [topic],
                    "insights": [insight],
                    "count": 1,
                    "relevance": 0.5,
                    "first_seen": datetime.now(timezone.utc).isoformat(),
                    "last_seen": datetime.now(timezone.utc).isoformat(),
                    "source": source,
                }

    # ------------------------------------------------------------------
    # 整合
    # ------------------------------------------------------------------

    def consolidate(
        self,
        force: bool = False,
    ) -> List[LessonLearned]:
        """执行知识整合。

        如果距离上次整合时间超过设定间隔，或 force=True，则执行整合。
        整合包括:
        - 分析对话历史提取洞察
        - 整合重复知识
        - 生成经验教训
        - 清理低相关性条目

        Args:
            force: 是否强制执行整合。

        Returns:
            新生成的经验教训列表。
        """
        now = datetime.now(timezone.utc)

        if not force and self._last_consolidation:
            elapsed = now - self._last_consolidation
            if elapsed < self._consolidation_interval:
                return []

        with self._lock:
            new_lessons: List[LessonLearned] = []

            # 1. 从对话历史提取洞察
            insights = self._extract_insights_from_conversations()
            for topic, insight_content in insights.items():
                self.add_insight(topic, insight_content, "conversation")

            # 2. 整合重复知识 — 合并相关主题
            self._merge_related_topics()

            # 3. 为高频/高相关性主题生成经验教训
            for topic, entry in self._knowledge_entries.items():
                if entry["count"] >= 2 or entry["relevance"] >= 0.6:
                    lesson = self._create_lesson(topic, entry)
                    new_lessons.append(lesson)
                    self._lessons.append(lesson)

            # 4. 清理低相关性教训
            self._cleanup_lessons()

            # 5. 清理对话历史
            self._conversation_summary.clear()

            self._last_consolidation = now
            self._consolidation_count += 1

            logger.info(
                "Consolidation #%d completed: %d new lessons, %d total lessons, %d knowledge entries",
                self._consolidation_count,
                len(new_lessons),
                len(self._lessons),
                len(self._knowledge_entries),
            )

            return new_lessons

    def is_consolidation_due(self) -> bool:
        """检查是否到了整合时间。"""
        with self._lock:
            if not self._last_consolidation:
                return True
            elapsed = datetime.now(timezone.utc) - self._last_consolidation
            return elapsed >= self._consolidation_interval

    # ------------------------------------------------------------------
    # 提示构建
    # ------------------------------------------------------------------

    def build_prompt_section(self) -> str:
        """构建系统提示的经验教训段落。

        Returns:
            格式化的经验教训段落，可直接注入系统提示。
        """
        with self._lock:
            if not self._lessons:
                return ""

            # 按相关性排序
            sorted_lessons = sorted(self._lessons, key=lambda l: l.relevance, reverse=True)
            top_lessons = sorted_lessons[:20]

            lines = [
                "\n══════════════════════════════════════════════",
                "SELF-LEARNED LESSONS (consolidated knowledge)",
                "══════════════════════════════════════════════",
            ]

            for lesson in top_lessons:
                lines.append(f"- [{lesson.category}] {lesson.content}")

            lines.append("══════════════════════════════════════════════\n")
            return "\n".join(lines)

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _extract_topics(self, messages: List[Dict[str, Any]]) -> List[str]:
        """从对话消息中提取主题关键词。"""
        topics: set = set()
        for msg in messages:
            content = msg.get("content", "") or ""
            # 简单关键词提取
            keywords = [
                "python", "javascript", "typescript", "code", "review",
                "debug", "test", "deploy", "security", "performance",
                "algorithm", "database", "api", "design", "architecture",
                "planning", "creative", "analysis", "qa",
            ]
            for kw in keywords:
                if kw in content.lower():
                    topics.add(kw)
        return list(topics)

    def _extract_patterns(self, messages: List[Dict[str, Any]]) -> List[str]:
        """从对话消息中提取模式。"""
        patterns: List[str] = []
        tool_calls = sum(1 for m in messages if m.get("role") == "tool")
        if tool_calls > 3:
            patterns.append("tool_heavy_conversation")
        if any("error" in (m.get("content") or "").lower() for m in messages):
            patterns.append("error_encountered")
        if len(messages) > 15:
            patterns.append("long_conversation")
        return patterns

    def _extract_insights_from_conversations(self) -> Dict[str, str]:
        """从对话历史中提取洞察。"""
        insights: Dict[str, str] = {}
        topic_counts: Dict[str, int] = defaultdict(int)
        pattern_counts: Dict[str, int] = defaultdict(int)

        for summary in self._conversation_summary:
            for topic in summary.get("topics", []):
                topic_counts[topic] += 1
            for pattern in summary.get("patterns", []):
                pattern_counts[pattern] += 1

        # 高频主题 → 洞察
        for topic, count in topic_counts.items():
            if count >= 3:
                insights[f"topic_{topic}"] = (
                    f"Frequent topic: '{topic}' appeared in {count} conversations. "
                    f"Consider deepening knowledge in this area."
                )

        # 高频模式 → 洞察
        for pattern, count in pattern_counts.items():
            if count >= 2:
                insights[f"pattern_{pattern}"] = (
                    f"Pattern detected: '{pattern}' appeared in {count} conversations. "
                    f"Review if this pattern can be improved."
                )

        return insights

    def _merge_related_topics(self) -> None:
        """合并相关主题条目。"""
        entries = list(self._knowledge_entries.items())
        merged: Dict[str, bool] = {}

        for i, (topic1, entry1) in enumerate(entries):
            if topic1 in merged:
                continue
            for j, (topic2, entry2) in enumerate(entries):
                if i == j or topic2 in merged:
                    continue
                # 如果主题相关 (简单: 有共同子串)
                if self._topics_related(topic1, topic2):
                    # 将 entry2 合并到 entry1
                    entry1["insights"].extend(entry2["insights"])
                    entry1["count"] += entry2["count"]
                    entry1["relevance"] = max(entry1["relevance"], entry2["relevance"])
                    entry1["original_topics"].append(topic2)
                    entry1["last_seen"] = max(entry1["last_seen"], entry2.get("last_seen", ""))
                    merged[topic2] = True

        # 移除合并掉的条目
        for topic in merged:
            del self._knowledge_entries[topic]

    def _topics_related(self, topic1: str, topic2: str) -> bool:
        """判断两个主题是否相关。"""
        # 简单相关判断: 共享子串 >= 4
        common = set(topic1.split("_")) & set(topic2.split("_"))
        return len(common) > 0

    def _create_lesson(self, topic: str, entry: Dict[str, Any]) -> LessonLearned:
        """为知识条目创建经验教训。"""
        category = self._classify_topic(topic)
        content = (
            f"[{topic}] Based on {entry['count']} observations: "
            f"{entry['insights'][0] if entry['insights'] else 'Topic consistently relevant'}"
        )
        return LessonLearned(
            lesson_id=f"lesson_{topic}_{int(time.time() * 1000) % 1000000}",
            category=category,
            content=content,
            source=entry.get("source", "consolidation"),
            timestamp=datetime.now(timezone.utc).isoformat(),
            relevance=entry["relevance"],
        )

    def _classify_topic(self, topic: str) -> str:
        """对主题进行分类。"""
        topic_lower = topic.lower()
        if any(kw in topic_lower for kw in ["code", "python", "javascript", "debug"]):
            return "coding"
        if any(kw in topic_lower for kw in ["review", "test", "security"]):
            return "quality"
        if any(kw in topic_lower for kw in ["plan", "design", "arch"]):
            return "design"
        if any(kw in topic_lower for kw in ["pattern", "topic"]):
            return "insight"
        return "general"

    def _cleanup_lessons(self) -> None:
        """清理低相关性和过期教训。"""
        if len(self._lessons) <= self._max_lessons:
            return

        # 按相关性排序，移除低相关性
        self._lessons.sort(key=lambda l: l.relevance, reverse=True)
        self._lessons = [
            l for l in self._lessons
            if l.relevance >= self._min_lesson_relevance
        ][:self._max_lessons]

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------

    def status(self) -> Dict[str, Any]:
        """获取整合器状态。"""
        with self._lock:
            return {
                "consolidation_interval": str(self._consolidation_interval),
                "last_consolidation": self._last_consolidation.isoformat() if self._last_consolidation else None,
                "consolidation_count": self._consolidation_count,
                "conversation_summary_count": len(self._conversation_summary),
                "knowledge_entry_count": len(self._knowledge_entries),
                "lesson_count": len(self._lessons),
                "is_consolidation_due": self.is_consolidation_due(),
            }

    def get_lessons(
        self,
        category: Optional[str] = None,
        max_count: int = 50,
    ) -> List[Dict[str, Any]]:
        """获取经验教训。

        Args:
            category: 按类别过滤 (可选)。
            max_count: 最大返回数量。

        Returns:
            经验教训列表。
        """
        with self._lock:
            lessons = self._lessons
            if category:
                lessons = [l for l in lessons if l.category == category]
            return [l.to_dict() for l in lessons[:max_count]]

# ============================================================================
# 4. TrainingScheduler — 训练调度器
# ============================================================================

class TrainingScheduler:
    """训练调度器。

    在空闲时间调度训练任务，使用轻量训练提示练习特定技能，
    评估训练结果并动态调整未来训练优先级。

    线程安全: 所有状态变更均通过锁保护。

    Usage:
        scheduler = TrainingScheduler(
            idle_detector=IdleDetector(idle_threshold_seconds=30),
            max_concurrent_tasks=2,
        )
        scheduler.add_task(task)
        result = scheduler.evaluate(task, accuracy=0.85, is_success=True)
        scheduler.start()  # 启动调度循环
    """

    def __init__(
        self,
        idle_detector: Optional[IdleDetector] = None,
        max_concurrent_tasks: int = 2,
        task_timeout_seconds: float = 120.0,
        persistence_path: Optional[str] = None,
    ):
        """初始化训练调度器。

        Args:
            idle_detector: 空闲检测器，默认为 30 秒阈值。
            max_concurrent_tasks: 最大并发训练任务数。
            task_timeout_seconds: 单个训练任务超时 (秒)。
            persistence_path: 持久化文件路径。
        """
        self._idle_detector = idle_detector or IdleDetector(idle_threshold_seconds=30.0)
        self._max_concurrent = max_concurrent_tasks
        self._task_timeout = task_timeout_seconds
        self._persistence_path = Path(persistence_path or TRAINING_PATH)

        # 待处理任务队列
        self._task_queue: List[TrainingTask] = []

        # 正在运行的任务
        self._running_tasks: Dict[str, TrainingTask] = {}

        # 已完成任务
        self._completed_tasks: List[TrainingTask] = []

        # 技能表现 — key: skill
        self._skill_performance: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {"total": 0, "success": 0, "score_sum": 0.0, "avg_score": 0.0}
        )

        # 运行状态
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None

        # 锁
        self._lock = threading.RLock()

        # 回调
        self._on_task_complete: Optional[Callable[[TrainingTask], None]] = None

        logger.info(
            "TrainingScheduler initialized: max_concurrent=%d, timeout=%.1fs",
            self._max_concurrent, self._task_timeout,
        )

    # ------------------------------------------------------------------
    # 任务管理
    # ------------------------------------------------------------------

    def add_task(self, task: TrainingTask) -> Dict[str, Any]:
        """添加训练任务到队列。

        Args:
            task: 训练任务。

        Returns:
            添加结果。
        """
        with self._lock:
            self._task_queue.append(task)
            # 按优先级排序
            self._task_queue.sort(key=lambda t: t.priority, reverse=True)
            logger.info(
                "Training task added: %s (skill=%s, priority=%d, queue_size=%d)",
                task.task_id, task.skill, task.priority, len(self._task_queue),
            )
            return {
                "success": True,
                "task_id": task.task_id,
                "queue_size": len(self._task_queue),
            }

    def add_tasks(self, tasks: List[TrainingTask]) -> Dict[str, Any]:
        """批量添加训练任务。

        Args:
            tasks: 训练任务列表。

        Returns:
            添加结果。
        """
        added = 0
        for task in tasks:
            self.add_task(task)
            added += 1
        return {"success": True, "added": added}

    def cancel_task(self, task_id: str) -> Dict[str, Any]:
        """取消指定任务。

        Args:
            task_id: 任务 ID。

        Returns:
            取消结果。
        """
        with self._lock:
            # 检查队列
            for i, task in enumerate(self._task_queue):
                if task.task_id == task_id:
                    self._task_queue.pop(i)
                    return {"success": True, "action": "cancelled_from_queue"}

            # 检查运行中
            if task_id in self._running_tasks:
                task = self._running_tasks.pop(task_id)
                task.status = "failed"
                return {"success": True, "action": "cancelled_from_running"}

            return {"success": False, "error": f"Task not found: {task_id}"}

    # ------------------------------------------------------------------
    # 调度循环
    # ------------------------------------------------------------------

    def start(self) -> None:
        """启动调度器循环。"""
        if self._running:
            logger.warning("TrainingScheduler already running")
            return

        self._running = True
        self._thread = threading.Thread(
            target=self._scheduler_loop,
            name="TrainingScheduler",
            daemon=True,
        )
        self._thread.start()
        logger.info("TrainingScheduler started")

    def stop(self) -> None:
        """停止调度器循环。"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)
        logger.info("TrainingScheduler stopped")

    def _scheduler_loop(self) -> None:
        """调度循环 — 在空闲时取出任务并执行。"""
        while self._running:
            try:
                # 检查是否空闲
                if not self._idle_detector.is_idle:
                    time.sleep(1.0)
                    continue

                # 检查并发限制
                with self._lock:
                    if len(self._running_tasks) >= self._max_concurrent:
                        time.sleep(1.0)
                        continue

                    if not self._task_queue:
                        time.sleep(1.0)
                        continue

                    # 取出最高优先级任务
                    task = self._task_queue.pop(0)
                    task.status = "running"
                    self._running_tasks[task.task_id] = task

                logger.info("Executing training task: %s (skill=%s)", task.task_id, task.skill)

                # 执行任务 (通过回调通知外部)
                self._execute_task(task)

            except Exception as e:
                logger.error("Scheduler loop error: %s", e)
                time.sleep(2.0)

    def _execute_task(self, task: TrainingTask) -> None:
        """执行单个训练任务。

        此方法可以通过重写或回调来实际执行训练。
        默认实现记录任务开始并等待外部评估。

        Args:
            task: 要执行的任务。
        """
        # 更新尝试次数
        with self._lock:
            task.attempts += 1

        # 触发回调
        if self._on_task_complete:
            try:
                self._on_task_complete(task)
            except Exception as e:
                logger.error("Task completion callback error: %s", e)

    # ------------------------------------------------------------------
    # 评估
    # ------------------------------------------------------------------

    def evaluate(
        self,
        task_id: str,
        accuracy: float,
        is_success: bool,
        score: Optional[float] = None,
    ) -> Dict[str, Any]:
        """评估已完成任务。

        Args:
            task_id: 任务 ID。
            accuracy: 准确率 (0.0-1.0)。
            is_success: 是否成功。
            score: 综合评分 (可选，默认等于 accuracy)。

        Returns:
            评估结果。
        """
        with self._lock:
            task = self._running_tasks.pop(task_id, None)
            if not task:
                return {"success": False, "error": f"Task not found: {task_id}"}

            task_score = score if score is not None else accuracy
            task.score = task_score
            task.status = "completed" if is_success else "failed"

            # 更新技能表现
            skill_perf = self._skill_performance[task.skill]
            skill_perf["total"] += 1
            if is_success:
                skill_perf["success"] += 1
            skill_perf["score_sum"] += task_score
            skill_perf["avg_score"] = skill_perf["score_sum"] / skill_perf["total"]

            self._completed_tasks.append(task)

            # 调整未来训练优先级
            self._adjust_skill_priority(task.skill, is_success, task_score)

            logger.info(
                "Training task evaluated: %s (skill=%s, score=%.3f, success=%s)",
                task_id, task.skill, task_score, is_success,
            )

            return {
                "success": True,
                "task_id": task_id,
                "score": task_score,
                "is_success": is_success,
                "skill_avg_score": round(skill_perf["avg_score"], 4),
            }

    def _adjust_skill_priority(self, skill: str, is_success: bool, score: float) -> None:
        """根据表现调整技能训练优先级。

        表现差的技能获得更高优先级，表现好的技能降低优先级。

        Args:
            skill: 技能名称。
            is_success: 是否成功。
            score: 评分。
        """
        with self._lock:
            # 找到队列中该技能的所有任务
            for task in self._task_queue:
                if task.skill == skill:
                    if not is_success:
                        task.priority = min(10, task.priority + 3)
                    elif score < 0.6:
                        task.priority = min(10, task.priority + 1)
                    else:
                        task.priority = max(0, task.priority - 1)
            # 重新排序
            self._task_queue.sort(key=lambda t: t.priority, reverse=True)

    # ------------------------------------------------------------------
    # 回调
    # ------------------------------------------------------------------

    def on_task_complete(self, callback: Callable[[TrainingTask], None]) -> None:
        """注册任务完成回调。

        Args:
            callback: 回调函数，接收 TrainingTask 参数。
        """
        self._on_task_complete = callback

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    def persist(self) -> Dict[str, Any]:
        """持久化训练状态。"""
        with self._lock:
            data = {
                "task_queue": [t.to_dict() for t in self._task_queue],
                "skill_performance": dict(self._skill_performance),
                "completed_count": len(self._completed_tasks),
                "last_saved": datetime.now(timezone.utc).isoformat(),
            }

            self._persistence_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._persistence_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            return {"success": True, "path": str(self._persistence_path)}

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------

    def status(self) -> Dict[str, Any]:
        """获取调度器状态。"""
        with self._lock:
            return {
                "running": self._running,
                "queue_size": len(self._task_queue),
                "running_count": len(self._running_tasks),
                "completed_count": len(self._completed_tasks),
                "skill_performance": {
                    k: {
                        "total": v["total"],
                        "success_rate": round(v["success"] / v["total"], 4) if v["total"] > 0 else 0,
                        "avg_score": round(v["avg_score"], 4),
                    }
                    for k, v in self._skill_performance.items()
                },
                "idle": self._idle_detector.is_idle,
            }

    def get_pending_tasks(self) -> List[Dict[str, Any]]:
        """获取待处理任务列表。"""
        with self._lock:
            return [t.to_dict() for t in self._task_queue]

# ============================================================================
# 集成入口 — SelfLearningSystem
# ============================================================================

class SelfLearningSystem:
    """自学习系统集成入口。

    整合 SelfLearningEngine、StrategyOptimizer、KnowledgeConsolidator 和
    TrainingScheduler，提供统一接口。

    Usage:
        system = SelfLearningSystem(learning_rate=0.1)
        system.record_performance(metrics)
        system.record_feedback("coding", "chain_of_thought", 0.92, 2500, True)
        # 周期性调用
        system.periodic_consolidate()
        system.status()
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        history_size: int = 500,
        idle_threshold_seconds: float = 30.0,
        max_concurrent_tasks: int = 2,
        consolidation_interval: Optional[timedelta] = None,
    ):
        """初始化自学习系统。

        Args:
            learning_rate: 学习率 (0.0-1.0)。
            history_size: 性能历史大小。
            idle_threshold_seconds: 空闲检测阈值 (秒)。
            max_concurrent_tasks: 最大并发训练任务数。
            consolidation_interval: 知识整合周期。
        """
        # 子组件
        self._engine = SelfLearningEngine(
            learning_rate=learning_rate,
            history_size=history_size,
        )
        self._optimizer = StrategyOptimizer()
        self._consolidator = KnowledgeConsolidator(
            consolidation_interval=consolidation_interval,
        )
        self._idle_detector = IdleDetector(
            idle_threshold_seconds=idle_threshold_seconds,
        )
        self._scheduler = TrainingScheduler(
            idle_detector=self._idle_detector,
            max_concurrent_tasks=max_concurrent_tasks,
        )

        # 锁
        self._lock = threading.RLock()

        # 调度定时器
        self._consolidation_timer: Optional[threading.Timer] = None

        logger.info("SelfLearningSystem initialized")

    # ------------------------------------------------------------------
    # 公共组件访问
    # ------------------------------------------------------------------

    @property
    def engine(self) -> SelfLearningEngine:
        """自我学习引擎。"""
        return self._engine

    @property
    def optimizer(self) -> StrategyOptimizer:
        """策略优化器。"""
        return self._optimizer

    @property
    def consolidator(self) -> KnowledgeConsolidator:
        """知识整合器。"""
        return self._consolidator

    @property
    def scheduler(self) -> TrainingScheduler:
        """训练调度器。"""
        return self._scheduler

    @property
    def idle_detector(self) -> IdleDetector:
        """空闲检测器。"""
        return self._idle_detector

    # ------------------------------------------------------------------
    # 核心 API
    # ------------------------------------------------------------------

    def record_performance(self, metrics: PerformanceMetrics) -> None:
        """记录性能指标。

        Args:
            metrics: 性能指标快照。
        """
        self._engine.record_metric(metrics)
        self._idle_detector.record_activity()

    def record_feedback(
        self,
        task_type: str,
        strategy: str,
        accuracy: float,
        time_ms: float,
        is_success: bool,
    ) -> None:
        """记录反馈。

        Args:
            task_type: 任务类型。
            strategy: 使用的策略。
            accuracy: 准确率。
            time_ms: 响应时间。
            is_success: 是否成功。
        """
        self._engine.record_feedback(task_type, strategy, accuracy, time_ms, is_success)
        self._optimizer.record_result(task_type, strategy, accuracy, time_ms, is_success)
        self._idle_detector.record_activity()

    def get_best_strategy(self, task_type: str) -> Optional[str]:
        """获取最佳策略。

        Args:
            task_type: 任务类型。

        Returns:
            最佳策略名称。
        """
        return self._optimizer.get_best_strategy(task_type)

    def adjust_strategy(
        self,
        task_type: str,
        current_strategy: Optional[str] = None,
    ) -> Dict[str, Any]:
        """调整推理策略。

        Args:
            task_type: 任务类型。
            current_strategy: 当前策略。

        Returns:
            调整建议。
        """
        return self._engine.adjust_strategy(task_type, current_strategy)

    def add_conversation(
        self,
        messages: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """添加对话记录。

        Args:
            messages: 对话消息列表。
            metadata: 附加元数据。
        """
        self._consolidator.add_conversation(messages, metadata)
        self._idle_detector.record_activity()

    # ------------------------------------------------------------------
    # 周期性操作
    # ------------------------------------------------------------------

    def periodic_consolidate(self) -> Dict[str, Any]:
        """执行周期性的知识整合和训练任务生成。

        包括:
        1. 分析当前表现
        2. 生成训练任务
        3. 执行知识整合
        4. 持久化数据

        Returns:
            操作结果摘要。
        """
        with self._lock:
            result: Dict[str, Any] = {}

            # 1. 分析
            improvements = self._engine.analyze()
            result["improvements"] = [i.to_dict() for i in improvements]

            # 2. 生成训练任务
            if improvements:
                tasks = self._engine.generate_training_tasks(improvements)
                self._scheduler.add_tasks(tasks)
                result["training_tasks_generated"] = len(tasks)
            else:
                result["training_tasks_generated"] = 0

            # 3. 知识整合
            if self._consolidator.is_consolidation_due():
                lessons = self._consolidator.consolidate()
                result["new_lessons"] = len(lessons)
            else:
                result["new_lessons"] = 0
                result["next_consolidation"] = "not_due"

            # 4. 持久化
            self._optimizer.persist()
            self._scheduler.persist()

            # 5. 生成提示段
            result["prompt_section"] = self._consolidator.build_prompt_section()

            logger.info(
                "Periodic consolidation: %d improvements, %d tasks, %d lessons",
                len(improvements),
                result.get("training_tasks_generated", 0),
                result.get("new_lessons", 0),
            )

            return result

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def start_scheduler(self) -> None:
        """启动训练调度器。"""
        self._scheduler.start()

    def stop_scheduler(self) -> None:
        """停止训练调度器。"""
        self._scheduler.stop()

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------

    def status(self) -> Dict[str, Any]:
        """获取系统完整状态。"""
        return {
            "engine": self._engine.status(),
            "optimizer": self._optimizer.status(),
            "consolidator": self._consolidator.status(),
            "scheduler": self._scheduler.status(),
        }
