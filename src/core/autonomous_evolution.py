"""自主进化引擎 — 静默后台自改进、自我评估与价值门控通知。

设计理念：
  进化不应是盲目的。真正的智能系统能够在后台安静地改进自己，
  同时知道自己改得怎么样，以及什么时候该告诉用户。

三层架构：
  1. SelfAssessment — 自我评估层
     进化后立刻评估：改得好吗？改得有多好？
     通过多维度指标（响应连贯性、工具调用成功率、错误率）
     计算一个 0.0~1.0 的置信度分数。

  2. ValueGate — 价值门控层
     即使改得好，也不一定要告诉用户。
     考虑：置信度、改进类型权重、用户参与度、通知冷却时间。
     静默模式下仅上报关键变更。

  3. AutonomousEvolutionRunner — 自主进化执行层
     在守护线程中周期性调用 engine.evolve()，
     每次进化后走一遍 self_assessment → value_gate 流程。
     改得好且值得说的 → 通知用户
     改得好但不需要说的 → 静默保留
     改得不好 → 静默回滚

关键特性：
  - 完全后台运行，不占用前台 LLM 资源
  - 性能基线追踪：每次进化前后记录基线指标
  - 趋势分析：基于历史评估数据判断改进方向
  - 反思触发：检测到性能退化时自动触发反思
  - 线程安全：所有共享状态通过锁保护
  - 独立日志：静默操作记录到独立日志文件

使用方式：
  runner = AutonomousEvolutionRunner(
      engine=evolution_engine,
      assessment=SelfAssessment(),
      value_gate=ValueGate(),
      interval=1800,
      evolution_enabled=True,
  )
  # 守护线程自动启动
  ...
  runner.stop()
"""

from __future__ import annotations

import asyncio
import enum
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 日志配置
# ---------------------------------------------------------------------------

# 主日志器（用于关键事件）
logger = logging.getLogger(__name__)

# 独立日志器：专门记录静默后台操作（进化、评估、回滚等）
_silent_logger = logging.getLogger("elution.autonomous_evolution.silent")
_silent_handler = logging.FileHandler(
    os.path.expanduser("~/.elution/autonomous_evolution.log"),
    mode="a",
    encoding="utf-8",
)
_silent_formatter = logging.Formatter(
    fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
_silent_handler.setFormatter(_silent_formatter)
_silent_logger.addHandler(_silent_handler)
_silent_logger.setLevel(logging.DEBUG)

# ---------------------------------------------------------------------------
# 枚举类型
# ---------------------------------------------------------------------------

class AssessmentResult(enum.Enum):
    """自我评估结果类型。"""
    DEGRADED = "degraded"        # 性能退化
    NEUTRAL = "neutral"          # 无明显变化
    IMPROVED = "improved"        # 性能提升
    SIGNIFICANTLY_IMPROVED = "significantly_improved"  # 显著提升

class ActionNotificationWeight(enum.Enum):
    """动作类型的通知权重（决定是否需要告知用户）。"""
    CODE_MODIFY = 0.9          # 代码修改 — 高风险高价值
    PROMPT_CHANGE = 0.7        # 提示词变更
    MODEL_CHANGE = 0.6         # 模型切换
    TOOL_EVOLVE = 0.7          # 工具进化
    CONFIG_CHANGE = 0.3        # 配置调整
    SELF_REFLECT = 0.2         # 自我反思（通常不需要通知）
    ROLLBACK = 0.8             # 回滚 — 需要告知用户问题已处理
    CRITICAL = 1.0             # 关键变更（强制通知）

class UserEngagementLevel(enum.Enum):
    """用户参与度等级。"""
    DISENGAGED = "disengaged"    # 用户未参与（长时间无交互）
    LOW = "low"                  # 低参与度
    MEDIUM = "medium"            # 中等参与度
    HIGH = "high"                # 高参与度

# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------

@dataclass
class PerformanceBaseline:
    """性能基线快照。

    记录某一时点的系统性能指标，用于进化前后的对比评估。

    Attributes:
        timestamp: 快照时间戳
        generation: 当前进化代数
        coherence_score: 响应连贯性得分 (0.0-1.0)
        tool_success_rate: 工具调用成功率 (0.0-1.0)
        error_rate: 错误率 (0.0-1.0)
        overall_score: 综合得分 (0.0-1.0)
        context: 额外的上下文信息
    """
    timestamp: float = field(default_factory=time.time)
    generation: int = 0
    coherence_score: float = 1.0
    tool_success_rate: float = 1.0
    error_rate: float = 0.0
    overall_score: float = 1.0
    context: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典。"""
        return {
            "timestamp": self.timestamp,
            "generation": self.generation,
            "coherence_score": self.coherence_score,
            "tool_success_rate": self.tool_success_rate,
            "error_rate": self.error_rate,
            "overall_score": self.overall_score,
            "context": self.context,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PerformanceBaseline:
        """从字典创建基线快照。"""
        return cls(
            timestamp=data.get("timestamp", time.time()),
            generation=data.get("generation", 0),
            coherence_score=data.get("coherence_score", 1.0),
            tool_success_rate=data.get("tool_success_rate", 1.0),
            error_rate=data.get("error_rate", 0.0),
            overall_score=data.get("overall_score", 1.0),
            context=data.get("context", {}),
        )


@dataclass
class AssessmentRecord:
    """单次自我评估的记录。

    Attributes:
        timestamp: 评估时间
        generation_before: 进化前代数
        generation_after: 进化后代数
        confidence: 置信度分数 (0.0-1.0)
        result: 评估结果类型
        coherence_delta: 连贯性变化
        tool_success_delta: 工具成功率变化
        error_rate_delta: 错误率变化
        overall_delta: 综合得分变化
        details: 详细评估信息
    """
    timestamp: float = field(default_factory=time.time)
    generation_before: int = 0
    generation_after: int = 0
    confidence: float = 0.5
    result: AssessmentResult = AssessmentResult.NEUTRAL
    coherence_delta: float = 0.0
    tool_success_delta: float = 0.0
    error_rate_delta: float = 0.0
    overall_delta: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典。"""
        return {
            "timestamp": self.timestamp,
            "generation_before": self.generation_before,
            "generation_after": self.generation_after,
            "confidence": self.confidence,
            "result": self.result.value,
            "coherence_delta": self.coherence_delta,
            "tool_success_delta": self.tool_success_delta,
            "error_rate_delta": self.error_rate_delta,
            "overall_delta": self.overall_delta,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> AssessmentRecord:
        """从字典创建评估记录。"""
        return cls(
            timestamp=data.get("timestamp", time.time()),
            generation_before=data.get("generation_before", 0),
            generation_after=data.get("generation_after", 0),
            confidence=data.get("confidence", 0.5),
            result=AssessmentResult(data.get("result", "neutral")),
            coherence_delta=data.get("coherence_delta", 0.0),
            tool_success_delta=data.get("tool_success_delta", 0.0),
            error_rate_delta=data.get("error_rate_delta", 0.0),
            overall_delta=data.get("overall_delta", 0.0),
            details=data.get("details", {}),
        )


@dataclass
class NotificationRecord:
    """通知记录 — 追踪已发送的通知及其反馈。

    Attributes:
        timestamp: 通知时间
        action_type: 动作类型
        confidence: 进化置信度
        was_positive: 用户是否给予正面反馈
        acknowledged: 用户是否已确认
    """
    timestamp: float = field(default_factory=time.time)
    action_type: str = ""
    confidence: float = 0.0
    was_positive: Optional[bool] = None
    acknowledged: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典。"""
        return {
            "timestamp": self.timestamp,
            "action_type": self.action_type,
            "confidence": self.confidence,
            "was_positive": self.was_positive,
            "acknowledged": self.acknowledged,
        }

# ---------------------------------------------------------------------------
# SelfAssessment — 自我评估层
# ---------------------------------------------------------------------------

class SelfAssessment:
    """自我评估器。

    在每次进化后，通过多维度指标评估变更是否改进了系统。

    评估维度：
      1. 响应连贯性 (coherence) — LLM 评判进化前后响应质量
      2. 工具调用成功率 (tool_success_rate) — 进化后工具调用是否更稳定
      3. 错误率 (error_rate) — 进化后错误是否减少

    置信度计算：
      confidence = w1 * coherence + w2 * tool_success - w3 * error_rate
      其中 w1=0.4, w2=0.35, w3=0.25（总和 1.0）

    Args:
        coherence_weight: 连贯性权重 (0.0-1.0)
        tool_success_weight: 工具成功率权重 (0.0-1.0)
        error_rate_weight: 错误率权重 (0.0-1.0)
        degradation_threshold: 判定为退化的阈值
        improvement_threshold: 判定为提升的阈值
        significant_threshold: 判定为显著提升的阈值
        assessment_history_max: 历史评估记录最大保留数
        auto_reflect_on_degradation: 检测到退化时是否自动触发反思
        llm_client: LLM 客户端（用于连贯性评判）
        assessment_interval: 评估数据持久化间隔（秒）
    """

    def __init__(
        self,
        coherence_weight: float = 0.4,
        tool_success_weight: float = 0.35,
        error_rate_weight: float = 0.25,
        degradation_threshold: float = 0.3,
        improvement_threshold: float = 0.7,
        significant_threshold: float = 0.85,
        assessment_history_max: int = 500,
        auto_reflect_on_degradation: bool = True,
        llm_client: Any = None,
        assessment_interval: float = 60.0,
    ):
        # 权重配置
        self.coherence_weight = coherence_weight
        self.tool_success_weight = tool_success_weight
        self.error_rate_weight = error_rate_weight

        # 阈值配置
        self.degradation_threshold = degradation_threshold
        self.improvement_threshold = improvement_threshold
        self.significant_threshold = significant_threshold

        # 历史管理
        self.assessment_history_max = assessment_history_max
        self.auto_reflect_on_degradation = auto_reflect_on_degradation

        # LLM 客户端（可选，用于更精确的连贯性评判）
        self.llm_client = llm_client

        # 持久化配置
        self.assessment_interval = assessment_interval
        self._last_persist_time: float = 0.0

        # 运行时状态
        self._baseline: Optional[PerformanceBaseline] = None
        self._assessment_history: List[AssessmentRecord] = []
        self._lock = threading.RLock()
        self._reflection_pending = threading.Event()

        # 持久化文件
        self._history_file = os.path.expanduser("~/.elution/assessment_history.json")
        self._load_history()

        logger.info(
            "SelfAssessment initialized: weights=%.2f/%.2f/%.2f, "
            "thresholds=%.2f/%.2f/%.2f, history=%d",
            self.coherence_weight,
            self.tool_success_weight,
            self.error_rate_weight,
            self.degradation_threshold,
            self.improvement_threshold,
            self.significant_threshold,
            len(self._assessment_history),
        )

    # ------------------------------------------------------------------
    # 基线管理
    # ------------------------------------------------------------------

    def set_baseline(
        self,
        coherence_score: float = 1.0,
        tool_success_rate: float = 1.0,
        error_rate: float = 0.0,
        generation: int = 0,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        """设置或更新性能基线。

        Args:
            coherence_score: 当前响应连贯性
            tool_success_rate: 当前工具调用成功率
            error_rate: 当前错误率
            generation: 当前代数
            context: 额外上下文
        """
        with self._lock:
            overall = self._compute_overall_score(
                coherence_score, tool_success_rate, error_rate
            )
            self._baseline = PerformanceBaseline(
                timestamp=time.time(),
                generation=generation,
                coherence_score=coherence_score,
                tool_success_rate=tool_success_rate,
                error_rate=error_rate,
                overall_score=overall,
                context=context or {},
            )
            _silent_logger.info(
                "Baseline set: gen=%d, coherence=%.3f, tool_sr=%.3f, "
                "error_rate=%.3f, overall=%.3f",
                generation,
                coherence_score,
                tool_success_rate,
                error_rate,
                overall,
            )

    def get_baseline(self) -> Optional[PerformanceBaseline]:
        """获取当前基线。

        Returns:
            当前性能基线，或 None
        """
        with self._lock:
            return self._baseline

    def update_baseline(
        self,
        coherence_score: Optional[float] = None,
        tool_success_rate: Optional[float] = None,
        error_rate: Optional[float] = None,
    ) -> None:
        """增量更新基线中的某个指标。

        Args:
            coherence_score: 新的连贯性得分
            tool_success_rate: 新的工具成功率
            error_rate: 新的错误率
        """
        with self._lock:
            if self._baseline is None:
                return
            if coherence_score is not None:
                self._baseline.coherence_score = coherence_score
            if tool_success_rate is not None:
                self._baseline.tool_success_rate = tool_success_rate
            if error_rate is not None:
                self._baseline.error_rate = error_rate
            self._baseline.overall_score = self._compute_overall_score(
                self._baseline.coherence_score,
                self._baseline.tool_success_rate,
                self._baseline.error_rate,
            )
            self._baseline.timestamp = time.time()
            _silent_logger.debug("Baseline updated (partial)")

    # ------------------------------------------------------------------
    # 评估
    # ------------------------------------------------------------------

    def assess(
        self,
        after_baseline: PerformanceBaseline,
        evolution_result: Optional[Dict[str, Any]] = None,
    ) -> AssessmentRecord:
        """评估一次进化后的效果。

        对比进化前后的基线，计算各维度变化和综合置信度。

        Args:
            after_baseline: 进化后的性能基线
            evolution_result: 进化结果字典（可选，用于额外上下文）

        Returns:
            评估记录
        """
        with self._lock:
            if self._baseline is None:
                # 没有基线，无法评估 — 标记为中性
                logger.warning("No baseline set, cannot assess evolution")
                record = AssessmentRecord(
                    generation_before=after_baseline.generation,
                    generation_after=after_baseline.generation,
                    confidence=0.5,
                    result=AssessmentResult.NEUTRAL,
                    details={"reason": "no_baseline"},
                )
                return record

            before = self._baseline
            after = after_baseline

            # 计算各维度变化
            coherence_delta = after.coherence_score - before.coherence_score
            tool_success_delta = after.tool_success_rate - before.tool_success_rate
            error_rate_delta = after.error_rate - before.error_rate
            overall_delta = after.overall_score - before.overall_score

            # 计算置信度
            confidence = self._compute_confidence(
                coherence_score=after.coherence_score,
                tool_success_rate=after.tool_success_rate,
                error_rate=after.error_rate,
                evolution_result=evolution_result,
            )

            # 判定结果类型
            result_type = self._classify_result(
                confidence=confidence,
                overall_delta=overall_delta,
                error_rate_delta=error_rate_delta,
            )

            record = AssessmentRecord(
                timestamp=time.time(),
                generation_before=before.generation,
                generation_after=after.generation,
                confidence=confidence,
                result=result_type,
                coherence_delta=coherence_delta,
                tool_success_delta=tool_success_delta,
                error_rate_delta=error_rate_delta,
                overall_delta=overall_delta,
                details={
                    "evolution_result": evolution_result or {},
                    "baseline_before": before.to_dict(),
                    "baseline_after": after.to_dict(),
                },
            )

            # 存入历史
            self._add_history(record)

            # 记录到独立日志
            _silent_logger.info(
                "Assessment: gen %d→%d, conf=%.3f, result=%s, "
                "coherence_delta=%.4f, tool_delta=%.4f, error_delta=%.4f, overall_delta=%.4f",
                before.generation,
                after.generation,
                confidence,
                result_type.value,
                coherence_delta,
                tool_success_delta,
                error_rate_delta,
                overall_delta,
            )

            # 退化检测 — 触发反思
            if result_type == AssessmentResult.DEGRADED and self.auto_reflect_on_degradation:
                _silent_logger.warning(
                    "Degradation detected at gen %d, triggering reflection",
                    after.generation,
                )
                self._reflection_pending.set()

            # 定期持久化
            self._maybe_persist()

            return record

    def is_reflection_pending(self) -> bool:
        """检查是否有待处理的反思请求。

        Returns:
            是否需要反思
        """
        return self._reflection_pending.is_set()

    def clear_reflection_pending(self) -> None:
        """清除待处理的反思请求（在反思完成后调用）。"""
        self._reflection_pending.clear()

    # ------------------------------------------------------------------
    # 历史与趋势
    # ------------------------------------------------------------------

    def get_history(self, limit: int = 100) -> List[AssessmentRecord]:
        """获取评估历史记录。

        Args:
            limit: 最多返回的记录数

        Returns:
            最近的评估记录列表
        """
        with self._lock:
            return list(self._assessment_history[-limit:])

    def get_trend(self, window: int = 10) -> Dict[str, Any]:
        """获取近期评估趋势分析。

        Args:
            window: 分析窗口大小

        Returns:
            趋势分析结果，包含：
                - direction: "improving" / "degrading" / "stable"
                - avg_confidence: 平均置信度
                - degradation_count: 退化次数
                - improvement_count: 提升次数
                - confidence_trend: 置信度趋势（升/降/平）
        """
        with self._lock:
            records = self._assessment_history[-window:]
            if not records:
                return {
                    "direction": "stable",
                    "avg_confidence": 0.0,
                    "degradation_count": 0,
                    "improvement_count": 0,
                    "confidence_trend": "stable",
                    "sample_size": 0,
                }

            degradation_count = sum(
                1 for r in records if r.result == AssessmentResult.DEGRADED
            )
            improvement_count = sum(
                1 for r in records
                if r.result in (AssessmentResult.IMPROVED, AssessmentResult.SIGNIFICANTLY_IMPROVED)
            )
            avg_confidence = sum(r.confidence for r in records) / len(records)

            # 置信度趋势
            if len(records) >= 2:
                first_half = sum(r.confidence for r in records[: len(records) // 2]) / max(1, len(records) // 2)
                second_half = sum(r.confidence for r in records[len(records) // 2:]) / max(1, len(records) - len(records) // 2)
                if second_half > first_half + 0.05:
                    confidence_trend = "improving"
                elif second_half < first_half - 0.05:
                    confidence_trend = "degrading"
                else:
                    confidence_trend = "stable"
            else:
                confidence_trend = "stable"

            # 综合方向
            if degradation_count > improvement_count:
                direction = "degrading"
            elif improvement_count > degradation_count:
                direction = "improving"
            else:
                direction = "stable"

            return {
                "direction": direction,
                "avg_confidence": avg_confidence,
                "degradation_count": degradation_count,
                "improvement_count": improvement_count,
                "confidence_trend": confidence_trend,
                "sample_size": len(records),
            }

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _compute_overall_score(
        self,
        coherence_score: float,
        tool_success_rate: float,
        error_rate: float,
    ) -> float:
        """计算综合性能得分。

        Args:
            coherence_score: 连贯性得分
            tool_success_rate: 工具成功率
            error_rate: 错误率

        Returns:
            综合得分 (0.0-1.0)
        """
        return (
            self.coherence_weight * coherence_score
            + self.tool_success_weight * tool_success_rate
            - self.error_rate_weight * error_rate
        )

    def _compute_confidence(
        self,
        coherence_score: float,
        tool_success_rate: float,
        error_rate: float,
        evolution_result: Optional[Dict[str, Any]] = None,
    ) -> float:
        """计算进化置信度分数。

        置信度 = 当前性能综合得分 + 进化结果中的信心加成

        Args:
            coherence_score: 连贯性得分
            tool_success_rate: 工具成功率
            error_rate: 错误率
            evolution_result: 进化结果字典

        Returns:
            置信度 (0.0-1.0)
        """
        base = self._compute_overall_score(
            coherence_score, tool_success_rate, error_rate
        )

        # 从进化结果中提取信心加成
        confidence_bonus = 0.0
        if evolution_result:
            # 进化引擎自身报告的置信度
            engine_confidence = evolution_result.get("confidence", 0.5)
            # 动作成功数 / 总动作数
            actions = evolution_result.get("actions_taken", [])
            successful_actions = sum(
                1 for a in actions
                if a.get("success", a.get("type") != "no_action")
            )
            if actions:
                action_success_rate = successful_actions / len(actions)
                confidence_bonus = 0.2 * action_success_rate
            # 引擎信心加成
            confidence_bonus += 0.1 * engine_confidence

        confidence = min(max(base + confidence_bonus, 0.0), 1.0)
        return confidence

    def _classify_result(
        self,
        confidence: float,
        overall_delta: float,
        error_rate_delta: float,
    ) -> AssessmentResult:
        """根据置信度和变化量分类评估结果。

        Args:
            confidence: 置信度分数
            overall_delta: 综合得分变化
            error_rate_delta: 错误率变化

        Returns:
            评估结果类型
        """
        # 错误率增加且幅度较大 → 直接判定为退化
        if error_rate_delta > 0.05:
            return AssessmentResult.DEGRADED

        # 置信度阈值判定
        if confidence >= self.significant_threshold:
            return AssessmentResult.SIGNIFICANTLY_IMPROVED
        elif confidence >= self.improvement_threshold:
            return AssessmentResult.IMPROVED
        elif confidence < self.degradation_threshold:
            return AssessmentResult.DEGRADED
        else:
            # 置信度在中间范围，看综合得分变化
            if overall_delta > 0.02:
                return AssessmentResult.NEUTRAL
            elif overall_delta < -0.02:
                return AssessmentResult.DEGRADED
            else:
                return AssessmentResult.NEUTRAL

    def _add_history(self, record: AssessmentRecord) -> None:
        """添加评估记录到历史。

        Args:
            record: 评估记录
        """
        self._assessment_history.append(record)
        # 限制历史大小
        if len(self._assessment_history) > self.assessment_history_max:
            self._assessment_history = self._assessment_history[-self.assessment_history_max:]

    def _maybe_persist(self) -> None:
        """如果需要则持久化历史记录。"""
        now = time.time()
        if now - self._last_persist_time < self.assessment_interval:
            return
        self._last_persist_time = now
        self._persist_history()

    def _persist_history(self) -> None:
        """持久化评估历史到文件。"""
        try:
            data = [r.to_dict() for r in self._assessment_history]
            with open(self._history_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            _silent_logger.debug(
                "Assessment history persisted: %d records",
                len(self._assessment_history),
            )
        except Exception as e:
            _silent_logger.error("Failed to persist assessment history: %s", e)

    def _load_history(self) -> None:
        """从文件加载评估历史。"""
        try:
            if os.path.exists(self._history_file):
                with open(self._history_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for item in data:
                    record = AssessmentRecord.from_dict(item)
                    self._assessment_history.append(record)
                _silent_logger.info(
                    "Assessment history loaded: %d records",
                    len(self._assessment_history),
                )
        except Exception as e:
            _silent_logger.warning("Failed to load assessment history: %s", e)

# ---------------------------------------------------------------------------
# ValueGate — 价值门控层
# ---------------------------------------------------------------------------

class ValueGate:
    """价值门控器。

    决定一次进化改进是否应该告知用户。即使评估认为改进了，
    也不意味着需要通知 — 频繁的通知会干扰用户。

    决策因素：
      1. 置信度分数 — 置信度越高越可能通知
      2. 动作类型权重 — 关键变更（如回滚、代码修改）更可能通知
      3. 用户参与度 — 用户活跃时更可能通知
      4. 通知冷却时间 — 刚通知过就不重复通知
      5. 历史反馈学习 — 用户曾正面反馈的动作类型更容易通过
      6. 静默模式 — 静默模式下仅关键变更通过

    Args:
        default_action_weight: 默认动作权重
        notification_cooldown: 通知冷却时间（秒）
        quiet_mode: 是否开启静默模式
        quiet_mode_critical_threshold: 静默模式下通过阈值
        normal_mode_threshold: 正常模式下通过阈值
        positive_feedback_weight: 历史正面反馈的权重加成
        negative_feedback_penalty: 历史负面反馈的权重惩罚
        feedback_history_max: 反馈历史记录最大保留数
        user_engagement: 用户参与度默认值
        on_notification: 通知发送回调
    """

    def __init__(
        self,
        default_action_weight: float = 0.5,
        notification_cooldown: float = 120.0,
        quiet_mode: bool = False,
        quiet_mode_critical_threshold: float = 0.9,
        normal_mode_threshold: float = 0.65,
        positive_feedback_weight: float = 0.1,
        negative_feedback_penalty: float = 0.05,
        feedback_history_max: int = 200,
        user_engagement: UserEngagementLevel = UserEngagementLevel.MEDIUM,
        on_notification: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        # 权重配置
        self.default_action_weight = default_action_weight
        self.positive_feedback_weight = positive_feedback_weight
        self.negative_feedback_penalty = negative_feedback_penalty

        # 冷却配置
        self.notification_cooldown = notification_cooldown

        # 静默模式
        self.quiet_mode = quiet_mode
        self.quiet_mode_critical_threshold = quiet_mode_critical_threshold
        self.normal_mode_threshold = normal_mode_threshold

        # 反馈历史
        self.feedback_history_max = feedback_history_max
        self._feedback_history: List[NotificationRecord] = []
        self._feedback_file = os.path.expanduser("~/.elution/value_gate_feedback.json")
        self._load_feedback()

        # 用户参与度
        self.user_engagement = user_engagement

        # 通知回调
        self.on_notification = on_notification

        # 运行时状态
        self._last_notification_time: float = 0.0
        self._lock = threading.RLock()
        self._notification_count = 0

        logger.info(
            "ValueGate initialized: quiet=%s, cooldown=%.1fs, "
            "thresholds=%.2f/%.2f, engagement=%s",
            quiet_mode,
            notification_cooldown,
            self.quiet_mode_critical_threshold,
            self.normal_mode_threshold,
            user_engagement.value,
        )

    # ------------------------------------------------------------------
    # 核心决策
    # ------------------------------------------------------------------

    def should_notify(
        self,
        confidence: float,
        action_type: str,
        action_weight: Optional[float] = None,
    ) -> Tuple[bool, Dict[str, Any]]:
        """判断是否应该通知用户。

        Args:
            confidence: 进化评估的置信度分数 (0.0-1.0)
            action_type: 动作类型（如 "code_modify", "config_change"）
            action_weight: 动作类型的通知权重（可选，使用默认值）

        Returns:
            (should_notify, decision_details)
            - should_notify: 是否通知
            - decision_details: 决策详情（用于调试和学习）
        """
        with self._lock:
            # 获取动作权重
            weight = action_weight or self._get_action_weight(action_type)

            # 计算综合评分
            score = self._compute_gate_score(
                confidence=confidence,
                action_weight=weight,
                action_type=action_type,
            )

            # 获取阈值
            threshold = (
                self.quiet_mode_critical_threshold
                if self.quiet_mode
                else self.normal_mode_threshold
            )

            # 冷却检查
            in_cooldown = self._is_in_cooldown(action_type)

            # 决策
            should_notify = (score >= threshold) and not in_cooldown

            decision_details = {
                "confidence": confidence,
                "action_type": action_type,
                "action_weight": weight,
                "engagement_bonus": self._engagement_bonus(),
                "feedback_bonus": self._feedback_bonus(action_type),
                "score": score,
                "threshold": threshold,
                "in_cooldown": in_cooldown,
                "quiet_mode": self.quiet_mode,
                "should_notify": should_notify,
            }

            if should_notify:
                self._record_notification(
                    action_type=action_type,
                    confidence=confidence,
                )
                _silent_logger.info(
                    "ValueGate: NOTIFICATION APPROVED for action=%s, "
                    "confidence=%.3f, weight=%.2f, score=%.3f (threshold=%.2f)",
                    action_type,
                    confidence,
                    weight,
                    score,
                    threshold,
                )
            else:
                _silent_logger.debug(
                    "ValueGate: NOTIFICATION DENIED for action=%s, "
                    "confidence=%.3f, weight=%.2f, score=%.3f (threshold=%.2f) "
                    "cooldown=%s",
                    action_type,
                    confidence,
                    weight,
                    score,
                    threshold,
                    in_cooldown,
                )

            return should_notify, decision_details

    # ------------------------------------------------------------------
    # 反馈记录
    # ------------------------------------------------------------------

    def record_feedback(
        self,
        notification_id: Optional[str] = None,
        action_type: str = "",
        was_positive: bool = True,
    ) -> None:
        """记录用户对通知的反馈。

        用户正面反馈 → 类似动作更容易通过
        用户负面反馈 → 类似动作更难通过

        Args:
            notification_id: 通知ID（可选）
            action_type: 动作类型
            was_positive: 是否正面反馈
        """
        with self._lock:
            record = NotificationRecord(
                timestamp=time.time(),
                action_type=action_type,
                confidence=1.0 if was_positive else 0.0,
                was_positive=was_positive,
            )
            self._feedback_history.append(record)
            if len(self._feedback_history) > self.feedback_history_max:
                self._feedback_history = self._feedback_history[-self.feedback_history_max:]
            _silent_logger.debug(
                "Feedback recorded: action=%s, positive=%s",
                action_type,
                was_positive,
            )

    def mark_notification_acknowledged(self, action_type: str) -> None:
        """标记某次通知已被用户确认。

        Args:
            action_type: 动作类型
        """
        with self._lock:
            for record in reversed(self._feedback_history):
                if record.action_type == action_type and not record.acknowledged:
                    record.acknowledged = True
                    break

    # ------------------------------------------------------------------
    # 状态管理
    # ------------------------------------------------------------------

    def set_quiet_mode(self, enabled: bool) -> None:
        """设置静默模式。

        Args:
            enabled: 是否启用静默模式
        """
        self.quiet_mode = enabled
        logger.info("ValueGate quiet mode: %s", enabled)

    def set_user_engagement(self, level: UserEngagementLevel) -> None:
        """设置用户参与度。

        Args:
            level: 参与度等级
        """
        self.user_engagement = level

    def get_stats(self) -> Dict[str, Any]:
        """获取 ValueGate 统计信息。

        Returns:
            统计信息字典
        """
        with self._lock:
            return {
                "notification_count": self._notification_count,
                "feedback_count": len(self._feedback_history),
                "quiet_mode": self.quiet_mode,
                "user_engagement": self.user_engagement.value,
                "last_notification_time": self._last_notification_time,
                "cooldown_seconds": self.notification_cooldown,
            }

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _compute_gate_score(
        self,
        confidence: float,
        action_weight: float,
        action_type: str,
    ) -> float:
        """计算门控评分。

        score = confidence * 0.4 + action_weight * 0.3
              + engagement_bonus * 0.15 + feedback_bonus * 0.15

        Args:
            confidence: 置信度
            action_weight: 动作权重
            action_type: 动作类型

        Returns:
            门控评分 (0.0-1.0)
        """
        engagement_bonus = self._engagement_bonus()
        feedback_bonus = self._feedback_bonus(action_type)

        score = (
            confidence * 0.4
            + action_weight * 0.3
            + engagement_bonus * 0.15
            + feedback_bonus * 0.15
        )
        return min(max(score, 0.0), 1.0)

    def _engagement_bonus(self) -> float:
        """根据用户参与度计算加成。

        Returns:
            参与度加成 (0.0-1.0)
        """
        bonus_map = {
            UserEngagementLevel.DISENGAGED: 0.1,
            UserEngagementLevel.LOW: 0.3,
            UserEngagementLevel.MEDIUM: 0.6,
            UserEngagementLevel.HIGH: 0.9,
        }
        return bonus_map.get(self.user_engagement, 0.5)

    def _feedback_bonus(self, action_type: str) -> float:
        """根据历史反馈计算加成/惩罚。

        Returns:
            反馈加成 (-1.0~1.0)
        """
        with self._lock:
            if not self._feedback_history:
                return 0.5  # 无历史，中性

            # 仅考虑近 50 条反馈
            recent = self._feedback_history[-50:]
            same_action_feedbacks = [
                r for r in recent
                if r.action_type == action_type and r.was_positive is not None
            ]
            if not same_action_feedbacks:
                return 0.5  # 无同类反馈

            positive_count = sum(
                1 for r in same_action_feedbacks if r.was_positive
            )
            ratio = positive_count / len(same_action_feedbacks)

            # 正面比例高 → 加成，负面比例高 → 惩罚
            if ratio >= 0.7:
                return 0.8 + 0.2 * (ratio - 0.7) / 0.3  # 0.8~1.0
            elif ratio <= 0.3:
                return 0.2 - 0.2 * (0.3 - ratio) / 0.3  # 0.0~0.2
            else:
                return 0.5  # 中性

    def _get_action_weight(self, action_type: str) -> float:
        """获取动作类型的通知权重。

        Args:
            action_type: 动作类型

        Returns:
            通知权重 (0.0-1.0)
        """
        weight_map = {
            "code_modify": ActionNotificationWeight.CODE_MODIFY.value,
            "prompt_change": ActionNotificationWeight.PROMPT_CHANGE.value,
            "model_change": ActionNotificationWeight.MODEL_CHANGE.value,
            "tool_evolve": ActionNotificationWeight.TOOL_EVOLVE.value,
            "config_change": ActionNotificationWeight.CONFIG_CHANGE.value,
            "self_reflect": ActionNotificationWeight.SELF_REFLECT.value,
            "rollback": ActionNotificationWeight.ROLLBACK.value,
            "critical": ActionNotificationWeight.CRITICAL.value,
        }
        return weight_map.get(action_type, self.default_action_weight)

    def _is_in_cooldown(self, action_type: str) -> bool:
        """检查某个动作类型是否处于冷却期。

        Args:
            action_type: 动作类型

        Returns:
            是否处于冷却期
        """
        # 关键动作（回滚）不受冷却限制
        if self._get_action_weight(action_type) >= ActionNotificationWeight.CRITICAL.value:
            return False

        return (time.time() - self._last_notification_time) < self.notification_cooldown

    def _record_notification(self, action_type: str, confidence: float) -> None:
        """记录一次通知。

        Args:
            action_type: 动作类型
            confidence: 置信度
        """
        self._last_notification_time = time.time()
        self._notification_count += 1
        record = NotificationRecord(
            timestamp=time.time(),
            action_type=action_type,
            confidence=confidence,
            was_positive=None,  # 待用户反馈
            acknowledged=False,
        )
        self._feedback_history.append(record)
        if len(self._feedback_history) > self.feedback_history_max:
            self._feedback_history = self._feedback_history[-self.feedback_history_max:]

    def _load_feedback(self) -> None:
        """从文件加载反馈历史。"""
        try:
            if os.path.exists(self._feedback_file):
                with open(self._feedback_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for item in data:
                    record = NotificationRecord(
                        timestamp=item.get("timestamp", 0),
                        action_type=item.get("action_type", ""),
                        confidence=item.get("confidence", 0),
                        was_positive=item.get("was_positive"),
                        acknowledged=item.get("acknowledged", False),
                    )
                    self._feedback_history.append(record)
                _silent_logger.info(
                    "ValueGate feedback history loaded: %d records",
                    len(self._feedback_history),
                )
        except Exception as e:
            _silent_logger.warning("Failed to load ValueGate feedback: %s", e)

# ---------------------------------------------------------------------------
# AutonomousEvolutionRunner — 自主进化执行层
# ---------------------------------------------------------------------------

class AutonomousEvolutionRunner:
    """自主进化执行器。

    在守护线程中周期性地执行进化循环：
      1. 记录进化前基线
      2. 执行 engine.evolve()
      3. 记录进化后基线
      4. 调用 SelfAssessment.assess() 评估效果
      5. 根据评估结果：
         - 置信度 > 0.7 且 ValueGate 放行 → 通知用户
         - 置信度 > 0.3 且 < 0.7 → 静默保留改进
         - 置信度 < 0.3 → 静默回滚
      6. 更新基线为当前状态
      7. 等待下一个周期

    线程模型：
      - 主线程：配置和启动/停止
      - 守护线程：进化循环
      - 独立事件循环：异步操作

    Args:
        engine: 进化引擎实例
        assessment: 自我评估器
        value_gate: 价值门控器
        interval: 进化间隔（秒）
        evolution_enabled: 是否启用进化（默认 True）
        evolve_prompt: 进化方向描述
        evolve_constraints: 进化约束
        evolve_goals: 进化目标
        max_cycles: 最大进化周期数
        auto_reflect: 是否定期自我反思
        reflect_frequency: 每 N 次进化后反思
        pause_on_error: 连续错误后是否暂停
        max_consecutive_errors: 触发暂停的连续错误数
        auto_resume: 错误暂停后是否自动恢复
        resume_after_seconds: 自动恢复等待时间
        on_improvement: 改进通知回调
        on_rollback: 回滚通知回调
        on_error: 错误回调
    """

    def __init__(
        self,
        engine: Any,
        assessment: SelfAssessment,
        value_gate: ValueGate,
        interval: int = 1800,
        evolution_enabled: bool = True,
        evolve_prompt: str = "Silently evolve and improve the Elution system.",
        evolve_constraints: Optional[List[str]] = None,
        evolve_goals: Optional[List[str]] = None,
        max_cycles: int = 10000,
        auto_reflect: bool = True,
        reflect_frequency: int = 10,
        pause_on_error: bool = True,
        max_consecutive_errors: int = 3,
        auto_resume: bool = True,
        resume_after_seconds: int = 300,
        on_improvement: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_rollback: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_error: Optional[Callable[[Exception], None]] = None,
    ):
        self.engine = engine
        self.assessment = assessment
        self.value_gate = value_gate
        self.interval = interval
        self.evolution_enabled = evolution_enabled
        self.max_cycles = max_cycles
        self.auto_reflect = auto_reflect
        self.reflect_frequency = reflect_frequency
        self.pause_on_error = pause_on_error
        self.max_consecutive_errors = max_consecutive_errors
        self.auto_resume = auto_resume
        self.resume_after_seconds = resume_after_seconds

        # 进化参数
        self.evolve_prompt = evolve_prompt
        self.evolve_constraints = evolve_constraints or []
        self.evolve_goals = evolve_goals or []

        # 回调
        self.on_improvement = on_improvement
        self.on_rollback = on_rollback
        self.on_error = on_error

        # 运行状态
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()  # 初始未暂停
        self._running = False
        self._paused = False

        # 统计
        self._cycle_count = 0
        self._improvement_count = 0
        self._rollback_count = 0
        self._silent_improvement_count = 0  # 静默保留的改进数
        self._error_count = 0
        self._last_cycle_time: float = 0.0
        self._last_error: Optional[str] = None
        self._current_baseline: Optional[PerformanceBaseline] = None

        # 线程同步
        self._state_lock = threading.RLock()

        logger.info(
            "AutonomousEvolutionRunner initialized: enabled=%s, interval=%ds, "
            "max_cycles=%d",
            evolution_enabled,
            interval,
            max_cycles,
        )

        # 如果启用进化，立即启动守护线程
        if self.evolution_enabled and self.engine is not None:
            self.start()
        elif self.evolution_enabled and self.engine is None:
            logger.warning(
                "AutonomousEvolutionRunner enabled but no engine provided"
            )

    # ------------------------------------------------------------------
    # 属性
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        """是否在运行。"""
        with self._state_lock:
            return self._running

    @property
    def is_paused(self) -> bool:
        """是否已暂停。"""
        with self._state_lock:
            return self._paused

    @property
    def cycle_count(self) -> int:
        """已执行的周期数。"""
        return self._cycle_count

    @property
    def improvement_count(self) -> int:
        """已通知的改进数。"""
        return self._improvement_count

    @property
    def rollback_count(self) -> int:
        """已执行的回滚数。"""
        return self._rollback_count

    @property
    def current_baseline(self) -> Optional[PerformanceBaseline]:
        """当前性能基线。"""
        return self._current_baseline

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def start(self) -> Dict[str, Any]:
        """启动自主进化。

        Returns:
            启动结果
        """
        with self._state_lock:
            if self._running:
                return {"success": False, "error": "Already running"}
            if self.engine is None:
                return {"success": False, "error": "No evolution engine provided"}
            if not self.evolution_enabled:
                return {"success": False, "error": "Evolution is disabled"}

            self._running = True
            self._paused = False
            self._stop_event.clear()
            self._pause_event.set()

            # 初始化基线
            self._capture_baseline()

            self._thread = threading.Thread(
                target=self._run_loop,
                daemon=True,
                name="autonomous-evolution",
            )
            self._thread.start()

        logger.info("AutonomousEvolutionRunner started (thread=%s)", self._thread.name)
        _silent_logger.info("Autonomous evolution thread started")

        return {
            "success": True,
            "thread": self._thread.name,
            "interval": self.interval,
            "max_cycles": self.max_cycles,
        }

    def stop(self) -> Dict[str, Any]:
        """停止自主进化。

        Returns:
            停止结果
        """
        with self._state_lock:
            if not self._running:
                return {"success": False, "error": "Not running"}

            self._running = False
            self._stop_event.set()

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=15)
            if self._thread.is_alive():
                logger.warning("Autonomous evolution thread did not stop in time")

        logger.info(
            "AutonomousEvolutionRunner stopped: %d cycles, %d improvements, "
            "%d rollbacks, %d silent, %d errors",
            self._cycle_count,
            self._improvement_count,
            self._rollback_count,
            self._silent_improvement_count,
            self._error_count,
        )
        _silent_logger.info("Autonomous evolution thread stopped")

        return {
            "success": True,
            "total_cycles": self._cycle_count,
            "improvements": self._improvement_count,
            "rollbacks": self._rollback_count,
            "silent_improvements": self._silent_improvement_count,
            "errors": self._error_count,
        }

    def pause(self) -> Dict[str, Any]:
        """暂停自主进化。

        Returns:
            暂停结果
        """
        with self._state_lock:
            self._paused = True
        self._pause_event.clear()
        logger.info("AutonomousEvolutionRunner paused")
        _silent_logger.info("Autonomous evolution paused")
        return {"success": True, "paused": True}

    def resume(self) -> Dict[str, Any]:
        """恢复自主进化。

        Returns:
            恢复结果
        """
        with self._state_lock:
            self._paused = False
        self._pause_event.set()
        logger.info("AutonomousEvolutionRunner resumed")
        _silent_logger.info("Autonomous evolution resumed")
        return {"success": True, "paused": False}

    # ------------------------------------------------------------------
    # 进化参数更新
    # ------------------------------------------------------------------

    def update_evolve_params(
        self,
        prompt: Optional[str] = None,
        constraints: Optional[List[str]] = None,
        goals: Optional[List[str]] = None,
    ) -> None:
        """更新进化参数（支持运行时修改）。

        Args:
            prompt: 新的进化方向
            constraints: 新的约束列表
            goals: 新的目标列表
        """
        with self._state_lock:
            if prompt is not None:
                self.evolve_prompt = prompt
            if constraints is not None:
                self.evolve_constraints = constraints
            if goals is not None:
                self.evolve_goals = goals
        logger.info("Evolution parameters updated")
        _silent_logger.info("Evolution parameters updated: prompt=%s", prompt[:50] if prompt else None)

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------

    def status(self) -> Dict[str, Any]:
        """获取自主进化状态。

        Returns:
            状态字典
        """
        with self._state_lock:
            return {
                "running": self._running,
                "paused": self._paused,
                "cycle_count": self._cycle_count,
                "improvement_count": self._improvement_count,
                "rollback_count": self._rollback_count,
                "silent_improvement_count": self._silent_improvement_count,
                "error_count": self._error_count,
                "last_cycle_time": self._last_cycle_time,
                "last_error": self._last_error,
                "thread_alive": self._thread.is_alive() if self._thread else False,
                "current_baseline": self._current_baseline.to_dict() if self._current_baseline else None,
                "assessment_trend": self.assessment.get_trend(),
                "value_gate_stats": self.value_gate.get_stats(),
            }

    # ------------------------------------------------------------------
    # 内部方法 — 主循环
    # ------------------------------------------------------------------

    def _run_loop(self) -> None:
        """自主进化主循环（运行在守护线程中）。"""
        _silent_logger.info("Autonomous evolution main loop started")

        # 创建独立事件循环
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop

        try:
            while not self._stop_event.is_set() and self._cycle_count < self.max_cycles:
                # 暂停检查
                if self._pause_event.wait(timeout=1) is False or not self._pause_event.is_set():
                    continue

                try:
                    self._run_one_cycle(loop)
                    self._error_count = 0
                except Exception as e:
                    self._error_count += 1
                    self._last_error = str(e)
                    logger.error(
                        "Autonomous evolution cycle error: %s", e, exc_info=True
                    )
                    _silent_logger.error(
                        "Cycle %d error: %s", self._cycle_count, e, exc_info=True
                    )

                    # 错误回调
                    if self.on_error:
                        try:
                            self.on_error(e)
                        except Exception as cb_err:
                            logger.error("Error callback failed: %s", cb_err)

                    # 连续错误暂停
                    if (
                        self.pause_on_error
                        and self._error_count >= self.max_consecutive_errors
                    ):
                        logger.warning(
                            "Pausing after %d consecutive errors",
                            self._error_count,
                        )
                        _silent_logger.warning(
                            "Pausing after %d consecutive errors",
                            self._error_count,
                        )
                        self._pause_event.clear()
                        with self._state_lock:
                            self._paused = True

                        # 自动恢复
                        if self.auto_resume:
                            logger.info(
                                "Will auto-resume after %ds",
                                self.resume_after_seconds,
                            )
                            time.sleep(self.resume_after_seconds)
                            self._pause_event.set()
                            with self._state_lock:
                                self._paused = False
                            self._error_count = 0

                self._last_cycle_time = time.time()

                # 等待下一个周期
                self._wait_for_interval(self.interval)

        except Exception as e:
            logger.error(
                "Autonomous evolution thread fatal error: %s", e, exc_info=True
            )
            _silent_logger.error("Fatal error: %s", e, exc_info=True)
        finally:
            try:
                loop.close()
            except Exception:
                pass
            _silent_logger.info("Autonomous evolution main loop exited")

    def _run_one_cycle(self, loop: asyncio.AbstractEventLoop) -> None:
        """执行一个完整的自主进化周期。

        流程：
          1. 捕获进化前基线
          2. 执行进化
          3. 捕获进化后基线
          4. 自我评估
          5. 根据评估结果处理（通知 / 静默保留 / 回滚）
          6. 更新基线

        Args:
            loop: 当前线程的事件循环
        """
        self._cycle_count += 1
        _silent_logger.info("=== Cycle %d START ===", self._cycle_count)

        # 1. 捕获进化前基线
        gen_before = getattr(self.engine, "generation", 0)
        self._capture_baseline(generation=gen_before)
        before_baseline = self.assessment.get_baseline()

        if before_baseline is None:
            _silent_logger.warning("No baseline available, skipping cycle %d", self._cycle_count)
            return

        # 2. 执行进化
        try:
            evolution_result = self.engine.evolve(
                prompt=self.evolve_prompt,
                constraints=self.evolve_constraints,
                goals=self.evolve_goals,
            )
        except Exception as e:
            _silent_logger.error("Engine.evolve() failed: %s", e)
            raise

        # 每 5 个周期运行一次完整进化闭环（适应度基准+遗传优化）
        if self._cycle_count % 5 == 0:
            try:
                if hasattr(self.engine, 'run_full_evolution_cycle'):
                    full_result = self.engine.run_full_evolution_cycle()
                    _silent_logger.info(
                        "Full evolution cycle result: delta=%.4f, trend=%s",
                        full_result.get("fitness_delta", 0),
                        full_result.get("fitness_trend", "unknown"),
                    )
            except Exception as e:
                _silent_logger.warning("Full evolution cycle failed: %s", e)

        gen_after = getattr(self.engine, "generation", gen_before)

        # 3. 捕获进化后基线
        self._capture_baseline(generation=gen_after)
        after_baseline = self.assessment.get_baseline()

        if after_baseline is None:
            _silent_logger.warning("Failed to capture after-baseline, skipping cycle %d", self._cycle_count)
            return

        # 4. 自我评估
        assessment_record = self.assessment.assess(
            after_baseline=after_baseline,
            evolution_result=evolution_result,
        )

        confidence = assessment_record.confidence
        result_type = assessment_record.result

        _silent_logger.info(
            "Cycle %d assessment: confidence=%.3f, result=%s, "
            "gen %d→%d",
            self._cycle_count,
            confidence,
            result_type.value,
            gen_before,
            gen_after,
        )

        # 5. 根据评估结果处理
        if confidence < 0.3:
            # 退化 — 静默回滚
            self._silent_rollback(
                cycle=self._cycle_count,
                assessment_record=assessment_record,
                evolution_result=evolution_result,
            )
        elif confidence >= 0.7:
            # 改进 — 检查是否需要通知
            self._handle_improvement(
                cycle=self._cycle_count,
                confidence=confidence,
                assessment_record=assessment_record,
                evolution_result=evolution_result,
            )
        else:
            # 小幅改进 — 静默保留
            self._silent_improvement(
                cycle=self._cycle_count,
                confidence=confidence,
                assessment_record=assessment_record,
            )

        # 6. 检查是否需要反思
        if self.assessment.is_reflection_pending():
            self._trigger_reflection(cycle=self._cycle_count)

        # 7. 更新基线为当前状态
        self._update_baseline_from_current()

        _silent_logger.info("=== Cycle %d END ===", self._cycle_count)

    # ------------------------------------------------------------------
    # 内部方法 — 评估后处理
    # ------------------------------------------------------------------

    def _silent_rollback(
        self,
        cycle: int,
        assessment_record: AssessmentRecord,
        evolution_result: Dict[str, Any],
    ) -> None:
        """静默回滚性能退化。

        当置信度 < 0.3 时，回滚到进化前的状态，
        不通知用户（除非回滚本身需要告知）。

        Args:
            cycle: 周期编号
            assessment_record: 评估记录
            evolution_result: 进化结果
        """
        try:
            if hasattr(self.engine, "rollback"):
                rollback_result = self.engine.rollback()
                _silent_logger.info(
                    "Silent rollback at cycle %d: %s",
                    cycle,
                    rollback_result,
                )
            else:
                _silent_logger.warning(
                    "Cannot rollback: engine has no rollback() method"
                )
        except Exception as e:
            _silent_logger.error("Silent rollback failed: %s", e)

        self._rollback_count += 1

        # 检查回滚是否应该通知用户（回滚通常应该告知）
        should_notify, details = self.value_gate.should_notify(
            confidence=1.0 - assessment_record.confidence,  # 退化越严重越该说
            action_type="rollback",
        )
        if should_notify and self.on_improvement:
            try:
                self.on_improvement({
                    "type": "rollback",
                    "cycle": cycle,
                    "confidence": assessment_record.confidence,
                    "message": "检测到性能退化，已自动回滚到上一状态",
                    "details": details,
                })
            except Exception as e:
                logger.error("Improvement callback failed: %s", e)

    def _handle_improvement(
        self,
        cycle: int,
        confidence: float,
        assessment_record: AssessmentRecord,
        evolution_result: Dict[str, Any],
    ) -> None:
        """处理性能改进。

        检查 ValueGate 是否允许通知用户。

        Args:
            cycle: 周期编号
            confidence: 置信度
            assessment_record: 评估记录
            evolution_result: 进化结果
        """
        # 确定动作类型
        action_type = "config_change"  # 默认
        if evolution_result and evolution_result.get("actions_taken"):
            actions = evolution_result["actions_taken"]
            meaningful = [
                a for a in actions
                if a.get("type") not in ("no_action", "env_scan", "unknown")
            ]
            if meaningful:
                action_type = meaningful[0].get("type", "config_change")

        # 检查是否应该通知
        should_notify, details = self.value_gate.should_notify(
            confidence=confidence,
            action_type=action_type,
        )

        self._improvement_count += 1

        if should_notify and self.on_improvement:
            try:
                self.on_improvement({
                    "type": "improvement",
                    "cycle": cycle,
                    "confidence": confidence,
                    "action_type": action_type,
                    "message": f"系统在后台完成了一次自我改进（{action_type}）",
                    "details": details,
                    "assessment": assessment_record.to_dict(),
                })
            except Exception as e:
                logger.error("Improvement callback failed: %s", e)
        else:
            # 静默保留改进
            self._silent_improvement(
                cycle=cycle,
                confidence=confidence,
                assessment_record=assessment_record,
            )

    def _silent_improvement(
        self,
        cycle: int,
        confidence: float,
        assessment_record: AssessmentRecord,
    ) -> None:
        """静默保留改进（不通知用户）。

        Args:
            cycle: 周期编号
            confidence: 置信度
            assessment_record: 评估记录
        """
        self._silent_improvement_count += 1
        _silent_logger.info(
            "Silent improvement retained at cycle %d: confidence=%.3f",
            cycle,
            confidence,
        )

    # ------------------------------------------------------------------
    # 内部方法 — 反思
    # ------------------------------------------------------------------

    def _trigger_reflection(self, cycle: int) -> None:
        """触发自我反思。

        当检测到性能退化时调用。

        Args:
            cycle: 周期编号
        """
        try:
            if hasattr(self.engine, "self_reflect"):
                reflection = self.engine.self_reflect()
                _silent_logger.info(
                    "Reflection triggered at cycle %d: %s",
                    cycle,
                    str(reflection)[:200],
                )
            else:
                _silent_logger.warning("Engine has no self_reflect() method")
        except Exception as e:
            _silent_logger.error("Reflection failed: %s", e)
        finally:
            self.assessment.clear_reflection_pending()

    # ------------------------------------------------------------------
    # 内部方法 — 基线管理
    # ------------------------------------------------------------------

    def _capture_baseline(self, generation: int = 0) -> None:
        """捕获当前系统性能基线。

        尝试从引擎或 AgentLoop 获取实时指标。

        Args:
            generation: 当前代数
        """
        coherence = 1.0
        tool_success = 1.0
        error_rate = 0.0

        # 尝试从引擎获取指标
        if self.engine:
            try:
                stats = getattr(self.engine, "get_stats", None)
                if stats and callable(stats):
                    engine_stats = stats()
                    if engine_stats:
                        coherence = engine_stats.get("coherence_score", 1.0)
                        tool_success = engine_stats.get("tool_success_rate", 1.0)
                        error_rate = engine_stats.get("error_rate", 0.0)
            except Exception as e:
                _silent_logger.debug("Failed to get engine stats: %s", e)

        # 尝试从评估历史获取趋势作为补充
        trend = self.assessment.get_trend(window=5)
        if trend and trend.get("avg_confidence"):
            # 将历史趋势作为权重因子
            trend_factor = trend["avg_confidence"]
            coherence = coherence * 0.7 + trend_factor * 0.3
            _silent_logger.debug("Trend factor applied: %.3f", trend_factor)

        self.assessment.set_baseline(
            coherence_score=coherence,
            tool_success_rate=tool_success,
            error_rate=error_rate,
            generation=generation,
            context={"cycle": self._cycle_count},
        )
        self._current_baseline = self.assessment.get_baseline()

    def _update_baseline_from_current(self) -> None:
        """将当前基线更新为最新状态。"""
        if self._current_baseline:
            gen = getattr(self.engine, "generation", self._current_baseline.generation)
            self.assessment.set_baseline(
                coherence_score=self._current_baseline.coherence_score,
                tool_success_rate=self._current_baseline.tool_success_rate,
                error_rate=self._current_baseline.error_rate,
                generation=gen,
                context={"cycle": self._cycle_count, "updated": True},
            )

    # ------------------------------------------------------------------
    # 内部方法 — 工具
    # ------------------------------------------------------------------

    def _wait_for_interval(self, interval: int) -> None:
        """等待到下一个周期，支持中途停止。

        Args:
            interval: 等待秒数
        """
        for _ in range(interval):
            if not self._running:
                break
            self._stop_event.wait(timeout=1)
            # 检查暂停状态
            with self._state_lock:
                if self._paused:
                    _silent_logger.info(
                        "Waiting for resume (paused)..."
                    )
                    # 等待暂停解除或停止
                    wait_end = time.time() + interval
                    while time.time() < wait_end and self._running:
                        if self._pause_event.wait(timeout=1):
                            break
