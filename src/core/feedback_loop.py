"""Elution 反馈回路模块。

实现用户风格反馈采集、经验积累、风格自适应、以及回复质量跟踪的闭环机制。

模块架构:
  - FeedbackLoop: 从对话消息中捕获显式/隐式反馈，维护风格画像
  - ExperienceAccumulator: 记录成功问题求解模式，相似问题推荐已验证方案
  - StyleAdapter: 根据风格画像动态调整系统提示，支持多项目风格
  - ResponseQualityTracker: 评分每轮回复质量，质量下降时触发自我反思

设计原则:
  1. 所有状态读写均线程安全 (threading.Lock)
  2. 数据持久化路径: ~/.elution/
  3. 中文文档 + 英文命名 (与现有代码风格一致)
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ============================================================================
# 枚举与常量
# ============================================================================

class FeedbackPolarity(Enum):
    """反馈极性。"""
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"

class FeedbackType(Enum):
    """反馈来源类型。"""
    EXPLICIT = "explicit"   # 用户直接表达的偏好/批评
    IMPLICIT = "implicit"   # 从行为模式推导的偏好

class StyleDimension(Enum):
    """风格维度 — 用于映射用户反馈到具体行为。"""
    VERBOSITY = "verbosity"          # 冗长度 (简洁 vs 详尽)
    TECHNICAL_DEPTH = "technical_depth"  # 技术深度 (入门 vs 深入)
    CODE_STYLE = "code_style"        # 代码风格 (偏好/格式)
    LANGUAGE = "language"            # 回复语言
    TONE = "tone"                    # 语气 (正式 vs 轻松)

class ResponseType(Enum):
    """回复类型 — 用于分类质量跟踪。"""
    CODE_GENERATION = "code_generation"
    EXPLANATION = "explanation"
    DEBUGGING = "debugging"
    RESEARCH = "research"
    PLANNING = "planning"
    CHAT = "chat"
    OTHER = "other"

class UserFollowUp(Enum):
    """用户对回复的后续行为。"""
    POSITIVE_FOLLOWUP = "positive_followup"     # 用户表示满意 / 继续推进
    CLARIFICATION = "clarification"             # 用户要求澄清
    CORRECTION = "correction"                   # 用户纠正代理
    REPHRASE_REQUEST = "rephrase_request"       # 用户要求重述
    IGNORE = "ignore"                           # 用户未继续相关话题

# 显式反馈关键词映射 (中文为主，兼顾英文)
_EXPLICIT_FEEDBACK_MAP: Dict[str, Dict[StyleDimension, Tuple[float, float]]] = {
    # (positive_value, negative_value): 正反馈增加维度值, 负反馈降低
    # 冗长相关
    "太冗长": {StyleDimension.VERBOSITY: (-1.0, 0.0)},
    "太啰嗦": {StyleDimension.VERBOSITY: (-1.0, 0.0)},
    "太长了": {StyleDimension.VERBOSITY: (-1.0, 0.0)},
    "冗长了": {StyleDimension.VERBOSITY: (-1.0, 0.0)},
    "啰嗦": {StyleDimension.VERBOSITY: (-0.8, 0.0)},
    "简洁点": {StyleDimension.VERBOSITY: (-0.8, 0.0)},
    "简单点": {StyleDimension.VERBOSITY: (-0.8, 0.0)},
    # 不够详细
    "不够详细": {StyleDimension.VERBOSITY: (1.0, 0.0), StyleDimension.TECHNICAL_DEPTH: (0.5, 0.0)},
    "再详细点": {StyleDimension.VERBOSITY: (1.0, 0.0)},
    "展开说说": {StyleDimension.VERBOSITY: (1.0, 0.0)},
    "说详细点": {StyleDimension.VERBOSITY: (1.0, 0.0)},
    "太简单了": {StyleDimension.VERBOSITY: (0.8, 0.0), StyleDimension.TECHNICAL_DEPTH: (0.5, 0.0)},
    "太简略": {StyleDimension.VERBOSITY: (0.8, 0.0)},
    # 技术深度
    "太深了": {StyleDimension.TECHNICAL_DEPTH: (0.0, -0.8)},
    "太专业了": {StyleDimension.TECHNICAL_DEPTH: (0.0, -0.8)},
    "说人话": {StyleDimension.TECHNICAL_DEPTH: (0.0, -1.0)},
    "再深入": {StyleDimension.TECHNICAL_DEPTH: (0.8, 0.0)},
    "深入点": {StyleDimension.TECHNICAL_DEPTH: (0.8, 0.0)},
    # 风格保持
    "保持这个风格": {StyleDimension.TONE: (0.5, 0.0)},
    "就按这个来": {StyleDimension.TONE: (0.5, 0.0)},
    "很好": {StyleDimension.TONE: (0.3, 0.0)},
    "不错": {StyleDimension.TONE: (0.3, 0.0)},
    "完美": {StyleDimension.TONE: (0.6, 0.0)},
    # 否定反馈
    "不对": {StyleDimension.TONE: (0.0, -0.5)},
    "错了": {StyleDimension.TONE: (0.0, -0.5)},
    "不是这样": {StyleDimension.TONE: (0.0, -0.5)},
    "你理解错了": {StyleDimension.TECHNICAL_DEPTH: (0.0, -0.3)},
    # 代码风格
    "用 Python": {StyleDimension.CODE_STYLE: (0.0, 0.0), StyleDimension.LANGUAGE: (0.0, 0.0)},
    "不要注释": {StyleDimension.CODE_STYLE: (0.0, -0.5)},
    "加注释": {StyleDimension.CODE_STYLE: (0.5, 0.0)},
    "要详细注释": {StyleDimension.CODE_STYLE: (0.5, 0.0), StyleDimension.VERBOSITY: (0.3, 0.0)},
    # 语气
    "太正式了": {StyleDimension.TONE: (0.0, -0.5)},
    "轻松点": {StyleDimension.TONE: (0.5, 0.0)},
    "严肃点": {StyleDimension.TONE: (-0.5, 0.0)},
    "别那么严肃": {StyleDimension.TONE: (0.5, 0.0)},
    # 语言
    "用中文": {StyleDimension.LANGUAGE: (0.0, 0.0)},
    "用英文": {StyleDimension.LANGUAGE: (0.0, 0.0)},
    "中英双语": {StyleDimension.LANGUAGE: (0.0, 0.0)},
}

# 问题类型分类关键词
_PROBLEM_TYPE_KEYWORDS: Dict[str, List[str]] = {
    "code_generation": ["写", "实现", "创建", "生成", "开发", "build", "implement", "create"],
    "debugging": ["调试", "bug", "错误", "报错", "fix", "debug", "error", "问题"],
    "explanation": ["解释", "说明", "是什么", "为什么", "explain", "how", "what"],
    "research": ["搜索", "调研", "研究", "search", "research", "find"],
    "planning": ["规划", "计划", "设计", "plan", "design", "架构"],
}

# 风格漂移阈值
STYLE_DRIFT_THRESHOLD = 0.3
# 质量下降触发自我反思的阈值
QUALITY_REFLECTION_THRESHOLD = 0.4

# ============================================================================
# 数据模型
# ============================================================================

@dataclass
class StyleProfile:
    """风格画像 — 记录用户在各个风格维度上的偏好值。

    属性:
        verbosity: 冗长偏好, -1.0 (极简洁) ~ 1.0 (极详尽), 默认 0.0
        technical_depth: 技术深度偏好, -1.0 (入门) ~ 1.0 (深入), 默认 0.0
        code_style: 代码风格偏好, 自由值域
        language: 语言偏好, 自由值域
        tone: 语气偏好, -1.0 (轻松) ~ 1.0 (正式), 默认 0.0
        last_updated: 最后更新时间
        total_feedback_count: 累计反馈条数
        calibration_count: 校准次数 (风格漂移触发)
    """

    verbosity: float = 0.0
    technical_depth: float = 0.0
    code_style: float = 0.0
    language: float = 0.0
    tone: float = 0.0
    last_updated: Optional[str] = None
    total_feedback_count: int = 0
    calibration_count: int = 0

    def __post_init__(self) -> None:
        if self.last_updated is None:
            self.last_updated = datetime.now().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典。"""
        return {
            "verbosity": self.verbosity,
            "technical_depth": self.technical_depth,
            "code_style": self.code_style,
            "language": self.language,
            "tone": self.tone,
            "last_updated": self.last_updated,
            "total_feedback_count": self.total_feedback_count,
            "calibration_count": self.calibration_count,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> StyleProfile:
        """从字典反序列化。"""
        return cls(
            verbosity=float(data.get("verbosity", 0.0)),
            technical_depth=float(data.get("technical_depth", 0.0)),
            code_style=float(data.get("code_style", 0.0)),
            language=float(data.get("language", 0.0)),
            tone=float(data.get("tone", 0.0)),
            last_updated=data.get("last_updated"),
            total_feedback_count=int(data.get("total_feedback_count", 0)),
            calibration_count=int(data.get("calibration_count", 0)),
        )

    def clamp(self) -> None:
        """将各维度值约束在 [-1.0, 1.0] 范围内。"""
        for dim in ["verbosity", "technical_depth", "code_style", "language", "tone"]:
            value = getattr(self, dim)
            setattr(self, dim, max(-1.0, min(1.0, value)))

@dataclass
class ExperienceRecord:
    """经验记录 — 一次成功的问题求解模式。

    属性:
        problem_type: 问题类型
        approach: 采用的方法/策略描述
        success: 是否成功
        confidence: 置信度, 0.0 ~ 1.0 (随重复成功增长)
        success_count: 成功次数
        fail_count: 失败次数
        timestamp: 记录时间
    """

    problem_type: str
    approach: str
    success: bool
    confidence: float = 0.0
    success_count: int = 0
    fail_count: int = 0
    timestamp: Optional[str] = None

    def __post_init__(self) -> None:
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "problem_type": self.problem_type,
            "approach": self.approach,
            "success": self.success,
            "confidence": self.confidence,
            "success_count": self.success_count,
            "fail_count": self.fail_count,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ExperienceRecord:
        return cls(
            problem_type=data["problem_type"],
            approach=data["approach"],
            success=data["success"],
            confidence=float(data.get("confidence", 0.0)),
            success_count=int(data.get("success_count", 0)),
            fail_count=int(data.get("fail_count", 0)),
            timestamp=data.get("timestamp"),
        )

@dataclass
class ResponseQualityRecord:
    """单轮回复质量记录。

    属性:
        response_type: 回复类型
        user_followup: 用户后续行为
        score: 质量评分 (0.0 ~ 1.0)
        timestamp: 记录时间
        turn_index: 轮次索引
    """

    response_type: str
    user_followup: str
    score: float
    timestamp: Optional[str] = None
    turn_index: int = 0

    def __post_init__(self) -> None:
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "response_type": self.response_type,
            "user_followup": self.user_followup,
            "score": self.score,
            "timestamp": self.timestamp,
            "turn_index": self.turn_index,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ResponseQualityRecord:
        return cls(
            response_type=data["response_type"],
            user_followup=data["user_followup"],
            score=float(data["score"]),
            timestamp=data.get("timestamp"),
            turn_index=int(data.get("turn_index", 0)),
        )

# ============================================================================
# FeedbackLoop — 反馈采集与风格画像
# ============================================================================

class FeedbackLoop:
    """从对话消息中捕获用户反馈，维护并更新风格画像。

    支持两类反馈:
      - 显式反馈: 用户直接表达的偏好/批评 (如 "太冗长了", "保持这个风格")
      - 隐式反馈: 从行为模式推导 (如重复相似请求 = 偏好, 重复纠正 = 风格调整)

    线程安全: 所有状态变更均通过 threading.Lock 保护。
    持久化: 风格画像和反馈日志自动保存至 ~/.elution/style_profile.json

    Args:
        project_name: 项目名称, 不同项目可维护不同风格画像
        style_profile: 可选的初始风格画像, 不提供则使用默认值
        feedback_history_size: 保留的反馈历史记录最大条数
    """

    def __init__(
        self,
        project_name: str = "default",
        style_profile: Optional[StyleProfile] = None,
        feedback_history_size: int = 200,
    ):
        self.project_name = project_name
        self._lock = threading.Lock()
        self.feedback_history_size = feedback_history_size

        # 尝试从磁盘加载已有风格画像
        self.style_profile = self._load_style_profile(project_name) or (
            style_profile if style_profile is not None else StyleProfile()
        )

        # 反馈日志 (最近的 N 条)
        self.feedback_log: List[Dict[str, Any]] = []

        # 隐式反馈: 用户请求频率统计 (用于检测重复模式)
        self._request_counter: Counter[str] = Counter()
        self._correction_counter: Counter[str] = Counter()
        # 用户请求最近消息窗口 (用于隐式反馈分析)
        self._recent_messages: List[Tuple[str, str]] = []  # (user_msg, assistant_msg)

    # ------------------------------------------------------------------
    # 显式反馈采集
    # ------------------------------------------------------------------

    def capture_explicit_feedback(self, user_message: str) -> Optional[Dict[str, Any]]:
        """从用户消息中提取显式反馈并更新风格画像。

        扫描消息中的关键词,匹配到 _EXPLICIT_FEEDBACK_MAP 中的条目后,
        对对应风格维度施加调整。

        Args:
            user_message: 用户消息文本

        Returns:
            反馈解析结果字典 (包含匹配的维度调整), 无匹配则返回 None
        """
        with self._lock:
            adjustments: Dict[StyleDimension, float] = {}
            matched_phrases: List[str] = []

            for phrase, dim_adjustments in _EXPLICIT_FEEDBACK_MAP.items():
                if phrase in user_message:
                    matched_phrases.append(phrase)
                    for dim, (pos_delta, neg_delta) in dim_adjustments.items():
                        delta = pos_delta if self._is_positive_sentiment(user_message, phrase) else neg_delta
                        adjustments[dim] = adjustments.get(dim, 0.0) + delta

            # 如果匹配到任何短语, 更新画像
            if adjustments:
                self._apply_adjustments(adjustments)
                self.style_profile.total_feedback_count += 1
                self.style_profile.last_updated = datetime.now().isoformat()

                feedback_entry = {
                    "type": FeedbackType.EXPLICIT.value,
                    "message": user_message[:500],
                    "matched_phrases": matched_phrases,
                    "adjustments": {
                        dim.value: adj for dim, adj in adjustments.items()
                    },
                    "timestamp": datetime.now().isoformat(),
                }
                self.feedback_log.append(feedback_entry)
                self._trim_feedback_log()
                self._save_style_profile()

                logger.info(
                    "Explicit feedback captured from '%s': matched %s, adjustments=%s",
                    user_message[:60], matched_phrases, adjustments,
                )
                return feedback_entry

            return None

    def _is_positive_sentiment(self, message: str, phrase: str) -> bool:
        """判断消息中包含该短语时是正反馈还是负反馈。

        简单启发: 如果短语前有否定词则反转为负反馈。

        Args:
            message: 完整用户消息
            phrase: 匹配到的短语

        Returns:
            True 表示正反馈
        """
        negators = ["不", "没", "别", "不要", "别太", "少"]
        phrase_start = message.find(phrase)
        if phrase_start > 0:
            prefix = message[:phrase_start]
            for negator in negators:
                if negator in prefix[-6:]:
                    return False
        return True

    # ------------------------------------------------------------------
    # 隐式反馈采集
    # ------------------------------------------------------------------

    def record_interaction(self, user_message: str, assistant_response: str) -> None:
        """记录一次交互, 用于隐式反馈分析。

        Args:
            user_message: 用户消息
            assistant_response: 代理回复
        """
        with self._lock:
            self._recent_messages.append((user_message, assistant_response))
            # 保留最近的消息窗口
            if len(self._recent_messages) > 50:
                self._recent_messages = self._recent_messages[-25:]

            # 更新请求频率统计 (用于检测重复模式)
            self._request_counter[user_message] += 1

    def analyze_implicit_feedback(self) -> List[Dict[str, Any]]:
        """分析最近的交互, 从行为模式推导隐式反馈。

        检测两类隐式模式:
          1. 重复相似请求 — 表明用户对之前的回复不满意, 隐含偏好
          2. 重复纠正 — 表明当前风格偏离用户预期

        Returns:
            隐式反馈条目列表, 无检测则返回空列表
        """
        with self._lock:
            implicit_feedbacks: List[Dict[str, Any]] = []

            # 1. 重复请求检测
            for msg, count in self._request_counter.items():
                if count >= 3:  # 同一请求重复 3 次以上
                    # 判定为对当前回复方式不满
                    feedback_entry = {
                        "type": FeedbackType.IMPLICIT.value,
                        "pattern": "repeated_request",
                        "message": msg[:200],
                        "repeat_count": count,
                        "adjustment": {
                            "verbosity": -0.2,  # 可能回复太冗长, 用户重提
                            "technical_depth": 0.2,  # 可能需要更深入
                        },
                        "timestamp": datetime.now().isoformat(),
                    }
                    implicit_feedbacks.append(feedback_entry)
                    self._apply_adjustments({
                        StyleDimension.VERBOSITY: -0.2,
                        StyleDimension.TECHNICAL_DEPTH: 0.2,
                    })

            # 2. 连续纠正检测 — 用户连续修正代理的输出
            correction_streak = 0
            for user_msg, _ in reversed(self._recent_messages):
                if any(kw in user_msg for kw in ["不对", "错了", "不是这样", "应该是", "更正", "纠正"]):
                    correction_streak += 1
                    if correction_streak >= 2:
                        feedback_entry = {
                            "type": FeedbackType.IMPLICIT.value,
                            "pattern": "consecutive_corrections",
                            "message": user_msg[:200],
                            "correction_streak": correction_streak,
                            "adjustment": {
                                "technical_depth": -0.3,
                                "tone": -0.2,
                            },
                            "timestamp": datetime.now().isoformat(),
                        }
                        implicit_feedbacks.append(feedback_entry)
                        self._apply_adjustments({
                            StyleDimension.TECHNICAL_DEPTH: -0.3,
                            StyleDimension.TONE: -0.2,
                        })
                        break
                else:
                    correction_streak = 0

            # 保存画像变更
            if implicit_feedbacks:
                self.style_profile.last_updated = datetime.now().isoformat()
                self.style_profile.total_feedback_count += len(implicit_feedbacks)
                self._save_style_profile()
                for entry in implicit_feedbacks:
                    self.feedback_log.append(entry)
                self._trim_feedback_log()

            return implicit_feedbacks

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _apply_adjustments(self, adjustments: Dict[StyleDimension, float]) -> None:
        """将维度调整应用到风格画像。

        Args:
            adjustments: 维度 -> 调整值 的映射
        """
        for dim, delta in adjustments.items():
            attr_name = dim.value
            current_value = getattr(self.style_profile, attr_name, 0.0)
            setattr(self.style_profile, attr_name, current_value + delta)

    def _trim_feedback_log(self) -> None:
        """修剪反馈日志, 保留最近 feedback_history_size 条。"""
        if len(self.feedback_log) > self.feedback_history_size:
            self.feedback_log = self.feedback_log[-self.feedback_history_size:]

    def _get_style_profile_path(self) -> Path:
        """返回风格画像持久化路径。"""
        base = Path.home() / ".elution"
        base.mkdir(parents=True, exist_ok=True)
        safe_name = self.project_name.replace(" ", "_").lower()
        return base / f"style_profile_{safe_name}.json"

    def _load_style_profile(self, project_name: str) -> Optional[StyleProfile]:
        """从磁盘加载风格画像。

        Args:
            project_name: 项目名称

        Returns:
            加载到的 StyleProfile, 文件不存在或损坏时返回 None
        """
        path = self._get_style_profile_path()
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return StyleProfile.from_dict(data)
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning("Failed to load style profile from %s: %s", path, e)
            return None

    def _save_style_profile(self) -> None:
        """将风格画像持久化到磁盘。"""
        try:
            path = self._get_style_profile_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.style_profile.to_dict(), f, ensure_ascii=False, indent=2)
        except OSError as e:
            logger.error("Failed to save style profile to %s: %s", path, e)

    def get_style_profile(self) -> StyleProfile:
        """获取当前风格画像 (线程安全, 返回副本)。"""
        with self._lock:
            data = self.style_profile.to_dict()
            return StyleProfile.from_dict(data)

    def get_feedback_log(self, limit: int = 50) -> List[Dict[str, Any]]:
        """获取反馈日志 (最近的 limit 条)。

        Args:
            limit: 返回条数上限

        Returns:
            反馈日志列表
        """
        with self._lock:
            return list(self.feedback_log[-limit:])

    def reset(self, project_name: Optional[str] = None) -> None:
        """重置反馈回路状态。

        Args:
            project_name: 可选, 重置为指定项目的默认画像
        """
        with self._lock:
            if project_name is not None:
                self.project_name = project_name
            self.style_profile = StyleProfile()
            self.feedback_log.clear()
            self._request_counter.clear()
            self._correction_counter.clear()
            self._recent_messages.clear()
            self._save_style_profile()

# ============================================================================
# ExperienceAccumulator — 经验积累
# ============================================================================

class ExperienceAccumulator:
    """记录成功的问题求解模式, 相似问题出现时推荐已验证方案。

    每条经验记录包含:
      - problem_type: 问题类型
      - approach: 采用的方法/策略
      - success: 是否成功
      - confidence: 置信度 (0.0 ~ 1.0, 随重复成功增长)

    线程安全: 所有状态变更均通过 threading.Lock 保护。
    持久化: 经验记录自动保存至 ~/.elution/experience.json

    Args:
        max_records: 保留的经验记录最大条数
        similarity_threshold: 相似性阈值 (0.0 ~ 1.0), 低于此值不认为相似
    """

    def __init__(
        self,
        max_records: int = 500,
        similarity_threshold: float = 0.6,
    ):
        self._lock = threading.Lock()
        self.max_records = max_records
        self.similarity_threshold = similarity_threshold

        # 经验记录
        self._records: List[ExperienceRecord] = self._load_records()

    # ------------------------------------------------------------------
    # 经验记录
    # ------------------------------------------------------------------

    def record(
        self,
        problem_type: str,
        approach: str,
        success: bool,
    ) -> ExperienceRecord:
        """记录一次问题求解经验。

        如果已存在相同 (problem_type, approach) 的记录, 则更新其统计;
        否则创建新记录。

        Args:
            problem_type: 问题类型描述
            approach: 采用的方法/策略描述
            success: 是否成功

        Returns:
            更新后的经验记录
        """
        with self._lock:
            # 查找是否已存在相同模式的记录
            existing = self._find_existing(problem_type, approach)

            if existing is not None:
                # 更新统计
                if success:
                    existing.success_count += 1
                else:
                    existing.fail_count += 1
                existing.confidence = self._compute_confidence(existing.success_count, existing.fail_count)
                existing.success = success
                existing.timestamp = datetime.now().isoformat()
            else:
                # 创建新记录
                record = ExperienceRecord(
                    problem_type=problem_type,
                    approach=approach,
                    success=success,
                    confidence=self._compute_confidence(
                        1 if success else 0,
                        0 if success else 1,
                    ),
                    success_count=1 if success else 0,
                    fail_count=0 if success else 1,
                )
                self._records.append(record)
                existing = record

            # 修剪记录列表
            if len(self._records) > self.max_records:
                # 移除最旧且置信度最低的经验
                self._records.sort(key=lambda r: (r.confidence, r.timestamp or ""))
                self._records = self._records[-self.max_records:]

            self._save_records()
            logger.debug(
                "Experience recorded: type='%s', approach='%s', success=%s, confidence=%.3f",
                problem_type, approach[:60], success, existing.confidence,
            )
            return existing

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[ExperienceRecord, float]]:
        """根据查询检索相关经验。

        使用简单的关键词重叠计算相似性, 按置信度加权排序。

        Args:
            query: 用户查询文本
            top_k: 返回的顶部结果数量

        Returns:
            (经验记录, 相似性得分) 的排序列表, 相似性得分在 [0.0, 1.0]
        """
        with self._lock:
            scores: List[Tuple[ExperienceRecord, float]] = []

            query_keywords = set(self._extract_keywords(query))
            query_problem_type = self._classify_problem(query)

            for record in self._records:
                if not record.success:
                    continue  # 只返回成功经验

                # 计算相似性
                problem_type_match = 1.0 if record.problem_type == query_problem_type else 0.3
                approach_match = self._keyword_overlap(query_keywords, set(self._extract_keywords(record.approach)))

                # 综合相似性得分
                similarity = 0.6 * problem_type_match + 0.4 * approach_match

                if similarity >= self.similarity_threshold:
                    # 按置信度加权
                    weighted_score = similarity * (0.5 + 0.5 * record.confidence)
                    scores.append((record, round(weighted_score, 4)))

            # 按加权得分降序
            scores.sort(key=lambda x: x[1], reverse=True)
            return scores[:top_k]

    def suggest_approach(self, query: str) -> Optional[str]:
        """根据查询建议最可信的方法。

        Args:
            query: 用户查询文本

        Returns:
            建议的方法描述, 无合适经验时返回 None
        """
        results = self.retrieve(query, top_k=1)
        if results:
            record, score = results[0]
            if score >= self.similarity_threshold:
                return record.approach
        return None

    # ------------------------------------------------------------------
    # 统计与查询
    # ------------------------------------------------------------------

    def get_stats(self) -> Dict[str, Any]:
        """获取经验积累统计。

        Returns:
            统计信息字典
        """
        with self._lock:
            successful = sum(1 for r in self._records if r.success)
            by_type: Dict[str, int] = defaultdict(int)
            for r in self._records:
                by_type[r.problem_type] += 1

            return {
                "total_records": len(self._records),
                "successful_records": successful,
                "failure_records": len(self._records) - successful,
                "by_problem_type": dict(by_type),
                "avg_confidence": (
                    sum(r.confidence for r in self._records) / len(self._records)
                    if self._records else 0.0
                ),
            }

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _find_existing(
        self, problem_type: str, approach: str
    ) -> Optional[ExperienceRecord]:
        """查找已存在的相同 (problem_type, approach) 记录。

        Args:
            problem_type: 问题类型
            approach: 方法描述

        Returns:
            找到的记录, 不存在则返回 None
        """
        for r in self._records:
            if r.problem_type == problem_type and r.approach == approach:
                return r
        return None

    def _compute_confidence(self, success_count: int, fail_count: int) -> float:
        """基于成功/失败次数计算置信度。

        使用 Laplace smoothing: (success_count + 1) / (total_count + 2)

        Args:
            success_count: 成功次数
            fail_count: 失败次数

        Returns:
            置信度, 范围 [0.0, 1.0]
        """
        total = success_count + fail_count
        return (success_count + 1) / (total + 2)

    def _keyword_overlap(self, set_a: set, set_b: set) -> float:
        """计算两个关键词集合的重叠比例 (Jaccard 相似度)。

        Args:
            set_a: 第一个集合
            set_b: 第二个集合

        Returns:
            Jaccard 相似度, 范围 [0.0, 1.0]
        """
        if not set_a and not set_b:
            return 1.0
        intersection = set_a & set_b
        union = set_a | set_b
        return len(intersection) / len(union) if union else 0.0

    def _extract_keywords(self, text: str) -> List[str]:
        """从文本中提取关键词。

        简单实现: 移除标点、停用词后分词。

        Args:
            text: 输入文本

        Returns:
            关键词列表
        """
        # 简单分词: 按空格和中文分词
        tokens = re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z]+', text.lower())
        # 移除短词 (< 2 chars for Chinese, < 3 for English)
        filtered = [
            t for t in tokens
            if (len(t) >= 2 and '\u4e00' <= t[0]) or (len(t) >= 3 and t[0].isascii())
        ]
        return filtered

    def _classify_problem(self, text: str) -> str:
        """对问题文本进行分类。

        Args:
            text: 问题文本

        Returns:
            问题类型标签
        """
        text_lower = text.lower()
        best_type = "other"
        best_score = 0
        for ptype, keywords in _PROBLEM_TYPE_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in text_lower)
            if score > best_score:
                best_score = score
                best_type = ptype
        return best_type

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    def _get_path(self) -> Path:
        base = Path.home() / ".elution"
        base.mkdir(parents=True, exist_ok=True)
        return base / "experience.json"

    def _load_records(self) -> List[ExperienceRecord]:
        path = self._get_path()
        if not path.exists():
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return [ExperienceRecord.from_dict(r) for r in data]
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning("Failed to load experience records: %s", e)
            return []

    def _save_records(self) -> None:
        try:
            path = self._get_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump([r.to_dict() for r in self._records], f, ensure_ascii=False, indent=2)
        except OSError as e:
            logger.error("Failed to save experience records: %s", e)

# ============================================================================
# StyleAdapter — 风格自适应
# ============================================================================

class StyleAdapter:
    """根据风格画像动态调整系统提示。

    功能:
      - 读取当前风格画像, 生成风格特定的指令追加到系统提示
      - 支持多项目风格画像 (不同项目不同风格)
      - 风格漂移检测: 当用户反馈暗示当前风格偏离预期时, 触发重新校准

    Args:
        feedback_loop: 关联的 FeedbackLoop 实例
        drift_threshold: 风格漂移检测阈值 (默认 0.3)
    """

    def __init__(
        self,
        feedback_loop: FeedbackLoop,
        drift_threshold: float = STYLE_DRIFT_THRESHOLD,
    ):
        self.feedback_loop = feedback_loop
        self.drift_threshold = drift_threshold
        self._lock = threading.Lock()

        # 风格漂移检测: 记录上一次的风格画像快照
        self._last_profile_snapshot: Optional[StyleProfile] = None
        self._drift_count: int = 0

    def adjust_system_prompt(self, base_prompt: str) -> str:
        """在基础系统提示中注入风格特定指令。

        根据当前风格画像各维度的值, 生成对应的风格指令段落,
        追加到基础系统提示之后。

        Args:
            base_prompt: 基础系统提示文本

        Returns:
            注入风格指令后的完整系统提示
        """
        with self._lock:
            profile = self.feedback_loop.get_style_profile()

        style_instructions = self._generate_style_instructions(profile)
        if not style_instructions:
            return base_prompt

        return f"{base_prompt}\n\n## 风格偏好\n{style_instructions}"

    def _generate_style_instructions(self, profile: StyleProfile) -> str:
        """根据风格画像生成风格指令段落。

        Args:
            profile: 风格画像

        Returns:
            格式化的风格指令字符串
        """
        instructions: List[str] = []

        # 冗长偏好
        if profile.verbosity > 0.2:
            instructions.append(
                f"回复时倾向于更详尽的描述和解释 (verbosity={profile.verbosity:.2f})。"
                "必要时提供背景信息、示例和多种方案的对比。"
            )
        elif profile.verbosity < -0.2:
            instructions.append(
                f"回复时保持简洁, 直接给出核心信息 (verbosity={profile.verbosity:.2f})。"
                "避免冗长的铺垫和多余的细节。"
            )

        # 技术深度
        if profile.technical_depth > 0.2:
            instructions.append(
                f"使用更深入的技术分析和专业术语 (technical_depth={profile.technical_depth:.2f})。"
                "假设用户具备相关专业背景, 可直接讨论底层机制。"
            )
        elif profile.technical_depth < -0.2:
            instructions.append(
                f"使用通俗易懂的语言解释技术概念 (technical_depth={profile.technical_depth:.2f})。"
                "避免过多专业术语, 必要时用类比说明。"
            )

        # 代码风格
        if profile.code_style > 0.2:
            instructions.append(
                "代码输出时提供充分的注释和说明, 解释设计决策。"
            )
        elif profile.code_style < -0.2:
            instructions.append(
                "代码输出时保持简洁, 少写注释, 代码自说明。"
            )

        # 语气
        if profile.tone > 0.2:
            instructions.append(
                f"使用较为正式和专业的语气 (tone={profile.tone:.2f})。"
            )
        elif profile.tone < -0.2:
            instructions.append(
                f"使用轻松自然的语气 (tone={profile.tone:.2f})。"
                "可以适当口语化, 让对话更友好。"
            )

        return "\n".join(instructions) if instructions else ""

    def detect_style_drift(self) -> Tuple[bool, Dict[str, float]]:
        """检测风格漂移 — 当前风格画像与快照偏差过大。

        当各维度变化累计超过 drift_threshold 时, 认为风格漂移发生,
        需要重新校准。

        Returns:
            (是否发生漂移, 各维度变化量字典)
        """
        with self._lock:
            current_profile = self.feedback_loop.get_style_profile()

        if self._last_profile_snapshot is None:
            self._last_profile_snapshot = current_profile
            return False, {}

        drift_amounts: Dict[str, float] = {}
        total_drift = 0.0

        for dim in ["verbosity", "technical_depth", "code_style", "language", "tone"]:
            current_val = getattr(current_profile, dim, 0.0)
            prev_val = getattr(self._last_profile_snapshot, dim, 0.0)
            delta = abs(current_val - prev_val)
            drift_amounts[dim] = round(delta, 4)
            total_drift += delta

        is_drifted = total_drift >= self.drift_threshold

        if is_drifted:
            self._drift_count += 1
            logger.warning(
                "Style drift detected (total=%.3f >= %.3f), drifts=%s",
                total_drift, self.drift_threshold, drift_amounts,
            )
            self._recalibrate(current_profile)

        # 更新快照
        self._last_profile_snapshot = current_profile
        return is_drifted, drift_amounts

    def _recalibrate(self, profile: StyleProfile) -> None:
        """重新校准风格画像 — 向中性值衰减, 防止过度偏离。

        校准策略: 各维度值向 0 衰减 30%, 保留用户近期偏好的方向。

        Args:
            profile: 当前风格画像
        """
        with self.feedback_loop._lock:
            for dim in ["verbosity", "technical_depth", "code_style", "language", "tone"]:
                current_val = getattr(profile, dim, 0.0)
                # 向 0 衰减 30%
                new_val = current_val * 0.7
                setattr(profile, dim, new_val)
            profile.calibration_count += 1
            profile.last_updated = datetime.now().isoformat()
            self.feedback_loop._save_style_profile()

        logger.info(
            "Style profile recalibrated (calibration_count=%d)",
            profile.calibration_count,
        )

    def get_drift_stats(self) -> Dict[str, Any]:
        """获取漂移统计信息。

        Returns:
            漂移统计字典
        """
        with self._lock:
            return {
                "total_drift_events": self._drift_count,
                "threshold": self.drift_threshold,
            }

# ============================================================================
# ResponseQualityTracker — 回复质量跟踪
# ============================================================================

class ResponseQualityTracker:
    """跟踪每轮代理回复的质量。

    功能:
      - 对每轮回复进行质量评分
      - 按回复类型 (代码生成、解释、调试等) 跟踪成功率
      - 生成每周质量趋势摘要
      - 质量下降超过阈值时触发自我反思

    线程安全: 所有状态变更均通过 threading.Lock 保护。
    持久化: 质量记录自动保存至 ~/.elution/response_quality.json

    Args:
        quality_threshold: 质量下降触发自我反思的阈值 (默认 0.4)
        max_records: 保留的质量记录最大条数
        reflection_callback: 质量下降时的回调函数 (可选)
    """

    def __init__(
        self,
        quality_threshold: float = QUALITY_REFLECTION_THRESHOLD,
        max_records: int = 1000,
        reflection_callback: Optional[Callable[[str], None]] = None,
    ):
        self._lock = threading.Lock()
        self.quality_threshold = quality_threshold
        self.max_records = max_records
        self.reflection_callback = reflection_callback

        self._records: List[ResponseQualityRecord] = self._load_records()
        self._turn_index: int = 0

    # ------------------------------------------------------------------
    # 记录与评分
    # ------------------------------------------------------------------

    def record_quality(
        self,
        response_type: str,
        user_followup: str,
        score: Optional[float] = None,
    ) -> ResponseQualityRecord:
        """记录一轮回复的质量。

        如果未提供 score, 将根据 user_followup 自动计算。

        Args:
            response_type: 回复类型 (见 ResponseType)
            user_followup: 用户后续行为 (见 UserFollowUp)
            score: 可选的自定义质量评分 (0.0 ~ 1.0)

        Returns:
            记录的质量条目
        """
        with self._lock:
            self._turn_index += 1

            if score is None:
                score = self._score_from_followup(user_followup)

            record = ResponseQualityRecord(
                response_type=response_type,
                user_followup=user_followup,
                score=score,
                turn_index=self._turn_index,
            )
            self._records.append(record)

            # 修剪
            if len(self._records) > self.max_records:
                self._records = self._records[-self.max_records:]

            self._save_records()

            # 检查质量是否下降
            self._check_quality_drop(response_type)

            logger.debug(
                "Quality recorded: type='%s', followup='%s', score=%.3f, turn=%d",
                response_type, user_followup, score, self._turn_index,
            )
            return record

    def score_response(
        self,
        user_message: str,
        assistant_response: str,
        next_user_message: Optional[str] = None,
    ) -> ResponseQualityRecord:
        """综合评估一轮回复的质量。

        根据用户消息内容、代理回复、以及用户后续行为,
        自动推断回复类型和质量评分。

        Args:
            user_message: 用户原始消息
            assistant_response: 代理回复
            next_user_message: 用户下一条消息 (用于推断反馈)

        Returns:
            质量记录
        """
        # 推断回复类型
        response_type = self._infer_response_type(user_message)

        # 推断用户后续行为
        followup = UserFollowUp.IGNORE.value
        if next_user_message:
            followup = self._infer_followup(next_user_message)

        return self.record_quality(response_type, followup)

    # ------------------------------------------------------------------
    # 统计分析
    # ------------------------------------------------------------------

    def get_type_stats(self) -> Dict[str, Dict[str, Any]]:
        """按回复类型统计质量情况。

        Returns:
            各类型的统计信息字典
            {
                "code_generation": {"avg_score": 0.8, "count": 10, "success_rate": 0.9},
                ...
            }
        """
        with self._lock:
            by_type: Dict[str, List[float]] = defaultdict(list)
            by_type_followup: Dict[str, Counter] = defaultdict(Counter)

            for r in self._records:
                by_type[r.response_type].append(r.score)
                by_type_followup[r.response_type][r.user_followup] += 1

            result: Dict[str, Dict[str, Any]] = {}
            for rtype, scores in by_type.items():
                followup_counts = by_type_followup[rtype]
                total = len(scores)
                positive = sum(
                    followup_counts.get(f, 0)
                    for f in [UserFollowUp.POSITIVE_FOLLOWUP.value, UserFollowUp.IGNORE.value]
                )
                result[rtype] = {
                    "avg_score": round(sum(scores) / total, 3) if total > 0 else 0.0,
                    "count": total,
                    "success_rate": round(positive / total, 3) if total > 0 else 0.0,
                    "followup_distribution": dict(followup_counts),
                    "min_score": round(min(scores), 3) if scores else 0.0,
                    "max_score": round(max(scores), 3) if scores else 0.0,
                }
            return result

    def get_weekly_summary(self) -> Dict[str, Any]:
        """生成最近一周的质量趋势摘要。

        Returns:
            每周摘要字典
            {
                "total_records": 50,
                "avg_score": 0.75,
                "trend": "stable",
                "by_day": {"2024-01-15": {"avg_score": 0.8, "count": 8}, ...},
                "by_type": { ... },
                "alert_triggered": False,
            }
        """
        with self._lock:
            cutoff = datetime.now() - timedelta(days=7)
            recent = [
                r for r in self._records
                if r.timestamp and datetime.fromisoformat(r.timestamp) >= cutoff
            ]

            if not recent:
                return {
                    "total_records": 0,
                    "avg_score": 0.0,
                    "trend": "no_data",
                    "by_day": {},
                    "by_type": {},
                    "alert_triggered": False,
                }

            # 按天分组
            by_day: Dict[str, List[float]] = defaultdict(list)
            for r in recent:
                day = r.timestamp[:10] if r.timestamp else "unknown"
                by_day[day].append(r.score)

            daily_summary = {
                day: {"avg_score": round(sum(scores) / len(scores), 3), "count": len(scores)}
                for day, scores in by_day.items()
            }

            # 趋势判断
            days_sorted = sorted(daily_summary.keys())
            trend = self._compute_trend(daily_summary, days_sorted)

            # 整体平均分
            all_scores = [r.score for r in recent]
            avg_score = sum(all_scores) / len(all_scores)

            # 类型统计
            type_stats = self._recent_type_stats(recent)

            return {
                "total_records": len(recent),
                "avg_score": round(avg_score, 3),
                "trend": trend,
                "by_day": daily_summary,
                "by_type": type_stats,
                "alert_triggered": avg_score < self.quality_threshold,
            }

    def get_overall_stats(self) -> Dict[str, Any]:
        """获取全局质量统计。

        Returns:
            统计信息字典
        """
        with self._lock:
            if not self._records:
                return {"total_records": 0, "avg_score": 0.0, "turn_index": 0}

            all_scores = [r.score for r in self._records]
            return {
                "total_records": len(self._records),
                "avg_score": round(sum(all_scores) / len(all_scores), 3),
                "min_score": round(min(all_scores), 3),
                "max_score": round(max(all_scores), 3),
                "turn_index": self._turn_index,
            }

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _score_from_followup(self, followup: str) -> float:
        """根据用户后续行为推断质量评分。

        Args:
            followup: 用户后续行为标签

        Returns:
            质量评分 (0.0 ~ 1.0)
        """
        score_map = {
            UserFollowUp.POSITIVE_FOLLOWUP.value: 0.9,
            UserFollowUp.IGNORE.value: 0.7,
            UserFollowUp.CLARIFICATION.value: 0.5,
            UserFollowUp.REPHRASE_REQUEST.value: 0.4,
            UserFollowUp.CORRECTION.value: 0.2,
        }
        return score_map.get(followup, 0.5)

    def _infer_response_type(self, user_message: str) -> str:
        """根据用户消息推断回复类型。

        Args:
            user_message: 用户消息

        Returns:
            回复类型标签
        """
        text_lower = user_message.lower()
        best_type = "other"
        best_score = 0
        for rtype, keywords in _PROBLEM_TYPE_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in text_lower)
            if score > best_score:
                best_score = score
                best_type = rtype
        return best_type

    def _infer_followup(self, message: str) -> str:
        """根据用户消息推断其后续行为类型。

        Args:
            message: 用户消息

        Returns:
            UserFollowUp 值
        """
        msg_lower = message.lower()

        # 纠正类
        if any(kw in msg_lower for kw in ["不对", "错了", "不是这样", "更正", "纠正", "你错了"]):
            return UserFollowUp.CORRECTION.value

        # 澄清类
        if any(kw in msg_lower for kw in ["是什么意思", "为什么", "能解释一下", "具体怎么", "什么原理"]):
            return UserFollowUp.CLARIFICATION.value

        # 重述请求
        if any(kw in msg_lower for kw in ["换个说法", "重新说", "换种方式", "再解释"]):
            return UserFollowUp.REPHRASE_REQUEST.value

        # 正向反馈
        if any(kw in msg_lower for kw in ["好", "很好", "不错", "谢谢", "明白了", "对了", "就是"]):
            return UserFollowUp.POSITIVE_FOLLOWUP.value

        # 默认
        return UserFollowUp.IGNORE.value

    def _check_quality_drop(self, response_type: str) -> None:
        """检查某类型的近期质量是否下降超过阈值。

        如果下降超过 threshold, 触发 reflection_callback。

        Args:
            response_type: 回复类型
        """
        recent = self._records[-20:]  # 最近 20 条
        type_records = [r for r in recent if r.response_type == response_type]

        if len(type_records) < 5:
            return  # 样本不足

        avg = sum(r.score for r in type_records) / len(type_records)
        if avg < self.quality_threshold:
            msg = (
                f"Quality drop detected for type '{response_type}': "
                f"avg_score={avg:.3f} < threshold={self.quality_threshold}"
            )
            logger.warning(msg)
            if self.reflection_callback is not None:
                try:
                    self.reflection_callback(msg)
                except Exception as e:
                    logger.error("Reflection callback failed: %s", e)

    def _compute_trend(self, daily_summary: Dict[str, Dict], days_sorted: List[str]) -> str:
        """计算质量趋势。

        Args:
            daily_summary: 每日摘要
            days_sorted: 排序后的日期列表

        Returns:
            趋势标签: "improving", "declining", "stable", "no_data"
        """
        if len(days_sorted) < 2:
            return "stable"

        first_day = days_sorted[0]
        last_day = days_sorted[-1]
        first_avg = daily_summary[first_day]["avg_score"]
        last_avg = daily_summary[last_day]["avg_score"]

        if last_avg - first_avg > 0.1:
            return "improving"
        elif first_avg - last_avg > 0.1:
            return "declining"
        else:
            return "stable"

    def _recent_type_stats(self, records: List[ResponseQualityRecord]) -> Dict[str, Dict[str, Any]]:
        """计算近期记录的类型统计。

        Args:
            records: 近期记录列表

        Returns:
            类型统计字典
        """
        by_type: Dict[str, List[float]] = defaultdict(list)
        for r in records:
            by_type[r.response_type].append(r.score)

        result: Dict[str, Dict[str, Any]] = {}
        for rtype, scores in by_type.items():
            total = len(scores)
            result[rtype] = {
                "avg_score": round(sum(scores) / total, 3) if total > 0 else 0.0,
                "count": total,
                "min_score": round(min(scores), 3) if scores else 0.0,
                "max_score": round(max(scores), 3) if scores else 0.0,
            }
        return result

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    def _get_path(self) -> Path:
        base = Path.home() / ".elution"
        base.mkdir(parents=True, exist_ok=True)
        return base / "response_quality.json"

    def _load_records(self) -> List[ResponseQualityRecord]:
        path = self._get_path()
        if not path.exists():
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return [ResponseQualityRecord.from_dict(r) for r in data]
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning("Failed to load response quality records: %s", e)
            return []

    def _save_records(self) -> None:
        try:
            path = self._get_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump([r.to_dict() for r in self._records], f, ensure_ascii=False, indent=2)
        except OSError as e:
            logger.error("Failed to save response quality records: %s", e)



# Enhancement: Improve feedback aggregation and pattern recognition

def aggregate_feedback_patterns(self, feedback_history=None):
    """
    Aggregate feedback from multiple sources to identify patterns
    Returns insights on what's working and what needs improvement
    """
    if feedback_history is None:
        feedback_history = self.get_recent_feedback(100)  # Last 100 feedback items
    
    if not feedback_history:
        return {"patterns": [], "insights": "No feedback data available"}
    
    # Categorize feedback by sentiment and topic
    positive_feedback = []
    negative_feedback = []
    neutral_feedback = []
    
    for feedback in feedback_history:
        sentiment = feedback.get("sentiment", "neutral")
        if sentiment == "positive":
            positive_feedback.append(feedback)
        elif sentiment == "negative":
            negative_feedback.append(feedback)
        else:
            neutral_feedback.append(feedback)
    
    # Identify common themes in positive and negative feedback
    positive_themes = self.extract_themes(positive_feedback)
    negative_themes = self.extract_themes(negative_feedback)
    
    # Generate insights
    insights = []
    if positive_themes:
        insights.append(f"Strengths: {', '.join(positive_themes[:3])}")
    if negative_themes:
        insights.append(f"Areas for improvement: {', '.join(negative_themes[:3])}")
    
    return {
        "patterns": {
            "positive_themes": positive_themes,
            "negative_themes": negative_themes,
            "sentiment_distribution": {
                "positive": len(positive_feedback),
                "negative": len(negative_feedback),
                "neutral": len(neutral_feedback)
            }
        },
        "insights": insights,
        "recommendation": "focus_on_improvements" if negative_themes else "maintain_current_approach"
    }

def extract_themes(self, feedback_list):
    """
    Extract common themes from a list of feedback items
    """
    themes = {}
    for feedback in feedback_list:
        topic = feedback.get("topic", "general")
        if topic not in themes:
            themes[topic] = 0
        themes[topic] += 1
    
    # Return top themes
    sorted_themes = sorted(themes.items(), key=lambda x: x[1], reverse=True)
    return [theme[0] for theme in sorted_themes[:5]]