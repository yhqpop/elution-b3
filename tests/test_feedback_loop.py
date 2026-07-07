"""反馈回路测试 — 覆盖 FeedbackLoop、ExperienceAccumulator、ResponseQualityTracker。

测试策略：
1. FeedbackLoop — 显式/隐式反馈采集、风格画像更新
2. ExperienceAccumulator — 经验记录、相似问题检索
3. ResponseQualityTracker — 质量评分、下降检测
4. AgentLoop 集成 — 风格画像数据可被 evolution 读取
"""

from unittest.mock import MagicMock, patch

import pytest

from src.core.feedback_loop import (
    FeedbackLoop,
    ExperienceAccumulator,
    ResponseQualityTracker,
    StyleAdapter,
    StyleProfile,
    FeedbackPolarity,
    StyleDimension,
    UserFollowUp,
    STYLE_DRIFT_THRESHOLD,
)


# ═══════════════════════════════════════════════════════════════════════
# 1. FeedbackLoop
# ═══════════════════════════════════════════════════════════════════════

class TestFeedbackLoop:
    """反馈回路核心测试。"""

    def test_init(self):
        """初始化。"""
        loop = FeedbackLoop()
        assert loop is not None
        profile = loop.get_style_profile()
        assert profile is not None
        assert profile.verbosity == 0.0
        assert profile.technical_depth == 0.0

    def test_capture_explicit_feedback_positive(self):
        """捕获正面显式反馈。"""
        loop = FeedbackLoop()
        result = loop.capture_explicit_feedback("很好，解释得很清楚")
        assert result is not None
        assert result["polarity"] == "positive"

    def test_capture_explicit_feedback_negative(self):
        """捕获负面显式反馈。"""
        loop = FeedbackLoop()
        result = loop.capture_explicit_feedback("太冗长了，简洁点")
        assert result is not None
        assert result["polarity"] == "negative"

    def test_capture_explicit_feedback_no_match(self):
        """无匹配关键词时不触发。"""
        loop = FeedbackLoop()
        result = loop.capture_explicit_feedback("今天的天气真好啊")
        assert result is None

    def test_style_profile_updates(self):
        """风格画像随反馈更新。"""
        loop = FeedbackLoop()
        # 收集多次简洁偏好
        for _ in range(3):
            loop.capture_explicit_feedback("太冗长了")
        profile = loop.get_style_profile()
        assert profile.verbosity < 0  # 应该偏向简洁

    def test_record_interaction(self):
        """记录交互。"""
        loop = FeedbackLoop()
        # 记录交互不应抛异常
        loop.record_interaction("用户消息", "代理回复")
        loop.record_interaction("另一个问题", "另一个回答")
        assert True  # 到达此处即通过

    def test_get_style_profile_returns_profile(self):
        """get_style_profile 返回 StyleProfile 对象。"""
        loop = FeedbackLoop()
        profile = loop.get_style_profile()
        assert hasattr(profile, 'verbosity')
        assert hasattr(profile, 'technical_depth')
        assert hasattr(profile, 'tone')
        assert hasattr(profile, 'total_feedback_count')

    def test_get_feedback_log(self):
        """获取反馈日志。"""
        loop = FeedbackLoop()
        loop.capture_explicit_feedback("很好")
        log = loop.get_feedback_log(limit=10)
        assert len(log) >= 1


# ═══════════════════════════════════════════════════════════════════════
# 2. ExperienceAccumulator
# ═══════════════════════════════════════════════════════════════════════

class TestExperienceAccumulator:
    """经验积累器测试。"""

    def test_record_experience(self):
        """记录经验。"""
        acc = ExperienceAccumulator()
        record = acc.record("debugging", "check logs first", success=True)
        assert record is not None
        assert record.success is True

    def test_find_similar(self):
        """相似经验检索。"""
        acc = ExperienceAccumulator()
        acc.record("coding", "use type hints", success=True)
        acc.record("debugging", "check logs first", success=True)
        # 存在经验时不应抛异常
        similar = acc.find_similar("fix a bug in Python")
        assert similar is not None


# ═══════════════════════════════════════════════════════════════════════
# 3. ResponseQualityTracker
# ═══════════════════════════════════════════════════════════════════════

class TestResponseQualityTracker:
    """回复质量跟踪器测试。"""

    def test_record_and_score(self):
        """记录回复并评分。"""
        tracker = ResponseQualityTracker()
        tracker.record_response(
            response_type="explanation",
            user_followup=UserFollowUp.POSITIVE_FOLLOWUP,
        )
        stats = tracker.get_stats()
        assert "total_responses" in stats
        assert stats["total_responses"] >= 1

    def test_quality_decline_detection(self):
        """检测质量下降。"""
        tracker = ResponseQualityTracker()
        # 模拟多次负面跟进
        for _ in range(5):
            tracker.record_response(
                response_type="code_generation",
                user_followup=UserFollowUp.CORRECTION,
            )
        # 应检测到质量下降
        assert tracker.is_quality_declining()
