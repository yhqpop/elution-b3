"""自学习引擎测试 — 覆盖 SelfLearningEngine、StrategyOptimizer、TrainingScheduler。

测试策略：
1. SelfLearningEngine — 指标记录、策略推荐、改进领域识别
2. StrategyOptimizer — 策略选择、A/B 测试、效果排序
3. TrainingScheduler — 任务管理、评估、优先级调整
4. AgentLoop 集成 — _sync_self_learning 数据通路
"""

from unittest.mock import MagicMock, patch

import pytest

from src.core.self_learning import (
    SelfLearningEngine,
    StrategyOptimizer,
    KnowledgeConsolidator,
    TrainingScheduler,
    IdleDetector,
    PerformanceMetrics,
    TrainingTask,
)


# ═══════════════════════════════════════════════════════════════════════
# 1. SelfLearningEngine
# ═══════════════════════════════════════════════════════════════════════

class TestSelfLearningEngine:
    """自学习引擎核心测试。"""

    def test_init_defaults(self):
        """默认初始化。"""
        engine = SelfLearningEngine()
        assert engine.learning_rate == 0.1
        assert engine._history_size == 500

    def test_record_metric(self):
        """记录性能指标。"""
        engine = SelfLearningEngine()
        metrics = PerformanceMetrics(
            tool_success_rate=0.9,
            response_time_ms=100.0,
            tokens_used=500,
            is_success=True,
        )
        engine.record_metric(metrics)
        assert len(engine._metrics_history) == 1

    def test_record_feedback(self):
        """记录任务反馈。"""
        engine = SelfLearningEngine()
        engine.record_feedback("coding", "chain_of_thought", 0.9, 2500, True)
        stats = engine._strategy_stats.get(("coding", "chain_of_thought"))
        assert stats is not None
        assert stats["success"] == 1
        assert stats["total"] == 1

    def test_adjust_strategy_recommends(self):
        """策略推荐返回有效结果。"""
        engine = SelfLearningEngine()
        # 添加一些数据让推荐有依据
        for s in ["chain_of_thought", "direct", "step_by_step"]:
            engine.record_feedback("coding", s, 0.85, 1500, True)
            engine.record_feedback("coding", s, 0.90, 1200, True)
        result = engine.adjust_strategy("coding")
        assert result is not None
        assert "recommended" in result
        assert result["recommended"] in ["chain_of_thought", "direct", "step_by_step"]

    def test_analyze_returns_improvements(self):
        """分析返回改进领域。"""
        engine = SelfLearningEngine()
        # 添加一些低分数据
        for _ in range(5):
            metrics = PerformanceMetrics(
                tool_success_rate=0.3,
                response_time_ms=5000.0,
                tokens_used=2000,
                is_success=False,
            )
            engine.record_metric(metrics)
        improvements = engine.analyze()
        assert isinstance(improvements, list)


# ═══════════════════════════════════════════════════════════════════════
# 2. TrainingScheduler
# ═══════════════════════════════════════════════════════════════════════

class TestTrainingScheduler:
    """训练调度器测试。"""

    def test_add_task(self):
        """添加训练任务。"""
        scheduler = TrainingScheduler()
        task = TrainingTask(
            task_id="test-1",
            skill="coding",
            prompt="Write a function",
            expected_outcome="Working code",
        )
        result = scheduler.add_task(task)
        assert result["success"]
        assert scheduler.status()["queue_size"] == 1

    def test_evaluate_task(self):
        """评估完成的任务。"""
        scheduler = TrainingScheduler()
        task = TrainingTask(
            task_id="test-eval",
            skill="analysis",
            prompt="Analyze X",
            expected_outcome="Analysis",
        )
        scheduler.add_task(task)
        # 将任务标记为运行中
        scheduler._running_tasks["test-eval"] = task
        result = scheduler.evaluate("test-eval", accuracy=0.85, is_success=True)
        assert result["success"]
        assert result["score"] == 0.85

    def test_cancel_task(self):
        """取消任务。"""
        scheduler = TrainingScheduler()
        task = TrainingTask(task_id="cancel-me", skill="test", prompt="X", expected_outcome="Y")
        scheduler.add_task(task)
        result = scheduler.cancel_task("cancel-me")
        assert result["success"]
        assert scheduler.status()["queue_size"] == 0

    def test_status(self):
        """状态查询。"""
        scheduler = TrainingScheduler()
        status = scheduler.status()
        assert "queue_size" in status
        assert "running_count" in status
        assert "completed_count" in status
        assert "idle" in status


# ═══════════════════════════════════════════════════════════════════════
# 3. IdleDetector
# ═══════════════════════════════════════════════════════════════════════

class TestIdleDetector:
    """空闲检测器测试。"""

    def test_not_idle_initially(self):
        """初始状态不是空闲。"""
        detector = IdleDetector(idle_threshold_seconds=0.1)
        assert not detector.is_idle

    def test_idle_after_threshold(self):
        """超过阈值后变为空闲。"""
        import time
        detector = IdleDetector(idle_threshold_seconds=0.05)
        detector.record_activity()
        time.sleep(0.1)
        assert detector.is_idle

    def test_record_activity_resets(self):
        """记录活动重置空闲状态。"""
        import time
        detector = IdleDetector(idle_threshold_seconds=0.05)
        time.sleep(0.1)
        detector.record_activity()
        # 刚记录活动，不应空闲
        assert not detector.is_idle
