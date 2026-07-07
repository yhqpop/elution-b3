"""Elution Phase 11 深化测试套件。

覆盖三类深化场景:
  1. TestParallelDispatch — 并行分发测试 (6 测试)
  2. TestToolsetIsolation  — 工具集隔离测试 (5 测试)
  3. TestResultAggregation — 结果汇总验证测试 (8 测试)

每个测试独立,互不干扰。
"""

import sys
from datetime import datetime

import pytest

# 确保项目根目录在 path 中
sys.path.insert(0, str(__file__.replace("tests/test_delegation_deep.py", "")))

from src.core.delegation import (
    DelegationEngine,
    SubagentTask,
    STATUS_PENDING,
    STATUS_RUNNING,
    STATUS_COMPLETED,
    STATUS_ERROR,
    STATUS_CANCELLED,
)


# ============================================================================
# 1. TestParallelDispatch — 并行分发测试 (6 测试)
# ============================================================================

class TestParallelDispatch:
    """并行分发测试:并发创建、运行、取消的深验证。"""

    def test_parallel_create_three_tasks_running_count(self):
        """同时创建 3 个任务,验证 running_count = 3。"""
        engine = DelegationEngine(max_concurrent=3)
        t1 = engine.delegate(goal="并行任务 1")
        t2 = engine.delegate(goal="并行任务 2")
        t3 = engine.delegate(goal="并行任务 3")
        assert engine.get_stats()["running_count"] == 3
        assert t1.status == STATUS_RUNNING
        assert t2.status == STATUS_RUNNING
        assert t3.status == STATUS_RUNNING

    def test_max_concurrent_limit_raises_value_error(self):
        """超过 max_concurrent 时抛 ValueError。"""
        engine = DelegationEngine(max_concurrent=2)
        engine.delegate(goal="任务 A")
        engine.delegate(goal="任务 B")
        with pytest.raises(ValueError, match="并发数已达上限"):
            engine.delegate(goal="任务 C 超限")

    def test_parallel_tasks_run_independently(self):
        """并行任务独立运行,互不干扰——各任务摘要不同。"""
        engine = DelegationEngine(max_concurrent=3)
        t1 = engine.delegate(goal="独立任务 Alpha")
        t2 = engine.delegate(goal="独立任务 Beta")
        t3 = engine.delegate(goal="独立任务 Gamma")

        s1 = engine.run_task(t1.task_id)
        s2 = engine.run_task(t2.task_id)
        s3 = engine.run_task(t3.task_id)

        assert "Alpha" in s1
        assert "Beta" in s2
        assert "Gamma" in s3
        # 状态全部独立变为 completed
        assert engine.get_task(t1.task_id).status == STATUS_COMPLETED
        assert engine.get_task(t2.task_id).status == STATUS_COMPLETED
        assert engine.get_task(t3.task_id).status == STATUS_COMPLETED

    def test_running_count_zeroes_after_parallel_completion(self):
        """并行全部完成后 running_count 归零。"""
        engine = DelegationEngine(max_concurrent=3)
        tasks = [engine.delegate(goal=f"归零测试 {i}") for i in range(3)]
        assert engine.get_stats()["running_count"] == 3

        for t in tasks:
            engine.run_task(t.task_id)

        assert engine.get_stats()["running_count"] == 0

    def test_can_create_after_partial_cancel(self):
        """并行中取消部分任务后仍可以创建新任务。"""
        engine = DelegationEngine(max_concurrent=2)
        t1 = engine.delegate(goal="占位 1")
        t2 = engine.delegate(goal="占位 2")
        assert engine.can_spawn(1) is False

        # 取消 t1,释放一个槽位
        engine.cancel_task(t1.task_id)
        assert engine.can_spawn(1) is True

        # 创建新任务
        t3 = engine.delegate(goal="新任务")
        assert t3.status == STATUS_RUNNING
        assert engine.get_stats()["running_count"] == 2  # t2 + t3

    def test_batch_created_tasks_all_running(self):
        """batch 创建后各任务 status 均为 running。"""
        engine = DelegationEngine(max_concurrent=5)
        tasks = engine.delegate_batch([
            {"goal": "batch_running_1"},
            {"goal": "batch_running_2"},
            {"goal": "batch_running_3"},
        ])
        for t in tasks:
            assert t.status == STATUS_RUNNING
        assert engine.get_stats()["running_count"] == 3


# ============================================================================
# 2. TestToolsetIsolation — 工具集隔离测试 (5 测试)
# ============================================================================

class TestToolsetIsolation:
    """工具集隔离测试:不同任务的 toolsets 互不干扰。"""

    def test_two_tasks_different_toolsets(self):
        """创建两个任务分别带不同 toolsets,验证正确赋值。"""
        engine = DelegationEngine(max_concurrent=3)
        t1 = engine.delegate(goal="文件操作", toolsets=["file_read", "file_write"])
        t2 = engine.delegate(goal="终端操作", toolsets=["terminal", "web_fetch"])

        assert t1.toolsets == ["file_read", "file_write"]
        assert t2.toolsets == ["terminal", "web_fetch"]
        assert t1.toolsets != t2.toolsets

    def test_empty_toolsets_default_behavior(self):
        """toolsets 为空列表时使用默认空列表。"""
        engine = DelegationEngine(max_concurrent=3)
        t1 = engine.delegate(goal="默认工具", toolsets=[])
        t2 = engine.delegate(goal="不传 toolsets")

        assert t1.toolsets == []
        assert t2.toolsets == []

    def test_toolsets_immutability(self):
        """toolsets 列表不被修改(不可变性)。"""
        original_toolsets = ["file_read", "terminal"]
        engine = DelegationEngine(max_concurrent=3)
        task = engine.delegate(goal="不变测试", toolsets=original_toolsets)

        # 修改原始列表不应影响任务
        original_toolsets.append("web_fetch")
        assert task.toolsets == ["file_read", "terminal"]

        # 修改任务 toolsets 不应影响原始列表
        task.toolsets.append("extra")
        assert "extra" not in original_toolsets

    def test_toolsets_preserved_in_to_dict(self):
        """toolsets 在 to_dict 序列化中正确保留。"""
        engine = DelegationEngine(max_concurrent=3)
        task = engine.delegate(
            goal="序列化测试",
            toolsets=["file_read", "file_write", "terminal"]
        )
        d = task.to_dict()
        assert d["toolsets"] == ["file_read", "file_write", "terminal"]
        assert isinstance(d["toolsets"], list)

    def test_batch_independent_toolsets(self):
        """batch 中各任务 toolsets 独立。"""
        engine = DelegationEngine(max_concurrent=5)
        tasks = engine.delegate_batch([
            {"goal": "任务 A", "toolsets": ["read"]},
            {"goal": "任务 B", "toolsets": ["write", "terminal"]},
            {"goal": "任务 C", "toolsets": []},
        ])
        assert tasks[0].toolsets == ["read"]
        assert tasks[1].toolsets == ["write", "terminal"]
        assert tasks[2].toolsets == []
        # 各任务互不影响
        tasks[0].toolsets.append("extra")
        assert tasks[1].toolsets == ["write", "terminal"]
        assert tasks[2].toolsets == []


# ============================================================================
# 3. TestResultAggregation — 结果汇总验证测试 (8 测试)
# ============================================================================

class TestResultAggregation:
    """结果汇总验证测试:完成后的统计与状态一致性。"""

    def test_list_completed_returns_correct_count(self):
        """完成多个任务后,list_tasks(status='completed') 返回正确数量。"""
        engine = DelegationEngine(max_concurrent=5)
        tasks = [engine.delegate(goal=f"完成 {i}") for i in range(4)]
        for i, t in enumerate(tasks):
            engine.complete_task(t.task_id, f"摘要_{i}")

        completed = engine.list_tasks(status=STATUS_COMPLETED)
        assert len(completed) == 4

    def test_get_stats_status_breakdown_accurate(self):
        """get_stats 中的 status_breakdown 准确。"""
        engine = DelegationEngine(max_concurrent=5)
        t1 = engine.delegate(goal="将完成")
        t2 = engine.delegate(goal="将出错")
        t3 = engine.delegate(goal="将取消")

        engine.complete_task(t1.task_id, "OK")
        engine.error_task(t2.task_id, "Failed")
        engine.cancel_task(t3.task_id)

        stats = engine.get_stats()
        assert stats["status_breakdown"][STATUS_COMPLETED] == 1
        assert stats["status_breakdown"][STATUS_ERROR] == 1
        assert stats["status_breakdown"][STATUS_CANCELLED] == 1

    def test_summary_stored_after_complete_task(self):
        """summary 内容在 complete_task 后正确存储。"""
        engine = DelegationEngine()
        task = engine.delegate(goal="摘要存储")
        summary_text = "这是任务执行摘要内容"
        engine.complete_task(task.task_id, summary_text)

        stored = engine.get_task(task.task_id)
        assert stored.summary == summary_text

    def test_error_stored_after_error_task(self):
        """error 字段在 error_task 后正确存储。"""
        engine = DelegationEngine()
        task = engine.delegate(goal="错误存储")
        error_msg = "连接超时,重试失败"
        engine.error_task(task.task_id, error_msg)

        stored = engine.get_task(task.task_id)
        assert stored.error == error_msg

    def test_cancelled_task_has_completed_at(self):
        """cancelled 任务的 completed_at 被设置。"""
        engine = DelegationEngine()
        task = engine.delegate(goal="取消时间")
        before = datetime.now()
        engine.cancel_task(task.task_id)
        after = datetime.now()

        stored = engine.get_task(task.task_id)
        assert stored.completed_at is not None
        assert before <= stored.completed_at <= after

    def test_error_state_has_completed_at(self):
        """completed_at 在 error 状态下也被设置。"""
        engine = DelegationEngine()
        task = engine.delegate(goal="错误时间")
        before = datetime.now()
        engine.error_task(task.task_id, "某错误")
        after = datetime.now()

        stored = engine.get_task(task.task_id)
        assert stored.completed_at is not None
        assert before <= stored.completed_at <= after

    def test_to_dict_completed_at_is_iso_string(self):
        """to_dict 序列化中 completed_at 为 ISO 字符串。"""
        engine = DelegationEngine()
        task = engine.delegate(goal="ISO 时间")
        engine.complete_task(task.task_id, "完成")

        d = engine.get_task(task.task_id).to_dict()
        assert d["completed_at"] is not None
        assert isinstance(d["completed_at"], str)
        # 验证是有效的 ISO 格式
        parsed = datetime.fromisoformat(d["completed_at"])
        assert isinstance(parsed, datetime)

    def test_total_tasks_count_after_multiple_completions(self):
        """多任务完成后 total_tasks 计数正确。"""
        engine = DelegationEngine(max_concurrent=5)
        tasks = [engine.delegate(goal=f"计数 {i}") for i in range(4)]
        for i, t in enumerate(tasks):
            if i % 2 == 0:
                engine.complete_task(t.task_id, f"完成_{i}")
            else:
                engine.error_task(t.task_id, f"错误_{i}")

        stats = engine.get_stats()
        assert stats["total_tasks"] == 4
        assert stats["status_breakdown"][STATUS_COMPLETED] == 2
        assert stats["status_breakdown"][STATUS_ERROR] == 2
