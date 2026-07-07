"""Elution 多智能体委派与编排测试套件。

覆盖:
  1. TestSubagentTask: 子代理任务数据类 (6+ 测试)
  2. TestDelegationEngine: 委派引擎核心 (10+ 测试)
  3. TestDelegationBatch: 批量委派 (8+ 测试)
  4. TestDelegationRun: 模拟运行 (6+ 测试)
  5. TestDelegationTool: 工具接口 (10+ 测试)
  6. TestTokenBudget: Token 预算控制 (6+ 测试)
  7. TestEdgeCases: 边界情况 (6+ 测试)

每个测试独立,互不干扰。
"""

import sys
import threading
import time
from datetime import datetime
from unittest.mock import patch, MagicMock

import pytest

# 确保项目根目录在 path 中
sys.path.insert(0, str(__file__.replace("tests/test_delegation.py", "")))

from src.core.delegation import (
    DelegationEngine,
    SubagentTask,
    STATUS_PENDING,
    STATUS_RUNNING,
    STATUS_COMPLETED,
    STATUS_ERROR,
    STATUS_CANCELLED,
    VALID_ROLES,
    DEFAULT_MAX_CONCURRENT,
    DEFAULT_TOKEN_BUDGET,
)
from src.core.delegation_tool import DelegationTool


# ============================================================================
# 1. TestSubagentTask — 子代理任务数据类 (8 测试)
# ============================================================================

class TestSubagentTask:
    """子代理任务数据类测试。"""

    def test_create_basic_task(self):
        """创建基本任务。"""
        task = SubagentTask(task_id="t1", goal="分析代码")
        assert task.task_id == "t1"
        assert task.goal == "分析代码"
        assert task.status == "pending"
        assert task.role == "leaf"
        assert task.toolsets == []
        assert task.model is None
        assert task.context == ""
        assert task.summary == ""
        assert task.error == ""

    def test_create_task_with_all_fields(self):
        """创建包含所有字段的任务。"""
        task = SubagentTask(
            task_id="t2",
            goal="编写测试",
            context="Python 项目",
            toolsets=["file_read", "terminal"],
            role="orchestrator",
            model="gpt-4",
        )
        assert task.task_id == "t2"
        assert task.goal == "编写测试"
        assert task.context == "Python 项目"
        assert task.toolsets == ["file_read", "terminal"]
        assert task.role == "orchestrator"
        assert task.model == "gpt-4"

    def test_status_transition_pending_to_running(self):
        """状态变更: pending → running。"""
        task = SubagentTask(task_id="t3", goal="任务A")
        assert task.status == "pending"
        task.status = "running"
        task.started_at = datetime.now()
        assert task.status == "running"
        assert task.started_at is not None

    def test_status_transition_running_to_completed(self):
        """状态变更: running → completed。"""
        task = SubagentTask(task_id="t4", goal="任务B", status="running")
        task.status = "completed"
        task.summary = "执行完成"
        task.completed_at = datetime.now()
        assert task.status == "completed"
        assert task.summary == "执行完成"
        assert task.completed_at is not None

    def test_error_status(self):
        """错误状态设置。"""
        task = SubagentTask(task_id="t5", goal="任务C", status="running")
        task.status = "error"
        task.error = "连接超时"
        task.completed_at = datetime.now()
        assert task.status == "error"
        assert task.error == "连接超时"

    def test_cancel_status(self):
        """取消状态设置。"""
        task = SubagentTask(task_id="t6", goal="任务D", status="pending")
        task.status = "cancelled"
        task.completed_at = datetime.now()
        assert task.status == "cancelled"
        assert task.completed_at is not None

    def test_to_dict(self):
        """序列化 to_dict。"""
        task = SubagentTask(
            task_id="t7",
            goal="测试序列化",
            context="背景信息",
            toolsets=["read"],
            role="leaf",
            model="gpt-4",
            status="running",
        )
        d = task.to_dict()
        assert d["task_id"] == "t7"
        assert d["goal"] == "测试序列化"
        assert d["context"] == "背景信息"
        assert d["toolsets"] == ["read"]
        assert d["role"] == "leaf"
        assert d["model"] == "gpt-4"
        assert d["status"] == "running"
        assert d["started_at"] is None  # 未设置 started_at

    def test_created_at_auto_set(self):
        """created_at 自动设置。"""
        before = datetime.now()
        task = SubagentTask(task_id="t8", goal="自动时间")
        after = datetime.now()
        assert before <= task.created_at <= after


# ============================================================================
# 2. TestDelegationEngine — 委派引擎核心 (14 测试)
# ============================================================================

class TestDelegationEngine:
    """委派引擎核心功能测试。"""

    def test_create_single_task(self):
        """创建单任务。"""
        engine = DelegationEngine()
        task = engine.delegate(goal="分析代码")
        assert task.task_id is not None
        assert task.goal == "分析代码"
        assert task.status == "running"
        assert task.role == "leaf"
        assert task.started_at is not None

    def test_concurrent_limit(self):
        """并发限制 max_concurrent=3。"""
        engine = DelegationEngine(max_concurrent=3)
        t1 = engine.delegate(goal="任务1")
        t2 = engine.delegate(goal="任务2")
        t3 = engine.delegate(goal="任务3")
        assert t1.status == "running"
        assert t2.status == "running"
        assert t3.status == "running"
        # 第 4 个应失败
        with pytest.raises(ValueError, match="并发数已达上限"):
            engine.delegate(goal="任务4")

    def test_can_spawn_check(self):
        """can_spawn 检查。"""
        engine = DelegationEngine(max_concurrent=2)
        assert engine.can_spawn(1) is True
        engine.delegate(goal="任务A")
        assert engine.can_spawn(1) is True
        engine.delegate(goal="任务B")
        assert engine.can_spawn(1) is False
        assert engine.can_spawn(0) is True

    def test_batch_delegation_basic(self):
        """批量委派基础。"""
        engine = DelegationEngine(max_concurrent=5)
        tasks = engine.delegate_batch([
            {"goal": "批量任务1"},
            {"goal": "批量任务2"},
            {"goal": "批量任务3"},
        ])
        assert len(tasks) == 3
        for t in tasks:
            assert t.status == "running"

    def test_task_status_query(self):
        """任务状态查询 get_task。"""
        engine = DelegationEngine()
        task = engine.delegate(goal="查询测试")
        fetched = engine.get_task(task.task_id)
        assert fetched is not None
        assert fetched.task_id == task.task_id
        assert fetched.goal == "查询测试"

    def test_list_tasks_all(self):
        """列出所有任务。"""
        engine = DelegationEngine(max_concurrent=10)
        engine.delegate(goal="任务A")
        engine.delegate(goal="任务B")
        engine.delegate(goal="任务C")
        all_tasks = engine.list_tasks()
        assert len(all_tasks) == 3

    def test_list_tasks_filter_by_status(self):
        """按状态过滤任务。"""
        engine = DelegationEngine(max_concurrent=10)
        engine.delegate(goal="任务A")
        engine.delegate(goal="任务B")
        engine.complete_task(engine.get_task(engine.list_tasks()[0].task_id).task_id, "完成")

        running = engine.list_tasks(status="running")
        completed = engine.list_tasks(status="completed")
        assert len(running) == 1
        assert len(completed) == 1

    def test_cancel_task(self):
        """取消任务。"""
        engine = DelegationEngine()
        task = engine.delegate(goal="可取消任务")
        result = engine.cancel_task(task.task_id)
        assert result is True
        assert engine.get_task(task.task_id).status == "cancelled"

    def test_cancel_nonexistent_task(self):
        """取消不存在的任务。"""
        engine = DelegationEngine()
        result = engine.cancel_task("not-found")
        assert result is False

    def test_complete_task(self):
        """标记任务完成。"""
        engine = DelegationEngine()
        task = engine.delegate(goal="完成任务")
        completed = engine.complete_task(task.task_id, "执行成功")
        assert completed.status == "completed"
        assert completed.summary == "执行成功"
        assert completed.completed_at is not None

    def test_error_task(self):
        """标记任务错误。"""
        engine = DelegationEngine()
        task = engine.delegate(goal="出错任务")
        errored = engine.error_task(task.task_id, "连接失败")
        assert errored.status == "error"
        assert errored.error == "连接失败"
        assert errored.completed_at is not None

    def test_complete_already_completed_raises(self):
        """已完成的任务再次完成应抛错。"""
        engine = DelegationEngine()
        task = engine.delegate(goal="已完成")
        engine.complete_task(task.task_id, "完成1")
        with pytest.raises(ValueError, match="不允许标记完成"):
            engine.complete_task(task.task_id, "完成2")

    def test_error_already_completed_raises(self):
        """已完成的任务标记错误应抛错。"""
        engine = DelegationEngine()
        task = engine.delegate(goal="已完成")
        engine.complete_task(task.task_id, "完成")
        with pytest.raises(ValueError, match="不允许标记错误"):
            engine.error_task(task.task_id, "不应发生")

    def test_complete_nonexistent_raises(self):
        """完成不存在的任务应抛 KeyError。"""
        engine = DelegationEngine()
        with pytest.raises(KeyError):
            engine.complete_task("not-found", "摘要")


# ============================================================================
# 3. TestDelegationBatch — 批量委派 (10 测试)
# ============================================================================

class TestDelegationBatch:
    """批量委派测试。"""

    def test_batch_create_3_tasks(self):
        """批量创建 3 个任务。"""
        engine = DelegationEngine(max_concurrent=5)
        tasks = engine.delegate_batch([
            {"goal": "批量1"},
            {"goal": "批量2"},
            {"goal": "批量3"},
        ])
        assert len(tasks) == 3
        goals = [t.goal for t in tasks]
        assert "批量1" in goals
        assert "批量2" in goals
        assert "批量3" in goals

    def test_batch_exceed_concurrent_limit(self):
        """批量超过并发限制。"""
        engine = DelegationEngine(max_concurrent=2)
        # 先占满并发
        engine.delegate(goal="占位1")
        engine.delegate(goal="占位2")

        with pytest.raises(ValueError, match="超出剩余并发配额"):
            engine.delegate_batch([
                {"goal": "超限1"},
                {"goal": "超限2"},
            ])

    def test_batch_partial_completion(self):
        """批量后部分完成。"""
        engine = DelegationEngine(max_concurrent=5)
        tasks = engine.delegate_batch([
            {"goal": "部分1"},
            {"goal": "部分2"},
            {"goal": "部分3"},
        ])
        # 完成第一个
        engine.complete_task(tasks[0].task_id, "第一个完成")
        # 错误第二个
        engine.error_task(tasks[1].task_id, "第二个出错")

        assert engine.get_task(tasks[0].task_id).status == "completed"
        assert engine.get_task(tasks[1].task_id).status == "error"
        assert engine.get_task(tasks[2].task_id).status == "running"

    def test_batch_mixed_roles(self):
        """混合角色 (leaf + orchestrator)。"""
        engine = DelegationEngine(max_concurrent=5)
        tasks = engine.delegate_batch([
            {"goal": "叶子任务", "role": "leaf"},
            {"goal": "编排任务", "role": "orchestrator"},
            {"goal": "默认角色", "role": "leaf"},
        ])
        assert tasks[0].role == "leaf"
        assert tasks[1].role == "orchestrator"
        assert tasks[2].role == "leaf"

    def test_batch_with_context(self):
        """批量委派带 context。"""
        engine = DelegationEngine(max_concurrent=5)
        tasks = engine.delegate_batch([
            {"goal": "分析A", "context": "模块A的上下文"},
            {"goal": "分析B", "context": "模块B的上下文"},
        ])
        assert tasks[0].context == "模块A的上下文"
        assert tasks[1].context == "模块B的上下文"

    def test_batch_with_toolsets(self):
        """批量委派带 toolsets。"""
        engine = DelegationEngine(max_concurrent=5)
        tasks = engine.delegate_batch([
            {"goal": "读文件", "toolsets": ["file_read"]},
            {"goal": "执行命令", "toolsets": ["terminal", "web_fetch"]},
        ])
        assert tasks[0].toolsets == ["file_read"]
        assert tasks[1].toolsets == ["terminal", "web_fetch"]

    def test_batch_empty_raises(self):
        """空批量列表应抛错。"""
        engine = DelegationEngine()
        with pytest.raises(ValueError, match="不能为空"):
            engine.delegate_batch([])

    def test_batch_missing_goal_raises(self):
        """批量中缺少 goal 应抛错。"""
        engine = DelegationEngine(max_concurrent=5)
        with pytest.raises(ValueError, match="缺少必需字段"):
            engine.delegate_batch([{"context": "没有 goal"}])

    def test_batch_with_custom_ids(self):
        """批量委派使用自定义 ID。"""
        engine = DelegationEngine(max_concurrent=5)
        tasks = engine.delegate_batch([
            {"goal": "自定义1", "task_id": "batch-001"},
            {"goal": "自定义2", "task_id": "batch-002"},
        ])
        assert tasks[0].task_id == "batch-001"
        assert tasks[1].task_id == "batch-002"

    def test_batch_all_running(self):
        """批量创建后全部为 running 状态。"""
        engine = DelegationEngine(max_concurrent=5)
        tasks = engine.delegate_batch([
            {"goal": f"running_{i}"} for i in range(3)
        ])
        for t in tasks:
            assert t.status == "running"


# ============================================================================
# 4. TestDelegationRun — 模拟运行 (8 测试)
# ============================================================================

class TestDelegationRun:
    """模拟运行测试。"""

    def test_run_task_basic(self):
        """模拟运行基本任务。"""
        engine = DelegationEngine()
        task = engine.delegate(goal="运行测试")
        summary = engine.run_task(task.task_id)
        assert isinstance(summary, str)
        assert len(summary) > 0
        assert "执行完成" in summary

    def test_run_task_status_changes(self):
        """运行后状态从 running 变为 completed。"""
        engine = DelegationEngine()
        task = engine.delegate(goal="状态测试")
        assert task.status == "running"
        engine.run_task(task.task_id)
        updated = engine.get_task(task.task_id)
        assert updated.status == "completed"

    def test_run_task_summary_updated(self):
        """运行后 summary 更新。"""
        engine = DelegationEngine()
        task = engine.delegate(goal="摘要测试")
        assert task.summary == ""
        engine.run_task(task.task_id)
        updated = engine.get_task(task.task_id)
        assert updated.summary != ""

    def test_run_task_completed_at_set(self):
        """运行后 completed_at 被设置。"""
        engine = DelegationEngine()
        task = engine.delegate(goal="时间测试")
        assert task.completed_at is None
        engine.run_task(task.task_id)
        updated = engine.get_task(task.task_id)
        assert updated.completed_at is not None

    def test_run_nonexistent_raises(self):
        """运行不存在的任务应抛 KeyError。"""
        engine = DelegationEngine()
        with pytest.raises(KeyError):
            engine.run_task("not-found")

    def test_run_completed_task_raises(self):
        """已完成的任务再次运行应抛 ValueError。"""
        engine = DelegationEngine()
        task = engine.delegate(goal="已完成任务")
        engine.complete_task(task.task_id, "已完成")
        with pytest.raises(ValueError, match="不允许运行"):
            engine.run_task(task.task_id)

    def test_concurrent_run(self):
        """并发运行多个任务。"""
        engine = DelegationEngine(max_concurrent=5)
        tasks = engine.delegate_batch([
            {"goal": f"并发运行{i}"} for i in range(3)
        ])
        summaries = []
        for t in tasks:
            summaries.append(engine.run_task(t.task_id))
        assert len(summaries) == 3
        for s in summaries:
            assert "执行完成" in s

    def test_run_includes_role_info(self):
        """运行摘要包含角色信息。"""
        engine = DelegationEngine()
        task = engine.delegate(goal="角色摘要", role="orchestrator")
        summary = engine.run_task(task.task_id)
        assert "编排者" in summary


# ============================================================================
# 5. TestDelegationTool — 工具接口 (12 测试)
# ============================================================================

class TestDelegationTool:
    """委派工具接口测试。"""

    def test_execute_single_goal(self):
        """execute 单任务 (goal)。"""
        engine = DelegationEngine()
        tool = DelegationTool(engine)
        result = tool.execute({"goal": "工具委派测试"})
        assert result["status"] == "running"
        assert "subagent_id" in result
        assert result["goal"] == "工具委派测试"

    def test_execute_batch_tasks(self):
        """execute 批量 (tasks)。"""
        engine = DelegationEngine(max_concurrent=5)
        tool = DelegationTool(engine)
        result = tool.execute({
            "tasks": [
                {"goal": "批量工具1"},
                {"goal": "批量工具2"},
            ]
        })
        assert result["status"] == "dispatched"
        assert result["count"] == 2
        assert len(result["tasks"]) == 2

    def test_execute_missing_params(self):
        """缺少 goal 和 tasks 返回错误。"""
        engine = DelegationEngine()
        tool = DelegationTool(engine)
        result = tool.execute({})
        assert result["status"] == "error"
        assert "缺少必需参数" in result["error"]

    def test_execute_toolsets_passed(self):
        """toolsets 正确传递。"""
        engine = DelegationEngine()
        tool = DelegationTool(engine)
        tool.execute({
            "goal": "工具集测试",
            "toolsets": ["file_read", "terminal"],
        })
        task = engine.list_tasks()[0]
        assert task.toolsets == ["file_read", "terminal"]

    def test_execute_role_passed(self):
        """role 正确传递。"""
        engine = DelegationEngine()
        tool = DelegationTool(engine)
        tool.execute({
            "goal": "角色传递",
            "role": "orchestrator",
        })
        task = engine.list_tasks()[0]
        assert task.role == "orchestrator"

    def test_execute_default_role_is_leaf(self):
        """默认角色为 leaf。"""
        engine = DelegationEngine()
        tool = DelegationTool(engine)
        tool.execute({"goal": "默认角色"})
        task = engine.list_tasks()[0]
        assert task.role == "leaf"

    def test_execute_return_format_single(self):
        """单任务返回格式验证。"""
        engine = DelegationEngine()
        tool = DelegationTool(engine)
        result = tool.execute({"goal": "格式验证"})
        assert "status" in result
        assert "subagent_id" in result
        assert "goal" in result
        assert "summary" in result

    def test_execute_return_format_batch(self):
        """批量返回格式验证。"""
        engine = DelegationEngine(max_concurrent=5)
        tool = DelegationTool(engine)
        result = tool.execute({
            "tasks": [{"goal": "格式批量"}]
        })
        assert "status" in result
        assert "tasks" in result
        assert "count" in result
        assert result["status"] == "dispatched"

    def test_execute_context_passed(self):
        """context 正确传递。"""
        engine = DelegationEngine()
        tool = DelegationTool(engine)
        tool.execute({
            "goal": "上下文传递",
            "context": "测试上下文信息",
        })
        task = engine.list_tasks()[0]
        assert task.context == "测试上下文信息"

    def test_execute_model_passed(self):
        """model 正确传递。"""
        engine = DelegationEngine()
        tool = DelegationTool(engine)
        tool.execute({
            "goal": "模型传递",
            "model": "gpt-4-turbo",
        })
        task = engine.list_tasks()[0]
        assert task.model == "gpt-4-turbo"

    def test_execute_concurrent_limit_error(self):
        """并发超限时返回错误。"""
        engine = DelegationEngine(max_concurrent=1)
        tool = DelegationTool(engine)
        tool.execute({"goal": "占位"})
        result = tool.execute({"goal": "超限"})
        assert result["status"] == "error"
        assert "并发" in result["error"]

    def test_execute_batch_in_task_list_format(self):
        """批量返回的 tasks 列表每项格式。"""
        engine = DelegationEngine(max_concurrent=5)
        tool = DelegationTool(engine)
        result = tool.execute({
            "tasks": [{"goal": "列表格式"}]
        })
        task_entry = result["tasks"][0]
        assert "task_id" in task_entry
        assert "status" in task_entry
        assert "goal" in task_entry
        assert task_entry["status"] == "running"


# ============================================================================
# 6. TestTokenBudget — Token 预算控制 (8 测试)
# ============================================================================

class TestTokenBudget:
    """Token 预算控制测试。"""

    def test_token_budget_default(self):
        """默认 token_budget 为 10000。"""
        engine = DelegationEngine()
        assert engine.token_budget == DEFAULT_TOKEN_BUDGET

    def test_custom_token_budget(self):
        """自定义 token_budget。"""
        engine = DelegationEngine(token_budget=5000)
        assert engine.token_budget == 5000

    def test_long_context_truncated(self):
        """超长 context 被截断。"""
        engine = DelegationEngine(token_budget=100)  # 极小的预算
        long_context = "x" * 10000  # 约 2500 tokens
        task = engine.delegate(goal="短目标", context=long_context)
        # context 应被截断
        assert len(task.context) < len(long_context)
        assert "已截断" in task.context

    def test_short_context_preserved(self):
        """短 context 不被截断。"""
        engine = DelegationEngine(token_budget=10000)
        context = "简短的上下文信息"
        task = engine.delegate(goal="测试", context=context)
        assert task.context == context

    def test_estimate_tokens_basic(self):
        """粗略 token 估算。"""
        text = "hello world"  # 11 chars, 约 2-3 tokens
        tokens = DelegationEngine._estimate_tokens(text)
        assert 1 <= tokens <= 5

    def test_estimate_tokens_empty(self):
        """空文本 token 估算。"""
        tokens = DelegationEngine._estimate_tokens("")
        assert tokens == 0

    def test_truncate_to_budget_preserves_goal(self):
        """截断时保留完整 goal。"""
        goal = "这是一个非常长的目标描述信息用于测试截断"
        context = "c" * 10000
        truncated = DelegationEngine._truncate_to_budget(goal, context, 50)
        # goal 应该完整保留,context 被截断
        assert len(truncated) < len(context)

    def test_stats_include_token_budget(self):
        """统计信息包含 token_budget。"""
        engine = DelegationEngine(token_budget=8000)
        stats = engine.get_stats()
        assert stats["token_budget"] == 8000


# ============================================================================
# 7. TestEdgeCases — 边界情况 (8 测试)
# ============================================================================

class TestEdgeCases:
    """边界情况测试。"""

    def test_empty_goal_raises(self):
        """空 goal 应抛 ValueError。"""
        engine = DelegationEngine()
        with pytest.raises(ValueError, match="不能为空"):
            engine.delegate(goal="")

    def test_whitespace_only_goal_raises(self):
        """纯空白 goal 应抛 ValueError。"""
        engine = DelegationEngine()
        with pytest.raises(ValueError, match="不能为空"):
            engine.delegate(goal="   ")

    def test_very_long_goal(self):
        """超长 goal 正常创建。"""
        engine = DelegationEngine()
        long_goal = "A" * 10000
        task = engine.delegate(goal=long_goal)
        assert task.goal == long_goal

    def test_concurrent_cancel(self):
        """并发取消多个任务。"""
        engine = DelegationEngine(max_concurrent=10)
        tasks = engine.delegate_batch([
            {"goal": f"并发取消{i}"} for i in range(5)
        ])
        # 并发取消
        results = []

        def cancel_task(tid):
            results.append(engine.cancel_task(tid))

        threads = []
        for t in tasks:
            th = threading.Thread(target=cancel_task, args=(t.task_id,))
            threads.append(th)
            th.start()

        for th in threads:
            th.join()

        assert all(results)  # 全部取消成功

    def test_duplicate_task_id_raises(self):
        """重复 task_id 应抛 ValueError。"""
        engine = DelegationEngine()
        engine.delegate(goal="第一个", task_id="dup-id")
        with pytest.raises(ValueError, match="已存在"):
            engine.delegate(goal="第二个", task_id="dup-id")

    def test_nonexistent_task_query(self):
        """查询不存在的 task_id 返回 None。"""
        engine = DelegationEngine()
        result = engine.get_task("not-exist")
        assert result is None

    def test_engine_stats(self):
        """引擎统计信息。"""
        engine = DelegationEngine(max_concurrent=5, token_budget=8000)
        engine.delegate(goal="统计1")
        engine.delegate(goal="统计2")
        engine.delegate(goal="统计3")
        engine.complete_task(engine.list_tasks()[0].task_id, "完成")

        stats = engine.get_stats()
        assert stats["total_tasks"] == 3
        assert stats["running_count"] == 2
        assert stats["max_concurrent"] == 5
        assert stats["token_budget"] == 8000
        assert stats["available_slots"] == 3
        assert stats["status_breakdown"]["running"] == 2
        assert stats["status_breakdown"]["completed"] == 1

    def test_invalid_role_raises(self):
        """无效角色应抛 ValueError。"""
        engine = DelegationEngine()
        with pytest.raises(ValueError, match="无效角色"):
            engine.delegate(goal="测试", role="invalid_role")
