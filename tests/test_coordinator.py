"""Elution 多 Agent 协调器测试。

测试矩阵:
  1. SubTask 数据结构
  2. AgentCoordinator 初始化
  3. decompose_task 任务分解
  4. set_tasks 手动设置任务
  5. execute_task 单任务执行
  6. dispatch_tasks 并行执行
  7. dispatch_tasks 顺序执行
  8. aggregate_results 结果汇总
  9. execute 全流程
  10. 超时处理
  11. 错误处理
"""

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.coordinator import (
    AgentCoordinator,
    SubTask,
    SubTaskResult,
    CoordinatorResult,
    TaskStatus,
)
from src.llm.base import MockLLMClient


# =============================================================================
# 测试 1-3: SubTask 数据结构
# =============================================================================

def test_subtask_default_values():
    """测试 SubTask 默认值。"""
    task = SubTask(goal="Test task")

    assert task.goal == "Test task"
    assert task.context == ""
    assert task.status == TaskStatus.PENDING
    assert task.result is None
    assert task.error is None
    assert task.duration_seconds is None
    assert len(task.task_id) == 8


def test_subtask_with_all_fields():
    """测试 SubTask 所有字段。"""
    task = SubTask(
        goal="Build feature",
        context="Use Python",
        depends_on=["task_a"],
    )

    assert task.goal == "Build feature"
    assert task.context == "Use Python"
    assert "task_a" in task.depends_on


def test_subtask_duration():
    """测试 SubTask 耗时计算。"""
    task = SubTask(goal="Test")
    task.started_at = 100.0
    task.completed_at = 105.5

    assert task.duration_seconds == 5.5


# =============================================================================
# 测试 4-6: AgentCoordinator 初始化与基本操作
# =============================================================================

def test_coordinator_init():
    """测试 AgentCoordinator 默认初始化。"""
    llm = MockLLMClient(responses=[])
    coord = AgentCoordinator(llm_client=llm)

    assert coord.llm is llm
    assert coord.max_parallel == 3
    assert coord.task_timeout == 300.0
    assert coord.tasks == []
    assert coord.results == []


def test_coordinator_custom_config():
    """测试自定义配置。"""
    llm = MockLLMClient(responses=[])
    coord = AgentCoordinator(
        llm_client=llm,
        max_parallel=5,
        task_timeout=60.0,
    )

    assert coord.max_parallel == 5
    assert coord.task_timeout == 60.0


def test_coordinator_reset():
    """测试重置协调器状态。"""
    llm = MockLLMClient(responses=[])
    coord = AgentCoordinator(llm_client=llm)

    coord.set_tasks([{"goal": "t1"}])

    coord.reset()

    assert coord.tasks == []
    assert coord.results == []


# =============================================================================
# 测试 7-9: 任务分解
# =============================================================================

def test_decompose_task_success():
    """测试 LLM 成功分解任务。"""
    json_response = '[{"goal": "Research topic", "context": "Use arxiv"}, {"goal": "Write report", "context": "In markdown"}]'
    llm = MockLLMClient(responses=[{"content": f"Here are the tasks:\n{json_response}"}])
    coord = AgentCoordinator(llm_client=llm)

    async def run():
        return await coord.decompose_task(
            goal="Research and write report",
            context="Academic paper",
        )

    tasks = asyncio.run(run())

    assert len(tasks) == 2
    assert tasks[0].goal == "Research topic"
    assert tasks[1].goal == "Write report"


def test_decompose_task_fallback():
    """测试 LLM 返回非 JSON 时降级为单个任务。"""
    llm = MockLLMClient(responses=[{"content": "Just do it all at once."}])
    coord = AgentCoordinator(llm_client=llm)

    async def run():
        return await coord.decompose_task(goal="Single task")

    tasks = asyncio.run(run())

    assert len(tasks) == 1
    assert tasks[0].goal == "Single task"


def test_decompose_task_llm_error():
    """测试 LLM 抛出异常时降级。"""
    class FailingLLM:
        async def chat(self, **kwargs):
            raise ConnectionError("No network")

    coord = AgentCoordinator(llm_client=FailingLLM())

    async def run():
        return await coord.decompose_task(goal="Task with error")

    tasks = asyncio.run(run())

    assert len(tasks) == 1
    assert tasks[0].goal == "Task with error"


# =============================================================================
# 测试 10-12: 手动设置任务
# =============================================================================

def test_set_tasks():
    """测试手动设置子任务列表。"""
    llm = MockLLMClient(responses=[])
    coord = AgentCoordinator(llm_client=llm)

    tasks = coord.set_tasks([
        {"goal": "Task A", "context": "Do X"},
        {"goal": "Task B", "context": "Do Y"},
    ])

    assert len(tasks) == 2
    assert tasks[0].goal == "Task A"
    assert tasks[1].goal == "Task B"


def test_set_tasks_empty():
    """测试空任务列表。"""
    llm = MockLLMClient(responses=[])
    coord = AgentCoordinator(llm_client=llm)

    tasks = coord.set_tasks([])

    assert len(tasks) == 0


def test_set_tasks_minimal():
    """测试仅有 goal 的任务。"""
    llm = MockLLMClient(responses=[])
    coord = AgentCoordinator(llm_client=llm)

    tasks = coord.set_tasks([{"goal": "Only goal"}])

    assert len(tasks) == 1
    assert tasks[0].goal == "Only goal"
    assert tasks[0].context == ""


# =============================================================================
# 测试 13-15: 单任务执行
# =============================================================================

def test_execute_task_success():
    """测试单任务成功执行。"""
    llm = MockLLMClient(responses=[{"content": "Task completed successfully"}])
    coord = AgentCoordinator(llm_client=llm)

    task = SubTask(goal="Do something")

    async def run():
        return await coord.execute_task(task)

    result = asyncio.run(run())

    assert result.status == TaskStatus.COMPLETED
    assert result.content == "Task completed successfully"
    assert result.error is None
    assert result.duration is not None
    assert result.duration >= 0


def test_execute_task_failure():
    """测试单任务执行失败。"""
    class FailingLLM:
        async def chat(self, **kwargs):
            raise ValueError("Something broke")

    coord = AgentCoordinator(llm_client=FailingLLM())
    task = SubTask(goal="Will fail")

    async def run():
        return await coord.execute_task(task)

    result = asyncio.run(run())

    assert result.status == TaskStatus.FAILED
    assert result.error is not None
    assert "Something broke" in result.error


async def test_execute_task_timeout():
    """测试单任务超时。"""
    class SlowLLM:
        async def chat(self, **kwargs):
            await asyncio.sleep(10)
            return {"content": "Too late"}

    coord = AgentCoordinator(llm_client=SlowLLM(), task_timeout=0.1)
    task = SubTask(goal="Slow task")

    result = await coord.execute_task(task)

    assert result.status == TaskStatus.FAILED
    assert "Timeout" in (result.error or "")


# =============================================================================
# 测试 16-18: 并行分发
# =============================================================================

def test_dispatch_parallel():
    """测试并行分发多个任务。"""
    llm = MockLLMClient(responses=[
        {"content": "Result A"},
        {"content": "Result B"},
        {"content": "Result C"},
    ])
    coord = AgentCoordinator(llm_client=llm, max_parallel=3)

    async def run():
        coord.set_tasks([
            {"goal": "Task A"},
            {"goal": "Task B"},
            {"goal": "Task C"},
        ])
        return await coord.dispatch_tasks(parallel=True)

    results = asyncio.run(run())

    assert len(results) == 3
    assert all(r.status == TaskStatus.COMPLETED for r in results)


def test_dispatch_sequential():
    """测试顺序分发。"""
    llm = MockLLMClient(responses=[
        {"content": "Result 1"},
        {"content": "Result 2"},
    ])
    coord = AgentCoordinator(llm_client=llm)

    async def run():
        coord.set_tasks([{"goal": "T1"}, {"goal": "T2"}])
        return await coord.dispatch_tasks(parallel=False)

    results = asyncio.run(run())

    assert len(results) == 2
    assert all(r.status == TaskStatus.COMPLETED for r in results)


def test_dispatch_empty():
    """测试空任务分发。"""
    llm = MockLLMClient(responses=[])
    coord = AgentCoordinator(llm_client=llm)

    async def run():
        return await coord.dispatch_tasks(parallel=True)

    results = asyncio.run(run())

    assert results == []


# =============================================================================
# 测试 19-20: 结果汇总
# =============================================================================

def test_aggregate_results_success():
    """测试成功汇总结果。"""
    llm = MockLLMClient(responses=[{"content": "Aggregated: All tasks done."}])
    coord = AgentCoordinator(llm_client=llm)

    results = [
        SubTaskResult(task_id="t1", goal="A", status=TaskStatus.COMPLETED, content="Done A"),
        SubTaskResult(task_id="t2", goal="B", status=TaskStatus.COMPLETED, content="Done B"),
    ]

    async def run():
        return await coord.aggregate_results(results, original_goal="Do A and B")

    summary = asyncio.run(run())

    assert "Aggregated" in summary


def test_aggregate_results_empty():
    """测试空结果汇总。"""
    llm = MockLLMClient(responses=[])
    coord = AgentCoordinator(llm_client=llm)

    async def run():
        return await coord.aggregate_results([])

    summary = asyncio.run(run())

    assert "No results" in summary


def test_aggregate_results_failure():
    """测试 LLM 汇总失败时返回原始结果。"""
    class FailingLLM:
        async def chat(self, **kwargs):
            raise ConnectionError("Down")

    coord = AgentCoordinator(llm_client=FailingLLM())
    results = [
        SubTaskResult(task_id="t1", goal="A", status=TaskStatus.COMPLETED, content="OK"),
    ]

    async def run():
        return await coord.aggregate_results(results)

    summary = asyncio.run(run())

    assert "Raw results" in summary
    assert "OK" in summary


# =============================================================================
# 测试 21-23: 全流程 execute()
# =============================================================================

def test_execute_full_flow():
    """测试全流程: 分解 + 并行 + 汇总。"""
    # 分解返回 2 个任务, 执行返回 2 个结果, 汇总返回 1 个
    llm = MockLLMClient(responses=[
        {"content": '[{"goal": "Part 1"}, {"goal": "Part 2"}]'},  # 分解
        {"content": "Result of part 1"},                           # 执行 1
        {"content": "Result of part 2"},                           # 执行 2
        {"content": "Final: Both parts completed."},               # 汇总
    ])
    coord = AgentCoordinator(llm_client=llm)

    async def run():
        return await coord.execute(goal="Build a feature", context="Python")

    result = asyncio.run(run())

    assert isinstance(result, CoordinatorResult)
    assert len(result.tasks) == 2
    assert result.success_count == 2
    assert result.failed_count == 0
    assert result.all_succeeded
    assert "Final" in result.aggregated_summary
    assert result.total_duration >= 0


def test_execute_no_decompose():
    """测试跳过分解，直接执行单个任务。"""
    llm = MockLLMClient(responses=[
        {"content": "Direct result"},
        {"content": "Aggregated: Direct result."},
    ])
    coord = AgentCoordinator(llm_client=llm)

    async def run():
        return await coord.execute(
            goal="Simple task",
            decompose=False,
        )

    result = asyncio.run(run())

    assert len(result.tasks) == 1
    assert result.success_count == 1


def test_execute_sequential():
    """测试顺序执行模式。"""
    llm = MockLLMClient(responses=[
        {"content": '[{"goal": "A"}, {"goal": "B"}]'},
        {"content": "Done A"},
        {"content": "Done B"},
        {"content": "Summary."},
    ])
    coord = AgentCoordinator(llm_client=llm)

    async def run():
        return await coord.execute(
            goal="Two tasks",
            parallel=False,
        )

    result = asyncio.run(run())

    assert len(result.tasks) == 2
    assert result.success_count == 2


# =============================================================================
# 测试 24-25: CoordinatorResult 数据结构
# =============================================================================

def test_coordinator_result_to_dict():
    """测试 CoordinatorResult 转字典。"""
    result = CoordinatorResult(
        tasks=[
            SubTaskResult(task_id="t1", goal="A", status=TaskStatus.COMPLETED, content="OK"),
        ],
        aggregated_summary="Summary",
        total_duration=5.5,
        success_count=1,
        failed_count=0,
    )

    d = result.to_dict()

    assert d["success_count"] == 1
    assert d["failed_count"] == 0
    assert d["total_duration"] == 5.5
    assert len(d["tasks"]) == 1


def test_coordinator_result_all_succeeded():
    """测试 all_succeeded 属性。"""
    r1 = CoordinatorResult(success_count=3, failed_count=0, tasks=[MagicMock()] * 3)
    assert r1.all_succeeded

    r2 = CoordinatorResult(success_count=2, failed_count=1, tasks=[MagicMock()] * 3)
    assert not r2.all_succeeded

    r3 = CoordinatorResult(success_count=0, failed_count=0, tasks=[])
    assert not r3.all_succeeded


def test_subtask_result_to_dict():
    """测试 SubTaskResult 转字典。"""
    result = SubTaskResult(
        task_id="abc123",
        goal="Do X",
        status=TaskStatus.COMPLETED,
        content="Done",
        duration=1.5,
    )

    d = result.to_dict()

    assert d["task_id"] == "abc123"
    assert d["goal"] == "Do X"
    assert d["status"] == "completed"
    assert d["content"] == "Done"
    assert d["duration"] == 1.5


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])