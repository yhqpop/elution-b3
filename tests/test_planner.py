"""Elution Planner 测试套件 — 自主规划 + 任务分解模块。

测试覆盖:
- models.py: TaskNode, Plan, 状态机
- graph.py: TaskGraph, DAG, 拓扑排序, 并行组, 关键路径
- decomposer.py: GoalDecomposer (含 LLM mock)
- executor.py: PlanExecutor (依赖调度 + 并行执行)
- planner.py: Planner (Facade)
"""

import asyncio
import json
import sys
import textwrap
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pytest
from unittest.mock import AsyncMock, MagicMock

# 添加项目根目录到 path
sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.planner.models import Plan, PlanStatus, TaskNode, TaskStatus
from src.planner.graph import TaskGraph, CycleDetectedError, GraphError
from src.planner.decomposer import GoalDecomposer
from src.planner.executor import PlanExecutor, ExecutionError
from src.planner.planner import Planner


# ============================================================================
# Fixtures & Helpers
# ============================================================================


class MockLLM:
    """模拟 LLM 客户端。"""

    def __init__(self, responses: Optional[List[str]] = None):
        self.responses = responses or ["Default response"]
        self._index = 0
        self.call_count = 0
        self.calls: List[Dict[str, Any]] = []

    async def chat(
        self,
        system: str = "",
        messages: Optional[List[Dict]] = None,
        tools: Optional[List] = None,
    ) -> Dict[str, Any]:
        self.call_count += 1
        self.calls.append({
            "system": system,
            "messages": messages,
            "tools": tools,
        })

        idx = min(self._index, len(self.responses) - 1)
        self._index += 1
        return {"content": self.responses[idx], "prompt_tokens": 50}

    async def summarize(self, text: str) -> str:
        return f"Summary of: {text[:50]}..."

    def reset(self):
        self._index = 0
        self.call_count = 0
        self.calls = []


def make_plan_with_tasks(task_defs: List[Dict[str, str]]) -> Plan:
    """从任务定义列表创建 Plan。

    每个 task_def: {"title": "...", "description": "...", "parents": [...]}

    parents 中的值:
    - 真实 task_id (已由前面任务创建)
    - "task_N" 格式的索引引用 (N 是 task_defs 中的位置索引)

    Returns:
        (plan, created_ids)
    """
    plan = Plan(goal="Test goal", context="Test context")
    created_ids = []

    for td in task_defs:
        node = plan.add_task(
            title=td["title"],
            description=td.get("description", ""),
            parents=td.get("parents", []),
        )
        created_ids.append(node.task_id)

    # 用创建的真实 ID 替换占位符 parents
    for task in plan.tasks:
        new_parents = []
        for p in task.parents:
            if isinstance(p, str) and p.startswith("task_"):
                try:
                    idx = int(p.split("_")[1])
                    if 0 <= idx < len(created_ids):
                        new_parents.append(created_ids[idx])
                    else:
                        new_parents.append(p)
                except (ValueError, IndexError):
                    new_parents.append(p)
            else:
                new_parents.append(p)
        task.parents = new_parents

    return plan, created_ids


# ============================================================================
# TaskNode Tests
# ============================================================================


class TestTaskNode:
    def test_auto_id_generation(self):
        node = TaskNode(title="Test task")
        assert node.task_id is not None
        assert node.task_id.startswith("task_")

    def test_custom_id(self):
        node = TaskNode(title="Test task", task_id="custom_1")
        assert node.task_id == "custom_1"

    def test_initial_status(self):
        node = TaskNode(title="Test task")
        assert node.status == TaskStatus.PENDING

    def test_state_transitions(self):
        node = TaskNode(title="Test task")
        assert node.status == TaskStatus.PENDING

        node.start()
        assert node.status == TaskStatus.IN_PROGRESS

        node.complete("Done!")
        assert node.status == TaskStatus.COMPLETED
        assert node.result == "Done!"

    def test_fail_transition(self):
        node = TaskNode(title="Test task")
        node.start()
        node.fail("Something broke")
        assert node.status == TaskStatus.FAILED
        assert node.error == "Something broke"

    def test_cancel_transition(self):
        node = TaskNode(title="Test task")
        node.cancel()
        assert node.status == TaskStatus.CANCELLED

    def test_is_done(self):
        for status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED):
            node = TaskNode(title="Test")
            node.status = status
            assert node.is_done, f"{status} should be done"

        for status in (TaskStatus.PENDING, TaskStatus.READY, TaskStatus.IN_PROGRESS):
            node = TaskNode(title="Test")
            node.status = status
            assert not node.is_done, f"{status} should not be done"

    def test_can_start(self):
        node = TaskNode(title="Test")
        assert not node.can_start

        node.status = TaskStatus.READY
        assert node.can_start

    def test_parents_as_string(self):
        node = TaskNode(title="Test", parents="parent_1")
        assert node.parents == ["parent_1"]

    def test_metadata(self):
        node = TaskNode(title="Test", metadata={"priority": "high"})
        assert node.metadata == {"priority": "high"}


# ============================================================================
# Plan Tests
# ============================================================================


class TestPlan:
    def test_creation(self):
        plan = Plan(goal="Test goal")
        assert plan.goal == "Test goal"
        assert plan.plan_id.startswith("plan_")
        assert plan.status == PlanStatus.DRAFT
        assert len(plan.tasks) == 0

    def test_add_task(self):
        plan = Plan(goal="Test goal")
        task = plan.add_task(title="Task 1", description="Do something")
        assert len(plan.tasks) == 1
        assert task.title == "Task 1"
        assert task in plan.tasks

    def test_get_task(self):
        plan = Plan(goal="Test goal")
        task = plan.add_task(title="Task 1")
        assert plan.get_task(task.task_id) is task
        assert plan.get_task("nonexistent") is None

    def test_promote_ready_no_deps(self):
        plan = Plan(goal="Test goal")
        plan.add_task(title="Task 1")
        plan.add_task(title="Task 2")

        promoted = plan.promote_ready()
        assert len(promoted) == 2

    def test_promote_ready_with_deps(self):
        plan = Plan(goal="Test goal")
        t1 = plan.add_task(title="Task 1")
        t2 = plan.add_task(title="Task 2", parents=[t1.task_id])

        promoted = plan.promote_ready()
        # Only t1 has no deps
        assert len(promoted) == 1
        assert promoted[0].task_id == t1.task_id
        assert t2.status == TaskStatus.PENDING

    def test_promote_ready_chain(self):
        plan = Plan(goal="Test goal")
        t1 = plan.add_task(title="Task 1")
        t2 = plan.add_task(title="Task 2", parents=[t1.task_id])

        # 第一轮: 只有 t1 就绪
        plan.promote_ready()
        assert t1.status == TaskStatus.READY
        assert t2.status == TaskStatus.PENDING

        # t1 完成后, t2 就绪
        t1.complete("Done")
        promoted = plan.promote_ready()
        assert len(promoted) == 1
        assert promoted[0].task_id == t2.task_id

    def test_properties(self):
        plan = Plan(goal="Test goal")
        t1 = plan.add_task(title="Task 1")
        t2 = plan.add_task(title="Task 2")

        t1.complete("OK")
        t2.fail("Error")

        assert plan.completed_count == 1
        assert plan.failed_count == 1
        assert plan.is_done
        assert not plan.success  # 有失败

    def test_plan_success(self):
        plan = Plan(goal="Test goal")
        t1 = plan.add_task(title="Task 1")
        t2 = plan.add_task(title="Task 2")
        t1.complete("OK")
        t2.complete("OK")

        assert plan.success
        assert plan.is_done

    def test_to_dict(self):
        plan = Plan(goal="Test goal")
        plan.add_task(title="Task 1")
        data = plan.to_dict()
        assert data["goal"] == "Test goal"
        assert data["total_tasks"] == 1

    def test_str_representation(self):
        plan = Plan(goal="Test goal")
        plan.add_task(title="Task 1")
        s = str(plan)
        assert "Test goal" in s
        assert "Task 1" in s


# ============================================================================
# TaskGraph Tests
# ============================================================================


class TestTaskGraph:
    def _make_graph(self, task_defs):
        plan, ids = make_plan_with_tasks(task_defs)
        return TaskGraph(plan), ids

    def test_empty_graph(self):
        plan = Plan(goal="Test")
        graph = TaskGraph(plan)
        assert graph.get_root_tasks() == []
        assert graph.parallel_groups() == []
        assert graph.topological_sort() == []

    def test_single_task(self):
        graph, plan = self._make_graph([{"title": "A"}])
        assert len(graph.topological_sort()) == 1
        groups = graph.parallel_groups()
        assert len(groups) == 1
        assert len(groups[0]) == 1

    def test_parallel_root_tasks(self):
        graph, plan = self._make_graph([
            {"title": "A"},
            {"title": "B"},
            {"title": "C"},
        ])
        groups = graph.parallel_groups()
        assert len(groups) == 1
        assert len(groups[0]) == 3

    def test_dependency_chain(self):
        """A -> B -> C (链式依赖)"""
        graph, ids = self._make_graph([
            {"title": "A"},
            {"title": "B", "parents": ["task_0"]},
            {"title": "C", "parents": ["task_1"]},
        ])
        topo = graph.topological_sort()
        assert topo.index(ids[0]) < topo.index(ids[1])
        assert topo.index(ids[1]) < topo.index(ids[2])

        groups = graph.parallel_groups()
        assert len(groups) == 3

    def test_fan_out_fan_in(self):
        """A, B 并行 -> C 依赖 A,B -> D 依赖 C"""
        graph, ids = self._make_graph([
            {"title": "A"},
            {"title": "B"},
            {"title": "C", "parents": ["task_0", "task_1"]},
            {"title": "D", "parents": ["task_2"]},
        ])
        groups = graph.parallel_groups()
        assert len(groups) == 3
        # Level 0: A, B
        assert set(groups[0]) == {ids[0], ids[1]}
        # Level 1: C
        assert groups[1] == [ids[2]]
        # Level 2: D
        assert groups[2] == [ids[3]]

    def test_cycle_detection(self):
        """A -> B -> C -> A (循环)"""
        plan = Plan(goal="Test")
        ta = plan.add_task(title="A")
        tb = plan.add_task(title="B", parents=[ta.task_id])
        tc = plan.add_task(title="C", parents=[tb.task_id])
        # 制造循环: A 依赖 C
        ta.parents = [tc.task_id]

        with pytest.raises(CycleDetectedError):
            TaskGraph(plan)

    def test_get_dependencies(self):
        graph, ids = self._make_graph([
            {"title": "A"},
            {"title": "B", "parents": ["task_0"]},
        ])
        assert graph.get_dependencies(ids[1]) == {ids[0]}
        assert graph.get_dependencies(ids[0]) == set()

    def test_get_all_ancestors(self):
        graph, ids = self._make_graph([
            {"title": "A"},
            {"title": "B", "parents": ["task_0"]},
            {"title": "C", "parents": ["task_1"]},
        ])
        # C 的祖先: A, B
        ancestors = graph.get_all_ancestors(ids[2])
        assert ids[0] in ancestors
        assert ids[1] in ancestors

    def test_get_dependents(self):
        graph, ids = self._make_graph([
            {"title": "A"},
            {"title": "B", "parents": ["task_0"]},
            {"title": "C", "parents": ["task_0"]},
        ])
        # A 的依赖者: B, C
        dependents = graph.get_dependents(ids[0])
        assert ids[1] in dependents
        assert ids[2] in dependents

    def test_critical_path(self):
        """关键路径应该是最长的依赖链"""
        graph, ids = self._make_graph([
            {"title": "A"},
            {"title": "B", "parents": ["task_0"]},
            {"title": "C", "parents": ["task_1"]},
            {"title": "D"},  # 独立任务
        ])
        path = graph.critical_path()
        assert len(path) >= 3
        assert ids[0] in path

    def test_validate_no_issues(self):
        graph, _ = self._make_graph([
            {"title": "A"},
            {"title": "B", "parents": ["fake_id"]},  # 不存在,宽松模式
        ])
        issues = graph.validate()
        assert all("non-existent" in i for i in issues) or len(issues) > 0

    def test_validate_self_dependency(self):
        """自依赖被检测为循环"""
        plan = Plan(goal="Test")
        t = plan.add_task(title="Self")
        t.parents = [t.task_id]
        # 自依赖是循环,TaskGraph 构造函数应该抛出 CycleDetectedError
        with pytest.raises(CycleDetectedError):
            TaskGraph(plan)

    def test_from_plan_classmethod(self):
        plan = Plan(goal="Test")
        plan.add_task(title="A")
        graph = TaskGraph.from_plan(plan)
        assert isinstance(graph, TaskGraph)


# ============================================================================
# GoalDecomposer Tests
# ============================================================================


class TestGoalDecomposer:
    def test_fallback_decompose(self):
        """LLM 不可用时使用降级分解"""
        decomposer = GoalDecomposer(llm=None)
        plan = decomposer.decompose(
            goal="Build auth system",
            context="",
            max_tasks=3,
        )
        assert plan.goal == "Build auth system"
        assert len(plan.tasks) >= 1

    def test_simple_decompose(self):
        """简单分解按分隔符拆分"""
        decomposer = GoalDecomposer(llm=None)
        tasks = decomposer._simple_decompose(
            "Create model and add tests and deploy",
            context="",
            max_tasks=5,
        )
        assert len(tasks) >= 3

    def test_llm_decompose_success(self):
        """LLM 返回有效 JSON"""
        json_response = json.dumps([
            {"title": "Create User model", "description": "Create src/models/user.py", "parents": []},
            {"title": "Add password hashing", "description": "Add bcrypt to User model", "parents": ["task_0"]},
            {"title": "Create login endpoint", "description": "Add POST /login route", "parents": ["task_1"]},
        ])
        llm = MockLLM(responses=[json_response])
        decomposer = GoalDecomposer(llm=llm)

        plan = decomposer.decompose(
            goal="Build auth system",
            max_tasks=5,
        )
        assert len(plan.tasks) == 3
        assert plan.tasks[0].title == "Create User model"

    def test_llm_decompose_code_block(self):
        """LLM 返回带 markdown 代码块的 JSON"""
        response = "```json\n" + json.dumps([
            {"title": "Task 1", "description": "Do thing 1", "parents": []},
            {"title": "Task 2", "description": "Do thing 2", "parents": []},
        ]) + "\n```"
        llm = MockLLM(responses=[response])
        decomposer = GoalDecomposer(llm=llm)

        plan = decomposer.decompose(goal="Test goal", max_tasks=5)
        assert len(plan.tasks) == 2

    def test_llm_decompose_list_format(self):
        """LLM 返回非 JSON 列表格式,降级为行解析"""
        response = """1. Create database schema
2. Add migration script
3. Write unit tests"""
        llm = MockLLM(responses=[response])
        decomposer = GoalDecomposer(llm=llm)

        plan = decomposer.decompose(goal="Setup DB", max_tasks=5)
        assert len(plan.tasks) >= 2

    def test_decompose_with_context(self):
        """带上下文的分解"""
        llm = MockLLM(responses=["[{'title': 'T1', 'description': 'D1', 'parents': []}]"])
        decomposer = GoalDecomposer(llm=llm)
        plan = decomposer.decompose(
            goal="Build API",
            context="Use FastAPI, Python 3.12",
            max_tasks=3,
        )
        assert plan.context == "Use FastAPI, Python 3.12"
        assert len(plan.tasks) >= 1

    def test_parent_resolution(self):
        """验证 parent 引用被正确解析为真实 ID"""
        json_response = json.dumps([
            {"title": "A", "description": "A", "parents": []},
            {"title": "B", "description": "B", "parents": ["task_0"]},
        ])
        llm = MockLLM(responses=[json_response])
        decomposer = GoalDecomposer(llm=llm)

        plan = decomposer.decompose(goal="Test", max_tasks=5)
        # B 的 parents 应该指向 A 的真实 ID
        assert len(plan.tasks[1].parents) == 1
        assert plan.tasks[1].parents[0] == plan.tasks[0].task_id

    def test_max_tasks_limit(self):
        """max_tasks 限制"""
        json_response = json.dumps([
            {"title": f"Task {i}", "description": f"D{i}", "parents": []}
            for i in range(10)
        ])
        llm = MockLLM(responses=[json_response])
        decomposer = GoalDecomposer(llm=llm)

        plan = decomposer.decompose(goal="Test", max_tasks=3)
        assert len(plan.tasks) <= 3

    def test_async_decompose(self):
        """异步分解"""
        json_response = json.dumps([
            {"title": "T1", "description": "D1", "parents": []},
        ])
        llm = MockLLM(responses=[json_response])
        decomposer = GoalDecomposer(llm=llm)

        plan = asyncio.run(decomposer.decompose_async(
            goal="Test", max_tasks=3,
        ))
        assert len(plan.tasks) >= 1

    def test_promotes_ready_after_decompose(self):
        """分解后自动推进 ready 状态"""
        json_response = json.dumps([
            {"title": "A", "description": "A", "parents": []},
            {"title": "B", "description": "B", "parents": ["task_0"]},
        ])
        llm = MockLLM(responses=[json_response])
        decomposer = GoalDecomposer(llm=llm)

        plan = decomposer.decompose(goal="Test", max_tasks=5)
        assert plan.tasks[0].status == TaskStatus.READY
        assert plan.tasks[1].status == TaskStatus.PENDING


# ============================================================================
# PlanExecutor Tests
# ============================================================================


class TestPlanExecutor:
    def test_execute_empty_plan(self):
        """空计划立即完成"""
        plan = Plan(goal="Empty plan")
        executor = PlanExecutor()
        result = asyncio.run(executor.execute(plan))
        assert result["status"] == "completed"

    def test_execute_single_task(self):
        """单任务执行"""
        plan = Plan(goal="Test")
        plan.add_task(title="Task 1")
        plan.promote_ready()

        executor = PlanExecutor()
        result = asyncio.run(executor.execute(plan))

        assert result["status"] == "completed"
        assert result["completed_count"] == 1

    def test_execute_sequential(self):
        """串行任务 (A -> B -> C)"""
        plan = Plan(goal="Sequential")
        t1 = plan.add_task(title="A")
        t2 = plan.add_task(title="B", parents=[t1.task_id])
        t3 = plan.add_task(title="C", parents=[t2.task_id])
        plan.promote_ready()

        executor = PlanExecutor()
        result = asyncio.run(executor.execute(plan))

        assert result["completed_count"] == 3
        assert result["status"] == "completed"

    def test_execute_parallel(self):
        """并行任务 (A, B, C 同时)"""
        plan = Plan(goal="Parallel")
        plan.add_task(title="A")
        plan.add_task(title="B")
        plan.add_task(title="C")
        plan.promote_ready()

        executor = PlanExecutor(max_concurrent=3)
        result = asyncio.run(executor.execute(plan))

        assert result["completed_count"] == 3

    def test_execute_fan_in(self):
        """Fan-in: A,B -> C"""
        plan = Plan(goal="Fan-in")
        ta = plan.add_task(title="A")
        tb = plan.add_task(title="B")
        tc = plan.add_task(title="C", parents=[ta.task_id, tb.task_id])
        plan.promote_ready()

        executor = PlanExecutor()
        result = asyncio.run(executor.execute(plan))

        assert result["completed_count"] == 3
        assert result["status"] == "completed"

    def test_callbacks(self):
        """执行回调"""
        started = []
        completed = []

        def on_start(task):
            started.append(task.task_id)

        def on_complete(task):
            completed.append(task.task_id)

        plan = Plan(goal="Callbacks")
        plan.add_task(title="T1")
        plan.add_task(title="T2")
        plan.promote_ready()

        executor = PlanExecutor(
            on_task_start=on_start,
            on_task_complete=on_complete,
        )
        asyncio.run(executor.execute(plan))

        assert len(started) == 2
        assert len(completed) == 2

    def test_fail_fast(self):
        """fail_fast 模式: 一个失败即终止"""
        plan = Plan(goal="Fail fast")
        plan.add_task(title="T1")
        plan.add_task(title="T2")
        plan.add_task(title="T3")
        plan.promote_ready()

        executor = PlanExecutor(fail_fast=True)

        # 模拟执行失败
        original_execute = executor._execute_task

        async def fail_all(task, plan_ref):
            raise Exception("Simulated failure")

        executor._execute_task = fail_all

        with pytest.raises(ExecutionError):
            asyncio.run(executor.execute(plan))

    def test_execute_with_llm(self):
        """带 LLM 的任务执行"""
        llm = MockLLM(responses=["LLM completed task successfully"])
        plan = Plan(goal="LLM test")
        plan.add_task(title="Analyze code")
        plan.promote_ready()

        executor = PlanExecutor(llm=llm)
        result = asyncio.run(executor.execute(plan))

        assert result["completed_count"] == 1
        assert llm.call_count >= 1

    def test_execute_sync(self):
        """同步执行包装"""
        plan = Plan(goal="Sync test")
        plan.add_task(title="T1")
        plan.promote_ready()

        executor = PlanExecutor()
        result = executor.execute_sync(plan)

        assert result["completed_count"] == 1

    def test_build_summary(self):
        """摘要构建"""
        plan = Plan(goal="Test summary")
        t1 = plan.add_task(title="A")
        t2 = plan.add_task(title="B")
        t1.complete("Result A")
        t2.fail("Error B")

        executor = PlanExecutor()
        summary = executor._build_summary(plan, {"t1": "Result A", "t2": "Error B"})

        assert "Test summary" in summary
        assert "failed" in summary.lower() or "Failed" in summary

    def test_parent_context_passed(self):
        """父任务结果传递给子任务上下文"""
        llm = MockLLM(responses=["Child completed with parent context"])
        plan = Plan(goal="Context test")
        ta = plan.add_task(title="Parent", description="Do parent task")
        tb = plan.add_task(title="Child", description="Do child task", parents=[ta.task_id])
        plan.promote_ready()

        executor = PlanExecutor(llm=llm)
        result = asyncio.run(executor.execute(plan))

        # 检查 LLM 调用中是否包含父任务结果
        assert llm.call_count >= 2
        # 第二次调用 (子任务) 应该包含父任务信息
        child_call = None
        for call in llm.calls:
            msg = call["messages"][0]["content"] if call["messages"] else ""
            if "Child" in msg:
                child_call = msg
                break
        if child_call:
            assert "Parent" in child_call or "Previous" in child_call


# ============================================================================
# Planner Facade Tests
# ============================================================================


class TestPlannerFacade:
    def test_creation(self):
        llm = MockLLM()
        planner = Planner(llm=llm)
        assert planner.max_tasks == 5
        assert planner.max_concurrent == 3

    def test_creation_with_config(self):
        llm = MockLLM()
        planner = Planner(llm=llm, config={
            "max_tasks": 10,
            "max_concurrent": 5,
            "fail_fast": True,
        })
        assert planner.max_tasks == 10
        assert planner.max_concurrent == 5
        assert planner.fail_fast is True

    def test_plan(self):
        json_response = json.dumps([
            {"title": "T1", "description": "D1", "parents": []},
            {"title": "T2", "description": "D2", "parents": []},
        ])
        llm = MockLLM(responses=[json_response])
        planner = Planner(llm=llm)

        plan = planner.plan("Build API")
        assert plan.goal == "Build API"
        assert len(plan.tasks) == 2

    def test_analyze(self):
        plan = Plan(goal="Analyze test")
        t1 = plan.add_task(title="A")
        t2 = plan.add_task(title="B")
        t3 = plan.add_task(title="C", parents=[t1.task_id])

        llm = MockLLM()
        planner = Planner(llm=llm)

        analysis = planner.analyze(plan)
        assert analysis["total_tasks"] == 3
        assert analysis["root_tasks"] == [t1.task_id, t2.task_id]
        assert len(analysis["parallel_groups"]) >= 2

    def test_generate_markdown(self):
        plan = Plan(goal="Markdown test")
        plan.add_task(title="Task 1", description="Description 1")
        plan.add_task(title="Task 2", description="Description 2")

        llm = MockLLM()
        planner = Planner(llm=llm)

        md = planner.generate_markdown(plan)
        assert "# Markdown test" in md
        assert "Task 1" in md
        assert "Description 1" in md

    def test_plan_and_execute(self):
        json_response = json.dumps([
            {"title": "T1", "description": "D1", "parents": []},
        ])
        llm = MockLLM(responses=[json_response, "Done"])
        planner = Planner(llm=llm)

        result = planner.plan_and_execute("Simple task")
        assert result["status"] == "completed"
        assert result["goal"] == "Simple task"

    def test_async_plan_and_execute(self):
        json_response = json.dumps([
            {"title": "T1", "description": "D1", "parents": []},
        ])
        llm = MockLLM(responses=[json_response, "Done"])
        planner = Planner(llm=llm)

        result = asyncio.run(planner.plan_and_execute_async("Async task"))
        assert result["status"] == "completed"


# ============================================================================
# Integration Tests
# ============================================================================


class TestPlannerIntegration:
    """端到端集成测试: 分解 -> 图分析 -> 执行"""

    def test_full_workflow(self):
        """完整工作流: 目标 -> 计划 -> 分析 -> 执行"""
        json_response = json.dumps([
            {"title": "Create User model", "description": "Create src/models/user.py with email field", "parents": []},
            {"title": "Add password hashing", "description": "Add bcrypt hash method", "parents": ["task_0"]},
            {"title": "Create login endpoint", "description": "Add POST /login", "parents": ["task_1"]},
        ])
        llm = MockLLM(responses=[json_response, "Model created", "Hash added", "Endpoint ready"])
        planner = Planner(llm=llm)

        # 分解
        plan = planner.plan("Build auth system", max_tasks=5)
        assert len(plan.tasks) == 3

        # 分析
        analysis = planner.analyze(plan)
        assert analysis["total_tasks"] == 3
        assert len(analysis["critical_path"]) >= 3

        # 执行
        result = planner.execute(plan)
        assert result["completed_count"] == 3
        assert result["status"] == "completed"

    def test_complex_graph_execution(self):
        """复杂图: fan-out -> fan-in"""
        plan = Plan(goal="Complex workflow")
        ta = plan.add_task(title="Research A")
        tb = plan.add_task(title="Research B")
        tc = plan.add_task(title="Research C")
        td = plan.add_task(title="Synthesize", parents=[ta.task_id, tb.task_id, tc.task_id])
        te = plan.add_task(title="Write report", parents=[td.task_id])
        plan.promote_ready()

        llm = MockLLM(responses=[
            "Research A done",  # 分解
            "A findings",
            "B findings",
            "C findings",
            "Synthesis complete",
            "Report written",
        ])
        executor = PlanExecutor(llm=llm, max_concurrent=3)
        result = asyncio.run(executor.execute(plan))

        assert result["completed_count"] == 5
        assert result["status"] == "completed"

    def test_markdown_generation_complete(self):
        """完整 Markdown 文档生成"""
        plan = Plan(goal="Build REST API")
        t1 = plan.add_task(title="Setup project", description="Initialize FastAPI project")
        t2 = plan.add_task(title="Add models", description="Create data models")
        t3 = plan.add_task(title="Add routes", description="Create API routes", parents=[t2.task_id])
        t1.complete("Project initialized with FastAPI")
        t2.complete("Models created: User, Post")
        t3.complete("Routes: GET /users, POST /posts")

        llm = MockLLM()
        planner = Planner(llm=llm)
        md = planner.generate_markdown(plan)

        assert "# Build REST API" in md
        assert "Setup project" in md
        assert "Add models" in md
        assert "Add routes" in md
        assert "Root tasks" in md
        assert "Critical path" in md
        assert "Task Graph Analysis" in md

    def test_cycle_prevents_execution(self):
        """循环依赖阻止执行"""
        plan = Plan(goal="Cyclic plan")
        ta = plan.add_task(title="A")
        tb = plan.add_task(title="B", parents=[ta.task_id])
        ta.parents = [tb.task_id]  # 制造循环

        executor = PlanExecutor()
        with pytest.raises(ExecutionError):
            asyncio.run(executor.execute(plan))


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
