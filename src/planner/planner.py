"""Elution Planner — 自主规划器 (Facade)。

统一入口: 目标分解 + 计划执行 + 结果汇总。

用法:
    planner = Planner(llm=llm_client, config={})

    # 一步到位: 分解 + 执行
    result = await planner.plan_and_execute("Build auth system")

    # 分步: 先分解查看,再执行
    plan = await planner.plan("Build auth system")
    print(plan)  # 查看任务图
    result = await planner.execute(plan)

逆向自 Hermes writing-plans + kanban-orchestrator + plan 技能。
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

from .decomposer import GoalDecomposer
from .executor import PlanExecutor
from .graph import TaskGraph
from .models import Plan, PlanStatus, TaskNode, TaskStatus

logger = logging.getLogger(__name__)


class Planner:
    """自主规划器 — 统一入口。

    将高层目标分解为 bite-sized 子任务,按依赖关系调度执行。

    Args:
        llm: LLM 客户端
        config: 配置字典
            - max_tasks: 最大分解任务数 (默认 5)
            - max_concurrent: 最大并行执行数 (默认 3)
            - fail_fast: 任一失败即终止 (默认 False)
            - max_summary_length: 任务结果摘要最大长度 (默认 500)
    """

    def __init__(
        self,
        llm: Any,
        config: Optional[Dict] = None,
    ) -> None:
        self.config = config or {}
        self.max_tasks = self.config.get("max_tasks", 5)
        self.max_concurrent = self.config.get("max_concurrent", 3)
        self.fail_fast = self.config.get("fail_fast", False)
        self.max_summary_length = self.config.get("max_summary_length", 500)

        self.decomposer = GoalDecomposer(llm)
        self.executor = PlanExecutor(
            llm=llm,
            max_concurrent=self.max_concurrent,
            fail_fast=self.fail_fast,
        )

    def plan(
        self,
        goal: str,
        context: str = "",
        max_tasks: Optional[int] = None,
    ) -> Plan:
        """同步分解目标为计划。

        Args:
            goal: 高层目标
            context: 背景信息
            max_tasks: 覆盖默认最大任务数

        Returns:
            Plan 包含分解后的任务图
        """
        return self.decomposer.decompose(
            goal,
            context=context,
            max_tasks=max_tasks or self.max_tasks,
        )

    async def plan_async(
        self,
        goal: str,
        context: str = "",
        max_tasks: Optional[int] = None,
    ) -> Plan:
        """异步分解目标为计划。

        Args:
            goal: 高层目标
            context: 背景信息
            max_tasks: 覆盖默认最大任务数

        Returns:
            Plan 包含分解后的任务图
        """
        return await self.decomposer.decompose_async(
            goal,
            context=context,
            max_tasks=max_tasks or self.max_tasks,
        )

    def execute(self, plan: Plan) -> Dict[str, Any]:
        """同步执行计划。

        Args:
            plan: 待执行的计划

        Returns:
            执行结果字典
        """
        return self.executor.execute_sync(plan)

    async def execute_async(
        self,
        plan: Plan,
    ) -> Dict[str, Any]:
        """异步执行计划。

        Args:
            plan: 待执行的计划

        Returns:
            执行结果字典
        """
        return await self.executor.execute(plan)

    def plan_and_execute(
        self,
        goal: str,
        context: str = "",
        max_tasks: Optional[int] = None,
    ) -> Dict[str, Any]:
        """一步到位: 分解 + 执行。

        Args:
            goal: 高层目标
            context: 背景信息
            max_tasks: 覆盖默认最大任务数

        Returns:
            执行结果字典
        """
        plan = self.plan(goal, context, max_tasks)
        return self.execute(plan)

    async def plan_and_execute_async(
        self,
        goal: str,
        context: str = "",
        max_tasks: Optional[int] = None,
    ) -> Dict[str, Any]:
        """异步一步到位: 分解 + 执行。

        Args:
            goal: 高层目标
            context: 背景信息
            max_tasks: 覆盖默认最大任务数

        Returns:
            执行结果字典
        """
        plan = await self.plan_async(goal, context, max_tasks)
        return await self.execute_async(plan)

    def analyze(self, plan: Plan) -> Dict[str, Any]:
        """分析计划的任务图结构。

        返回:
            {
                "plan_id": ...,
                "total_tasks": N,
                "root_tasks": [...],
                "parallel_groups": [[...], [...]],
                "critical_path": [...],
                "max_depth": N,
                "validation_issues": [...],
            }
        """
        try:
            graph = TaskGraph(plan)
        except Exception as e:
            return {
                "plan_id": plan.plan_id,
                "error": str(e),
            }

        groups = graph.parallel_groups()
        issues = graph.validate()

        return {
            "plan_id": plan.plan_id,
            "goal": plan.goal,
            "total_tasks": len(plan.tasks),
            "root_tasks": graph.get_root_tasks(),
            "parallel_groups": groups,
            "critical_path": graph.critical_path(),
            "max_depth": len(groups),
            "validation_issues": issues,
        }

    def generate_markdown(self, plan: Plan) -> str:
        """生成 Markdown 格式的计划文档。

        逆向自 Hermes writing-plans 的 Plan Document Structure。

        Returns:
            Markdown 字符串
        """
        lines = [
            f"# {plan.goal}",
            "",
            f"**Plan ID:** `{plan.plan_id}`",
            f"**Status:** {plan.status.value}",
            f"**Tasks:** {len(plan.tasks)} total, {plan.completed_count} completed",
            "",
            "---",
            "",
        ]

        if plan.context:
            lines.append(f"**Context:** {plan.context}")
            lines.append("")
            lines.append("---")
            lines.append("")

        # 按任务图层级排序
        try:
            graph = TaskGraph(plan)
            groups = graph.parallel_groups()
            sorted_tasks = []
            for group in groups:
                for tid in group:
                    task = plan.get_task(tid)
                    if task:
                        sorted_tasks.append(task)
        except Exception:
            sorted_tasks = plan.tasks

        for i, task in enumerate(sorted_tasks, 1):
            status_icon = {
                TaskStatus.PENDING: "[ ]",
                TaskStatus.READY: "[●]",
                TaskStatus.IN_PROGRESS: "[◐]",
                TaskStatus.COMPLETED: "[x]",
                TaskStatus.FAILED: "[✗]",
                TaskStatus.CANCELLED: "[✕]",
            }.get(task.status, "[ ]")

            deps = f" (depends on: {', '.join(task.parents)})" if task.parents else ""

            lines.append(f"### Task {i}: {task.title}")
            lines.append("")
            lines.append(f"**Status:** {status_icon} {task.status.value}{deps}")
            lines.append("")

            if task.description:
                lines.append(task.description)
                lines.append("")

            if task.result:
                result = task.result[:self.max_summary_length]
                if len(task.result) > self.max_summary_length:
                    result += "..."
                lines.append(f"**Result:** {result}")
                lines.append("")

            if task.error:
                lines.append(f"**Error:** {task.error}")
                lines.append("")

            lines.append("---")
            lines.append("")

        # 任务图分析
        try:
            analysis = self.analyze(plan)
            if "error" not in analysis:
                lines.append("## Task Graph Analysis")
                lines.append("")
                lines.append(f"- **Root tasks (parallel start):** {', '.join(analysis['root_tasks'])}")
                lines.append(f"- **Parallel groups:** {len(analysis['parallel_groups'])} levels")
                lines.append(f"- **Critical path:** {' → '.join(analysis['critical_path'])}")
                lines.append(f"- **Max depth:** {analysis['max_depth']}")
                lines.append("")
        except Exception:
            pass

        return "\n".join(lines)
