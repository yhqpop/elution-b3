"""Elution Planner — PlanExecutor: 依赖感知的计划执行器。

逆向自 Hermes subagent-driven-development + kanban-orchestrator 的执行模式。

核心概念:
- 依赖门控: 任务只有在所有 parent 完成后才变为 ready
- 并行调度: 同一并行组内的任务可同时执行
- 状态机: pending -> ready -> in_progress -> completed/failed
- 上下文链: 子任务可以访问父任务的结果作为上下文

用法:
    executor = PlanExecutor(llm=llm, max_concurrent=3)
    result = await executor.execute(plan)
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Dict, List, Optional, Set

from .graph import TaskGraph, CycleDetectedError
from .models import Plan, PlanStatus, TaskNode, TaskStatus

logger = logging.getLogger(__name__)


# 任务执行回调类型
TaskCallback = Callable[[TaskNode], Any]  # 可以返回 str 或 awaitable


class ExecutionError(Exception):
    """执行错误。"""
    pass


class PlanExecutor:
    """依赖感知的计划执行器。

    调度策略:
    1. 推进 ready 状态 (检查依赖)
    2. 获取当前并行组
    3. 并行执行 ready 任务
    4. 重复直到所有任务完成或遇到失败

    用法:
        executor = PlanExecutor(llm=llm, max_concurrent=3)
        result = await executor.execute(plan)
    """

    def __init__(
        self,
        llm: Any = None,
        max_concurrent: int = 3,
        on_task_start: Optional[TaskCallback] = None,
        on_task_complete: Optional[TaskCallback] = None,
        on_task_fail: Optional[TaskCallback] = None,
        fail_fast: bool = False,
    ) -> None:
        """
        Args:
            llm: LLM 客户端 (用于子任务执行)
            max_concurrent: 最大并行任务数
            on_task_start: 任务开始回调
            on_task_complete: 任务完成回调
            on_task_fail: 任务失败回调
            fail_fast: 任一任务失败即终止整个计划
        """
        self.llm = llm
        self.max_concurrent = max_concurrent
        self.on_task_start = on_task_start
        self.on_task_complete = on_task_complete
        self.on_task_fail = on_task_fail
        self.fail_fast = fail_fast

    async def execute(self, plan: Plan) -> Dict[str, Any]:
        """执行计划。

        Args:
            plan: 待执行的计划

        Returns:
            {
                "plan_id": plan.plan_id,
                "status": "completed" | "failed",
                "goal": plan.goal,
                "completed_count": N,
                "failed_count": N,
                "task_results": {task_id: result_string},
                "summary": 执行摘要
            }
        """
        plan.status = PlanStatus.RUNNING
        logger.info("Executing plan %s: %s", plan.plan_id, plan.goal)

        # 构建任务图
        try:
            graph = TaskGraph(plan)
        except CycleDetectedError as e:
            plan.status = PlanStatus.FAILED
            raise ExecutionError(f"Cannot execute plan with cycle: {e}") from e

        task_results: Dict[str, str] = {}
        semaphore = asyncio.Semaphore(self.max_concurrent)

        while not plan.is_done:
            # 推进 ready 状态
            promoted = plan.promote_ready()
            if promoted:
                logger.info(
                    "Promoted %d tasks to ready: %s",
                    len(promoted),
                    [t.task_id for t in promoted],
                )

            # 获取当前并行组
            ready = plan.ready_tasks
            if not ready:
                # 没有 ready 任务,但有未完成的任务 -> 死锁或全部阻塞
                pending = [t for t in plan.tasks if t.status == TaskStatus.PENDING]
                in_progress = [
                    t for t in plan.tasks
                    if t.status == TaskStatus.IN_PROGRESS
                ]

                if not in_progress and pending:
                    # 死锁: 有 pending 但没有 ready,也没有 in_progress
                    logger.error(
                        "Deadlock detected: %d pending tasks with no ready tasks",
                        len(pending),
                    )
                    for t in pending:
                        t.fail("Blocked by unmet dependencies (deadlock)")
                    break
                # 等待 in_progress 任务完成
                await asyncio.sleep(0.1)
                continue

            # 并行执行 ready 任务
            async def _run_task(task: TaskNode) -> None:
                async with semaphore:
                    # 通知开始
                    if self.on_task_start:
                        result = self.on_task_start(task)
                        if asyncio.iscoroutine(result):
                            await result

                    task.start()
                    logger.info("Executing task %s: %s", task.task_id, task.title)

                    try:
                        result_text = await self._execute_task(task, plan)
                        task.complete(result_text)
                        task_results[task.task_id] = result_text

                        if self.on_task_complete:
                            callback_result = self.on_task_complete(task)
                            if asyncio.iscoroutine(callback_result):
                                await callback_result

                    except Exception as e:
                        error_msg = str(e)
                        task.fail(error_msg)
                        task_results[task.task_id] = f"ERROR: {error_msg}"

                        if self.on_task_fail:
                            callback_result = self.on_task_fail(task)
                            if asyncio.iscoroutine(callback_result):
                                await callback_result

                        if self.fail_fast:
                            logger.error(
                                "fail_fast: task %s failed, aborting plan",
                                task.task_id,
                            )
                            # 取消所有未完成的任务
                            for t in plan.tasks:
                                if not t.is_done:
                                    t.cancel()
                            raise ExecutionError(
                                f"Task {task.task_id} failed: {error_msg}"
                            )

            # 并发执行当前批次
            gathered = await asyncio.gather(
                *[_run_task(t) for t in ready],
                return_exceptions=True,
            )
            # 检查是否有异常需要重新抛出
            for result in gathered:
                if isinstance(result, ExecutionError):
                    raise result

        # 最终状态
        if plan.failed_count > 0:
            plan.status = PlanStatus.FAILED
        elif plan.is_done:
            plan.status = PlanStatus.COMPLETED

        return {
            "plan_id": plan.plan_id,
            "status": plan.status.value,
            "goal": plan.goal,
            "total_tasks": len(plan.tasks),
            "completed_count": plan.completed_count,
            "failed_count": plan.failed_count,
            "task_results": task_results,
            "summary": self._build_summary(plan, task_results),
        }

    async def _execute_task(
        self, task: TaskNode, plan: Plan
    ) -> str:
        """执行单个任务。

        默认实现: 调用 LLM 执行任务。
        子类可以重写此方法以使用不同的执行策略。

        Args:
            task: 要执行的任务
            plan: 所属计划

        Returns:
            执行结果摘要
        """
        if self.llm is None:
            return f"[Task {task.task_id} executed: {task.title}]"

        # 收集父任务结果作为上下文
        parent_results = self._gather_parent_results(task, plan)

        # 构建任务提示
        task_prompt = self._build_task_prompt(task, parent_results)

        try:
            response = await self.llm.chat(
                system=(
                    "You are an autonomous agent executing a specific task. "
                    "Complete the task and return a concise summary of what you did."
                ),
                messages=[{"role": "user", "content": task_prompt}],
                tools=None,
            )
            return response.get("content", f"[Completed: {task.title}]")
        except Exception as e:
            logger.error("Task execution failed for %s: %s", task.task_id, e)
            raise ExecutionError(f"LLM execution failed: {e}")

    def _gather_parent_results(
        self, task: TaskNode, plan: Plan
    ) -> List[str]:
        """收集父任务的结果作为上下文。"""
        results: List[str] = []
        for parent_id in task.parents:
            parent = plan.get_task(parent_id)
            if parent and parent.result:
                results.append(f"[{parent.title}]: {parent.result}")
        return results

    def _build_task_prompt(
        self, task: TaskNode, parent_results: List[str]
    ) -> str:
        """构建任务执行提示。"""
        parts = [
            f"Execute the following task:\n\n",
            f"**Title:** {task.title}\n",
            f"**Description:** {task.description}\n",
        ]

        if parent_results:
            parts.append("\n**Previous task results for context:**\n")
            for pr in parent_results:
                parts.append(f"- {pr}\n")

        parts.append("\nComplete this task and return a concise summary of your actions and results.")

        return "".join(parts)

    def _build_summary(
        self, plan: Plan, task_results: Dict[str, str]
    ) -> str:
        """构建执行摘要。"""
        lines = [
            f"=== Plan Execution Summary ===",
            f"Goal: {plan.goal}",
            f"Status: {plan.status.value}",
            f"Completed: {plan.completed_count}/{len(plan.tasks)}",
            f"Failed: {plan.failed_count}",
            "",
        ]

        for task in plan.tasks:
            status_icon = {
                TaskStatus.COMPLETED: "✓",
                TaskStatus.FAILED: "✗",
                TaskStatus.CANCELLED: "✕",
            }.get(task.status, "?")

            lines.append(f"  [{status_icon}] {task.task_id}: {task.title}")
            if task.result and task.status == TaskStatus.COMPLETED:
                summary = task.result[:100]
                if len(task.result) > 100:
                    summary += "..."
                lines.append(f"      → {summary}")
            elif task.error:
                lines.append(f"      ERROR: {task.error[:100]}")

        return "\n".join(lines)

    def execute_sync(self, plan: Plan) -> Dict[str, Any]:
        """同步执行 (包装异步)。

        Args:
            plan: 待执行的计划

        Returns:
            执行结果字典
        """
        import asyncio
        return asyncio.run(self.execute(plan))
