"""Elution Agent Coordinator — 多智能体协调器。

逆向自 Hermes delegate_tool.py 的 delegate_task() 和 _execute_delegation()。

核心能力:
- 任务分解: 将复杂任务拆解为子任务列表
- 串行执行: 子任务顺序执行,每个结果影响下一个
- 并行执行: 独立子任务同时执行,最后聚合
- 结果聚合: 合并多个子智能体结果为统一摘要
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

from .subagent import SubAgent, SubAgentResult, SubAgentTask

logger = logging.getLogger(__name__)


# ============================================================================
# 协调器
# ============================================================================

class AgentCoordinator:
    """多智能体协调器。

    管理子智能体的创建、调度、执行和结果聚合。

    Args:
        llm: LLM 客户端 (共享)
        max_concurrent: 最大并行子智能体数
        default_max_turns: 默认子智能体最大轮次
        default_timeout: 默认超时秒数
    """

    def __init__(
        self,
        llm: Any,
        max_concurrent: int = 3,
        default_max_turns: int = 50,
        default_timeout: Optional[float] = None,
    ):
        self.llm = llm
        self.max_concurrent = max_concurrent
        self.default_max_turns = default_max_turns
        self.default_timeout = default_timeout

    def _create_agent(
        self,
        task: SubAgentTask,
        agent_id: Optional[str] = None,
    ) -> SubAgent:
        """为任务创建子智能体。"""
        return SubAgent(
            agent_id=agent_id or f"agent_{task.task_id}",
            llm=self.llm,
            allowed_toolsets=task.toolsets,
            max_turns=task.max_turns or self.default_max_turns,
            timeout=self.default_timeout,
            role=task.role,
        )

    async def run_sequential(
        self,
        tasks: List[SubAgentTask],
        context_chain: bool = True,
    ) -> List[SubAgentResult]:
        """串行执行子任务。

        Args:
            tasks: 任务列表
            context_chain: 是否将前一个结果作为下一个的上下文

        Returns:
            按任务顺序排列的结果列表
        """
        results: List[SubAgentResult] = []
        previous_summary = ""

        for i, task in enumerate(tasks):
            logger.info("Sequential task %d/%d: %s", i + 1, len(tasks), task.goal)

            # 上下文链: 将前一个结果追加到上下文
            if context_chain and previous_summary:
                task = SubAgentTask(
                    task_id=task.task_id,
                    goal=task.goal,
                    context=f"{task.context}\n\nPrevious result: {previous_summary}",
                    toolsets=task.toolsets,
                    role=task.role,
                    max_turns=task.max_turns,
                )

            agent = self._create_agent(task)
            result = await agent.run(task)
            results.append(result)

            if result.success:
                previous_summary = result.summary
            else:
                previous_summary = f"Task {task.task_id} failed: {result.error}"

        return results

    async def run_parallel(
        self,
        tasks: List[SubAgentTask],
    ) -> List[SubAgentResult]:
        """并行执行子任务。

        使用 Semaphore 控制并发度,避免过多子智能体同时运行。

        Args:
            tasks: 任务列表

        Returns:
            结果列表 (顺序与任务对应)
        """
        semaphore = asyncio.Semaphore(self.max_concurrent)
        results: List[Optional[SubAgentResult]] = [None] * len(tasks)

        async def _run_one(index: int, task: SubAgentTask) -> None:
            async with semaphore:
                logger.info("Parallel task %d: %s", index, task.goal)
                agent = self._create_agent(task)
                results[index] = await agent.run(task)

        # 全部并发启动,由 Semaphore 控制实际并发数
        coroutines = [
            _run_one(i, task)
            for i, task in enumerate(tasks)
        ]
        await asyncio.gather(*coroutines, return_exceptions=True)

        # 处理 gather 中的异常
        return [
            r if isinstance(r, SubAgentResult) else r
            for r in results
        ]

    async def decompose_and_run(
        self,
        goal: str,
        context: str = "",
        max_subtasks: int = 3,
        parallel: bool = True,
    ) -> Dict[str, Any]:
        """分解任务并执行。

        使用 LLM 将复杂目标分解为多个子任务,然后调度执行。

        Args:
            goal: 顶层目标
            context: 背景上下文
            max_subtasks: 最大子任务数
            parallel: 是否并行执行

        Returns:
            {
                "goal": 原始目标,
                "subtasks": [子任务列表],
                "results": [子结果列表],
                "aggregated_summary": 聚合摘要,
            }
        """
        # 分解任务
        subtasks = await self._decompose(goal, context, max_subtasks)
        logger.info("Decomposed into %d subtasks", len(subtasks))

        # 执行
        if parallel:
            results = await self.run_parallel(subtasks)
        else:
            results = await self.run_sequential(subtasks)

        # 聚合
        summary = self.aggregate(results)

        return {
            "goal": goal,
            "subtasks": subtasks,
            "results": results,
            "aggregated_summary": summary,
        }

    async def _decompose(
        self,
        goal: str,
        context: str,
        max_subtasks: int,
    ) -> List[SubAgentTask]:
        """使用 LLM 分解任务。"""
        decompose_prompt = (
            f"Decompose the following goal into {max_subtasks} independent subtasks.\n\n"
            f"Goal: {goal}\n"
            f"Context: {context}\n\n"
            f"Return each subtask as a JSON object with 'task_id', 'goal', and 'context' fields.\n"
            f"Format as a JSON array."
        )

        try:
            response = await self.llm.chat(
                system="You are a task decomposition expert.",
                messages=[{"role": "user", "content": decompose_prompt}],
                tools=None,
            )
            content = response.get("content", "")

            # 尝试解析 JSON
            import json
            import re
            json_match = re.search(r'\[.*\]', content, re.DOTALL)
            if json_match:
                tasks_data = json.loads(json_match.group())
                return [
                    SubAgentTask(
                        task_id=t.get("task_id", f"sub_{i}"),
                        goal=t.get("goal", ""),
                        context=t.get("context", ""),
                    )
                    for i, t in enumerate(tasks_data)
                ]
        except Exception as e:
            logger.warning("Task decomposition failed (%s), using single task", e)

        # 回退: 单任务
        return [SubAgentTask(task_id="main", goal=goal, context=context)]

    def aggregate(self, results: List[SubAgentResult]) -> str:
        """聚合多个子智能体结果。

        Args:
            results: 子智能体结果列表

        Returns:
            聚合摘要字符串
        """
        if not results:
            return "[No results to aggregate]"

        success_count = sum(1 for r in results if r.success)
        total = len(results)

        lines = [
            f"=== Multi-Agent Results: {success_count}/{total} tasks completed ===\n",
        ]

        for i, r in enumerate(results):
            status = "✓" if r.success else "✗"
            lines.append(f"  [{status}] Task {r.task_id} ({r.agent_id}):")
            lines.append(f"      Summary: {r.summary[:200]}")
            if not r.success:
                lines.append(f"      Error: {r.error}")
            lines.append(f"      Turns: {r.turns}, Tool calls: {r.tool_calls}")
            lines.append("")

        return "\n".join(lines)


# ============================================================================
# 便捷函数
# ============================================================================

async def delegate_task(
    llm: Any,
    goal: str,
    context: str = "",
    toolsets: Optional[List[str]] = None,
    tasks: Optional[List[SubAgentTask]] = None,
    max_concurrent: int = 3,
    **kwargs,
) -> List[SubAgentResult]:
    """便捷委托函数 (类似 Hermes delegate_task)。

    两种模式:
    1. 单任务模式: 提供 goal + context
    2. 批量模式: 提供 tasks 列表

    Args:
        llm: LLM 客户端
        goal: 任务目标 (单任务模式)
        context: 背景上下文
        toolsets: 工具集列表
        tasks: 预定义任务列表 (批量模式)
        max_concurrent: 最大并发数

    Returns:
        子智能体结果列表
    """
    coord = AgentCoordinator(llm=llm, max_concurrent=max_concurrent, **kwargs)

    if tasks:
        return await coord.run_parallel(tasks)
    else:
        task = SubAgentTask(
            task_id="delegate_1",
            goal=goal,
            context=context,
            toolsets=toolsets,
        )
        return await coord.run_sequential([task])
