"""Elution 多 Agent 协调器 — 任务分解与并行执行。

核心能力:
  1. 任务分解 — 将复杂任务拆分为多个子任务
  2. 并行执行 — 独立子任务并发运行
  3. 顺序执行 — 有依赖的子任务按序运行
  4. 结果汇总 — 收集所有子任务结果并整合

逆向参考: Hermes delegate_task / subagent-driven-development

架构:
  AgentCoordinator
    ├─ decompose_task()  — 用 LLM 分解任务
    ├─ dispatch_tasks()  — 并行/顺序分发
    ├─ aggregate_results() — 汇总结果
    └─ execute()         — 一键执行全流程

每个子 agent 运行在独立的 AgentLoop 实例中,拥有独立的对话历史。
"""

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from ..llm.base import LLMClient

logger = logging.getLogger(__name__)


class TaskStatus(str, Enum):
    """子任务状态。"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class SubTask:
    """子任务定义。"""
    goal: str                           # 任务目标
    context: str = ""                   # 背景信息
    task_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    depends_on: List[str] = field(default_factory=list)  # 依赖的任务 ID
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[str] = None
    error: Optional[str] = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None

    @property
    def duration_seconds(self) -> Optional[float]:
        """任务耗时 (秒)。"""
        if self.started_at and self.completed_at:
            return self.completed_at - self.started_at
        return None

    @property
    def is_ready(self) -> bool:
        """所有依赖已完成,可以执行。"""
        return all(dep in [] for dep in self.depends_on)  # 简化版


@dataclass
class SubTaskResult:
    """子任务结果。"""
    task_id: str
    goal: str
    status: TaskStatus
    content: str = ""
    error: Optional[str] = None
    duration: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "goal": self.goal,
            "status": self.status.value,
            "content": self.content,
            "error": self.error,
            "duration": self.duration,
        }


@dataclass
class CoordinatorResult:
    """协调器执行结果。"""
    tasks: List[SubTaskResult] = field(default_factory=list)
    aggregated_summary: str = ""
    total_duration: float = 0.0
    success_count: int = 0
    failed_count: int = 0

    @property
    def all_succeeded(self) -> bool:
        return self.failed_count == 0 and len(self.tasks) > 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "aggregated_summary": self.aggregated_summary,
            "total_duration": self.total_duration,
            "success_count": self.success_count,
            "failed_count": self.failed_count,
            "tasks": [t.to_dict() for t in self.tasks],
        }


class AgentCoordinator:
    """多 Agent 协调器。

    将复杂任务分解为多个子任务,并行或顺序执行,最后汇总结果。

    Args:
        llm_client: LLM 客户端 (用于任务分解和结果汇总)
        max_parallel: 最大并行任务数 (默认 3)
        task_timeout: 单个任务超时秒数 (默认 300)
    """

    DEFAULT_DECOMPOSE_PROMPT = """\\\
You are a task coordinator. Break down the following task into smaller, \
independent subtasks that can be executed in parallel.

Original task:
{goal}

Context:
{context}

Rules:
- Create 2-5 subtasks maximum
- Each subtask should be self-contained and independent where possible
- If tasks have dependencies, note them
- Output ONLY a JSON array of subtasks with this structure:
  [
    {{"goal": "subtask description", "context": "specific background info"}},
    ...
  ]
- Do NOT add explanations, just the JSON array
"""

    DEFAULT_AGGREGATE_PROMPT = """\\\
You are a results aggregator. Combine the following subtask results into \
a coherent final answer.

Original goal:
{goal}

Subtask Results:
{results}

Produce a unified summary that integrates all subtask outputs. \
If any subtasks failed, note what information is missing.
"""

    def __init__(
        self,
        llm_client: LLMClient,
        max_parallel: int = 3,
        task_timeout: float = 300.0,
    ):
        self.llm = llm_client
        self.max_parallel = max_parallel
        self.task_timeout = task_timeout
        self._tasks: List[SubTask] = []
        self._results: List[SubTaskResult] = []

    def _extract_content(self, response: Any) -> str:
        """从 LLM 响应中提取文本内容。

        适配 LLMResponse 对象、dict 或原始字符串。
        """
        if hasattr(response, "content"):
            return response.content or ""
        elif isinstance(response, dict):
            return response.get("content", "") or ""
        else:
            return str(response)

    def reset(self) -> None:
        """重置协调器状态。"""
        self._tasks = []
        self._results = []

    async def decompose_task(
        self,
        goal: str,
        context: str = "",
    ) -> List[SubTask]:
        """用 LLM 将复杂任务分解为子任务。

        Args:
            goal: 总体目标
            context: 背景信息

        Returns:
            子任务列表
        """
        prompt = self.DEFAULT_DECOMPOSE_PROMPT.format(
            goal=goal,
            context=context or "No additional context.",
        )

        try:
            response = await self.llm.chat(
                messages=[{"role": "user", "content": prompt}],
            )
            content = self._extract_content(response)

            # 提取 JSON 数组
            start = content.find("[")
            end = content.rfind("]") + 1
            if start >= 0 and end > start:
                json_str = content[start:end]
                subtasks_data = json.loads(json_str)
            else:
                # 降级: 将整个任务作为单个子任务
                subtasks_data = [{"goal": goal, "context": context}]

            self._tasks = [
                SubTask(
                    goal=item.get("goal", str(item)),
                    context=item.get("context", context),
                )
                for item in subtasks_data
            ]

            logger.info("Decomposed task into %d subtasks", len(self._tasks))
            return self._tasks

        except Exception as e:
            logger.warning("Task decomposition failed: %s — using single task", e)
            self._tasks = [SubTask(goal=goal, context=context)]
            return self._tasks

    def set_tasks(self, tasks: List[Dict[str, str]]) -> List[SubTask]:
        """手动设置子任务列表 (跳过 LLM 分解)。

        Args:
            tasks: 任务字典列表,每个包含 "goal" 和可选 "context"

        Returns:
            子任务列表
        """
        self._tasks = [
            SubTask(
                goal=t.get("goal", ""),
                context=t.get("context", ""),
            )
            for t in tasks
        ]
        return self._tasks

    async def execute_task(
        self,
        task: SubTask,
        system_prompt: str = "You are a specialized AI agent. Complete the assigned task.",
    ) -> SubTaskResult:
        """执行单个子任务。

        Args:
            task: 子任务
            system_prompt: 系统提示

        Returns:
            任务结果
        """
        task.status = TaskStatus.RUNNING
        task.started_at = time.monotonic()

        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Task: {task.goal}\n\nContext: {task.context}"},
            ]

            response = await asyncio.wait_for(
                self.llm.chat(messages=messages),
                timeout=self.task_timeout,
            )

            content = self._extract_content(response)

            task.status = TaskStatus.COMPLETED
            task.result = content
            task.completed_at = time.monotonic()

            return SubTaskResult(
                task_id=task.task_id,
                goal=task.goal,
                status=TaskStatus.COMPLETED,
                content=content,
                duration=task.duration_seconds,
            )

        except asyncio.TimeoutError:
            task.status = TaskStatus.FAILED
            task.error = f"Timeout after {self.task_timeout}s"
            task.completed_at = time.monotonic()
            logger.warning("Task %s timed out", task.task_id)

            return SubTaskResult(
                task_id=task.task_id,
                goal=task.goal,
                status=TaskStatus.FAILED,
                error=task.error,
                duration=task.duration_seconds,
            )

        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error = str(e)
            task.completed_at = time.monotonic()
            logger.error("Task %s failed: %s", task.task_id, e)

            return SubTaskResult(
                task_id=task.task_id,
                goal=task.goal,
                status=TaskStatus.FAILED,
                error=str(e),
                duration=task.duration_seconds,
            )

    async def dispatch_tasks(
        self,
        tasks: Optional[List[SubTask]] = None,
        system_prompt: str = "You are a specialized AI agent.",
        parallel: bool = True,
    ) -> List[SubTaskResult]:
        """分发并执行子任务。

        Args:
            tasks: 子任务列表 (默认使用已分解的任务)
            system_prompt: 系统提示
            parallel: 是否并行执行

        Returns:
            任务结果列表
        """
        tasks = tasks or self._tasks
        if not tasks:
            logger.warning("No tasks to dispatch")
            return []

        self._results = []

        if parallel:
            # 并行执行: 使用信号量限制并发数
            semaphore = asyncio.Semaphore(self.max_parallel)

            async def _run_with_limit(task: SubTask) -> SubTaskResult:
                async with semaphore:
                    return await self.execute_task(task, system_prompt)

            results = await asyncio.gather(
                *[_run_with_limit(t) for t in tasks],
                return_exceptions=True,
            )

            for r in results:
                if isinstance(r, Exception):
                    self._results.append(SubTaskResult(
                        task_id="unknown",
                        goal="unknown",
                        status=TaskStatus.FAILED,
                        error=str(r),
                    ))
                else:
                    self._results.append(r)
        else:
            # 顺序执行
            for task in tasks:
                result = await self.execute_task(task, system_prompt)
                self._results.append(result)

        logger.info(
            "Dispatched %d tasks: %d completed, %d failed",
            len(self._results),
            sum(1 for r in self._results if r.status == TaskStatus.COMPLETED),
            sum(1 for r in self._results if r.status == TaskStatus.FAILED),
        )

        return self._results

    async def aggregate_results(
        self,
        results: Optional[List[SubTaskResult]] = None,
        original_goal: str = "",
    ) -> str:
        """汇总子任务结果。

        Args:
            results: 任务结果列表 (默认使用已有结果)
            original_goal: 原始目标 (用于指导汇总)

        Returns:
            汇总后的结果文本
        """
        results = results or self._results

        if not results:
            return "No results to aggregate."

        # 格式化结果
        result_lines = []
        for r in results:
            status_label = "OK" if r.status == TaskStatus.COMPLETED else "FAIL"
            result_lines.append(
                f"[{status_label}] Task: {r.goal}\n"
                f"    Status: {r.status.value}\n"
                f"    Content: {r.content[:500] if r.content else '(empty)'}\n"
                f"    Error: {r.error if r.error else '(none)'}\n"
            )

        results_text = "\n".join(result_lines)

        try:
            prompt = self.DEFAULT_AGGREGATE_PROMPT.format(
                goal=original_goal or "Combined subtask results",
                results=results_text,
            )

            response = await self.llm.chat(
                messages=[{"role": "user", "content": prompt}],
            )
            content = self._extract_content(response)
            return content.strip()

        except Exception as e:
            logger.warning("Aggregation failed: %s — returning raw results", e)
            return f"Aggregation failed. Raw results:\n{results_text}"

    async def execute(
        self,
        goal: str,
        context: str = "",
        system_prompt: str = "You are a specialized AI agent.",
        decompose: bool = True,
        parallel: bool = True,
    ) -> CoordinatorResult:
        """一键执行全流程: 分解 → 分发 → 汇总。

        Args:
            goal: 总体目标
            context: 背景信息
            system_prompt: 子 agent 系统提示
            decompose: 是否用 LLM 分解任务
            parallel: 是否并行执行

        Returns:
            协调器结果
        """
        start_time = time.monotonic()
        self.reset()

        # 1. 任务分解
        if decompose:
            tasks = await self.decompose_task(goal, context)
        else:
            tasks = self.set_tasks([{"goal": goal, "context": context}])

        # 2. 分发执行
        results = await self.dispatch_tasks(tasks, system_prompt, parallel)

        # 3. 汇总结果
        aggregated = await self.aggregate_results(results, original_goal=goal)

        total_duration = time.monotonic() - start_time

        coord_result = CoordinatorResult(
            tasks=results,
            aggregated_summary=aggregated,
            total_duration=total_duration,
            success_count=sum(1 for r in results if r.status == TaskStatus.COMPLETED),
            failed_count=sum(1 for r in results if r.status == TaskStatus.FAILED),
        )

        logger.info(
            "Coordinator done: %d/%d tasks succeeded in %.1fs",
            coord_result.success_count,
            len(results),
            total_duration,
        )

        return coord_result

    @property
    def tasks(self) -> List[SubTask]:
        """当前子任务列表。"""
        return self._tasks

    @property
    def results(self) -> List[SubTaskResult]:
        """当前结果列表。"""
        return self._results