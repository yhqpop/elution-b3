"""Elution Planner — GoalDecomposer: LLM 驱动的目标分解器。

逆向自 Hermes writing-plans + kanban-orchestrator 的分解策略。

核心原则:
- Bite-sized: 每个任务 2-5 分钟专注工作
- 精确路径: 包含具体文件/代码/验证步骤
- 依赖关系: 正确识别 fan-out/fan-in 结构
- 不执行: 只分解,不代劳 (decompose, route, summarize)
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from .models import Plan, PlanStatus, TaskNode

logger = logging.getLogger(__name__)

# 分解提示 — 要求 LLM 返回结构化 JSON
# 注意: 不使用 .format() 占位符中的 {}，改用 %s 避免与 JSON 示例中的 {{}} 冲突
DECOMPOSE_PROMPT = """\
Decompose the following goal into bite-sized subtasks (each 2-5 minutes of work).

Goal: %s
Context: %s
Max subtasks: %d

RULES:
1. Each task must be SPECIFIC and ACTIONABLE (not "build auth" but "create User model with email field")
2. Tasks should be INDEPENDENT when possible (fan-out for parallel execution)
3. Only add dependencies when task B CANNOT start until task A completes
4. Include exact file paths in descriptions
5. Each task description must include: what to create/modify, verification step

Return ONLY a JSON array with this structure:
[
  {"title": "Task title (short, action verb)", "description": "Detailed steps with file paths and verification", "parents": ["task_N_if_dependency"]},
  ...
]

IMPORTANT: Return ONLY the JSON array, no markdown, no explanation."""

# 简单分解提示 — 不使用 LLM 时的降级
SIMPLE_DECOMPOSE_PROMPT = """\
Break down this goal into subtasks:
Goal: {goal}
Context: {context}"""


class GoalDecomposer:
    """LLM 驱动的目标分解器。

    将高层目标分解为 bite-sized 子任务 DAG。

    用法:
        decomposer = GoalDecomposer(llm=llm_client)
        plan = decomposer.decompose("Build REST API", context="...", max_tasks=5)
    """

    def __init__(self, llm: Any, max_tokens: int = 2000) -> None:
        """
        Args:
            llm: LLM 客户端 (支持 chat 方法)
            max_tokens: 分解时 LLM 最大输出 token 数
        """
        self.llm = llm
        self.max_tokens = max_tokens

    def decompose(
        self,
        goal: str,
        context: str = "",
        max_tasks: int = 5,
    ) -> Plan:
        """同步分解目标 (用于测试/简单场景)。

        Args:
            goal: 高层目标
            context: 背景信息 (项目结构/约束/技术栈)
            max_tasks: 最大子任务数

        Returns:
            Plan 包含分解后的任务
        """
        import asyncio

        async def _inner():
            return await self.decompose_async(goal, context, max_tasks)

        try:
            return asyncio.run(_inner())
        except Exception as e:
            logger.warning("Async decompose failed (%s), using fallback", e)
            return self._fallback_decompose(goal, context, max_tasks)

    async def decompose_async(
        self,
        goal: str,
        context: str = "",
        max_tasks: int = 5,
    ) -> Plan:
        """异步分解目标。

        Args:
            goal: 高层目标
            context: 背景信息
            max_tasks: 最大子任务数

        Returns:
            Plan 包含分解后的任务
        """
        plan = Plan(goal=goal, context=context)

        try:
            tasks = await self._llm_decompose(goal, context, max_tasks)
            for i, task_data in enumerate(tasks):
                parents = task_data.get("parents", [])
                # 将占位符 "task_0", "task_1" 映射到真实 task_id
                plan.add_task(
                    title=task_data["title"],
                    description=task_data.get("description", ""),
                    parents=parents,
                )

            # 重新解析 parents 中的占位符索引 -> 真实 ID
            self._resolve_parent_refs(plan)

        except Exception as e:
            logger.warning("LLM decompose failed (%s), using fallback", e)
            tasks = self._simple_decompose(goal, context, max_tasks)
            for task_data in tasks:
                plan.add_task(
                    title=task_data["title"],
                    description=task_data.get("description", ""),
                    parents=task_data.get("parents", []),
                )
            self._resolve_parent_refs(plan)

        plan.status = PlanStatus.DRAFT
        plan.promote_ready()
        return plan

    async def _llm_decompose(
        self,
        goal: str,
        context: str,
        max_tasks: int,
    ) -> List[Dict[str, Any]]:
        """调用 LLM 进行任务分解。"""
        prompt = DECOMPOSE_PROMPT % (goal, context or "No additional context.", max_tasks)

        response = await self.llm.chat(
            system="You are a task decomposition expert. You break down complex goals into bite-sized, actionable subtasks.",
            messages=[{"role": "user", "content": prompt}],
            tools=None,
        )

        content = response.get("content", "")
        tasks = self._parse_task_json(content, max_tasks)

        if not tasks:
            raise ValueError("LLM returned empty task list")

        return tasks

    def _parse_task_json(
        self, content: str, max_tasks: int
    ) -> List[Dict[str, Any]]:
        """从 LLM 输出中解析 JSON 任务列表。

        策略:
        1. 尝试提取 JSON 数组
        2. 降级为按行解析
        """
        # 策略 1: 提取 JSON 数组
        json_match = re.search(r"\[[\s\S]*\]", content)
        if json_match:
            try:
                tasks = json.loads(json_match.group())
                if isinstance(tasks, list):
                    return tasks[:max_tasks]
            except json.JSONDecodeError:
                pass

        # 策略 2: 尝试提取代码块中的 JSON
        code_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", content)
        if code_match:
            try:
                tasks = json.loads(code_match.group(1))
                if isinstance(tasks, list):
                    return tasks[:max_tasks]
            except json.JSONDecodeError:
                pass

        # 策略 3: 按行解析 (降级)
        return self._parse_lines(content, max_tasks)

    def _parse_lines(
        self, content: str, max_tasks: int
    ) -> List[Dict[str, Any]]:
        """从非结构化文本解析任务列表。"""
        tasks: List[Dict[str, Any]] = []
        lines = content.strip().split("\n")

        for line in lines:
            line = line.strip()
            # 匹配 "1. Task title" 或 "- Task title" 或 "* Task title"
            match = re.match(r"^\d+[\.\)]\s*(.*)", line)
            if not match:
                match = re.match(r"^[-*]\s*(.*)", line)
            if match:
                title = match.group(1).strip()
                if title:
                    tasks.append({
                        "title": title,
                        "description": title,
                        "parents": [],
                    })
                if len(tasks) >= max_tasks:
                    break

        return tasks

    def _simple_decompose(
        self,
        goal: str,
        context: str,
        max_tasks: int,
    ) -> List[Dict[str, Any]]:
        """确定性降级分解 — 不使用 LLM。

        将目标按句子/逗号分割为子任务。
        """
        tasks: List[Dict[str, Any]] = []

        # 简单启发式: 按常见分隔符拆分
        parts = re.split(r"[;,]|and|then|next|finally|also", goal, flags=re.IGNORECASE)
        parts = [p.strip() for p in parts if p.strip()]

        for i, part in enumerate(parts[:max_tasks]):
            tasks.append({
                "title": f"Step {i + 1}: {part}",
                "description": part,
                "parents": [f"task_{i - 1}"] if i > 0 else [],
            })

        if not tasks:
            tasks.append({
                "title": goal,
                "description": goal,
                "parents": [],
            })

        return tasks

    def _fallback_decompose(
        self,
        goal: str,
        context: str,
        max_tasks: int,
    ) -> Plan:
        """完全降级: 创建单任务计划。"""
        plan = Plan(goal=goal, context=context)
        plan.add_task(title=goal, description=f"Goal: {goal}\nContext: {context}")
        plan.promote_ready()
        return plan

    def _resolve_parent_refs(self, plan: Plan) -> None:
        """将 LLM 返回的占位符 parents (如 "task_0", "task_1") 映射到真实 ID。

        LLM 通常会返回 "parents": ["task_0"] 这样的索引引用。
        我们需要将它们映射到实际创建的任务 ID。
        """
        for task in plan.tasks:
            resolved_parents: List[str] = []
            for parent_ref in task.parents:
                # 匹配 "task_N" 格式的占位符
                idx_match = re.match(r"task_(\d+)$", parent_ref)
                if idx_match:
                    idx = int(idx_match.group(1))
                    if 0 <= idx < len(plan.tasks):
                        resolved_parents.append(plan.tasks[idx].task_id)
                    else:
                        logger.warning(
                            "Parent reference task_%d out of range (total %d)",
                            idx, len(plan.tasks),
                        )
                else:
                    # 可能是真实 ID,直接保留
                    resolved_parents.append(parent_ref)
            task.parents = resolved_parents
