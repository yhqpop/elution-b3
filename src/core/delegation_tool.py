"""Elution 多智能体委派工具接口层。

对标 Hermes delegate_task 工具,作为 agent tool 暴露给模型调用。

核心设计:
1. 统一入口: execute(params) 接收委派参数,路由到单任务/批量委派
2. 标准化返回: 对接 Hermes delegate_task 返回格式
3. 参数校验: 对 goal/tasks 做参数完整性校验
4. 错误处理: 统一返回 {error, message} 格式

参数格式:
    单任务:
        params = {
            "goal": "分析项目代码结构",
            "context": "这是一个 Python 后端项目",
            "toolsets": ["file_read", "terminal"],
            "role": "leaf",
            "model": "gpt-4",
        }

    批量:
        params = {
            "tasks": [
                {"goal": "分析模块 A", "context": "...", "role": "leaf"},
                {"goal": "分析模块 B", "context": "...", "role": "leaf"},
                {"goal": "汇总报告", "context": "...", "role": "orchestrator"},
            ],
        }

返回格式:
    单任务:
        {
            "status": "running",
            "summary": "",
            "subagent_id": "abc123",
            "goal": "分析项目代码结构",
        }

    批量:
        {
            "status": "dispatched",
            "tasks": [
                {"task_id": "abc123", "status": "running", "goal": "..."},
                ...
            ],
            "count": 3,
        }

    错误:
        {
            "status": "error",
            "error": "错误描述",
        }
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from .delegation import DelegationEngine

logger = logging.getLogger(__name__)


class DelegationTool:
    """委派 Agent 工具。

    对接 Hermes delegate_task 接口,作为 agent tool 暴露给模型调用。

    Args:
        engine: DelegationEngine 委派引擎实例

    示例:
        engine = DelegationEngine(max_concurrent=3)
        tool = DelegationTool(engine)

        # 单任务委派
        result = tool.execute({"goal": "分析代码", "context": "Python 项目"})

        # 批量委派
        result = tool.execute({
            "tasks": [
                {"goal": "分析模块 A"},
                {"goal": "分析模块 B"},
            ]
        })
    """

    def __init__(self, engine: DelegationEngine):
        """初始化委派工具。

        Args:
            engine: DelegationEngine 实例
        """
        self.engine = engine

    def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """执行委派操作。

        Args:
            params: 委派参数字典
                   goal: 单任务目标 (与 tasks 互斥,至少提供一个)
                   context: 背景信息 (可选)
                   tasks: 批量任务列表 (与 goal 互斥,至少提供一个)
                   toolsets: 允许的工具集 (可选)
                   role: 任务角色 (可选,默认 'leaf')
                   model: 模型覆盖 (可选)

        Returns:
            委派结果字典,格式依模式而定:
            单任务: {"subagent_id": "...", "status": "running", "goal": "..."}
            批量:   {"tasks": [...], "count": N, "status": "dispatched"}
            错误:   {"status": "error", "error": "..."}
        """
        goal = params.get("goal")
        tasks = params.get("tasks")
        context = params.get("context")
        toolsets = params.get("toolsets")
        role = params.get("role", "leaf")
        model = params.get("model")

        # 参数校验: goal 和 tasks 至少提供一个
        if not goal and not tasks:
            return self._error("缺少必需参数: 请提供 'goal' (单任务) 或 'tasks' (批量)")

        # 判断模式
        if tasks:
            # 批量委派模式
            try:
                return self._delegate_batch(tasks)
            except (ValueError, KeyError) as e:
                return self._error(str(e))
        else:
            # 单任务委派模式
            try:
                return self._delegate_single(goal, context, toolsets, role, model)
            except (ValueError, KeyError) as e:
                return self._error(str(e))

    def _delegate_single(self, goal: str, context: Optional[str],
                         toolsets: Optional[List[str]],
                         role: str, model: Optional[str]) -> Dict[str, Any]:
        """执行单任务委派。

        Args:
            goal: 任务目标
            context: 背景信息
            toolsets: 允许的工具集
            role: 任务角色
            model: 模型覆盖

        Returns:
            单任务委派结果

        Raises:
            ValueError: 参数无效或并发超限
        """
        task = self.engine.delegate(
            goal=goal,
            context=context,
            toolsets=toolsets,
            role=role,
            model=model,
        )

        return {
            "status": task.status,
            "summary": task.summary,
            "subagent_id": task.task_id,
            "goal": task.goal,
        }

    def _delegate_batch(self, tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """执行批量任务委派。

        Args:
            tasks: 任务字典列表

        Returns:
            批量委派结果

        Raises:
            ValueError: 参数无效或并发超限
        """
        created = self.engine.delegate_batch(tasks)

        task_summaries = []
        for task in created:
            task_summaries.append({
                "task_id": task.task_id,
                "status": task.status,
                "goal": task.goal,
            })

        return {
            "status": "dispatched",
            "tasks": task_summaries,
            "count": len(task_summaries),
        }

    @staticmethod
    def _error(message: str) -> Dict[str, Any]:
        """构建错误结果。

        Args:
            message: 错误信息

        Returns:
            错误结果字典
        """
        logger.warning("DelegationTool 错误: %s", message)
        return {
            "status": "error",
            "error": message,
        }
