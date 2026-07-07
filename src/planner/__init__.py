"""Elution Planner — 自主规划 + 任务分解模块。

逆向自 Hermes writing-plans + kanban-orchestrator + plan 技能。

核心概念:
- 目标分解: 将高层目标拆解为 bite-sized 子任务 (2-5分钟/任务)
- 任务图: DAG 结构,支持 fan-out/fan-in + 依赖门控
- 并行调度: 拓扑排序检测并行组,最大化并行度
- 计划文档: 生成可执行的 Markdown 计划

用法:
    planner = Planner(llm=llm_client, config={})
    plan = planner.plan("Build a REST API with auth and CRUD")
    result = planner.execute(plan)
"""

from .models import Plan, PlanStatus, TaskNode, TaskStatus
from .graph import TaskGraph
from .decomposer import GoalDecomposer
from .executor import PlanExecutor

__all__ = [
    "Plan",
    "PlanStatus",
    "TaskNode",
    "TaskStatus",
    "TaskGraph",
    "GoalDecomposer",
    "PlanExecutor",
    "Planner",
]

from .planner import Planner  # noqa: E402
