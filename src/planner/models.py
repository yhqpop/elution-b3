"""Planner 数据模型。

定义 Plan, TaskNode, 状态枚举等基础数据结构。

逆向自 Hermes writing-plans 的 Plan Document Structure 和 kanban-orchestrator
的任务图概念。
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


class TaskStatus(str, Enum):
    """任务状态机。

    状态流转:
        pending -> ready -> in_progress -> completed
        pending -> ready -> in_progress -> failed
        ready   -> blocked (依赖未完成)
        in_progress -> cancelled
    """

    PENDING = "pending"
    READY = "ready"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class PlanStatus(str, Enum):
    """计划整体状态。"""

    DRAFT = "draft"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class TaskNode:
    """任务节点 — DAG 中的一个工作单元。

    每个任务 = 2-5 分钟专注工作。如果任务描述超过这个粒度，说明还需要分解。

    Attributes:
        task_id: 唯一标识符
        title: 任务名称 (简短描述)
        description: 详细任务说明 (包含文件路径/代码示例/验证步骤)
        parents: 父任务 ID 列表 (依赖门控)
        status: 当前状态
        result: 执行结果摘要
        error: 失败原因
        created_at: 创建时间
        completed_at: 完成时间
        metadata: 扩展元数据
    """

    title: str
    description: str = ""
    task_id: Optional[str] = None
    parents: List[str] = field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[str] = None
    error: Optional[str] = None
    created_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.task_id:
            self.task_id = f"task_{uuid.uuid4().hex[:8]}"
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc)
        if isinstance(self.parents, str):
            self.parents = [self.parents]

    @property
    def is_done(self) -> bool:
        """任务是否终结 (已完成/失败/取消)。"""
        return self.status in (
            TaskStatus.COMPLETED,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
        )

    @property
    def can_start(self) -> bool:
        """任务是否可以开始 (状态为 ready)。"""
        return self.status == TaskStatus.READY

    def start(self) -> None:
        self.status = TaskStatus.IN_PROGRESS

    def complete(self, result: str) -> None:
        self.status = TaskStatus.COMPLETED
        self.result = result
        self.completed_at = datetime.now(timezone.utc)

    def fail(self, error: str) -> None:
        self.status = TaskStatus.FAILED
        self.error = error
        self.completed_at = datetime.now(timezone.utc)

    def cancel(self) -> None:
        self.status = TaskStatus.CANCELLED
        self.completed_at = datetime.now(timezone.utc)


@dataclass
class Plan:
    """自主计划 — 任务图 + 元数据。

    包含:
    - 目标描述 (goal)
    - 任务 DAG (通过 TaskGraph 管理)
    - 执行状态追踪

    用法:
        plan = Plan(goal="Build auth system", context="...")
        plan.add_task(title="Create User model", description="...")
        plan.add_task(title="Add login endpoint", parents=["task_1"], description="...")
        plan.promote_ready()  # 推进就绪状态
    """

    goal: str
    plan_id: Optional[str] = None
    context: str = ""
    tasks: List[TaskNode] = field(default_factory=list)
    status: PlanStatus = PlanStatus.DRAFT
    created_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    def __post_init__(self):
        if not self.plan_id:
            self.plan_id = f"plan_{uuid.uuid4().hex[:8]}"
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc)

    def add_task(
        self,
        title: str,
        description: str = "",
        parents: Optional[List[str]] = None,
    ) -> TaskNode:
        """添加任务节点。

        Args:
            title: 任务名称
            description: 详细说明
            parents: 依赖的任务 ID 列表

        Returns:
            创建的任务节点
        """
        node = TaskNode(
            title=title,
            description=description,
            parents=parents or [],
        )
        self.tasks.append(node)
        return node

    def get_task(self, task_id: str) -> Optional[TaskNode]:
        """按 ID 获取任务。"""
        for task in self.tasks:
            if task.task_id == task_id:
                return task
        return None

    def promote_ready(self) -> List[TaskNode]:
        """推进任务状态: pending -> ready (依赖已满足)。

        返回所有新变为 ready 的任务列表。
        """
        promoted: List[TaskNode] = []
        for task in self.tasks:
            if task.status != TaskStatus.PENDING:
                continue
            if self._dependencies_met(task):
                task.status = TaskStatus.READY
                promoted.append(task)
        return promoted

    def _dependencies_met(self, task: TaskNode) -> bool:
        """检查任务的所有依赖是否已完成。"""
        for parent_id in task.parents:
            parent = self.get_task(parent_id)
            if parent is None:
                # 依赖不存在视为满足 (宽松模式)
                continue
            if parent.status != TaskStatus.COMPLETED:
                return False
        return True

    @property
    def ready_tasks(self) -> List[TaskNode]:
        """当前就绪的任务列表 (并行组)。"""
        return [t for t in self.tasks if t.status == TaskStatus.READY]

    @property
    def completed_count(self) -> int:
        return sum(1 for t in self.tasks if t.status == TaskStatus.COMPLETED)

    @property
    def failed_count(self) -> int:
        return sum(1 for t in self.tasks if t.status == TaskStatus.FAILED)

    @property
    def is_done(self) -> bool:
        """所有任务是否都终结。

        空计划视为已完成 (vacuously true)。
        """
        if not self.tasks:
            return True
        return all(t.is_done for t in self.tasks)

    @property
    def success(self) -> bool:
        """计划是否成功 (所有任务完成，无失败)。"""
        return self.is_done and self.failed_count == 0

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典。"""
        return {
            "plan_id": self.plan_id,
            "goal": self.goal,
            "context": self.context,
            "status": self.status.value,
            "total_tasks": len(self.tasks),
            "completed": self.completed_count,
            "failed": self.failed_count,
            "tasks": [
                {
                    "task_id": t.task_id,
                    "title": t.title,
                    "status": t.status.value,
                    "parents": t.parents,
                }
                for t in self.tasks
            ],
        }

    def __str__(self) -> str:
        lines = [
            f"Plan [{self.plan_id}] — {self.goal}",
            f"Status: {self.status.value} ({self.completed_count}/{len(self.tasks)} done)",
        ]
        for t in self.tasks:
            status_icon = {
                TaskStatus.PENDING: "⬚",
                TaskStatus.READY: "●",
                TaskStatus.IN_PROGRESS: "◐",
                TaskStatus.COMPLETED: "✓",
                TaskStatus.FAILED: "✗",
                TaskStatus.CANCELLED: "✕",
            }.get(t.status, "?")
            deps = f" (depends: {', '.join(t.parents)})" if t.parents else ""
            lines.append(f"  {status_icon} {t.task_id}: {t.title}{deps}")
        return "\n".join(lines)
