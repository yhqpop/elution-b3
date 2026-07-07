"""Elution 多智能体委派与编排模块。

对标 Hermes delegate_task 工具,实现子智能体委派引擎。

核心设计:
  SubagentTask:     子代理任务数据类,描述单次委派任务
  DelegationEngine: 委派引擎,管理任务生命周期与并发控制

子代理类型:
  leaf:           叶子节点,不能委派子任务
  orchestrator:   编排者,可以委派子任务

关键特性:
  - 后台运行,不阻塞主线程
  - 结果通过 summary 返回
  - 隔离上下文（新对话、新终端会话）
  - Token 预算控制
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)

# ============================================================================
# 常量
# ============================================================================

# 默认最大并发子代理数
DEFAULT_MAX_CONCURRENT = 3

# 默认每个子任务的 token 预算
DEFAULT_TOKEN_BUDGET = 10000

# ============================================================================
# 任务状态枚举
STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_ERROR = "error"
STATUS_CANCELLED = "cancelled"

# 有效的任务角色
VALID_ROLES = {"leaf", "orchestrator"}

# 允许的任务状态
VALID_STATUSES = {STATUS_PENDING, STATUS_RUNNING, STATUS_COMPLETED, STATUS_ERROR, STATUS_CANCELLED}


# ============================================================================
# 数据类
# ============================================================================

@dataclass
class SubagentTask:
    """子代理任务定义。

    Attributes:
        task_id: 唯一任务 ID
        goal: 任务目标描述
        context: 背景信息
        toolsets: 允许使用的工具集列表
        role: 任务角色 ('leaf' 叶子节点 或 'orchestrator' 编排者)
        model: 模型覆盖配置 (可选)
        status: 当前任务状态
        created_at: 创建时间
        started_at: 开始执行时间
        completed_at: 完成/错误/取消时间
        summary: 任务执行摘要
        error: 错误信息 (如有)
    """

    task_id: str
    goal: str
    context: str = ""
    toolsets: List[str] = field(default_factory=list)
    role: str = "leaf"
    model: Optional[str] = None

    status: str = STATUS_PENDING
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    summary: str = ""
    error: str = ""

    def to_dict(self) -> dict:
        """序列化为字典。

        Returns:
            包含所有字段的字典,datetime 转为 ISO 字符串
        """
        return {
            "task_id": self.task_id,
            "goal": self.goal,
            "context": self.context,
            "toolsets": self.toolsets,
            "role": self.role,
            "model": self.model,
            "status": self.status,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "summary": self.summary,
            "error": self.error,
        }


# ============================================================================
# 委派引擎
# ============================================================================

class DelegationEngine:
    """子智能体委派引擎。

    管理子代理任务的创建、执行、状态查询和并发控制。

    Args:
        max_concurrent: 最大并发子代理数 (默认 3)
        token_budget: 每个子任务的 token 预算 (默认 10000)

    示例:
        engine = DelegationEngine(max_concurrent=3, token_budget=5000)
        task = engine.delegate(goal="分析代码", context="这是一个 Python 项目")
        summary = engine.run_task(task.task_id)
    """

    def __init__(self, max_concurrent: int = DEFAULT_MAX_CONCURRENT,
                 token_budget: int = DEFAULT_TOKEN_BUDGET):
        """初始化委派引擎。

        Args:
            max_concurrent: 最大并发子代理数
            token_budget: 每个子任务的 token 预算
        """
        self.max_concurrent = max_concurrent
        self.token_budget = token_budget
        self._tasks: Dict[str, SubagentTask] = {}
        self._running_count: int = 0
        self._lock = threading.Lock()
        logger.info(
            "DelegationEngine initialized: max_concurrent=%d token_budget=%d",
            max_concurrent, token_budget,
        )

    def delegate(self, goal: str, context: str = None,
                 toolsets: list[str] = None, role: str = "leaf",
                 model: str = None, task_id: str = None) -> SubagentTask:
        """创建并启动子代理任务。

        Args:
            goal: 任务目标描述
            context: 背景信息
            toolsets: 允许使用的工具集列表
            role: 任务角色 ('leaf' 或 'orchestrator')
            model: 模型覆盖配置
            task_id: 自定义任务 ID (不指定则自动生成)

        Returns:
            创建的 SubagentTask 实例

        Raises:
            ValueError: goal 为空或角色无效或并发超限
        """
        # 参数校验
        if not goal or not goal.strip():
            raise ValueError("任务目标 (goal) 不能为空")
        if role not in VALID_ROLES:
            raise ValueError(f"无效角色 '{role}', 有效角色: {VALID_ROLES}")

        goal = goal.strip()
        context = context or ""
        toolsets = list(toolsets) if toolsets else []

        # Token 预算截断: 估算 context + goal 的 token 数并截断
        estimated_tokens = self._estimate_tokens(goal + context)
        if estimated_tokens > self.token_budget:
            # 按比例截断 context,保留 goal 完整
            context = self._truncate_to_budget(goal, context, self.token_budget)

        # 检查并发限制
        with self._lock:
            if not self._can_spawn_internal(1):
                raise ValueError(
                    f"并发数已达上限 ({self.max_concurrent}), "
                    f"当前运行中: {self._running_count}"
                )

        # 生成任务 ID
        tid = task_id or str(uuid4())[:8]

        # 检查重复 ID
        with self._lock:
            if tid in self._tasks:
                raise ValueError(f"任务 ID '{tid}' 已存在")

        # 创建任务
        task = SubagentTask(
            task_id=tid,
            goal=goal,
            context=context,
            toolsets=toolsets,
            role=role,
            model=model,
            status=STATUS_RUNNING,  # 创建即运行
            started_at=datetime.now(),
        )

        with self._lock:
            self._tasks[tid] = task
            self._running_count += 1

        logger.info(
            "Task delegated: id=%s goal=%s role=%s status=%s",
            tid, goal[:50], role, task.status,
        )
        return task

    def delegate_batch(self, tasks: list[dict]) -> list[SubagentTask]:
        """批量委派任务。

        Args:
            tasks: 任务字典列表,每项至少含 goal, 可选 context, toolsets, role, model, task_id

        Returns:
            创建的 SubagentTask 列表

        Raises:
            ValueError: 任务列表为空或并发超限或参数无效
        """
        if not tasks:
            raise ValueError("批量委派任务列表不能为空")

        # 检查批量并发限制
        with self._lock:
            if not self._can_spawn_internal(len(tasks)):
                raise ValueError(
                    f"批量委派数量 ({len(tasks)}) 超出剩余并发配额 "
                    f"(可用: {self.max_concurrent - self._running_count})"
                )

        results: List[SubagentTask] = []
        for i, t in enumerate(tasks):
            goal = t.get("goal")
            if not goal:
                raise ValueError(f"批量任务 [{i}] 缺少必需字段 'goal'")

            try:
                task = self.delegate(
                    goal=goal,
                    context=t.get("context"),
                    toolsets=t.get("toolsets"),
                    role=t.get("role", "leaf"),
                    model=t.get("model"),
                    task_id=t.get("task_id"),
                )
                results.append(task)
            except ValueError:
                # 如果创建失败 (如并发已满),跳过该任务
                logger.warning("批量委派任务 [%d] 创建失败,跳过: %s", i, t.get("goal", ""))
                continue

        logger.info(
            "Batch delegation: requested=%d created=%d",
            len(tasks), len(results),
        )
        return results

    def get_task(self, task_id: str) -> Optional[SubagentTask]:
        """获取任务状态。

        Args:
            task_id: 任务 ID

        Returns:
            SubagentTask 实例,不存在则返回 None
        """
        return self._tasks.get(task_id)

    def list_tasks(self, status: str = None) -> list[SubagentTask]:
        """列出任务,可选按状态过滤。

        Args:
            status: 过滤状态 (不指定则列出全部)

        Returns:
            符合条件的 SubagentTask 列表
        """
        with self._lock:
            if status is None:
                return list(self._tasks.values())
            return [t for t in self._tasks.values() if t.status == status]

    def cancel_task(self, task_id: str) -> bool:
        """取消任务。

        仅能取消 pending 或 running 状态的任务。

        Args:
            task_id: 任务 ID

        Returns:
            True 表示取消成功, False 表示任务不存在或状态不允许取消
        """
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return False
            if task.status not in (STATUS_PENDING, STATUS_RUNNING):
                return False
            was_running = task.status == STATUS_RUNNING
            task.status = STATUS_CANCELLED
            task.completed_at = datetime.now()
            if was_running:
                self._running_count = max(0, self._running_count - 1)
            logger.info("Task cancelled: id=%s", task_id)
            return True

    def complete_task(self, task_id: str, summary: str) -> SubagentTask:
        """标记任务完成。

        Args:
            task_id: 任务 ID
            summary: 任务完成摘要

        Returns:
            更新后的 SubagentTask

        Raises:
            KeyError: 任务不存在
            ValueError: 任务状态不允许完成
        """
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise KeyError(f"任务 '{task_id}' 不存在")
            if task.status not in (STATUS_PENDING, STATUS_RUNNING):
                raise ValueError(f"任务状态 '{task.status}' 不允许标记完成")
            task.status = STATUS_COMPLETED
            task.summary = summary
            task.completed_at = datetime.now()
            self._running_count = max(0, self._running_count - 1)
            logger.info("Task completed: id=%s summary=%s", task_id, summary[:50])
            return task

    def error_task(self, task_id: str, error: str) -> SubagentTask:
        """标记任务错误。

        Args:
            task_id: 任务 ID
            error: 错误信息

        Returns:
            更新后的 SubagentTask

        Raises:
            KeyError: 任务不存在
            ValueError: 任务状态不允许标记错误
        """
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise KeyError(f"任务 '{task_id}' 不存在")
            if task.status not in (STATUS_PENDING, STATUS_RUNNING):
                raise ValueError(f"任务状态 '{task.status}' 不允许标记错误")
            task.status = STATUS_ERROR
            task.error = error
            task.completed_at = datetime.now()
            self._running_count = max(0, self._running_count - 1)
            logger.info("Task errored: id=%s error=%s", task_id, error[:50])
            return task

    def can_spawn(self, count: int = 1) -> bool:
        """检查是否可以创建新任务。

        Args:
            count: 计划创建的任务数量

        Returns:
            True 表示可以创建, False 表示已超限
        """
        with self._lock:
            return self._can_spawn_internal(count)

    def get_stats(self) -> dict:
        """获取引擎统计信息。

        Returns:
            包含各项统计数据的字典
        """
        with self._lock:
            total = len(self._tasks)
            status_counts: Dict[str, int] = {}
            for task in self._tasks.values():
                status_counts[task.status] = status_counts.get(task.status, 0) + 1

            return {
                "total_tasks": total,
                "running_count": self._running_count,
                "max_concurrent": self.max_concurrent,
                "token_budget": self.token_budget,
                "available_slots": self.max_concurrent - self._running_count,
                "status_breakdown": status_counts,
            }

    def run_task(self, task_id: str) -> str:
        """执行任务（模拟）,返回摘要。

        实际实现中会 fork 子代理会话。
        这里模拟执行过程,返回结果摘要。

        Args:
            task_id: 要执行的任务 ID

        Returns:
            任务执行摘要

        Raises:
            KeyError: 任务不存在
            ValueError: 任务状态不允许运行
        """
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise KeyError(f"任务 '{task_id}' 不存在")
            if task.status != STATUS_RUNNING:
                raise ValueError(f"任务状态 '{task.status}' 不允许运行,需为 '{STATUS_RUNNING}'")

        # 模拟执行过程
        # 实际场景中这里会 fork 子代理会话并等待结果
        time.sleep(0.01)  # 模拟少量处理时间

        summary = self._simulate_execution(task)

        # 标记完成
        self.complete_task(task_id, summary)
        return summary

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _can_spawn_internal(self, count: int) -> bool:
        """内部并发检查（需已持有锁）。

        Args:
            count: 计划创建的任务数量

        Returns:
            True 表示可以创建
        """
        return self._running_count + count <= self.max_concurrent

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """粗略估算文本的 token 数量。

        按平均每 token 约 4 个字符估算。

        Args:
            text: 待估算的文本

        Returns:
            估算的 token 数量
        """
        if not text:
            return 0
        return max(1, len(text) // 4)

    @staticmethod
    def _truncate_to_budget(goal: str, context: str, budget: int) -> str:
        """在 token 预算内截断 context。

        保留完整的 goal,按比例截断 context 以适配预算。

        Args:
            goal: 任务目标 (始终保留)
            context: 背景信息 (可截断)
            budget: token 预算

        Returns:
            截断后的 context
        """
        goal_tokens = DelegationEngine._estimate_tokens(goal)
        remaining = budget - goal_tokens
        if remaining <= 0:
            return ""

        # 估算 context token 数
        context_tokens = DelegationEngine._estimate_tokens(context)
        if context_tokens <= remaining:
            return context

        # 按比例截断 (字符数与 token 数近似线性)
        ratio = remaining / context_tokens if context_tokens > 0 else 0
        truncated_len = max(0, int(len(context) * ratio))
        return context[:truncated_len] + "... [已截断]"

    @staticmethod
    def _simulate_execution(task: SubagentTask) -> str:
        """模拟任务执行,生成摘要。

        根据任务的角色和工具集生成合理的执行摘要。

        Args:
            task: 要模拟执行的任务

        Returns:
            执行摘要字符串
        """
        role_label = "编排者" if task.role == "orchestrator" else "叶子节点"
        toolset_info = f", 工具集: {', '.join(task.toolsets)}" if task.toolsets else ""
        model_info = f", 模型: {task.model}" if task.model else ""

        summary = (
            f"[{role_label}] 任务 '{task.goal}' 执行完成{toolset_info}{model_info}。"
            f"子代理已独立完成目标并返回结果。"
        )

        if task.context:
            summary += f" 背景: {task.context[:80]}..."

        return summary
