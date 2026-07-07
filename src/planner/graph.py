"""Elution Planner — TaskGraph: DAG + 拓扑排序 + 并行组检测。

逆向自 Hermes kanban-orchestrator 的任务图概念:
- fan-out: 多个独立并行任务
- fan-in: 多个任务汇聚到一个综合任务
- 依赖门控: 子任务在父任务完成后自动推进

核心功能:
- 构建 DAG (有向无环图)
- 检测循环依赖
- 拓扑排序
- 并行组检测 (同一层可并行的任务集合)
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Set, Tuple

from .models import Plan, TaskNode, TaskStatus


class GraphError(Exception):
    """图结构错误。"""
    pass


class CycleDetectedError(GraphError):
    """循环依赖检测。"""
    pass


class TaskGraph:
    """任务有向无环图 (DAG)。

    提供:
    - 拓扑排序: 保证依赖先于依赖者
    - 并行组: 按层级分组,每组内任务可并行
    - 依赖检查: 循环依赖检测

    用法:
        graph = TaskGraph()
        graph.add_task("A")
        graph.add_task("B")
        graph.add_task("C", parents=["A", "B"])  # fan-in
        groups = graph.parallel_groups()  # [["A", "B"], ["C"]]
    """

    def __init__(self, plan: Plan) -> None:
        self.plan = plan
        self._adjacency: Dict[str, List[str]] = {}
        self._in_degree: Dict[str, int] = {}
        self._build()

    def _build(self) -> None:
        """从 Plan 构建图结构。"""
        task_ids = {t.task_id for t in self.plan.tasks}

        for task in self.plan.tasks:
            self._adjacency.setdefault(task.task_id, [])
            self._in_degree.setdefault(task.task_id, 0)

        # 构建边: parent -> child
        for task in self.plan.tasks:
            for parent_id in task.parents:
                if parent_id not in task_ids:
                    continue  # 忽略不存在的依赖
                self._adjacency.setdefault(parent_id, []).append(task.task_id)
                self._in_degree[task.task_id] += 1

        # 检查循环依赖
        self._detect_cycle()

    def _detect_cycle(self) -> None:
        """使用 Kahn 算法检测循环。"""
        in_degree = dict(self._in_degree)
        queue = deque(
            node for node, degree in in_degree.items() if degree == 0
        )
        visited_count = 0

        while queue:
            node = queue.popleft()
            visited_count += 1
            for neighbor in self._adjacency.get(node, []):
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if visited_count != len(self._in_degree):
            raise CycleDetectedError(
                f"Cycle detected in task graph. "
                f"Visited {visited_count}/{len(self._in_degree)} nodes."
            )

    def topological_sort(self) -> List[str]:
        """拓扑排序 (Kahn 算法)。

        Returns:
            按依赖顺序排列的任务 ID 列表

        Raises:
            CycleDetectedError: 存在循环依赖
        """
        in_degree = dict(self._in_degree)
        queue = deque(
            node for node, degree in in_degree.items() if degree == 0
        )
        result: List[str] = []

        while queue:
            node = queue.popleft()
            result.append(node)
            for neighbor in self._adjacency.get(node, []):
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        return result

    def parallel_groups(self) -> List[List[str]]:
        """按层级分组,每组内任务可并行执行。

        返回层级列表:
          Level 0: 无依赖的根任务 (可立即并行)
          Level 1: 仅依赖 Level 0 的任务
          Level 2: 依赖 Level 0 或 1 的任务
          ...

        Returns:
            每个子列表是一个可并行执行的任务组

        Example:
            A (no deps)  ─┐
            B (no deps)  ─┼-> C (deps: A, B) -> D
                          │
            E (no deps)  ─┘

            Returns: [["A", "B", "E"], ["C"], ["D"]]
        """
        levels: Dict[str, int] = {}
        in_degree = dict(self._in_degree)
        queue = deque(
            node for node, degree in in_degree.items() if degree == 0
        )

        for node in queue:
            levels[node] = 0

        while queue:
            node = queue.popleft()
            current_level = levels[node]
            for neighbor in self._adjacency.get(node, []):
                in_degree[neighbor] -= 1
                # 节点的层级 = 所有父节点最大层级 + 1
                levels[neighbor] = max(levels.get(neighbor, 0), current_level + 1)
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        # 按层级分组
        max_level = max(levels.values()) if levels else -1
        groups: List[List[str]] = [[] for _ in range(max_level + 1)]
        for node, level in levels.items():
            groups[level].append(node)

        return groups

    def get_dependencies(self, task_id: str) -> Set[str]:
        """获取任务的所有直接依赖。

        Args:
            task_id: 任务 ID

        Returns:
            直接依赖的任务 ID 集合
        """
        task = self.plan.get_task(task_id)
        if task is None:
            return set()
        task_ids = {t.task_id for t in self.plan.tasks}
        return set(p for p in task.parents if p in task_ids)

    def get_all_ancestors(self, task_id: str) -> Set[str]:
        """获取任务的所有祖先 (传递闭包)。

        Args:
            task_id: 任务 ID

        Returns:
            所有祖先任务的 ID 集合
        """
        ancestors: Set[str] = set()
        queue = deque(list(self.get_dependencies(task_id)))

        while queue:
            node = queue.popleft()
            if node in ancestors:
                continue
            ancestors.add(node)
            for dep in self.get_dependencies(node):
                if dep not in ancestors:
                    queue.append(dep)

        return ancestors

    def get_dependents(self, task_id: str) -> Set[str]:
        """获取依赖该任务的所有下游任务。

        Args:
            task_id: 任务 ID

        Returns:
            直接依赖者的 ID 集合
        """
        return set(self._adjacency.get(task_id, []))

    def get_root_tasks(self) -> List[str]:
        """获取无依赖的根任务 (可立即启动)。

        Returns:
            根任务 ID 列表
        """
        return [
            node for node, degree in self._in_degree.items() if degree == 0
        ]

    def critical_path(self) -> List[str]:
        """计算关键路径 (最长依赖链)。

        使用动态规划: 每个节点的 earliest_finish = max(父节点 earliest_finish) + 1
        关键路径 = 最早完成时间最长的路径。

        Returns:
            关键路径上的任务 ID 列表 (从根到叶子)
        """
        if not self._in_degree:
            return []

        topo_order = self.topological_sort()
        dist: Dict[str, int] = {}
        predecessor: Dict[str, Optional[str]] = {}

        for node in topo_order:
            dist[node] = 0
            predecessor[node] = None

        for node in topo_order:
            for neighbor in self._adjacency.get(node, []):
                new_dist = dist[node] + 1
                if new_dist > dist.get(neighbor, 0):
                    dist[neighbor] = new_dist
                    predecessor[neighbor] = node

        # 找到终点
        end_node = max(dist, key=dist.get)

        # 回溯路径
        path: List[str] = []
        current: Optional[str] = end_node
        while current is not None:
            path.append(current)
            current = predecessor[current]
        path.reverse()

        return path

    def validate(self) -> List[str]:
        """验证图完整性。

        Returns:
            问题列表 (空 = 无问题)
        """
        issues: List[str] = []
        task_ids = {t.task_id for t in self.plan.tasks}

        for task in self.plan.tasks:
            for parent_id in task.parents:
                if parent_id not in task_ids:
                    issues.append(
                        f"Task {task.task_id} depends on non-existent task {parent_id}"
                    )
            if task.task_id in task.parents:
                issues.append(
                    f"Task {task.task_id} depends on itself"
                )

        return issues

    @classmethod
    def from_plan(cls, plan: Plan) -> "TaskGraph":
        """从 Plan 创建图。

        Raises:
            CycleDetectedError: 循环依赖
            GraphError: 图结构错误
        """
        return cls(plan)
