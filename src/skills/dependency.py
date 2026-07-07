"""技能依赖解析 — 自动确定加载顺序与循环检测。

功能:
1. 从 SKILL.md frontmatter 解析 depends_on 字段
2. 拓扑排序确定加载顺序
3. 循环依赖检测与报告
4. 缺失依赖处理策略 (严格/宽松/忽略)

逆向自 Hermes skill 加载逻辑 + pip 依赖解析模式。

用法:
    resolver = SkillDependencyResolver()
    resolver.add_skill(skill)
    order = resolver.resolve()  # [skill_name, ...] 拓扑排序
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


class DependencyPolicy(Enum):
    """缺失依赖处理策略。"""
    STRICT = "strict"      # 缺失依赖时拒绝加载
    LENIENT = "lenient"    # 警告但继续加载
    IGNORE = "ignore"      # 完全忽略缺失依赖


@dataclass
class DependencyInfo:
    """单个技能的依赖信息。

    Args:
        skill_name: 技能名称
        depends_on: 直接依赖列表
        optional_deps: 可选依赖列表
        version_constraints: 版本约束 {dep_name: ">=1.0"} (预留)
    """
    skill_name: str
    depends_on: List[str] = field(default_factory=list)
    optional_deps: List[str] = field(default_factory=list)
    version_constraints: Dict[str, str] = field(default_factory=dict)


@dataclass
class ResolutionResult:
    """依赖解析结果。

    Args:
        load_order: 拓扑排序后的加载顺序
        has_cycles: 是否存在循环依赖
        cycles: 循环依赖详情 [(skill_a, skill_b, ...)]
        missing_deps: 缺失的依赖 {skill_name: [missing_dep, ...]}
        skipped: 因依赖问题被跳过的技能
        status: 解析状态
    """
    load_order: List[str] = field(default_factory=list)
    has_cycles: bool = False
    cycles: List[Tuple[str, ...]] = field(default_factory=list)
    missing_deps: Dict[str, List[str]] = field(default_factory=dict)
    skipped: List[str] = field(default_factory=list)
    status: str = "ok"  # "ok" | "warning" | "error"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "load_order": self.load_order,
            "has_cycles": self.has_cycles,
            "cycles": [list(c) for c in self.cycles],
            "missing_deps": self.missing_deps,
            "skipped": self.skipped,
            "status": self.status,
        }


class SkillDependencyResolver:
    """技能依赖解析器。

    Args:
        policy: 缺失依赖处理策略
    """

    def __init__(self, policy: DependencyPolicy = DependencyPolicy.STRICT):
        self._graph: Dict[str, Set[str]] = {}      # skill -> set of deps
        self._reverse: Dict[str, Set[str]] = {}     # skill -> set of dependents
        self._policy = policy
        self._optional: Dict[str, Set[str]] = {}    # skill -> optional deps
        self._known_skills: Set[str] = set()

    @property
    def skill_count(self) -> int:
        """已注册技能数。"""
        return len(self._graph)

    def add_skill(self, skill_name: str, deps: List[str] = None,
                  optional: List[str] = None) -> None:
        """添加技能及其依赖声明。

        Args:
            skill_name: 技能名称
            deps: 必需依赖列表
            optional: 可选依赖列表
        """
        deps = deps or []
        optional = optional or []

        self._known_skills.add(skill_name)
        self._graph.setdefault(skill_name, set()).update(deps)
        self._optional[skill_name] = set(optional)

        for dep in deps:
            self._known_skills.add(dep)
            self._reverse.setdefault(dep, set()).add(skill_name)
            self._graph.setdefault(dep, set())

    def remove_skill(self, skill_name: str) -> None:
        """移除技能及其依赖关系。"""
        if skill_name in self._graph:
            # 从其他技能的依赖中移除
            for dep in self._graph[skill_name]:
                self._reverse.setdefault(dep, set()).discard(skill_name)
            del self._graph[skill_name]

        # 从反向图中移除
        self._reverse.pop(skill_name, None)
        self._optional.pop(skill_name, None)
        self._known_skills.discard(skill_name)

    def resolve(self) -> ResolutionResult:
        """执行依赖解析，返回拓扑排序结果。

        Returns:
            ResolutionResult 包含加载顺序和依赖问题
        """
        result = ResolutionResult()

        # 1. 检测循环依赖
        cycles = self._detect_cycles()
        if cycles:
            result.has_cycles = True
            result.cycles = cycles

        # 2. 检测缺失依赖
        missing = self._find_missing_deps()
        if missing:
            result.missing_deps = missing

        # 3. 根据策略处理
        if result.has_cycles:
            if self._policy == DependencyPolicy.STRICT:
                result.status = "error"
                return result
            else:
                result.status = "warning"
                # 尝试打破循环 (移除最后一个依赖)
                self._break_cycles(cycles)

        # 4. 拓扑排序 (Kahn's algorithm)
        order = self._topological_sort(result)
        result.load_order = order
        result.status = "ok" if not result.missing_deps and not result.has_cycles else "warning"

        return result

    def get_dependency_tree(self, skill_name: str) -> Dict[str, Any]:
        """获取单个技能的完整依赖树。

        Args:
            skill_name: 技能名称

        Returns:
            依赖树字典 {skill_name: {children: {...}}}
        """
        tree: Dict[str, Any] = {}
        visited: Set[str] = set()
        self._build_tree(skill_name, tree, visited)
        return tree

    def get_dependents(self, skill_name: str) -> List[str]:
        """获取依赖某技能的所有技能 (反向依赖)。

        Args:
            skill_name: 技能名称

        Returns:
            依赖该技能的技能列表
        """
        return sorted(self._reverse.get(skill_name, set()))

    def get_transitive_deps(self, skill_name: str) -> Set[str]:
        """获取传递依赖 (所有间接依赖)。

        Args:
            skill_name: 技能名称

        Returns:
            传递依赖集合
        """
        result: Set[str] = set()
        queue = deque(self._graph.get(skill_name, set()))
        while queue:
            dep = queue.popleft()
            if dep not in result:
                result.add(dep)
                queue.extend(self._graph.get(dep, set()) - result)
        return result

    def validate(self) -> List[str]:
        """验证依赖图完整性。

        Returns:
            问题列表 (空表示无问题)
        """
        issues = []

        # 检查自依赖
        for skill, deps in self._graph.items():
            if skill in deps:
                issues.append(f"Self-dependency detected: {skill}")

        # 检查循环
        cycles = self._detect_cycles()
        for cycle in cycles:
            issues.append(f"Circular dependency: {' -> '.join(cycle)}")

        return issues

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _detect_cycles(self) -> List[Tuple[str, ...]]:
        """检测循环依赖 (DFS)。"""
        WHITE, GRAY, BLACK = 0, 1, 2
        color: Dict[str, int] = {s: WHITE for s in self._graph}
        parent: Dict[str, Optional[str]] = {s: None for s in self._graph}
        cycles: List[Tuple[str, ...]] = []

        def dfs(node: str) -> None:
            color[node] = GRAY
            for neighbor in self._graph.get(node, set()):
                if neighbor not in color:
                    continue
                if color[neighbor] == GRAY:
                    # 找到循环
                    cycle = [neighbor, node]
                    current = node
                    while parent.get(current) and parent[current] != neighbor:
                        current = parent[current]
                        cycle.append(current)
                    cycle.reverse()
                    cycles.append(tuple(cycle))
                elif color[neighbor] == WHITE:
                    parent[neighbor] = node
                    dfs(neighbor)
            color[node] = BLACK

        for node in list(self._graph.keys()):
            if color.get(node, WHITE) == WHITE:
                dfs(node)

        return cycles

    def _break_cycles(self, cycles: List[Tuple[str, ...]]) -> None:
        """尝试打破循环依赖 (移除最后一条边)。"""
        for cycle in cycles:
            if len(cycle) >= 2:
                # 移除最后一条边 (最后一个节点 -> 第一个节点)
                last, first = cycle[-1], cycle[0]
                if last in self._graph and first in self._graph[last]:
                    self._graph[last].discard(first)
                    logger.warning(
                        "Broke cycle by removing dep: %s -> %s", last, first
                    )

    def _find_missing_deps(self) -> Dict[str, List[str]]:
        """查找缺失的依赖。

        Returns:
            {skill_name: [missing_dep_names]}
        """
        missing = {}
        for skill, deps in self._graph.items():
            skill_deps = list(deps - self._known_skills)
            if skill_deps:
                missing[skill] = skill_deps
        return missing

    def _topological_sort(self, result: ResolutionResult) -> List[str]:
        """Kahn 算法拓扑排序。"""
        in_degree: Dict[str, int] = {s: 0 for s in self._graph}
        for skill, deps in self._graph.items():
            for dep in deps:
                if dep in in_degree:
                    in_degree[dep] = in_degree.get(dep, 0)
                    # 注意: dep 是 skill 依赖的,所以 skill 的入度++
                    # 但我们的图是 skill -> deps, 需要反向
                    pass

        # 重新计算: skill 依赖于 deps, 所以 deps 必须在 skill 之前
        # 入度 = 依赖数量
        in_degree = {s: len(deps) for s, deps in self._graph.items()}

        queue = deque(sorted([s for s, d in in_degree.items() if d == 0]))
        order = []

        while queue:
            node = queue.popleft()
            order.append(node)
            # 找到依赖 node 的技能
            dependents = self._reverse.get(node, set())
            for dep_skill in sorted(dependents):
                if dep_skill in in_degree:
                    in_degree[dep_skill] -= 1
                    if in_degree[dep_skill] == 0:
                        queue.append(dep_skill)

        # 如果有些节点没加入 (循环), 按字母序追加
        remaining = sorted(set(self._graph.keys()) - set(order))
        for node in remaining:
            order.append(node)
            result.skipped.append(node)

        return order

    def _build_tree(
        self,
        skill_name: str,
        tree: Dict[str, Any],
        visited: Set[str],
    ) -> None:
        """递归构建依赖树。"""
        if skill_name in visited:
            tree[skill_name] = {"children": "... (cycle)"}
            return
        visited.add(skill_name)

        deps = self._graph.get(skill_name, set())
        children: Dict[str, Any] = {}
        for dep in sorted(deps):
            self._build_tree(dep, children, visited)
        tree[skill_name] = {"children": children}