# Lesson 14: 自主规划模块 (Planner)

## 逆向标本

- `writing-plans`: Bite-sized 分解 + 精确路径 + 完整代码 + 验证步骤
- `kanban-orchestrator`: 任务图 DAG + fan-out/fan-in + 依赖门控 + 并行组检测
- `plan`: 先规划后执行 + Markdown 计划文档
- `subagent-driven-development`: 2 阶段执行 (实现 + 审查) + 失败处理

## 学到的概念

### 1. 目标分解原则
- 每个任务 2-5 分钟专注工作
- 包含具体文件路径
- 包含验证步骤
- 尽可能独立 (fan-out for parallel)

### 2. 任务图结构
- DAG (有向无环图)
- 拓扑排序决定执行顺序
- 并行组检测 (无共同依赖的任务可并行)
- 关键路径分析 (最长依赖链)
- 循环依赖检测 (拒绝执行)

### 3. 执行策略
- 依赖门控: 子任务在父任务完成后自动推进
- 并行调度: 同一并行组内并发执行
- 状态机: pending -> ready -> in_progress -> completed/failed
- 上下文链: 子任务可访问父任务结果

## 实现模块

```
src/planner/
├── __init__.py       # 包入口
├── models.py         # TaskNode, Plan, TaskStatus, PlanStatus
├── graph.py          # TaskGraph, CycleDetectedError, GraphError
├── decomposer.py     # GoalDecomposer (LLM 驱动)
├── executor.py       # PlanExecutor, ExecutionError
└── planner.py        # Planner (Facade)
```

## 测试覆盖

- 65 个测试，全部通过
- 覆盖: 模型、图算法、分解器、执行器、集成
- 包含: fan-out/fan-in、循环检测、fail-fast、回调、LLM 集成

## 关键代码

### TaskGraph 拓扑排序
```python
def topological_sort(self) -> List[str]:
    """Kahn's algorithm 拓扑排序。"""
    in_degree = defaultdict(int)
    for node_id, deps in self.adjacency.items():
        for dep in deps:
            in_degree[dep] += 1

    queue = deque(n for n, d in in_degree.items() if d == 0)
    for node_id in self.task_ids:
        if node_id not in in_degree:
            queue.append(node_id)

    result = []
    while queue:
        node = queue.popleft()
        result.append(node)
        for neighbor in self.adjacency.get(node, []):
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    if len(result) != len(self.task_ids):
        raise GraphError("Cycle detected in graph")
    return result
```

### PlanExecutor 并行调度
```python
while not plan.is_done:
    promoted = plan.promote_ready()
    ready = plan.ready_tasks

    if not ready:
        # 等待 in_progress 或检测死锁
        ...

    await asyncio.gather(
        *[_run_task(t) for t in ready],
        return_exceptions=True,
    )
```

## 踩坑记录

1. **DECOMPOSE_PROMPT 格式冲突**: `.format()` 与 JSON 示例中的 `{{}}` 冲突 → 改用 `%s` 格式
2. **空计划 is_done**: `all()` on empty list returns True, but we wanted False → 改为显式检查
3. **asyncio.gather 吞异常**: `return_exceptions=True` 把 ExecutionError 当返回值 → 需手动检查并重抛
4. **自依赖误报为循环**: 自环确实是循环 → 测试改为期望 CycleDetectedError

## 与 Hermes 对齐

| Hermes 特性 | Elution 实现 | 状态 |
|------------|-------------|------|
| Bite-sized 分解 | GoalDecomposer | ✓ |
| 精确文件路径 | TaskNode.description | ✓ |
| 并行组检测 | TaskGraph.parallel_groups | ✓ |
| 依赖门控 | Plan.promote_ready() | ✓ |
| Markdown 计划 | Planner.generate_markdown | ✓ |
| 失败快速终止 | PlanExecutor.fail_fast | ✓ |
| 回调通知 | on_task_start/complete/fail | ✓ |

---

**下一步**: 将 Planner 集成到 AgentLoop，使智能体能自主规划 + 执行复杂目标。

[[lesson-13-skill-system]] → [[lesson-14-planner-module]] → [[lesson-15-agent-integration]]
