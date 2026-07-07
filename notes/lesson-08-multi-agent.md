---
title: "第 8 讲 — Multi-Agent 协调与子智能体管理"
tags: [elution, agent, multi-agent, delegation]
date: 2026-06-25
status: completed
links: [[lesson-07-integration-testing], [lesson-06-tool-modules]]
---

# 第 8 讲 — Multi-Agent 协调与子智能体管理

## 逆向来源

Hermes `delegate_tool.py` (3188行)：
- `_build_child_agent` — 构建隔离上下文的子智能体
- `_run_single_child` — 运行单个子智能体
- `delegate_task` — 主入口，支持单任务/批量并行

## 核心概念

### 子智能体角色系统

- **LEAF**: 叶子节点，不能继续委派任务
- **ORCHESTRATOR**: 编排节点，可以生成自己的子工人

### 任务分解模式

1. **串行模式**: 子任务顺序执行，前一个结果影响下一个 (上下文链)
2. **并行模式**: 独立子任务同时执行，最后聚合
3. **分解模式**: LLM 自动拆解复杂目标为子任务

### 子智能体隔离原则

- 独立消息历史 (不共享父智能体上下文)
- 受限工具集 (白名单机制)
- 独立轮次/超时限制
- 不能递归委派 (leaf 角色限制深度)

## Elution 实现

### SubAgent (子智能体执行单元)

```python
agent = SubAgent(agent_id="researcher_1", llm=llm)
task = SubAgentTask(task_id="t1", goal="Research X")
result = await agent.run(task)
```

- `agent_id`: 唯一标识
- `allowed_toolsets`: 工具白名单
- `max_turns`: 轮次上限 (默认 50)
- `timeout`: 超时秒数
- `role`: leaf/orchestrator

### SubAgentResult (结构化结果)

```python
@dataclass
class SubAgentResult:
    task_id: str
    agent_id: str
    success: bool
    summary: str
    status: str  # completed/failed/timeout/max_turns_reached
    error: Optional[str]
    turns: int
    tool_calls: int
```

### AgentCoordinator (协调器)

三种执行模式:

```python
coord = AgentCoordinator(llm=llm, max_concurrent=3)

# 串行 (上下文链)
results = await coord.run_sequential(tasks, context_chain=True)

# 并行 (Semaphore 控并发)
results = await coord.run_parallel(tasks)

# 自动分解 + 执行
outcome = await coord.decompose_and_run(goal="Build feature X")
```

### AgentPool (工作单元池)

```python
pool = AgentPool(max_workers=2, llm=llm)
pool.start()

f1 = pool.submit(SubAgentTask(task_id="a", goal="Task A"))
f2 = pool.submit(SubAgentTask(task_id="b", goal="Task B"))

results = pool.wait_all([f1, f2], timeout=30)
pool.stop()
```

### 便捷函数

```python
# 单任务委托
results = await delegate_task(llm, goal="Research topic", context="...")

# 批量委托
tasks = [SubAgentTask(task_id="1", goal="A"), ...]
results = await delegate_task(llm, tasks=tasks, max_concurrent=3)
```

## 关键设计决策

1. **异步优先**: 全部基于 asyncio，天然支持并行
2. **Future 句柄**: 提交即返回，不阻塞主流程
3. **Semaphore 并发控制**: 避免过多子智能体同时消耗 API
4. **上下文链**: 串行模式下前一个结果自动注入下一个上下文
5. **LLM 共享**: 子智能体共享同一个 LLM 客户端 (节省资源)
6. **结构化结果**: 每个子智能体返回统一格式的结果摘要

## 集成测试结果

9/9 全部通过:

| # | 测试 | 结果 |
|---|------|------|
| 1 | SubAgent 基本运行 | ✓ |
| 2 | 工具集隔离 | ✓ |
| 3 | 错误处理 | ✓ |
| 4 | Coordinator 串行 | ✓ |
| 5 | Coordinator 并行 | ✓ |
| 6 | AgentPool 提交与回收 | ✓ |
| 7 | 最大轮次限制 | ✓ |
| 8 | 超时处理 | ✓ |
| 9 | 结果聚合 | ✓ |

## 文件清单

- `src/agent/__init__.py` — agent 包
- `src/agent/subagent.py` — SubAgent, SubAgentTask, SubAgentResult (294行)
- `src/agent/coordinator.py` — AgentCoordinator, delegate_task (313行)
- `src/agent/pool.py` — AgentPool, Worker, SubAgentFuture (246行)
- `tests/test_multi_agent.py` — 9 项集成测试 (293行)

## 逆向学到的要点

1. Hermes 子智能体通过 **session 隔离**实现上下文隔离 (每个子智能体独立 session)
2. `max_spawn_depth` 控制递归委派深度 (默认 1 = 扁平)
3. `max_concurrent_children` 控制单批次并行上限 (默认 3)
4. `max_async_children` 控制后台并发上限 (与 batch 独立)
5. 子智能体 **不能**使用: clarify, memory, send_message, execute_code (leaf 角色)
6. 工具集通过 **白名单交集** 机制限制 (子集不能超出父集)
7. 结果通过 **摘要报告** 回传 (不是实时流式)
