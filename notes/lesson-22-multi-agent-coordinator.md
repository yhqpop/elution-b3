---
title: "第22讲 多 Agent 协调器"
date: 2026-06-25
tags: [elution, note, lesson-22]
---

# 第22讲 多 Agent 协调器

## 学习目标

实现 AgentCoordinator，支持任务分解、并行执行和结果汇总。

## 核心架构

### 数据结构

```python
SubTask:
  goal: str              # 任务目标
  context: str           # 背景信息
  task_id: str           # 唯一 ID
  depends_on: List[str]  # 依赖的任务 ID
  status: TaskStatus     # PENDING → RUNNING → COMPLETED/FAILED

SubTaskResult:
  task_id: str
  goal: str
  status: TaskStatus
  content: str           # 执行结果
  error: Optional[str]
  duration: float

CoordinatorResult:
  tasks: List[SubTaskResult]
  aggregated_summary: str
  total_duration: float
  success_count: int
  failed_count: int
```

### 协调器流程

```
execute(goal, context)
  ├─ decompose_task()     # LLM 分解为 2-5 个子任务
  ├─ dispatch_tasks()     # 并行或顺序执行
  │   ├─ 并行: asyncio.gather() + Semaphore(max_parallel)
  │   └─ 顺序: for 循环逐个执行
  ├─ aggregate_results()  # LLM 汇总所有结果
  └─ CoordinatorResult    # 返回结构化结果
```

### 关键设计

1. **_extract_content()**: 统一提取 LLMResponse/dict/str 的 content 字段
2. **Semaphore 控制并发**: `asyncio.Semaphore(max_parallel)` 限制并行度
3. **asyncio.wait_for()**: 每个子任务独立超时
4. **return_exceptions=True**: gather 中单个任务失败不影响其他任务
5. **降级链**: 分解失败 → 单任务; 汇总失败 → 原始结果拼接

## 逆向来源

- Hermes: `delegate_task` 工具 (子智能体委派)
- Hermes: `subagent-driven-development` 技能
- 改造思路: 简化版多 agent，纯 Python asyncio 实现，无需进程隔离
