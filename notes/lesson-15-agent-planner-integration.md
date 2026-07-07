# Lesson 15: AgentLoop + Planner 集成

## 集成思路

将 Planner 作为 AgentLoop 的可选能力接入,不破坏原有对话模式。

新增 `plan_and_run()` 异步方法:
1. 接收高层目标 + 上下文
2. 调用 GoalDecomposer 分解
3. TaskGraph 分析并行组
4. PlanExecutor 依赖感知执行
5. 结果写入对话历史 + Memory

## 关键改动

### AgentLoop 新增

```python
# 初始化
self.planner = Planner(llm=llm_client, config={...})
self.planning_enabled = config.get("planner", {}).get("enabled", True)

# 新方法
async def plan_and_run(self, goal: str, context: str = "") -> Dict[str, Any]:
    plan = await self.planner.plan_async(goal, context=context)
    analysis = self.planner.analyze(plan)
    result = await self.planner.execute_async(plan)
    if result["status"] == "completed":
        self.conversation_history.append({"role": "assistant", "content": result["summary"]})
        self.memory.sync(goal, result["summary"])
    return result
```

### 踩坑: 事件循环嵌套

**问题**: `decompose()` 内部用 `asyncio.run()` 包装异步方法,但 `plan_and_run` 已在运行中的事件循环,导致 `RuntimeError: asyncio.run() cannot be called from a running event loop`。

**解决**: `plan_and_run` 直接使用 `plan_async()` 和 `execute_async()`,跳过 `asyncio.run()` 包装。

**教训**: 在 async 上下文中永远不要调用 `asyncio.run()`。提供 `*_async` 变体供 async 调用者使用。

## 配置

```yaml
planner:
  enabled: true
  max_tasks: 5
  max_concurrent: 3
  fail_fast: false
```

## 使用方式

```python
agent = AgentLoop(llm_client, config={"planner": {"enabled": True}})

# 自主规划模式
result = await agent.plan_and_run(
    "Build a REST API with user auth",
    context="Use FastAPI, Python 3.12, SQLite"
)
# result["status"] == "completed"
# result["completed_count"] == 3
```

## 测试

- 7 项 AgentLoop + Planner 集成测试
- 566 总测试保持全绿

## 项目状态更新

| 指标 | 旧值 | 新值 |
|------|------|------|
| 源文件 | 44 | 50 (+6) |
| 代码行数 | 13,245 | 14,813 (+1,568) |
| 测试文件 | 21 | 23 (+2) |
| 测试行数 | 9,623 | 10,672 (+1,049) |
| 总测试 | 506 | 573 (+67) |
| notes 数 | 13 | 15 |

---

[[lesson-14-planner-module]] → [[lesson-15-agent-planner-integration]]
