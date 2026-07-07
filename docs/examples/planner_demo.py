"""Elution Planner 示例 — 目标分解与任务计划"""
import asyncio
import sys
import json

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.llm.base import MockLLMClient
from src.planner.planner import Planner


async def main():
    # 预设 LLM 返回结构化的任务分解 JSON
    json_plan = json.dumps([
        {"title": "创建数据库模型", "description": "设计 User 和 Post 模型", "parents": []},
        {"title": "实现 API 路由", "description": "CRUD 接口", "parents": ["task_0"]},
        {"title": "编写单元测试", "description": "覆盖核心逻辑", "parents": ["task_1"]},
    ])

    llm = MockLLMClient(responses=[{"content": json_plan, "finish_reason": "stop"}])
    planner = Planner(llm=llm)

    # 分解目标为可执行计划
    plan = await planner.plan(
        goal="构建博客 API",
        context="使用 FastAPI + SQLAlchemy",
    )

    print(f"计划: {plan.goal}")
    for task in plan.tasks:
        print(f"  ├─ [{task.status.value}] {task.title}: {task.description}")
    print(f"  共 {len(plan.tasks)} 个任务")


if __name__ == "__main__":
    asyncio.run(main())
