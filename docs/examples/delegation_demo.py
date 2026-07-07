"""Elution DelegationEngine 示例 — 派生子智能体"""
import asyncio
import sys
import json

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.llm.base import MockLLMClient
from src.core.delegation import DelegationEngine


async def main():
    # Mock LLM 返回委派响应
    llm = MockLLMClient(responses=[
        {"content": "子任务已完成：代码已重构并添加测试。", "finish_reason": "stop"},
    ])

    engine = DelegationEngine(llm_client=llm)

    # 委派任务给子智能体
    result = await engine.delegate(
        task="重构用户认证模块",
        context="项目使用 FastAPI + JWT",
        instruction="将认证逻辑拆分为独立的服务层",
    )

    print(f"任务: {result.task_id}")
    print(f"状态: {result.status.value}")
    print(f"结果: {result.result}")


if __name__ == "__main__":
    asyncio.run(main())
