"""Elution AgentLoop 示例 — 子智能体对话循环"""
import asyncio
import sys

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.llm.base import MockLLMClient
from src.agent.subagent import SubAgent


async def main():
    # 创建 mock LLM，预设两条响应模拟对话
    llm = MockLLMClient(responses=[
        {"content": "你好！我需要帮助完成一个编程任务。", "finish_reason": "stop"},
        {"content": "好的，我会先分析需求，然后逐步实现。", "finish_reason": "stop"},
    ])
    agent = SubAgent(llm, system_prompt="你是一个乐于助人的编程助手。")

    # 运行对话循环 — 模拟用户输入和智能体响应
    user_input = "请帮我写一个排序算法"
    result = await agent.run(user_input)
    print(f"[用户] {user_input}")
    print(f"[智能体] {result}")

    # 连续对话 — 利用记忆上下文
    follow_up = "用 Python 实现"
    result2 = await agent.run(follow_up)
    print(f"[用户] {follow_up}")
    print(f"[智能体] {result2}")

    # 检查对话历史
    print(f"\n对话轮次: {agent.conversation_history.length()}")


if __name__ == "__main__":
    asyncio.run(main())
