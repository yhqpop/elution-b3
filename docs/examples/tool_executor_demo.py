"""Elution ToolExecutor 示例 — 注册并执行工具"""
import asyncio
import sys

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.tools.executor import ToolExecutor


async def main():
    executor = ToolExecutor()

    # 注册工具 — 使用普通函数或协程
    executor.register_tool("计算", lambda x, y: x + y, "两个数相加")

    async def 搜索(关键词: str) -> str:
        return f"找到 10 条关于 '{关键词}' 的结果"

    executor.register_tool("搜索", 搜索, "搜索关键词")

    # 查看已注册工具
    print(f"已注册工具: {[t['name'] for t in executor.list_tools()]}")

    # 执行工具调用
    result1 = await executor.execute("计算", {"x": 3, "y": 4})
    print(f"计算(3, 4) = {result1}")

    result2 = await executor.execute("搜索", {"关键词": "Python"})
    print(f"搜索('Python') = {result2}")


if __name__ == "__main__":
    asyncio.run(main())
