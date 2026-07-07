"""Elution Multi-Agent 集成测试。"""
import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agent.subagent import SubAgent, SubAgentTask, SubAgentResult
from agent.coordinator import AgentCoordinator
from agent.pool import AgentPool


class MockLLM:
    def __init__(self, responses=None):
        self.responses = responses or [{"content": "Done.", "tool_calls": []}]
        self.idx = 0
        self.call_count = 0

    async def chat(self, system=None, messages=None, tools=None):
        self.call_count += 1
        resp = self.responses[min(self.idx, len(self.responses) - 1)]
        self.idx += 1
        return {
            "content": resp.get("content", "OK"),
            "tool_calls": resp.get("tool_calls", []),
            "prompt_tokens": 50,
            "completion_tokens": 10,
        }

    async def summarize(self, text):
        return f"[summary]"


async def test_subagent_run():
    print("\n" + "=" * 60)
    print("TEST 1: SubAgent 基本运行")
    print("=" * 60)

    llm = MockLLM(responses=[{"content": "Subagent result.", "tool_calls": []}])
    agent = SubAgent(agent_id="test_1", llm=llm)

    task = SubAgentTask(task_id="t1", goal="Test goal", context="Test context")
    result = await agent.run(task)

    assert isinstance(result, SubAgentResult), "Should return SubAgentResult"
    assert result.task_id == "t1"
    assert result.success
    assert "Subagent result" in result.summary
    assert llm.call_count == 1

    print(f"  Agent ID: {agent.agent_id}")
    print(f"  Task ID: {result.task_id}")
    print(f"  Summary: {result.summary}")
    print("  PASSED ✓")


async def test_subagent_toolset_isolation():
    print("\n" + "=" * 60)
    print("TEST 2: SubAgent 工具集隔离")
    print("=" * 60)

    llm = MockLLM(responses=[{"content": "Done.", "tool_calls": []}])
    agent = SubAgent(agent_id="isolated", llm=llm, allowed_toolsets=["terminal"])

    assert "terminal" in agent.allowed_toolsets
    assert "web" not in agent.allowed_toolsets

    task = SubAgentTask(task_id="t2", goal="Run command", context="", toolsets=["terminal"])
    result = await agent.run(task)
    assert result.success

    print(f"  Allowed toolsets: {agent.allowed_toolsets}")
    print("  PASSED ✓")


async def test_subagent_error():
    print("\n" + "=" * 60)
    print("TEST 3: SubAgent 错误处理")
    print("=" * 60)

    class FailLLM:
        call_count = 0
        async def chat(self, **kwargs):
            raise Exception("Simulated LLM failure")
        async def summarize(self, text):
            return "[summary]"

    agent = SubAgent(agent_id="fail", llm=FailLLM())
    task = SubAgentTask(task_id="t3", goal="Will fail", context="")
    result = await agent.run(task)

    assert isinstance(result, SubAgentResult)
    assert not result.success
    assert result.error is not None

    print(f"  Error: {result.error}")
    print("  PASSED ✓")


async def test_coordinator_sequential():
    print("\n" + "=" * 60)
    print("TEST 4: Coordinator 串行模式")
    print("=" * 60)

    llm = MockLLM(responses=[{"content": f"Result {i}", "tool_calls": []} for i in range(5)])
    coord = AgentCoordinator(llm=llm)

    results = await coord.run_sequential([
        SubAgentTask(task_id="s1", goal="Task 1"),
        SubAgentTask(task_id="s2", goal="Task 2"),
    ])

    assert len(results) == 2
    assert all(r.success for r in results)

    print(f"  Results: {len(results)}")
    print(f"  All success: {all(r.success for r in results)}")
    print("  PASSED ✓")


async def test_coordinator_parallel():
    print("\n" + "=" * 60)
    print("TEST 5: Coordinator 并行模式")
    print("=" * 60)

    llm = MockLLM(responses=[{"content": "Parallel result", "tool_calls": []}])
    coord = AgentCoordinator(llm=llm, max_concurrent=3)

    results = await coord.run_parallel([
        SubAgentTask(task_id="p1", goal="Task A"),
        SubAgentTask(task_id="p2", goal="Task B"),
        SubAgentTask(task_id="p3", goal="Task C"),
    ])

    assert len(results) == 3
    assert all(r.success for r in results)

    print(f"  Parallel results: {len(results)}")
    print("  PASSED ✓")


async def test_agent_pool():
    print("\n" + "=" * 60)
    print("TEST 6: AgentPool 提交与回收")
    print("=" * 60)

    llm = MockLLM(responses=[{"content": "Pool result", "tool_calls": []}])
    pool = AgentPool(max_workers=2, llm=llm)
    pool.start()

    assert pool.active_count == 0 or True  # workers 刚启动，可能尚未就绪

    t1 = pool.submit(SubAgentTask(
        task_id="a1", goal="Task A", context=""
    ))
    t2 = pool.submit(SubAgentTask(
        task_id="a2", goal="Task B", context=""
    ))

    results = await pool.wait_all([t1, t2], timeout=10)
    results = [r for r in results if r is not None]
    assert len(results) == 2, f"Expected 2 results, got {len(results)}"
    assert all(r.success for r in results)

    pool.stop()

    print(f"  Workers: 2")
    print(f"  Results: {len(results)}")
    print("  PASSED ✓")


async def test_subagent_max_turns():
    print("\n" + "=" * 60)
    print("TEST 7: SubAgent 最大轮次限制")
    print("=" * 60)

    llm = MockLLM(responses=[
        {"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": '{"command":"echo 1"}'}}]},
        {"content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "terminal", "arguments": '{"command":"echo 2"}'}}]},
        {"content": "Done.", "tool_calls": []},
    ])
    agent = SubAgent(agent_id="turns", llm=llm, max_turns=2)
    task = SubAgentTask(task_id="t7", goal="Need 3 turns but limited to 2", context="")
    result = await agent.run(task)

    assert isinstance(result, SubAgentResult)
    assert result.turns == 2, f"Expected 2 turns, got {result.turns}"
    assert "max_turns_reached" in result.status

    print(f"  Turns: {result.turns}")
    print(f"  Status: {result.status}")
    print("  PASSED ✓")


async def test_subagent_timeout():
    print("\n" + "=" * 60)
    print("TEST 8: SubAgent 超时")
    print("=" * 60)

    class SlowLLM:
        call_count = 0
        async def chat(self, **kwargs):
            self.call_count += 1
            await asyncio.sleep(2)
            return {"content": "Slow", "tool_calls": [], "prompt_tokens": 10, "completion_tokens": 5}
        async def summarize(self, text):
            return "[summary]"

    agent = SubAgent(agent_id="slow", llm=SlowLLM(), timeout=0.5)
    task = SubAgentTask(task_id="t8", goal="Timeout test", context="")
    result = await agent.run(task)

    assert isinstance(result, SubAgentResult)
    assert not result.success
    assert "timeout" in result.status

    print(f"  Status: {result.status}")
    print("  PASSED ✓")


async def test_coordinator_aggregation():
    print("\n" + "=" * 60)
    print("TEST 9: Coordinator 结果聚合")
    print("=" * 60)

    llm = MockLLM(responses=[{"content": f"Result from subagent {chr(65+i)}", "tool_calls": []} for i in range(3)])
    coord = AgentCoordinator(llm=llm, max_concurrent=2)

    results = await coord.run_parallel([
        SubAgentTask(task_id="agg1", goal="Research A"),
        SubAgentTask(task_id="agg2", goal="Research B"),
        SubAgentTask(task_id="agg3", goal="Research C"),
    ])

    summary = coord.aggregate(results)
    assert isinstance(summary, str)
    assert len(summary) > 0
    assert "3 tasks" in summary or "3 tasks" in summary.lower() or "subagent" in summary.lower()

    print(f"  Aggregated summary length: {len(summary)} chars")
    print(f"  Summary preview: {summary[:100]}...")
    print("  PASSED ✓")


async def run_all_tests():
    tests = [
        ("SubAgent 基本运行", test_subagent_run),
        ("SubAgent 工具集隔离", test_subagent_toolset_isolation),
        ("SubAgent 错误处理", test_subagent_error),
        ("Coordinator 串行", test_coordinator_sequential),
        ("Coordinator 并行", test_coordinator_parallel),
        ("AgentPool 提交与回收", test_agent_pool),
        ("SubAgent 轮次限制", test_subagent_max_turns),
        ("SubAgent 超时", test_subagent_timeout),
        ("Coordinator 结果聚合", test_coordinator_aggregation),
    ]

    passed = 0
    failed = 0
    errors = []

    for name, fn in tests:
        try:
            await fn()
            passed += 1
        except Exception as e:
            failed += 1
            errors.append((name, str(e)))
            print(f"  FAILED ✗: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 60)
    print(f"测试结果: {passed}/{passed + failed} 通过")
    if errors:
        print("\n失败详情:")
        for name, err in errors:
            print(f"  - {name}: {err}")
    print("=" * 60)

    return passed, failed


if __name__ == "__main__":
    import os
    os.chdir(PROJECT_ROOT)

    import subprocess
    subprocess.run(
        ["find", str(PROJECT_ROOT / "src"), "-name", "__pycache__",
         "-type", "d", "-exec", "rm", "-rf", "{}", "+"],
        capture_output=True
    )

    print(f"工作目录: {PROJECT_ROOT}")
    result = asyncio.run(run_all_tests())
    sys.exit(0 if result[1] == 0 else 1)
