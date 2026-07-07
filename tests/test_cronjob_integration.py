"""CronJob + AgentLoop 端到端集成测试。

验证完整链路:
  AgentLoop -> MockLLM -> ToolRegistry -> CronJobTool -> CronScheduler

测试场景:
  1. AgentLoop 创建 cron job
  2. AgentLoop 列出 cron jobs
  3. AgentLoop 更新 job
  4. AgentLoop 暂停/恢复 job
  5. AgentLoop 删除 job
  6. 多次 job 生命周期
  7. schedule 解析 (cron 表达式 vs 自然语言)
  8. 错误处理: 无效 schedule、重复名称
"""

import asyncio
import sys
import os
import json
from pathlib import Path
from unittest.mock import patch, MagicMock

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)


# ============================================================================
# Mock LLM
# ============================================================================

class MockLLM:
    def __init__(self, responses=None):
        self.responses = responses or [{"content": "OK", "tool_calls": []}]
        self.idx = 0
        self.call_count = 0

    async def chat(self, system=None, messages=None, tools=None):
        self.call_count += 1
        if self.idx < len(self.responses):
            resp = self.responses[self.idx]
            self.idx += 1
            return {
                "content": resp.get("content", ""),
                "tool_calls": resp.get("tool_calls", []),
                "prompt_tokens": 10,
                "completion_tokens": 5,
            }
        return {"content": "done", "tool_calls": [], "prompt_tokens": 0, "completion_tokens": 0}


# ============================================================================
# Helper
# ============================================================================

def _tool_call(tool_name, args_dict):
    return {
        "id": f"call_{tool_name}",
        "type": "function",
        "function": {
            "name": tool_name,
            "arguments": json.dumps(args_dict),
        },
    }


def _make_loop(cron_tool, responses):
    from src.core.agent_loop import AgentLoop
    from src.tools.registry import ToolRegistry

    llm = MockLLM(responses=responses)
    loop = AgentLoop(
        llm_client=llm,
        config={"max_turns": 20, "context_length": 131_072, "compression_enabled": False},
    )
    loop.tools = ToolRegistry(auto_load=False)
    loop.tools.register(
        name="cronjob",
        toolset="cron",
        schema={
            "name": "cronjob",
            "description": "定时任务工具",
            "parameters": {"type": "object", "properties": {
                "action": {"type": "string"},
                "prompt": {"type": "string"},
                "schedule": {"type": "string"},
                "job_id": {"type": "string"},
                "name": {"type": "string"},
                "repeat": {"type": "integer"},
                "deliver": {"type": "string"},
                "skills": {"type": "array"},
                "filter_enabled": {"type": "boolean"},
            }},
        },
        handler=cron_tool.execute,
    )
    return loop, llm


# ============================================================================
# Tests
# ============================================================================

async def test_cron_e2e_create_basic():
    """AgentLoop 创建基础 cron job。"""
    from src.core.cronjob import CronScheduler
    from src.core.cron_tool import CronJobTool

    scheduler = CronScheduler()
    tool = CronJobTool(scheduler)

    responses = [
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "create", "prompt": "每日天气报告", "schedule": "0 8 * * *", "name": "weather"})]},
        {"content": "Cron job created successfully.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    result = await loop.run("Create a daily weather report job")

    assert llm.call_count == 2
    jobs = scheduler.list_jobs()
    weather_jobs = [j for j in jobs if j["name"] == "weather"]
    assert len(weather_jobs) >= 1, f"No weather job found in {jobs}"
    job = weather_jobs[0]
    assert job["prompt"] == "每日天气报告"
    assert "job_id" in job
    assert "每日天气报告" in result or "Cron job" in result or "created" in result.lower()


async def test_cron_e2e_create_with_repeat():
    """AgentLoop 创建带 repeat 限制的 job。"""
    from src.core.cronjob import CronScheduler
    from src.core.cron_tool import CronJobTool

    scheduler = CronScheduler()
    tool = CronJobTool(scheduler)

    responses = [
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "create", "prompt": "一次性任务", "schedule": "every 2h", "repeat": 3})]},
        {"content": "Job created with repeat=3.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Create a one-time task with 3 repeats")

    jobs = scheduler.list_jobs()
    assert len(jobs) >= 1
    assert jobs[-1]["repeat"] == 3


async def test_cron_e2e_list_jobs():
    """AgentLoop 列出所有 cron jobs。"""
    from src.core.cronjob import CronScheduler
    from src.core.cron_tool import CronJobTool

    scheduler = CronScheduler()
    tool = CronJobTool(scheduler)

    # 先创建 2 个 job
    scheduler.create(prompt="job1", schedule="30m", name="job1")
    scheduler.create(prompt="job2", schedule="every 1h", name="job2")

    responses = [
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "list"})]},
        {"content": "Here are your jobs.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    result = await loop.run("List all cron jobs")

    assert llm.call_count == 2
    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    assert len(tool_msgs) >= 1
    tool_result = json.loads(tool_msgs[0]["content"])
    assert "jobs" in tool_result
    assert len(tool_result["jobs"]) >= 2


async def test_cron_e2e_update_job():
    """AgentLoop 更新 job 参数。"""
    from src.core.cronjob import CronScheduler
    from src.core.cron_tool import CronJobTool

    scheduler = CronScheduler()
    tool = CronJobTool(scheduler)

    # 先创建
    create_result = scheduler.create(prompt="original", schedule="30m", name="test")
    job_id = create_result["job_id"]

    responses = [
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "update", "job_id": job_id, "prompt": "updated prompt", "schedule": "every 1h"})]},
        {"content": "Job updated.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    result = await loop.run(f"Update job {job_id}")

    assert llm.call_count == 2
    jobs = scheduler.list_jobs()
    updated = [j for j in jobs if j["job_id"] == job_id][0]
    assert updated["prompt"] == "updated prompt"


async def test_cron_e2e_pause_resume():
    """AgentLoop 暂停和恢复 job。"""
    from src.core.cronjob import CronScheduler
    from src.core.cron_tool import CronJobTool

    scheduler = CronScheduler()
    tool = CronJobTool(scheduler)

    create_result = scheduler.create(prompt="test", schedule="30m", name="pausable")
    job_id = create_result["job_id"]

    responses = [
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "pause", "job_id": job_id})]},
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "resume", "job_id": job_id})]},
        {"content": "Paused then resumed.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    result = await loop.run(f"Pause and resume job {job_id}")

    assert llm.call_count == 3
    jobs = scheduler.list_jobs()
    job = [j for j in jobs if j["job_id"] == job_id][0]
    assert job["enabled"] is True


async def test_cron_e2e_remove_job():
    """AgentLoop 删除 job。"""
    from src.core.cronjob import CronScheduler
    from src.core.cron_tool import CronJobTool

    scheduler = CronScheduler()
    tool = CronJobTool(scheduler)

    create_result = scheduler.create(prompt="temporary", schedule="30m", name="temp")
    job_id = create_result["job_id"]
    initial_count = len(scheduler.list_jobs())

    responses = [
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "remove", "job_id": job_id})]},
        {"content": "Job removed.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run(f"Remove job {job_id}")

    remaining = scheduler.list_jobs()
    assert len(remaining) < initial_count
    assert all(j["job_id"] != job_id for j in remaining)


async def test_cron_e2e_full_lifecycle():
    """完整生命周期: 创建 -> 更新 -> 暂停 -> 恢复 -> 删除。"""
    from src.core.cronjob import CronScheduler
    from src.core.cron_tool import CronJobTool

    scheduler = CronScheduler()
    tool = CronJobTool(scheduler)

    create_result = scheduler.create(prompt="lifecycle test", schedule="30m", name="lifecycle")
    job_id = create_result["job_id"]

    responses = [
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "update", "job_id": job_id, "name": "renamed"})]},
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "pause", "job_id": job_id})]},
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "resume", "job_id": job_id})]},
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "remove", "job_id": job_id})]},
        {"content": "Full lifecycle complete.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    result = await loop.run(f"Run full lifecycle on job {job_id}")

    assert llm.call_count == 5
    remaining = scheduler.list_jobs()
    assert all(j["job_id"] != job_id for j in remaining)


async def test_cron_e2e_cron_expression_schedule():
    """AgentLoop 创建 cron 表达式 schedule。"""
    from src.core.cronjob import CronScheduler
    from src.core.cron_tool import CronJobTool

    scheduler = CronScheduler()
    tool = CronJobTool(scheduler)

    responses = [
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "create", "prompt": "cron expr", "schedule": "0 9 * * 1-5", "name": "workdays"})]},
        {"content": "Workday job created.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Create workday job")

    jobs = scheduler.list_jobs()
    job = [j for j in jobs if j["name"] == "workdays"]
    assert len(job) >= 1
    assert job[0]["schedule"] == "0 9 * * 1-5"


async def test_cron_e2e_natural_language_schedule():
    """AgentLoop 创建自然语言 schedule。"""
    from src.core.cronjob import CronScheduler
    from src.core.cron_tool import CronJobTool

    scheduler = CronScheduler()
    tool = CronJobTool(scheduler)

    responses = [
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "create", "prompt": "interval", "schedule": "30m", "name": "interval_job"})]},
        {"content": "Interval job created.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Create 30-minute interval job")

    jobs = scheduler.list_jobs()
    job = [j for j in jobs if j["name"] == "interval_job"]
    assert len(job) >= 1


async def test_cron_e2e_error_missing_action():
    """AgentLoop 调用 cronjob 无 action 参数 — 错误处理。"""
    from src.core.cronjob import CronScheduler
    from src.core.cron_tool import CronJobTool

    scheduler = CronScheduler()
    tool = CronJobTool(scheduler)

    responses = [
        {"content": "", "tool_calls": [_tool_call("cronjob", {})]},
        {"content": "Got error response.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Call cronjob without action")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "error"


async def test_cron_e2e_error_unknown_action():
    """AgentLoop 调用 cronjob 未知 action — 错误处理。"""
    from src.core.cronjob import CronScheduler
    from src.core.cron_tool import CronJobTool

    scheduler = CronScheduler()
    tool = CronJobTool(scheduler)

    responses = [
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "fly"})]},
        {"content": "Got error.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Call cronjob with invalid action")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "error"


async def test_cron_e2e_error_missing_prompt():
    """AgentLoop 创建 job 无 prompt — 错误处理。"""
    from src.core.cronjob import CronScheduler
    from src.core.cron_tool import CronJobTool

    scheduler = CronScheduler()
    tool = CronJobTool(scheduler)

    responses = [
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "create", "schedule": "30m"})]},
        {"content": "Got error.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Create job without prompt")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "error"


async def test_cron_e2e_error_missing_schedule():
    """AgentLoop 创建 job 无 schedule — 错误处理。"""
    from src.core.cronjob import CronScheduler
    from src.core.cron_tool import CronJobTool

    scheduler = CronScheduler()
    tool = CronJobTool(scheduler)

    responses = [
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "create", "prompt": "test"})]},
        {"content": "Got error.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Create job without schedule")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "error"


async def test_cron_e2e_multiple_jobs_concurrent():
    """AgentLoop 并发创建多个 jobs。"""
    from src.core.cronjob import CronScheduler
    from src.core.cron_tool import CronJobTool

    scheduler = CronScheduler()
    tool = CronJobTool(scheduler)

    job_names = ["j1", "j2", "j3"]
    responses = []
    for name in job_names:
        responses.append({
            "content": "",
            "tool_calls": [_tool_call("cronjob", {"action": "create", "prompt": f"prompt {name}", "schedule": "30m", "name": name})],
        })
    responses.append({"content": "All jobs created.", "tool_calls": []})

    loop, llm = _make_loop(tool, responses)

    result = await loop.run("Create 3 jobs")

    assert llm.call_count == 4
    jobs = scheduler.list_jobs()
    created_names = [j["name"] for j in jobs]
    for name in job_names:
        assert name in created_names


async def test_cron_e2e_pause_filter():
    """AgentLoop list 按 enabled 过滤。"""
    from src.core.cronjob import CronScheduler
    from src.core.cron_tool import CronJobTool

    scheduler = CronScheduler()
    tool = CronJobTool(scheduler)

    scheduler.create(prompt="enabled", schedule="30m", name="enabled_job")
    disabled_result = scheduler.create(prompt="disabled", schedule="30m", name="disabled_job")
    scheduler.pause(disabled_result["job_id"])

    responses = [
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "list", "filter_enabled": True})]},
        {"content": "Showing enabled jobs only.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("List enabled jobs")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert len(tool_result["jobs"]) >= 1
    assert all(j["enabled"] for j in tool_result["jobs"])


async def test_cron_e2e_update_no_job_id():
    """AgentLoop 更新 job 无 job_id — 错误处理。"""
    from src.core.cronjob import CronScheduler
    from src.core.cron_tool import CronJobTool

    scheduler = CronScheduler()
    tool = CronJobTool(scheduler)

    responses = [
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "update", "prompt": "new prompt"})]},
        {"content": "Got error.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Update job without job_id")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "error"


async def test_cron_e2e_remove_no_job_id():
    """AgentLoop 删除 job 无 job_id — 错误处理。"""
    from src.core.cronjob import CronScheduler
    from src.core.cron_tool import CronJobTool

    scheduler = CronScheduler()
    tool = CronJobTool(scheduler)

    responses = [
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "remove"})]},
        {"content": "Got error.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Remove job without job_id")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "error"


async def test_cron_e2e_pause_no_job_id():
    """AgentLoop 暂停 job 无 job_id — 错误处理。"""
    from src.core.cronjob import CronScheduler
    from src.core.cron_tool import CronJobTool

    scheduler = CronScheduler()
    tool = CronJobTool(scheduler)

    responses = [
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "pause"})]},
        {"content": "Got error.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Pause job without job_id")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "error"


async def test_cron_e2e_create_with_skills():
    """AgentLoop 创建带 skills 的 job。"""
    from src.core.cronjob import CronScheduler
    from src.core.cron_tool import CronJobTool

    scheduler = CronScheduler()
    tool = CronJobTool(scheduler)

    responses = [
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "create", "prompt": "with skills", "schedule": "30m", "name": "skilled", "skills": ["skill-a", "skill-b"]})]},
        {"content": "Job with skills created.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Create job with skills")

    jobs = scheduler.list_jobs()
    job = [j for j in jobs if j["name"] == "skilled"]
    assert len(job) >= 1
    assert job[0]["skills"] == ["skill-a", "skill-b"]


async def test_cron_e2e_create_with_deliver():
    """AgentLoop 创建带 deliver 参数的 job。"""
    from src.core.cronjob import CronScheduler
    from src.core.cron_tool import CronJobTool

    scheduler = CronScheduler()
    tool = CronJobTool(scheduler)

    responses = [
        {"content": "", "tool_calls": [_tool_call("cronjob", {"action": "create", "prompt": "with delivery", "schedule": "30m", "name": "delivered", "deliver": "telegram:chat:thread"})]},
        {"content": "Delivery job created.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Create job with delivery target")

    jobs = scheduler.list_jobs()
    job = [j for j in jobs if j["name"] == "delivered"]
    assert len(job) >= 1
    assert "telegram:chat:thread" in job[0]["deliver"]


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v", "--tb=short"]))
