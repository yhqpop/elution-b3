"""AgentLoop + Planner 集成测试。

验证 AgentLoop 能正确调用 Planner 进行自主规划 + 执行。
"""

import asyncio
import json
import sys
from typing import Any, Dict, List, Optional

import pytest
from unittest.mock import MagicMock, AsyncMock

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.core.agent_loop import AgentLoop
from src.planner.models import TaskStatus


class MockLLM:
    """模拟 LLM 客户端。"""

    def __init__(self):
        self.chat_count = 0
        self.chat_calls: List[Dict] = []
        self.planner_responses = [
            # 分解响应
            json.dumps([
                {"title": "Create User model", "description": "Create src/models/user.py", "parents": []},
                {"title": "Add password hashing", "description": "Add bcrypt to User", "parents": ["task_0"]},
                {"title": "Create login endpoint", "description": "Add POST /login", "parents": ["task_1"]},
            ]),
            # 任务执行响应
            "User model created with email, password_hash fields",
            "Password hashing implemented with bcrypt",
            "Login endpoint created at POST /login",
        ]
        self._idx = 0

    async def chat(
        self,
        system: str = "",
        messages: Optional[List[Dict]] = None,
        tools: Optional[List] = None,
    ) -> Dict[str, Any]:
        self.chat_count += 1
        self.chat_calls.append({
            "system": system,
            "messages": messages,
            "tools": tools,
        })

        idx = min(self._idx, len(self.planner_responses) - 1)
        self._idx += 1
        return {
            "content": self.planner_responses[idx],
            "prompt_tokens": 50,
        }

    async def summarize(self, text: str) -> str:
        return f"Summary: {text[:30]}..."

    def reset(self):
        self.chat_count = 0
        self.chat_calls = []
        self._idx = 0


def make_agent(config: Optional[Dict] = None) -> tuple:
    """创建带 MockLLM 的 AgentLoop。"""
    llm = MockLLM()
    agent = AgentLoop(llm, config=config or {})
    return agent, llm


class TestAgentPlannerIntegration:
    def test_planner_initialized(self):
        """AgentLoop 正确初始化 Planner"""
        agent, _ = make_agent()
        assert agent.planner is not None
        assert agent.planning_enabled is True

    def test_planner_disabled(self):
        """Planner 可禁用"""
        agent, _ = make_agent(config={"planner": {"enabled": False}})
        assert agent.planning_enabled is False

    def test_planner_config(self):
        """Planner 配置传递"""
        agent, _ = make_agent(config={"planner": {
            "max_tasks": 10,
            "max_concurrent": 5,
            "fail_fast": True,
        }})
        assert agent.planner.max_tasks == 10
        assert agent.planner.max_concurrent == 5
        assert agent.planner.fail_fast is True

    def test_plan_and_run(self):
        """自主规划 + 执行完整流程"""
        agent, llm = make_agent()
        result = asyncio.run(
            agent.plan_and_run(
                "Build auth system",
                context="Use Python, FastAPI",
            )
        )

        assert result["status"] == "completed"
        assert result["goal"] == "Build auth system"
        assert result["completed_count"] == 3

    def test_plan_and_run_disabled(self):
        """禁用规划模式返回正确状态"""
        agent, _ = make_agent(config={"planner": {"enabled": False}})
        result = asyncio.run(agent.plan_and_run("Test goal"))

        assert result["status"] == "disabled"

    def test_stats_includes_planning(self):
        """get_stats 包含规划状态"""
        agent, _ = make_agent()
        stats = agent.get_stats()

        assert "planning_enabled" in stats
        assert stats["planning_enabled"] is True

    def test_result_written_to_history(self):
        """规划结果写入对话历史"""
        agent, llm = make_agent()
        asyncio.run(agent.plan_and_run("Build API", context="FastAPI"))

        # 应该有一条 assistant 消息 (摘要)
        assistant_msgs = [
            m for m in agent.conversation_history
            if m["role"] == "assistant"
        ]
        assert len(assistant_msgs) >= 1
        assert "Summary" in assistant_msgs[-1]["content"] or "completed" in assistant_msgs[-1]["content"].lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
