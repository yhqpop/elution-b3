"""Clarify + AgentLoop 端到端集成测试。

验证完整链路:
  AgentLoop -> MockLLM -> ToolRegistry -> ClarifyTool -> ClarifyEngine

测试场景:
  1. 多选题 ask
  2. 开放题 ask
  3. respond 回答
  4. 多次 clarify 轮次
  5. 超时处理
  6. 取消 clarify
  7. list pending
  8. status 查询
  9. 错误处理
"""

import asyncio
import sys
import os
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)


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


def _tool_call(tool_name, args_dict):
    return {
        "id": f"call_{tool_name}",
        "type": "function",
        "function": {
            "name": tool_name,
            "arguments": json.dumps(args_dict),
        },
    }


def _make_loop(clarify_tool, responses):
    from src.core.agent_loop import AgentLoop
    from src.tools.registry import ToolRegistry

    llm = MockLLM(responses=responses)
    loop = AgentLoop(
        llm_client=llm,
        config={"max_turns": 20, "context_length": 131_072, "compression_enabled": False},
    )
    loop.tools = ToolRegistry(auto_load=False)
    loop.tools.register(
        name="clarify",
        toolset="interaction",
        schema={
            "name": "clarify",
            "description": "向用户提问",
            "parameters": {"type": "object", "properties": {
                "action": {"type": "string"},
                "question": {"type": "string"},
                "choices": {"type": "array"},
                "request_id": {"type": "string"},
                "answer": {"type": "string"},
                "choice_index": {"type": "integer"},
                "timeout": {"type": "integer"},
            }},
        },
        handler=clarify_tool.execute,
    )
    return loop, llm


async def test_clarify_e2e_ask_multiple_choice():
    """AgentLoop 发起多选题 clarify。"""
    from src.core.clarify import ClarifyEngine
    from src.core.clarify_tool import ClarifyTool

    engine = ClarifyEngine()
    tool = ClarifyTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "ask", "question": "选择部署目标", "choices": ["staging", "prod"]})]},
        {"content": "Asked user to choose.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    result = await loop.run("Which deployment target?")

    assert llm.call_count == 2
    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "pending"
    assert tool_result.get("mode") == "multiple_choice"
    assert "request_id" in tool_result


async def test_clarify_e2e_ask_open_ended():
    """AgentLoop 发起开放题 clarify。"""
    from src.core.clarify import ClarifyEngine
    from src.core.clarify_tool import ClarifyTool

    engine = ClarifyEngine()
    tool = ClarifyTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "ask", "question": "请描述你的需求"})]},
        {"content": "Asked open-ended question.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Describe your requirements")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "pending"
    assert tool_result.get("mode") == "open_ended"


async def test_clarify_e2e_ask_with_timeout():
    """AgentLoop 发起带超时的 clarify。"""
    from src.core.clarify import ClarifyEngine
    from src.core.clarify_tool import ClarifyTool

    engine = ClarifyEngine()
    tool = ClarifyTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "ask", "question": "Quick choice", "choices": ["A", "B"], "timeout": 60})]},
        {"content": "OK.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Quick choice with 60s timeout")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "pending"


async def test_clarify_e2e_respond_answer():
    """AgentLoop 提交 clarify 回答。"""
    from src.core.clarify import ClarifyEngine
    from src.core.clarify_tool import ClarifyTool

    engine = ClarifyEngine()
    tool = ClarifyTool(engine)

    # 先 ask
    ask_result = tool.execute({"action": "ask", "question": "Which?", "choices": ["X", "Y"]})
    request_id = ask_result["request_id"]

    responses = [
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "respond", "request_id": request_id, "answer": "X", "choice_index": 0})]},
        {"content": "Answer submitted.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run(f"Respond to clarify {request_id}")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "answered"
    assert tool_result.get("answer") == "X"


async def test_clarify_e2e_respond_open_ended():
    """AgentLoop 提交开放题回答。"""
    from src.core.clarify import ClarifyEngine
    from src.core.clarify_tool import ClarifyTool

    engine = ClarifyEngine()
    tool = ClarifyTool(engine)

    ask_result = tool.execute({"action": "ask", "question": "What do you need?"})
    request_id = ask_result["request_id"]

    responses = [
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "respond", "request_id": request_id, "answer": "I need a database"})]},
        {"content": "OK.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run(f"Respond with answer")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "answered"
    assert "database" in tool_result.get("answer", "")


async def test_clarify_e2e_multiple_rounds():
    """AgentLoop 多轮 clarify。"""
    from src.core.clarify import ClarifyEngine
    from src.core.clarify_tool import ClarifyTool

    engine = ClarifyEngine()
    tool = ClarifyTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "ask", "question": "Round 1", "choices": ["A", "B"]})]},
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "ask", "question": "Round 2", "choices": ["C", "D"]})]},
        {"content": "Two questions asked.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Multiple clarifies")

    assert llm.call_count == 3
    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    assert len(tool_msgs) == 2
    for msg in tool_msgs:
        result = json.loads(msg["content"])
        assert result.get("status") == "pending"


async def test_clarify_e2e_cancel_request():
    """AgentLoop 取消 clarify 请求。"""
    from src.core.clarify import ClarifyEngine
    from src.core.clarify_tool import ClarifyTool

    engine = ClarifyEngine()
    tool = ClarifyTool(engine)

    ask_result = tool.execute({"action": "ask", "question": "Cancel me", "choices": ["X", "Y"]})
    request_id = ask_result["request_id"]

    responses = [
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "cancel", "request_id": request_id})]},
        {"content": "Cancelled.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run(f"Cancel clarify {request_id}")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "cancelled"


async def test_clarify_e2e_list_pending():
    """AgentLoop 列出待处理 clarify 请求。"""
    from src.core.clarify import ClarifyEngine
    from src.core.clarify_tool import ClarifyTool

    engine = ClarifyEngine()
    tool = ClarifyTool(engine)

    # 先创建 pending 请求
    tool.execute({"action": "ask", "question": "Pending 1"})
    tool.execute({"action": "ask", "question": "Pending 2"})

    responses = [
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "list"})]},
        {"content": "Listed pending requests.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("List pending clarifies")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert "pending" in tool_result
    assert len(tool_result["pending"]) >= 2


async def test_clarify_e2e_status_query():
    """AgentLoop 查询 clarify 请求状态。"""
    from src.core.clarify import ClarifyEngine
    from src.core.clarify_tool import ClarifyTool

    engine = ClarifyEngine()
    tool = ClarifyTool(engine)

    ask_result = tool.execute({"action": "ask", "question": "Status check", "choices": ["A", "B"]})
    request_id = ask_result["request_id"]

    responses = [
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "status", "request_id": request_id})]},
        {"content": "Got status.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run(f"Check status of {request_id}")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "pending"


async def test_clarify_e2e_wait_answered():
    """AgentLoop wait 已回答的请求。"""
    from src.core.clarify import ClarifyEngine
    from src.core.clarify_tool import ClarifyTool

    engine = ClarifyEngine()
    tool = ClarifyTool(engine)

    ask_result = tool.execute({"action": "ask", "question": "Wait test", "choices": ["Yes", "No"]})
    request_id = ask_result["request_id"]
    engine.respond(request_id, "Yes", 0)

    responses = [
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "wait", "request_id": request_id})]},
        {"content": "Got answer.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run(f"Wait for answer to {request_id}")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "answered"
    assert tool_result.get("answer") == "Yes"


async def test_clarify_e2e_error_missing_question():
    """AgentLoop clarify ask 无 question — 错误。"""
    from src.core.clarify import ClarifyEngine
    from src.core.clarify_tool import ClarifyTool

    engine = ClarifyEngine()
    tool = ClarifyTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "ask"})]},
        {"content": "Error.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Ask without question")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "error"


async def test_clarify_e2e_error_missing_action():
    """AgentLoop clarify 无 action — 错误。"""
    from src.core.clarify import ClarifyEngine
    from src.core.clarify_tool import ClarifyTool

    engine = ClarifyEngine()
    tool = ClarifyTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("clarify", {})]},
        {"content": "Error.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Clarify without action")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "error"


async def test_clarify_e2e_error_unknown_action():
    """AgentLoop clarify 未知 action — 错误。"""
    from src.core.clarify import ClarifyEngine
    from src.core.clarify_tool import ClarifyTool

    engine = ClarifyEngine()
    tool = ClarifyTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "fly"})]},
        {"content": "Error.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Clarify with invalid action")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "error"


async def test_clarify_e2e_error_respond_no_request_id():
    """AgentLoop clarify respond 无 request_id — 错误。"""
    from src.core.clarify import ClarifyEngine
    from src.core.clarify_tool import ClarifyTool

    engine = ClarifyEngine()
    tool = ClarifyTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "respond", "answer": "yes"})]},
        {"content": "Error.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Respond without request_id")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "error"


async def test_clarify_e2e_full_workflow():
    """完整工作流: ask → respond → wait。"""
    from src.core.clarify import ClarifyEngine
    from src.core.clarify_tool import ClarifyTool

    engine = ClarifyEngine()
    tool = ClarifyTool(engine)

    ask_result = tool.execute({"action": "ask", "question": "Deploy?", "choices": ["yes", "no"]})
    request_id = ask_result["request_id"]

    responses = [
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "respond", "request_id": request_id, "answer": "yes", "choice_index": 0})]},
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "wait", "request_id": request_id})]},
        {"content": "Workflow complete.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run(f"Full clarify workflow for {request_id}")

    assert llm.call_count == 3
    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    assert len(tool_msgs) == 2
    wait_result = json.loads(tool_msgs[1]["content"])
    assert wait_result.get("status") == "answered"


async def test_clarify_e2e_wait_not_found():
    """AgentLoop wait 不存在的 request_id。"""
    from src.core.clarify import ClarifyEngine
    from src.core.clarify_tool import ClarifyTool

    engine = ClarifyEngine()
    tool = ClarifyTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "wait", "request_id": "nonexistent_id"})]},
        {"content": "Not found.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Wait for nonexistent request")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "not_found"


async def test_clarify_e2e_cancel_then_status():
    """AgentLoop 取消后查询状态。"""
    from src.core.clarify import ClarifyEngine
    from src.core.clarify_tool import ClarifyTool

    engine = ClarifyEngine()
    tool = ClarifyTool(engine)

    ask_result = tool.execute({"action": "ask", "question": "To cancel", "choices": ["A", "B"]})
    request_id = ask_result["request_id"]

    responses = [
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "cancel", "request_id": request_id})]},
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "status", "request_id": request_id})]},
        {"content": "Cancelled and checked.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run(f"Cancel then check status")

    assert llm.call_count == 3
    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    assert len(tool_msgs) == 2
    cancel_result = json.loads(tool_msgs[0]["content"])
    status_result = json.loads(tool_msgs[1]["content"])
    assert cancel_result.get("status") == "cancelled"
    assert status_result.get("status") == "cancelled"


async def test_clarify_e2e_respond_no_answer():
    """AgentLoop respond 无 answer — 错误。"""
    from src.core.clarify import ClarifyEngine
    from src.core.clarify_tool import ClarifyTool

    engine = ClarifyEngine()
    tool = ClarifyTool(engine)

    ask_result = tool.execute({"action": "ask", "question": "Test"})
    request_id = ask_result["request_id"]

    responses = [
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "respond", "request_id": request_id})]},
        {"content": "Error.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Respond without answer")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "error"


async def test_clarify_e2e_custom_choice_index():
    """AgentLoop respond 自定义 choice_index。"""
    from src.core.clarify import ClarifyEngine
    from src.core.clarify_tool import ClarifyTool

    engine = ClarifyEngine()
    tool = ClarifyTool(engine)

    ask_result = tool.execute({"action": "ask", "question": "Pick one", "choices": ["A", "B", "C"]})
    request_id = ask_result["request_id"]

    responses = [
        {"content": "", "tool_calls": [_tool_call("clarify", {"action": "respond", "request_id": request_id, "answer": "C", "choice_index": 2})]},
        {"content": "OK.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, responses)

    await loop.run("Respond with choice C")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("choice_index") == 2


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v", "--tb=short"]))
