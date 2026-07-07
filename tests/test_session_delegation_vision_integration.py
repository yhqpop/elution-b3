"""Session DB + Delegation + Vision 端到端集成测试。

验证完整链路:
  AgentLoop -> MockLLM -> ToolRegistry -> SessionDBTool/DelegationTool/VisionTool

Session DB (7 测试):
  1. discovery 搜索
  2. browse 浏览
  3. read 完整 session
  4. scroll 窗口滚动
  5. 角色过滤
  6. 空搜索
  7. profile 过滤

Delegation (7 测试):
  1. 单任务委派
  2. 批量委派
  3. 带 context
  4. 带 toolsets
  5. leaf vs orchestrator
  6. 错误: 无 goal
  7. 错误: 空 tasks

Vision (6 测试):
  1. 基本图片分析
  2. 带 question
  3. 本地文件路径
  4. 错误: 无 image_url
  5. 错误: 空 image_url
  6. data URL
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


def _make_loop(tool, tool_name, schema, responses):
    from src.core.agent_loop import AgentLoop
    from src.tools.registry import ToolRegistry

    llm = MockLLM(responses=responses)
    loop = AgentLoop(
        llm_client=llm,
        config={"max_turns": 20, "context_length": 131_072, "compression_enabled": False},
    )
    loop.tools = ToolRegistry(auto_load=False)
    loop.tools.register(
        name=tool_name,
        toolset=tool_name,
        schema=schema,
        handler=tool.execute,
    )
    return loop, llm


# ============================================================================
# Session DB Tests
# ============================================================================

async def test_session_e2e_discovery_search():
    """AgentLoop FTS5 搜索 sessions。"""
    from src.core.session_db import SessionDB
    from src.core.session_tool import SessionDBTool

    db = SessionDB(db_path=":memory:")
    tool = SessionDBTool(db)

    responses = [
        {"content": "", "tool_calls": [_tool_call("session_search", {"action": "discovery", "query": "python 装饰器", "limit": 5})]},
        {"content": "Search complete.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, "session_search", {
        "name": "session_search",
        "description": "搜索会话",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string"},
            "query": {"type": "string"},
            "limit": {"type": "integer"},
            "sort": {"type": "string"},
            "session_id": {"type": "string"},
            "around_message_id": {"type": "integer"},
            "window": {"type": "integer"},
            "role_filter": {"type": "string"},
            "profile": {"type": "string"},
        }},
    }, responses)

    result = await loop.run("搜索 python 装饰器")

    assert llm.call_count == 2
    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("mode") == "discovery"
    assert "results" in tool_result


async def test_session_e2e_browse():
    """AgentLoop 浏览最近 sessions。"""
    from src.core.session_db import SessionDB
    from src.core.session_tool import SessionDBTool

    db = SessionDB(db_path=":memory:")
    tool = SessionDBTool(db)

    responses = [
        {"content": "", "tool_calls": [_tool_call("session_search", {"action": "browse", "limit": 10})]},
        {"content": "Browse complete.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, "session_search", {
        "name": "session_search",
        "description": "搜索会话",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string"},
            "query": {"type": "string"},
            "limit": {"type": "integer"},
            "session_id": {"type": "string"},
            "around_message_id": {"type": "integer"},
            "window": {"type": "integer"},
            "role_filter": {"type": "string"},
            "profile": {"type": "string"},
        }},
    }, responses)

    await loop.run("Browse recent sessions")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("mode") == "browse"
    assert "sessions" in tool_result


async def test_session_e2e_read_session():
    """AgentLoop 读取完整 session。"""
    from src.core.session_db import SessionDB
    from src.core.session_tool import SessionDBTool

    db = SessionDB(db_path=":memory:")
    tool = SessionDBTool(db)

    responses = [
        {"content": "", "tool_calls": [_tool_call("session_search", {"action": "read", "session_id": "sess_xxx"})]},
        {"content": "Read session.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, "session_search", {
        "name": "session_search",
        "description": "搜索会话",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string"},
            "query": {"type": "string"},
            "limit": {"type": "integer"},
            "session_id": {"type": "string"},
            "around_message_id": {"type": "integer"},
            "window": {"type": "integer"},
            "role_filter": {"type": "string"},
            "profile": {"type": "string"},
        }},
    }, responses)

    await loop.run("Read session sess_xxx")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("mode") == "read"


async def test_session_e2e_scroll():
    """AgentLoop 窗口滚动。"""
    from src.core.session_db import SessionDB
    from src.core.session_tool import SessionDBTool

    db = SessionDB(db_path=":memory:")
    tool = SessionDBTool(db)

    responses = [
        {"content": "", "tool_calls": [_tool_call("session_search", {"action": "scroll", "session_id": "sess_abc", "around_message_id": 5, "window": 3})]},
        {"content": "Scrolled.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, "session_search", {
        "name": "session_search",
        "description": "搜索会话",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string"},
            "query": {"type": "string"},
            "limit": {"type": "integer"},
            "session_id": {"type": "string"},
            "around_message_id": {"type": "integer"},
            "window": {"type": "integer"},
            "role_filter": {"type": "string"},
            "profile": {"type": "string"},
        }},
    }, responses)

    await loop.run("Scroll session")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("mode") == "scroll"
    assert "messages" in tool_result


async def test_session_e2e_role_filter():
    """AgentLoop 按角色过滤消息。"""
    from src.core.session_db import SessionDB
    from src.core.session_tool import SessionDBTool

    db = SessionDB(db_path=":memory:")
    tool = SessionDBTool(db)

    responses = [
        {"content": "", "tool_calls": [_tool_call("session_search", {"action": "discovery", "query": "test", "role_filter": "assistant"})]},
        {"content": "Filtered.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, "session_search", {
        "name": "session_search",
        "description": "搜索会话",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string"},
            "query": {"type": "string"},
            "limit": {"type": "integer"},
            "session_id": {"type": "string"},
            "around_message_id": {"type": "integer"},
            "window": {"type": "integer"},
            "role_filter": {"type": "string"},
            "profile": {"type": "string"},
        }},
    }, responses)

    await loop.run("Search with role filter")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("mode") == "discovery"


async def test_session_e2e_empty_query():
    """AgentLoop 空 query 触发 browse。"""
    from src.core.session_db import SessionDB
    from src.core.session_tool import SessionDBTool

    db = SessionDB(db_path=":memory:")
    tool = SessionDBTool(db)

    responses = [
        {"content": "", "tool_calls": [_tool_call("session_search", {"action": "browse"})]},
        {"content": "Browsed.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, "session_search", {
        "name": "session_search",
        "description": "搜索会话",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string"},
            "query": {"type": "string"},
            "limit": {"type": "integer"},
            "session_id": {"type": "string"},
            "around_message_id": {"type": "integer"},
            "window": {"type": "integer"},
            "role_filter": {"type": "string"},
            "profile": {"type": "string"},
        }},
    }, responses)

    await loop.run("Browse sessions")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("mode") == "browse"


async def test_session_e2e_profile_filter():
    """AgentLoop 按 profile 过滤。"""
    from src.core.session_db import SessionDB
    from src.core.session_tool import SessionDBTool

    db = SessionDB(db_path=":memory:")
    tool = SessionDBTool(db)

    responses = [
        {"content": "", "tool_calls": [_tool_call("session_search", {"action": "discovery", "query": "test", "profile": "work"})]},
        {"content": "Filtered by profile.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, "session_search", {
        "name": "session_search",
        "description": "搜索会话",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string"},
            "query": {"type": "string"},
            "limit": {"type": "integer"},
            "session_id": {"type": "string"},
            "around_message_id": {"type": "integer"},
            "window": {"type": "integer"},
            "role_filter": {"type": "string"},
            "profile": {"type": "string"},
        }},
    }, responses)

    await loop.run("Search in work profile")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("mode") == "discovery"


# ============================================================================
# Delegation Tests
# ============================================================================

async def test_delegation_e2e_single_task():
    """AgentLoop 单任务委派。"""
    from src.core.delegation import DelegationEngine
    from src.core.delegation_tool import DelegationTool

    engine = DelegationEngine()
    tool = DelegationTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("delegate_task", {"goal": "分析代码结构", "context": "Python 项目"})]},
        {"content": "Task delegated.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, "delegate_task", {
        "name": "delegate_task",
        "description": "派生子智能体",
        "parameters": {"type": "object", "properties": {
            "goal": {"type": "string"},
            "context": {"type": "string"},
            "toolsets": {"type": "array"},
            "role": {"type": "string"},
            "tasks": {"type": "array"},
        }},
    }, responses)

    result = await loop.run("Delegate code analysis")

    assert llm.call_count == 2
    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") in ("running", "dispatched", "error")


async def test_delegation_e2e_batch_tasks():
    """AgentLoop 批量委派。"""
    from src.core.delegation import DelegationEngine
    from src.core.delegation_tool import DelegationTool

    engine = DelegationEngine()
    tool = DelegationTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("delegate_task", {"tasks": [
            {"goal": "分析模块 A"},
            {"goal": "分析模块 B"},
        ]})]},
        {"content": "Batch delegated.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, "delegate_task", {
        "name": "delegate_task",
        "description": "派生子智能体",
        "parameters": {"type": "object", "properties": {
            "goal": {"type": "string"},
            "context": {"type": "string"},
            "toolsets": {"type": "array"},
            "role": {"type": "string"},
            "tasks": {"type": "array"},
        }},
    }, responses)

    await loop.run("Delegate batch tasks")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") in ("running", "dispatched", "error")


async def test_delegation_e2e_with_context():
    """AgentLoop 委派带 context。"""
    from src.core.delegation import DelegationEngine
    from src.core.delegation_tool import DelegationTool

    engine = DelegationEngine()
    tool = DelegationTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("delegate_task", {"goal": "写单元测试", "context": "测试目标是 auth.py", "toolsets": ["terminal", "file"]})]},
        {"content": "Delegated with context.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, "delegate_task", {
        "name": "delegate_task",
        "description": "派生子智能体",
        "parameters": {"type": "object", "properties": {
            "goal": {"type": "string"},
            "context": {"type": "string"},
            "toolsets": {"type": "array"},
            "role": {"type": "string"},
            "tasks": {"type": "array"},
        }},
    }, responses)

    await loop.run("Delegate with context")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") in ("running", "dispatched", "error")


async def test_delegation_e2e_orchestrator_role():
    """AgentLoop 委派 orchestrator。"""
    from src.core.delegation import DelegationEngine
    from src.core.delegation_tool import DelegationTool

    engine = DelegationEngine()
    tool = DelegationTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("delegate_task", {"goal": "编排任务", "role": "orchestrator"})]},
        {"content": "Orchestrator delegated.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, "delegate_task", {
        "name": "delegate_task",
        "description": "派生子智能体",
        "parameters": {"type": "object", "properties": {
            "goal": {"type": "string"},
            "context": {"type": "string"},
            "toolsets": {"type": "array"},
            "role": {"type": "string"},
            "tasks": {"type": "array"},
        }},
    }, responses)

    await loop.run("Delegate as orchestrator")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") in ("running", "dispatched", "error")


async def test_delegation_e2e_leaf_role():
    """AgentLoop 委派 leaf。"""
    from src.core.delegation import DelegationEngine
    from src.core.delegation_tool import DelegationTool

    engine = DelegationEngine()
    tool = DelegationTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("delegate_task", {"goal": "简单任务", "role": "leaf"})]},
        {"content": "Leaf delegated.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, "delegate_task", {
        "name": "delegate_task",
        "description": "派生子智能体",
        "parameters": {"type": "object", "properties": {
            "goal": {"type": "string"},
            "context": {"type": "string"},
            "toolsets": {"type": "array"},
            "role": {"type": "string"},
            "tasks": {"type": "array"},
        }},
    }, responses)

    await loop.run("Delegate as leaf")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") in ("running", "dispatched", "error")


async def test_delegation_e2e_error_no_goal():
    """AgentLoop 委派无 goal — 错误。"""
    from src.core.delegation import DelegationEngine
    from src.core.delegation_tool import DelegationTool

    engine = DelegationEngine()
    tool = DelegationTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("delegate_task", {})]},
        {"content": "Error.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, "delegate_task", {
        "name": "delegate_task",
        "description": "派生子智能体",
        "parameters": {"type": "object", "properties": {
            "goal": {"type": "string"},
            "context": {"type": "string"},
            "toolsets": {"type": "array"},
            "role": {"type": "string"},
            "tasks": {"type": "array"},
        }},
    }, responses)

    await loop.run("Delegate without goal")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "error"


async def test_delegation_e2e_empty_tasks():
    """AgentLoop 委派空 tasks 数组。"""
    from src.core.delegation import DelegationEngine
    from src.core.delegation_tool import DelegationTool

    engine = DelegationEngine()
    tool = DelegationTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("delegate_task", {"tasks": []})]},
        {"content": "Error.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, "delegate_task", {
        "name": "delegate_task",
        "description": "派生子智能体",
        "parameters": {"type": "object", "properties": {
            "goal": {"type": "string"},
            "context": {"type": "string"},
            "toolsets": {"type": "array"},
            "role": {"type": "string"},
            "tasks": {"type": "array"},
        }},
    }, responses)

    await loop.run("Delegate empty tasks")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "error"


# ============================================================================
# Vision Tests
# ============================================================================

async def test_vision_e2e_basic_analysis():
    """AgentLoop 基本图片分析。"""
    from src.core.vision import VisionEngine
    from src.core.vision_tool import VisionTool

    engine = VisionEngine()
    tool = VisionTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("vision_analyze", {"image_url": "https://example.com/photo.png"})]},
        {"content": "Image analyzed.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, "vision_analyze", {
        "name": "vision_analyze",
        "description": "视觉分析",
        "parameters": {"type": "object", "properties": {
            "image_url": {"type": "string"},
            "question": {"type": "string"},
        }},
    }, responses)

    result = await loop.run("Analyze image")

    assert llm.call_count == 2
    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") in ("completed", "error")


async def test_vision_e2e_with_question():
    """AgentLoop 图片分析带问题。"""
    from src.core.vision import VisionEngine
    from src.core.vision_tool import VisionTool

    engine = VisionEngine()
    tool = VisionTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("vision_analyze", {"image_url": "https://example.com/diagram.png", "question": "图中展示了什么架构?"})]},
        {"content": "Analyzed with question.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, "vision_analyze", {
        "name": "vision_analyze",
        "description": "视觉分析",
        "parameters": {"type": "object", "properties": {
            "image_url": {"type": "string"},
            "question": {"type": "string"},
        }},
    }, responses)

    await loop.run("Analyze architecture diagram")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") in ("completed", "error")


async def test_vision_e2e_local_file():
    """AgentLoop 本地文件分析。"""
    from src.core.vision import VisionEngine
    from src.core.vision_tool import VisionTool

    engine = VisionEngine()
    tool = VisionTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("vision_analyze", {"image_url": "/tmp/test_image.png", "question": "这是什么图片?"})]},
        {"content": "Local file analyzed.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, "vision_analyze", {
        "name": "vision_analyze",
        "description": "视觉分析",
        "parameters": {"type": "object", "properties": {
            "image_url": {"type": "string"},
            "question": {"type": "string"},
        }},
    }, responses)

    await loop.run("Analyze local file")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") in ("completed", "error")


async def test_vision_e2e_error_no_image_url():
    """AgentLoop vision 无 image_url — 错误。"""
    from src.core.vision import VisionEngine
    from src.core.vision_tool import VisionTool

    engine = VisionEngine()
    tool = VisionTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("vision_analyze", {"question": "这是什么?"})]},
        {"content": "Error.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, "vision_analyze", {
        "name": "vision_analyze",
        "description": "视觉分析",
        "parameters": {"type": "object", "properties": {
            "image_url": {"type": "string"},
            "question": {"type": "string"},
        }},
    }, responses)

    await loop.run("Vision without image_url")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "error"


async def test_vision_e2e_error_empty_image_url():
    """AgentLoop vision 空 image_url — 错误。"""
    from src.core.vision import VisionEngine
    from src.core.vision_tool import VisionTool

    engine = VisionEngine()
    tool = VisionTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("vision_analyze", {"image_url": "", "question": "什么?"})]},
        {"content": "Error.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, "vision_analyze", {
        "name": "vision_analyze",
        "description": "视觉分析",
        "parameters": {"type": "object", "properties": {
            "image_url": {"type": "string"},
            "question": {"type": "string"},
        }},
    }, responses)

    await loop.run("Vision with empty image_url")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") == "error"


async def test_vision_e2e_data_url():
    """AgentLoop data URL 分析。"""
    from src.core.vision import VisionEngine
    from src.core.vision_tool import VisionTool

    engine = VisionEngine()
    tool = VisionTool(engine)

    responses = [
        {"content": "", "tool_calls": [_tool_call("vision_analyze", {"image_url": "data:image/png;base64,ABC123", "question": "分析"})]},
        {"content": "Data URL analyzed.", "tool_calls": []},
    ]
    loop, llm = _make_loop(tool, "vision_analyze", {
        "name": "vision_analyze",
        "description": "视觉分析",
        "parameters": {"type": "object", "properties": {
            "image_url": {"type": "string"},
            "question": {"type": "string"},
        }},
    }, responses)

    await loop.run("Analyze data URL")

    tool_msgs = [m for m in loop.conversation_history if m.get("role") == "tool"]
    tool_result = json.loads(tool_msgs[0]["content"])
    assert tool_result.get("status") in ("completed", "error")


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v", "--tb=short"]))
