"""Elution SubAgent — 子智能体执行单元。

逆向自 Hermes delegate_tool.py 的 _build_child_agent + _run_single_child。

核心概念:
- 子智能体是隔离的 Agent 实例，有自己的目标、上下文和工具集
- 不继承父智能体的对话历史
- 执行完成后返回结构化摘要
- 支持超时、轮次限制、工具集白名单
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


# ============================================================================
# 子智能体角色定义
# ============================================================================

class SubAgentRole:
    """子智能体角色。

    LEAF — 叶子节点，不能继续委派任务。
    ORCHESTRATOR — 编排节点，可以生成自己的子工人。
    """
    LEAF = "leaf"
    ORCHESTRATOR = "orchestrator"


# ============================================================================
# 任务定义
# ============================================================================

@dataclass
class SubAgentTask:
    """子智能体任务定义。

    Attributes:
        task_id: 任务唯一 ID
        goal: 任务目标描述
        context: 背景信息和约束
        toolsets: 允许使用的工具集列表
        role: 子智能体角色 (leaf/orchestrator)
        max_turns: 最大轮次 (None = 不限制)
    """
    task_id: str
    goal: str
    context: str = ""
    toolsets: Optional[List[str]] = None
    role: str = SubAgentRole.LEAF
    max_turns: Optional[int] = None

    def __post_init__(self):
        if not self.task_id:
            self.task_id = f"task_{uuid.uuid4().hex[:8]}"
        if self.role not in (SubAgentRole.LEAF, SubAgentRole.ORCHESTRATOR):
            self.role = SubAgentRole.LEAF


# ============================================================================
# 执行结果
# ============================================================================

@dataclass
class SubAgentResult:
    """子智能体执行结果。

    Attributes:
        task_id: 任务 ID
        agent_id: 执行的子智能体 ID
        success: 是否成功
        summary: 结果摘要
        status: 状态字符串
        error: 错误信息 (如果有)
        turns: 实际执行轮次
        tool_calls: 工具调用次数
    """
    task_id: str
    agent_id: str = ""
    success: bool = False
    summary: str = ""
    status: str = "pending"
    error: Optional[str] = None
    turns: int = 0
    tool_calls: int = 0

    def done(self) -> bool:
        return self.status in ("completed", "failed", "timeout", "cancelled")


# ============================================================================
# 子智能体
# ============================================================================

class SubAgent:
    """子智能体执行单元。

    每个 SubAgent 实例拥有:
    - 独立的消息历史 (不共享父智能体上下文)
    - 受限的工具集
    - 独立的 LLM 客户端 (可以共享同一个底层模型)
    - 轮次和超时限制

    用法:
        agent = SubAgent(agent_id="researcher_1", llm=llm_client)
        task = SubAgentTask(task_id="t1", goal="Research X", context="...")
        result = await agent.run(task)
    """

    def __init__(
        self,
        agent_id: str,
        llm: Any,
        allowed_toolsets: Optional[List[str]] = None,
        max_turns: int = 50,
        timeout: Optional[float] = None,
        role: str = SubAgentRole.LEAF,
    ):
        """
        Args:
            agent_id: 智能体唯一 ID
            llm: LLM 客户端 (支持 chat 和 summarize 方法)
            allowed_toolsets: 允许的工具集列表 (None = 全部)
            max_turns: 最大对话轮次
            timeout: 超时秒数 (None = 不限制)
            role: 角色 (leaf/orchestrator)
        """
        self.agent_id = agent_id or f"agent_{uuid.uuid4().hex[:8]}"
        self.llm = llm
        self.allowed_toolsets = set(allowed_toolsets) if allowed_toolsets else None
        self.max_turns = max_turns
        self.timeout = timeout
        self.role = role

        # 运行时状态
        self.conversation_history: List[Dict[str, Any]] = []
        self.turn_count = 0
        self.total_tool_calls = 0

    def _build_system_prompt(self, task: SubAgentTask) -> str:
        """构建子智能体的系统提示。"""
        toolset_hint = ""
        if self.allowed_toolsets:
            toolset_hint = f"\n\n可用工具集: {', '.join(sorted(self.allowed_toolsets))}"

        role_hint = ""
        if self.role == SubAgentRole.LEAF:
            role_hint = "\n你是叶子节点，不能委派子任务。"
        elif self.role == SubAgentRole.ORCHESTRATOR:
            role_hint = "\n你是编排节点，可以分解任务并协调子工人。"

        return (
            f"You are a focused subagent (ID: {self.agent_id}) working on a specific task.\n"
            f"Task Goal: {task.goal}\n"
            f"Context: {task.context}"
            f"{toolset_hint}"
            f"{role_hint}\n\n"
            "Complete the task using your available tools. Return a concise summary "
            "of your findings and actions taken."
        )

    def _build_messages(self, task: SubAgentTask) -> List[Dict[str, Any]]:
        """构建消息列表。"""
        return [
            {"role": "user", "content": f"Task: {task.goal}\n\nContext: {task.context}\n\nPlease complete this task."}
        ] + self.conversation_history

    async def _call_llm(self, system: str, messages: List[Dict]) -> Dict[str, Any]:
        """调用 LLM。"""
        result = await self.llm.chat(system=system, messages=messages, tools=None)
        return result

    async def _execute_tool_call(
        self, tool_call: Dict[str, Any]
    ) -> Dict[str, Any]:
        """模拟工具调用执行 (占位)。

        实际实现中这里会调用 ToolRegistry 来分发工具调用。
        """
        func = tool_call.get("function", {})
        name = func.get("name", "unknown")
        args_str = func.get("arguments", "{}")

        self.total_tool_calls += 1
        logger.info("SubAgent %s: calling tool '%s'", self.agent_id, name)

        return {
            "tool_call_id": tool_call.get("id", ""),
            "content": f"Tool '{name}' executed with args: {args_str}",
        }

    async def run(self, task: SubAgentTask) -> SubAgentResult:
        """执行任务。

        Args:
            task: 子智能体任务定义

        Returns:
            SubAgentResult 包含执行结果
        """
        result = SubAgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
        )

        try:
            async def _run_inner():
                system = self._build_system_prompt(task)
                messages = self._build_messages(task)

                while self.turn_count < self.max_turns:
                    self.turn_count += 1

                    # 调用 LLM
                    llm_result = await self._call_llm(system, messages)
                    content = llm_result.get("content", "")
                    tool_calls = llm_result.get("tool_calls", [])

                    # 添加到历史
                    messages.append({
                        "role": "assistant",
                        "content": content,
                        "tool_calls": tool_calls if tool_calls else None,
                    })

                    # 如果没有工具调用，这是最终回答
                    if not tool_calls:
                        self.conversation_history = messages
                        result.success = True
                        result.summary = content or f"[SubAgent {self.agent_id} completed]"
                        result.status = "completed"
                        return

                    # 执行工具调用
                    for tc in tool_calls:
                        tool_result = await self._execute_tool_call(tc)
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_result["tool_call_id"],
                            "content": tool_result["content"],
                        })

                # 轮次耗尽
                result.status = "max_turns_reached"
                result.summary = f"Max turns ({self.max_turns}) reached. Last output: {content[:200]}"
                result.success = bool(content)

            # 超时包装
            await asyncio.wait_for(_run_inner(), timeout=self.timeout)

        except asyncio.TimeoutError:
            result.success = False
            result.status = "timeout"
            result.error = f"SubAgent timed out after {self.timeout}s"
            logger.warning("SubAgent %s timed out", self.agent_id)

        except Exception as e:
            result.success = False
            result.status = "failed"
            result.error = str(e)
            logger.error("SubAgent %s failed: %s", self.agent_id, e)

        finally:
            result.turns = self.turn_count
            result.tool_calls = self.total_tool_calls

        return result

    def reset(self):
        """重置运行时状态。"""
        self.conversation_history = []
        self.turn_count = 0
        self.total_tool_calls = 0
