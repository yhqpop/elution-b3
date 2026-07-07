"""Elution 代理运行时模块 — 整合所有核心组件的统一运行时环境。

逆向分析来源: Hermes agent_runtime_helpers.py, agent_init.py

核心设计:
  RuntimeConfig: 运行时配置数据类
  AgentRuntime:  代理运行时,整合 Compressor / SystemPromptBuilder /
                 ToolExecutor / Guardrails 等模块

运行时职责:
  1. 工具注册管理 (register/unregister/get)
  2. 系统提示构建 (三层架构)
  3. 对话压缩 (上下文窗口管理)
  4. 工具执行 (含超时/截断)
  5. 护栏检查 (循环检测与阻断)
  6. 单轮对话处理 (完整流程编排)
  7. 统计信息收集 (turn/tool/tokens 追踪)
"""

from __future__ import annotations

import json
import logging
import os
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ============================================================================
# 配置
# ============================================================================

@dataclass
class RuntimeConfig:
    """代理运行时配置。

    Attributes:
        model: 模型名称 (默认 "default")
        provider: 模型提供商 (默认 "local")
        context_length: 上下文窗口 token 数 (默认 131072)
        max_turns: 最大对话轮数 (默认 100)
        tool_timeout: 工具执行超时秒数 (默认 60)
        enable_guardrails: 是否启用工具护栏 (默认 True)
        enable_compression: 是否启用对话压缩 (默认 True)
        enable_tool_search: 是否启用模糊工具搜索 (默认 True)
        platform: 运行平台标识 (默认 "auto" 表示自动检测)
        evolution_enabled: 是否启用进化引擎 (默认 False)
        evolution_root: Elution 项目根目录 (默认 "")
    """

    model: str = "default"
    provider: str = "local"
    temperature: float = 0.7
    max_tokens: int = 4096
    context_length: int = 131072
    max_turns: int = 100
    tool_timeout: int = 60
    enable_guardrails: bool = True
    enable_compression: bool = True
    enable_tool_search: bool = True
    platform: str = "auto"
    evolution_enabled: bool = True
    evolution_root: str = ""


# ============================================================================
# 辅助函数
# ============================================================================

def detect_platform() -> str:
    """自动检测运行平台。

    检测顺序:
      1. 检查是否运行在 WSL 中 (通过 /proc/version 或 uname)
      2. 回退到 Python platform.system()

    Returns:
        平台字符串: "wsl", "linux", "darwin", "win32" 等
    """
    # 检查 WSL: /proc/version 包含 microsoft 关键字
    try:
        with open("/proc/version", "r") as f:
            version_content = f.read().lower()
        if "microsoft" in version_content:
            return "wsl"
    except (FileNotFoundError, PermissionError, OSError):
        pass

    # 回退到 platform.system()
    system = platform.system().lower()
    if system == "windows":
        return "win32"
    elif system == "darwin":
        return "darwin"
    else:
        return "linux"


def create_runtime(**kwargs) -> AgentRuntime:
    """便捷工厂函数,从关键字参数创建 AgentRuntime 实例。

    Args:
        **kwargs: 传递给 RuntimeConfig 的关键字参数

    Returns:
        配置好的 AgentRuntime 实例
    """
    config = RuntimeConfig(**kwargs)
    return AgentRuntime(config)


# ============================================================================
# 内部工具入口
# ============================================================================

class _ToolEntry:
    """已注册工具的元数据。

    Attributes:
        name: 工具名称 (唯一标识)
        handler: 执行函数,接收 args dict,返回 str 或其他可序列化值
        description: 人类可读描述
        schema: OpenAI function calling 格式的 schema
    """

    __slots__ = ("name", "handler", "description", "schema")

    def __init__(
        self,
        name: str,
        handler: Callable,
        description: str = "",
        schema: Optional[Dict[str, Any]] = None,
    ):
        self.name = name
        self.handler = handler
        self.description = description or ""
        self.schema = schema or {
            "name": name,
            "description": description,
            "parameters": {},
        }


# ============================================================================
# 运行时统计
# ============================================================================

@dataclass
class RuntimeStats:
    """运行时统计信息。

    Attributes:
        turn_count: 已处理的对话轮数
        tool_calls_made: 工具调用总次数
        tokens_used: 累计使用的 token 数 (估算)
        compression_count: 压缩触发次数
        errors_count: 工具执行错误次数
        guardrail_blocks: 护栏阻断次数
        avg_tool_duration_ms: 工具执行平均耗时 (毫秒)
        last_turn_result: 最近一轮的结果快照
    """

    turn_count: int = 0
    tool_calls_made: int = 0
    tokens_used: int = 0
    compression_count: int = 0
    errors_count: int = 0
    guardrail_blocks: int = 0
    avg_tool_duration_ms: float = 0.0
    last_turn_result: Optional[Dict[str, Any]] = None


# ============================================================================
# 代理运行时
# ============================================================================

class AgentRuntime:
    """Elution 代理运行时环境。

    整合核心模块:
      - 工具注册表: 管理工具的生命周期
      - 系统提示构建器: 三层系统提示生成
      - 上下文压缩器: 对话历史压缩
      - 工具执行器: 带超时和截断的工具调用
      - 护栏控制器: 工具调用循环检测

    Args:
        config: 运行时配置实例
    """

    def __init__(self, config: RuntimeConfig):
        """初始化运行时环境。

        Args:
            config: RuntimeConfig 配置实例
        """
        self.config = config

        # 自动检测平台
        self._platform = (
            detect_platform() if config.platform == "auto" else config.platform
        )

        # 工具注册表
        self._tools: Dict[str, _ToolEntry] = {}

        # 运行时统计
        self._stats = RuntimeStats()
        self._total_tool_duration_ms: int = 0

        # 系统提示缓存 (避免重复构建)
        self._system_prompt_cache: Optional[str] = None
        self._system_prompt_dirty = True

        # 压缩器 (延迟初始化,按需创建)
        self._compressor: Optional[Any] = None

        # 护栏控制器 (延迟初始化)
        self._guardrails: Optional[Any] = None

        # 进化引擎 (可选,按需初始化)
        self.evolution: Optional[Any] = None
        self.evolution_tool: Optional[Any] = None
        if config.evolution_enabled:
            self._init_evolution(config.evolution_root)

        # 环境感知
        self._env_info = self._detect_environment()

        logger.info(
            "AgentRuntime initialized: model=%s provider=%s platform=%s "
            "context=%d max_turns=%d guardrails=%s compression=%s evolution=%s",
            config.model, config.provider, self._platform,
            config.context_length, config.max_turns,
            config.enable_guardrails, config.enable_compression,
            config.evolution_enabled,
        )

    def _detect_environment(self) -> dict:
        """感知当前运行环境。"""
        import platform as pf
        info = {"platform": self._platform, "python": sys.version.split()[0]}
        # LLM 类型
        llm = getattr(self, 'evolution', None)
        if llm and hasattr(llm, 'llm'):
            info["llm_provider"] = getattr(llm.llm, '_provider', 'unknown')
        # 资源（尝试）
        try:
            import psutil
            mem = psutil.virtual_memory()
            info["memory_gb"] = round(mem.total / (1024**3), 1)
            info["memory_avail_gb"] = round(mem.available / (1024**3), 1)
        except ImportError:
            pass
        try:
            import shutil
            total, used, free = shutil.disk_usage(".")
            info["disk_free_gb"] = round(free / (1024**3), 1)
        except Exception:
            pass
        logger.debug("Environment: %s", info)
        return info

    # ------------------------------------------------------------------
    # 工具注册管理
    # ------------------------------------------------------------------

    def register_tool(
        self,
        name: str,
        handler: Callable,
        description: str = "",
        schema: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """注册工具到运行时。

        Args:
            name: 工具名称 (唯一标识)
            handler: 执行函数,接收 args dict
            description: 工具功能描述
            schema: OpenAI function calling 格式的 schema

        Returns:
            True 注册成功, False 名称冲突 (覆盖旧工具时返回 True)
        """
        existing = self._tools.get(name)
        if existing is not None:
            logger.warning("Tool '%s' already registered, replacing", name)
        self._tools[name] = _ToolEntry(
            name=name,
            handler=handler,
            description=description,
            schema=schema,
        )
        # 系统提示缓存失效 (工具列表变化)
        self._system_prompt_dirty = True
        return True

    def unregister_tool(self, name: str) -> bool:
        """注销已注册的工具。

        Args:
            name: 工具名称

        Returns:
            True 成功注销, False 工具不存在
        """
        removed = self._tools.pop(name, None)
        if removed is None:
            return False
        self._system_prompt_dirty = True
        return True

    def get_tools(self) -> Dict[str, Dict[str, Any]]:
        """获取所有注册的工具信息。

        Returns:
            字典,键为工具名,值为包含 name/description/schema 的字典
        """
        result: Dict[str, Dict[str, Any]] = {}
        for entry in self._tools.values():
            result[entry.name] = {
                "name": entry.name,
                "description": entry.description,
                "schema": entry.schema,
            }
        return result

    def tool_count(self) -> int:
        """返回已注册工具的数量。

        Returns:
            工具数量
        """
        return len(self._tools)

    # ------------------------------------------------------------------
    # 系统提示构建
    # ------------------------------------------------------------------

    def build_system_prompt(self, system_message: Optional[str] = None) -> str:
        """构建完整系统提示。

        采用三层架构:
          - stable 层: 身份信息 + 工具指南 + 环境提示
          - context 层: 用户提供的 system_message
          - volatile 层: 时间戳 + 模型/提供商信息

        Args:
            system_message: 用户自定义系统提示片段 (可选)

        Returns:
            完整的系统提示字符串
        """
        if not self._system_prompt_dirty and self._system_prompt_cache is not None:
            # 如果缓存有效且没有自定义 message,直接返回
            if system_message is None:
                return self._system_prompt_cache

        parts: List[str] = []

        # === Stable 层: 身份信息 ===
        parts.append(f"你是 Elution AI 代理,运行在 {self._platform} 平台上。")

        # === Stable 层: 工具指南 ===
        tool_names = sorted(self._tools.keys())
        if tool_names:
            tool_lines: List[str] = ["## 可用工具"]
            for tname in tool_names:
                entry = self._tools[tname]
                desc = entry.description or "无描述"
                tool_lines.append(f"- **{tname}**: {desc}")
            tool_lines.append(
                "\n你拥有这些工具来完成任务。当需要采取行动时,"
                "请直接使用工具而不是描述你会做什么。"
            )
            parts.append("\n".join(tool_lines))

        # === Stable 层: 环境提示 ===
        env_parts: List[str] = []
        env_parts.append(f"Python 版本: {sys.version.split()[0]}")
        env_parts.append(f"当前工作目录: {os.getcwd()}")
        if self._platform == "wsl":
            env_parts.append(
                "你正在 WSL (Windows Subsystem for Linux) 中运行。"
                "Windows 主机文件系统挂载在 /mnt/ 下。"
            )
        parts.append("\n".join(env_parts))

        # === Context 层: 用户自定义提示 ===
        if system_message and system_message.strip():
            parts.append(system_message.strip())

        # === Volatile 层: 元信息 ===
        import datetime
        now = datetime.datetime.now()
        volatile_parts: List[str] = []
        volatile_parts.append(f"会话时间: {now.strftime('%A, %B %d, %Y')}")
        if self.config.model:
            volatile_parts.append(f"模型: {self.config.model}")
        if self.config.provider:
            volatile_parts.append(f"提供商: {self.config.provider}")
        parts.append("\n".join(volatile_parts))

        result = "\n\n".join(parts)

        # 缓存结果 (仅在没有自定义 message 时)
        if system_message is None:
            self._system_prompt_cache = result
            self._system_prompt_dirty = False

        return result

    # ------------------------------------------------------------------
    # 进化引擎注入
    # ------------------------------------------------------------------

    def _init_evolution(self, elution_root: str) -> None:
        """初始化进化引擎和工具。

        Args:
            elution_root: Elution 项目根目录
        """
        try:
            from .evolution_engine import EvolutionEngine, EvolutionConfig
            from .evolution_tool import EvolutionTool

            self.evolution = EvolutionEngine(
                config=EvolutionConfig(),
                elution_root=elution_root or str(Path(__file__).resolve().parent.parent.parent),
                runtime=self,
            )
            self.evolution_tool = EvolutionTool(self.evolution)

            # 注册进化工具到运行时
            self.register_tool(
                name="evolution",
                handler=self.evolution_tool.execute,
                description="进化引擎工具 -- 自我修改、推理调整、安全覆盖、模型适配、环境感知、自我反思、综合进化、回滚、历史查询",
                schema={
                    "name": "evolution",
                    "description": "进化引擎工具 -- 自我迭代与自我进化",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "string",
                                "enum": [
                                    "status", "modify", "reasoning", "security",
                                    "model", "scan", "reflect", "evolve",
                                    "rollback", "history", "fitness", "testgen",
                                    "evo_opt", "full_cycle",
                                ],
                                "description": "进化操作类型",
                            },
                            "target_file": {"type": "string"},
                            "modification": {"type": "string"},
                            "mode": {"type": "string", "enum": ["append", "replace", "prepend", "find_replace"]},
                            "description": {"type": "string"},
                            "confidence": {"type": "number"},
                        },
                    },
                },
            )

            logger.info("EvolutionEngine injected into runtime: root=%s", elution_root)

        except ImportError as e:
            logger.warning("Failed to import evolution engine: %s", e)
        except Exception as e:
            logger.error("Failed to initialize evolution engine: %s", e)

    def evolution_status(self) -> Dict[str, Any]:
        """获取进化引擎状态 (如果已启用)。

        Returns:
            进化引擎状态字典,未启用时返回 {"evolution_enabled": False}
        """
        if self.evolution is None:
            return {"evolution_enabled": False}
        return self.evolution.status()


    def compress_conversation(
        self,
        messages: List[Dict[str, Any]],
        current_tokens: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """压缩对话历史。

        当对话 token 数超过阈值时触发压缩:
          1. 剪枝旧工具结果 (零成本)
          2. 保护头部和尾部消息
          3. 确定性摘要中间轮次 (不调 LLM)

        Args:
            messages: 当前消息历史列表
            current_tokens: 当前 token 数估算 (None 则自动估算)

        Returns:
            (压缩后的消息列表, 压缩统计字典)
        """
        if not self.config.enable_compression:
            return messages, {
                "original_messages": len(messages),
                "compressed_messages": len(messages),
                "savings_pct": 0.0,
                "compressed": False,
            }

        if not messages:
            return messages, {
                "original_messages": 0,
                "compressed_messages": 0,
                "savings_pct": 0.0,
                "compressed": False,
            }

        # 估算 token 数
        if current_tokens is None:
            current_tokens = self._estimate_tokens(messages)

        # 检查是否达到压缩阈值
        threshold = int(self.config.context_length * 0.5)
        if current_tokens < threshold:
            return messages, {
                "original_messages": len(messages),
                "compressed_messages": len(messages),
                "savings_pct": 0.0,
                "compressed": False,
            }

        # 执行确定性压缩 (不调 LLM)
        original_count = len(messages)
        original_tokens = current_tokens

        # Step 1: 剪枝旧工具结果
        pruned_messages = self._prune_old_tool_results(messages)

        # Step 2: 分割头部/中间/尾部
        head, middle, tail = self._split_head_middle_tail(pruned_messages)

        if not middle:
            return pruned_messages, {
                "original_messages": original_count,
                "compressed_messages": len(pruned_messages),
                "savings_pct": 0.0,
                "compressed": False,
            }

        # Step 3: 生成中间部分摘要
        summary = self._deterministic_summary(middle)

        # Step 4: 组装压缩结果
        compressed = self._assemble_compressed(head, summary, tail)

        compressed_tokens = self._estimate_tokens(compressed)
        savings_pct = (
            (original_tokens - compressed_tokens) / original_tokens * 100
            if original_tokens > 0 else 0.0
        )

        # 更新统计
        self._stats.compression_count += 1

        stats_dict = {
            "original_messages": original_count,
            "compressed_messages": len(compressed),
            "original_tokens": original_tokens,
            "compressed_tokens": compressed_tokens,
            "savings_pct": round(savings_pct, 1),
            "compressed": True,
        }

        logger.info(
            "对话压缩 #%d: %d -> %d 条消息, %.1f%% 节省",
            self._stats.compression_count,
            original_count, len(compressed), savings_pct,
        )

        return compressed, stats_dict

    def _estimate_tokens(self, messages: List[Dict[str, Any]]) -> int:
        """估算消息列表的 token 总数。

        使用 chars/4 的粗略估算,加上每条消息 10 token 的开销。

        Args:
            messages: 消息列表

        Returns:
            估算的 token 总数
        """
        total = 0
        for msg in messages:
            content = msg.get("content", "") or ""
            if isinstance(content, str):
                total += len(content) // 4
            elif isinstance(content, list):
                total += sum(
                    len(str(p.get("text", ""))) // 4
                    for p in content if isinstance(p, dict)
                )
            else:
                total += len(str(content)) // 4
            # role 和键的开销
            total += 10
            # tool_calls 的开销
            for tc in msg.get("tool_calls") or []:
                if isinstance(tc, dict):
                    total += len(str(tc)) // 4
        return total

    def _prune_old_tool_results(
        self, messages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """剪枝旧工具结果 — 零成本预处理。

        尾部保护: 最近的 20 条消息不会被剪枝。
        旧工具结果替换为一行摘要。

        Args:
            messages: 消息列表

        Returns:
            剪枝后的消息列表 (新列表)
        """
        if len(messages) <= 20:
            return [m.copy() for m in messages]

        result = [m.copy() for m in messages]
        protect_boundary = len(messages) - 20

        for i in range(protect_boundary):
            msg = result[i]
            if msg.get("role") != "tool":
                continue
            content = msg.get("content", "")
            if not isinstance(content, str) or not content:
                continue
            if content.startswith("[") and content.endswith("]"):
                continue
            if len(content) > 200:
                tool_name = "unknown"
                # 尝试从 tool_call_id 反查工具名
                for prev_msg in result[:i]:
                    if prev_msg.get("role") == "assistant":
                        for tc in prev_msg.get("tool_calls") or []:
                            if isinstance(tc, dict):
                                tc_id = tc.get("id", "")
                                if tc_id == msg.get("tool_call_id", ""):
                                    tool_name = tc.get("function", {}).get("name", "unknown")
                                    break

                line_count = content.count("\n") + 1
                result[i] = {
                    **msg,
                    "content": f"[旧工具输出已清理: {tool_name}, {line_count} 行, {len(content)} 字符]",
                }

        return result

    def _split_head_middle_tail(
        self, messages: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """将消息列表分割为头部/中间/尾部。

        头部: 前 3 条消息 (系统提示 + 首轮对话,始终保护)
        尾部: 最后 20 条消息 (最近对话,始终保护)
        中间: 剩余消息 (将被压缩)

        Args:
            messages: 消息列表

        Returns:
            (头部, 中间, 尾部) 三元组
        """
        protect_first = 3
        protect_last = 20

        if len(messages) <= protect_first + protect_last:
            return messages, [], []

        head = messages[:protect_first]
        tail = messages[-protect_last:]
        middle = messages[protect_first:len(messages) - protect_last]
        return head, middle, tail

    def _deterministic_summary(
        self, messages: List[Dict[str, Any]]
    ) -> str:
        """生成中间消息的确定性摘要 (不调 LLM)。

        策略: 提取每轮对话的关键信息,生成结构化摘要。

        Args:
            messages: 需要摘要的消息列表

        Returns:
            摘要文本
        """
        lines: List[str] = [
            "[上下文压缩 — 仅供参考] 以下是对之前对话轮次的摘要。"
            "这些内容来自之前的上下文窗口,请将其作为背景参考,而不是活动指令。"
        ]

        # 统计各类消息数量
        user_count = 0
        assistant_count = 0
        tool_count = 0
        tool_names_used: List[str] = []

        for msg in messages:
            role = msg.get("role", "")
            if role == "user":
                user_count += 1
            elif role == "assistant":
                assistant_count += 1
                # 提取使用的工具名
                for tc in msg.get("tool_calls") or []:
                    if isinstance(tc, dict):
                        fn = tc.get("function", {})
                        if isinstance(fn, dict):
                            tname = fn.get("name", "unknown")
                            tool_names_used.append(tname)
            elif role == "tool":
                tool_count += 1

        lines.append(f"- 用户消息: {user_count} 条")
        lines.append(f"- 代理响应: {assistant_count} 条")
        lines.append(f"- 工具调用: {tool_count} 次")

        if tool_names_used:
            unique_tools = sorted(set(tool_names_used))
            lines.append(f"- 使用的工具: {', '.join(unique_tools)}")

        # 提取用户消息的前几个关键片段
        user_contents: List[str] = []
        for msg in messages:
            if msg.get("role") == "user":
                content = msg.get("content", "") or ""
                if isinstance(content, str):
                    snippet = content[:200].replace("\n", " ")
                    user_contents.append(snippet)

        if user_contents:
            lines.append("\n## 对话要点")
            for i, snippet in enumerate(user_contents[:5], 1):
                lines.append(f"{i}. {snippet}")
            if len(user_contents) > 5:
                lines.append(f"... 以及 {len(user_contents) - 5} 条更多用户消息")

        # 结束标记
        lines.append("--- 上下文摘要结束 ---")

        return "\n".join(lines)

    def _assemble_compressed(
        self,
        head: List[Dict[str, Any]],
        summary: str,
        tail: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """组装压缩后的消息列表。

        结构: 头部消息 + 摘要消息 + 尾部消息

        Args:
            head: 头部消息 (保护)
            summary: 中间消息的摘要文本
            tail: 尾部消息 (保护)

        Returns:
            压缩后的消息列表
        """
        compressed: List[Dict[str, Any]] = list(head)

        # 插入摘要消息
        if summary:
            compressed.append({
                "role": "user",
                "content": summary,
            })

        # 追加尾部消息
        compressed.extend(tail)

        return compressed

    # ------------------------------------------------------------------
    # 工具执行
    # ------------------------------------------------------------------

    def execute_tool(self, name: str, args: Dict[str, Any] | None = None) -> str:
        """执行工具调用。

        包含:
          - 护栏检查 (before_call)
          - 超时保护
          - 输出截断
          - 错误处理
          - 护栏记录 (after_call)

        Args:
            name: 工具名称
            args: 工具参数 (默认为空字典)

        Returns:
            工具执行结果字符串 (成功或错误 JSON)
        """
        args = args or {}
        start_time = time.monotonic()

        # 检查工具是否存在
        entry = self._tools.get(name)
        if entry is None:
            error_result = json.dumps({"error": f"未知工具: {name}"}, ensure_ascii=False)
            self._stats.errors_count += 1
            self._stats.tool_calls_made += 1
            return error_result

        # 护栏检查 (before_call)
        if self.config.enable_guardrails and self._guardrails is not None:
            decision = self._guardrails.before_call(name, args)
            if decision.should_halt:
                self._stats.guardrail_blocks += 1
                return json.dumps({
                    "error": decision.message,
                    "guardrail_action": decision.action,
                }, ensure_ascii=False)

        # 执行工具 (带超时保护)
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(entry.handler, args)
                try:
                    raw_result = future.result(timeout=self.config.tool_timeout)
                except FuturesTimeout:
                    future.cancel()
                    duration_ms = int((time.monotonic() - start_time) * 1000)
                    self._total_tool_duration_ms += duration_ms
                    self._stats.tool_calls_made += 1
                    self._stats.errors_count += 1
                    return json.dumps({
                        "error": f"工具 '{name}' 执行超时 ({self.config.tool_timeout}秒)"
                    }, ensure_ascii=False)

            # 格式化结果
            if raw_result is None:
                content = ""
            elif isinstance(raw_result, str):
                content = raw_result
            elif isinstance(raw_result, (dict, list)):
                content = json.dumps(raw_result, ensure_ascii=False)
            else:
                content = str(raw_result)

            # 输出截断
            content = self._truncate_output(content)

        except Exception as e:
            content = json.dumps({
                "error": f"{type(e).__name__}: {e}"
            }, ensure_ascii=False)
            self._stats.errors_count += 1

        # 更新统计
        duration_ms = int((time.monotonic() - start_time) * 1000)
        self._total_tool_duration_ms += duration_ms
        self._stats.tool_calls_made += 1

        # 护栏记录 (after_call)
        if self.config.enable_guardrails and self._guardrails is not None:
            self._guardrails.after_call(name, args, content)

        return content

    def _truncate_output(self, content: str, max_chars: int = 50000) -> str:
        """截断过长的工具输出。

        Args:
            content: 原始输出内容
            max_chars: 最大字符数

        Returns:
            截断后的内容
        """
        if len(content) <= max_chars:
            return content
        truncated = content[:max_chars]
        truncated += (
            f"\n[输出已截断: 共 {len(content)} 字符, 显示前 {max_chars} 字符]"
        )
        return truncated

    # ------------------------------------------------------------------
    # 单轮对话处理
    # ------------------------------------------------------------------

    def process_turn(
        self,
        user_message: str,
        messages: List[Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        """处理一轮完整的对话。

        整合流程:
          1. 添加用户消息到历史
          2. 工具选择 (根据用户消息匹配可用工具)
          3. 护栏检查
          4. 执行工具调用
          5. 输出管理 (截断/格式化)
          6. 压缩检查 (token 超限则触发压缩)
          7. 更新统计

        Args:
            user_message: 用户输入消息
            messages: 当前消息历史 (可选,为空则新建)

        Returns:
            包含以下键的字典:
              - user_message: 用户消息
              - assistant_response: 代理响应
              - tool_calls: 工具调用列表 (如果触发)
              - tool_results: 工具执行结果列表
              - compressed: 是否触发了压缩
              - compression_stats: 压缩统计 (如果触发)
              - turn_number: 当前轮次序号
              - tokens_estimated: 估算 token 数
        """
        messages = messages or []
        self._stats.turn_count += 1
        turn_number = self._stats.turn_count

        # 检查最大轮数限制
        if turn_number > self.config.max_turns:
            return {
                "user_message": user_message,
                "assistant_response": (
                    f"已达到最大对话轮数限制 ({self.config.max_turns} 轮)。"
                    "请开始新的会话以继续对话。"
                ),
                "tool_calls": [],
                "tool_results": [],
                "compressed": False,
                "turn_number": turn_number,
                "max_turns_reached": True,
            }

        # Step 1: 添加用户消息
        user_msg = {"role": "user", "content": user_message}
        messages.append(user_msg)

        # Step 2: 估算当前 token 数
        current_tokens = self._estimate_tokens(messages)
        self._stats.tokens_used += len(user_message) // 4

        # Step 3: 工具选择 — 根据用户消息中的关键词匹配可用工具
        tool_calls = self._select_tools(user_message)

        # Step 4: 护栏检查 & 执行工具
        tool_results = []
        if tool_calls:
            for tc in tool_calls:
                tname = tc["name"]
                targs = tc.get("arguments", {})

                # 护栏检查
                if self.config.enable_guardrails and self._guardrails is not None:
                    decision = self._guardrails.before_call(tname, targs)
                    if decision.should_halt:
                        self._stats.guardrail_blocks += 1
                        tool_results.append({
                            "name": tname,
                            "content": json.dumps({
                                "error": decision.message,
                                "guardrail_action": decision.action,
                            }, ensure_ascii=False),
                            "blocked": True,
                        })
                        continue

                # 执行工具
                result = self.execute_tool(tname, targs)
                tool_results.append({
                    "name": tname,
                    "content": result,
                    "blocked": False,
                })

        # Step 5: 构建代理响应
        if tool_results:
            assistant_content = ""
            tool_result_messages = []
            for tr in tool_results:
                assistant_content += f"[工具调用: {tr['name']}] "
                if tr.get("blocked"):
                    assistant_content += "(被护栏阻断)\n"
                else:
                    content_preview = tr["content"][:200]
                    assistant_content += f"执行完成\n"
                tool_result_messages.append({
                    "role": "tool",
                    "content": tr["content"],
                    "name": tr["name"],
                })

            # 添加工具结果到消息历史
            messages.extend(tool_result_messages)
        else:
            assistant_content = (
                f"已收到你的消息。"
                f"当前已注册 {self.tool_count()} 个工具可供使用。"
            )

        assistant_msg = {"role": "assistant", "content": assistant_content}
        messages.append(assistant_msg)

        # Step 6: 压缩检查
        compressed = False
        compression_stats = {}
        if self.config.enable_compression:
            new_tokens = self._estimate_tokens(messages)
            threshold = int(self.config.context_length * 0.5)
            if new_tokens > threshold:
                messages, compression_stats = self.compress_conversation(
                    messages, new_tokens
                )
                compressed = compression_stats.get("compressed", False)

        # Step 7: 最终 token 估算
        final_tokens = self._estimate_tokens(messages)

        result = {
            "user_message": user_message,
            "assistant_response": assistant_content,
            "tool_calls": tool_calls,
            "tool_results": tool_results,
            "compressed": compressed,
            "compression_stats": compression_stats,
            "turn_number": turn_number,
            "tokens_estimated": final_tokens,
            "messages": messages,
        }

        self._stats.last_turn_result = {
            "turn_number": turn_number,
            "tool_calls": len(tool_calls),
            "compressed": compressed,
            "tokens": final_tokens,
        }

        return result

    def _select_tools(self, user_message: str) -> List[Dict[str, Any]]:
        """根据用户消息关键词选择匹配的工具。

        简单关键词匹配策略:
          - 检测用户消息中包含的工具相关关键词
          - 返回匹配的工具调用列表

        Args:
            user_message: 用户消息

        Returns:
            工具调用列表,每项包含 name 和 arguments
        """
        if not self._tools:
            return []

        msg_lower = user_message.lower()
        selected: List[Dict[str, Any]] = []

        # 关键词到工具的映射
        keyword_map: Dict[str, str] = {
            "终端": "terminal",
            "命令": "terminal",
            "运行": "terminal",
            "执行": "terminal",
            "read_file": "read_file",
            "读取": "read_file",
            "文件": "read_file",
            "write_file": "write_file",
            "写入": "write_file",
            "写文件": "write_file",
            "搜索": "search_files",
            "search": "search_files",
            "grep": "search_files",
            "补丁": "patch",
            "编辑": "patch",
            "修改": "patch",
            "patch": "patch",
            "网络": "web_search",
            "搜索网络": "web_search",
            "web_search": "web_search",
            "网页": "web_fetch",
            "获取": "web_fetch",
            "web_fetch": "web_fetch",
            "内存": "memory",
            "记忆": "memory",
            "memory": "memory",
        }

        # 记录已选择的工具 (避免重复)
        selected_names: set = set()

        for keyword, tool_name in keyword_map.items():
            if keyword in msg_lower and tool_name in self._tools:
                if tool_name not in selected_names:
                    selected_names.add(tool_name)
                    selected.append({
                        "name": tool_name,
                        "arguments": {"query": user_message[:500]},
                    })

        return selected

    # ------------------------------------------------------------------
    # 统计信息
    # ------------------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        """返回运行时统计信息。

        Returns:
            统计信息字典,包含:
              - turn_count: 对话轮数
              - tool_calls_made: 工具调用次数
              - tokens_used: 使用 token 数 (估算)
              - compression_count: 压缩次数
              - errors_count: 错误次数
              - guardrail_blocks: 护栏阻断次数
              - avg_tool_duration_ms: 平均工具耗时
              - tool_count: 当前注册工具数
              - last_turn_result: 最近一轮结果快照
              - config: 运行配置摘要
        """
        avg_duration = 0.0
        if self._stats.tool_calls_made > 0:
            avg_duration = (
                self._total_tool_duration_ms / self._stats.tool_calls_made
            )

        return {
            "turn_count": self._stats.turn_count,
            "tool_calls_made": self._stats.tool_calls_made,
            "tokens_used": self._stats.tokens_used,
            "compression_count": self._stats.compression_count,
            "errors_count": self._stats.errors_count,
            "guardrail_blocks": self._stats.guardrail_blocks,
            "avg_tool_duration_ms": round(avg_duration, 2),
            "tool_count": self.tool_count(),
            "last_turn_result": self._stats.last_turn_result,
            "config": {
                "model": self.config.model,
                "provider": self.config.provider,
                "context_length": self.config.context_length,
                "max_turns": self.config.max_turns,
                "platform": self._platform,
            },
        }
