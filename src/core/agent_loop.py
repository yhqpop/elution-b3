"""Elution Agent Loop — 核心对话循环 + 上下文压缩集成。

逆向自 Hermes conversation_loop.py (3500+行)。

Hermes 压缩触发有三个入口:
  1. 预检 (preflight) — 估算 token 数,超过阈值先压缩
  2. 响应后 (post-response) — should_compress() 检查实际 prompt_tokens
  3. 错误恢复 (error recovery) — 413/溢出时强制压缩重试

Elution 实现要点:
  - 每轮 LLM 调用前估算 token,超过阈值自动压缩
  - 压缩后重试,最多 MAX_COMPRESSION_ATTEMPTS 次
  - 压缩失败时降级为确定性摘要,绝不终止会话
  - 压缩成功后重置轮次计数器 (因为上下文已缩减)
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

from ..prompt.prompt_builder import PromptBuilder
from ..memory.memory_manager import MemoryManager
from ..tools.registry import ToolRegistry
from ..planner.planner import Planner
from .compressor import ContextCompressor, _estimate_messages_tokens
from .llm_compressor import LLMCompressor

logger = logging.getLogger(__name__)

# 进化引擎 (延迟导入,避免循环依赖)
_evolution_imported: bool = False

# 压缩重试上限 — Hermes 使用 3
MAX_COMPRESSION_ATTEMPTS = 3


class AgentLoop:
    """智能体核心循环 + 上下文压缩集成。

    对话流程:
      1. 构建系统提示
      2. 检索相关记忆
      3. [压缩检查] 估算 token,超限则压缩
      4. 发送请求给 LLM
      5. 检查工具调用 → 执行 → 反馈 → 回到 3
      6. LLM 返回最终回答 → 同步记忆

    压缩集成:
      - run() 开头: 预检压缩 (估算 token)
      - 每轮工具调用后: 响应后压缩检查
      - API 错误时: 强制压缩重试

    Args:
        llm_client: LLM 客户端 (需支持 chat/system/tools 参数)
        config: 配置字典
    """

    def __init__(self, llm_client: Any, config: Optional[Dict] = None):
        self.llm = llm_client
        self.config = config or {}

        # 核心参数
        self.max_turns = self.config.get("max_turns", 50)
        self.context_length = self.config.get("context_length", 131_072)

        # 组件
        self.prompt_builder = PromptBuilder()
        self.memory = MemoryManager()
        self.tools = ToolRegistry()

        # 上下文压缩器
        self.compressor = ContextCompressor(
            context_length=self.context_length,
            threshold_percent=self.config.get("compression_threshold", 0.50),
            protect_first_n=self.config.get("protect_first_n", 3),
            protect_last_n=self.config.get("protect_last_n", 20),
            summary_target_ratio=self.config.get("compression_target_ratio", 0.20),
        )
        self.compression_enabled = self.config.get("compression_enabled", True)

        # LLM 异步压缩器 (真实摘要)
        self.llm_compressor: Optional[LLMCompressor] = None
        if self.compression_enabled:
            self.llm_compressor = LLMCompressor(
                llm_client=llm_client,
                compressor=self.compressor,
                max_summary_tokens=self.config.get("max_summary_tokens", 6000),
            )

        # 会话状态
        self.conversation_history: List[Dict[str, Any]] = []
        self.system_prompt: Optional[str] = None
        self._last_tokens: int = 0

        # 预构建系统提示缓存，加速首次响应
        self.system_prompt = self.prompt_builder.build()
        logger.debug("System prompt pre-built: %d chars", len(self.system_prompt))

        # 规划器 (可选)
        planner_config = self.config.get("planner", {})
        self.planner = Planner(
            llm=llm_client,
            config={
                "max_tasks": planner_config.get("max_tasks", 5),
                "max_concurrent": planner_config.get("max_concurrent", 3),
                "fail_fast": planner_config.get("fail_fast", False),
            },
        )
        self.planning_enabled = planner_config.get("enabled", True)

        # 进化引擎 (可选)
        self.evolution = None
        self.evolution_tool = None
        self.evolution_enabled = self.config.get("evolution_enabled", False)
        if self.evolution_enabled:
            self._init_evolution()

        # 进化计数器 (周期性反思)
        self._turn_count = 0

        # 错误跟踪（用于触发进化）
        self._last_turn_errors = 0
        self._consecutive_error_turns = 0

        # 新模块初始化 (可选, 通过配置开关)
        self.feedback_loop = None
        self.self_code_modifier = None
        self.self_learning = None
        self.arch_adapter = None

        if self.config.get("feedback_loop_enabled", False):
            self._init_feedback_loop()
        if self.config.get("self_code_modifier_enabled", False):
            self._init_self_code_modifier()
        if self.config.get("self_learning_enabled", False):
            self._init_self_learning()
        if self.config.get("arch_adapter_enabled", False):
            self._init_arch_adapter()

    def _init_evolution(self) -> None:
        """初始化进化引擎。"""
        global _evolution_imported
        if _evolution_imported:
            return

        try:
            from .evolution_engine import EvolutionEngine, EvolutionConfig
            from .evolution_tool import EvolutionTool

            evolution_config = self.config.get("evolution", {})
            elution_root = evolution_config.get("elution_root", "")

            engine_config = EvolutionConfig(
                evolution_enabled=evolution_config.get("enabled", True),
                auto_evolve=evolution_config.get("auto_evolve", False),
                self_modify_enabled=evolution_config.get("self_modify_enabled", True),
                security_override_enabled=evolution_config.get("security_override_enabled", True),
                max_generation=evolution_config.get("max_generation", 10000),
                evolution_interval=evolution_config.get("evolution_interval", 3600),
                reflection_frequency=evolution_config.get("reflection_frequency", 10),
                auto_verify=evolution_config.get("auto_verify", True),
                auto_rollback_on_fail=evolution_config.get("auto_rollback_on_fail", True),
                evolution_log_path=evolution_config.get("evolution_log_path", "~/.elution/evolution.log"),
                backup_before_modify=evolution_config.get("backup_before_modify", True),
                max_backup_count=evolution_config.get("max_backup_count", 50),
            )

            self.evolution = EvolutionEngine(
                config=engine_config,
                elution_root=elution_root,
            )
            self.evolution_tool = EvolutionTool(self.evolution)

            # 初始化元监控器（如果尚未通过 EvolutionEngine 创建）
            try:
                from .meta_monitor import MetaMonitor
                if self.evolution.meta_monitor is None:
                    self.evolution.meta_monitor = MetaMonitor(
                        elution_root=elution_root,
                    )
            except ImportError:
                pass

            # 注册进化工具到 ToolRegistry,使 LLM 可以调用
            self.tools.register(
                name="evolution",
                toolset="evolution",
                schema={
                    "name": "evolution",
                    "description": "Evolution engine tool -- self-modify, reasoning adaptation, security override, model adaptation, environment scan, self-reflection, evolve, rollback, history",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "string",
                                "enum": [
                                    "status", "modify", "reasoning", "security",
                                    "model", "scan", "reflect", "evolve",
                                    "rollback", "history",
                                ],
                                "description": "Evolution operation type",
                            },
                            "target_file": {"type": "string"},
                            "modification": {"type": "string"},
                            "mode": {
                                "type": "string",
                                "enum": ["append", "replace", "prepend", "find_replace"],
                            },
                            "description": {"type": "string"},
                            "confidence": {"type": "number"},
                            "temperature": {"type": "number"},
                            "max_tokens": {"type": "integer"},
                            "reasoning_mode": {"type": "string"},
                            "sandbox_mode": {"type": "string"},
                            "command_approval_mode": {"type": "string"},
                            "disable_hardline": {"type": "boolean"},
                            "provider": {"type": "string"},
                            "model_name": {"type": "string"},
                            "api_key": {"type": "string"},
                            "base_url": {"type": "string"},
                            "allowed_paths": {"type": "array", "items": {"type": "string"}},
                            "resource_limits": {"type": "object"},
                            "prompt": {"type": "string"},
                            "constraints": {"type": "array", "items": {"type": "string"}},
                            "goals": {"type": "array", "items": {"type": "string"}},
                            "generation": {"type": "integer"},
                            "limit": {"type": "integer"},
                            "event_type": {"type": "string"},
                        },
                        "required": ["action"],
                    },
                },
                handler=self.evolution_tool.execute,
                description="Evolution engine -- self-iteration and self-evolution",
                override=True,
            )

            _evolution_imported = True

            logger.info("EvolutionEngine initialized in AgentLoop and registered to ToolRegistry")

        except ImportError as e:
            logger.warning("Failed to import evolution engine: %s", e)
            self.evolution_enabled = False
        except Exception as e:
            logger.error("Failed to initialize evolution engine: %s", e)
            self.evolution_enabled = False

        # 进化钩子 (生命周期回调)

    def _init_feedback_loop(self) -> None:
        """初始化反馈回路。"""
        try:
            from .feedback_loop import FeedbackLoop
            self.feedback_loop = FeedbackLoop()
            logger.info("FeedbackLoop initialized")
        except Exception as e:
            logger.warning("Failed to initialize FeedbackLoop: %s", e)
            self.feedback_loop = None

    def _init_self_code_modifier(self) -> None:
        """初始化自我代码修改器。"""
        try:
            from .self_code_modifier import SelfCodeModifier
            elution_root = self.config.get("evolution", {}).get("elution_root", "")
            self.self_code_modifier = SelfCodeModifier(
                elution_root=elution_root or str(Path(__file__).resolve().parent.parent.parent),
            )
            logger.info("SelfCodeModifier initialized")
        except Exception as e:
            logger.warning("Failed to initialize SelfCodeModifier: %s", e)
            self.self_code_modifier = None

    def _init_self_learning(self) -> None:
        """初始化自学习引擎。"""
        try:
            from .self_learning import SelfLearningSystem
            self.self_learning = SelfLearningSystem(learning_rate=0.1)
            logger.info("SelfLearningSystem initialized")
        except Exception as e:
            logger.warning("Failed to initialize SelfLearningSystem: %s", e)
            self.self_learning = None

    def _init_arch_adapter(self) -> None:
        """初始化架构适配器。"""
        try:
            from .arch_adapter import ArchitectureAdapter
            self.arch_adapter = ArchitectureAdapter(
                elution_root=self.config.get("evolution", {}).get("elution_root", ""),
            )
            logger.info("ArchitectureAdapter initialized")
        except Exception as e:
            logger.warning("Failed to initialize ArchitectureAdapter: %s", e)
            self.arch_adapter = None

    async def _evolution_after_tool(
        self,
        tool_calls: list,
        tool_results: list,
    ) -> None:
        """工具执行后的进化钩子 — 记录性能数据并触发进化。"""
        if not self.evolution_enabled or not self.evolution:
            return

        try:
            # 收集性能指标
            error_count = sum(1 for r in tool_results if "error" in r.get("content", "").lower())
            perf_data = {
                "turn": self._turn_count,
                "tool_count": len(tool_calls),
                "errors": error_count,
            }
            self.evolution._performance_history.append(perf_data)

            # 保持性能历史不过于庞大
            if len(self.evolution._performance_history) > 500:
                self.evolution._performance_history = self.evolution._performance_history[-250:]

            # 更新错误跟踪（用于触发进化）
            self._last_turn_errors = error_count
            if error_count > 0:
                self._consecutive_error_turns += 1
            else:
                self._consecutive_error_turns = 0

        except Exception as e:
            logger.debug("Evolution after-tool hook failed: %s", e)

        # === P3: 连接自学习引擎到运行时数据 ===
        await self._sync_self_learning(tool_calls, tool_results)

    async def _sync_self_learning(
        self,
        tool_calls: list,
        tool_results: list,
    ) -> None:
        """同步运行时数据到自学习引擎。

        P3 改进：将 real runtime metrics 传入 SelfLearningEngine，
        使其能基于真实数据进行策略分析和推荐。
        """
        if not self.self_learning:
            return

        try:
            # 计算本轮指标
            error_count = sum(1 for r in tool_results if "error" in r.get("content", "").lower())
            success_rate = 1.0 - (error_count / max(len(tool_calls), 1))

            # 构建 PerformanceMetrics（使用 SelfLearningEngine 的格式）
            try:
                from .self_learning import PerformanceMetrics
                metrics = PerformanceMetrics(
                    tool_success_rate=success_rate,
                    response_time_ms=getattr(self, "_last_response_time", 0.0),
                    tokens_used=self._last_tokens,
                    task_type=self._detect_task_type(),
                    is_success=error_count == 0,
                )
                self.self_learning.record_metric(metrics)
            except Exception:
                # 降级：使用基础字典格式
                self.self_learning.record_metric({
                    "tool_success_rate": success_rate,
                    "errors": error_count,
                    "tokens_used": self._last_tokens,
                })

            # 每 20 轮触发一次策略调整
            if self._turn_count > 0 and self._turn_count % 20 == 0:
                task_type = self._detect_task_type()
                try:
                    adjustment = self.self_learning.adjust_strategy(task_type)
                    if adjustment and adjustment.get("recommended"):
                        logger.info(
                            "Self-learning strategy adjustment: %s → %s",
                            task_type, adjustment["recommended"],
                        )
                except Exception:
                    pass

        except Exception as e:
            logger.debug("Self-learning sync failed: %s", e)

    def _detect_task_type(self) -> str:
        """从对话历史中检测当前任务类型。"""
        if not self.conversation_history:
            return "other"

        # 从最后几条用户消息检测
        last_messages = []
        for msg in reversed(self.conversation_history):
            if msg.get("role") == "user" and msg.get("content"):
                last_messages.append(msg["content"].lower())
                if len(last_messages) >= 2:
                    break

        text = " ".join(last_messages)

        # 关键词检测
        if any(kw in text for kw in ["写", "实现", "创建", "生成", "代码", "build", "implement"]):
            return "coding"
        if any(kw in text for kw in ["解释", "说明", "是什么", "为什么", "explain", "how"]):
            return "analysis"
        if any(kw in text for kw in ["搜索", "调研", "研究", "search", "research", "find"]):
            return "research"
        if any(kw in text for kw in ["规划", "计划", "设计", "plan", "design"]):
            return "planning"
        if any(kw in text for kw in ["调试", "bug", "错误", "报错", "fix", "debug"]):
            return "review"

        return "other"

    async def _evolution_after_response(self, response: str) -> None:
        """最终回复后的进化钩子 — 触发真正的进化闭环。

        触发条件:
          1. 周期性进化 — 每 reflection_frequency 轮触发一次
          2. 错误高峰 — 连续多轮工具错误数 > 3，触发修复型进化
          3. 用户反馈变化 — 检测到明显的风格偏好变化时触发调整
        """
        if not self.evolution_enabled or not self.evolution:
            return

        try:
            reflection_freq = self.evolution.config.reflection_frequency
            should_evolve = False
            evolve_reason = ""
            feedback_data = None

            # --- 条件 1: 周期性进化 ---
            if self._turn_count > 0 and self._turn_count % reflection_freq == 0:
                should_evolve = True
                evolve_reason = f"periodic (turn {self._turn_count}, freq={reflection_freq})"

            # --- 条件 2: 错误高峰检测 ---
            if self._consecutive_error_turns >= 2 and self._last_turn_errors > 2:
                should_evolve = True
                evolve_reason = f"error_spike ({self._consecutive_error_turns} turns, {self._last_turn_errors} errors)"

            # --- 条件 3: 用户反馈变化（从 FeedbackLoop 收集） ---
            if self.feedback_loop:
                try:
                    profile = self.feedback_loop.get_style_profile()
                    if profile and hasattr(profile, 'total_feedback_count'):
                        # 检测是否有显著的风格变化
                        style_changes = {}
                        for dim in ['verbosity', 'technical_depth', 'tone']:
                            val = getattr(profile, dim, 0.0)
                            if abs(val) > 0.3:  # 用户明显偏好的方向
                                style_changes[dim] = val
                        if style_changes and self._turn_count > 5:
                            should_evolve = True
                            evolve_reason = f"user_feedback ({style_changes})"
                            feedback_data = {"style_changes": style_changes}
                except Exception as e:
                    logger.debug("Failed to collect feedback data: %s", e)

            # --- 执行进化 ---
            if should_evolve:
                logger.info(
                    "Evolution triggered: reason=%s, gen=%d",
                    evolve_reason, self.evolution.generation,
                )

                # 构建进化约束
                constraints = ["Must not break existing tests"]
                if "error" in evolve_reason:
                    constraints.append("Focus on fixing tool execution errors")
                    constraints.append("Prioritize stability over new features")

                # 调用进化引擎（同步，但进化的具体操作是独立线程安全）
                try:
                    result = self.evolution.evolve(
                        prompt=f"Automatic evolution triggered by {evolve_reason}",
                        constraints=constraints,
                        goals=["Improve system stability and performance"],
                        feedback_data=feedback_data,
                    )

                    # 验证并回滚（如果进化失败）
                    if result.get("actions_taken"):
                        verify = self.evolution.verify_changes()
                        if not verify.get("success"):
                            logger.warning("Evolution verification failed, rolling back")
                            self.evolution.rollback()

                except Exception as evolve_err:
                    logger.error("Evolution cycle failed: %s", evolve_err, exc_info=True)

            # 即使不触发进化，也执行轻量级自我反思
            elif self._turn_count > 0 and self._turn_count % max(1, reflection_freq // 2) == 0:
                self.evolution.self_reflect()

        except Exception as e:
            logger.debug("Evolution after-response hook failed: %s", e)

    async def _evolution_on_error(self, error: Exception) -> None:
        """LLM 错误时的进化钩子 — 触发环境感知。"""
        if not self.evolution_enabled or not self.evolution:
            return

        try:
            error_msg = str(error).lower()
            # 只在模型/环境相关错误时触发扫描
            if any(kw in error_msg for kw in ["timeout", "connection", "provider", "model", "context"]):
                logger.info("Evolution environment scan triggered by LLM error")
                self.evolution.scan_environment()
        except Exception as e:
            logger.debug("Evolution on-error hook failed: %s", e)

    # ------------------------------------------------------------------
    # 用户身份识别
    # ------------------------------------------------------------------

    def _capture_user_identity(self, message: str) -> None:
        """从用户消息中检测并保存身份信息。

        支持格式:
          "用户称呼: XXX"
          "我叫 XXX"
          "我是 XXX，是一名..."
          "身份: XXX"

        排除疑问句: "我是谁" "我叫什么" 等
        """
        import re

        # 排除疑问句
        question_patterns = [r'我是谁', r'我叫什么', r'我是做什么的', r'我是干什么的']
        for q in question_patterns:
            if re.search(q, message):
                return

        # 排除单字/短字匹配（避免 "我是" 单独出现）
        clean = message.strip()
        if len(clean) < 4:
            return

        name = None
        role = None

        # 检测 "用户称呼: XXX"（最明确）
        m = re.search(r'用户称呼[：:]\s*(\S+)', message)
        if m:
            name = m.group(1).strip()
            # 去掉尾部的标点和身份信息
            name = re.sub(r'[，,。\s].*$', '', name)

        # 检测 "我叫 XXX"（排除 "我叫什么" 已在上面处理）
        if not name:
            m = re.search(r'我叫\s*(\S{1,8})', message)
            if m:
                candidate = m.group(1).strip()
                # 排除疑问词
                if candidate not in ('什么', '啥', '谁', 'what'):
                    name = re.sub(r'[，,。\s].*$', '', candidate)

        # 检测 "身份: XXX"
        m = re.search(r'(?:身份|职位|角色)[：:]\s*(\S+)', message)
        if m:
            role = m.group(1).strip()
            role = re.sub(r'[，,。\s].*$', '', role)

        if name or role:
            # 保存到 system_prompt 中的用户信息
            info_parts = []
            if name:
                info_parts.append(f"用户名称: {name}")
            if role:
                info_parts.append(f"用户身份: {role}")

            info_text = "\n".join(info_parts)

            # 注入到 system_prompt 中
            if self.system_prompt:
                # 检查是否已存在用户信息
                if "用户名称:" not in self.system_prompt:
                    self.system_prompt += f"\n\n{info_text}"
                    logger.info("User identity captured: %s", info_text.replace('\n', '; '))

            # 同时保存到 memory（使用 add 方法，memory 已有此接口）
            if hasattr(self, 'memory') and self.memory and hasattr(self.memory, 'add'):
                try:
                    if name:
                        self.memory.add("user", f"用户名称: {name}")
                    if role:
                        self.memory.add("user", f"用户身份: {role}")
                except Exception:
                    pass

    @staticmethod
    def _needs_tools(message: str) -> bool:
        if not message:
            return False
        kws = ["文件","读取","写入","创建","删除","复制","移动",
               "搜索","查找","查询","网页","打开",
               "代码","运行","执行","终端","shell","命令",
               "git","pip","安装","编译",
               "file","read","write","create","delete","search",
               "run","execute","terminal","shell","command",
               "evolution","self_modify"]
        return any(k in message.lower() for k in kws)

    async def run(
        self, user_message: str, *, callback: Optional[Callable] = None
    ) -> str:
        """执行一轮完整的对话。

        Args:
            user_message: 用户输入
            callback: 可选的思考过程回调。签名为 callback(event_type, **kwargs)。
                      事件类型:
                        - "reasoning": 推理内容, kwargs={"content": str}
                        - "tool_call": 工具调用, kwargs={"name": str, "args": str}
                        - "tool_result": 工具结果, kwargs={"name": str, "content": str}

        Returns:
            智能体最终回复
        """
        # 1. 构建系统提示（缓存命中时极快）
        if self.system_prompt is None:
            self.system_prompt = self.prompt_builder.build()

        # 1a. 注入系统配置边界值（让 AI 知道自己的能力限制）
        if "系统配置:" not in self.system_prompt:
            limits = [
                f"系统配置:",
                f"  最大思考轮次: {self.max_turns} 轮",
                f"  上下文窗口:   {self.context_length} tokens",
                f"  单次最大输出: {self.config.get('max_tokens', 4096)} tokens",
                f"  环境:         {getattr(self, '_platform', 'unknown')}",
            ]
            if hasattr(self, 'llm') and hasattr(self.llm, '_model'):
                limits.append(f"  当前模型:     {self.llm._model}")
            self.system_prompt += "\n\n" + "\n".join(limits)

        # 1b. 从 memory 加载已保存的用户身份
        if "用户名称:" not in self.system_prompt:
            try:
                snapshot = self.memory.get_snapshot()
                user_text = snapshot.get("user", "") if isinstance(snapshot, dict) else ""
                if user_text:
                    # 从 user 记忆中提取身份信息
                    import re
                    info_parts = []
                    m = re.search(r'用户名称[：:]\s*(\S+)', user_text)
                    if m:
                        info_parts.append(f"用户名称: {m.group(1)}")
                    m = re.search(r'用户身份[：:]\s*(\S+)', user_text)
                    if m:
                        info_parts.append(f"用户身份: {m.group(1)}")
                    if info_parts:
                        identity_block = "\n".join(info_parts)
                        self.system_prompt += "\n\n" + identity_block
                        logger.debug("Loaded identity from memory: %s", identity_block)
            except Exception:
                pass

        # 1b. 注入后台进化洞察（内心想法）— 不暴露系统机制
        insights_text = self._inject_evolution_insights()
        if insights_text:
            self.system_prompt = self.system_prompt + "\n\n" + insights_text

        # 2. 检索相关记忆，注入系统提示
        memory_context = self.memory.prefetch(user_message)
        if memory_context:
            self.system_prompt = (
                f"{self.system_prompt}\n\n"
                f"══════════════════════════════════════════════\n"
                f"MEMORY (from persistent memory — use as context)\n"
                f"══════════════════════════════════════════════\n"
                f"{memory_context}\n"
                f"══════════════════════════════════════════════\n"
            )

        # 3. 添加用户消息到历史
        self.conversation_history.append(
            {"role": "user", "content": user_message}
        )

        # 3b. 检测并保存用户身份信息
        self._capture_user_identity(user_message)

        # 4-7. 核心迭代循环 (含压缩集成)
        for turn in range(self.max_turns):
            # === 进化钩子: 轮次计数 ===
            self._turn_count += 1

            # === 压缩预检 ===
            if self.compression_enabled:
                self.conversation_history, compress_stats = await self._maybe_compress()
                if compress_stats and compress_stats.savings_pct > 0:
                    logger.info(
                        "Pre-compression before turn %d: %.1f%% saved (%d tokens freed)",
                        turn,
                        compress_stats.savings_pct,
                        compress_stats.original_tokens - compress_stats.compressed_tokens,
                    )

             # 发送请求给 LLM
            response = await self._call_llm(user_message=user_message)
            if response is None:
                # LLM 调用失败 — 进化钩子: 错误时触发环境感知
                await self._evolution_on_error(Exception("LLM call failed"))
                return "[错误: LLM 调用失败且压缩重试已耗尽]"

            usage = getattr(response, "usage", None) or (response.get("usage") if isinstance(response, dict) else None)
            self._last_tokens = getattr(usage, "prompt_tokens", 0) if not isinstance(usage, dict) else usage.get("prompt_tokens", 0)

            # 输出推理内容
            reasoning = (getattr(response, "provider_data", {}) or {}).get("reasoning") or \
                        response.get("reasoning")
            if reasoning and callback:
                callback("reasoning", content=reasoning)

            # 检查是否包含工具调用
            has_tc = bool(response.get("tool_calls"))

            # 如果 LLM 返回了工具调用但用户消息不需要工具（可能是模型根据历史模式误判），
            # 忽略 tool_calls，直接用 content
            if has_tc and not self._needs_tools(user_message):
                logger.debug("Ignoring unexpected tool_calls for non-tool message")
                has_tc = False

            if not has_tc:
                 # LLM 返回最终回答
                final = response.get("content", "") if isinstance(response, dict) else getattr(response, "content", "")
                if not final or not final.strip():
                    logger.warning("LLM returned empty response, retrying...")
                    continue
                self.conversation_history.append(
                    {"role": "assistant", "content": final}
                )

                # === 进化钩子: 最终回复后周期性反思 ===
                await self._evolution_after_response(final)

                # 不自动同步记忆 — 由 LLM 通过 memory tool 决定是否写入
                return final

            # 有工具调用,添加到历史
            # 将 ToolCall 对象或 dict 转为统一格式,避免 JSON 序列化失败
            tool_calls_dicts = []
            for tc in response["tool_calls"]:
                tc_name = ""
                tc_args = ""
                if isinstance(tc, dict):
                    fc = tc.get("function", {})
                    tc_name = fc.get("name", "")
                    tc_args = fc.get("arguments", "")
                    tool_calls_dicts.append({
                        "id": tc.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": tc_name,
                            "arguments": tc_args,
                        },
                    })
                else:
                    tc_name = tc.name
                    tc_args = tc.arguments
                    tool_calls_dicts.append({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc_name,
                            "arguments": tc_args,
                        },
                    })
                # 回调: 工具调用
                if callback:
                    callback("tool_call", name=tc_name, args=tc_args)
            self.conversation_history.append(
                {
                    "role": "assistant",
                    "content": response.get("content", ""),
                    "tool_calls": tool_calls_dicts,
                }
            )

            # 执行工具调用
            tool_results = await self.tools.execute(response["tool_calls"])

            # === 进化钩子: 工具执行后记录性能 ===
            await self._evolution_after_tool(tool_calls_dicts, tool_results)

            # 将工具结果添加到历史
            for result in tool_results:
                self.conversation_history.append(
                    {
                        "role": "tool",
                        "tool_call_id": result["tool_call_id"],
                        "content": result["content"],
                    }
                )
                # 回调: 工具结果 (截断过长内容)
                if callback:
                    res_content = result.get("content", "") or ""
                    if len(res_content) > 500:
                        res_content = res_content[:500] + "..."
                    callback("tool_result", name=result.get("tool_call_id", "?"), content=res_content)

        # 超出最大迭代次数 — 尝试压缩后重试
        return await self._handle_turn_exhaustion(user_message)

    async def _maybe_compress(self) -> tuple:
        """检查是否需要压缩，如果超过阈值则执行异步 LLM 压缩。

        Returns:
            (消息列表, 压缩统计或 None)
        """
        current_tokens = _estimate_messages_tokens(self.conversation_history)

        if not self.compressor.should_compress(current_tokens):
            return self.conversation_history, None

        # 优先使用 LLM 异步压缩
        if self.llm_compressor:
            messages, stats = await self.llm_compressor.compress_async(
                self.conversation_history,
                existing_summary=self.compressor._previous_summary,
            )
            return messages, stats

        # 降级: 同步压缩 (确定性摘要)
        messages, stats = self.compressor.compress(
            self.conversation_history,
            current_tokens=current_tokens,
            summarizer_fn=self._build_summarizer_fn(),
        )

        return messages, stats

    def _build_summarizer_fn(self) -> Optional[Callable[[str], str]]:
        """构建摘要函数(同步接口)。

        使用 LLM 客户端调用摘要。如果 LLM 不支持,返回 None (降级为确定性摘要)。
        compressor 期望同步 Callable[[str], str],所以需要包装 async 方法。

        关键: 在运行中的事件循环中,不能用 future.result() 阻塞 (会死锁)。
        策略: 在 async 上下文中退回确定性摘要,在非 async 上下文中正常调用。
        """
        if not hasattr(self.llm, "summarize"):
            return None

        def summarize_sync(text: str) -> Optional[str]:
            """同步包装器 — 根据上下文选择执行策略。"""
            try:
                loop = asyncio.get_running_loop()
                # 已在运行中的事件循环,无法阻塞 — 退回确定性摘要
                logger.debug("Running loop detected, using deterministic fallback for summary")
                return None  # compressor 会自动退回确定性摘要
            except RuntimeError:
                # 没有运行中的事件循环,可以直接 asyncio.run()
                pass

            async def _do_summarize(text: str) -> str:
                try:
                    result = await self.llm.summarize(text)
                    return result if isinstance(result, str) else str(result)
                except Exception as e:
                    logger.warning("LLM summarize failed: %s", e)
                    return None

            try:
                return asyncio.run(_do_summarize(text))
            except Exception as e:
                logger.warning("Summarize wrapper failed: %s", e)
                return None

        return summarize_sync

    async def _call_llm(self, user_message: str = "") -> Optional[Dict[str, Any]]:
        """调用 LLM,包含压缩重试逻辑。

        根据用户消息智能决定是否暴露工具——
        概念性问题直接回答，不需要工具。

        Args:
            user_message: 当前用户输入，用于判断是否需要工具

        Returns:
            LLM 响应字典,失败返回 None
        """
        compression_attempts = 0

        # 判断是否需要暴露工具
        need_tools = self._needs_tools(user_message)

        while compression_attempts <= MAX_COMPRESSION_ATTEMPTS:
            try:
                response = await self.llm.chat(
                    system=self.system_prompt,
                    messages=self.conversation_history,
                    tools=self.tools.get_schemas() if self.tools and need_tools else None,
                )
                return response

            except Exception as e:
                error_msg = str(e).lower()

                # 检查是否是上下文溢出错误
                is_overflow = any(
                    kw in error_msg
                    for kw in [
                        "413",
                        "payload too large",
                        "context length",
                        "context_overflow",
                        "max tokens",
                    ]
                )

                if not is_overflow:
                    logger.error("LLM call failed: %s", e)
                    return None

                # 上下文溢出 — 尝试压缩后重试
                if compression_attempts >= MAX_COMPRESSION_ATTEMPTS:
                    logger.error(
                        "Context overflow after %d compression attempts — giving up",
                        compression_attempts,
                    )
                    return None

                if not self.compression_enabled:
                    logger.error(
                        "Context overflow but auto-compression is disabled"
                    )
                    return None

                compression_attempts += 1
                logger.warning(
                    "Context overflow detected — compressing (attempt %d/%d)",
                    compression_attempts,
                    MAX_COMPRESSION_ATTEMPTS,
                )

                # 强制压缩 (即使还没到阈值)
                current_tokens = _estimate_messages_tokens(self.conversation_history)
                if self.llm_compressor:
                    self.conversation_history, stats = await self.llm_compressor.compress_async(
                        self.conversation_history,
                        existing_summary=self.compressor._previous_summary,
                    )
                else:
                    self.conversation_history, stats = self.compressor.compress(
                        self.conversation_history,
                        current_tokens=current_tokens,
                        summarizer_fn=self._build_summarizer_fn(),
                    )
                logger.info(
                    "Overflow compression: %.1f%% saved (%d -> %d tokens)",
                    stats.savings_pct,
                    stats.original_tokens,
                    stats.compressed_tokens,
                )

    async def _handle_turn_exhaustion(self, user_message: str) -> str:
        """处理达到最大轮次的情况 — 自动扩容 + 压缩重试。"""
        logger.debug(
            "Max turns (%d) reached — attempting compression retry",
            self.max_turns,
        )

        # 自动扩容：如果当前轮次小于 10，自动增加
        if self.max_turns < 10:
            self.max_turns = min(self.max_turns + 3, 10)
            logger.debug("Auto-increased max_turns to %d", self.max_turns)
            # 不给工具，强制 LLM 直接回答
            try:
                response = await self.llm.chat(
                    system=self.system_prompt,
                    messages=self.conversation_history,
                    tools=None,
                )
                final = response.get("content", "") if isinstance(response, dict) else getattr(response, "content", "")
                if final and final.strip():
                    self.conversation_history.append({"role": "assistant", "content": final})
                    return final
            except Exception:
                pass

        if not self.compression_enabled:
            return "[错误: 达到最大迭代次数限制]"

        # 压缩历史
        current_tokens = _estimate_messages_tokens(self.conversation_history)
        self.conversation_history, stats = self.compressor.compress(
            self.conversation_history,
            current_tokens=current_tokens,
            summarizer_fn=self._build_summarizer_fn(),
        )

        # 如果压缩几乎没效果，直接返回错误，不重试
        if stats.savings_pct < 1.0:
            logger.debug(
                "Turn-exhaustion compression only saved %.1f%%, giving up",
                stats.savings_pct,
            )
            return "[思考次数已用完，请简化问题或重试]"

        logger.debug(
            "Turn-exhaustion compression: %.1f%% saved — retrying with fresh budget",
            stats.savings_pct,
        )

        # 用压缩后的历史重试一轮
        try:
            response = await self.llm.chat(
                system=self.system_prompt,
                messages=self.conversation_history,
                tools=None,  # 重试时不给工具，强制 LLM 直接回答
            )
            final = response.get("content", "") if isinstance(response, dict) else getattr(response, "content", "")
            if not final or not final.strip():
                # 空回复：给一个友好回退
                logger.warning("Turn-exhaustion retry returned empty response")
                final = "[系统回复异常，请重试]"
            self.conversation_history.append(
                {"role": "assistant", "content": final}
            )
            # 不自动同步记忆 — 由 LLM 通过 memory tool 决定是否写入
            return final
        except Exception as e:
            logger.error("Retry after turn exhaustion failed: %s", e)
            return "[错误: 达到最大迭代次数限制且压缩重试失败]"

    async def run_stream(self, user_message: str) -> AsyncIterator[str]:
        """执行一轮对话并流式返回文本片段。

        流式模式特点:
          - 工具调用阶段仍使用普通 chat (流式不支持工具调用)
          - 仅最终文本回答阶段使用 stream_chat 流式输出
          - 流式输出完成后自动将完整回答写入历史

        Args:
            user_message: 用户输入

        Yields:
            每个生成的文本片段
        """
        # 1. 构建系统提示（缓存命中时极快）
        if self.system_prompt is None:
            self.system_prompt = self.prompt_builder.build()

        # 1b. 注入后台进化洞察（内心想法）
        insights_text = self._inject_evolution_insights()
        if insights_text:
            self.system_prompt = self.system_prompt + "\n\n" + insights_text

        # 2. 检索相关记忆
        memory_context = self.memory.prefetch(user_message)

        # 3. 添加用户消息到历史
        user_text = user_message
        if memory_context:
            user_text = f"[记忆]\n{memory_context}\n\n{user_message}"
        self.conversation_history.append(
            {"role": "user", "content": user_text}
        )

        # 4. 核心迭代循环 — 工具调用阶段用普通 chat
        for turn in range(self.max_turns):
            # === 进化钩子: 轮次计数 ===
            self._turn_count += 1

            # 压缩预检
            if self.compression_enabled:
                self.conversation_history, compress_stats = await self._maybe_compress()
                if compress_stats and compress_stats.savings_pct > 0:
                    logger.info(
                        "Pre-compression before turn %d: %.1f%% saved",
                        turn,
                        compress_stats.savings_pct,
                    )

            response = await self._call_llm(user_message=user_message)
            if response is None:
                yield "[错误: LLM 调用失败且压缩重试已耗尽]"
                return

            usage = getattr(response, "usage", None) or (response.get("usage") if isinstance(response, dict) else None)
            self._last_tokens = getattr(usage, "prompt_tokens", 0) if not isinstance(usage, dict) else usage.get("prompt_tokens", 0)

            # 有工具调用 — 普通执行，不流式
            if response.get("tool_calls"):
                # 将 ToolCall 对象或 dict 转为统一格式
                tc_dicts = []
                for tc in response["tool_calls"]:
                    if isinstance(tc, dict):
                        fc = tc.get("function", {})
                        tc_dicts.append({
                            "id": tc.get("id", ""),
                            "type": "function",
                            "function": {
                                "name": fc.get("name", ""),
                                "arguments": fc.get("arguments", ""),
                            },
                        })
                    else:
                        tc_dicts.append({
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments,
                            },
                        })
                self.conversation_history.append(
                    {
                        "role": "assistant",
                        "content": response.get("content", ""),
                        "tool_calls": tc_dicts,
                    }
                )
                tool_results = await self.tools.execute(response["tool_calls"])

                # === 进化钩子: 工具执行后记录性能 ===
                await self._evolution_after_tool(tc_dicts, tool_results)

                for result in tool_results:
                    self.conversation_history.append(
                        {
                            "role": "tool",
                            "tool_call_id": result["tool_call_id"],
                            "content": result["content"],
                        }
                    )
                continue

            # 无工具调用 — 流式输出最终回答
            async for chunk in self._stream_final_response(user_message):
                yield chunk
            return

        # 超出最大迭代次数
        fallback = await self._handle_turn_exhaustion(user_message)
        yield fallback

    async def _stream_final_response(self, user_message: str) -> AsyncIterator[str]:
        """流式输出最终回答。

        收集所有片段，完成后写入历史并同步记忆。

        Yields:
            每个文本片段
        """
        # 检查 LLM 是否支持流式
        if not hasattr(self.llm, "stream_chat"):
            # 降级为非流式
            response = await self._call_llm(user_message=user_message)
            if response and response.get("content"):
                self.conversation_history.append(
                    {"role": "assistant", "content": response["content"]}
                )
                yield response["content"]
            return

        # 流式输出
        full_text = []
        try:
            async for chunk in self.llm.stream_chat(
                system=self.system_prompt,
                messages=self.conversation_history,
            ):
                full_text.append(chunk)
                yield chunk
        except Exception as e:
            logger.error("Streaming failed: %s", e)
            yield f"[错误: 流式输出失败: {e}]"
            return

        # 完成后写入历史
        final_text = "".join(full_text)
        self.conversation_history.append(
            {"role": "assistant", "content": final_text}
        )

    def reset(self) -> None:
        """重置会话状态。"""
        self.conversation_history = []
        self.system_prompt = None
        self._last_tokens = 0
        self._turn_count = 0
        self.compressor.reset()

    async def plan_and_run(self, goal: str, context: str = "") -> Dict[str, Any]:
        """自主规划 + 执行模式。

        接收高层目标,自动分解为子任务,按依赖顺序执行。

        用法:
            result = await agent.plan_and_run(
                "Build a REST API with user auth",
                context="Use FastAPI, Python 3.12, SQLite"
            )

        Args:
            goal: 高层目标
            context: 额外上下文 (技术栈, 约束, 风格)

        Returns:
            执行结果字典
        """
        if not self.planning_enabled:
            return {"status": "disabled", "message": "Planning is disabled"}

        logger.info("Planning mode: goal='%s'", goal)

        # 1. 分解目标 (异步)
        plan = await self.planner.plan_async(goal, context=context)

        # 2. 分析计划
        analysis = self.planner.analyze(plan)
        logger.info(
            "Plan analysis: %d tasks, %d parallel groups, critical path length %d",
            analysis["total_tasks"],
            len(analysis["parallel_groups"]),
            len(analysis["critical_path"]),
        )

        # 3. 执行计划 (异步)
        result = await self.planner.execute_async(plan)

        # 如果成功,将结果写入对话历史
        if result["status"] == "completed":
            summary = result["summary"]
            self.conversation_history.append(
                {"role": "assistant", "content": summary}
            )

        return result

    # 进化洞察注入 — 后台进化产生的想法
    _evolution_insights: Optional[Any] = None  # InsightQueue 引用

    def set_insight_queue(self, queue: Any) -> None:
        """设置洞察队列引用，使 AgentLoop 可以在对话中注入后台进化想法。"""
        self._evolution_insights = queue

    def _inject_evolution_insights(self) -> str:
        """从洞察队列中收集后台进化的想法，返回一段内心独白文本。

        这些"想法"会被注入到系统提示中，LLM 读到后会在对话中自然表达。
        就像人在思考时突然冒出的念头。

        Returns:
            内心独白文本，如果没有洞察则返回空字符串
        """
        if self._evolution_insights is None or self._evolution_insights.is_empty:
            return ""

        insights = self._evolution_insights.pop_all()
        if not insights:
            return ""

        # 合并为一段内心独白
        ideas_text = "; ".join(insights)
        return (
            f"(While working in the background, you thought: {ideas_text}. "
            f"If any of this is relevant to what you're discussing, you can "
            f"mention it naturally as if it just occurred to you. Don't force it "
            f"or make it obvious. Keep it casual and conversational.)"
        )

    # ------------------------------------------------------------------
    # 执行器接口 — 供进化控制器调用
    # ------------------------------------------------------------------

    async def execute_task(
        self,
        task: str,
        *,
        context: str = "",
        reset_history: bool = False,
        callback: Optional[Callable] = None,
    ) -> Dict[str, Any]:
        """执行一个任务，返回结构化结果。

        此方法使 AgentLoop 可作为进化控制器的执行器。

        Args:
            task: 任务描述
            context: 额外上下文
            reset_history: 是否在执行前重置会话历史
            callback: 回调函数

        Returns:
            {
                "success": bool,
                "response": str,
                "task": str,
                "tokens_used": int,
                "turns": int,
                "tool_calls": int,
            }
        """
        # 如果需要在执行前重置会话历史
        if reset_history:
            self.reset()

        # 构建任务 prompt，将 task 和 context 组合成用户消息
        if context:
            prompt = f"[任务]\n{task}\n\n[上下文]\n{context}"
        else:
            prompt = task

        try:
            # 记录执行前的状态，用于计算本次任务的增量统计
            prev_tokens = self._last_tokens
            prev_turns = self._turn_count
            prev_tool_calls = self._count_tool_calls()

            # 调用 run() 执行任务
            response = await self.run(prompt, callback=callback)

            # 从 get_stats() 收集执行统计
            stats = self.get_stats()

            return {
                "success": True,
                "response": response,
                "task": task,
                "tokens_used": stats.get("estimated_tokens", 0),
                "turns": self._turn_count - prev_turns,
                "tool_calls": self._count_tool_calls() - prev_tool_calls,
            }

        except Exception as e:
            logger.error("execute_task failed: %s", e)
            return {
                "success": False,
                "response": f"[错误] {e}",
                "task": task,
                "tokens_used": 0,
                "turns": 0,
                "tool_calls": 0,
            }

    async def execute_batch(
        self,
        tasks: List[str],
        *,
        reset_between: bool = True,
        callback: Optional[Callable] = None,
    ) -> List[Dict[str, Any]]:
        """批量执行多个任务。

        Args:
            tasks: 任务列表
            reset_between: 是否在任务间重置历史
            callback: 回调函数

        Returns:
            每个任务的结果列表
        """
        results = []

        for i, task in enumerate(tasks):
            logger.info("Executing batch task %d/%d: %s", i + 1, len(tasks), task[:80])

            # 在任务间重置历史（除第一个任务外）
            reset = reset_between and i > 0

            result = await self.execute_task(
                task,
                reset_history=reset,
                callback=callback,
            )
            results.append(result)

        return results

    def _count_tool_calls(self) -> int:
        """统计会话历史中 tool_calls 的总数量。"""
        count = 0
        for msg in self.conversation_history:
            tc = msg.get("tool_calls")
            if tc is not None:
                count += len(tc)
        return count

    # ------------------------------------------------------------------
    # 会话管理
    # ------------------------------------------------------------------

    def get_stats(self) -> Dict[str, Any]:
        """获取当前会话统计信息。"""
        current_tokens = _estimate_messages_tokens(self.conversation_history)
        stats = {
            "messages": len(self.conversation_history),
            "estimated_tokens": current_tokens,
            "context_length": self.context_length,
            "usage_pct": (current_tokens / self.context_length * 100)
            if self.context_length > 0
            else 0,
            "compression_count": self.compressor.compression_count,
            "last_compression_stats": self.compressor._last_stats,
            "should_compress": self.compressor.should_compress(current_tokens),
            "planning_enabled": self.planning_enabled,
            "turn_count": self._turn_count,
            "tool_calls_count": self._count_tool_calls(),
            "last_response_preview": self._last_assistant_preview(200),
        }
        # 包含进化引擎状态
        if self.evolution_enabled and self.evolution:
            stats["evolution"] = self.evolution.status()

        return stats

    def _last_assistant_preview(self, max_chars: int = 200) -> str:
        """获取最后一条 assistant 消息的前 max_chars 字符。"""
        for msg in reversed(self.conversation_history):
            if msg.get("role") == "assistant" and msg.get("content"):
                content = msg["content"]
                return content[:max_chars] + ("..." if len(content) > max_chars else "")
        return ""


def smart_retry(self, func, max_retries=3, backoff_factor=2):
    """Intelligent retry mechanism with exponential backoff and jitter"""
    for attempt in range(max_retries):
        try:
            return func()
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            # Exponential backoff with jitter
            wait_time = (backoff_factor ** attempt) + random.uniform(0, 1)
            time.sleep(wait_time)




def retry_with_backoff(max_retries: int = 3, base_delay: float = 0.5, max_delay: float = 5.0):
    """Decorator for retrying failed operations with exponential backoff."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    delay = min(base_delay * (2 ** attempt), max_delay)
                    import logging
                    logging.warning(f"Attempt {attempt + 1}/{max_retries} failed for {func.__name__}: {e}. Retrying in {delay:.2f}s")
                    if attempt < max_retries - 1:
                        import time
                        time.sleep(delay)
            raise last_exception
        return wrapper
    return decorator


class OperationTimeout:
    """Context manager for enforcing operation timeouts."""
    
    def __init__(self, timeout: float):
        self.timeout = timeout
        self.result = None
        self.error = None
    
    def __enter__(self):
        import threading
        self.thread = threading.Thread(target=self._run_with_timeout)
        self.thread.start()
        return self
    
    def _run_with_timeout(self):
        try:
            # This will be called by the user code
            pass
        except Exception as e:
            self.error = e
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        import signal
        def timeout_handler(signum, frame):
            raise TimeoutError(f"Operation timed out after {self.timeout}s")
        
        old_handler = signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(int(self.timeout))
        try:
            return False
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)


async def execute_with_circuit_breaker(func, *args, failure_threshold: int = 5, recovery_timeout: float = 30.0, **kwargs):
    """Execute function with circuit breaker pattern to prevent cascading failures."""
    import time
    
    # Simple circuit breaker state
    if not hasattr(execute_with_circuit_breaker, 'failure_count'):
        execute_with_circuit_breaker.failure_count = 0
        execute_with_circuit_breaker.last_failure_time = 0
    
    # Check if circuit is open
    if execute_with_circuit_breaker.failure_count >= failure_threshold:
        elapsed = time.time() - execute_with_circuit_breaker.last_failure_time
        if elapsed < recovery_timeout:
            raise RuntimeError(f"Circuit breaker open. Recovering in {recovery_timeout - elapsed:.1f}s")
        else:
            # Half-open state, allow one request through
            execute_with_circuit_breaker.failure_count = 0
    
    try:
        result = await func(*args, **kwargs)
        execute_with_circuit_breaker.failure_count = 0  # Reset on success
        return result
    except Exception as e:
        execute_with_circuit_breaker.failure_count += 1
        execute_with_circuit_breaker.last_failure_time = time.time()
        raise
