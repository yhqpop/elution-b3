"""Elution 进化控制器 — 进化引擎的主循环控制器。

作为 Elution 的核心控制器，进化引擎包含两种运行模式：
1. 交互模式 — 用户驱动，等待用户输入后执行 AgentLoop
2. 自主模式 — 自主进化，定时触发进化循环

设计哲学：
  进化引擎是 Elution 的核心 — 它能修改 Elution 的任何部分，
  包括它自己。所有变更通过进化日志持久化，可追溯可回滚。

两种模式的切换：
  - 启动时通过 CLI 参数选择默认模式
  - 运行时通过内置命令切换模式
  - 自主模式下仍可接收用户输入（中断式）
"""

from __future__ import annotations

import asyncio
import enum
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


# ============================================================================
# 运行模式
# ============================================================================

class EvolutionMode(enum.Enum):
    """进化引擎运行模式。"""
    INTERACTIVE = "interactive"  # 交互模式 — 用户驱动
    AUTONOMOUS = "autonomous"   # 自主模式 — 自主进化


# ============================================================================
# 进化控制器配置
# ============================================================================

class EvolutionControllerConfig:
    """进化控制器配置。

    Args:
        mode: 运行模式（交互/自主）
        evolution_interval: 自主模式下的进化间隔（秒）
        max_evolution_cycles: 自主模式下的最大进化周期数
        genesis_mode: 是否启用 Genesis 阶段（冷启动）
        auto_reflect: 是否自动定期反思
        reflect_frequency: 每 N 次进化后反思
        elution_root: Elution 项目根目录
        log_path: 进化日志路径
        backup_dir: 备份目录
    """

    def __init__(
        self,
        mode: EvolutionMode = EvolutionMode.INTERACTIVE,
        evolution_interval: int = 3600,
        max_evolution_cycles: int = 10000,
        genesis_mode: bool = True,
        auto_reflect: bool = True,
        reflect_frequency: int = 10,
        elution_root: str = "",
        log_path: str = "~/.elution/evolution.log",
        backup_dir: str = "~/.elution/backups",
        **kwargs,
    ):
        self.mode = mode
        self.evolution_interval = evolution_interval
        self.max_evolution_cycles = max_evolution_cycles
        self.genesis_mode = genesis_mode
        self.auto_reflect = auto_reflect
        self.reflect_frequency = reflect_frequency
        self.elution_root = elution_root or str(Path(__file__).resolve().parent.parent.parent)
        self.log_path = os.path.expanduser(log_path)
        self.backup_dir = os.path.expanduser(backup_dir)
        self._extra = kwargs  # 额外配置传递给进化引擎

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典。"""
        return {
            "mode": self.mode.value,
            "evolution_interval": self.evolution_interval,
            "max_evolution_cycles": self.max_evolution_cycles,
            "genesis_mode": self.genesis_mode,
            "auto_reflect": self.auto_reflect,
            "reflect_frequency": self.reflect_frequency,
            "elution_root": self.elution_root,
            "log_path": self.log_path,
            "backup_dir": self.backup_dir,
        }


# ============================================================================
# 进化控制器
# ============================================================================

class EvolutionController:
    """Elution 进化控制器 — 主循环控制器。

    作为 Elution 的核心入口，进化控制器负责：
    1. 管理进化引擎的生命周期
    2. 控制 AgentLoop 作为执行器
    3. 在交互模式和自主模式间切换
    4. 处理 Genesis 阶段（冷启动）

    生命周期：
        init() → genesis() → run(mode) → shutdown()

    Args:
        config: 进化控制器配置
        llm_client: LLM 客户端
        agent_config: AgentLoop 配置字典
    """

    def __init__(
        self,
        config: Optional[EvolutionControllerConfig] = None,
        llm_client: Any = None,
        agent_config: Optional[Dict[str, Any]] = None,
    ):
        self.config = config or EvolutionControllerConfig()
        self.llm = llm_client
        self.agent_config = agent_config or {}

        # 运行状态
        self._running = False
        self._mode: EvolutionMode = self.config.mode
        self._cycle_count = 0
        self._evolution: Optional[Any] = None
        self._agent_loop: Optional[Any] = None
        self._genesis_completed = False
        self._genesis_data: List[Dict[str, Any]] = []

        # 回调
        self._on_mode_change: Optional[Callable] = None
        self._on_evolution: Optional[Callable] = None
        self._on_error: Optional[Callable] = None

        # 后台静默进化（独立线程，不干扰前台交互）
        self._background_evolution: Optional[Any] = None
        self._insight_filter: Optional[Any] = None
        self._insight_queue: Optional[Any] = None

        logger.info(
            "EvolutionController initialized: mode=%s, interval=%ds, "
            "elution_root=%s, genesis=%s",
            self._mode.value,
            self.config.evolution_interval,
            self.config.elution_root,
            self.config.genesis_mode,
        )

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    def init_evolution_engine(self) -> None:
        """初始化进化引擎。"""
        if self._evolution is not None:
            return

        try:
            from .evolution_engine import EvolutionEngine, EvolutionConfig

            engine_config = EvolutionConfig(
                evolution_enabled=True,
                auto_evolve=False,  # 由控制器管理
                self_modify_enabled=True,
                security_override_enabled=True,
                max_generation=self.config.max_evolution_cycles,
                evolution_interval=self.config.evolution_interval,
                reflection_frequency=self.config.reflect_frequency,
                auto_verify=True,
                auto_rollback_on_fail=True,
                evolution_log_path=self.config.log_path,
                backup_before_modify=True,
                max_backup_count=50,
                **self.config._extra,
            )

            self._evolution = EvolutionEngine(
                config=engine_config,
                elution_root=self.config.elution_root,
                llm=self.llm,  # 直接传 LLM，让进化引擎能用 LLM 做决策
            )

            logger.info(
                "EvolutionEngine initialized: gen=%d, log=%s",
                self._evolution.generation,
                self.config.log_path,
            )
        except Exception as e:
            logger.error("Failed to initialize EvolutionEngine: %s", e, exc_info=True)
            raise

    def init_agent_loop(self) -> None:
        """初始化 AgentLoop 作为执行器。"""
        if self._agent_loop is not None:
            return

        try:
            from .agent_loop import AgentLoop

            agent_cfg = self.agent_config.copy()
            agent_cfg.setdefault("max_turns", 5)
            agent_cfg.setdefault("context_length", 131072)
            agent_cfg.setdefault("compression_enabled", True)
            agent_cfg.setdefault("compression_threshold", 0.50)

            # 进化引擎相关配置
            agent_cfg.setdefault("evolution_enabled", True)
            agent_cfg["evolution"] = {
                "enabled": True,
                "elution_root": self.config.elution_root,
            }

            self._agent_loop = AgentLoop(
                llm_client=self.llm,
                config=agent_cfg,
            )

            # 注入进化引擎引用
            if self._evolution:
                self._agent_loop.evolution = self._evolution

            # 注入洞察队列 — 后台进化成果通过此队列注入 LLM 系统提示
            if self._insight_queue:
                self._agent_loop.set_insight_queue(self._insight_queue)

            logger.info("AgentLoop initialized as executor for EvolutionController")
        except Exception as e:
            logger.error("Failed to initialize AgentLoop: %s", e, exc_info=True)
            raise

    # ------------------------------------------------------------------
    # Genesis 阶段（冷启动）
    # ------------------------------------------------------------------

    async def genesis(self, prompt: str = "Initialize and assess the Elution system.") -> Dict[str, Any]:
        """执行 Genesis 阶段 — 首次启动时的初始化。

        Genesis 阶段是进化引擎的"创世"过程：
        1. 运行 AgentLoop 收集初始数据
        2. 扫描环境
        3. 建立进化基线
        4. 生成初始进化计划

        Args:
            prompt: Genesis 阶段的初始 prompt

        Returns:
            Genesis 阶段的结果数据
        """
        if not self.config.genesis_mode:
            self._genesis_completed = True
            return {"skipped": True, "reason": "Genesis mode disabled"}

        if self._genesis_completed:
            return {"skipped": True, "reason": "Genesis already completed"}

        logger.debug("=== GENESIS PHASE START ===")

        # 确保组件已初始化
        self.init_evolution_engine()
        self.init_agent_loop()

        result = {
            "phase": "genesis",
            "timestamp": time.time(),
            "actions": [],
        }

        try:
            # 1. 环境扫描
            if self._evolution:
                env_info = self._evolution.scan_environment()
                result["environment"] = env_info
                result["actions"].append({"action": "env_scan", "status": "completed"})
                logger.debug("Genesis: environment scan completed")

            # 2. 运行初始对话收集数据（使用独立隔离的对话历史）
            if self._agent_loop:
                # 保存用户对话历史，Genesis 使用隔离的副本
                saved_history = list(getattr(self._agent_loop, 'conversation_history', []))
                self._agent_loop.conversation_history = []
                try:
                    response = await self._agent_loop.run(prompt)
                finally:
                    # 恢复用户对话历史
                    self._agent_loop.conversation_history = saved_history
                self._genesis_data.append({
                    "prompt": prompt,
                    "response": response,
                    "turn": 1,
                })
                result["actions"].append({"action": "initial_conversation", "status": "completed"})
                logger.debug("Genesis: initial conversation completed")

            # 3. 建立进化基线
            if self._evolution:
                baseline = self._evolution.self_reflect()
                result["baseline"] = baseline
                result["actions"].append({"action": "baseline_reflection", "status": "completed"})
                logger.debug("Genesis: baseline reflection completed")

            self._genesis_completed = True
            result["status"] = "completed"
            logger.debug("=== GENESIS PHASE COMPLETE ===")

        except Exception as e:
            result["status"] = "error"
            result["error"] = str(e)
            logger.error("Genesis phase failed: %s", e, exc_info=True)

        return result

    # ------------------------------------------------------------------
    # 模式管理
    # ------------------------------------------------------------------

    @property
    def mode(self) -> EvolutionMode:
        """当前运行模式。"""
        return self._mode

    @property
    def is_running(self) -> bool:
        """是否正在运行。"""
        return self._running

    def set_mode(self, mode: EvolutionMode) -> Dict[str, Any]:
        """切换运行模式。

        Args:
            mode: 目标模式

        Returns:
            切换结果
        """
        if self._running and self._mode == mode:
            return {"success": True, "message": f"Already in {mode.value} mode"}

        old_mode = self._mode
        self._mode = mode

        # 如果从自主模式切换到交互模式，停止后台进化
        if old_mode == EvolutionMode.AUTONOMOUS and mode == EvolutionMode.INTERACTIVE:
            if self._evolution:
                self._evolution.stop_auto_evolve()

        # 回调
        if self._on_mode_change:
            self._on_mode_change(old_mode, mode)

        logger.info("Mode changed: %s → %s", old_mode.value, mode.value)
        return {
            "success": True,
            "old_mode": old_mode.value,
            "new_mode": mode.value,
        }

    def on_mode_change(self, callback: Callable) -> None:
        """注册模式切换回调。"""
        self._on_mode_change = callback

    def on_evolution(self, callback: Callable) -> None:
        """注册进化回调。"""
        self._on_evolution = callback

    def on_error(self, callback: Callable) -> None:
        """注册错误回调。"""
        self._on_error = callback

    # ------------------------------------------------------------------
    # 交互模式
    # ------------------------------------------------------------------

    async def run_interactive(
        self,
        stream: bool = False,
        enhanced: bool = False,
        on_exit: Optional[Callable] = None,
    ) -> None:
        """运行交互模式主循环。

        交互模式下，进化引擎等待用户输入，通过 AgentLoop 执行对话。
        同时后台静默运行进化循环——像人的潜意识，不打扰对话。
        有进化成果时，在用户对话间隙自然反馈。

        Args:
            stream: 是否使用流式输出
            enhanced: 是否启用 CLI 增强功能
            on_exit: 退出时的回调
        """
        logger.info("Starting INTERACTIVE mode with background evolution")
        self._running = True
        self._mode = EvolutionMode.INTERACTIVE

        # 确保组件已初始化
        self.init_evolution_engine()
        self.init_agent_loop()

        # Genesis 阶段 — 仅做环境扫描，不调 LLM
        if not self._genesis_completed and self.config.genesis_mode:
            try:
                if self._evolution:
                    self._evolution.scan_environment()
            except Exception:
                pass
            self._genesis_completed = True
        else:
            self._genesis_completed = True

        # 后台进化由用户通过 /bg 启动，不自动开启

        # 将洞察队列连接到 AgentLoop — 后台进化成果注入 LLM 系统提示
        if self._insight_queue and self._agent_loop:
            self._agent_loop.set_insight_queue(self._insight_queue)

        # 运行增强的 REPL（带进化反馈）
        await self._run_interactive_repl(
            stream=stream,
            enhanced=enhanced,
        )

        # 停止后台进化
        self.stop_background_evolution()

        self._running = False
        if on_exit:
            on_exit()

    async def _run_interactive_repl(
        self,
        stream: bool = False,
        enhanced: bool = False,
    ) -> None:
        """带进化反馈的 REPL 主循环。

        每轮对话结束后，检查后台进化是否有有价值的洞察，
        有的话以自然语言形式告知用户。
        """
        from ..repl import handle_command, interactive_repl as repl_interactive

        mode_label = "流式" if stream else "普通"
        formatter = None

        if enhanced:
            from src.cli.ansi_color import AnsiColor
            from src.cli.completer import CLICompleter
            from src.cli.history import CLIHistory
            from src.cli.progress import Spinner
            from src.cli.formatter import OutputFormatter

            ac = AnsiColor()
            completer = CLICompleter()
            history = CLIHistory()
            spinner = Spinner(message="思考中", disabled=ac.disabled)
            formatter = OutputFormatter(use_color=not ac.disabled)

            # 主动引擎 — 让 Elution 主动发起对话
            try:
                from src.core.proactive_engine import ProactiveEngine
                _proactive = ProactiveEngine(
                    evolution_engine=self._evolution if hasattr(self, '_evolution') else None,
                    cooldown=15.0,
                    min_idle_time=8.0,
                    min_conversations_between=1,
                )
            except Exception:
                _proactive = None

            import readline
            readline.set_completer(completer.readline_complete)
            readline.parse_and_bind("tab: complete")
            history.setup_readline()
        else:
            ac = None
            completer = None
            history = None
            spinner = None

        # 欢迎横幅
        if enhanced and ac:
            banner_lines = [
                "=" * 60,
                ac.bold(ac.cyan("Elution AI 智能体")),
                ac.dim(f" — 交互式 REPL ({mode_label}模式) [增强版]"),
                ac.dim("输入 /help 查看命令，/exit 退出"),
                ac.dim("进化引擎后台初始化中…"),
                "=" * 60,
            ]
            print("\n".join(banner_lines))
        else:
            print("=" * 60)
            print("Elution AI 智能体 — 交互式 REPL")
            print("输入 /help 查看命令  /exit 退出")
            print("进化引擎后台初始化中…")
            print("=" * 60)

        try:
            while True:
                # 每轮对话前检查进化洞察
                self._show_pending_insights(formatter, enhanced, ac)

                # 主动引擎：检查是否有值得主动说的事
                if enhanced and ac and _proactive is not None:
                    try:
                        event = _proactive.check()
                        if event:
                            print()
                            if hasattr(ac, 'dim'):
                                print(ac.dim("╌" * 30))
                            msg = _proactive.format_event(event, ansi_color=ac if enhanced else None)
                            print(msg)
                            if hasattr(ac, 'dim'):
                                print(ac.dim("╌" * 30))
                    except Exception:
                        pass

                try:
                    if enhanced and ac:
                        prompt_text = ac.cyan(ac.bold("\n>>> "))
                    else:
                        prompt_text = "\n>>> "
                    user_input = input(prompt_text).strip()
                except (EOFError, KeyboardInterrupt):
                    # Ctrl+C 在输入阶段：取消当前输入，不退出程序
                    # 连续按两次则退出
                    if hasattr(_proactive, '_interrupt_count'):
                        _proactive._interrupt_count += 1
                    elif _proactive is not None:
                        _proactive._interrupt_count = 1
                    else:
                        print("\n[系统] 再见！")
                        break
                    if _proactive is not None and _proactive._interrupt_count >= 2:
                        print("\n[系统] 再见！")
                        break
                    print("\n[系统] 按两次 Ctrl+C 退出，继续输入即可")
                    continue

                if not user_input:
                    continue

                # 通知主动引擎有用户输入
                if _proactive is not None:
                    _proactive.on_user_input()

                if history:
                    history.add(user_input)

                # 序号选择 — 检查是否在回应主动引擎的选项
                if _proactive is not None and user_input.isdigit():
                    cmd = _proactive.handle_selection(int(user_input))
                    if cmd:
                        if cmd.startswith("/"):
                            result = handle_command(cmd, self._agent_loop, formatter, controller=self)
                            if result is None:
                                break
                            print(result)
                            continue
                        elif cmd:
                            user_input = cmd
                        elif not cmd:
                            continue

                # 内置命令
                if user_input.startswith("/"):
                    result = handle_command(user_input, self._agent_loop, formatter, controller=self)
                    if result is None:
                        if enhanced and ac:
                            print(ac.green("[系统] 再见！"))
                        else:
                            print("[系统] 再见！")
                        break
                    print(result)
                    continue

                # 思考中动画
                if spinner:
                    spinner.start("思考中")

                def thinking_callback(event_type, **kwargs):
                    """工具调用过程实时反馈，不让用户空等。"""
                    if spinner:
                        spinner.stop()
                    if event_type == "tool_call":
                        name = kwargs.get("name", "?")
                        args = kwargs.get("args", "")
                        # 精简参数显示
                        if len(args) > 60:
                            args = args[:60] + "..."
                        print(f"\r🔧 正在使用 {name}({args})...  ", end="", flush=True)
                    elif event_type == "tool_result":
                        name = kwargs.get("name", "?")
                        content = kwargs.get("content", "")
                        if len(content) > 40:
                            content = content[:40] + "..."
                        print(f"\r✅ {name} 返回: {content}  ", flush=True)
                    elif event_type == "reasoning":
                        content = kwargs.get("content", "")
                        if content:
                            # 显示推理过程第一行
                            first_line = content.split("\n")[0][:80]
                            print(f"\r💭 {first_line}...  ", end="", flush=True)

                try:
                    if stream:
                        if spinner:
                            spinner.stop()
                        from ..repl import _run_stream
                        await _run_stream(self._agent_loop, user_input, formatter=formatter)
                    else:
                        response = await self._agent_loop.run(user_input, callback=thinking_callback)
                        if spinner:
                            spinner.stop()
                        print()
                        # 自然呼吸延迟
                        import random
                        breathing = random.uniform(0.3, 1.0)
                        import time as _time
                        _time.sleep(breathing)
                        if formatter:
                            print(formatter.assistant_message(response))
                        else:
                            print(response)

                        # === 注册 LLM 回复中的选项 ===
                        if _proactive is not None:
                            try:
                                _proactive.register_llm_options(response)
                            except Exception:
                                pass

                        # === 主动建议 ===
                        try:
                            from ..core.suggestion import get_suggestion_engine
                            se = get_suggestion_engine()
                            ctx = {
                                "evolution_running": getattr(self, '_background_evolution', None) is not None,
                            }
                            tip = se.analyze_and_suggest(user_input, response, ctx)
                            if tip:
                                print()
                                print(tip)
                        except Exception:
                            pass
                except (KeyboardInterrupt, asyncio.CancelledError):
                    if spinner:
                        spinner.fail("已中断")
                    # 重置中断计数：asyncio 中一次 Ctrl+C 可能触发两次中断
                    if _proactive is not None:
                        _proactive._interrupt_count = 0
                except Exception as e:
                    if spinner:
                        spinner.stop()
                    if formatter:
                        print(formatter.error_message(str(e)))
                    else:
                        print(f"\n[错误] {e}")
                    import logging
                    logging.getLogger(__name__).exception("智能体执行出错")
        except Exception as e:
            logger.error("Interactive mode error: %s", e, exc_info=True)
            if self._on_error:
                self._on_error(e)

    # ------------------------------------------------------------------
    # 自主模式
    # ------------------------------------------------------------------

    async def run_autonomous(
        self,
        prompt: str = "Evolve and improve the Elution system.",
        constraints: Optional[List[str]] = None,
        goals: Optional[List[str]] = None,
        interval: Optional[int] = None,
        max_cycles: Optional[int] = None,
    ) -> Dict[str, Any]:
        """运行自主模式主循环。

        自主模式下，进化引擎自主运行进化循环：
        1. 环境感知
        2. 自我反思
        3. 进化决策（LLM 驱动）
        4. 执行进化动作
        5. 验证与回滚

        Args:
            prompt: 进化方向描述
            constraints: 进化约束
            goals: 进化目标
            interval: 进化间隔（秒）
            max_cycles: 最大进化周期数

        Returns:
            进化循环的结果
        """
        logger.info("Starting AUTONOMOUS mode")
        self._running = True
        self._mode = EvolutionMode.AUTONOMOUS

        # 确保组件已初始化
        self.init_evolution_engine()
        self.init_agent_loop()

        # 执行 Genesis 阶段
        if not self._genesis_completed:
            await self.genesis()

        interval = interval or self.config.evolution_interval
        max_cycles = max_cycles or self.config.max_evolution_cycles

        result = {
            "mode": "autonomous",
            "start_time": time.time(),
            "cycles": [],
            "total_evolutions": 0,
            "errors": [],
        }

        try:
            for cycle in range(max_cycles):
                if not self._running:
                    result["status"] = "stopped"
                    break

                self._cycle_count += 1
                cycle_result = await self._evolution_cycle(
                    prompt=prompt,
                    constraints=constraints,
                    goals=goals,
                    cycle=cycle + 1,
                    silent=True,
                )

                result["cycles"].append(cycle_result)
                result["total_evolutions"] = self._evolution.generation if self._evolution else 0

                if not cycle_result.get("success"):
                    result["errors"].append({
                        "cycle": cycle + 1,
                        "error": cycle_result.get("error", "unknown"),
                    })

                # 进化回调
                if self._on_evolution:
                    self._on_evolution(cycle_result)

                # 等待下一个周期（可中断）
                logger.info(
                    "Autonomous cycle %d complete. Next in %ds (gen=%d)",
                    cycle + 1,
                    interval,
                    self._evolution.generation if self._evolution else 0,
                )

                # 可中断的等待
                for _ in range(interval):
                    if not self._running:
                        result["status"] = "stopped"
                        break
                    await asyncio.sleep(1)

            result["status"] = "completed" if self._running else "stopped"
            result["end_time"] = time.time()
            result["elapsed_seconds"] = result["end_time"] - result["start_time"]

        except Exception as e:
            result["status"] = "error"
            result["error"] = str(e)
            logger.error("Autonomous mode error: %s", e, exc_info=True)
            if self._on_error:
                self._on_error(e)
        finally:
            self._running = False

        return result

    async def _evolution_cycle(
        self,
        prompt: str,
        constraints: Optional[List[str]],
        goals: Optional[List[str]],
        cycle: int,
        silent: bool = True,
    ) -> Dict[str, Any]:
        """执行一次进化周期。

        Args:
            prompt: 进化方向
            constraints: 约束
            goals: 目标
            cycle: 周期编号
            silent: 是否静默（默认 True，后台进化时不打扰用户）

        Returns:
            周期结果
        """
        result = {
            "cycle": cycle,
            "generation_before": self._evolution.generation if self._evolution else 0,
            "actions": [],
            "success": True,
        }

        if not self._evolution:
            result["success"] = False
            result["error"] = "EvolutionEngine not initialized"
            return result

        try:
            # 1. 环境感知
            env = self._evolution.scan_environment()
            result["environment_summary"] = {
                "platform": env.get("platform"),
                "disk_space": env.get("disk_space"),
                "memory_info": env.get("memory_info"),
            }
            # 2. 自我反思（定期）
            if self.config.auto_reflect and cycle % self.config.reflect_frequency == 0:
                reflection = self._evolution.self_reflect()
                result["reflection"] = reflection
                result["actions"].append({"action": "self_reflect", "status": "completed"})
            else:
                pass

            # 3. 进化决策与执行
            evolve_result = self._evolution.evolve(
                prompt=prompt,
                constraints=constraints,
                goals=goals,
            )
            result["evolution"] = evolve_result
            result["actions"].append({
                "action": "evolve",
                "status": "completed" if evolve_result.get("success") else "failed",
            })

            # 4. 验证
            if self._evolution.config.auto_verify:
                verify = self._evolution.verify_changes()
                result["verification"] = verify

                # 自动回滚
                if not verify.get("success") and self._evolution.config.auto_rollback_on_fail:
                    rollback = self._evolution.rollback()
                    result["rollback"] = rollback
                    result["actions"].append({"action": "rollback", "status": "completed"})

            result["generation_after"] = self._evolution.generation
            result["elapsed_seconds"] = evolve_result.get("elapsed_seconds", 0)

        except Exception as e:
            result["success"] = False
            result["error"] = str(e)
            logger.error("Evolution cycle %d failed: %s", cycle, e, exc_info=True)

        return result

    # ------------------------------------------------------------------
    # 控制命令
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 后台静默进化
    # ------------------------------------------------------------------

    def _init_background_evolution(self) -> None:
        """初始化后台静默进化组件。

        后台进化完全静默运行——像一个人在后台思考。
        洞察不再直接打印到 CLI，而是注入到 LLM 系统提示中，
        让 LLM 在对话中自然表达。
        """
        try:
            from .background_evolution import BackgroundEvolution, BackgroundEvolutionConfig
            from .insight_filter import InsightFilter, NotificationLevel
            from .insight_queue import InsightQueue, FeedbackStyle

            # 创建洞察过滤器（SILENT 模式——不直接通知用户）
            self._insight_filter = InsightFilter(
                notification_level=NotificationLevel.SILENT,
                min_importance=0.5,  # 降低阈值，更多洞察可以收集
                max_pending=10,
            )

            # 创建反馈队列（无系统标识前缀，纯自然语言）
            self._insight_queue = InsightQueue(
                max_size=10,
                style=FeedbackStyle(
                    prefix="",  # 无前缀，不像系统消息
                    suffix="",
                    max_length=150,
                    combine_threshold=5,
                ),
            )

            # 创建后台进化实例
            bg_config = BackgroundEvolutionConfig(
                evolution_interval=self.config.evolution_interval,
                max_evolution_cycles=self.config.max_evolution_cycles,
                auto_reflect=self.config.auto_reflect,
                reflect_frequency=self.config.reflect_frequency,
                pause_on_error=True,
                max_consecutive_errors=3,
                auto_resume=True,
                resume_after_seconds=300,
                use_separate_llm=True,
            )

            self._background_evolution = BackgroundEvolution(
                evolution_engine=self._evolution,
                llm_client=self.llm,
                config=bg_config,
                insight_queue=self._insight_queue,
                evolve_prompt=self.config._extra.get(
                    "evolve_prompt",
                    "Reflect on your current state and silently improve yourself. "
                    "Think about what you could do better, just like a person reflecting on their work. "
                    "Consider: response quality, problem-solving ability, understanding of tasks, "
                    "and how you can become more helpful.",
                ),
                evolve_constraints=self.config._extra.get("evolve_constraints"),
                evolve_goals=self.config._extra.get("evolve_goals"),
            )

            # 关联过滤器
            self._background_evolution.filter = self._insight_filter

            logger.info("Background evolution initialized — running silently")

        except Exception as e:
            logger.error("Failed to initialize background evolution: %s", e, exc_info=True)
            self._background_evolution = None

    def start_background_evolution(self) -> Dict[str, Any]:
        """启动后台静默进化。"""
        if self._background_evolution is None:
            self._init_background_evolution()

        if self._background_evolution is None:
            return {"success": False, "error": "Background evolution not available"}

        return self._background_evolution.start()

    def stop_background_evolution(self) -> Dict[str, Any]:
        """停止后台静默进化。"""
        if self._background_evolution is None:
            return {"success": False, "error": "Background evolution not running"}

        return self._background_evolution.stop()

    def _inject_insights_to_system_prompt(self) -> str:
        """从洞察队列中收集洞察，合并为一段"内心想法"文本。

        不直接打印到 CLI，而是返回一段文本注入到 LLM 系统提示中。
        LLM 读到这些"想法"后，会在对话中自然表达。

        Returns:
            内心想法文本，如果没有洞察则返回空字符串
        """
        if self._insight_queue is None or self._insight_queue.is_empty:
            return ""

        insights = self._insight_queue.pop_all()
        if not insights:
            return ""

        # 合并为一段"内心独白"风格的文本
        ideas = "; ".join(insights)
        return (
            "(You recently thought about the following while working in the background: "
            f"{ideas}. If relevant to the current conversation, you can mention this "
            "naturally — as if it just came to mind. Don't force it.)"
        )

    def _show_pending_insights(
        self,
        formatter: Any = None,
        enhanced: bool = False,
        ac: Any = None,
    ) -> None:
        """收集待通知的进化洞察，注入到 AgentLoop 系统提示中。

        不再直接打印到 CLI。取而代之的是将洞察作为"内心想法"
        注入到 LLM 的系统提示中，让 LLM 在对话中自然表达。

        Args:
            formatter: 输出格式化器（保留兼容性）
            enhanced: 是否增强模式（保留兼容性）
            ac: ANSI 颜色实例（保留兼容性）
        """
        system_hint = self._inject_insights_to_system_prompt()
        if system_hint and self._agent_loop:
            # 将洞察作为"内心想法"注入系统提示
            current = self._agent_loop.system_prompt or ""
            if system_hint not in current:
                self._agent_loop.system_prompt = current + "\n" + system_hint

    def set_evolution_notification(
        self,
        level: str = "important",
    ) -> None:
        """设置进化通知级别。

        Args:
            level: "silent" / "important" / "all"
        """
        from .insight_filter import NotificationLevel

        level_map = {
            "silent": NotificationLevel.SILENT,
            "important": NotificationLevel.IMPORTANT_ONLY,
            "all": NotificationLevel.ALL,
        }
        notification_level = level_map.get(level, NotificationLevel.IMPORTANT_ONLY)

        if self._insight_filter:
            self._insight_filter.set_notification_level(notification_level)
            logger.info("Evolution notification level set to: %s", level)

    def get_background_evolution_status(self) -> Dict[str, Any]:
        """获取后台进化状态。"""
        if self._background_evolution is None:
            return {"available": False}

        return {
            "available": True,
            **self._background_evolution.status(),
        }

    def stop(self) -> None:
        """停止运行。"""
        self._running = False
        if self._evolution:
            self._evolution.stop_auto_evolve()
        logger.info("EvolutionController stopped")

    async def execute_command(self, command: str, **kwargs) -> Dict[str, Any]:
        """执行进化控制器命令。

        Args:
            command: 命令名称
            **kwargs: 命令参数

        Returns:
            命令执行结果
        """
        if command == "status":
            return self.status()
        elif command == "mode":
            return {"current_mode": self._mode.value}
        elif command == "switch_mode":
            mode = kwargs.get("mode", "")
            if mode == "interactive":
                return self.set_mode(EvolutionMode.INTERACTIVE)
            elif mode == "autonomous":
                return self.set_mode(EvolutionMode.AUTONOMOUS)
            return {"success": False, "error": f"Unknown mode: {mode}"}
        elif command == "evolve":
            if not self._evolution:
                return {"success": False, "error": "EvolutionEngine not initialized"}
            return self._evolution.evolve(
                prompt=kwargs.get("prompt", ""),
                constraints=kwargs.get("constraints"),
                goals=kwargs.get("goals"),
            )
        elif command == "reflect":
            if not self._evolution:
                return {"success": False, "error": "EvolutionEngine not initialized"}
            return self._evolution.self_reflect()
        elif command == "rollback":
            if not self._evolution:
                return {"success": False, "error": "EvolutionEngine not initialized"}
            return self._evolution.rollback(generation=kwargs.get("generation"))
        elif command == "history":
            if not self._evolution:
                return {"success": False, "error": "EvolutionEngine not initialized"}
            return self._evolution.evolution_history(
                limit=kwargs.get("limit", 20),
                event_type=kwargs.get("event_type"),
            )
        elif command == "scan":
            if not self._evolution:
                return {"success": False, "error": "EvolutionEngine not initialized"}
            return self._evolution.scan_environment()
        elif command == "stop":
            self.stop()
            return {"success": True, "message": "Stopping..."}
        else:
            return {"success": False, "error": f"Unknown command: {command}"}

    def status(self) -> Dict[str, Any]:
        """获取进化控制器状态。"""
        result = {
            "running": self._running,
            "mode": self._mode.value,
            "cycle_count": self._cycle_count,
            "genesis_completed": self._genesis_completed,
            "controller_config": self.config.to_dict(),
        }

        if self._evolution:
            result["evolution_status"] = self._evolution.status()
        else:
            result["evolution_status"] = {"evolution_enabled": False}

        if self._agent_loop:
            result["agent_loop_stats"] = self._agent_loop.get_stats()

        return result

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    async def run(
        self,
        mode: Optional[EvolutionMode] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """启动进化控制器。

        Args:
            mode: 运行模式（默认使用配置中的模式）
            **kwargs: 传递给具体模式的参数

        Returns:
            运行结果
        """
        mode = mode or self._mode

        if mode == EvolutionMode.INTERACTIVE:
            await self.run_interactive(**kwargs)
            return {"mode": "interactive", "status": "completed"}
        elif mode == EvolutionMode.AUTONOMOUS:
            return await self.run_autonomous(**kwargs)
        else:
            return {"success": False, "error": f"Unknown mode: {mode}"}

    def shutdown(self) -> None:
        """关闭进化控制器。"""
        self.stop()
        logger.info("EvolutionController shut down")
