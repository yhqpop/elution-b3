"""后台静默进化 — 在独立线程中运行进化循环，不干扰前台交互。

设计理念：
  人的思考在后台进行，不干扰对话。进化引擎也是如此：
  - 在独立线程 + 独立事件循环中运行
  - 不占用前台 LLM 资源（使用配置的后台 LLM）
  - 进化成果通过 InsightFilter 评估
  - 有价值的改进通过 InsightQueue 自然反馈给用户

架构：
  EvolutionController
    └── BackgroundEvolution
          ├── 独立线程 + 事件循环
          ├── EvolutionEngine（后台实例）
          ├── InsightFilter（过滤层）
          └── InsightQueue（反馈队列）

使用方式：
  bg = BackgroundEvolution(
      evolution_engine=engine,
      llm_client=llm,  # 可选，用独立 LLM
      interval=3600,
      insight_queue=queue,
  )
  bg.start()
  # ... 用户交互 ...
  bg.stop()
"""

from __future__ import annotations

import asyncio
import enum
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ============================================================================
# 后台进化状态
# ============================================================================


class BackgroundEvolutionState(enum.Enum):
    """后台进化状态。"""
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPED = "stopped"
    ERROR = "error"


# ============================================================================
# 后台进化配置
# ============================================================================


@dataclass
class BackgroundEvolutionConfig:
    """后台进化配置。

    Args:
        evolution_interval: 进化间隔（秒）
        max_evolution_cycles: 最大进化周期数
        auto_reflect: 是否自动定期反思
        reflect_frequency: 每 N 次进化后反思
        health_check_interval: 健康检查间隔（秒）
        pause_on_error: 连续错误后是否暂停
        max_consecutive_errors: 暂停前的最大连续错误数
        auto_resume: 错误暂停后是否自动恢复
        resume_after_seconds: 自动恢复等待时间（秒）
        use_separate_llm: 是否使用独立的 LLM 实例（避免争抢）
    """
    evolution_interval: int = 3600
    max_evolution_cycles: int = 10000
    auto_reflect: bool = True
    reflect_frequency: int = 10
    health_check_interval: int = 60
    pause_on_error: bool = True
    max_consecutive_errors: int = 3
    auto_resume: bool = True
    resume_after_seconds: int = 300
    use_separate_llm: bool = True


# ============================================================================
# 后台进化循环
# ============================================================================


class BackgroundEvolution:
    """后台静默进化循环。

    在独立线程中运行进化，通过 InsightFilter 和 InsightQueue
    将有价值的成果自然反馈给用户。

    Args:
        evolution_engine: 进化引擎实例
        llm_client: LLM 客户端（可选，后台专用的）
        config: 后台进化配置
        insight_queue: 洞察反馈队列（可选，自动创建）
        evolve_prompt: 进化方向描述
        evolve_constraints: 进化约束
        evolve_goals: 进化目标
    """

    def __init__(
        self,
        evolution_engine: Any = None,
        llm_client: Any = None,
        config: Optional[BackgroundEvolutionConfig] = None,
        insight_queue: Any = None,
        evolve_prompt: str = (
            "Reflect on your current state and silently improve yourself. "
            "Think about what you could do better, just like a person reflecting on their work. "
            "Consider: response quality, problem-solving ability, understanding of tasks, "
            "and how you can become more helpful. Do not announce your improvements — "
            "simply let them inform your thinking."
        ),
        evolve_constraints: Optional[List[str]] = None,
        evolve_goals: Optional[List[str]] = None,
    ):
        self.engine = evolution_engine
        self.llm_client = llm_client
        self.config = config or BackgroundEvolutionConfig()
        self.insight_queue = insight_queue

        # 进化参数
        self.evolve_prompt = evolve_prompt
        self.evolve_constraints = evolve_constraints or []
        self.evolve_goals = evolve_goals or []

        # 运行状态
        self._state: BackgroundEvolutionState = BackgroundEvolutionState.IDLE
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()  # 初始未暂停

        # 统计
        self._cycle_count = 0
        self._error_count = 0
        self._success_count = 0
        self._last_cycle_time: float = 0.0
        self._last_error: Optional[str] = None

        logger.info(
            "BackgroundEvolution initialized: interval=%ds, max_cycles=%d",
            self.config.evolution_interval,
            self.config.max_evolution_cycles,
        )

    @property
    def state(self) -> BackgroundEvolutionState:
        """当前状态。"""
        return self._state

    @property
    def is_running(self) -> bool:
        """是否在运行。"""
        return self._state == BackgroundEvolutionState.RUNNING

    @property
    def cycle_count(self) -> int:
        """已执行的周期数。"""
        return self._cycle_count

    def start(self) -> Dict[str, Any]:
        """启动后台进化循环。

        Returns:
            启动结果
        """
        if self._state == BackgroundEvolutionState.RUNNING:
            return {"success": False, "error": "Already running", "state": self._state.value}

        if self.engine is None:
            return {"success": False, "error": "No evolution engine provided"}

        self._state = BackgroundEvolutionState.RUNNING
        self._stop_event.clear()
        self._pause_event.set()  # 清除暂停

        self._thread = threading.Thread(
            target=self._run_loop,
            daemon=True,
            name="bg-evolution",
        )
        self._thread.start()

        logger.debug("Background evolution started (thread=%s)", self._thread.name)
        return {
            "success": True,
            "state": self._state.value,
            "thread": self._thread.name,
            "interval": self.config.evolution_interval,
        }

    def stop(self) -> Dict[str, Any]:
        """停止后台进化循环。

        Returns:
            停止结果
        """
        if self._state != BackgroundEvolutionState.RUNNING:
            return {"success": False, "error": "Not running", "state": self._state.value}

        self._state = BackgroundEvolutionState.STOPPED
        self._stop_event.set()

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=15)
            if self._thread.is_alive():
                logger.debug("Background evolution thread did not stop in time")

        logger.debug(
            "Background evolution stopped: %d cycles, %d successes, %d errors",
            self._cycle_count, self._success_count, self._error_count,
        )
        return {
            "success": True,
            "state": self._state.value,
            "total_cycles": self._cycle_count,
            "total_successes": self._success_count,
            "total_errors": self._error_count,
        }

    def pause(self) -> Dict[str, Any]:
        """暂停后台进化。"""
        self._pause_event.clear()
        self._state = BackgroundEvolutionState.PAUSED
        logger.info("Background evolution paused")
        return {"success": True, "state": "paused"}

    def resume(self) -> Dict[str, Any]:
        """恢复后台进化。"""
        self._pause_event.set()
        self._state = BackgroundEvolutionState.RUNNING
        logger.info("Background evolution resumed")
        return {"success": True, "state": "running"}

    def update_prompt(
        self,
        prompt: Optional[str] = None,
        constraints: Optional[List[str]] = None,
        goals: Optional[List[str]] = None,
    ) -> None:
        """更新进化方向。"""
        if prompt:
            self.evolve_prompt = prompt
        if constraints is not None:
            self.evolve_constraints = constraints
        if goals is not None:
            self.evolve_goals = goals
        logger.info("Background evolution prompt updated")

    def status(self) -> Dict[str, Any]:
        """获取后台进化状态。"""
        return {
            "state": self._state.value,
            "cycle_count": self._cycle_count,
            "success_count": self._success_count,
            "error_count": self._error_count,
            "last_cycle_time": self._last_cycle_time,
            "last_error": self._last_error,
            "thread_alive": self._thread.is_alive() if self._thread else False,
            "paused": not self._pause_event.is_set(),
        }

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _run_loop(self) -> None:
        """后台进化主循环（运行在独立线程中）。"""
        logger.debug("Background evolution thread started")

        # 创建独立事件循环
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop

        try:
            # 注入后台 LLM 到引擎 — 直接设置 engine.llm
            if self.llm_client and self.config.use_separate_llm:
                self.engine.llm = self.llm_client
                logger.debug("Injected backend LLM into EvolutionEngine")
            # 如果没有单独 LLM，引擎可能已经通过 init_evolution_engine 获得了 LLM

            max_cycles = self.config.max_evolution_cycles
            interval = self.config.evolution_interval

            while not self._stop_event.is_set() and self._cycle_count < max_cycles:
                # 暂停检查
                if not self._pause_event.is_set():
                    self._stop_event.wait(timeout=1)
                    continue

                try:
                    self._run_one_cycle(loop)
                    self._error_count = 0  # 重置错误计数
                    self._success_count += 1
                except Exception as e:
                    self._error_count += 1
                    self._last_error = str(e)
                    logger.error("Background evolution cycle error: %s", e, exc_info=True)
                    self._state = BackgroundEvolutionState.ERROR

                    # 连续错误暂停
                    if self.config.pause_on_error and self._error_count >= self.config.max_consecutive_errors:
                        logger.warning(
                            "Pausing after %d consecutive errors",
                            self._error_count,
                        )
                        self._pause_event.clear()
                        self._state = BackgroundEvolutionState.PAUSED

                        # 自动恢复
                        if self.config.auto_resume:
                            logger.info(
                                "Will auto-resume after %ds",
                                self.config.resume_after_seconds,
                            )
                            time.sleep(self.config.resume_after_seconds)
                            self._pause_event.set()
                            self._state = BackgroundEvolutionState.RUNNING
                            self._error_count = 0

                self._last_cycle_time = time.time()

                # 等待下一个周期
                self._wait_for_interval(interval)

        except Exception as e:
            logger.error("Background evolution thread fatal error: %s", e, exc_info=True)
            self._state = BackgroundEvolutionState.ERROR
        finally:
            try:
                loop.close()
            except Exception:
                pass
            logger.info("Background evolution thread exited")

    def _run_one_cycle(self, loop: asyncio.AbstractEventLoop) -> None:
        """执行一个进化周期。"""
        self._cycle_count += 1
        logger.info("Background evolution cycle %d", self._cycle_count)

        # 执行进化
        evolution_result = self.engine.evolve(
            prompt=self.evolve_prompt,
            constraints=self.evolve_constraints,
            goals=self.evolve_goals,
        )

        gen_before = self.engine.generation
        gen_after = gen_before  # evolve 内部可能增加 generation

        cycle_result = {
            "cycle": self._cycle_count,
            "generation_before": gen_before,
            "generation_after": gen_after,
            "success": evolution_result.get("success", False),
            "evolution": evolution_result,
        }

        # 通过 InsightFilter 收集洞察（SILENT 模式下用 collect_insights）
        if self.insight_queue:
            filter_obj = getattr(self, "_filter", None)
            if filter_obj:
                insight = filter_obj.collect_insights(evolution_result, cycle_result)
                if insight and self.insight_queue:
                    self.insight_queue.push(insight)

        # 周期性反思
        if (self.config.auto_reflect and
                self._cycle_count % self.config.reflect_frequency == 0):
            try:
                self.engine.self_reflect()
            except Exception as e:
                logger.warning("Background reflection failed: %s", e)

    def _wait_for_interval(self, interval: int) -> None:
        """等待到下一个周期，支持中途停止。"""
        for _ in range(interval):
            if self._stop_event.is_set():
                break
            self._stop_event.wait(timeout=1)

    @property
    def filter(self) -> Any:
        """获取关联的 InsightFilter。"""
        return getattr(self, "_filter", None)

    @filter.setter
    def filter(self, f: Any) -> None:
        """设置 InsightFilter。"""
        self._filter = f
