"""Elution Agent Pool — 子智能体池。

逆向自 Hermes delegate_tool.py 的 ThreadPoolExecutor 子智能体管理模式。

核心能力:
- 预创建 N 个子智能体 worker
- 任务提交即执行
- 结果等待与回收
- 优雅停止
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

from .subagent import SubAgent, SubAgentResult, SubAgentTask

logger = logging.getLogger(__name__)


# ============================================================================
# 未来句柄 (Future Handle)
# ============================================================================

class SubAgentFuture:
    """子智能体任务 Future 句柄。

    提交任务后立即返回,用于等待结果。
    """

    def __init__(self, task: SubAgentTask):
        self.task = task
        self._result: Optional[SubAgentResult] = None
        self._done = asyncio.Event()
        self._coro = None

    @property
    def done(self) -> bool:
        return self._done.is_set()

    @property
    def result(self) -> Optional[SubAgentResult]:
        return self._result

    def set_result(self, result: SubAgentResult) -> None:
        self._result = result
        self._done.set()

    async def wait(self, timeout: Optional[float] = None) -> SubAgentResult:
        """等待任务完成。"""
        if timeout is not None:
            await asyncio.wait_for(self._done.wait(), timeout=timeout)
        else:
            await self._done.wait()
        return self._result


# ============================================================================
# Worker 线程
# ============================================================================

class Worker:
    """工作单元 — 一个持续运行的子智能体 worker。

    从任务队列中拉取任务并执行。
    """

    def __init__(
        self,
        worker_id: int,
        llm: Any,
        queue: asyncio.Queue,
        default_max_turns: int = 50,
        default_timeout: Optional[float] = None,
    ):
        self.worker_id = worker_id
        self.llm = llm
        self.queue = queue
        self.default_max_turns = default_max_turns
        self.default_timeout = default_timeout
        self.running = False
        self.current_task: Optional[SubAgentTask] = None
        self.tasks_completed = 0

    async def start(self):
        """启动 worker 循环。"""
        self.running = True
        logger.info("Worker %d started", self.worker_id)

        while self.running:
            try:
                future = await asyncio.wait_for(self.queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue

            task = future.task
            self.current_task = task

            try:
                logger.info("Worker %d executing: %s", self.worker_id, task.goal)
                agent = SubAgent(
                    agent_id=f"worker_{self.worker_id}_for_{task.task_id}",
                    llm=self.llm,
                    allowed_toolsets=task.toolsets,
                    max_turns=task.max_turns or self.default_max_turns,
                    timeout=self.default_timeout,
                    role=task.role,
                )
                result = await agent.run(task)
                self.tasks_completed += 1
                future.set_result(result)

            except Exception as e:
                logger.error("Worker %d failed on task %s: %s", self.worker_id, task.task_id, e)
                error_result = SubAgentResult(
                    task_id=task.task_id,
                    success=False,
                    status="failed",
                    error=str(e),
                )
                future.set_result(error_result)

            finally:
                self.current_task = None

        logger.info("Worker %d stopped (%d tasks completed)", self.worker_id, self.tasks_completed)

    def stop(self):
        """停止 worker。"""
        self.running = False


# ============================================================================
# 池
# ============================================================================

class AgentPool:
    """子智能体池。

    预创建固定数量的 worker,从队列中拉取任务执行。

    Args:
        max_workers: 最大工作单元数
        llm: 共享 LLM 客户端
        default_max_turns: 默认最大轮次
        default_timeout: 默认超时

    用法:
        pool = AgentPool(max_workers=2, llm=llm)
        pool.start()

        future1 = pool.submit(SubAgentTask(task_id="a", goal="Task A"))
        future2 = pool.submit(SubAgentTask(task_id="b", goal="Task B"))

        results = pool.wait_all([future1, future2], timeout=30)
        pool.stop()
    """

    def __init__(
        self,
        max_workers: int = 3,
        llm: Any = None,
        default_max_turns: int = 50,
        default_timeout: Optional[float] = None,
    ):
        self.max_workers = max_workers
        self.llm = llm
        self.default_max_turns = default_max_turns
        self.default_timeout = default_timeout

        self._queue: asyncio.Queue = asyncio.Queue()
        self._workers: List[Worker] = []
        self._futures: Dict[str, SubAgentFuture] = {}

    @property
    def active_count(self) -> int:
        """当前活跃 worker 数。"""
        return len(self._workers)

    @property
    def queue_size(self) -> int:
        """队列中等待的任务数。"""
        return self._queue.qsize()

    def start(self):
        """启动所有 worker。"""
        for i in range(self.max_workers):
            worker = Worker(
                worker_id=i + 1,
                llm=self.llm,
                queue=self._queue,
                default_max_turns=self.default_max_turns,
                default_timeout=self.default_timeout,
            )
            self._workers.append(worker)
            asyncio.create_task(worker.start())

    def submit(self, task: SubAgentTask) -> SubAgentFuture:
        """提交任务到队列。

        Args:
            task: 子智能体任务

        Returns:
            Future 句柄,用于获取结果
        """
        future = SubAgentFuture(task)
        self._futures[task.task_id] = future
        self._queue.put_nowait(future)
        return future

    async def wait_one(self, future: SubAgentFuture, timeout: Optional[float] = None) -> SubAgentResult:
        """等待单个任务完成。"""
        return await future.wait(timeout=timeout)

    async def wait_all(
        self,
        futures: List[SubAgentFuture],
        timeout: Optional[float] = None,
    ) -> List[SubAgentResult]:
        """等待所有任务完成。

        Args:
            futures: Future 句柄列表
            timeout: 总超时秒数

        Returns:
            结果列表
        """
        async def _wait_one(f):
            return await f.wait(timeout=timeout)

        results = await asyncio.gather(
            *[_wait_one(f) for f in futures],
            return_exceptions=True,
        )

        return [
            r if isinstance(r, SubAgentResult) else
            SubAgentResult(task_id=f.task.task_id, success=False, status="error", error=str(r))
            for f, r in zip(futures, results)
        ]

    def stop(self, wait: bool = True):
        """停止所有 worker。

        Args:
            wait: 是否等待当前任务完成
        """
        for worker in self._workers:
            worker.stop()
