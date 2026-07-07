"""Elution CronJob Tool — 定时任务工具接口层。

对标 Hermes cronjob 工具,作为 agent tool 暴露给模型调用。

核心设计:
1. 统一入口: execute(params) 接收动作参数,路由到 create/list/update
   pause/resume/remove/run
2. 标准化返回: 每种 action 返回结构化的结果字典
3. 参数校验: 对 create/update 做参数完整性校验
4. 错误处理: 统一返回 {error, message} 格式

参数格式:
    params = {
        "action": "create" | "list" | "update" | "pause" | "resume" | "remove" | "run",
        "job_id": "...",            # list 外均需
        "prompt": "...",            # create/update 需要
        "schedule": "30m",          # create/update 需要
        "name": "...",              # 可选
        "repeat": 5,               # 可选
        "deliver": "local",        # 可选
        "skills": ["skill1"],      # 可选
        "model": {"provider": "...", "model": "..."},  # 可选
        "script": "/path/to/script.py",  # 可选
        "no_agent": false,         # 可选
        "context_from": ["job_a"], # 可选
        "enabled_toolsets": ["terminal"],  # 可选
        "workdir": "/path",        # 可选
    }
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from .cronjob import CronScheduler

logger = logging.getLogger(__name__)


class CronJobTool:
    """定时任务工具 — 作为 agent tool 暴露给模型调用。

    使用方式:
        scheduler = CronScheduler(job_dir="/path/to/jobs")
        tool = CronJobTool(scheduler)
        result = tool.execute({"action": "create", "prompt": "...", "schedule": "30m"})

    Args:
        scheduler: CronScheduler 调度器实例
    """

    def __init__(self, scheduler: CronScheduler):
        """初始化 CronJob 工具。

        Args:
            scheduler: CronScheduler 实例
        """
        self.scheduler = scheduler

    def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """执行 cronjob 操作。

        Args:
            params: 操作参数字典
                   action (必需): 操作类型
                   其他参数依 action 而定

        Returns:
            操作结果字典,格式依 action 而定

        返回格式示例:
            create: {"job_id": "abc123", "status": "created", "next_run": "..."}
            list:   {"jobs": [{"job_id": "...", ...}, ...]}
            update: {"job_id": "...", "status": "updated", "next_run": "..."}
            pause:  {"job_id": "...", "status": "paused", "enabled": false}
            resume: {"job_id": "...", "status": "resumed", "enabled": true}
            remove: {"job_id": "...", "status": "removed"}
            run:    {"job_id": "...", "status": "completed", "output": "..."}
        """
        action = (params.get("action") or "").strip().lower()

        if not action:
            return self._error("缺少 action 参数")

        try:
            if action == "create":
                return self._create(params)
            elif action == "list":
                return self._list(params)
            elif action == "update":
                return self._update(params)
            elif action == "pause":
                return self._pause(params)
            elif action == "resume":
                return self._resume(params)
            elif action == "remove":
                return self._remove(params)
            elif action == "run":
                return self._run(params)
            else:
                return self._error(
                    f"未知操作 '{action}'. "
                    f"支持的操作: create, list, update, pause, resume, remove, run"
                )
        except (ValueError, KeyError) as e:
            return self._error(str(e))
        except Exception as e:
            logger.exception("CronJobTool 执行异常: %s", e)
            return self._error(f"执行异常: {e}")

    def _create(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """处理 create 操作。

        Args:
            params: 包含 prompt, schedule 等参数

        Returns:
            create 结果

        Raises:
            ValueError: 缺少必需参数
        """
        prompt = params.get("prompt")
        schedule = params.get("schedule")

        if not prompt or not prompt.strip():
            raise ValueError("创建 job 需要提供 prompt")
        if not schedule or not schedule.strip():
            raise ValueError("创建 job 需要提供 schedule")

        # 构建 create 参数 (过滤掉 action)
        create_params = {
            "prompt": prompt.strip(),
            "schedule": schedule.strip(),
        }

        # 可选参数
        optional_keys = [
            "name", "repeat", "deliver", "skills", "model",
            "script", "no_agent", "context_from", "enabled_toolsets",
            "workdir", "job_id", "enabled",
        ]
        for key in optional_keys:
            if key in params:
                create_params[key] = params[key]

        result = self.scheduler.create(**create_params)
        return {
            "job_id": result["job_id"],
            "status": result["status"],
            "next_run": result["next_run"],
            "name": result.get("name", ""),
        }

    def _list(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """处理 list 操作。

        Args:
            params: 可选 filter_enabled 参数

        Returns:
            job 列表
        """
        filter_enabled = params.get("filter_enabled")
        jobs = self.scheduler.list_jobs(filter_enabled=filter_enabled)
        return {"jobs": jobs}

    def _update(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """处理 update 操作。

        Args:
            params: 包含 job_id 和要更新的字段

        Returns:
            update 结果

        Raises:
            ValueError: 缺少 job_id
        """
        job_id = params.get("job_id")
        if not job_id:
            raise ValueError("更新 job 需要提供 job_id")

        # 构建更新参数 (排除 action 和 job_id)
        update_params = {}
        for key, value in params.items():
            if key not in ("action", "job_id"):
                update_params[key] = value

        return self.scheduler.update(job_id, **update_params)

    def _pause(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """处理 pause 操作。

        Args:
            params: 包含 job_id

        Returns:
            pause 结果

        Raises:
            ValueError: 缺少 job_id
        """
        job_id = params.get("job_id")
        if not job_id:
            raise ValueError("暂停 job 需要提供 job_id")
        return self.scheduler.pause(job_id)

    def _resume(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """处理 resume 操作。

        Args:
            params: 包含 job_id

        Returns:
            resume 结果

        Raises:
            ValueError: 缺少 job_id
        """
        job_id = params.get("job_id")
        if not job_id:
            raise ValueError("恢复 job 需要提供 job_id")
        return self.scheduler.resume(job_id)

    def _remove(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """处理 remove 操作。

        Args:
            params: 包含 job_id

        Returns:
            remove 结果

        Raises:
            ValueError: 缺少 job_id
        """
        job_id = params.get("job_id")
        if not job_id:
            raise ValueError("删除 job 需要提供 job_id")
        return self.scheduler.remove(job_id)

    def _run(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """处理 run 操作。

        Args:
            params: 包含 job_id

        Returns:
            run 结果

        Raises:
            ValueError: 缺少 job_id
        """
        job_id = params.get("job_id")
        if not job_id:
            raise ValueError("运行 job 需要提供 job_id")
        return self.scheduler.run(job_id)

    @staticmethod
    def _error(message: str) -> Dict[str, Any]:
        """构建错误结果。

        Args:
            message: 错误信息

        Returns:
            错误结果字典
        """
        return {
            "status": "error",
            "error": message,
        }
