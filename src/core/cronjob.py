"""Elution CronJob 调度引擎模块。

对标 Hermes cronjob 工具,实现定时任务调度系统。

核心设计:
  CronJob:         定时任务数据类,描述单次/周期性任务
  ScheduleParser:  调度表达式解析器 (支持简写/cron/ISO)
  CronScheduler:   调度引擎,管理 job 生命周期和 tick 心跳
  JobResult:       单次执行结果的标准化结构

调度表达式支持:
  - '30m'           每 30 分钟
  - 'every 2h'      每 2 小时
  - '0 9 * * *'     cron 5 字段格式 (每天 9 点)
  - '2026-06-01T09:00:00'  ISO 一次性时间戳
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)

# ============================================================================
# 常量
# ============================================================================

# 默认最大并发 job 数
DEFAULT_MAX_CONCURRENT = 3

# 默认投递目标
DEFAULT_DELIVER = "local"

# 默认脚本超时 (秒)
DEFAULT_SCRIPT_TIMEOUT = 300

# cron 表达式正则 (5 字段: 分 时 日 月 星期)
_CRON_RE = re.compile(
    r"^(\*|[\d\-,\/]+)\s+"     # 分钟
    r"(\*|[\d\-,\/]+)\s+"      # 小时
    r"(\*|[\d\-,\/]+)\s+"      # 日
    r"(\*|[\d\-,\/]+)\s+"      # 月
    r"(\*|[\d\-,\/]+)\s*$"     # 星期
)

# 简写调度正则 (如 30m, 2h, 1d, 1w, 1s)
_SHORT_RE = re.compile(r"^(\d+)\s*([smhdw])$")

# every 前缀正则 (如 every 2h, every 30m)
_EVERY_RE = re.compile(r"^every\s+(\d+)\s*([smhdw])$", re.IGNORECASE)


# ============================================================================
# 数据类
# ============================================================================

@dataclass
class CronJob:
    """定时任务定义。

    Attributes:
        job_id: 唯一 ID (UUID)
        name: 人类可读名称
        prompt: 任务指令 (发送给 agent 的 prompt)
        schedule: 调度表达式 ('30m', 'every 2h', cron 格式, ISO 时间戳)
        repeat: 重复次数 (None=无限, 1=一次性, >1=有限次)
        deliver: 投递目标 ('origin', 'local', 'all', 'platform:chat_id:thread_id')
        skills: 关联技能列表
        model: 每 job 模型覆盖 {'provider': str, 'model': str}
        script: 脚本路径 (no_agent=True 时执行)
        no_agent: True=纯脚本模式,跳过 LLM
        context_from: 上游 job IDs,其输出注入本 job prompt
        enabled_toolsets: 限制工具集
        workdir: 工作目录
        enabled: 是否启用
        created_at: 创建时间
        last_run: 上次执行时间
        next_run: 下次执行时间
        run_count: 已执行次数
    """

    job_id: str = ""
    name: Optional[str] = None
    prompt: str = ""
    schedule: str = ""
    repeat: Optional[int] = None
    deliver: str = DEFAULT_DELIVER
    skills: List[str] = field(default_factory=list)
    model: Optional[dict] = None
    script: Optional[str] = None
    no_agent: bool = False
    context_from: List[str] = field(default_factory=list)
    enabled_toolsets: List[str] = field(default_factory=list)
    workdir: Optional[str] = None
    enabled: bool = True
    created_at: datetime = field(default_factory=lambda: datetime.now())
    last_run: Optional[datetime] = None
    next_run: Optional[datetime] = None
    run_count: int = 0

    def to_dict(self) -> dict:
        """序列化为字典 (datetime -> ISO 字符串)。"""
        d = asdict(self)
        # datetime 字段转为 ISO 字符串
        for key in ("created_at", "last_run", "next_run"):
            val = d[key]
            if val is not None:
                if isinstance(val, datetime):
                    d[key] = val.isoformat()
                # 已经是字符串则保留
        return d

    @classmethod
    def from_dict(cls, data: dict) -> CronJob:
        """从字典反序列化 (ISO 字符串 -> datetime)。"""
        for key in ("created_at", "last_run", "next_run"):
            val = data.get(key)
            if val and isinstance(val, str):
                try:
                    data[key] = datetime.fromisoformat(val)
                except ValueError:
                    data[key] = None
        return cls(**data)


@dataclass
class JobResult:
    """单次 job 执行结果。

    Attributes:
        job_id: 任务 ID
        status: 执行状态 ('completed', 'error', 'skipped')
        output: 输出内容
        error: 错误信息 (如有)
        run_time: 实际执行时间
        duration_ms: 耗时 (毫秒)
    """

    job_id: str = ""
    status: str = "completed"
    output: str = ""
    error: str = ""
    run_time: Optional[datetime] = None
    duration_ms: float = 0.0


# ============================================================================
# 调度表达式解析器
# ============================================================================

class ScheduleParser:
    """调度表达式解析器。

    支持格式:
      - '30m'              每 30 分钟
      - 'every 2h'         每 2 小时
      - '1s' / '1d' / '1w' 秒/天/周
      - '0 9 * * *'        cron 5 字段格式
      - '2026-06-01T09:00:00'  ISO 一次性时间戳
    """

    @staticmethod
    def parse(schedule: str) -> datetime:
        """解析调度表达式,返回下次执行时间。

        Args:
            schedule: 调度表达式字符串

        Returns:
            下次执行时间 (datetime, 本地时间)

        Raises:
            ValueError: 格式无法识别或无效
        """
        schedule = schedule.strip()
        if not schedule:
            raise ValueError("调度表达式不能为空")

        # 1. ISO 时间戳 (一次性)
        if ScheduleParser._is_iso_timestamp(schedule):
            return datetime.fromisoformat(schedule)

        # 2. every 前缀 (如 every 2h)
        every_match = _EVERY_RE.match(schedule)
        if every_match:
            value, unit = int(every_match.group(1)), every_match.group(2).lower()
            return datetime.now() + timedelta(**{_unit_to_timedelta_kw(unit): value})

        # 3. 简写 (如 30m, 2h, 1d, 1w, 1s)
        short_match = _SHORT_RE.match(schedule)
        if short_match:
            value, unit = int(short_match.group(1)), short_match.group(2)
            return datetime.now() + timedelta(**{_unit_to_timedelta_kw(unit): value})

        # 4. cron 5 字段格式
        if _CRON_RE.match(schedule):
            return ScheduleParser._parse_cron(schedule)

        raise ValueError(
            f"无法解析调度表达式 '{schedule}'. "
            f"支持格式: '30m', 'every 2h', '0 9 * * *', ISO 时间戳"
        )

    @staticmethod
    def _is_iso_timestamp(s: str) -> bool:
        """检查是否为 ISO 时间戳格式。"""
        if "T" not in s:
            return False
        try:
            datetime.fromisoformat(s)
            return True
        except (ValueError, TypeError):
            return False

    @staticmethod
    def _parse_cron(expr: str) -> datetime:
        """解析 cron 5 字段表达式,返回下次执行时间。

        Args:
            expr: '分 时 日 月 星期' 格式

        Returns:
            下次执行时间
        """
        parts = expr.strip().split()
        if len(parts) != 5:
            raise ValueError(f"cron 表达式需要 5 个字段,得到 {len(parts)}: {expr}")

        minute_field, hour_field, day_field, month_field, weekday_field = parts

        now = datetime.now()
        # 从下一秒开始搜索
        candidate = now.replace(second=0, microsecond=0) + timedelta(minutes=1)

        # 解析字段
        minutes = _parse_cron_field(minute_field, 0, 59)
        hours = _parse_cron_field(hour_field, 0, 23)
        months = _parse_cron_field(month_field, 1, 12)
        days = _parse_cron_field(day_field, 1, 31)
        weekdays = _parse_cron_field(weekday_field, 0, 6)

        # 暴力搜索未来 366 天内匹配的时间
        max_iterations = 366 * 24 * 60  # 一年的分钟数
        for _ in range(max_iterations):
            if candidate.month not in months:
                candidate = candidate.replace(day=1, hour=0, minute=0) + timedelta(months=1)
                # 手动处理月份进位
                try:
                    candidate = candidate.replace(month=candidate.month)
                except ValueError:
                    candidate = candidate.replace(day=1) + timedelta(days=31)
                continue

            if candidate.day not in days and day_field != "*":
                candidate += timedelta(days=1)
                candidate = candidate.replace(hour=0, minute=0)
                continue

            # 星期检查 (weekday_field != "*")
            if weekday_field != "*":
                py_weekday = candidate.weekday()  # 0=Monday
                cron_weekday = (py_weekday + 1) % 7  # cron: 0=Sunday
                if cron_weekday not in weekdays:
                    candidate += timedelta(days=1)
                    candidate = candidate.replace(hour=0, minute=0)
                    continue

            if candidate.hour not in hours:
                candidate += timedelta(hours=1)
                candidate = candidate.replace(minute=0)
                continue

            if candidate.minute in minutes:
                return candidate

            candidate += timedelta(minutes=1)

        raise ValueError(
            f"cron 表达式 '{expr}' 在未来 366 天内无匹配时间"
        )


def _unit_to_timedelta_kw(unit: str) -> str:
    """将单位字符转换为 timedelta 关键字参数。"""
    mapping = {
        "s": "seconds",
        "m": "minutes",
        "h": "hours",
        "d": "days",
        "w": "weeks",
    }
    return mapping.get(unit, "seconds")


def _parse_cron_field(field: str, min_val: int, max_val: int) -> set[int]:
    """解析单个 cron 字段,返回匹配值的集合。

    Args:
        field: cron 字段字符串 (支持 *, /,-)
        min_val: 最小值
        max_val: 最大值

    Returns:
        匹配值的集合
    """
    if field == "*":
        return set(range(min_val, max_val + 1))

    result: set[int] = set()
    for part in field.split(","):
        if "/" in part:
            # 步长: */5 或 0-30/5
            base, step = part.split("/", 1)
            step_val = int(step)
            if base == "*":
                start = min_val
            elif "-" in base:
                start = int(base.split("-", 1)[0])
            else:
                start = int(base)
            for v in range(start, max_val + 1, step_val):
                result.add(v)
        elif "-" in part:
            # 范围: 1-5
            start, end = part.split("-", 1)
            for v in range(int(start), int(end) + 1):
                result.add(v)
        else:
            # 单值
            result.add(int(part))

    return result


# ============================================================================
# 调度引擎
# ============================================================================

class CronScheduler:
    """定时任务调度器。

    管理 job 的 CRUD 生命周期,提供 tick() 心跳检测到期 jobs 并执行。

    Args:
        job_dir: 任务持久化目录 (默认 ~/.elution/cronjobs)
        max_concurrent: 最大并发 job 数 (默认 3)
    """

    def __init__(self, job_dir: Optional[str] = None, max_concurrent: int = DEFAULT_MAX_CONCURRENT):
        """初始化调度器。

        Args:
            job_dir: 任务持久化目录
            max_concurrent: 最大并发执行 job 数
        """
        self.job_dir = job_dir or str(Path.home() / ".elution" / "cronjobs")
        self.max_concurrent = max_concurrent
        self._jobs: Dict[str, CronJob] = {}
        self._results: Dict[str, List[dict]] = {}  # job_id -> 历史结果
        self._lock = threading.Lock()
        self._running_count = 0

        # 确保目录存在
        Path(self.job_dir).mkdir(parents=True, exist_ok=True)

        # 自动加载持久化的 jobs
        self.load()

        logger.info(
            "CronScheduler initialized: job_dir=%s max_concurrent=%d loaded_jobs=%d",
            self.job_dir, max_concurrent, len(self._jobs),
        )

    # ------------------------------------------------------------------
    # CRUD 操作
    # ------------------------------------------------------------------

    def create(self, **params: Any) -> dict:
        """创建新 job。

        Args:
            **params: job 参数,支持 CronJob 所有字段
                     prompt 和 schedule 为必需参数

        Returns:
            {job_id, status, next_run, name}

        Raises:
            ValueError: 缺少必需参数
        """
        prompt = params.get("prompt", "").strip()
        schedule = params.get("schedule", "").strip()

        if not prompt and not params.get("script"):
            raise ValueError("创建 job 需要提供 prompt 或 script")
        if not schedule:
            raise ValueError("创建 job 需要提供 schedule")

        # 解析 schedule 获取 next_run
        try:
            next_run = ScheduleParser.parse(schedule)
        except ValueError as e:
            raise ValueError(f"无效的 schedule 表达式: {e}")

        job_id = params.get("job_id") or str(uuid4())[:8]

        job = CronJob(
            job_id=job_id,
            name=params.get("name"),
            prompt=prompt,
            schedule=schedule,
            repeat=params.get("repeat"),
            deliver=params.get("deliver", DEFAULT_DELIVER),
            skills=params.get("skills") or [],
            model=params.get("model"),
            script=params.get("script"),
            no_agent=params.get("no_agent", False),
            context_from=params.get("context_from") or [],
            enabled_toolsets=params.get("enabled_toolsets") or [],
            workdir=params.get("workdir"),
            enabled=params.get("enabled", True),
            next_run=next_run,
        )

        with self._lock:
            self._jobs[job_id] = job

        self._results[job_id] = []
        self.persist()

        logger.info("Job created: %s (name=%s, schedule=%s, next_run=%s)",
                     job_id, job.name, schedule, next_run)

        return {
            "job_id": job_id,
            "status": "created",
            "next_run": next_run.isoformat(),
            "name": job.name or "",
        }

    def list_jobs(self, filter_enabled: Optional[bool] = None) -> list[dict]:
        """列出所有 jobs。

        Args:
            filter_enabled: True=仅启用的, False=仅暂停的, None=全部

        Returns:
            job 字典列表
        """
        with self._lock:
            result = []
            for job in self._jobs.values():
                if filter_enabled is not None and job.enabled != filter_enabled:
                    continue
                result.append({
                    "job_id": job.job_id,
                    "name": job.name,
                    "prompt": job.prompt,
                    "schedule": job.schedule,
                    "repeat": job.repeat,
                    "deliver": job.deliver,
                    "skills": job.skills,
                    "model": job.model,
                    "script": job.script,
                    "no_agent": job.no_agent,
                    "context_from": job.context_from,
                    "enabled_toolsets": job.enabled_toolsets,
                    "workdir": job.workdir,
                    "enabled": job.enabled,
                    "created_at": job.created_at.isoformat() if job.created_at else None,
                    "last_run": job.last_run.isoformat() if job.last_run else None,
                    "next_run": job.next_run.isoformat() if job.next_run else None,
                    "run_count": job.run_count,
                })
        return result

    def update(self, job_id: str, **params: Any) -> dict:
        """更新 job 配置。

        Args:
            job_id: 任务 ID
            **params: 要更新的字段

        Returns:
            更新后的 job 字典

        Raises:
            KeyError: job 不存在
        """
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Job '{job_id}' 不存在")

            job = self._jobs[job_id]
            next_run_changed = False

            for key, value in params.items():
                if hasattr(job, key) and key not in ("job_id", "created_at", "run_count"):
                    if key == "schedule" and value != job.schedule:
                        next_run_changed = True
                    setattr(job, key, value)

            # schedule 变更后重新计算 next_run
            if next_run_changed:
                try:
                    job.next_run = ScheduleParser.parse(job.schedule)
                except ValueError:
                    pass  # 保持旧的 next_run

        self.persist()

        return {
            "job_id": job.job_id,
            "status": "updated",
            "next_run": job.next_run.isoformat() if job.next_run else None,
        }

    def pause(self, job_id: str) -> dict:
        """暂停 job。

        Args:
            job_id: 任务 ID

        Returns:
            {job_id, status, enabled}

        Raises:
            KeyError: job 不存在
        """
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Job '{job_id}' 不存在")
            self._jobs[job_id].enabled = False

        self.persist()

        return {"job_id": job_id, "status": "paused", "enabled": False}

    def resume(self, job_id: str) -> dict:
        """恢复 job。

        Args:
            job_id: 任务 ID

        Returns:
            {job_id, status, enabled}

        Raises:
            KeyError: job 不存在
        """
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Job '{job_id}' 不存在")
            self._jobs[job_id].enabled = True
            # 恢复后重新计算 next_run
            try:
                self._jobs[job_id].next_run = ScheduleParser.parse(
                    self._jobs[job_id].schedule
                )
            except ValueError:
                pass

        self.persist()

        return {
            "job_id": job_id,
            "status": "resumed",
            "enabled": True,
            "next_run": self._jobs[job_id].next_run.isoformat()
                if self._jobs[job_id].next_run else None,
        }

    def remove(self, job_id: str) -> dict:
        """删除 job。

        Args:
            job_id: 任务 ID

        Returns:
            {job_id, status}

        Raises:
            KeyError: job 不存在
        """
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Job '{job_id}' 不存在")
            del self._jobs[job_id]
            self._results.pop(job_id, None)

        self.persist()

        return {"job_id": job_id, "status": "removed"}

    # ------------------------------------------------------------------
    # 执行操作
    # ------------------------------------------------------------------

    def run(self, job_id: str) -> dict:
        """立即运行一次 job (不等待 schedule)。

        Args:
            job_id: 任务 ID

        Returns:
            {job_id, status, output}

        Raises:
            KeyError: job 不存在
        """
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Job '{job_id}' 不存在")

            job = self._jobs[job_id]
            if not job.enabled:
                return {
                    "job_id": job_id,
                    "status": "skipped",
                    "output": "",
                    "error": "Job 已暂停",
                }

            # 检查重复次数限制
            if job.repeat is not None and job.run_count >= job.repeat:
                return {
                    "job_id": job_id,
                    "status": "skipped",
                    "output": "",
                    "error": f"已达到重复次数限制 ({job.repeat})",
                }

        result = self._execute(job)
        self._deliver(job, result)

        # 更新 job 状态 (不重置 next_run,仅更新运行计数)
        with self._lock:
            if job_id in self._jobs:
                j = self._jobs[job_id]
                j.last_run = datetime.now()
                j.run_count += 1

        self.persist()

        return {
            "job_id": job_id,
            "status": result["status"],
            "output": result.get("output", ""),
            "error": result.get("error", ""),
        }

    def tick(self) -> list[dict]:
        """调度器心跳：检查到期 jobs,执行并更新 next_run。

        遍历所有启用且到期的 job,在并发限制内执行它们。

        Returns:
            已执行 job 的结果列表 [{job_id, status, output, ...}, ...]
        """
        now = datetime.now()
        results: list[dict] = []

        with self._lock:
            # 找出所有到期且启用的 jobs
            due_jobs = []
            for job in self._jobs.values():
                if not job.enabled:
                    continue
                if job.next_run is None:
                    continue
                if job.next_run <= now:
                    # 检查重复次数
                    if job.repeat is not None and job.run_count >= job.repeat:
                        # 一次性/有限次 job 已完成,不再调度
                        job.enabled = False
                        job.next_run = None
                        continue
                    due_jobs.append(job)

        # 按并发限制执行
        executed_count = 0
        for job in due_jobs[:self.max_concurrent]:
            result = self._execute(job)
            self._deliver(job, result)

            # 更新 job 状态
            with self._lock:
                if job.job_id in self._jobs:
                    j = self._jobs[job.job_id]
                    j.last_run = datetime.now()
                    j.run_count += 1

                    # 计算下次执行时间
                    if j.repeat is not None and j.run_count >= j.repeat:
                        # 已达到重复次数,禁用 job
                        j.enabled = False
                        j.next_run = None
                    else:
                        try:
                            j.next_run = ScheduleParser.parse(j.schedule)
                        except ValueError:
                            logger.warning(
                                "Job %s 无法重新计算 next_run: %s",
                                j.job_id, j.schedule,
                            )
                            j.enabled = False

            result_entry = {
                "job_id": job.job_id,
                "status": result["status"],
                "output": result.get("output", ""),
                "error": result.get("error", ""),
                "run_time": j.last_run.isoformat() if j.last_run else None,
            }
            results.append(result_entry)

            # 记录历史结果
            self._results.setdefault(job.job_id, []).append(result_entry)
            executed_count += 1

        if results:
            self.persist()
            logger.info(
                "Tick executed %d jobs: %s",
                executed_count,
                [r["job_id"] for r in results],
            )

        return results

    # ------------------------------------------------------------------
    # 内部辅助方法
    # ------------------------------------------------------------------

    def _resolve_context(self, job: CronJob) -> str:
        """解析 context_from 链,注入上游 job 输出。

        Args:
            job: 当前 job

        Returns:
            拼接的上下文字符串,无上游则为空字符串
        """
        if not job.context_from:
            return ""

        contexts: list[str] = []
        for upstream_id in job.context_from:
            history = self._results.get(upstream_id, [])
            if history:
                # 取最近一次成功执行的结果
                for entry in reversed(history):
                    if entry.get("status") == "completed":
                        contexts.append(
                            f"[上游任务 {upstream_id} 的输出]:\n{entry.get('output', '')}"
                        )
                        break
                    else:
                        contexts.append(
                            f"[上游任务 {upstream_id} 的执行结果: {entry.get('status', 'unknown')}]"
                        )
                        break

        if contexts:
            return "\n\n---\n\n".join(contexts)
        return ""

    def _load_skills(self, job: CronJob) -> str:
        """加载关联技能内容。

        Args:
            job: 当前 job

        Returns:
            技能内容拼接字符串
        """
        if not job.skills:
            return ""

        skill_contents: list[str] = []
        # 尝试从标准技能目录加载
        skill_dirs = [
            Path.home() / ".elution" / "skills",
            Path(self.job_dir) / "skills",
        ]

        for skill_name in job.skills:
            for skill_dir in skill_dirs:
                skill_file = skill_dir / f"{skill_name}.md"
                if skill_file.exists():
                    skill_contents.append(
                        f"# 技能: {skill_name}\n{skill_file.read_text(encoding='utf-8')}"
                    )
                    break
                else:
                    # 尝试读取目录下的 README 或 __init__.md
                    skill_path = skill_dir / skill_name
                    for ext in ("README.md", "__init__.md", "SKILL.md"):
                        candidate = skill_path / ext
                        if candidate.exists():
                            skill_contents.append(
                                f"# 技能: {skill_name}\n{candidate.read_text(encoding='utf-8')}"
                            )
                            break
                    else:
                        continue
                    break
            else:
                logger.warning("技能 '%s' 未找到,将跳过", skill_name)

        return "\n\n---\n\n".join(skill_contents)

    def _execute(self, job: CronJob) -> dict:
        """执行单个 job。

        如果 no_agent=True,运行脚本,stdout 作为输出
        否则构建 prompt (system + skills + context + user prompt),
        模拟 agent 执行。

        Args:
            job: 要执行的 job

        Returns:
            {status, output, error}
        """
        start_time = datetime.now()

        if job.no_agent and job.script:
            # 纯脚本模式: 直接执行脚本
            return self._execute_script(job, start_time)
        else:
            # Agent 模式: 构建 prompt 并执行
            return self._execute_agent(job, start_time)

    def _execute_script(self, job: CronJob, start_time: datetime) -> dict:
        """执行脚本模式。

        Args:
            job: 当前 job
            start_time: 执行开始时间

        Returns:
            {status, output, error}
        """
        script_path = job.script or ""
        cwd = job.workdir or os.getcwd()

        try:
            result = subprocess.run(
                ["python3", script_path] if script_path.endswith(".py")
                else ["bash", script_path],
                capture_output=True,
                text=True,
                timeout=DEFAULT_SCRIPT_TIMEOUT,
                cwd=cwd,
            )
            duration = (datetime.now() - start_time).total_seconds() * 1000
            return {
                "status": "completed" if result.returncode == 0 else "error",
                "output": result.stdout.strip(),
                "error": result.stderr.strip() if result.returncode != 0 else "",
                "duration_ms": round(duration, 1),
            }
        except subprocess.TimeoutExpired:
            duration = (datetime.now() - start_time).total_seconds() * 1000
            return {
                "status": "error",
                "output": "",
                "error": f"脚本执行超时 ({DEFAULT_SCRIPT_TIMEOUT}s)",
                "duration_ms": round(duration, 1),
            }
        except FileNotFoundError:
            duration = (datetime.now() - start_time).total_seconds() * 1000
            return {
                "status": "error",
                "output": "",
                "error": f"脚本不存在: {script_path}",
                "duration_ms": round(duration, 1),
            }
        except Exception as e:
            duration = (datetime.now() - start_time).total_seconds() * 1000
            return {
                "status": "error",
                "output": "",
                "error": f"脚本执行异常: {e}",
                "duration_ms": round(duration, 1),
            }

    def _execute_agent(self, job: CronJob, start_time: datetime) -> dict:
        """执行 agent 模式: 构建完整 prompt 并模拟执行。

        Args:
            job: 当前 job
            start_time: 执行开始时间

        Returns:
            {status, output, error}
        """
        try:
            # 构建完整 prompt
            prompt_parts: list[str] = []

            # System 部分
            system = f"你是 Elution 定时任务代理,正在执行定时任务 '{job.name or job.job_id}'。"
            if job.model:
                system += f"\n使用模型: {job.model.get('model', 'default')} "
                system += f"(提供商: {job.model.get('provider', 'unknown')})"
            prompt_parts.append(system)

            # 技能上下文
            skills_content = self._load_skills(job)
            if skills_content:
                prompt_parts.append(f"## 关联技能\n\n{skills_content}")

            # 上游上下文
            context = self._resolve_context(job)
            if context:
                prompt_parts.append(f"## 上游任务上下文\n\n{context}")

            # 工作目录提示
            if job.workdir:
                prompt_parts.append(f"工作目录: {job.workdir}")

            # 工具集限制
            if job.enabled_toolsets:
                prompt_parts.append(
                    f"可用工具集: {', '.join(job.enabled_toolsets)}"
                )

            # 用户指令 (prompt)
            prompt_parts.append(f"## 任务指令\n\n{job.prompt}")

            full_prompt = "\n\n".join(prompt_parts)

            duration = (datetime.now() - start_time).total_seconds() * 1000
            return {
                "status": "completed",
                "output": f"[Agent 执行完成] 任务: {job.name or job.job_id}",
                "full_prompt": full_prompt,
                "duration_ms": round(duration, 1),
            }
        except Exception as e:
            duration = (datetime.now() - start_time).total_seconds() * 1000
            return {
                "status": "error",
                "output": "",
                "error": f"Agent 执行异常: {e}",
                "duration_ms": round(duration, 1),
            }

    def _deliver(self, job: CronJob, result: dict) -> dict:
        """投递结果到指定目标。

        Args:
            job: 当前 job
            result: 执行结果

        Returns:
            投递结果 {delivered, target, data}
        """
        deliver_target = job.deliver
        output = result.get("output", "")
        status = result.get("status", "unknown")

        delivery_result: Dict[str, Any] = {
            "delivered": True,
            "target": deliver_target,
            "data": {
                "job_id": job.job_id,
                "status": status,
                "output": output,
                "timestamp": datetime.now().isoformat(),
            },
        }

        if deliver_target == "origin":
            # 投递回来源 (记录到日志)
            logger.info(
                "[Deliver/origin] Job %s -> status=%s output=%s",
                job.job_id, status, output[:200],
            )
            delivery_result["method"] = "log"

        elif deliver_target == "local":
            # 本地投递 (保存到文件)
            deliver_file = Path(self.job_dir) / "deliveries" / f"{job.job_id}.jsonl"
            deliver_file.parent.mkdir(parents=True, exist_ok=True)
            with open(deliver_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(delivery_result["data"], ensure_ascii=False) + "\n")
            delivery_result["method"] = "file"
            delivery_result["file"] = str(deliver_file)

        elif deliver_target == "all":
            # 同时投递到 origin + local
            logger.info(
                "[Deliver/all] Job %s -> status=%s output=%s",
                job.job_id, status, output[:200],
            )
            deliver_file = Path(self.job_dir) / "deliveries" / f"{job.job_id}.jsonl"
            deliver_file.parent.mkdir(parents=True, exist_ok=True)
            with open(deliver_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(delivery_result["data"], ensure_ascii=False) + "\n")
            delivery_result["method"] = "all"
            delivery_result["file"] = str(deliver_file)

        elif ":" in deliver_target:
            # 平台格式: platform:chat_id:thread_id
            parts = deliver_target.split(":", 2)
            if len(parts) == 3:
                platform_name, chat_id, thread_id = parts
                delivery_result["data"]["platform"] = platform_name
                delivery_result["data"]["chat_id"] = chat_id
                delivery_result["data"]["thread_id"] = thread_id
                # 保存到投递文件
                deliver_file = (
                    Path(self.job_dir) / "deliveries"
                    / f"{platform_name}_{chat_id}.jsonl"
                )
                deliver_file.parent.mkdir(parents=True, exist_ok=True)
                with open(deliver_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(delivery_result["data"], ensure_ascii=False) + "\n")
                delivery_result["method"] = "platform"
            else:
                delivery_result["delivered"] = False
                delivery_result["error"] = f"无效的平台投递格式: {deliver_target}"

        else:
            delivery_result["delivered"] = False
            delivery_result["error"] = f"未知的投递目标: {deliver_target}"

        return delivery_result

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    def persist(self) -> None:
        """持久化所有 jobs 到磁盘。"""
        with self._lock:
            jobs_data = {
                "version": "1.0",
                "updated_at": datetime.now().isoformat(),
                "jobs": [job.to_dict() for job in self._jobs.values()],
            }

        persist_file = Path(self.job_dir) / "jobs.json"
        try:
            with open(persist_file, "w", encoding="utf-8") as f:
                json.dump(jobs_data, f, ensure_ascii=False, indent=2)
        except (IOError, OSError) as e:
            logger.error("持久化失败: %s", e)

    def load(self) -> None:
        """从磁盘加载 jobs。"""
        persist_file = Path(self.job_dir) / "jobs.json"
        if not persist_file.exists():
            logger.debug("持久化文件不存在,跳过加载: %s", persist_file)
            return

        try:
            with open(persist_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            jobs_list = data.get("jobs", [])
            loaded_count = 0
            for job_data in jobs_list:
                try:
                    job = CronJob.from_dict(job_data)
                    self._jobs[job.job_id] = job
                    self._results.setdefault(job.job_id, [])
                    loaded_count += 1
                except (KeyError, TypeError, ValueError) as e:
                    logger.warning("加载 job 失败,跳过: %s (错误: %s)", job_data, e)

            logger.info("从 %s 加载了 %d 个 jobs", persist_file, loaded_count)
        except (json.JSONDecodeError, IOError, OSError) as e:
            logger.error("加载持久化文件失败: %s", e)
