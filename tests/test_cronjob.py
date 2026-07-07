"""Elution CronJob 调度引擎测试套件。

覆盖:
  1. TestScheduleParser: 调度表达式解析 (10+ 测试)
  2. TestCronSchedulerCreate: job 创建 (8+ 测试)
  3. TestCronSchedulerCRUD: CRUD 操作 (8+ 测试)
  4. TestCronSchedulerTick: tick 心跳执行 (10+ 测试)
  5. TestCronDeliver: 投递机制 (6+ 测试)
  6. TestCronJobTool: 工具接口 (8+ 测试)
  7. TestPersistence: 持久化 (6+ 测试)

每个测试使用独立临时目录,互不干扰。
"""

import json
import os
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch, MagicMock

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pytest

from src.core.cronjob import (
    CronJob,
    CronScheduler,
    JobResult,
    ScheduleParser,
    DEFAULT_DELIVER,
)
from src.core.cron_tool import CronJobTool


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def scheduler():
    """创建使用临时目录的 CronScheduler。"""
    tmpdir = tempfile.mkdtemp()
    return CronScheduler(job_dir=tmpdir, max_concurrent=3)


@pytest.fixture
def scheduler_with_job(scheduler):
    """预创建一个基本 job 的调度器。"""
    result = scheduler.create(
        prompt="测试任务",
        schedule="1s",
        name="测试任务",
    )
    return scheduler, result["job_id"]


@pytest.fixture
def tool(scheduler):
    """创建 CronJobTool 实例。"""
    return CronJobTool(scheduler)


@pytest.fixture
def script_file(tmp_path):
    """创建测试用 Python 脚本。"""
    script = tmp_path / "test_script.py"
    script.write_text("print('hello from script')\n")
    return str(script)


@pytest.fixture
def shell_script(tmp_path):
    """创建测试用 Shell 脚本。"""
    script = tmp_path / "test_script.sh"
    script.write_text("#!/bin/bash\necho 'shell output'\n")
    script.chmod(0o755)
    return str(script)


# ============================================================================
# 1. TestScheduleParser — 调度表达式解析 (12 测试)
# ============================================================================

class TestScheduleParser:
    """调度表达式解析测试。"""

    def test_parse_minutes(self):
        """解析 '30m' 返回 30 分钟后。"""
        now = datetime.now()
        result = ScheduleParser.parse("30m")
        delta = (result - now).total_seconds()
        assert 1790 <= delta <= 1810  # ~30 分钟 (允许 10 秒误差)

    def test_parse_hours(self):
        """解析 '2h' 返回 2 小时后。"""
        now = datetime.now()
        result = ScheduleParser.parse("2h")
        delta = (result - now).total_seconds()
        assert 7190 <= delta <= 7210  # ~2 小时

    def test_parse_days(self):
        """解析 '1d' 返回 1 天后。"""
        now = datetime.now()
        result = ScheduleParser.parse("1d")
        delta = (result - now).total_seconds()
        assert 86390 <= delta <= 86410  # ~1 天

    def test_parse_weeks(self):
        """解析 '1w' 返回 1 周后。"""
        now = datetime.now()
        result = ScheduleParser.parse("1w")
        delta = (result - now).total_seconds()
        assert 604790 <= delta <= 604810  # ~1 周

    def test_parse_seconds(self):
        """解析 '1s' 返回 1 秒后。"""
        now = datetime.now()
        result = ScheduleParser.parse("1s")
        delta = (result - now).total_seconds()
        assert 0.9 <= delta <= 1.1

    def test_parse_every_prefix(self):
        """解析 'every 2h' 返回 2 小时后。"""
        now = datetime.now()
        result = ScheduleParser.parse("every 2h")
        delta = (result - now).total_seconds()
        assert 7190 <= delta <= 7210

    def test_parse_every_minutes(self):
        """解析 'every 30m' 返回 30 分钟后。"""
        now = datetime.now()
        result = ScheduleParser.parse("every 30m")
        delta = (result - now).total_seconds()
        assert 1790 <= delta <= 1810

    def test_parse_every_case_insensitive(self):
        """解析 'EVERY 1H' (大小写不敏感)。"""
        now = datetime.now()
        result = ScheduleParser.parse("EVERY 1H")
        delta = (result - now).total_seconds()
        assert 3590 <= delta <= 3610

    def test_parse_cron_format(self):
        """解析 cron 5 字段格式 '0 9 * * *'。"""
        result = ScheduleParser.parse("0 9 * * *")
        assert result.minute == 0
        assert result.hour == 9

    def test_parse_cron_specific_time(self):
        """解析 cron 格式 '30 14 * * *' (14:30)。"""
        result = ScheduleParser.parse("30 14 * * *")
        assert result.hour == 14
        assert result.minute == 30

    def test_parse_iso_timestamp(self):
        """解析 ISO 时间戳返回精确时间。"""
        target = "2026-12-25T10:00:00"
        result = ScheduleParser.parse(target)
        assert result.year == 2026
        assert result.month == 12
        assert result.day == 25
        assert result.hour == 10
        assert result.minute == 0

    def test_parse_invalid_format(self):
        """无效格式抛出 ValueError。"""
        with pytest.raises(ValueError):
            ScheduleParser.parse("not_a_valid_format")

    def test_parse_empty_string(self):
        """空字符串抛出 ValueError。"""
        with pytest.raises(ValueError):
            ScheduleParser.parse("")

    def test_parse_iso_date_only(self):
        """纯日期 ISO 格式 (不含 T)。"""
        # 不含 T 的不被识别为 ISO,应抛错
        with pytest.raises(ValueError):
            ScheduleParser.parse("2026-06-01")


# ============================================================================
# 2. TestCronSchedulerCreate — job 创建 (10 测试)
# ============================================================================

class TestCronSchedulerCreate:
    """job 创建测试。"""

    def test_create_basic_job(self, scheduler):
        """创建基本 job。"""
        result = scheduler.create(
            prompt="每日报告",
            schedule="0 9 * * *",
        )
        assert result["status"] == "created"
        assert "job_id" in result
        assert "next_run" in result
        assert len(result["job_id"]) > 0

    def test_create_with_name(self, scheduler):
        """创建带名称的 job。"""
        result = scheduler.create(
            prompt="每日报告",
            schedule="30m",
            name="每日报告任务",
        )
        assert result["name"] == "每日报告任务"

    def test_create_with_skills(self, scheduler):
        """创建带技能列表的 job。"""
        result = scheduler.create(
            prompt="分析日志",
            schedule="1h",
            skills=["log_analyzer", "report_generator"],
        )
        assert result["status"] == "created"
        jobs = scheduler.list_jobs()
        job = jobs[0]
        assert "log_analyzer" in job["skills"]
        assert "report_generator" in job["skills"]

    def test_create_script_mode(self, scheduler, script_file):
        """创建脚本模式 job。"""
        result = scheduler.create(
            prompt="",
            schedule="10m",
            script=script_file,
            no_agent=True,
        )
        assert result["status"] == "created"
        jobs = scheduler.list_jobs()
        assert jobs[0]["no_agent"] is True

    def test_create_with_model_override(self, scheduler):
        """创建带模型覆盖的 job。"""
        result = scheduler.create(
            prompt="总结新闻",
            schedule="every 4h",
            model={"provider": "openai", "model": "gpt-4"},
        )
        assert result["status"] == "created"
        jobs = scheduler.list_jobs()
        assert jobs[0]["model"] == {"provider": "openai", "model": "gpt-4"}

    def test_create_one_time_job(self, scheduler):
        """创建一次性 job (repeat=1)。"""
        result = scheduler.create(
            prompt="一次性任务",
            schedule="2026-07-01T00:00:00",
            repeat=1,
        )
        assert result["status"] == "created"
        jobs = scheduler.list_jobs()
        assert jobs[0]["repeat"] == 1

    def test_create_next_run_correct(self, scheduler):
        """创建后 next_run 正确解析。"""
        result = scheduler.create(
            prompt="测试",
            schedule="5m",
        )
        assert "next_run" in result
        # next_run 应在未来
        next_run = datetime.fromisoformat(result["next_run"])
        assert next_run > datetime.now() - timedelta(seconds=5)

    def test_create_without_prompt_raises(self, scheduler):
        """缺少 prompt 抛出 ValueError。"""
        with pytest.raises(ValueError, match="prompt"):
            scheduler.create(schedule="30m")

    def test_create_without_schedule_raises(self, scheduler):
        """缺少 schedule 抛出 ValueError。"""
        with pytest.raises(ValueError, match="schedule"):
            scheduler.create(prompt="测试")

    def test_create_with_custom_job_id(self, scheduler):
        """使用自定义 job_id 创建。"""
        result = scheduler.create(
            prompt="测试",
            schedule="1h",
            job_id="custom-id-001",
        )
        assert result["job_id"] == "custom-id-001"

    def test_create_with_deliver(self, scheduler):
        """创建指定投递目标的 job。"""
        result = scheduler.create(
            prompt="测试",
            schedule="1h",
            deliver="platform:slack:channel123",
        )
        jobs = scheduler.list_jobs()
        assert jobs[0]["deliver"] == "platform:slack:channel123"

    def test_create_with_context_from(self, scheduler):
        """创建带上游依赖的 job。"""
        # 先创建上游
        scheduler.create(
            prompt="上游任务",
            schedule="5m",
            job_id="upstream-001",
        )
        result = scheduler.create(
            prompt="下游任务",
            schedule="10m",
            context_from=["upstream-001"],
        )
        assert result["status"] == "created"
        jobs = scheduler.list_jobs()
        downstream = [j for j in jobs if j["prompt"] == "下游任务"][0]
        assert "upstream-001" in downstream["context_from"]


# ============================================================================
# 3. TestCronSchedulerCRUD — CRUD 操作 (10 测试)
# ============================================================================

class TestCronSchedulerCRUD:
    """CRUD 操作测试。"""

    def test_list_all_jobs(self, scheduler):
        """列出所有 jobs。"""
        scheduler.create(prompt="A", schedule="1h")
        scheduler.create(prompt="B", schedule="2h")
        jobs = scheduler.list_jobs()
        assert len(jobs) == 2

    def test_list_filter_enabled(self, scheduler):
        """按 enabled 过滤。"""
        scheduler.create(prompt="A", schedule="1h", job_id="job-a", enabled=True)
        scheduler.create(prompt="B", schedule="1h", job_id="job-b", enabled=False)
        enabled_jobs = scheduler.list_jobs(filter_enabled=True)
        disabled_jobs = scheduler.list_jobs(filter_enabled=False)
        assert len(enabled_jobs) == 1
        assert len(disabled_jobs) == 1
        assert enabled_jobs[0]["job_id"] == "job-a"

    def test_update_job(self, scheduler):
        """更新 job 配置。"""
        result = scheduler.create(prompt="旧提示", schedule="1h", job_id="update-me")
        update_result = scheduler.update("update-me", prompt="新提示", name="新名称")
        assert update_result["status"] == "updated"
        jobs = scheduler.list_jobs()
        job = jobs[0]
        assert job["prompt"] == "新提示"
        assert job["name"] == "新名称"

    def test_update_nonexistent_raises(self, scheduler):
        """更新不存在的 job 抛出 KeyError。"""
        with pytest.raises(KeyError):
            scheduler.update("not-found", prompt="x")

    def test_pause_job(self, scheduler):
        """暂停 job。"""
        result = scheduler.create(prompt="测试", schedule="1h", job_id="pause-me")
        pause_result = scheduler.pause("pause-me")
        assert pause_result["status"] == "paused"
        assert pause_result["enabled"] is False

    def test_resume_job(self, scheduler):
        """恢复 job。"""
        result = scheduler.create(prompt="测试", schedule="1h", job_id="resume-me")
        scheduler.pause("resume-me")
        resume_result = scheduler.resume("resume-me")
        assert resume_result["status"] == "resumed"
        assert resume_result["enabled"] is True
        assert "next_run" in resume_result

    def test_remove_job(self, scheduler):
        """删除 job。"""
        scheduler.create(prompt="A", schedule="1h", job_id="rm-a")
        scheduler.create(prompt="B", schedule="2h", job_id="rm-b")
        remove_result = scheduler.remove("rm-a")
        assert remove_result["status"] == "removed"
        assert len(scheduler.list_jobs()) == 1

    def test_remove_nonexistent_raises(self, scheduler):
        """删除不存在的 job 抛出 KeyError。"""
        with pytest.raises(KeyError):
            scheduler.remove("not-found")

    def test_pause_then_tick_skips(self, scheduler):
        """暂停后 tick 不执行。"""
        result = scheduler.create(
            prompt="测试",
            schedule="1s",
            job_id="skip-me",
        )
        scheduler.pause("skip-me")
        time.sleep(1.1)
        results = scheduler.tick()
        # 已暂停的 job 不应被执行
        for r in results:
            assert r["job_id"] != "skip-me"

    def test_resume_then_tick_runs(self, scheduler):
        """恢复后 tick 执行。"""
        result = scheduler.create(
            prompt="测试",
            schedule="1s",
            job_id="resume-run",
        )
        scheduler.pause("resume-run")
        scheduler.resume("resume-run")
        time.sleep(1.1)
        # 重新设置 next_run 为过去
        with scheduler._lock:
            scheduler._jobs["resume-run"].next_run = datetime.now() - timedelta(seconds=5)
        results = scheduler.tick()
        assert any(r["job_id"] == "resume-run" for r in results)


# ============================================================================
# 4. TestCronSchedulerTick — tick 心跳执行 (12 测试)
# ============================================================================

class TestCronSchedulerTick:
    """tick 心跳执行测试。"""

    def test_tick_runs_due_job(self, scheduler):
        """tick 执行到期 job。"""
        scheduler.create(
            prompt="到期任务",
            schedule="1s",
            job_id="due-job",
        )
        # 手动设置 next_run 为过去
        with scheduler._lock:
            scheduler._jobs["due-job"].next_run = datetime.now() - timedelta(seconds=10)

        results = scheduler.tick()
        assert len(results) >= 1
        assert any(r["job_id"] == "due-job" for r in results)

    def test_tick_skips_not_due_job(self, scheduler):
        """tick 跳过未到期 job。"""
        scheduler.create(
            prompt="未到",
            schedule="1h",
            job_id="not-due",
        )
        results = scheduler.tick()
        assert len(results) == 0

    def test_tick_multiple_due_jobs(self, scheduler):
        """tick 执行多个到期 job。"""
        for i in range(3):
            scheduler.create(
                prompt=f"任务{i}",
                schedule="1s",
                job_id=f"multi-{i}",
            )
        with scheduler._lock:
            for jid in [f"multi-{i}" for i in range(3)]:
                scheduler._jobs[jid].next_run = datetime.now() - timedelta(seconds=5)

        results = scheduler.tick()
        assert len(results) == 3

    def test_tick_respects_max_concurrent(self, scheduler):
        """tick 尊重并发限制。"""
        sched = CronScheduler(job_dir=tempfile.mkdtemp(), max_concurrent=2)
        for i in range(5):
            sched.create(
                prompt=f"并发测试{i}",
                schedule="1s",
                job_id=f"concurrent-{i}",
            )
        with sched._lock:
            for jid in [f"concurrent-{i}" for i in range(5)]:
                sched._jobs[jid].next_run = datetime.now() - timedelta(seconds=5)

        results = sched.tick()
        assert len(results) == 2  # 不超过 max_concurrent

    def test_tick_no_agent_script_mode(self, scheduler, script_file):
        """tick 执行 no_agent 脚本模式。"""
        scheduler.create(
            prompt="",
            schedule="1s",
            job_id="script-job",
            script=script_file,
            no_agent=True,
        )
        with scheduler._lock:
            scheduler._jobs["script-job"].next_run = datetime.now() - timedelta(seconds=5)

        results = scheduler.tick()
        assert any(r["job_id"] == "script-job" for r in results)
        script_result = next(r for r in results if r["job_id"] == "script-job")
        assert script_result["status"] == "completed"
        assert "hello from script" in script_result["output"]

    def test_tick_updates_run_count(self, scheduler):
        """tick 后 run_count 递增。"""
        scheduler.create(prompt="计数", schedule="1s", job_id="count-me")
        with scheduler._lock:
            scheduler._jobs["count-me"].next_run = datetime.now() - timedelta(seconds=5)

        scheduler.tick()
        job = scheduler.list_jobs()[0]
        assert job["run_count"] == 1

        # 第二次 tick
        with scheduler._lock:
            scheduler._jobs["count-me"].next_run = datetime.now() - timedelta(seconds=5)
        scheduler.tick()
        job = scheduler.list_jobs()[0]
        assert job["run_count"] == 2

    def test_tick_respects_repeat_limit(self, scheduler):
        """tick 尊重 repeat 次数限制。"""
        scheduler.create(
            prompt="有限次",
            schedule="1s",
            job_id="limited",
            repeat=2,
        )
        # 第一次执行
        with scheduler._lock:
            scheduler._jobs["limited"].next_run = datetime.now() - timedelta(seconds=5)
        scheduler.tick()

        # 第二次执行
        with scheduler._lock:
            scheduler._jobs["limited"].next_run = datetime.now() - timedelta(seconds=5)
        scheduler.tick()

        # 已达 repeat=2, job 应被禁用
        job = scheduler.list_jobs()[0]
        assert job["run_count"] == 2
        assert job["enabled"] is False

    def test_tick_disabled_job_skipped(self, scheduler):
        """tick 跳过禁用的 job。"""
        scheduler.create(
            prompt="已禁用",
            schedule="1s",
            job_id="disabled",
            enabled=False,
        )
        with scheduler._lock:
            scheduler._jobs["disabled"].next_run = datetime.now() - timedelta(seconds=5)

        results = scheduler.tick()
        assert len(results) == 0

    def test_tick_resolves_context_from(self, scheduler):
        """tick 解析 context_from 链。"""
        # 创建上游 job 并手动写入历史结果
        scheduler.create(
            prompt="上游",
            schedule="1s",
            job_id="ctx-upstream",
        )
        scheduler.create(
            prompt="下游",
            schedule="1s",
            job_id="ctx-downstream",
            context_from=["ctx-upstream"],
        )
        # 手动模拟上游执行结果
        scheduler._results["ctx-upstream"] = [
            {"job_id": "ctx-upstream", "status": "completed", "output": "上游输出数据"}
        ]
        # 验证 context 解析
        with scheduler._lock:
            ctx_job = scheduler._jobs["ctx-downstream"]
        context = scheduler._resolve_context(ctx_job)
        assert "上游输出数据" in context

    def test_tick_agent_mode_output(self, scheduler):
        """tick 执行 agent 模式返回正确输出。"""
        scheduler.create(
            prompt="请生成一份报告",
            schedule="1s",
            job_id="agent-job",
            name="报告生成",
        )
        with scheduler._lock:
            scheduler._jobs["agent-job"].next_run = datetime.now() - timedelta(seconds=5)

        results = scheduler.tick()
        agent_result = next(r for r in results if r["job_id"] == "agent-job")
        assert agent_result["status"] == "completed"
        assert "报告生成" in agent_result["output"]

    def test_tick_empty_scheduler(self, scheduler):
        """空调度器 tick 返回空列表。"""
        results = scheduler.tick()
        assert results == []

    def test_tick_script_error(self, scheduler):
        """tick 执行不存在的脚本返回 error。"""
        scheduler.create(
            prompt="",
            schedule="1s",
            job_id="bad-script",
            script="/nonexistent/script.py",
            no_agent=True,
        )
        with scheduler._lock:
            scheduler._jobs["bad-script"].next_run = datetime.now() - timedelta(seconds=5)

        results = scheduler.tick()
        bad_result = next(r for r in results if r["job_id"] == "bad-script")
        assert bad_result["status"] == "error"
        assert "No such file" in bad_result["error"]


# ============================================================================
# 5. TestCronDeliver — 投递机制 (8 测试)
# ============================================================================

class TestCronDeliver:
    """投递机制测试。"""

    def test_deliver_origin(self, scheduler):
        """投递到 origin (日志)。"""
        scheduler.create(
            prompt="测试", schedule="1h", job_id="deliver-origin",
            deliver="origin",
        )
        with scheduler._lock:
            job = scheduler._jobs["deliver-origin"]
        result = scheduler._deliver(job, {"status": "completed", "output": "数据"})
        assert result["delivered"] is True
        assert result["method"] == "log"
        assert result["target"] == "origin"

    def test_deliver_local(self, scheduler):
        """投递到 local (文件)。"""
        scheduler.create(
            prompt="测试", schedule="1h", job_id="deliver-local",
            deliver="local",
        )
        with scheduler._lock:
            job = scheduler._jobs["deliver-local"]
        result = scheduler._deliver(job, {"status": "completed", "output": "本地数据"})
        assert result["delivered"] is True
        assert result["method"] == "file"
        assert Path(result["file"]).exists()
        # 检查文件内容
        with open(result["file"]) as f:
            content = json.loads(f.readline())
        assert content["job_id"] == "deliver-local"

    def test_deliver_all(self, scheduler):
        """投递到 all (origin + local)。"""
        scheduler.create(
            prompt="测试", schedule="1h", job_id="deliver-all",
            deliver="all",
        )
        with scheduler._lock:
            job = scheduler._jobs["deliver-all"]
        result = scheduler._deliver(job, {"status": "completed", "output": "全量数据"})
        assert result["delivered"] is True
        assert result["method"] == "all"
        assert Path(result["file"]).exists()

    def test_deliver_platform(self, scheduler):
        """投递到 platform:chat_id:thread_id 格式。"""
        scheduler.create(
            prompt="测试", schedule="1h", job_id="deliver-platform",
            deliver="platform:slack:thread123",
        )
        with scheduler._lock:
            job = scheduler._jobs["deliver-platform"]
        result = scheduler._deliver(job, {"status": "completed", "output": "平台数据"})
        assert result["delivered"] is True
        assert result["method"] == "platform"
        assert result["data"]["platform"] == "platform"
        assert result["data"]["chat_id"] == "slack"
        assert result["data"]["thread_id"] == "thread123"

    def test_deliver_unknown_target(self, scheduler):
        """未知投递目标返回错误。"""
        scheduler.create(
            prompt="测试", schedule="1h", job_id="bad-deliver",
            deliver="unknown_target",
        )
        with scheduler._lock:
            job = scheduler._jobs["bad-deliver"]
        result = scheduler._deliver(job, {"status": "completed", "output": "数据"})
        assert result["delivered"] is False
        assert "未知" in result["error"]

    def test_deliver_result_contains_timestamp(self, scheduler):
        """投递结果包含时间戳。"""
        scheduler.create(
            prompt="测试", schedule="1h", job_id="ts-test",
            deliver="local",
        )
        with scheduler._lock:
            job = scheduler._jobs["ts-test"]
        result = scheduler._deliver(job, {"status": "completed", "output": "数据"})
        assert "timestamp" in result["data"]

    def test_deliver_default_is_local(self, scheduler):
        """默认投递目标为 local。"""
        scheduler.create(
            prompt="测试", schedule="1h", job_id="default-deliver",
        )
        with scheduler._lock:
            job = scheduler._jobs["default-deliver"]
        assert job.deliver == "local"

    def test_deliver_file_content_correct(self, scheduler):
        """投递文件内容格式正确。"""
        scheduler.create(
            prompt="测试", schedule="1h", job_id="content-test",
            deliver="local",
        )
        with scheduler._lock:
            job = scheduler._jobs["content-test"]
        result = scheduler._deliver(job, {"status": "completed", "output": "测试内容"})
        # 读取文件并验证 JSON 格式
        with open(result["file"]) as f:
            line = f.readline()
        data = json.loads(line)
        assert data["status"] == "completed"
        assert data["output"] == "测试内容"
        assert "job_id" in data


# ============================================================================
# 6. TestCronJobTool — 工具接口 (10 测试)
# ============================================================================

class TestCronJobTool:
    """CronJobTool 工具接口测试。"""

    def test_execute_create(self, tool, scheduler):
        """execute create 操作。"""
        result = tool.execute({
            "action": "create",
            "prompt": "工具创建",
            "schedule": "30m",
            "name": "工具测试",
        })
        assert result["status"] == "created"
        assert "job_id" in result
        assert result["name"] == "工具测试"

    def test_execute_list(self, tool, scheduler):
        """execute list 操作。"""
        tool.execute({"action": "create", "prompt": "A", "schedule": "1h"})
        tool.execute({"action": "create", "prompt": "B", "schedule": "2h"})
        result = tool.execute({"action": "list"})
        assert "jobs" in result
        assert len(result["jobs"]) == 2

    def test_execute_update(self, tool, scheduler):
        """execute update 操作。"""
        create_result = tool.execute({
            "action": "create", "prompt": "旧", "schedule": "1h",
        })
        job_id = create_result["job_id"]
        result = tool.execute({
            "action": "update",
            "job_id": job_id,
            "prompt": "新提示",
        })
        assert result["status"] == "updated"

    def test_execute_pause(self, tool, scheduler):
        """execute pause 操作。"""
        create_result = tool.execute({
            "action": "create", "prompt": "暂停", "schedule": "1h",
        })
        result = tool.execute({
            "action": "pause",
            "job_id": create_result["job_id"],
        })
        assert result["status"] == "paused"

    def test_execute_resume(self, tool, scheduler):
        """execute resume 操作。"""
        create_result = tool.execute({
            "action": "create", "prompt": "恢复", "schedule": "1h",
        })
        job_id = create_result["job_id"]
        tool.execute({"action": "pause", "job_id": job_id})
        result = tool.execute({"action": "resume", "job_id": job_id})
        assert result["status"] == "resumed"

    def test_execute_remove(self, tool, scheduler):
        """execute remove 操作。"""
        create_result = tool.execute({
            "action": "create", "prompt": "删除", "schedule": "1h",
        })
        result = tool.execute({
            "action": "remove",
            "job_id": create_result["job_id"],
        })
        assert result["status"] == "removed"

    def test_execute_run(self, tool, scheduler):
        """execute run 操作。"""
        create_result = tool.execute({
            "action": "create", "prompt": "运行", "schedule": "1h",
        })
        result = tool.execute({
            "action": "run",
            "job_id": create_result["job_id"],
        })
        assert result["status"] == "completed"

    def test_execute_missing_action(self, tool):
        """缺少 action 参数返回错误。"""
        result = tool.execute({})
        assert result["status"] == "error"
        assert "action" in result["error"].lower() or "缺少" in result["error"]

    def test_execute_create_missing_prompt(self, tool):
        """create 时缺少 prompt 返回错误。"""
        result = tool.execute({
            "action": "create",
            "schedule": "30m",
        })
        assert result["status"] == "error"
        assert "prompt" in result["error"]

    def test_execute_create_missing_schedule(self, tool):
        """create 时缺少 schedule 返回错误。"""
        result = tool.execute({
            "action": "create",
            "prompt": "测试",
        })
        assert result["status"] == "error"
        assert "schedule" in result["error"]

    def test_execute_unknown_action(self, tool):
        """未知 action 返回错误。"""
        result = tool.execute({"action": "unknown"})
        assert result["status"] == "error"

    def test_execute_run_missing_job_id(self, tool):
        """run 时缺少 job_id 返回错误。"""
        result = tool.execute({"action": "run"})
        assert result["status"] == "error"
        assert "job_id" in result["error"]


# ============================================================================
# 7. TestPersistence — 持久化 (8 测试)
# ============================================================================

class TestPersistence:
    """持久化测试。"""

    def test_persist_creates_file(self, scheduler):
        """persist 创建持久化文件。"""
        scheduler.create(prompt="持久化测试", schedule="1h")
        scheduler.persist()
        persist_file = Path(scheduler.job_dir) / "jobs.json"
        assert persist_file.exists()

    def test_load_restores_jobs(self, scheduler):
        """load 恢复 jobs。"""
        scheduler.create(
            prompt="持久化 A", schedule="1h", job_id="p-a",
            name="任务 A",
        )
        scheduler.create(
            prompt="持久化 B", schedule="2h", job_id="p-b",
            deliver="origin",
        )
        scheduler.persist()

        # 重新加载
        new_scheduler = CronScheduler(job_dir=scheduler.job_dir)
        jobs = new_scheduler.list_jobs()
        assert len(jobs) == 2
        job_ids = {j["job_id"] for j in jobs}
        assert "p-a" in job_ids
        assert "p-b" in job_ids

    def test_load_preserves_next_run(self, scheduler):
        """加载后 next_run 正确。"""
        scheduler.create(prompt="时间", schedule="30m", job_id="time-test")
        scheduler.persist()

        new_scheduler = CronScheduler(job_dir=scheduler.job_dir)
        jobs = new_scheduler.list_jobs()
        job = jobs[0]
        assert job["next_run"] is not None
        # next_run 应可解析
        datetime.fromisoformat(job["next_run"])

    def test_load_preserves_enabled_state(self, scheduler):
        """加载后 enabled 状态保留。"""
        scheduler.create(prompt="启用", schedule="1h", job_id="en-a", enabled=True)
        scheduler.create(prompt="禁用", schedule="1h", job_id="en-b", enabled=False)
        scheduler.persist()

        new_scheduler = CronScheduler(job_dir=scheduler.job_dir)
        jobs = new_scheduler.list_jobs()
        job_map = {j["job_id"]: j for j in jobs}
        assert job_map["en-a"]["enabled"] is True
        assert job_map["en-b"]["enabled"] is False

    def test_persist_load_cycle(self, scheduler):
        """persist/load 循环数据一致。"""
        original = scheduler.create(
            prompt="循环测试",
            schedule="every 2h",
            job_id="cycle-test",
            name="循环任务",
            skills=["s1", "s2"],
            repeat=5,
            deliver="all",
        )

        scheduler.persist()
        new_scheduler = CronScheduler(job_dir=scheduler.job_dir)
        jobs = new_scheduler.list_jobs()

        assert len(jobs) == 1
        job = jobs[0]
        assert job["prompt"] == "循环测试"
        assert job["schedule"] == "every 2h"
        assert job["name"] == "循环任务"
        assert job["skills"] == ["s1", "s2"]
        assert job["repeat"] == 5
        assert job["deliver"] == "all"

    def test_load_empty_dir(self):
        """空目录加载不报错。"""
        tmpdir = tempfile.mkdtemp()
        sched = CronScheduler(job_dir=tmpdir)
        jobs = sched.list_jobs()
        assert jobs == []

    def test_load_preserves_run_count(self, scheduler):
        """加载后 run_count 保留。"""
        scheduler.create(prompt="计数", schedule="1s", job_id="persist-count")
        # 手动设置 run_count
        with scheduler._lock:
            scheduler._jobs["persist-count"].run_count = 5
            scheduler._jobs["persist-count"].last_run = datetime(2026, 1, 1, 0, 0, 0)
        scheduler.persist()

        new_scheduler = CronScheduler(job_dir=scheduler.job_dir)
        job = new_scheduler.list_jobs()[0]
        assert job["run_count"] == 5

    def test_load_preserves_deliver_config(self, scheduler):
        """加载后 deliver 配置保留。"""
        scheduler.create(
            prompt="投递配置",
            schedule="1h",
            job_id="deliver-config",
            deliver="platform:teams:channel456",
        )
        scheduler.persist()

        new_scheduler = CronScheduler(job_dir=scheduler.job_dir)
        job = new_scheduler.list_jobs()[0]
        assert job["deliver"] == "platform:teams:channel456"


# ============================================================================
# 8. CronJob DataClass 测试 (6 测试)
# ============================================================================

class TestCronJobDataclass:
    """CronJob 数据类测试。"""

    def test_default_values(self):
        """默认值正确。"""
        job = CronJob(
            job_id="test",
            prompt="测试",
            schedule="1h",
        )
        assert job.enabled is True
        assert job.no_agent is False
        assert job.skills == []
        assert job.context_from == []
        assert job.run_count == 0
        assert job.name is None

    def test_to_dict(self):
        """to_dict 序列化正确。"""
        job = CronJob(
            job_id="dict-test",
            name="字典测试",
            prompt="序列化",
            schedule="30m",
            created_at=datetime(2026, 1, 1, 12, 0, 0),
        )
        d = job.to_dict()
        assert d["job_id"] == "dict-test"
        assert isinstance(d["created_at"], str)
        assert d["created_at"] == "2026-01-01T12:00:00"

    def test_from_dict(self):
        """from_dict 反序列化正确。"""
        data = {
            "job_id": "from-dict",
            "name": "反序列化",
            "prompt": "测试",
            "schedule": "1h",
            "created_at": "2026-06-15T08:00:00",
            "last_run": "2026-06-15T09:00:00",
            "next_run": "2026-06-15T10:00:00",
            "enabled": True,
            "no_agent": False,
            "skills": ["skill-a"],
            "context_from": [],
            "enabled_toolsets": [],
            "run_count": 3,
            "repeat": None,
            "deliver": "local",
            "model": None,
            "script": None,
            "workdir": None,
        }
        job = CronJob.from_dict(data)
        assert job.job_id == "from-dict"
        assert isinstance(job.created_at, datetime)
        assert job.created_at.year == 2026
        assert job.run_count == 3
        assert job.skills == ["skill-a"]

    def test_roundtrip_serialization(self):
        """to_dict -> from_dict 往返一致。"""
        original = CronJob(
            job_id="roundtrip",
            name="往返测试",
            prompt="序列化往返",
            schedule="every 4h",
            repeat=10,
            deliver="all",
            skills=["s1", "s2"],
            model={"provider": "openai", "model": "gpt-4"},
            workdir="/tmp/work",
        )
        restored = CronJob.from_dict(original.to_dict())
        assert restored.job_id == original.job_id
        assert restored.name == original.name
        assert restored.prompt == original.prompt
        assert restored.schedule == original.schedule
        assert restored.repeat == original.repeat
        assert restored.deliver == original.deliver
        assert restored.skills == original.skills
        assert restored.model == original.model
        assert restored.workdir == original.workdir

    def test_job_result_dataclass(self):
        """JobResult 数据类默认值。"""
        result = JobResult(
            job_id="res-test",
            status="completed",
            output="成功输出",
        )
        assert result.job_id == "res-test"
        assert result.status == "completed"
        assert result.error == ""
        assert result.duration_ms == 0.0

    def test_job_with_all_fields(self):
        """包含所有字段的完整 job。"""
        job = CronJob(
            job_id="full-job",
            name="完整任务",
            prompt="完整 prompt",
            schedule="0 9 * * 1-5",
            repeat=5,
            deliver="platform:slack:ch1",
            skills=["a", "b"],
            model={"provider": "test", "model": "test-1"},
            script="/path/script.py",
            no_agent=True,
            context_from=["upstream1"],
            enabled_toolsets=["terminal", "read_file"],
            workdir="/workspace",
        )
        assert job.job_id == "full-job"
        assert job.enabled_toolsets == ["terminal", "read_file"]
        assert job.no_agent is True
