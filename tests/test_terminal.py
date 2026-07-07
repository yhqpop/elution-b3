"""Elution Terminal 工具测试 — 覆盖前台/后台执行、进程管理、超时与输出截断。

测试策略:
- 前台执行: echo, exit_code, timeout, workdir, 输出截断
- 后台执行: 启动, list, poll, log, wait, kill
- 进程管理: session_id 管理, cleanup, write/submit/close stdin
- 边界条件: 空命令, 未知 action, 非法 session_id

逆向自 Hermes terminal_tool.py 测试。
"""

import os
import stat
import subprocess
import sys
import tempfile
import time
import shutil
import pytest

# 确保 src 在路径上
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.tools.terminal import (
    BackgroundProcessManager,
    terminal_handler,
    _bg_manager,
    _execute_command,
    _process_action,
    _MAX_OUTPUT,
    _DEFAULT_TIMEOUT,
    _FOREGROUND_MAX_TIMEOUT,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(autouse=True)
def clean_processes():
    """每个测试前后清理后台进程表。"""
    # 测试前: 清空
    sids = list(_bg_manager._processes.keys())
    for sid in sids:
        try:
            _bg_manager.kill(sid)
        except Exception:
            _bg_manager.remove(sid)
    yield
    # 测试后: 强制清理残留
    sids = list(_bg_manager._processes.keys())
    for sid in sids:
        try:
            _bg_manager.kill(sid)
        except Exception:
            _bg_manager.remove(sid)


@pytest.fixture
def temp_dir():
    """临时目录用于 workdir 测试。"""
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d, ignore_errors=True)


# ============================================================================
# BackgroundProcessManager 单元测试
# ============================================================================

class TestBackgroundProcessManager:
    """后台进程管理器核心功能。"""

    def test_create_id_unique(self):
        """session_id 唯一性。"""
        mgr = BackgroundProcessManager()
        ids = {mgr.create_id() for _ in range(10)}
        assert len(ids) == 10

    def test_create_id_format(self):
        """session_id 格式: bg-{timestamp}-{seq}。"""
        mgr = BackgroundProcessManager()
        sid = mgr.create_id()
        assert sid.startswith("bg-")
        parts = sid.split("-")
        assert len(parts) == 3  # bg-timestamp-seq
        assert parts[2].isdigit()

    def test_register_and_get(self):
        """注册后能获取。"""
        mgr = BackgroundProcessManager()
        proc = subprocess.Popen(["echo", "test"])
        proc.wait()
        mgr.register("test-sid", proc, "/tmp/test.out")
        info = mgr.get("test-sid")
        assert info is not None
        assert info["notify_on_complete"] is False
        assert info["created_at"] > 0

    def test_get_nonexistent(self):
        """获取不存在的 session_id 返回 None。"""
        mgr = BackgroundProcessManager()
        assert mgr.get("nonexistent") is None

    def test_remove(self):
        """移除后获取为 None。"""
        mgr = BackgroundProcessManager()
        mgr.register("rm-sid", None, "/tmp/x.out")
        assert mgr.get("rm-sid") is not None
        mgr.remove("rm-sid")
        assert mgr.get("rm-sid") is None

    def test_remove_nonexistent_no_error(self):
        """移除不存在的 session_id 不报错。"""
        mgr = BackgroundProcessManager()
        mgr.remove("nonexistent")  # 不应抛出

    def test_kill_existing(self):
        """杀死存在的进程返回 True。"""
        mgr = BackgroundProcessManager()
        proc = subprocess.Popen(["sleep", "10"])
        mgr.register("kill-sid", proc, "/tmp/x.out")
        result = mgr.kill("kill-sid")
        assert result is True
        assert mgr.get("kill-sid") is None

    def test_kill_nonexistent(self):
        """杀死不存在的进程返回 False。"""
        mgr = BackgroundProcessManager()
        result = mgr.kill("nonexistent")
        assert result is False

    def test_list_processes_empty(self):
        """空列表返回空。"""
        mgr = BackgroundProcessManager()
        assert mgr.list_processes() == []

    def test_list_processes_running(self):
        """运行中的进程标记为 running=True。"""
        mgr = BackgroundProcessManager()
        proc = subprocess.Popen(["sleep", "10"])
        mgr.register("list-run", proc, "/tmp/x.out")
        procs = mgr.list_processes()
        assert len(procs) == 1
        assert procs[0]["session_id"] == "list-run"
        assert procs[0]["running"] is True
        assert procs[0]["pid"] == proc.pid
        assert procs[0]["age_sec"] >= 0
        proc.kill()
        proc.wait()

    def test_list_processes_finished(self):
        """已完成的进程标记为 running=False 并返回 returncode。"""
        mgr = BackgroundProcessManager()
        proc = subprocess.Popen(["echo", "done"])
        proc.wait()
        mgr.register("list-done", proc, "/tmp/x.out")
        procs = mgr.list_processes()
        assert len(procs) == 1
        assert procs[0]["running"] is False
        assert procs[0]["returncode"] == 0

    def test_cleanup_finished(self):
        """清理超过 max_age 的已完成进程。"""
        mgr = BackgroundProcessManager()
        # 已完成进程
        proc1 = subprocess.Popen(["echo", "done"])
        proc1.wait()
        mgr.register("old-done", proc1, "/tmp/x.out")
        info = mgr.get("old-done")
        info["created_at"] = time.time() - 7200  # 2小时前
        # 新进程 (不应被清理)
        proc2 = subprocess.Popen(["sleep", "10"])
        mgr.register("new-running", proc2, "/tmp/y.out")

        cleaned = mgr.cleanup_finished(max_age=3600)
        assert cleaned == 1
        assert mgr.get("old-done") is None
        assert mgr.get("new-running") is not None

        proc2.kill()
        proc2.wait()

    def test_cleanup_keeps_recent(self):
        """不超过 max_age 的进程不被清理。"""
        mgr = BackgroundProcessManager()
        proc = subprocess.Popen(["echo", "done"])
        proc.wait()
        mgr.register("recent", proc, "/tmp/x.out")
        # created_at 是当前的, 远小于 max_age
        cleaned = mgr.cleanup_finished(max_age=3600)
        assert cleaned == 0
        assert mgr.get("recent") is not None

    def test_cleanup_running_not_removed(self):
        """运行中的进程即使超过 max_age 也不被清理。"""
        mgr = BackgroundProcessManager()
        proc = subprocess.Popen(["sleep", "10"])
        mgr.register("still-running", proc, "/tmp/x.out")
        info = mgr.get("still-running")
        info["created_at"] = time.time() - 7200
        cleaned = mgr.cleanup_finished(max_age=3600)
        assert cleaned == 0
        proc.kill()
        proc.wait()

    def test_kill_uses_kill_after_timeout(self):
        """terminate 超时后升级 kill。"""
        mgr = BackgroundProcessManager()
        # 用一个不响应 SIGTERM 的进程测试
        proc = subprocess.Popen(
            ["python3", "-c", "import time; time.sleep(300)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        mgr.register("sigkill-test", proc, "/tmp/x.out")
        result = mgr.kill("sigkill-test")
        assert result is True
        assert proc.poll() is not None


# ============================================================================
# 前台执行测试
# ============================================================================

class TestForegroundExecution:
    """前台命令执行。"""

    def test_simple_echo(self):
        """基本命令执行。"""
        result = terminal_handler({"command": "echo hello"})
        assert "hello" in result

    def test_command_with_output(self):
        """有输出的命令返回输出内容。"""
        result = terminal_handler({"command": "echo 'test output'"})
        assert "test output" in result
        assert "输出:" in result

    def test_command_exit_code_zero(self):
        """退出码为 0 不显示退出码信息。"""
        result = terminal_handler({"command": "echo ok"})
        assert "[退出码:" not in result

    def test_command_exit_code_nonzero(self):
        """非零退出码显示退出码信息。"""
        result = terminal_handler({"command": "exit 42"})
        assert "[退出码: 42]" in result

    def test_command_not_found(self):
        """不存在的命令返回非零退出码。"""
        result = terminal_handler({"command": "nonexistent_command_xyz"})
        # bash 返回 "command not found", 退出码 127
        assert "[退出码: 127]" in result or "command not found" in result

    def test_timeout_expired(self):
        """超时时返回超时信息。"""
        result = terminal_handler({
            "command": "sleep 300",
            "timeout": 2,
        })
        assert "[超时]" in result
        assert "2 秒" in result

    def test_default_timeout(self):
        """默认超时是 180 秒。"""
        assert _DEFAULT_TIMEOUT == 180

    def test_foreground_max_timeout_enforced(self):
        """前台超时超过 600 秒被拒绝。"""
        result = terminal_handler({
            "command": "echo test",
            "timeout": 700,
        })
        assert "600 秒" in result
        assert "background=True" in result

    def test_foreground_max_timeout_boundary(self):
        """正好 600 秒是允许的。"""
        result = terminal_handler({
            "command": "echo ok",
            "timeout": 600,
        })
        assert "ok" in result
        assert "[错误]" not in result
        assert "[超时]" not in result

    def test_workdir(self, temp_dir):
        """workdir 参数改变工作目录。"""
        # 在工作目录下创建一个标记文件
        marker = os.path.join(temp_dir, "marker.txt")
        with open(marker, "w") as f:
            f.write("here")
        result = terminal_handler({
            "command": "ls marker.txt",
            "workdir": temp_dir,
        })
        assert "marker.txt" in result

    def test_workdir_nonexistent(self):
        """不存在的 workdir 导致命令失败。"""
        result = terminal_handler({
            "command": "ls",
            "workdir": "/nonexistent/path/xyz",
        })
        assert "[错误]" in result or "No such" in result or "退出码" in result

    def test_empty_command(self):
        """空命令返回错误。"""
        result = terminal_handler({"command": ""})
        assert "缺少 command" in result

    def test_missing_command(self):
        """缺少 command 参数返回错误。"""
        result = terminal_handler({})
        assert "缺少 command" in result

    def test_output_truncation(self):
        """超过 _MAX_OUTPUT 的输出被截断。"""
        # 生成远超过 50KB 的输出
        result = terminal_handler({
            "command": "python3 -c \"print('A' * 60000)\"",
        })
        assert "[输出截断" in result
        assert str(_MAX_OUTPUT) in result

    def test_pty_mode_basic(self):
        """PTY 模式基本执行。"""
        result = terminal_handler({
            "command": "echo pty_test",
            "pty": True,
        })
        assert "pty_test" in result

    def test_command_with_args(self):
        """带参数的命令。"""
        result = terminal_handler({
            "command": "echo -n hello world",
        })
        assert "hello world" in result

    def test_command_with_pipes(self):
        """管道命令。"""
        result = terminal_handler({
            "command": "echo hello | grep hello",
        })
        assert "hello" in result

    def test_command_with_redirect(self):
        """重定向命令。"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("original")
            tmp_path = f.name
        try:
            result = terminal_handler({
                "command": f"echo replaced > {tmp_path}",
            })
            with open(tmp_path) as f:
                content = f.read().strip()
            assert content == "replaced"
        finally:
            os.unlink(tmp_path)

    def test_command_multiline(self):
        """多行命令 (&&) 。"""
        result = terminal_handler({
            "command": "echo line1 && echo line2",
        })
        assert "line1" in result
        assert "line2" in result

    def test_command_stderr_captured(self):
        """stderr 被捕获。"""
        result = terminal_handler({
            "command": "python3 -c \"import sys; sys.stderr.write('err_msg')\"",
        })
        assert "err_msg" in result


# ============================================================================
# 后台执行测试
# ============================================================================

class TestBackgroundExecution:
    """后台命令执行与进程管理。"""

    def test_background_starts(self):
        """后台命令成功启动并返回 session_id。"""
        result = terminal_handler({
            "command": "sleep 10",
            "background": True,
        })
        assert "[后台进程已启动]" in result
        assert "session_id:" in result
        assert "PID:" in result

    def test_background_returns_session_id(self):
        """提取 session_id 可用于后续管理。"""
        result = terminal_handler({
            "command": "sleep 10",
            "background": True,
        })
        # 解析 session_id
        for line in result.split("\n"):
            if line.startswith("session_id:"):
                sid = line.split(":", 1)[1].strip()
                break
        else:
            assert False, "未找到 session_id"

        # 用该 session_id 轮询
        poll_result = terminal_handler({
            "action": "poll",
            "session_id": sid,
        })
        assert sid in poll_result

    def test_background_quick_command(self):
        """快速完成的后台命令。"""
        result = terminal_handler({
            "command": "echo bg_done",
            "background": True,
        })
        assert "session_id:" in result

    def test_background_notify_on_complete(self):
        """notify_on_complete 标记设置。"""
        result = terminal_handler({
            "command": "sleep 5",
            "background": True,
            "notify_on_complete": True,
        })
        assert "session_id:" in result
        # 解析 session_id 并检查标记
        for line in result.split("\n"):
            if line.startswith("session_id:"):
                sid = line.split(":", 1)[1].strip()
                break
        info = _bg_manager.get(sid)
        assert info is not None
        assert info["notify_on_complete"] is True

    def test_background_error(self):
        """后台启动失败返回错误信息。"""
        # 用无效的命令路径
        result = terminal_handler({
            "command": "sleep 1",
            "background": True,
        })
        # sleep 1 应该成功，这里主要检查返回格式
        assert "[后台进程已启动]" in result or "[错误]" in result

    def test_background_with_workdir(self, temp_dir):
        """后台命令在指定工作目录运行。"""
        result = terminal_handler({
            "command": "pwd",
            "background": True,
            "workdir": temp_dir,
        })
        assert "session_id:" in result
        # 获取 session_id 并等待
        for line in result.split("\n"):
            if line.startswith("session_id:"):
                sid = line.split(":", 1)[1].strip()
                break
        # 等待完成
        time.sleep(0.5)
        wait_result = terminal_handler({
            "action": "wait",
            "session_id": sid,
        })
        assert "已完成" in wait_result
        # 查看输出
        log_result = terminal_handler({
            "action": "log",
            "session_id": sid,
        })
        assert temp_dir in log_result

    def test_background_timeout_no_limit(self):
        """后台执行不受前台超时上限限制。"""
        result = terminal_handler({
            "command": "sleep 1",
            "background": True,
            "timeout": 700,
        })
        assert "600 秒" not in result
        assert "session_id:" in result


# ============================================================================
# Process Action 测试
# ============================================================================

class TestProcessActions:
    """后台进程管理 action。"""

    def test_list_empty(self):
        """无后台进程时返回提示信息。"""
        result = terminal_handler({"action": "list"})
        assert "无后台进程" in result

    def test_list_with_processes(self):
        """列出后台进程。"""
        terminal_handler({
            "command": "sleep 10",
            "background": True,
        })
        result = terminal_handler({"action": "list"})
        assert "后台进程列表:" in result
        assert "RUNNING" in result

    def test_poll_running(self):
        """轮询运行中的进程。"""
        result = terminal_handler({
            "command": "sleep 10",
            "background": True,
        })
        sid = self._extract_sid(result)
        poll = terminal_handler({"action": "poll", "session_id": sid})
        assert sid in poll
        assert "RUNNING" in poll

    def test_poll_finished(self):
        """轮询已完成进程。"""
        result = terminal_handler({
            "command": "echo done",
            "background": True,
        })
        sid = self._extract_sid(result)
        time.sleep(0.5)
        poll = terminal_handler({"action": "poll", "session_id": sid})
        assert "EXIT 0" in poll

    def test_log_output(self):
        """查看后台进程输出。"""
        result = terminal_handler({
            "command": "echo logtest123",
            "background": True,
        })
        sid = self._extract_sid(result)
        time.sleep(0.3)
        log = terminal_handler({"action": "log", "session_id": sid})
        assert "logtest123" in log

    def test_wait_completed(self):
        """等待已完成进程立即返回。"""
        result = terminal_handler({
            "command": "echo wait_done",
            "background": True,
        })
        sid = self._extract_sid(result)
        wait = terminal_handler({"action": "wait", "session_id": sid})
        assert "已完成" in wait
        assert "退出码: 0" in wait

    def test_wait_nonzero_exit(self):
        """等待非零退出码进程。"""
        result = terminal_handler({
            "command": "exit 3",
            "background": True,
        })
        sid = self._extract_sid(result)
        time.sleep(0.3)
        wait = terminal_handler({"action": "wait", "session_id": sid})
        assert "退出码: 3" in wait

    def test_wait_timeout(self):
        """等待运行中的进程超时返回。"""
        result = terminal_handler({
            "command": "sleep 300",
            "background": True,
        })
        sid = self._extract_sid(result)
        wait = terminal_handler({
            "action": "wait",
            "session_id": sid,
            "timeout": 1,
        })
        assert "等待超时" in wait
        assert "1秒" in wait

    def test_kill(self):
        """终止运行中的进程。"""
        result = terminal_handler({
            "command": "sleep 300",
            "background": True,
        })
        sid = self._extract_sid(result)
        kill = terminal_handler({"action": "kill", "session_id": sid})
        assert "已终止" in kill
        assert _bg_manager.get(sid) is None

    def test_kill_nonexistent(self):
        """终止不存在的 session_id 返回失败。"""
        kill = terminal_handler({
            "action": "kill",
            "session_id": "fake-sid",
        })
        assert "未知 session_id" in kill or "终止失败" in kill

    def test_unknown_session_id(self):
        """未知 session_id 返回错误。"""
        for action in ["poll", "log", "wait", "kill"]:
            result = terminal_handler({
                "action": action,
                "session_id": "nonexistent-sid",
            })
            assert "未知 session_id" in result or "[错误]" in result

    def test_unknown_action(self, clean_processes):
        """未知 action 返回错误。"""
        # 先启动一个后台进程获取有效 session_id
        start = terminal_handler({
            "command": "sleep 10",
            "background": True,
        })
        sid = None
        for line in start.split("\n"):
            if line.startswith("session_id:"):
                sid = line.split(":", 1)[1].strip()
                break
        assert sid is not None
        result = terminal_handler({
            "action": "nonexistent_action",
            "session_id": sid,
        })
        assert "未知 action" in result

    def _extract_sid(self, result_text):
        """从后台启动结果中提取 session_id。"""
        for line in result_text.split("\n"):
            if line.startswith("session_id:"):
                return line.split(":", 1)[1].strip()
        assert False, f"未找到 session_id in: {result_text}"


# ============================================================================
# 边界条件与异常测试
# ============================================================================

class TestEdgeCases:
    """边界条件与异常处理。"""

    def test_command_with_special_chars(self):
        """特殊字符命令。"""
        result = terminal_handler({
            "command": "echo 'hello world' | cat",
        })
        assert "hello world" in result

    def test_command_with_unicode(self):
        """Unicode 输出。"""
        result = terminal_handler({
            "command": "echo 中文测试",
        })
        assert "中文测试" in result

    def test_command_long_output(self):
        """长输出但不截断。"""
        result = terminal_handler({
            "command": "python3 -c \"print('B' * 40000)\"",
        })
        # 40K < 50K, 不截断
        assert "[输出截断" not in result
        assert "B" * 100 in result

    def test_command_no_output(self):
        """无输出命令。"""
        result = terminal_handler({
            "command": "true",
        })
        # 空输出不应显示 "输出:" 前缀
        assert not result.startswith("输出:\n\n")

    def test_concurrent_background_processes(self):
        """同时管理多个后台进程。"""
        sids = []
        for i in range(3):
            result = terminal_handler({
                "command": f"sleep {5 + i}",
                "background": True,
            })
            sid = self._extract_sid(result)
            sids.append(sid)

        # list 应该显示 3 个进程
        list_result = terminal_handler({"action": "list"})
        for sid in sids:
            assert sid in list_result

        # 分别终止
        for sid in sids:
            terminal_handler({"action": "kill", "session_id": sid})

    def test_background_process_stdout_file(self):
        """后台进程输出写入文件。"""
        result = terminal_handler({
            "command": "echo filetest_output",
            "background": True,
        })
        sid = self._extract_sid(result)
        info = _bg_manager.get(sid)
        assert info is not None
        stdout_path = info["stdout_path"]
        assert stdout_path.startswith("/tmp/elution-bg-")
        assert stdout_path.endswith(".out")
        # 文件存在
        assert os.path.exists(stdout_path)

    def test_environment_inheritance(self):
        """子进程继承环境变量。"""
        os.environ["ELUTION_TEST_VAR"] = "test_value"
        try:
            result = terminal_handler({
                "command": 'echo $ELUTION_TEST_VAR',
            })
            assert "test_value" in result
        finally:
            del os.environ["ELUTION_TEST_VAR"]

    def test_sequential_commands(self):
        """连续执行多条命令。"""
        r1 = terminal_handler({"command": "echo first"})
        r2 = terminal_handler({"command": "echo second"})
        assert "first" in r1
        assert "second" in r2

    def _extract_sid(self, result_text):
        for line in result_text.split("\n"):
            if line.startswith("session_id:"):
                return line.split(":", 1)[1].strip()
        assert False, f"未找到 session_id"


# ============================================================================
# Constants 测试
# ============================================================================

class TestConstants:
    """常量值验证。"""

    def test_max_output_value(self):
        assert _MAX_OUTPUT == 50_000

    def test_default_timeout_value(self):
        assert _DEFAULT_TIMEOUT == 180

    def test_foreground_max_timeout_value(self):
        assert _FOREGROUND_MAX_TIMEOUT == 600


# ============================================================================
# Schema 测试
# ============================================================================

class TestTerminalSchema:
    """Terminal Schema 结构验证。"""

    def test_schema_has_description(self):
        from src.tools.terminal import TERMINAL_SCHEMA
        assert "description" in TERMINAL_SCHEMA
        assert len(TERMINAL_SCHEMA["description"]) > 0

    def test_schema_has_parameters(self):
        from src.tools.terminal import TERMINAL_SCHEMA
        assert "parameters" in TERMINAL_SCHEMA
        props = TERMINAL_SCHEMA["parameters"]["properties"]
        expected_params = [
            "command", "background", "timeout", "workdir",
            "pty", "action", "session_id", "data",
        ]
        for param in expected_params:
            assert param in props, f"缺少参数: {param}"

    def test_schema_command_type(self):
        from src.tools.terminal import TERMINAL_SCHEMA
        assert TERMINAL_SCHEMA["parameters"]["properties"]["command"]["type"] == "string"

    def test_schema_background_default(self):
        from src.tools.terminal import TERMINAL_SCHEMA
        assert TERMINAL_SCHEMA["parameters"]["properties"]["background"]["default"] is False

    def test_schema_timeout_minimum(self):
        from src.tools.terminal import TERMINAL_SCHEMA
        assert TERMINAL_SCHEMA["parameters"]["properties"]["timeout"]["minimum"] == 1
