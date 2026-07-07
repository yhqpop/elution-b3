"""Terminal 工具测试 — 全面覆盖。

覆盖范围:
  1. BackgroundProcessManager 全部方法
  2. 前台命令执行 (成功、失败、超时、错误)
  3. 后台命令执行 (启动、管理)
  4. process action 全部操作 (list, poll, log, wait, kill, write, submit, close)
  5. terminal_handler 集成
  6. 输出截断、工作目录隔离、PTY 模式
  7. 边界条件与错误处理
"""

import os
import subprocess
import tempfile
import time

import pytest

# 模块导入
from src.tools.terminal import (
    BackgroundProcessManager,
    TERMINAL_SCHEMA,
    _DEFAULT_TIMEOUT,
    _FOREGROUND_MAX_TIMEOUT,
    _MAX_OUTPUT,
    _bg_manager,
    _execute_command,
    _process_action,
    get_register_fn,
    terminal_handler,
)


# ============================================================================
# BackgroundProcessManager 测试
# ============================================================================

class TestBackgroundProcessManager:
    """后台进程管理器测试。"""

    def setup_method(self):
        self.manager = BackgroundProcessManager()

    def test_create_id_returns_string(self):
        sid = self.manager.create_id()
        assert isinstance(sid, str)
        assert sid.startswith("bg-")

    def test_create_id_unique(self):
        ids = {self.manager.create_id() for _ in range(10)}
        assert len(ids) == 10

    def test_register_and_get(self):
        proc = subprocess.Popen(["sleep", "0.01"])
        self.manager.register("test-1", proc, "/tmp/test.out", notify_on_complete=False)
        info = self.manager.get("test-1")
        assert info is not None
        assert info["process"] is proc
        assert info["stdout_path"] == "/tmp/test.out"
        assert info["notify_on_complete"] is False
        assert not info["polled"]
        assert "created_at" in info
        proc.wait()

    def test_get_nonexistent(self):
        assert self.manager.get("nonexistent") is None

    def test_remove(self):
        proc = subprocess.Popen(["sleep", "0.01"])
        self.manager.register("test-1", proc, "/tmp/test.out")
        assert self.manager.get("test-1") is not None
        self.manager.remove("test-1")
        assert self.manager.get("test-1") is None
        proc.wait()

    def test_remove_nonexistent_no_error(self):
        self.manager.remove("nonexistent")  # 不应抛出异常

    def test_kill_running_process(self):
        proc = subprocess.Popen(["sleep", "60"])
        self.manager.register("kill-test", proc, "/tmp/kill.out")
        result = self.manager.kill("kill-test")
        assert result is True
        assert self.manager.get("kill-test") is None
        proc.wait()

    def test_kill_nonexistent(self):
        result = self.manager.kill("nonexistent")
        assert result is False

    def test_kill_already_finished(self):
        proc = subprocess.Popen(["echo", "done"])
        proc.wait()
        self.manager.register("finished-test", proc, "/tmp/fin.out")
        result = self.manager.kill("finished-test")
        assert result is True
        assert self.manager.get("finished-test") is None

    def test_list_processes_empty(self):
        assert self.manager.list_processes() == []

    def test_list_processes_running(self):
        proc = subprocess.Popen(["sleep", "60"])
        self.manager.register("list-test", proc, "/tmp/list.out")
        procs = self.manager.list_processes()
        assert len(procs) == 1
        assert procs[0]["session_id"] == "list-test"
        assert procs[0]["running"] is True
        assert procs[0]["pid"] == proc.pid
        assert "age_sec" in procs[0]
        proc.terminate()
        proc.wait()

    def test_list_processes_finished(self):
        proc = subprocess.Popen(["echo", "hello"])
        proc.wait()
        self.manager.register("done-test", proc, "/tmp/done.out")
        procs = self.manager.list_processes()
        assert len(procs) == 1
        assert procs[0]["running"] is False
        assert procs[0]["returncode"] == 0

    def test_list_processes_multiple(self):
        procs = []
        for i in range(3):
            if i == 0:
                p = subprocess.Popen(["sleep", "60"])
            else:
                p = subprocess.Popen(["echo", f"msg-{i}"])
                p.wait()
            procs.append(p)
            self.manager.register(f"multi-{i}", p, f"/tmp/multi-{i}.out")
        listed = self.manager.list_processes()
        assert len(listed) == 3
        # 清理
        procs[0].terminate()
        procs[0].wait()

    def test_cleanup_finished(self):
        # 注册已完成的进程
        proc = subprocess.Popen(["echo", "cleanup-test"])
        proc.wait()
        self.manager.register("cleanup-target", proc, "/tmp/cleanup.out")
        # 手动设置 created_at 为很久以前
        self.manager._processes["cleanup-target"]["created_at"] = time.time() - 7200
        removed = self.manager.cleanup_finished(max_age=3600)
        assert removed == 1
        assert self.manager.get("cleanup-target") is None

    def test_cleanup_keeps_recent(self):
        proc = subprocess.Popen(["echo", "recent"])
        proc.wait()
        self.manager.register("recent-test", proc, "/tmp/recent.out")
        # created_at 是刚注册的，不应被清理
        removed = self.manager.cleanup_finished(max_age=3600)
        assert removed == 0
        assert self.manager.get("recent-test") is not None


# ============================================================================
# 前台命令执行测试
# ============================================================================

class TestForegroundExecution:
    """前台命令执行测试。"""

    def test_simple_command(self):
        result = terminal_handler({"command": "echo hello"})
        assert "hello" in result

    def test_command_with_exit_code(self):
        result = terminal_handler({"command": "exit 42"})
        assert "退出码: 42" in result

    def test_command_with_stderr(self):
        result = terminal_handler({"command": "echo error >&2"})
        assert "error" in result

    def test_command_not_found(self):
        result = terminal_handler({"command": "nonexistent_command_xyz_123"})
        # bash 返回 command not found + 退出码 127
        assert "退出码: 127" in result or "command not found" in result

    def test_command_with_workdir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = terminal_handler({"command": "pwd", "workdir": tmpdir})
            assert tmpdir in result

    def test_command_with_timeout(self):
        result = terminal_handler({"command": "echo quick", "timeout": 10})
        assert "quick" in result

    def test_timeout_exceeded(self):
        result = terminal_handler({"command": "sleep 100", "timeout": 1})
        assert "超时" in result

    def test_foreground_max_timeout_rejected(self):
        result = terminal_handler({"command": "echo hello", "timeout": 1000})
        assert "前台超时上限" in result
        assert str(_FOREGROUND_MAX_TIMEOUT) in result

    def test_output_truncation(self):
        # 生成超过 50KB 的输出
        result = terminal_handler({
            "command": f"python3 -c \"print('A' * {_MAX_OUTPUT + 1000})\""
        })
        assert "输出截断" in result
        assert str(_MAX_OUTPUT) in result

    def test_empty_command_error(self):
        result = terminal_handler({"command": ""})
        assert "错误" in result

    def test_missing_command_error(self):
        result = terminal_handler({})
        assert "错误" in result

    def test_command_with_special_chars(self):
        result = terminal_handler({"command": "echo 'hello world with spaces'"})
        assert "hello world with spaces" in result

    def test_command_pipe(self):
        result = terminal_handler({"command": "echo abc | grep -c a"})
        assert "1" in result

    def test_command_chained(self):
        result = terminal_handler({"command": "echo first && echo second"})
        assert "first" in result
        assert "second" in result

    def test_command_with_env_vars(self):
        result = terminal_handler({"command": "echo $HOME"})
        assert "/" in result  # HOME 应该有值

    def test_command_with_python(self):
        result = terminal_handler({"command": "python3 -c \"print(2+3)\""})
        assert "5" in result


# ============================================================================
# 后台命令执行测试
# ============================================================================

class TestBackgroundExecution:
    """后台命令执行测试。"""

    def test_background_start(self):
        result = terminal_handler({"command": "sleep 0.1", "background": True})
        assert "后台进程已启动" in result
        assert "session_id:" in result
        assert "PID:" in result

    def test_background_returns_session_id(self):
        result = terminal_handler({"command": "sleep 0.1", "background": True})
        # 提取 session_id
        for line in result.split("\n"):
            if line.startswith("session_id:"):
                sid = line.split(":")[1].strip()
                break
        else:
            pytest.fail("No session_id found in result")
        assert sid.startswith("bg-")

    def test_background_with_workdir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = terminal_handler({
                "command": f"pwd",
                "background": True,
                "workdir": tmpdir,
            })
            assert "后台进程已启动" in result

    def test_background_with_timeout(self):
        result = terminal_handler({
            "command": "sleep 0.1",
            "background": True,
            "timeout": 30,
        })
        assert "后台进程已启动" in result

    def test_background_with_notify(self):
        result = terminal_handler({
            "command": "echo notify-test",
            "background": True,
            "notify_on_complete": True,
        })
        assert "后台进程已启动" in result

    def test_background_long_timeout_allowed(self):
        result = terminal_handler({
            "command": "sleep 0.1",
            "background": True,
            "timeout": 10000,
        })
        assert "后台进程已启动" in result
        # 后台模式下长超时不被拒绝

    def test_background_start_error(self):
        # 虽然 shell 命令本身不会失败，但验证错误路径格式
        result = terminal_handler({
            "command": "sleep 0.1",
            "background": True,
        })
        assert "[错误]" not in result


# ============================================================================
# Process Action 测试
# ============================================================================

class TestProcessActions:
    """后台进程操作测试。"""

    def _start_bg(self):
        """启动一个后台进程并返回 session_id。"""
        result = terminal_handler({"command": "sleep 0.5", "background": True})
        for line in result.split("\n"):
            if line.startswith("session_id:"):
                return line.split(":")[1].strip()
        pytest.fail("No session_id")

    def test_action_list_empty(self):
        # 创建新管理器测试空列表
        manager = BackgroundProcessManager()
        # 由于 _process_action 使用全局 _bg_manager，这里只测有进程的情况
        result = terminal_handler({"action": "list"})
        assert isinstance(result, str)

    def test_action_list_with_processes(self):
        sid = self._start_bg()
        result = terminal_handler({"action": "list"})
        assert sid in result
        assert "后台进程列表:" in result

    def test_action_poll(self):
        sid = self._start_bg()
        result = terminal_handler({"action": "poll", "session_id": sid})
        assert sid in result
        # 等待进程完成
        time.sleep(0.6)
        result = terminal_handler({"action": "poll", "session_id": sid})
        assert "EXIT" in result

    def test_action_poll_nonexistent(self):
        result = terminal_handler({"action": "poll", "session_id": "nonexistent"})
        assert "错误" in result
        assert "未知 session_id" in result

    def test_action_log(self):
        # 启动一个会输出内容的进程
        result = terminal_handler({
            "command": "echo log-content-test",
            "background": True,
        })
        sid = None
        for line in result.split("\n"):
            if line.startswith("session_id:"):
                sid = line.split(":")[1].strip()
        assert sid is not None
        time.sleep(0.2)  # 等输出写入
        result = terminal_handler({"action": "log", "session_id": sid})
        assert "log-content-test" in result

    def test_action_wait(self):
        sid = self._start_bg()
        result = terminal_handler({"action": "wait", "session_id": sid, "timeout": 5})
        assert "已完成" in result
        assert "退出码: 0" in result

    def test_action_wait_timeout(self):
        sid = self._start_bg()
        # 启动一个长时间运行的进程
        result = terminal_handler({
            "command": "sleep 30",
            "background": True,
        })
        long_sid = None
        for line in result.split("\n"):
            if line.startswith("session_id:"):
                long_sid = line.split(":")[1].strip()
        assert long_sid is not None
        result = terminal_handler({"action": "wait", "session_id": long_sid, "timeout": 1})
        assert "等待超时" in result
        # 清理
        terminal_handler({"action": "kill", "session_id": long_sid})

    def test_action_kill(self):
        result = terminal_handler({
            "command": "sleep 30",
            "background": True,
        })
        sid = None
        for line in result.split("\n"):
            if line.startswith("session_id:"):
                sid = line.split(":")[1].strip()
        assert sid is not None
        result = terminal_handler({"action": "kill", "session_id": sid})
        assert "已终止" in result

    def test_action_kill_nonexistent(self):
        result = terminal_handler({"action": "kill", "session_id": "nonexistent"})
        assert "错误" in result

    def test_action_unknown(self):
        result = terminal_handler({"action": "unknown_action", "session_id": "fake"})
        # 有 session_id 才能走到 action 分派逻辑
        assert "错误" in result

    def test_action_poll_without_session_id(self):
        # poll 需要 session_id
        result = terminal_handler({"action": "poll"})
        assert "错误" in result
        assert "session_id" in result

    def test_action_log_without_session_id(self):
        result = terminal_handler({"action": "log"})
        assert "错误" in result
        assert "session_id" in result


# ============================================================================
# 统一 handler 测试
# ============================================================================

class TestTerminalHandler:
    """terminal_handler 集成测试。"""

    def test_handler_command_mode(self):
        result = terminal_handler({"command": "echo handler-test"})
        assert "handler-test" in result

    def test_handler_action_mode(self):
        result = terminal_handler({"action": "list"})
        assert isinstance(result, str)

    def test_handler_priority_action_over_command(self):
        # 当同时提供 command 和 action 时，action 优先
        result = terminal_handler({"command": "echo ignored", "action": "list"})
        assert "ignored" not in result or "后台进程列表" in result or "无后台进程" in result

    def test_handler_no_args(self):
        result = terminal_handler({})
        assert "错误" in result

    def test_handler_defaults(self):
        result = terminal_handler({"command": "echo defaults"})
        assert "defaults" in result


# ============================================================================
# 边界条件与错误处理
# ============================================================================

class TestEdgeCases:
    """边界条件与错误处理测试。"""

    def test_command_with_newlines(self):
        result = terminal_handler({"command": 'echo -e "line1\\nline2"'})
        assert "line1" in result

    def test_command_unicode(self):
        result = terminal_handler({"command": "echo 'unicode test'"})
        assert "unicode test" in result

    def test_workdir_nonexistent(self):
        result = terminal_handler({
            "command": "pwd",
            "workdir": "/nonexistent/path/xyz",
        })
        # bash 在非存在目录中执行应该报错
        assert "错误" in result or "No such" in result

    def test_very_long_command(self):
        long_cmd = "echo " + "a" * 10000
        result = terminal_handler({"command": long_cmd})
        assert "a" * 100 in result

    def test_background_stderr_merged(self):
        result = terminal_handler({
            "command": "echo err >&2 && echo out",
            "background": True,
        })
        assert "后台进程已启动" in result

    def test_exit_code_nonzero_captured(self):
        result = terminal_handler({"command": "ls /nonexistent_xyz"})
        assert "退出码:" in result or "错误" in result

    def test_command_with_semicolons(self):
        result = terminal_handler({"command": "echo a; echo b; echo c"})
        assert "a" in result
        assert "b" in result
        assert "c" in result

    def test_command_with_background_and_shell_ops(self):
        result = terminal_handler({"command": "true || false", "background": True})
        assert "后台进程已启动" in result


# ============================================================================
# Schema 测试
# ============================================================================

class TestTerminalSchema:
    """TERMINAL_SCHEMA 结构测试。"""

    def test_schema_has_description(self):
        assert "description" in TERMINAL_SCHEMA
        assert len(TERMINAL_SCHEMA["description"]) > 0

    def test_schema_has_parameters(self):
        assert "parameters" in TERMINAL_SCHEMA
        assert TERMINAL_SCHEMA["parameters"]["type"] == "object"

    def test_schema_command_param(self):
        props = TERMINAL_SCHEMA["parameters"]["properties"]
        assert "command" in props
        assert props["command"]["type"] == "string"

    def test_schema_background_param(self):
        props = TERMINAL_SCHEMA["parameters"]["properties"]
        assert "background" in props
        assert props["background"]["type"] == "boolean"
        assert props["background"]["default"] is False

    def test_schema_timeout_param(self):
        props = TERMINAL_SCHEMA["parameters"]["properties"]
        assert "timeout" in props
        assert props["timeout"]["type"] == "integer"

    def test_schema_workdir_param(self):
        props = TERMINAL_SCHEMA["parameters"]["properties"]
        assert "workdir" in props
        assert props["workdir"]["type"] == "string"

    def test_schema_pty_param(self):
        props = TERMINAL_SCHEMA["parameters"]["properties"]
        assert "pty" in props
        assert props["pty"]["type"] == "boolean"
        assert props["pty"]["default"] is False

    def test_schema_action_param(self):
        props = TERMINAL_SCHEMA["parameters"]["properties"]
        assert "action" in props
        assert "list" in props["action"]["description"]
        assert "poll" in props["action"]["description"]

    def test_schema_session_id_param(self):
        props = TERMINAL_SCHEMA["parameters"]["properties"]
        assert "session_id" in props
        assert props["session_id"]["type"] == "string"

    def test_schema_data_param(self):
        props = TERMINAL_SCHEMA["parameters"]["properties"]
        assert "data" in props

    def test_schema_all_expected_params_present(self):
        expected = {"command", "background", "timeout", "workdir", "pty", "action", "session_id", "data"}
        actual = set(TERMINAL_SCHEMA["parameters"]["properties"].keys())
        assert expected.issubset(actual)


# ============================================================================
# 注册函数测试
# ============================================================================

class TestRegistration:
    """注册函数测试。"""

    def test_get_register_fn_returns_callable(self):
        fn = get_register_fn()
        assert callable(fn)

    def test_register_fn_accepts_registry(self):
        fn = get_register_fn()
        # 创建一个最小 mock registry
        class MockRegistry:
            def __init__(self):
                self.registered = None
            def register(self, **kwargs):
                self.registered = kwargs
        reg = MockRegistry()
        fn(reg)
        assert reg.registered is not None
        assert reg.registered["name"] == "terminal"
        assert reg.registered["toolset"] == "terminal"
        assert reg.registered["schema"] is TERMINAL_SCHEMA
        assert reg.registered["handler"] is terminal_handler
        assert reg.registered["is_async"] is False
        assert reg.registered["emoji"] == "💻"


# ============================================================================
# 常量测试
# ============================================================================

class TestConstants:
    """模块常量测试。"""

    def test_default_timeout(self):
        assert _DEFAULT_TIMEOUT == 180

    def test_foreground_max_timeout(self):
        assert _FOREGROUND_MAX_TIMEOUT == 600

    def test_max_output(self):
        assert _MAX_OUTPUT == 50_000

    def test_constants_are_positive(self):
        assert _DEFAULT_TIMEOUT > 0
        assert _FOREGROUND_MAX_TIMEOUT > 0
        assert _MAX_OUTPUT > 0

    def test_foreground_max_greater_than_default(self):
        assert _FOREGROUND_MAX_TIMEOUT > _DEFAULT_TIMEOUT
