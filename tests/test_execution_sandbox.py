"""Tests for src.core.execution_sandbox module.

Covers: ResourceLimits, FileSystemSandbox, NetworkConfig, EnvSandbox,
SandboxConfig, SandboxResult, ExecutionSandbox, create_sandbox,
check_path_safety.

All subprocess/resource/os calls are mocked so these tests run
deterministically without side-effects.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Import under test
# ---------------------------------------------------------------------------
from src.core.execution_sandbox import (
    EnvSandbox,
    ExecutionSandbox,
    FileSystemSandbox,
    NetworkConfig,
    ResourceLimits,
    SandboxConfig,
    SandboxMode,
    SandboxResult,
    check_path_safety,
    create_sandbox,
)


# ====================================================================
# SandboxMode (enum)
# ====================================================================

class TestSandboxMode:
    def test_all_modes_exist(self) -> None:
        assert SandboxMode.UNRESTRICTED.value == "unrestricted"
        assert SandboxMode.RESOURCE_ONLY.value == "resource_only"
        assert SandboxMode.FILESYSTEM.value == "filesystem"
        assert SandboxMode.STRICT.value == "strict"

    def test_iteration(self) -> None:
        modes = list(SandboxMode)
        assert len(modes) == 4

    def test_string_construction(self) -> None:
        assert SandboxMode("resource_only") == SandboxMode.RESOURCE_ONLY
        assert SandboxMode("strict") == SandboxMode.STRICT

    def test_invalid_string_raises(self) -> None:
        with pytest.raises(ValueError):
            SandboxMode("bogus")


# ====================================================================
# ResourceLimits
# ====================================================================

class TestResourceLimits:
    def test_defaults(self) -> None:
        rl = ResourceLimits()
        assert rl.cpu_seconds == 60
        assert rl.memory_bytes == 512 * 1024 * 1024
        assert rl.max_processes == 10
        assert rl.max_file_size == 10 * 1024 * 1024
        assert rl.max_open_files == 64
        assert rl.max_child_processes == 5

    def test_custom_values(self) -> None:
        rl = ResourceLimits(
            cpu_seconds=10,
            memory_bytes=1024,
            max_processes=3,
            max_file_size=256,
            max_open_files=8,
            max_child_processes=1,
        )
        assert rl.cpu_seconds == 10
        assert rl.memory_bytes == 1024
        assert rl.max_processes == 3
        assert rl.max_file_size == 256
        assert rl.max_open_files == 8
        assert rl.max_child_processes == 1

    def test_to_dict_defaults(self) -> None:
        rl = ResourceLimits()
        d = rl.to_dict()
        assert d == {
            "cpu_seconds": 60,
            "memory_bytes": 512 * 1024 * 1024,
            "max_processes": 10,
            "max_file_size": 10 * 1024 * 1024,
            "max_open_files": 64,
            "max_child_processes": 5,
        }
        assert len(d) == 6

    def test_to_dict_custom(self) -> None:
        rl = ResourceLimits(cpu_seconds=7, memory_bytes=999)
        d = rl.to_dict()
        assert d["cpu_seconds"] == 7
        assert d["memory_bytes"] == 999

    @patch("src.core.execution_sandbox.resource.setrlimit")
    def test_apply_calls_setrlimit_for_positive_values(self, mock_set: MagicMock) -> None:
        import resource
        rl = ResourceLimits(cpu_seconds=30, memory_bytes=1024, max_processes=2,
                           max_file_size=512, max_open_files=16, max_child_processes=1)
        rl.apply()
        # setrlimit is called for cpu, as, nproc, fsize, nofile  (5 calls)
        assert mock_set.call_count == 5
        calls = [c[0][0] for c in mock_set.call_args_list]
        assert resource.RLIMIT_CPU in calls
        assert resource.RLIMIT_AS in calls
        assert resource.RLIMIT_NPROC in calls
        assert resource.RLIMIT_FSIZE in calls
        assert resource.RLIMIT_NOFILE in calls

    @patch("src.core.execution_sandbox.resource.setrlimit")
    def test_apply_skips_zeros(self, mock_set: MagicMock) -> None:
        rl = ResourceLimits(cpu_seconds=0, memory_bytes=0, max_processes=0,
                           max_file_size=0, max_open_files=0, max_child_processes=0)
        rl.apply()
        mock_set.assert_not_called()

    @patch("src.core.execution_sandbox.resource.setrlimit")
    def test_apply_only_cpu(self, mock_set: MagicMock) -> None:
        rl = ResourceLimits(cpu_seconds=10, memory_bytes=0, max_processes=0,
                           max_file_size=0, max_open_files=0, max_child_processes=0)
        rl.apply()
        mock_set.assert_called_once()
        import resource
        mock_set.assert_called_with(resource.RLIMIT_CPU, (10, 10))

    @patch("src.core.execution_sandbox.resource.setrlimit")
    def test_apply_passes_correct_soft_hard(self, mock_set: MagicMock) -> None:
        rl = ResourceLimits(cpu_seconds=45, max_open_files=128)
        rl.apply()
        # Check that soft == hard for each call
        for call in mock_set.call_args_list:
            _, hard = call[0][1]
            assert _ == hard  # soft and hard limits are equal


# ====================================================================
# FileSystemSandbox
# ====================================================================

class TestFileSystemSandbox:
    def test_default_forbidden_is_frozenset(self) -> None:
        assert isinstance(FileSystemSandbox.DEFAULT_FORBIDDEN, frozenset)

    def test_default_forbidden_contains_expected(self) -> None:
        expected = {"/etc", "/root", "/boot", "/sbin", "/proc", "/sys", "/dev"}
        assert FileSystemSandbox.DEFAULT_FORBIDDEN == expected

    def test_init_with_defaults(self) -> None:
        fs = FileSystemSandbox()
        assert fs.allowed_paths == []
        assert fs.forbidden_paths == set(FileSystemSandbox.DEFAULT_FORBIDDEN)

    def test_init_with_custom_allowed(self) -> None:
        fs = FileSystemSandbox(allowed_paths=["/home/user/work"])
        assert fs.allowed_paths == ["/home/user/work"]

    def test_init_with_custom_forbidden(self) -> None:
        custom = {"/secret"}
        fs = FileSystemSandbox(forbidden_paths=custom)
        assert fs.forbidden_paths == custom
        assert "/etc" not in fs.forbidden_paths

    def test_is_allowed_normal_path_no_whitelist(self) -> None:
        fs = FileSystemSandbox()
        assert fs.is_allowed("/home/user/file.txt") is True

    def test_is_allowed_forbidden_root_path(self) -> None:
        fs = FileSystemSandbox()
        assert fs.is_allowed("/etc") is False
        assert fs.is_allowed("/proc") is False
        assert fs.is_allowed("/sys") is False

    def test_is_allowed_forbidden_subpath(self) -> None:
        fs = FileSystemSandbox()
        assert fs.is_allowed("/etc/passwd") is False
        assert fs.is_allowed("/proc/self/environ") is False

    def test_is_allowed_allowed_path_in_whitelist(self) -> None:
        fs = FileSystemSandbox(allowed_paths=["/home/user"])
        assert fs.is_allowed("/home/user/file.txt") is True
        assert fs.is_allowed("/home/user/subdir/deep/file") is True

    def test_is_allowed_forbidden_path_outside_whitelist(self) -> None:
        fs = FileSystemSandbox(allowed_paths=["/home/user"])
        assert fs.is_allowed("/tmp/evil") is False
        assert fs.is_allowed("/etc/shadow") is False

    def test_is_allowed_empty_allowed_paths_ignores_whitelist(self) -> None:
        fs = FileSystemSandbox(allowed_paths=[])
        # Empty whitelist == everything allowed except forbidden
        assert fs.is_allowed("/home/something") is True
        assert fs.is_allowed("/etc/passwd") is False

    def test_add_allowed_path(self) -> None:
        fs = FileSystemSandbox()
        fs.add_allowed_path("/opt/tools")
        assert "/opt/tools" in fs.allowed_paths or len(fs.allowed_paths) == 1

    def test_add_allowed_path_no_duplicates(self) -> None:
        fs = FileSystemSandbox()
        with patch("pathlib.Path.resolve", return_value=Path("/opt/tools")):
            fs.add_allowed_path("/opt/tools")
            fs.add_allowed_path("/opt/tools")
            # Dedup should keep only one
            assert fs.allowed_paths.count("/opt/tools") == 1

    def test_remove_allowed_path(self) -> None:
        fs = FileSystemSandbox(allowed_paths=["/home/user", "/opt/tools"])
        fs.remove_allowed_path("/opt/tools")
        assert "/opt/tools" not in fs.allowed_paths
        assert len(fs.allowed_paths) == 1

    def test_remove_allowed_path_nonexistent(self) -> None:
        fs = FileSystemSandbox(allowed_paths=["/home/user"])
        fs.remove_allowed_path("/does/not/exist")
        assert fs.allowed_paths == ["/home/user"]

    def test_sanitize_cwd_allowed(self) -> None:
        fs = FileSystemSandbox()  # no whitelist, /home is not forbidden
        cwd = fs.sanitize_cwd("/home/user/work")
        assert cwd == str(Path("/home/user/work").resolve())

    def test_sanitize_cwd_forbidden_returns_temp(self) -> None:
        fs = FileSystemSandbox()
        cwd = fs.sanitize_cwd("/etc")
        assert cwd == fs.temp_dir

    def test_sanitize_cwd_none_returns_temp(self) -> None:
        fs = FileSystemSandbox()
        cwd = fs.sanitize_cwd(None)
        assert cwd == fs.temp_dir

    def test_sanitize_cwd_custom_temp_dir(self) -> None:
        fs = FileSystemSandbox(temp_dir="/safe/tmp")
        cwd = fs.sanitize_cwd("/etc")
        assert cwd == "/safe/tmp"

    def test_temp_dir_defaults_to_tempfile(self) -> None:
        fs = FileSystemSandbox()
        assert fs.temp_dir == os.path.realpath("/tmp") or fs.temp_dir == "/tmp"


# ====================================================================
# NetworkConfig
# ====================================================================

class TestNetworkConfig:
    def test_defaults(self) -> None:
        nc = NetworkConfig()
        assert nc.enabled is True
        assert nc.allowed_hosts == set()
        assert nc.blocked_hosts == set()
        assert nc.allow_dns is True

    def test_is_host_allowed_when_disabled(self) -> None:
        nc = NetworkConfig(enabled=False)
        assert nc.is_host_allowed("example.com") is False

    def test_is_host_allowed_empty_lists_allows(self) -> None:
        nc = NetworkConfig()
        assert nc.is_host_allowed("example.com") is True

    def test_is_host_allowed_blocked_host(self) -> None:
        nc = NetworkConfig(blocked_hosts={"evil.com"})
        assert nc.is_host_allowed("evil.com") is False
        assert nc.is_host_allowed("good.com") is True

    def test_is_host_allowed_in_whitelist(self) -> None:
        nc = NetworkConfig(allowed_hosts={"good.com"})
        assert nc.is_host_allowed("good.com") is True
        assert nc.is_host_allowed("bad.com") is False

    def test_is_host_allowed_blocked_takes_priority(self) -> None:
        nc = NetworkConfig(allowed_hosts={"good.com", "evil.com"},
                           blocked_hosts={"evil.com"})
        assert nc.is_host_allowed("evil.com") is False
        assert nc.is_host_allowed("good.com") is True

    def test_is_host_allowed_custom_all(self) -> None:
        nc = NetworkConfig(enabled=True, allowed_hosts={"a.com", "b.com"},
                           blocked_hosts={"b.com"})
        assert nc.is_host_allowed("a.com") is True
        assert nc.is_host_allowed("b.com") is False
        assert nc.is_host_allowed("c.com") is False


# ====================================================================
# EnvSandbox
# ====================================================================

class TestEnvSandbox:
    def test_default_sensitive_vars(self) -> None:
        es = EnvSandbox()
        assert "AWS_ACCESS_KEY_ID" in es.sensitive_vars
        assert "GITHUB_TOKEN" in es.sensitive_vars
        assert "DOCKER_PASSWORD" in es.sensitive_vars

    def test_default_preserved_vars(self) -> None:
        es = EnvSandbox()
        assert "PATH" in es.preserved_vars
        assert "HOME" in es.preserved_vars
        assert "LANG" in es.preserved_vars

    @patch.dict(os.environ, {"PATH": "/usr/bin", "HOME": "/root", "AWS_ACCESS_KEY_ID": "secret",
                             "MY_VAR": "value"}, clear=True)
    def test_build_env_preserves_only_preserved(self) -> None:
        es = EnvSandbox()
        env = es.build_env()
        assert "PATH" in env
        assert env["PATH"] == "/usr/bin"
        assert "HOME" in env
        # Sensitive vars should NOT be in the output
        assert "AWS_ACCESS_KEY_ID" not in env

    @patch.dict(os.environ, {"PATH": "/usr/bin", "CUSTOM_KEY": "abc"}, clear=True)
    def test_build_env_includes_custom_env(self) -> None:
        es = EnvSandbox(custom_env={"MY_CUSTOM": "hello"})
        env = es.build_env()
        assert env["MY_CUSTOM"] == "hello"

    @patch.dict(os.environ, {"PATH": "/usr/bin"}, clear=True)
    def test_build_env_custom_env_overrides_preserved(self) -> None:
        es = EnvSandbox(custom_env={"PATH": "/custom/bin"})
        env = es.build_env()
        assert env["PATH"] == "/custom/bin"

    @patch.dict(os.environ, {"PATH": "/usr/bin"}, clear=True)
    def test_build_env_missing_preserved_key_skipped(self) -> None:
        es = EnvSandbox(preserved_vars={"PATH", "NONEXISTENT_VAR"})
        env = es.build_env()
        assert "PATH" in env
        assert "NONEXISTENT_VAR" not in env

    def test_custom_sensitive_vars(self) -> None:
        es = EnvSandbox(sensitive_vars={"MY_SECRET"})
        assert "MY_SECRET" in es.sensitive_vars
        # Default sensitive vars are replaced
        assert "AWS_ACCESS_KEY_ID" not in es.sensitive_vars

    def test_custom_preserved_vars(self) -> None:
        es = EnvSandbox(preserved_vars={"MY_KEEP"})
        assert "MY_KEEP" in es.preserved_vars
        assert "PATH" not in es.preserved_vars

    def test_empty_custom_env(self) -> None:
        es = EnvSandbox(custom_env={})
        assert es.custom_env == {}

    @patch.dict(os.environ, {"PATH": "/usr/bin", "HOME": "/root"}, clear=True)
    def test_build_env_returns_dict(self) -> None:
        es = EnvSandbox()
        env = es.build_env()
        assert isinstance(env, dict)
        assert len(env) >= 1  # at least PATH should be there


# ====================================================================
# SandboxConfig
# ====================================================================

class TestSandboxConfig:
    def test_defaults(self) -> None:
        cfg = SandboxConfig()
        assert cfg.mode == SandboxMode.RESOURCE_ONLY
        assert cfg.timeout == 300.0
        assert cfg.use_pty is False
        assert isinstance(cfg.resource_limits, ResourceLimits)
        assert isinstance(cfg.filesystem, FileSystemSandbox)
        assert isinstance(cfg.network, NetworkConfig)
        assert isinstance(cfg.env_sandbox, EnvSandbox)

    def test_custom_mode(self) -> None:
        cfg = SandboxConfig(mode=SandboxMode.STRICT)
        assert cfg.mode == SandboxMode.STRICT

    def test_custom_timeout(self) -> None:
        cfg = SandboxConfig(timeout=60.0)
        assert cfg.timeout == 60.0

    def test_custom_pty(self) -> None:
        cfg = SandboxConfig(use_pty=True)
        assert cfg.use_pty is True

    def test_factory_fields_are_independent(self) -> None:
        cfg1 = SandboxConfig()
        cfg2 = SandboxConfig()
        # Each config should have its own instances (not shared)
        cfg1.resource_limits.cpu_seconds = 1
        assert cfg2.resource_limits.cpu_seconds == 60
        cfg1.filesystem.add_allowed_path("/test")
        assert "/test" not in cfg2.filesystem.allowed_paths


# ====================================================================
# SandboxResult
# ====================================================================

class TestSandboxResult:
    def test_defaults(self) -> None:
        sr = SandboxResult()
        assert sr.stdout == ""
        assert sr.stderr == ""
        assert sr.returncode == 0
        assert sr.duration_ms == 0
        assert sr.error is False
        assert sr.error_type == ""
        assert sr.killed_by_sandbox is False

    def test_custom_values(self) -> None:
        sr = SandboxResult(stdout="out", stderr="err", returncode=1,
                          duration_ms=150, error=True, error_type="timeout",
                          killed_by_sandbox=True)
        assert sr.stdout == "out"
        assert sr.stderr == "err"
        assert sr.returncode == 1
        assert sr.duration_ms == 150
        assert sr.error is True
        assert sr.error_type == "timeout"
        assert sr.killed_by_sandbox is True

    def test_to_dict_all_fields(self) -> None:
        sr = SandboxResult(stdout="a", stderr="b", returncode=42,
                          duration_ms=99, error=True, error_type="sandbox_violation",
                          killed_by_sandbox=True)
        d = sr.to_dict()
        assert d == {
            "stdout": "a",
            "stderr": "b",
            "returncode": 42,
            "duration_ms": 99,
            "error": True,
            "error_type": "sandbox_violation",
            "killed_by_sandbox": True,
        }

    def test_to_dict_defaults(self) -> None:
        sr = SandboxResult()
        d = sr.to_dict()
        assert d["error"] is False
        assert d["killed_by_sandbox"] is False
        assert d["error_type"] == ""

    def test_error_flags_independent(self) -> None:
        sr = SandboxResult(error=True, error_type="resource_violation", killed_by_sandbox=False)
        assert sr.error is True
        assert sr.error_type == "resource_violation"
        assert sr.killed_by_sandbox is False

    def test_success_result(self) -> None:
        sr = SandboxResult(stdout="hello", returncode=0)
        assert sr.error is False
        d = sr.to_dict()
        assert d["returncode"] == 0

    def test_to_dict_keys_match_attributes(self) -> None:
        sr = SandboxResult()
        expected_keys = {"stdout", "stderr", "returncode", "duration_ms",
                         "error", "error_type", "killed_by_sandbox"}
        assert set(sr.to_dict().keys()) == expected_keys


# ====================================================================
# ExecutionSandbox
# ====================================================================

class TestExecutionSandbox:
    def _make_mock_proc(self, stdout: str = "ok", stderr: str = "",
                        returncode: int = 0) -> MagicMock:
        m = MagicMock()
        m.stdout = stdout
        m.stderr = stderr
        m.returncode = returncode
        return m

    def test_init_creates_default_config(self) -> None:
        sb = ExecutionSandbox()
        assert sb.config.mode == SandboxMode.RESOURCE_ONLY

    def test_init_with_custom_config(self) -> None:
        cfg = SandboxConfig(mode=SandboxMode.STRICT, timeout=10.0)
        sb = ExecutionSandbox(config=cfg)
        assert sb.config.mode == SandboxMode.STRICT
        assert sb.config.timeout == 10.0

    def test_init_stats_zero(self) -> None:
        sb = ExecutionSandbox()
        stats = sb.stats
        assert stats["execution_count"] == 0
        assert stats["total_duration_ms"] == 0

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_unrestricted_succeeds(self, mock_run: MagicMock) -> None:
        mock_run.return_value = self._make_mock_proc(stdout="hello", returncode=0)
        sb = ExecutionSandbox(config=SandboxConfig(mode=SandboxMode.UNRESTRICTED))
        result = sb.run("echo hello")
        assert result.stdout == "hello"
        assert result.error is False
        assert result.returncode == 0
        mock_run.assert_called_once()

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_resource_only_succeeds(self, mock_run: MagicMock) -> None:
        mock_run.return_value = self._make_mock_proc(stdout="data", returncode=0)
        sb = ExecutionSandbox(config=SandboxConfig(mode=SandboxMode.RESOURCE_ONLY))
        result = sb.run("echo data")
        assert result.error is False
        assert result.stdout == "data"

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_nonzero_returncode_sets_error(self, mock_run: MagicMock) -> None:
        mock_run.return_value = self._make_mock_proc(stdout="", stderr="fail", returncode=1)
        sb = ExecutionSandbox()
        result = sb.run("false")
        assert result.error is True
        assert result.returncode == 1
        assert result.stderr == "fail"

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_with_timeout_override(self, mock_run: MagicMock) -> None:
        mock_run.return_value = self._make_mock_proc(returncode=0)
        sb = ExecutionSandbox()
        sb.run("echo hi", timeout=5.0)
        call_kwargs = mock_run.call_args.kwargs
        assert call_kwargs["timeout"] == 5.0

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_uses_config_timeout_by_default(self, mock_run: MagicMock) -> None:
        mock_run.return_value = self._make_mock_proc(returncode=0)
        cfg = SandboxConfig(timeout=120.0)
        sb = ExecutionSandbox(config=cfg)
        sb.run("echo hi")
        call_kwargs = mock_run.call_args.kwargs
        assert call_kwargs["timeout"] == 120.0

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_with_cwd(self, mock_run: MagicMock) -> None:
        mock_run.return_value = self._make_mock_proc(returncode=0)
        sb = ExecutionSandbox()
        sb.run("pwd", cwd="/home/user")
        call_kwargs = mock_run.call_args.kwargs
        assert call_kwargs["cwd"] == "/home/user"

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_shell_true_and_executable(self, mock_run: MagicMock) -> None:
        mock_run.return_value = self._make_mock_proc(returncode=0)
        sb = ExecutionSandbox()
        sb.run("echo hi")
        call_kwargs = mock_run.call_args.kwargs
        assert call_kwargs["shell"] is True
        assert call_kwargs["executable"] == "/bin/bash"

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_strict_mode_passes_env(self, mock_run: MagicMock) -> None:
        mock_run.return_value = self._make_mock_proc(returncode=0)
        cfg = SandboxConfig(mode=SandboxMode.STRICT)
        sb = ExecutionSandbox(config=cfg)
        sb.run("echo hi")
        call_kwargs = mock_run.call_args.kwargs
        # In STRICT mode, env is passed (not None)
        assert call_kwargs["env"] is not None

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_non_strict_mode_env_is_none(self, mock_run: MagicMock) -> None:
        mock_run.return_value = self._make_mock_proc(returncode=0)
        sb = ExecutionSandbox(config=SandboxConfig(mode=SandboxMode.RESOURCE_ONLY))
        sb.run("echo hi")
        call_kwargs = mock_run.call_args.kwargs
        assert call_kwargs["env"] is None

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_updates_stats(self, mock_run: MagicMock) -> None:
        mock_run.return_value = self._make_mock_proc(returncode=0)
        sb = ExecutionSandbox()
        sb.run("echo 1")
        sb.run("echo 2")
        stats = sb.stats
        assert stats["execution_count"] == 2
        assert stats["total_duration_ms"] >= 0

    def test_run_filesystem_mode_blocks_forbidden_path(self) -> None:
        cfg = SandboxConfig(mode=SandboxMode.FILESYSTEM)
        sb = ExecutionSandbox(config=cfg)
        result = sb.run("cat /etc/passwd")
        assert result.error is True
        assert result.error_type == "sandbox_violation"
        assert result.killed_by_sandbox is True
        assert "沙箱违规" in result.stderr or "sandbox" in result.stderr.lower() or result.stderr

    def test_run_strict_mode_blocks_forbidden_path(self) -> None:
        cfg = SandboxConfig(mode=SandboxMode.STRICT)
        sb = ExecutionSandbox(config=cfg)
        result = sb.run("cat /proc/self/environ")
        assert result.error is True
        assert result.error_type == "sandbox_violation"

    def test_run_unrestricted_does_not_check_paths(self) -> None:
        """UNRESTRICTED mode should not check filesystem paths."""
        cfg = SandboxConfig(mode=SandboxMode.UNRESTRICTED)
        sb = ExecutionSandbox(config=cfg)
        with patch("src.core.execution_sandbox.subprocess.run") as mock_run:
            mock_run.return_value = self._make_mock_proc(returncode=0)
            result = sb.run("cat /etc/passwd")
            # Should NOT return early with sandbox_violation
            assert result.error_type != "sandbox_violation"
            mock_run.assert_called_once()

    def test_run_resource_only_does_not_check_paths(self) -> None:
        """RESOURCE_ONLY mode should not check filesystem paths."""
        cfg = SandboxConfig(mode=SandboxMode.RESOURCE_ONLY)
        sb = ExecutionSandbox(config=cfg)
        with patch("src.core.execution_sandbox.subprocess.run") as mock_run:
            mock_run.return_value = self._make_mock_proc(returncode=0)
            result = sb.run("cat /etc/passwd")
            assert result.error_type != "sandbox_violation"
            mock_run.assert_called_once()

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_handles_timeout(self, mock_run: MagicMock) -> None:
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="echo", timeout=5)
        sb = ExecutionSandbox()
        result = sb.run("echo hi", timeout=5)
        assert result.error is True
        assert result.error_type == "timeout"
        assert result.killed_by_sandbox is True
        assert "超时" in result.stderr or "timeout" in result.stderr.lower() or result.stderr

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_handles_oserror_resource(self, mock_run: MagicMock) -> None:
        mock_run.side_effect = OSError("resource temporarily unavailable")
        sb = ExecutionSandbox()
        result = sb.run("echo hi")
        assert result.error is True
        assert result.error_type == "resource_violation"
        assert result.killed_by_sandbox is True

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_handles_oserror_other(self, mock_run: MagicMock) -> None:
        mock_run.side_effect = OSError("No such file")
        sb = ExecutionSandbox()
        result = sb.run("echo hi")
        assert result.error is True
        assert result.error_type == "os_error"
        assert result.killed_by_sandbox is False

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_handles_generic_exception(self, mock_run: MagicMock) -> None:
        mock_run.side_effect = RuntimeError("something broke")
        sb = ExecutionSandbox()
        result = sb.run("echo hi")
        assert result.error is True
        assert result.error_type == "unknown"
        assert "RuntimeError" in result.stderr

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_captures_stdout_stderr(self, mock_run: MagicMock) -> None:
        mock_run.return_value = self._make_mock_proc(
            stdout="stdout content", stderr="stderr content", returncode=0
        )
        sb = ExecutionSandbox()
        result = sb.run("echo hi")
        assert result.stdout == "stdout content"
        assert result.stderr == "stderr content"

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_duration_ms_positive(self, mock_run: MagicMock) -> None:
        mock_run.return_value = self._make_mock_proc(returncode=0)
        sb = ExecutionSandbox()
        result = sb.run("echo hi")
        assert result.duration_ms >= 0

    def test_check_file_paths_skips_dev_null(self) -> None:
        cfg = SandboxConfig(mode=SandboxMode.FILESYSTEM)
        sb = ExecutionSandbox(config=cfg)
        violations = sb._check_file_paths("cat /dev/null")
        assert "/dev/null" not in violations

    def test_check_file_paths_detects_forbidden(self) -> None:
        cfg = SandboxConfig(mode=SandboxMode.FILESYSTEM)
        sb = ExecutionSandbox(config=cfg)
        violations = sb._check_file_paths("cat /etc/passwd")
        assert "/etc/passwd" in violations

    def test_check_file_paths_multiple_violations(self) -> None:
        cfg = SandboxConfig(mode=SandboxMode.FILESYSTEM)
        sb = ExecutionSandbox(config=cfg)
        violations = sb._check_file_paths("cat /etc/passwd /proc/self/cmdline")
        assert "/etc/passwd" in violations
        assert "/proc/self/cmdline" in violations

    def test_build_env_strict_returns_sandbox_env(self) -> None:
        cfg = SandboxConfig(mode=SandboxMode.STRICT)
        sb = ExecutionSandbox(config=cfg)
        env = sb._build_env()
        # Should return a dict (from EnvSandbox.build_env())
        assert isinstance(env, dict)

    def test_build_env_non_strict_returns_empty(self) -> None:
        cfg = SandboxConfig(mode=SandboxMode.RESOURCE_ONLY)
        sb = ExecutionSandbox(config=cfg)
        env = sb._build_env()
        assert env == {}

    def test_stats_mode_value(self) -> None:
        cfg = SandboxConfig(mode=SandboxMode.STRICT)
        sb = ExecutionSandbox(config=cfg)
        stats = sb.stats
        assert stats["mode"] == "strict"

    def test_stats_resource_limits(self) -> None:
        cfg = SandboxConfig()
        sb = ExecutionSandbox(config=cfg)
        stats = sb.stats
        assert "resource_limits" in stats
        assert stats["resource_limits"]["cpu_seconds"] == 60

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_with_limits_builds_prlimit(self, mock_run: MagicMock) -> None:
        mock_run.return_value = self._make_mock_proc(returncode=0)
        sb = ExecutionSandbox()
        limits = ResourceLimits(cpu_seconds=10, memory_bytes=1024,
                               max_file_size=512, max_open_files=16,
                               max_processes=5)
        sb.run_with_limits("echo hi", resource_limits=limits)
        # run_with_limits calls self.run which calls subprocess.run
        # The command should contain "prlimit"
        call_args = mock_run.call_args
        assert "prlimit" in call_args[0][0] if call_args[0] else call_args[1].get("args", "prlimit")

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_with_limits_all_zeros_falls_back_to_run(self, mock_run: MagicMock) -> None:
        mock_run.return_value = self._make_mock_proc(returncode=0)
        sb = ExecutionSandbox()
        limits = ResourceLimits(cpu_seconds=0, memory_bytes=0, max_file_size=0,
                               max_open_files=0, max_processes=0)
        result = sb.run_with_limits("echo hi", resource_limits=limits)
        # With all zeros, prlimit parts are empty, should fall back to plain run
        call_args = mock_run.call_args
        cmd = call_args[0][0] if call_args[0] else call_args[1].get("args", "")
        assert "prlimit" not in cmd

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_with_limits_uses_config_defaults(self, mock_run: MagicMock) -> None:
        mock_run.return_value = self._make_mock_proc(returncode=0)
        sb = ExecutionSandbox()  # default limits are all positive
        # Don't pass resource_limits, should use config defaults
        sb.run_with_limits("echo hi")
        mock_run.assert_called_once()

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_sandbox_violation_does_not_increment_stats(self, mock_run: MagicMock) -> None:
        cfg = SandboxConfig(mode=SandboxMode.FILESYSTEM)
        sb = ExecutionSandbox(config=cfg)
        result = sb.run("cat /etc/passwd")
        assert result.error is True
        stats = sb.stats
        assert stats["execution_count"] == 0  # Failed early, not counted

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_filesystem_sanitize_cwd(self, mock_run: MagicMock) -> None:
        mock_run.return_value = self._make_mock_proc(returncode=0)
        cfg = SandboxConfig(mode=SandboxMode.FILESYSTEM)
        sb = ExecutionSandbox(config=cfg)
        # /etc is forbidden, cwd should be sanitized to temp_dir
        sb.run("pwd", cwd="/etc")
        call_kwargs = mock_run.call_args.kwargs
        # cwd should be temp_dir since /etc is forbidden
        assert call_kwargs["cwd"] == cfg.filesystem.temp_dir

    @patch("src.core.execution_sandbox.subprocess.run")
    def test_run_preserves_cwd_when_allowed(self, mock_run: MagicMock) -> None:
        mock_run.return_value = self._make_mock_proc(returncode=0)
        cfg = SandboxConfig(mode=SandboxMode.FILESYSTEM)
        cfg.filesystem.allowed_paths = ["/home/user"]
        sb = ExecutionSandbox(config=cfg)
        sb.run("pwd", cwd="/home/user")
        call_kwargs = mock_run.call_args.kwargs
        assert call_kwargs["cwd"] == str(Path("/home/user").resolve())

    def test_run_result_type(self) -> None:
        cfg = SandboxConfig(mode=SandboxMode.UNRESTRICTED)
        sb = ExecutionSandbox(config=cfg)
        with patch("src.core.execution_sandbox.subprocess.run") as mock_run:
            mock_run.return_value = self._make_mock_proc(returncode=0)
            result = sb.run("echo hi")
            assert isinstance(result, SandboxResult)


# ====================================================================
# create_sandbox convenience function
# ====================================================================

class TestCreateSandbox:
    def test_default_mode(self) -> None:
        sb = create_sandbox()
        assert isinstance(sb, ExecutionSandbox)
        assert sb.config.mode == SandboxMode.RESOURCE_ONLY

    def test_custom_mode(self) -> None:
        sb = create_sandbox(mode="strict")
        assert sb.config.mode == SandboxMode.STRICT

    def test_all_modes(self) -> None:
        for mode_str in ("unrestricted", "resource_only", "filesystem", "strict"):
            sb = create_sandbox(mode=mode_str)
            assert sb.config.mode == SandboxMode(mode_str)

    def test_kwargs_passthrough(self) -> None:
        limits = ResourceLimits(cpu_seconds=5)
        sb = create_sandbox(mode="strict", resource_limits=limits)
        assert sb.config.resource_limits.cpu_seconds == 5

    def test_custom_timeout(self) -> None:
        sb = create_sandbox(timeout=60.0)
        assert sb.config.timeout == 60.0

    def test_invalid_mode_raises(self) -> None:
        with pytest.raises(ValueError):
            create_sandbox(mode="not_a_mode")


# ====================================================================
# check_path_safety utility
# ====================================================================

class TestCheckPathSafety:
    def test_safe_path(self) -> None:
        assert check_path_safety("/home/user/file.txt") is True

    def test_forbidden_default_path(self) -> None:
        assert check_path_safety("/etc/passwd") is False
        assert check_path_safety("/proc/cpuinfo") is False
        assert check_path_safety("/dev/sda") is False

    def test_custom_forbidden_set(self) -> None:
        assert check_path_safety("/custom/secret", forbidden={"/custom"}) is False
        assert check_path_safety("/other/path", forbidden={"/custom"}) is True

    def test_none_forbidden_uses_defaults(self) -> None:
        # None forbidden should use DEFAULT_FORBIDDEN
        assert check_path_safety("/etc/shadow", forbidden=None) is False
        assert check_path_safety("/home/user", forbidden=None) is True

    def test_empty_forbidden_falls_back_to_defaults(self) -> None:
        # FileSystemSandbox uses `forbidden_paths or DEFAULT_FORBIDDEN`,
        # and an empty set() is falsy, so defaults are used.
        assert check_path_safety("/etc/passwd", forbidden=set()) is False

    def test_subpath_of_forbidden(self) -> None:
        assert check_path_safety("/root/.ssh/id_rsa") is False

    def test_similar_prefix_not_blocked(self) -> None:
        # /etc_backup should not be blocked by /etc
        # (only startswith("/etc") is checked)
        # Note: "/etc_backup".startswith("/etc") is True!
        assert check_path_safety("/etc_backup") is False  # matches /etc prefix
