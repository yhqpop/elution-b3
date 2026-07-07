"""Elution CLI 自动补全器测试 — CLI Completer Tests.

测试覆盖:
- CLICompleter 初始化
- register/unregister 分类
- get_all_commands/get_all_items
- complete 命令补全 / 工具补全 / shell 补全
- _match_prefix 前缀解析
- list_completions 描述
"""

import pytest
from src.cli.completer import CLICompleter, BUILTIN_COMMANDS


class TestCompleterInit:
    """补全器初始化测试。"""

    def test_default_init(self):
        """默认初始化。"""
        c = CLICompleter()
        assert c.file_completion is True
        assert c.min_prefix == 1

    def test_no_file_completion(self):
        """禁用文件补全。"""
        c = CLICompleter(file_completion=False)
        assert c.file_completion is False

    def test_custom_min_prefix(self):
        """自定义最小前缀。"""
        c = CLICompleter(min_prefix=3)
        assert c.min_prefix == 3

    def test_default_tools_registered(self):
        """默认工具已注册。"""
        c = CLICompleter()
        assert "read_file" in c.get_all_items()
        assert "write_file" in c.get_all_items()
        assert "terminal" in c.get_all_items()


class TestBuiltinCommands:
    """内置命令测试。"""

    def test_all_commands_present(self):
        """所有内置命令存在。"""
        c = CLICompleter()
        cmds = c.get_all_commands()
        assert "/exit" in cmds
        assert "/reset" in cmds
        assert "/stats" in cmds
        assert "/memory" in cmds
        assert "/help" in cmds

    def test_command_count(self):
        """内置命令数量正确。"""
        c = CLICompleter()
        assert len(c.get_all_commands()) == len(BUILTIN_COMMANDS)

    def test_complete_exit(self):
        """补全 /exit。"""
        c = CLICompleter()
        assert c.complete("/ex") == ["/exit"]

    def test_complete_reset(self):
        """补全 /reset。"""
        c = CLICompleter()
        assert c.complete("/res") == ["/reset"]

    def test_complete_stats(self):
        """补全 /stats。"""
        c = CLICompleter()
        assert c.complete("/sta") == ["/stats"]

    def test_complete_memory(self):
        """补全 /memory。"""
        c = CLICompleter()
        assert c.complete("/mem") == ["/memory"]

    def test_complete_help(self):
        """补全 /help。"""
        c = CLICompleter()
        assert c.complete("/hel") == ["/help"]

    def test_no_match(self):
        """无匹配的返回空列表。"""
        c = CLICompleter()
        assert c.complete("/zzzz") == []

    def test_empty_prefix_returns_all(self):
        """空前缀 + readline 行 -> 返回所有命令。"""
        c = CLICompleter()
        # line 非 None 时, 空文本返回所有命令
        result = c.complete("", line="")
        assert len(result) >= 5


class TestRegisterUnregister:
    """注册/注销分类测试。"""

    def test_register_new(self):
        """注册新分类。"""
        c = CLICompleter()
        c.register("mytools", ["tool_a", "tool_b"])
        assert "tool_a" in c.get_all_items()
        assert "tool_b" in c.get_all_items()

    def test_unregister(self):
        """注销分类返回被移除项。"""
        c = CLICompleter()
        c.register("temp", ["x", "y"])
        removed = c.unregister("temp")
        assert set(removed) == {"x", "y"}
        assert "x" not in c.get_all_items()
        assert "y" not in c.get_all_items()

    def test_unregister_nonexistent(self):
        """注销不存在的分类返回空列表。"""
        c = CLICompleter()
        assert c.unregister("nonexistent") == []

    def test_register_duplicate(self):
        """注册覆盖旧分类。"""
        c = CLICompleter()
        c.register("dup", ["a", "b"])
        c.register("dup", ["c"])
        items = c.get_all_items()
        assert "a" not in items
        assert "c" in items


class TestToolCompletion:
    """工具补全测试。"""

    def test_tool_prefix(self):
        """@ 前缀触发工具补全。"""
        c = CLICompleter()
        result = c.complete("@read")
        assert "@read_file" in result

    def test_tool_partial(self):
        """工具部分匹配。"""
        c = CLICompleter()
        result = c.complete("@w")
        assert "@write_file" in result

    def test_tool_no_match(self):
        """工具无匹配返回空。"""
        c = CLICompleter()
        result = c.complete("@zzznonexistent")
        assert result == []

    def test_custom_tool(self):
        """自定义工具可补全。"""
        c = CLICompleter()
        c.register("custom", ["my_tool"])
        result = c.complete("@my")
        assert "@my_tool" in result


class TestShellCompletion:
    """Shell 命令补全测试。"""

    def test_shell_prefix(self):
        """! 前缀触发 shell 补全。"""
        c = CLICompleter()
        result = c.complete("!py")
        assert "!python3" in result

    def test_shell_ls(self):
        """补全 ls 命令。"""
        c = CLICompleter()
        result = c.complete("!l")
        assert "!ls" in result

    def test_shell_no_match(self):
        """无匹配返回空。"""
        c = CLICompleter()
        assert c.complete("!zzz") == []


class TestGenericCompletion:
    """通用补全测试。"""

    def test_generic_matches_tools(self):
        """无前缀补全工具名。"""
        c = CLICompleter()
        result = c.complete("read")
        assert "read_file" in result

    def test_generic_empty(self):
        """空输入 + readline -> 返回命令列表。"""
        c = CLICompleter()
        result = c.complete("", line="")
        assert len(result) >= 5


class TestCompleteCommand:
    """精确补全测试。"""

    def test_single_match(self):
        """唯一匹配返回字符串。"""
        c = CLICompleter()
        assert c.complete_command("/ex") == "/exit"

    def test_multiple_matches(self):
        """多个匹配返回 None。"""
        c = CLICompleter()
        c.register("tools2", ["tool_a", "tool_b"])
        result = c.complete_command("to")
        assert result is None

    def test_no_match(self):
        """无匹配返回 None。"""
        c = CLICompleter()
        assert c.complete_command("/zzz") is None


class TestListCompletions:
    """补全列表描述测试。"""

    def test_with_descriptions(self):
        """有描述命令返回描述。"""
        c = CLICompleter()
        results = c.list_completions("/ex")
        assert results == [("/exit", "退出 REPL")]

    def test_without_description(self):
        """无描述命令返回空描述。"""
        c = CLICompleter()
        results = c.list_completions("")
        # 内置命令都有描述
        for item, desc in results:
            if item.startswith("/"):
                assert isinstance(desc, str)
