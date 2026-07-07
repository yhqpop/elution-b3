"""Elution CLI 自动补全器 — readline completer 实现。

功能:
- 内置命令补全 (/exit, /reset, /stats, /memory, /help)
- 自定义补全项注册
- 上下文感知补全 (根据输入前缀过滤)
- 空格触发补全模式 (输入 '/' 后自动补全命令)
- 与 readline 集成

用法:
    completer = CLICompleter()
    completer.register("tool", ["read_file", "write_file", "terminal"])
    readline.set_completer(completer.complete)
    readline.parse_and_bind("TAB: complete")
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Set, Tuple


# 内置命令列表
BUILTIN_COMMANDS: List[str] = [
    "/exit",
    "/reset",
    "/stats",
    "/memory",
    "/help",
    "/status",
    "/fitness",
    "/evolve",
    "/auto",
    "/interactive",
    "/bg",
    "/bgstop",
    "/bgstatus",
    "/bgchanges",
    "/codeevo",
    "/codestatus",
    "/bench",
    "/fullauto",
    "/tune",
    "/rollback",
    "/reflect",
]


class CLICompleter:
    """命令行自动补全器。

    支持:
    - 内置命令补全
    - 自定义分类补全项
    - 文件路径补全
    - 上下文感知 (根据输入内容选择补全策略)

    Attributes:
        categories: 自定义补全分类字典 {category: [items]}
        file_completion: 是否启用文件路径补全
        min_prefix: 最小触发前缀长度

    Example:
        >>> completer = CLICompleter()
        >>> completer.complete("/ex", None)
        ['/exit']
        >>> completer.register("tools", ["read", "write"])
        >>> completer.complete("@r", None)
        ['@read']
    """

    def __init__(self, file_completion: bool = True, min_prefix: int = 1) -> None:
        """初始化补全器。

        Args:
            file_completion: 是否启用文件路径补全
            min_prefix: 最小前缀长度 (少于这个长度不补全)
        """
        self.categories: Dict[str, List[str]] = {}
        self.file_completion = file_completion
        self.min_prefix = min_prefix
        self._file_cache: Optional[Dict[str, List[str]]] = None
        self._file_cache_dir: Optional[str] = None

        # 注册默认分类
        self.register("tools", [
            "write_file", "read_file", "search_files", "patch",
            "terminal", "web_search", "web_fetch",
        ])

    def register(self, category: str, items: List[str]) -> None:
        """注册一组补全项。

        Args:
            category: 分类名称 (如 "tools", "files")
            items: 补全项列表
        """
        self.categories[category] = sorted(set(items))

    def unregister(self, category: str) -> List[str]:
        """移除一个补全分类。

        Args:
            category: 分类名称

        Returns:
            被移除的补全项列表
        """
        return self.categories.pop(category, [])

    def get_all_commands(self) -> List[str]:
        """获取所有补全命令列表。

        Returns:
            内置命令列表
        """
        return list(BUILTIN_COMMANDS)

    def get_all_items(self) -> List[str]:
        """获取所有自定义补全项。

        Returns:
            扁平化的所有分类补全项
        """
        items: List[str] = []
        for cat_items in self.categories.values():
            items.extend(cat_items)
        return sorted(set(items))

    def _get_file_completions(self, prefix: str) -> List[str]:
        """获取文件路径补全。

        Args:
            prefix: 路径前缀

        Returns:
            匹配的文件/目录列表
        """
        if not self.file_completion:
            return []

        try:
            # 解析当前目录和文件名前缀
            head, tail = os.path.split(prefix)
            search_dir = head or "."

            # 缓存优化: 同目录只扫描一次
            if search_dir != self._file_cache_dir:
                try:
                    entries = os.listdir(search_dir)
                    self._file_cache = {e: e for e in entries}
                    self._file_cache_dir = search_dir
                except OSError:
                    return []

            # 过滤匹配的条目
            matches: List[str] = []
            for entry in (self._file_cache or {}):
                if not tail or entry.startswith(tail):
                    full_path = os.path.join(search_dir, entry) if search_dir != "." else entry
                    if os.path.isdir(full_path):
                        full_path += "/"
                    matches.append(full_path)

            return sorted(matches)

        except OSError:
            return []

    def _match_prefix(self, text: str) -> Tuple[str, str]:
        """解析输入文本的前缀和触发符。

        Args:
            text: 当前输入文本

        Returns:
            (触发符, 前缀) 元组。触发符为 '', '/', '@' 等。
        """
        # 取最后一个单词
        words = text.split()
        current = words[-1] if words else text

        if current.startswith("/"):
            return ("/", current)
        elif current.startswith("@"):
            return ("@", current)
        elif current.startswith("!"):
            return ("!", current)
        else:
            return ("", current)

    def complete(self, text: str, line: Optional[str] = None) -> List[str]:
        """补全函数，可绑定到 readline.set_completer。

        补全策略:
        - '/' 前缀 -> 内置命令补全
        - '@' 前缀 -> 工具名补全
        - '!' 前缀 -> shell 命令补全
        - 无前缀 -> 通用补全 (分类项 + 文件路径)

        Args:
            text: 当前要补全的单词
            line: 完整命令行 (readline 回调提供)

        Returns:
            补全候选列表
        """
        if not text and line is None:
            return []

        if not text:
            return self.get_all_commands()

        trigger, prefix = self._match_prefix(text)

        if trigger == "/":
            return self._complete_commands(prefix)
        elif trigger == "@":
            return self._complete_tools(prefix)
        elif trigger == "!":
            return self._complete_shell(prefix)
        else:
            return self._complete_generic(text)

    def readline_complete(self, text: str, state: int) -> Optional[str]:
        """符合 readline 要求的补全回调。

        readline 对每个 text 会多次调用此函数，state=0,1,2...
        每次只返回一个候选项。用完了返回 None。

        Args:
            text: 当前要补全的单词前缀
            state: 第几个候选项（从0开始）

        Returns:
            第 state 个候选项，或 None
        """
        if not hasattr(self, '_rl_cache') or self._rl_cache_text != text:
            self._rl_cache = self.complete(text)
            self._rl_cache_text = text
        if state < len(self._rl_cache):
            return self._rl_cache[state]
        return None

    def _complete_commands(self, prefix: str) -> List[str]:
        """补全内置命令。

        Args:
            prefix: 命令前缀 (含 '/' 前缀)

        Returns:
            匹配的命令列表
        """
        matches: List[str] = []
        for cmd in BUILTIN_COMMANDS:
            if cmd.startswith(prefix):
                matches.append(cmd)
        return matches

    def _complete_tools(self, prefix: str) -> List[str]:
        """补全工具名。

        Args:
            prefix: 工具前缀 (含 '@' 前缀)

        Returns:
            匹配的工具列表 (带 '@' 前缀)
        """
        tool_prefix = prefix[1:]  # 去掉 '@'
        matches: List[str] = []
        for tool in self.get_all_items():
            if tool.startswith(tool_prefix):
                matches.append(f"@{tool}")
        return matches

    def _complete_shell(self, prefix: str) -> List[str]:
        """补全 shell 命令。

        Args:
            prefix: shell 命令前缀

        Returns:
            常见 shell 命令匹配
        """
        common_commands = [
            "ls", "cd", "pwd", "mkdir", "rm", "cp", "mv",
            "cat", "grep", "find", "python3", "pip", "pip3",
            "git", "docker", "curl", "wget",
        ]
        cmd_prefix = prefix[1:]  # 去掉 '!'
        return [f"!{cmd}" for cmd in common_commands if cmd.startswith(cmd_prefix)]

    def _complete_generic(self, text: str) -> List[str]:
        """通用补全：分类项 + 文件路径。

        Args:
            text: 输入文本

        Returns:
            补全候选列表
        """
        matches: List[str] = []
        seen: Set[str] = set()

        # 自定义分类补全
        for item in self.get_all_items():
            if item.startswith(text) and item not in seen:
                matches.append(item)
                seen.add(item)

        # 文件路径补全
        if any(c in text for c in ("/", "\\", "~")):
            file_matches = self._get_file_completions(text)
            for f in file_matches:
                if f not in seen:
                    matches.append(f)
                    seen.add(f)

        return matches

    def complete_command(self, text: str) -> Optional[str]:
        """精确补全命令（单结果）。

        Args:
            text: 输入文本

        Returns:
            唯一匹配的命令，或 None
        """
        results = self.complete(text)
        if len(results) == 1:
            return results[0]
        return None

    def list_completions(self, text: str) -> List[Tuple[str, str]]:
        """列出补全候选及其描述。

        Args:
            text: 输入文本

        Returns:
            (补全项, 描述) 列表
        """
        results = self.complete(text)
        descriptions: Dict[str, str] = {
            "/exit": "退出 REPL",
            "/reset": "重置会话",
            "/stats": "会话统计",
            "/memory": "记忆快照",
            "/help": "显示帮助",
        }
        return [(r, descriptions.get(r, "")) for r in results]
