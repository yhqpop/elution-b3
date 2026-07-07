"""Elution CLI 命令历史持久化。

功能:
- 命令历史读写
- 跨会话持久化 (JSON 文件存储)
- 去重与容量限制
- 搜索历史命令
- 与 readline 集成

设计原则:
- 使用 JSON 格式存储，人类可读
- 自动去重 (保留最新时间戳)
- 默认最大 1000 条记录
- 每条记录包含: 命令文本、时间戳、是否成功
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class HistoryEntry:
    """单条历史记录。

    Attributes:
        command: 命令文本
        timestamp: 执行时间戳
        success: 执行是否成功
    """
    command: str
    timestamp: float
    success: bool = True

    def to_dict(self) -> Dict:
        """序列化为字典。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "HistoryEntry":
        """从字典反序列化。"""
        return cls(
            command=data.get("command", ""),
            timestamp=data.get("timestamp", 0.0),
            success=data.get("success", True),
        )


class CLIHistory:
    """命令行历史管理器。

    功能:
    - 持久化存储命令历史
    - 去重与容量控制
    - 搜索与过滤
    - 与 readline 集成

    Attributes:
        storage_path: 历史文件路径
        max_entries: 最大记录数
        entries: 当前内存中的历史条目列表
        dedup: 是否启用去重

    Example:
        >>> history = CLIHistory()
        >>> history.add("python3 main.py --help")
        >>> history.search("python")  # 返回匹配的历史命令
        >>> history.setup_readline()  # 与 readline 集成
    """

    def __init__(
        self,
        storage_path: Optional[str] = None,
        max_entries: int = 1000,
        dedup: bool = True,
    ) -> None:
        """初始化历史管理器。

        Args:
            storage_path: 历史文件路径，默认 ~/.elution/history.json
            max_entries: 最大记录数，超出时删除最早记录
            dedup: 是否启用去重 (相同命令只保留最新)
        """
        if storage_path is None:
            history_dir = Path.home() / ".elution"
            history_dir.mkdir(exist_ok=True)
            storage_path = str(history_dir / "history.json")

        self.storage_path: str = storage_path
        self.max_entries: int = max_entries
        self.dedup: bool = dedup
        self.entries: List[HistoryEntry] = []

        # 加载已有历史
        self._load()

    def _load(self) -> None:
        """从文件加载历史记录。"""
        try:
            path = Path(self.storage_path)
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    self.entries = [HistoryEntry.from_dict(item) for item in data]
        except (json.JSONDecodeError, OSError):
            self.entries = []

    def _save(self) -> None:
        """将历史记录保存到文件。"""
        try:
            path = Path(self.storage_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump([e.to_dict() for e in self.entries], f, ensure_ascii=False, indent=2)
        except OSError:
            pass

    def add(self, command: str, success: bool = True) -> None:
        """添加命令到历史。

        Args:
            command: 命令文本
            success: 执行是否成功
        """
        command = command.strip()
        if not command:
            return

        entry = HistoryEntry(command=command, timestamp=time.time(), success=success)

        # 去重: 移除相同命令的旧记录
        if self.dedup:
            self.entries = [e for e in self.entries if e.command != command]

        self.entries.append(entry)

        # 容量控制
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries:]

        self._save()

    def add_failed(self, command: str) -> None:
        """添加失败的命令到历史。

        Args:
            command: 命令文本
        """
        self.add(command, success=False)

    def get_all(self) -> List[str]:
        """获取所有命令文本。

        Returns:
            命令文本列表 (按时间正序)
        """
        return [e.command for e in self.entries]

    def get_recent(self, count: int = 10) -> List[str]:
        """获取最近 N 条命令。

        Args:
            count: 条数

        Returns:
            最近命令列表 (按时间逆序)
        """
        recent = self.entries[-count:]
        return [e.command for e in reversed(recent)]

    def search(self, pattern: str, case_sensitive: bool = False) -> List[Tuple[str, float]]:
        """搜索历史命令。

        Args:
            pattern: 搜索模式
            case_sensitive: 是否区分大小写

        Returns:
            (命令, 时间戳) 列表
        """
        results: List[Tuple[str, float]] = []
        search_pattern = pattern if case_sensitive else pattern.lower()

        for entry in self.entries:
            cmd = entry.command if case_sensitive else entry.command.lower()
            if search_pattern in cmd:
                results.append((entry.command, entry.timestamp))

        return results

    def get_stats(self) -> Dict[str, int]:
        """获取历史统计信息。

        Returns:
            统计字典 {total, success, failed, unique}
        """
        total = len(self.entries)
        success = sum(1 for e in self.entries if e.success)
        failed = total - success
        unique = len(set(e.command for e in self.entries))
        return {
            "total": total,
            "success": success,
            "failed": failed,
            "unique": unique,
        }

    def clear(self) -> int:
        """清空历史记录。

        Returns:
            被清空的记录数
        """
        count = len(self.entries)
        self.entries = []
        self._save()
        return count

    def setup_readline(self) -> None:
        """将历史加载到 readline，支持上下箭头导航。

        自动导入 readline 模块并设置历史记录。
        """
        try:
            import readline
            readline.set_history_length(self.max_entries)
            for cmd in self.entries:
                readline.add_history(cmd.command)
        except ImportError:
            pass  # readline 在某些平台不可用

    def __len__(self) -> int:
        """历史记录数。"""
        return len(self.entries)

    def __getitem__(self, index: int) -> HistoryEntry:
        """按索引访问历史记录。

        Args:
            index: 索引 (支持负数索引)

        Returns:
            HistoryEntry 对象
        """
        return self.entries[index]

    def __contains__(self, command: str) -> bool:
        """检查命令是否在历史中。

        Args:
            command: 命令文本

        Returns:
            True 如果存在
        """
        return any(e.command == command for e in self.entries)

    def export(self, path: Optional[str] = None) -> str:
        """导出历史记录到文件。

        Args:
            path: 导出路径，默认为 stdout 返回

        Returns:
            历史记录的 JSON 字符串
        """
        data = json.dumps([e.to_dict() for e in self.entries], ensure_ascii=False, indent=2)
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(data)
        return data
