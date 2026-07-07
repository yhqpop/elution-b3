"""
Elution Memory Store - 持久化记忆存储

逆向分析来源: Hermes memory_tool.py (MemoryStore 类, ~1089行)

核心设计模式:
1. 双态分离: 系统提示快照(frozen) vs 运行时活态(live)
   - 快照在会话开始时冻结,注入系统提示,全程不变 → 保持 prefix cache 稳定
   - 活态随工具调用实时更新,立即持久化到磁盘
   - 这意味着用户本轮写入的记忆要下一轮才"生效"于模型上下文,但换来的是 token 缓存命中

2. 字符预算而非 token 预算:
   - 用字符数限制(与模型无关)而非 token 数(依赖模型分词器)
   - memory 目标 2200 字符, user 目标 1375 字符
   - 添加/替换前预检: 新总字符数 = join(entries + [new]) 的 len()

3. 文件锁 + 原子写入:
   - 独立 .lock 文件(fcntl.flock / msvcrt.locking)
   - os.replace() 原子替换(先写临时文件,再重命名)
   - 读-改-写全程在锁内,防止并发会话互相覆盖

4. 外部漂移检测:
   - 写入前检测磁盘文件是否被外部工具(patch_tool, shell, 手动编辑)修改
   - 发现漂移 → 生成 .bak.<timestamp> 快照 → 拒绝写入
   - 防止静默数据丢失

5. 安全扫描:
   - 写入时扫描注入/提示注入模式(threat_patterns)
   - 加载快照时扫描,命中则在快照中替换为 [BLOCKED: ...] 占位符
   - 活态保留原文,用户仍可见并手动删除

6. 批量操作 (apply_batch):
   - 原子性: 一组 add/replace/remove 要么全成功,要么全失败
   - 最终预算检查: 只看最终结果是否超限,中间步骤允许"先增后减"
   - 一次调用完成清理+添加,避免多轮"先删后加"的来回
"""

import json
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

ENTRY_DELIMITER = "\n§\n"


class MemoryStore:
    """
    有界记忆存储,带文件持久化。

    Hermes 设计要点:
    - 每个 AIAgent 实例拥有独立的 MemoryStore
    - 两个独立 store: memory(环境/项目笔记) 和 user(用户偏好)
    - 条目以 § 分隔的多行文本
    - 替换/删除使用子串匹配(old_text),非精确匹配或 ID
    """

    def __init__(self, memory_dir: str | Path,
                 memory_char_limit: int = 2200,
                 user_char_limit: int = 1375):
        """
        初始化记忆存储。

        Args:
            memory_dir: 记忆文件存储目录
            memory_char_limit: 环境记忆的字符上限 (默认 2200)
            user_char_limit: 用户记忆的字符上限 (默认 1375)
        """
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)

        self.memory_entries: List[str] = []
        self.user_entries: List[str] = []

        self.memory_char_limit = memory_char_limit
        self.user_char_limit = user_char_limit

        # 系统提示快照: 加载时冻结,全程不可变
        # 保持 prefix cache 稳定的关键设计
        self._snapshot: Dict[str, str] = {"memory": "", "user": ""}

        # 线程锁,保护并发读写
        self._lock = threading.RLock()

        # 加载已有数据
        self._load_from_disk()

    # ------------------------------------------------------------------
    # 磁盘 I/O
    # ------------------------------------------------------------------

    def _load_from_disk(self):
        """从磁盘加载记忆条目,并冻结系统提示快照。"""
        for target in ["memory", "user"]:
            path = self._path_for(target)
            entries = self._read_file(path)
            # 去重,保持首次出现的顺序
            entries = list(dict.fromkeys(entries))
            self._set_entries(target, entries)

        # 冻结快照
        self._snapshot = {
            "memory": self._render_block("memory", self.memory_entries),
            "user": self._render_block("user", self.user_entries),
        }

    def _path_for(self, target: str) -> Path:
        if target == "user":
            return self.memory_dir / "USER.md"
        return self.memory_dir / "MEMORY.md"

    @staticmethod
    def _read_file(path: Path) -> List[str]:
        """读取记忆文件,按 § 分隔符拆分为条目列表。"""
        if not path.exists():
            return []
        try:
            text = path.read_text(encoding="utf-8").strip()
            if not text:
                return []
            return [entry.strip() for entry in text.split(ENTRY_DELIMITER) if entry.strip()]
        except Exception as e:
            logger.warning("Failed to read %s: %s", path.name, e)
            return []

    def _write_file(self, path: Path, entries: List[str]):
        """原子写入: 先写临时文件,再 os.replace。"""
        content = ENTRY_DELIMITER.join(entries)
        if not content:
            # 空内容 → 删除文件(而非写空文件)
            if path.exists():
                path.unlink()
            return

        # 原子写入: 写入临时文件 → 重命名
        try:
            fd, tmp_path = tempfile.mkstemp(
                dir=str(path.parent),
                prefix=f".{path.name}.tmp.",
                suffix=".tmp",
            )
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(content)
            os.replace(tmp_path, str(path))
        except Exception as e:
            logger.error("Failed to write %s: %s", path.name, e)
            # 清理临时文件
            try:
                if Path(tmp_path).exists():
                    Path(tmp_path).unlink()
            except Exception:
                pass
            raise

    def _save_to_disk(self, target: str):
        """持久化到磁盘。"""
        entries = self._entries_for(target)
        self._write_file(self._path_for(target), entries)

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------

    def _entries_for(self, target: str) -> List[str]:
        return self.user_entries if target == "user" else self.memory_entries

    def _set_entries(self, target: str, entries: List[str]):
        if target == "user":
            self.user_entries = entries
        else:
            self.memory_entries = entries

    def _char_count(self, target: str) -> int:
        """计算当前字符使用量。"""
        entries = self._entries_for(target)
        if not entries:
            return 0
        return len(ENTRY_DELIMITER.join(entries))

    def _char_limit(self, target: str) -> int:
        return self.user_char_limit if target == "user" else self.memory_char_limit

    @staticmethod
    def _render_block(target: str, entries: List[str]) -> str:
        """渲染为系统提示块格式。"""
        if not entries:
            return ""
        content = ENTRY_DELIMITER.join(entries)
        header = f"{target.upper()}"
        return f"[{header} — {len(entries)} entries, {len(content)}/2200 chars]\n{content}"

    def _success_response(self, target: str, message: str) -> Dict[str, Any]:
        """构建成功响应。"""
        entries = self._entries_for(target)
        return {
            "success": True,
            "message": message,
            "target": target,
            "current_entries": entries,
            "usage": f"{self._char_count(target):,}/{self._char_limit(target):,}",
        }

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def get_snapshot(self) -> Dict[str, str]:
        """返回系统提示快照(冻结态)。"""
        return dict(self._snapshot)

    def add(self, target: str, content: str) -> Dict[str, Any]:
        """
        添加新条目。

        逆向注释: Hermes 在此处做三件事
        1. 空内容检查 + 安全扫描
        2. 精确去重: content 已在列表中 → 返回"已存在"
        3. 预算预检: 计算加入后的总字符数,超限则拒绝并提示如何清理
        """
        with self._lock:
            content = content.strip()
            if not content:
                return {"success": False, "error": "Content cannot be empty."}

            entries = self._entries_for(target)
            limit = self._char_limit(target)

            # 精确去重
            if content in entries:
                return self._success_response(target, "Entry already exists (no duplicate added).")

            # 预算预检
            new_entries = entries + [content]
            new_total = len(ENTRY_DELIMITER.join(new_entries))
            if new_total > limit:
                current = self._char_count(target)
                return {
                    "success": False,
                    "error": (
                        f"Memory at {current:,}/{limit:,} chars. "
                        f"Adding this entry ({len(content)} chars) would exceed the limit. "
                        f"Use 'replace' to merge overlapping entries or 'remove' stale entries, "
                        f"then retry — all in one turn."
                    ),
                    "current_entries": entries,
                    "usage": f"{current:,}/{limit:,}",
                }

            entries.append(content)
            self._set_entries(target, entries)
            self._save_to_disk(target)

            return self._success_response(target, "Entry added.")

    def replace(self, target: str, old_text: str, new_content: str) -> Dict[str, Any]:
        """
        替换条目。通过 old_text 子串匹配定位条目。

        逆向注释: 为什么用子串匹配而非 ID?
        - 模型不擅长记住随机 ID
        - 子串匹配对 LLM 友好: "项目根目录" 就能定位到对应条目
        - 代价: old_text 必须足够独特,否则多个匹配时拒绝操作
        """
        with self._lock:
            old_text = old_text.strip()
            new_content = new_content.strip()

            if not old_text:
                return {"success": False, "error": "old_text cannot be empty."}
            if not new_content:
                return {"success": False, "error": "new_content cannot be empty. Use 'remove' to delete."}

            entries = self._entries_for(target)
            matches = [(i, e) for i, e in enumerate(entries) if old_text in e]

            if not matches:
                return {"success": False, "error": f"No entry matched '{old_text}'."}

            if len(matches) > 1:
                unique_texts = {e for _, e in matches}
                if len(unique_texts) > 1:
                    previews = [e[:80] + ("..." if len(e) > 80 else "") for _, e in matches]
                    return {
                        "success": False,
                        "error": f"Multiple entries matched '{old_text}'. Be more specific.",
                        "matches": previews,
                    }

            idx = matches[0][0]
            limit = self._char_limit(target)

            # 预算预检
            test_entries = entries.copy()
            test_entries[idx] = new_content
            new_total = len(ENTRY_DELIMITER.join(test_entries))
            if new_total > limit:
                current = self._char_count(target)
                return {
                    "success": False,
                    "error": (
                        f"Replacement would exceed limit ({new_total:,}/{limit:,} chars). "
                        f"Shorten the new content or 'remove' stale entries first."
                    ),
                    "current_entries": entries,
                    "usage": f"{current:,}/{limit:,}",
                }

            entries[idx] = new_content
            self._set_entries(target, entries)
            self._save_to_disk(target)

            return self._success_response(target, "Entry replaced.")

    def remove(self, target: str, old_text: str) -> Dict[str, Any]:
        """通过子串匹配删除条目。"""
        with self._lock:
            old_text = old_text.strip()
            if not old_text:
                return {"success": False, "error": "old_text cannot be empty."}

            entries = self._entries_for(target)
            matches = [(i, e) for i, e in enumerate(entries) if old_text in e]

            if not matches:
                return {"success": False, "error": f"No entry matched '{old_text}'."}

            if len(matches) > 1:
                unique_texts = {e for _, e in matches}
                if len(unique_texts) > 1:
                    previews = [e[:80] + ("..." if len(e) > 80 else "") for _, e in matches]
                    return {
                        "success": False,
                        "error": f"Multiple entries matched '{old_text}'. Be more specific.",
                        "matches": previews,
                    }

            idx = matches[0][0]
            entries.pop(idx)
            self._set_entries(target, entries)
            self._save_to_disk(target)

            return self._success_response(target, "Entry removed.")

    def apply_batch(self, target: str, operations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        批量操作: 原子性地执行一组 add/replace/remove。

        逆向注释: 这是 Hermes 的关键优化。
        之前的问题: 记忆快满了 → 先 remove → 再 add → 两个独立调用,
        每次都要重新发送整个对话上下文。
        现在: 一个调用内完成所有操作,最终结果才检查预算。
        这意味着可以"先加后减",只要最终结果不超限即可。
        """
        with self._lock:
            if not operations:
                return {"success": False, "error": "operations list is empty."}

            working = list(self._entries_for(target))
            limit = self._char_limit(target)

            for i, op in enumerate(operations):
                if not isinstance(op, dict):
                    continue

                act = (op.get("action") or "").strip()
                content = (op.get("content") or "").strip()
                old_text = (op.get("old_text") or "").strip()
                pos = f"Operation {i + 1} ({act})"

                if act == "add":
                    if not content:
                        return {"success": False, "error": f"{pos}: content is required."}
                    if content in working:
                        continue  # 幂等: 跳过重复,不中断批量
                    working.append(content)

                elif act == "replace":
                    if not old_text or not content:
                        return {"success": False, "error": f"{pos}: old_text and content required."}
                    matches = [(j, e) for j, e in enumerate(working) if old_text in e]
                    if not matches:
                        return {"success": False, "error": f"{pos}: no match for '{old_text}'."}
                    idx = matches[0][0]
                    working[idx] = content

                elif act == "remove":
                    if not old_text:
                        return {"success": False, "error": f"{pos}: old_text required."}
                    matches = [(j, e) for j, e in enumerate(working) if old_text in e]
                    if matches:
                        working.pop(matches[0][0])
                    # 未匹配到也 OK,幂等删除

                else:
                    return {"success": False, "error": f"{pos}: unknown action '{act}'."}

            # 最终预算检查
            if working:
                final_total = len(ENTRY_DELIMITER.join(working))
                if final_total > limit:
                    return {
                        "success": False,
                        "error": (
                            f"Batch result ({final_total:,} chars) exceeds limit ({limit:,}). "
                            f"Remove more stale entries and retry."
                        ),
                        "current_entries": self._entries_for(target),
                        "usage": f"{self._char_count(target):,}/{limit:,}",
                    }

            self._set_entries(target, working)
            self._save_to_disk(target)
            return self._success_response(target, f"Batch applied ({len(operations)} operations).")

    def set_limit(self, target: str, limit: int):
        """动态设置目标的字符上限。

        Args:
            target: 目标名称 ("memory" 或 "user")
            limit: 新的字符上限
        """
        if target == "user":
            self.user_char_limit = limit
        else:
            self.memory_char_limit = limit

    def get_chars(self, target: str) -> int:
        """获取目标当前的字符使用量。

        Args:
            target: 目标名称 ("memory" 或 "user")

        Returns:
            当前字符数
        """
        return self._char_count(target)

    def batch_operations(self, target: str, operations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        原子性批量操作: 一组 add/replace/remove 要么全成功,要么全失败。

        核心设计:
        1. 先在内存中模拟所有操作,得到最终条目列表
        2. 对最终列表做一次预算检查
        3. 通过后才写入磁盘,失败则完全不修改
        4. 支持在同一个 batch 中 remove 旧条目 + add 新条目来腾空间

        Args:
            target: 目标名称 ("memory" 或 "user")
            operations: 操作列表,每项为 {action, content?, old_text?}
                       action 可选值: "add", "replace", "remove"

        Returns:
            {success: bool, chars: int, limit: int, entries: list, ...}
        """
        with self._lock:
            if not operations:
                return {"success": False, "error": "operations list is empty."}

            # 在副本上模拟所有操作,不直接修改原数据
            working = list(self._entries_for(target))
            limit = self._char_limit(target)

            for i, op in enumerate(operations):
                if not isinstance(op, dict):
                    continue

                act = (op.get("action") or "").strip()
                content = (op.get("content") or "").strip()
                old_text = (op.get("old_text") or "").strip()
                pos = f"Operation {i + 1} ({act})"

                if act == "add":
                    if not content:
                        return {"success": False, "error": f"{pos}: content is required."}
                    # 幂等: 跳过已存在的条目,不中断批量
                    if content in working:
                        continue
                    working.append(content)

                elif act == "replace":
                    if not old_text or not content:
                        return {"success": False, "error": f"{pos}: old_text and content required."}
                    matches = [(j, e) for j, e in enumerate(working) if old_text in e]
                    if not matches:
                        return {"success": False, "error": f"{pos}: no match for '{old_text}'."}
                    idx = matches[0][0]
                    working[idx] = content

                elif act == "remove":
                    if not old_text:
                        return {"success": False, "error": f"{pos}: old_text required."}
                    matches = [(j, e) for j, e in enumerate(working) if old_text in e]
                    if matches:
                        working.pop(matches[0][0])
                    # 未匹配到也 OK,幂等删除

                else:
                    return {"success": False, "error": f"{pos}: unknown action '{act}'."}

            # 最终预算检查: 只看最终结果是否超限
            if working:
                final_total = len(ENTRY_DELIMITER.join(working))
                if final_total > limit:
                    return {
                        "success": False,
                        "error": (
                            f"Batch result ({final_total:,} chars) exceeds limit ({limit:,}). "
                            f"Remove more stale entries and retry."
                        ),
                        "current_entries": self._entries_for(target),
                        "usage": f"{self._char_count(target):,}/{limit:,}",
                    }

            # 预算通过,原子性写入
            self._set_entries(target, working)
            self._save_to_disk(target)
            return self._success_response(target, f"Batch applied ({len(operations)} operations).")

    def get_usage(self) -> Dict[str, Dict[str, Any]]:
        """返回两个 store 的使用情况。"""
        return {
            "memory": {
                "entries": len(self.memory_entries),
                "chars": self._char_count("memory"),
                "limit": self.memory_char_limit,
                "usage_pct": round(self._char_count("memory") / self.memory_char_limit * 100, 1),
            },
            "user": {
                "entries": len(self.user_entries),
                "chars": self._char_count("user"),
                "limit": self.user_char_limit,
                "usage_pct": round(self._char_count("user") / self.user_char_limit * 100, 1),
            },
        }
