"""
Elution Memory Evolution — 记忆进化模块

扩展基础记忆系统,实现以下能力:
1. 用户偏好学习: 从交互模式中隐式检测用户偏好
2. 项目上下文记忆: 按 git 仓库隔离项目特定记忆
3. 反馈驱动风格调整: 从用户反馈中提炼风格偏好并更新画像

设计原则:
- 所有类均可独立使用,也可组合使用
- 数据结构持久化到 JSON 文件,与 MEMORY.md / USER.md 互补
- 线程安全: 内部使用 RLock 保护共享状态
- 错误可恢复: 任何单点失败不导致整体崩溃
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .memory_store import ENTRY_DELIMITER

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# TTL 默认值 (秒)
DEFAULT_ENTRY_TTL_SECONDS = 30 * 24 * 60 * 60  # 30 天
DEFAULT_PROJECT_TTL_SECONDS = 90 * 24 * 60 * 60  # 90 天

# 偏好置信度阈值
CONFIDENCE_THRESHOLD_UPDATE = 0.7    # 超过此值才写入风格画像
CONFIDENCE_THRESHOLD_AUTO = 0.5     # 隐式学习置信度起步

# 反馈信号累积阈值: 相似信号达到此次数才更新偏好
FEEDBACK_SIGNAL_THRESHOLD = 3

# 压缩触发阈值: 条目数超过此值时触发自动压缩
AUTO_COMPACT_TRIGGER = 100

# ---------------------------------------------------------------------------
# 枚举与数据类
# ---------------------------------------------------------------------------


class MemoryCategory(str, Enum):
    """记忆条目分类."""

    PREFERENCE = "preference"   # 用户偏好
    FACT = "fact"              # 事实/身份信息
    PROJECT = "project"        # 项目上下文
    STYLE = "style"           # 风格偏好


class FeedbackType(str, Enum):
    """反馈信号类型."""

    PRAISE = "praise"        # 正面反馈
    CRITIQUE = "critique"    # 负面反馈 / 改进建议
    CORRECTION = "correction" # 纠正
    NEUTRAL = "neutral"      # 无明确倾向


class BehaviorDimension(str, Enum):
    """行为维度 — 可被反馈影响的用户体验方面."""

    VERBOSITY = "verbosity"        # 详细程度 (冗长 vs 简洁)
    TECHNICAL_DEPTH = "technical_depth"  # 技术深度
    CODE_STYLE = "code_style"      # 代码风格
    TONE = "tone"                   # 语气
    FORMAT = "format"               # 格式偏好


@dataclass
class StructuredEntry:
    """结构化记忆条目.

    每个条目包含:
    - id: 唯一标识
    - category: 分类 (preference/fact/project/style)
    - content: 记忆内容
    - confidence: 置信度 (0.0~1.0), 越高越可靠
    - last_seen: 最后被引用的时间戳
    - frequency: 被引用的次数
    - ttl_seconds: 条目生存时间,默认 30 天
    - created_at: 创建时间
    - metadata: 附加元数据 (可选)
    - conflict_with: 与该条目冲突的其他条目 id 列表
    """

    id: str
    category: MemoryCategory
    content: str
    confidence: float = 0.5
    last_seen: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    frequency: int = 1
    ttl_seconds: int = DEFAULT_ENTRY_TTL_SECONDS
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Optional[Dict[str, Any]] = None
    conflict_with: List[str] = field(default_factory=list)

    @property
    def is_expired(self) -> bool:
        """判断条目是否已过期."""
        now = datetime.now(timezone.utc)
        age = (now - self.last_seen).total_seconds()
        return age > self.ttl_seconds

    @property
    def age_seconds(self) -> float:
        """条目存在时间 (秒)."""
        now = datetime.now(timezone.utc)
        return (now - self.created_at).total_seconds()

    def decay(self, half_life_seconds: float = 7 * 24 * 60 * 60) -> None:
        """按半衰期衰减置信度.

        Args:
            half_life_seconds: 置信度减半的时间 (默认 7 天)
        """
        age = self.age_seconds
        if age > 0 and half_life_seconds > 0:
            self.confidence *= 0.5 ** (age / half_life_seconds)
            self.confidence = max(0.0, min(1.0, self.confidence))

    def touch(self) -> None:
        """更新最后访问时间和引用计数."""
        self.last_seen = datetime.now(timezone.utc)
        self.frequency += 1

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典."""
        return {
            "id": self.id,
            "category": self.category.value,
            "content": self.content,
            "confidence": round(self.confidence, 4),
            "last_seen": self.last_seen.isoformat(),
            "frequency": self.frequency,
            "ttl_seconds": self.ttl_seconds,
            "created_at": self.created_at.isoformat(),
            "metadata": self.metadata or {},
            "conflict_with": list(self.conflict_with),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StructuredEntry":
        """从字典反序列化."""
        try:
            category = MemoryCategory(data["category"])
        except (KeyError, ValueError):
            category = MemoryCategory.FACT

        return cls(
            id=data.get("id", ""),
            category=category,
            content=data.get("content", ""),
            confidence=float(data.get("confidence", 0.5)),
            last_seen=datetime.fromisoformat(data["last_seen"])
            if data.get("last_seen")
            else datetime.now(timezone.utc),
            frequency=int(data.get("frequency", 1)),
            ttl_seconds=int(data.get("ttl_seconds", DEFAULT_ENTRY_TTL_SECONDS)),
            created_at=datetime.fromisoformat(data["created_at"])
            if data.get("created_at")
            else datetime.now(timezone.utc),
            metadata=data.get("metadata"),
            conflict_with=data.get("conflict_with", []),
        )

    def __repr__(self) -> str:
        return (
            f"StructuredEntry(id={self.id!r}, cat={self.category.value}, "
            f"conf={self.confidence:.2f}, freq={self.frequency}, expired={self.is_expired})"
        )

# ---------------------------------------------------------------------------
# 1. StructuredMemoryStore
# ---------------------------------------------------------------------------


class StructuredMemoryStore:
    """结构化记忆存储 — 扩展 MemoryStore 的能力.

    在基础 MemoryStore 之上提供:
    - 结构化条目 (带分类、置信度、TTL、引用计数)
    - TTL 过期自动清理
    - 冲突检测 (矛盾条目标记)
    - 自动压缩 (预算满时合并相似条目)

    Args:
        storage_dir: 存储目录,JSON 文件写入此处
        char_limit: 字符预算上限
        entry_ttl: 条目默认 TTL (秒)
    """

    def __init__(
        self,
        storage_dir: str | Path,
        char_limit: int = 2200,
        entry_ttl: int = DEFAULT_ENTRY_TTL_SECONDS,
    ):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.char_limit = char_limit
        self.entry_ttl = entry_ttl

        self._entries: Dict[str, StructuredEntry] = {}
        self._lock = threading.RLock()
        self._id_counter = 0

        self._load_from_disk()

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    def _load_from_disk(self) -> None:
        """从磁盘加载结构化条目."""
        path = self.storage_dir / "structured_entries.json"
        try:
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    for entry_data in data.get("entries", []):
                        try:
                            entry = StructuredEntry.from_dict(entry_data)
                            self._entries[entry.id] = entry
                        except Exception as e:
                            logger.warning("Failed to load entry: %s", e)
                self._id_counter = data.get("id_counter", 0)
        except json.JSONDecodeError:
            logger.warning("Corrupted structured entries file, starting fresh.")
        except Exception as e:
            logger.warning("Failed to load structured entries: %s", e)

        # 加载后清理过期条目
        self.cleanup_expired()

    def _save_to_disk(self) -> None:
        """原子性写入 JSON 文件."""
        path = self.storage_dir / "structured_entries.json"
        data = {
            "id_counter": self._id_counter,
            "entries": [e.to_dict() for e in self._entries.values()],
        }
        try:
            fd, tmp_path = tempfile.mkstemp(
                dir=str(self.storage_dir),
                prefix=".structured.tmp.",
                suffix=".tmp",
            )
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, str(path))
        except Exception as e:
            logger.error("Failed to save structured entries: %s", e)
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except Exception:
                pass
            raise

    # ------------------------------------------------------------------
    # 条目管理
    # ------------------------------------------------------------------

    def _next_id(self) -> str:
        """生成唯一 ID."""
        self._id_counter += 1
        return f"se_{self._id_counter:06d}"

    def add(
        self,
        category: MemoryCategory,
        content: str,
        confidence: float = 0.5,
        ttl_seconds: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[StructuredEntry]:
        """添加结构化条目.

        Args:
            category: 条目分类
            content: 条目内容
            confidence: 初始置信度 (0.0~1.0)
            ttl_seconds: TTL 秒数,默认使用实例默认值
            metadata: 附加元数据

        Returns:
            创建的条目,若预算不足则返回 None
        """
        with self._lock:
            content = content.strip()
            if not content:
                return None

            # 检查预算
            current_chars = self._total_char_count()
            if current_chars + len(content) + len(ENTRY_DELIMITER) > self.char_limit:
                # 尝试压缩后再试
                self.auto_compact()
                current_chars = self._total_char_count()
                if current_chars + len(content) + len(ENTRY_DELIMITER) > self.char_limit:
                    logger.warning(
                        "Structured memory full: %d/%d chars after compaction",
                        current_chars, self.char_limit,
                    )
                    return None

            entry = StructuredEntry(
                id=self._next_id(),
                category=category,
                content=content,
                confidence=min(1.0, max(0.0, confidence)),
                ttl_seconds=ttl_seconds or self.entry_ttl,
                metadata=metadata,
            )
            self._entries[entry.id] = entry
            self._save_to_disk()

            # 冲突检测
            self._detect_conflicts(entry)
            return entry

    def remove(self, entry_id: str) -> bool:
        """按 ID 删除条目.

        Args:
            entry_id: 条目 ID

        Returns:
            是否成功删除
        """
        with self._lock:
            if entry_id not in self._entries:
                return False

            entry = self._entries.pop(entry_id)

            # 清理冲突引用
            for other in self._entries.values():
                if entry_id in other.conflict_with:
                    other.conflict_with.remove(entry_id)

            self._save_to_disk()
            return True

    def update_confidence(self, entry_id: str, delta: float) -> bool:
        """调整条目置信度.

        Args:
            entry_id: 条目 ID
            delta: 置信度变化量 (可为负)

        Returns:
            是否成功
        """
        with self._lock:
            entry = self._entries.get(entry_id)
            if entry is None:
                return False
            entry.confidence = min(1.0, max(0.0, entry.confidence + delta))
            entry.touch()
            self._save_to_disk()
            return True

    def get(self, entry_id: str) -> Optional[StructuredEntry]:
        """按 ID 获取条目."""
        return self._entries.get(entry_id)

    def get_by_category(self, category: MemoryCategory) -> List[StructuredEntry]:
        """按分类获取条目列表 (排除过期)."""
        with self._lock:
            return [
                e for e in self._entries.values()
                if e.category == category and not e.is_expired
            ]

    def get_all(self, include_expired: bool = False) -> List[StructuredEntry]:
        """获取所有条目."""
        with self._lock:
            if include_expired:
                return list(self._entries.values())
            return [e for e in self._entries.values() if not e.is_expired]

    # ------------------------------------------------------------------
    # TTL 过期清理
    # ------------------------------------------------------------------

    def cleanup_expired(self) -> int:
        """清理所有过期条目.

        Returns:
            删除的条目数量
        """
        with self._lock:
            expired_ids = [
                eid for eid, e in self._entries.items() if e.is_expired
            ]
            if not expired_ids:
                return 0

            for eid in expired_ids:
                del self._entries[eid]

            self._save_to_disk()
            logger.info("Cleaned up %d expired structured entries", len(expired_ids))
            return len(expired_ids)

    # ------------------------------------------------------------------
    # 冲突检测
    # ------------------------------------------------------------------

    def _detect_conflicts(self, new_entry: StructuredEntry) -> None:
        """检测新条目是否与现有条目冲突.

        冲突定义:
        - 同类条目在内容上语义矛盾 (通过关键词模式匹配)
        - 例如: "prefer concise" 与 "prefer detailed" 在 STYLE 类中冲突
        """
        if new_entry.category not in (MemoryCategory.STYLE, MemoryCategory.PREFERENCE):
            return

        for existing in self._entries.values():
            if existing.category != new_entry.category:
                continue
            if existing.id == new_entry.id:
                continue
            if existing.is_expired:
                continue

            if self._entries_conflict(new_entry, existing):
                if existing.id not in new_entry.conflict_with:
                    new_entry.conflict_with.append(existing.id)
                if new_entry.id not in existing.conflict_with:
                    existing.conflict_with.append(new_entry.id)
                logger.warning(
                    "Conflict detected: %s [%s] vs %s [%s]",
                    new_entry.id, new_entry.content[:50],
                    existing.id, existing.content[:50],
                )

    def _entries_conflict(self, a: StructuredEntry, b: StructuredEntry) -> bool:
        """判断两个条目是否语义冲突.

        使用反义关键词对检测矛盾:
        - concise/detailed, short/long, simple/complex
        - formal/casual, technical/layman
        """
        # 反义词对 — 如果两个条目的内容分别命中同一对反义词的不同侧面,则认为冲突
        antonym_pairs = [
            ("concise|brief|简洁|简练|简短", "detailed|verbose|详细|冗长|详尽"),
            ("simple|简单|朴素", "complex|complexity|复杂|深入"),
            ("formal|正式|严肃", "casual|casually|轻松|幽默"),
            ("technical|专业|技术", "layman|通俗|简单易懂"),
            ("chinese|中文|中文回复", "english|英语|英文|English"),
            ("list|列表|列举", "narrative|段落|叙述|长文"),
            ("step|步骤|分步", "overview|概述|总结"),
        ]

        a_lower = a.content.lower()
        b_lower = b.content.lower()

        for pattern_a, pattern_b in antonym_pairs:
            a_has_a = bool(re.search(pattern_a, a_lower))
            a_has_b = bool(re.search(pattern_b, a_lower))
            b_has_a = bool(re.search(pattern_a, b_lower))
            b_has_b = bool(re.search(pattern_b, b_lower))

            # a 和 b 分别命中不同侧面 → 冲突
            if (a_has_a and b_has_b and not a_has_b and not b_has_a) or \
               (a_has_b and b_has_a and not a_has_a and not b_has_b):
                return True

        return False

    def resolve_conflicts(self) -> int:
        """解决冲突: 保留置信度更高的条目,标记低置信度条目为过期.

        Returns:
            解决的冲突数量
        """
        with self._lock:
            resolved = 0
            for entry in self._entries.values():
                if entry.conflict_with:
                    for conflict_id in list(entry.conflict_with):
                        conflict = self._entries.get(conflict_id)
                        if conflict is None or conflict.is_expired:
                            continue

                        if entry.confidence > conflict.confidence:
                            # 低置信度条目过期
                            conflict.ttl_seconds = 0  # 立即过期
                            conflict.conflict_with.remove(entry.id)
                            resolved += 1
                        elif conflict.confidence > entry.confidence:
                            # 当前条目过期
                            entry.ttl_seconds = 0
                            entry.conflict_with.remove(conflict_id)
                            resolved += 1

            self._save_to_disk()
            self.cleanup_expired()
            logger.info("Resolved %d conflicts", resolved)
            return resolved

    # ------------------------------------------------------------------
    # 自动压缩
    # ------------------------------------------------------------------

    def auto_compact(self) -> int:
        """当条目数过多时,合并相似条目以节省空间.

        策略:
        1. 将同类条目按相似度分组
        2. 同一组内保留最高置信度条目,合并 content
        3. 删除低置信度冗余条目

        Returns:
            被压缩的条目数量
        """
        with self._lock:
            if len(self._entries) < AUTO_COMPACT_TRIGGER:
                return 0

            compacted = 0
            for category in MemoryCategory:
                cat_entries = [
                    e for e in self._entries.values()
                    if e.category == category and not e.is_expired
                ]
                if len(cat_entries) < 5:
                    continue

                # 按相似度分组
                groups = self._cluster_similar(cat_entries)
                for group in groups:
                    if len(group) <= 1:
                        continue
                    # 保留置信度最高的
                    group.sort(key=lambda e: e.confidence, reverse=True)
                    best = group[0]
                    for redundant in group[1:]:
                        # 合并 content
                        if redundant.content.strip() and redundant.content.strip() != best.content.strip():
                            # 将冗余内容追加到最佳条目 (截断到预算)
                            merged = best.content + " | " + redundant.content
                            if len(merged) <= 500:
                                best.content = merged
                            best.frequency += redundant.frequency
                        # 删除冗余
                        self._entries.pop(redundant.id, None)
                        compacted += 1

                    best.touch()

            if compacted > 0:
                self._save_to_disk()
                logger.info("Auto-compacted %d entries", compacted)
            return compacted

    def _cluster_similar(
        self, entries: List[StructuredEntry],
    ) -> List[List[StructuredEntry]]:
        """按内容相似度聚类条目.

        使用简单关键词重叠率作为相似度指标.
        """
        words = {
            e.id: set(re.findall(r'[\w\u4e00-\u9fff]{2,}', e.content.lower()))
            for e in entries
        }

        # 并查集
        parent: Dict[str, str] = {e.id: e.id for e in entries}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x: str, y: str) -> None:
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry

        similarity_threshold = 0.4
        for i, e1 in enumerate(entries):
            for e2 in entries[i + 1:]:
                w1, w2 = words[e1.id], words[e2.id]
                if not w1 or not w2:
                    continue
                overlap = len(w1 & w2)
                total = len(w1 | w2)
                if total > 0 and overlap / total > similarity_threshold:
                    union(e1.id, e2.id)

        groups: Dict[str, List[StructuredEntry]] = {}
        for e in entries:
            root = find(e.id)
            groups.setdefault(root, []).append(e)
        return list(groups.values())

    # ------------------------------------------------------------------
    # 统计
    # ------------------------------------------------------------------

    def _total_char_count(self) -> int:
        """计算所有条目的总字符数 (含分隔符)."""
        if not self._entries:
            return 0
        total = sum(len(e.content) for e in self._entries.values())
        total += (len(self._entries) - 1) * len(ENTRY_DELIMITER)
        return total

    def get_usage(self) -> Dict[str, Any]:
        """获取存储使用统计."""
        with self._lock:
            entries = list(self._entries.values())
            by_category: Dict[str, int] = {}
            for e in entries:
                by_category[e.category.value] = by_category.get(e.category.value, 0) + 1

            conflicts = sum(
                1 for e in entries if e.conflict_with
            )
            expired = sum(
                1 for e in entries if e.is_expired
            )

            return {
                "total_entries": len(entries),
                "total_chars": self._total_char_count(),
                "char_limit": self.char_limit,
                "by_category": by_category,
                "conflicts": conflicts,
                "expired": expired,
            }

# ---------------------------------------------------------------------------
# 2. PreferenceLearner
# ---------------------------------------------------------------------------


class PreferenceLearner:
    """偏好学习器 — 从交互中隐式/显式学习用户偏好.

    功能:
    - 显式声明: 用户直接说"请记住,我喜欢..."
    - 隐式检测: 从交互模式中推断偏好 (如反复修改回复长度)
    - 反馈信号: 从用户反馈中提炼置信度
    - 风格画像: 累积的用户风格偏好集合

    Args:
        store: StructuredMemoryStore 实例
        feedback_capture: FeedbackCapture 实例 (可选,用于获取反馈信号)
        explicit_patterns: 显式偏好声明关键词 (可选)
    """

    def __init__(
        self,
        store: StructuredMemoryStore,
        feedback_capture: Optional["FeedbackCapture"] = None,
        explicit_patterns: Optional[List[str]] = None,
    ):
        self.store = store
        self.feedback_capture = feedback_capture

        self._explicit_patterns = explicit_patterns or [
            "请记住", "记住", "我喜欢", "我偏好", "我希望", "请以后",
            "以后都", "总是", "永远", "别再用", "不要再",
            "remember this", "i prefer", "i like", "please",
            "keep", "always", "never", "stop using",
        ]

        # 隐式偏好: 记录用户对回复长度的反应
        # key = dimension, value = {signal: count}
        self._signal_counts: Dict[str, Dict[str, int]] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # 显式偏好处理
    # ------------------------------------------------------------------

    def process_explicit(self, user_message: str) -> List[StructuredEntry]:
        """处理显式偏好声明.

        检测用户消息中的偏好关键词,提取并存储为结构化条目.

        Args:
            user_message: 用户输入

        Returns:
            创建的条目列表
        """
        with self._lock:
            user_lower = user_message.lower()
            entries_created = []

            for pattern in self._explicit_patterns:
                if pattern.lower() in user_lower:
                    # 显式声明 → 高置信度
                    entry = self.store.add(
                        category=MemoryCategory.PREFERENCE,
                        content=user_message.strip(),
                        confidence=0.8,  # 显式声明初始置信度高
                        metadata={"source": "explicit"},
                    )
                    if entry is not None:
                        entries_created.append(entry)
                        logger.info("Explicit preference stored: %s", user_message[:80])
                    break  # 只处理一次

            # 如果没命中显式模式,尝试从上下文推断
            if not entries_created:
                # 检查是否包含否定词 (暗示偏好)
                negation_patterns = [
                    ("不要用", "negate"),
                    ("不要", "negate"),
                    ("别用", "negate"),
                    ("不喜欢", "negate"),
                    ("don't use", "negate"),
                    ("don't", "negate"),
                    ("no need", "negate"),
                ]
                for neg_pat, label in negation_patterns:
                    if neg_pat in user_lower:
                        entry = self.store.add(
                            category=MemoryCategory.PREFERENCE,
                            content=user_message.strip(),
                            confidence=0.6,
                            metadata={"source": "negation", "label": label},
                        )
                        if entry is not None:
                            entries_created.append(entry)
                        break

            return entries_created

    # ------------------------------------------------------------------
    # 隐式偏好检测
    # ------------------------------------------------------------------

    def detect_implicit(
        self,
        user_message: str,
        agent_reply: str,
        user_response: Optional[str] = None,
    ) -> Optional[StructuredEntry]:
        """从交互模式中隐式检测偏好.

        策略:
        1. 用户反复要求修改回复 (隐含偏好)
        2. 用户对回复长度/风格有明确反馈
        3. 用户纠正了 agent 的理解 (隐含"不是这个意思")

        Args:
            user_message: 原始用户输入
            agent_reply: agent 的回复
            user_response: 用户对 agent 回复的反馈

        Returns:
            创建的结构化条目,若无则返回 None
        """
        with self._lock:
            if user_response is None:
                return None

            # 检测长度相关反馈
            length_preference = self._detect_length_preference(user_response)
            if length_preference:
                return self._store_implicit_preference(
                    dimension="verbosity",
                    signal=length_preference,
                    context=f"Q: {user_message[:60]} / A: {agent_reply[:60]} / F: {user_response[:60]}",
                )

            # 检测风格相关反馈
            style_preference = self._detect_style_preference(user_response)
            if style_preference:
                return self._store_implicit_preference(
                    dimension="code_style",
                    signal=style_preference,
                    context=f"Q: {user_message[:60]} / A: {agent_reply[:60]} / F: {user_response[:60]}",
                )

            # 检测技术深度反馈
            depth_preference = self._detect_depth_preference(user_response)
            if depth_preference:
                return self._store_implicit_preference(
                    dimension="technical_depth",
                    signal=depth_preference,
                    context=f"Q: {user_message[:60]} / A: {agent_reply[:60]} / F: {user_response[:60]}",
                )

            return None

    def _detect_length_preference(self, feedback: str) -> Optional[str]:
        """从反馈中检测长度偏好.

        Returns:
            "shorter" | "longer" | None
        """
        fb_lower = feedback.lower()

        shorter_patterns = [
            "太长了", "太长", "太长啦", "太啰嗦", "太啰唆",
            "太冗长", "简洁点", "精简", "简短", "短一点",
            "少说", "别这么多", "别太详细",
            "too long", "too verbose", "be concise", "shorter",
            "short", "concise", "brief",
        ]
        for p in shorter_patterns:
            if p in fb_lower:
                return "shorter"

        longer_patterns = [
            "太短了", "太短", "太简短", "详细点", "详细",
            "多说点", "再详细", "长一点", "展开", "展开说明",
            "too short", "more detail", "elaborate", "more",
        ]
        for p in longer_patterns:
            if p in fb_lower:
                return "longer"

        return None

    def _detect_style_preference(self, feedback: str) -> Optional[str]:
        """从反馈中检测代码风格偏好.

        Returns:
            风格信号字符串 | None
        """
        fb_lower = feedback.lower()

        style_signals = [
            ("用类型注解", "typed"),
            ("不要用类型注解", "untyped"),
            ("加注释", "commented"),
            ("不要加注释", "uncommented"),
            ("用英文变量名", "english_vars"),
            ("用中文变量名", "chinese_vars"),
            ("用函数式", "functional"),
            ("用面向对象", "oop"),
            ("用装饰器", "decorators"),
            ("不用装饰器", "no_decorators"),
            ("add type hints", "typed"),
            ("no type hints", "untyped"),
            ("add comments", "commented"),
            ("no comments", "uncommented"),
        ]
        for signal_text, label in style_signals:
            if signal_text in fb_lower:
                return label
        return None

    def _detect_depth_preference(self, feedback: str) -> Optional[str]:
        """从反馈中检测技术深度偏好.

        Returns:
            "deeper" | "shallower" | None
        """
        fb_lower = feedback.lower()

        deeper_patterns = [
            "深入一点", "深入", "原理", "底层", "底层实现",
            "更深入", "底层原理", "原理层面", "explain why",
            "why", "explain in depth", "more technical",
        ]
        for p in deeper_patterns:
            if p in fb_lower:
                return "deeper"

        shallower_patterns = [
            "太复杂了", "简单点", "不用深入", "不需要原理",
            "说人话", "通俗一点", "太技术了",
            "too complex", "too technical", "simplify",
        ]
        for p in shallower_patterns:
            if p in fb_lower:
                return "shallower"

        return None

    def _store_implicit_preference(
        self,
        dimension: str,
        signal: str,
        context: str,
    ) -> Optional[StructuredEntry]:
        """存储隐式检测到的偏好.

        隐式偏好初始置信度低,需要多次信号累积才生效.
        """
        # 记录信号
        key = f"{dimension}:{signal}"
        if key not in self._signal_counts:
            self._signal_counts[key] = {}
        self._signal_counts[key][signal] = self._signal_counts[key].get(signal, 0) + 1

        count = self._signal_counts[key][signal]

        # 只有达到阈值才存储
        if count < FEEDBACK_SIGNAL_THRESHOLD:
            logger.debug(
                "Implicit signal %s count=%d (need %d to store)",
                key, count, FEEDBACK_SIGNAL_THRESHOLD,
            )
            return None

        confidence = CONFIDENCE_THRESHOLD_AUTO + 0.1 * min(count - 1, 5)
        confidence = min(1.0, confidence)

        entry = self.store.add(
            category=MemoryCategory.STYLE,
            content=f"[{dimension}] {signal} (detected {count}x)",
            confidence=confidence,
            metadata={
                "source": "implicit",
                "dimension": dimension,
                "signal_count": count,
                "context": context,
            },
        )
        if entry is not None:
            logger.info("Implicit preference stored: %s (conf=%.2f)", key, confidence)
        return entry

    # ------------------------------------------------------------------
    # 风格画像
    # ------------------------------------------------------------------

    def get_style_profile(self) -> Dict[str, Any]:
        """获取当前用户的风格画像.

        返回所有高置信度的风格偏好和偏好条目.

        Returns:
            风格画像字典
        """
        with self._lock:
            style_entries = self.store.get_by_category(MemoryCategory.STYLE)
            pref_entries = self.store.get_by_category(MemoryCategory.PREFERENCE)

            profile: Dict[str, Any] = {
                "style": {},
                "preferences": [],
                "confidence_map": {},
            }

            for e in style_entries:
                dim = e.metadata.get("dimension", "unknown") if e.metadata else "unknown"
                if e.confidence >= CONFIDENCE_THRESHOLD_UPDATE:
                    profile["style"][dim] = {
                        "signal": e.content,
                        "confidence": e.confidence,
                        "frequency": e.frequency,
                    }

            for e in pref_entries:
                if e.confidence >= CONFIDENCE_THRESHOLD_UPDATE:
                    profile["preferences"].append({
                        "content": e.content,
                        "confidence": e.confidence,
                    })

            profile["confidence_map"] = {
                e.id: e.confidence
                for e in style_entries + pref_entries
            }

            return profile

    def get_snapshot_text(self) -> str:
        """获取可用于系统提示的风格画像文本.

        格式化为简短的文本块,可注入到 agent 系统提示中.
        """
        profile = self.get_style_profile()
        lines = []

        if profile["style"]:
            lines.append("## User Style Preferences")
            for dim, info in profile["style"].items():
                lines.append(
                    f"- {dim}: {info['signal']} "
                    f"(confidence: {info['confidence']:.2f})"
                )

        if profile["preferences"]:
            lines.append("## User Preferences")
            for pref in profile["preferences"]:
                lines.append(f"- {pref['content']}")

        if not lines:
            return ""

        return "\n".join(lines)

# ---------------------------------------------------------------------------
# 3. ProjectContextMemory
# ---------------------------------------------------------------------------


class ProjectContextMemory:
    """项目上下文记忆 — 按 git 仓库隔离项目特定记忆.

    功能:
    - 检测项目边界 (新 git repo = 新上下文)
    - 提取技术栈、仓库结构、构建/测试命令
    - 存储项目特定偏好,与全局偏好分离
    - 独立预算管理
    - 项目切换时召回上下文

    Args:
        storage_dir: 存储目录
        project_char_limit: 每个项目的字符预算
        project_ttl: 项目记忆 TTL (秒)
    """

    def __init__(
        self,
        storage_dir: str | Path,
        project_char_limit: int = 3000,
        project_ttl: int = DEFAULT_PROJECT_TTL_SECONDS,
    ):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.project_char_limit = project_char_limit
        self.project_ttl = project_ttl

        # project_key -> StructuredMemoryStore
        self._stores: Dict[str, StructuredMemoryStore] = {}
        # project_key -> 项目元数据
        self._project_meta: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()

        # 当前活跃项目
        self._current_project_key: Optional[str] = None

        # 加载已有项目索引
        self._load_project_index()

    # ------------------------------------------------------------------
    # 项目检测
    # ------------------------------------------------------------------

    @staticmethod
    def detect_project_key(path: str | Path) -> str:
        """通过 git 仓库检测项目唯一标识.

        策略:
        1. 查找 .git 目录 → 计算 git rev-parse --git-dir
        2. 若无 git, 使用目录路径的 hash

        Args:
            path: 项目根目录或任意子目录

        Returns:
            项目唯一 key (如 "proj_abc123")
        """
        from hashlib import md5

        p = Path(path).resolve()

        # 向上查找 .git 目录
        git_dir = ProjectContextMemory._find_git_dir(p)
        if git_dir is not None:
            # 使用 git 目录路径的 hash 作为 key
            h = md5(str(git_dir).encode()).hexdigest()[:12]
            return f"proj_{h}"

        # 无 git: 使用当前目录名 hash
        h = md5(p.name.encode()).hexdigest()[:12]
        return f"proj_{h}"

    @staticmethod
    def _find_git_dir(p: Path) -> Optional[Path]:
        """向上查找最近的 .git 目录."""
        current = p
        while current != current.parent:
            if (current / ".git").exists():
                return current / ".git"
            current = current.parent
        return None

    # ------------------------------------------------------------------
    # 项目元数据提取
    # ------------------------------------------------------------------

    def extract_project_context(
        self,
        path: str | Path,
        project_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """提取项目上下文信息.

        提取内容:
        - 技术栈 (从 package.json, requirements.txt, go.mod, Cargo.toml 等)
        - 仓库结构 (目录树概览)
        - 构建/测试命令 (从 Makefile, package.json, 等)
        - 语言/框架

        Args:
            path: 项目根目录
            project_key: 项目 key (可选,自动检测)

        Returns:
            项目上下文字典
        """
        p = Path(path).resolve()
        project_key = project_key or self.detect_project_key(p)

        context: Dict[str, Any] = {
            "project_key": project_key,
            "path": str(p),
            "tech_stack": [],
            "structure": {},
            "build_commands": [],
            "test_commands": [],
            "language": "unknown",
            "framework": "unknown",
        }

        try:
            # 1. 技术栈检测
            context["tech_stack"] = self._detect_tech_stack(p)

            # 2. 仓库结构 (只取顶层目录 + 关键文件)
            context["structure"] = self._get_repo_structure(p, max_depth=2)

            # 3. 构建/测试命令
            context["build_commands"], context["test_commands"] = (
                self._extract_build_commands(p)
            )

            # 4. 语言和框架
            context["language"] = self._detect_language(p)
            context["framework"] = self._detect_framework(p)

        except Exception as e:
            logger.warning("Failed to extract project context: %s", e)

        # 存入项目元数据
        with self._lock:
            self._project_meta[project_key] = context

        # 存入项目的 structured store
        store = self._get_or_create_store(project_key)
        store.add(
            category=MemoryCategory.PROJECT,
            content=f"项目: {p.name}",
            confidence=1.0,
            metadata={"type": "project_name"},
        )
        if context["tech_stack"]:
            store.add(
                category=MemoryCategory.FACT,
                content=f"技术栈: {', '.join(context['tech_stack'])}",
                confidence=0.9,
                metadata={"type": "tech_stack"},
            )
        if context["build_commands"]:
            store.add(
                category=MemoryCategory.FACT,
                content=f"构建命令: {'; '.join(context['build_commands'])}",
                confidence=0.8,
                metadata={"type": "build_commands"},
            )
        if context["test_commands"]:
            store.add(
                category=MemoryCategory.FACT,
                content=f"测试命令: {'; '.join(context['test_commands'])}",
                confidence=0.8,
                metadata={"type": "test_commands"},
            )
        if context["language"] != "unknown":
            store.add(
                category=MemoryCategory.FACT,
                content=f"主要语言: {context['language']}",
                confidence=0.9,
                metadata={"type": "language"},
            )
        if context["framework"] != "unknown":
            store.add(
                category=MemoryCategory.FACT,
                content=f"框架: {context['framework']}",
                confidence=0.8,
                metadata={"type": "framework"},
            )

        self._current_project_key = project_key
        logger.info("Extracted project context for %s", project_key)
        return context

    @staticmethod
    def _detect_tech_stack(path: Path) -> List[str]:
        """检测技术栈."""
        stack = []

        # package.json → Node.js/TypeScript
        pkg = path / "package.json"
        if pkg.exists():
            try:
                data = json.loads(pkg.read_text())
                deps = data.get("dependencies", {})
                dev_deps = data.get("devDependencies", {})
                all_deps = list(deps.keys()) + list(dev_deps.keys())
                # 提取主要框架
                framework_indicators = {
                    "react": "React", "vue": "Vue", "angular": "Angular",
                    "next": "Next.js", "nuxt": "Nuxt", "svelte": "Svelte",
                    "express": "Express", "fastify": "Fastify",
                    "nest": "NestJS", "electron": "Electron",
                    "tailwind": "TailwindCSS",
                    "typescript": "TypeScript", "@types": "TypeScript",
                    "pytest": "Pytest (Node)",
                }
                for dep in all_deps:
                    for key, name in framework_indicators.items():
                        if dep.lower().startswith(key):
                            stack.append(name)
                            break
                if "typescript" not in [s.lower() for s in stack]:
                    stack.append("JavaScript/Node.js")
            except Exception:
                pass

        # requirements.txt → Python
        req = path / "requirements.txt"
        if req.exists():
            try:
                content = req.read_text().lower()
                stack.append("Python")
                if "django" in content:
                    stack.append("Django")
                elif "flask" in content:
                    stack.append("Flask")
                elif "fastapi" in content:
                    stack.append("FastAPI")
                elif "streamlit" in content:
                    stack.append("Streamlit")
                if "pytest" in content:
                    stack.append("Pytest")
                if "celery" in content:
                    stack.append("Celery")
            except Exception:
                pass

        # go.mod → Go
        go_mod = path / "go.mod"
        if go_mod.exists():
            stack.append("Go")
            try:
                content = go_mod.read_text()
                if "gin" in content:
                    stack.append("Gin")
                if "gorm" in content:
                    stack.append("GORM")
            except Exception:
                pass

        # Cargo.toml → Rust
        cargo = path / "Cargo.toml"
        if cargo.exists():
            stack.append("Rust")
            try:
                content = cargo.read_text()
                if "tokio" in content:
                    stack.append("Tokio")
                if "actix" in content or "axum" in content:
                    stack.append("Actix/Axum")
            except Exception:
                pass

        # pom.xml → Java
        pom = path / "pom.xml"
        if pom.exists():
            stack.append("Java")
            try:
                content = pom.read_text()
                if "spring" in content:
                    stack.append("Spring")
            except Exception:
                pass

        # pyproject.toml → Python
        pyproject = path / "pyproject.toml"
        if pyproject.exists():
            if "Python" not in stack:
                stack.append("Python")

        # CMakeLists.txt → C/C++
        cmake = path / "CMakeLists.txt"
        if cmake.exists():
            stack.append("C/C++")

        # Cargo.lock, go.sum 等确认
        if stack:
            return list(dict.fromkeys(stack))  # 去重保序

        return stack

    @staticmethod
    def _get_repo_structure(path: Path, max_depth: int = 2) -> Dict[str, Any]:
        """获取仓库顶层结构概览."""
        structure: Dict[str, Any] = {"dirs": [], "files": []}
        try:
            for item in path.iterdir():
                if item.name.startswith(".") and item.name != ".github":
                    continue
                if item.is_dir():
                    if item.name in (".git", "node_modules", "venv", ".venv", "__pycache__", "dist", "build", "target", "vendor"):
                        continue
                    structure["dirs"].append(item.name)
                    if max_depth > 1:
                        sub_items = list(item.iterdir())
                        sub_dirs = [d.name for d in sub_items if d.is_dir()]
                        if sub_dirs:
                            structure["dirs"].append(f"{item.name}/({', '.join(sub_dirs[:5])})")
                else:
                    structure["files"].append(item.name)
        except Exception:
            pass

        # 截断
        structure["dirs"] = structure["dirs"][:20]
        structure["files"] = structure["files"][:20]

        return structure

    @staticmethod
    def _extract_build_commands(path: Path) -> Tuple[List[str], List[str]]:
        """提取构建和测试命令."""
        build_cmds = []
        test_cmds = []

        # Makefile
        makefile = path / "Makefile"
        if makefile.exists():
            try:
                content = makefile.read_text()
                for line in content.split("\n"):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    # Makefile 目标行: target: deps
                    match = re.match(r'^(\w+):', stripped)
                    if match:
                        target = match.group(1)
                        if target in ("build", "compile", "install", "setup", "dev"):
                            build_cmds.append(f"make {target}")
                        elif target in ("test", "check", "lint", "verify"):
                            test_cmds.append(f"make {target}")
            except Exception:
                pass

        # package.json scripts
        pkg = path / "package.json"
        if pkg.exists():
            try:
                data = json.loads(pkg.read_text())
                scripts = data.get("scripts", {})
                for name, cmd in scripts.items():
                    if name in ("build", "compile", "dev", "start"):
                        build_cmds.append(f"npm run {name}")
                    elif name in ("test", "lint", "check"):
                        test_cmds.append(f"npm run {name}")
            except Exception:
                pass

        # Cargo.toml
        cargo = path / "Cargo.toml"
        if cargo.exists():
            build_cmds.append("cargo build")
            test_cmds.append("cargo test")

        # go.mod
        go_mod = path / "go.mod"
        if go_mod.exists():
            build_cmds.append("go build ./...")
            test_cmds.append("go test ./...")

        # pyproject.toml / setup.py
        if (path / "pyproject.toml").exists() or (path / "setup.py").exists():
            build_cmds.append("pip install -e .")

        return build_cmds, test_cmds

    @staticmethod
    def _detect_language(path: Path) -> str:
        """检测项目主要编程语言."""
        # 按文件扩展名统计
        lang_counts: Dict[str, int] = {}
        try:
            for root, dirs, files in os.walk(path):
                # 跳过隐藏目录和常见忽略目录
                dirs[:] = [d for d in dirs
                           if not d.startswith('.')
                           and d not in ("node_modules", "__pycache__", "venv", ".venv",
                                        "dist", "build", "target", "vendor")]
                for f in files:
                    ext = Path(f).suffix.lower()
                    if ext:
                        lang_counts[ext] = lang_counts.get(ext, 0) + 1
        except Exception:
            pass

        if not lang_counts:
            return "unknown"

        # 按文件数排序取第一
        most_common_ext = max(lang_counts, key=lang_counts.get)
        ext_to_lang = {
            ".py": "Python", ".js": "JavaScript", ".ts": "TypeScript",
            ".go": "Go", ".rs": "Rust", ".java": "Java", ".kt": "Kotlin",
            ".cpp": "C++", ".c": "C", ".rb": "Ruby", ".php": "PHP",
            ".swift": "Swift", ".cs": "C#", ".rs": "Rust",
        }
        return ext_to_lang.get(most_common_ext, "unknown")

    @staticmethod
    def _detect_framework(path: Path) -> str:
        """检测项目框架."""
        # 通过关键文件检测
        framework_files = {
            "requirements.txt": "Python", "setup.py": "Python",
            "go.mod": "Go", "Cargo.toml": "Rust",
            "package.json": "Node.js",
            "pom.xml": "Java", "build.gradle": "Java/Kotlin",
            "Gemfile": "Ruby", "composer.json": "PHP",
            "Podfile": "Swift/Objective-C",
        }
        for filename, framework in framework_files.items():
            if (path / filename).exists():
                return framework
        return "unknown"

    # ------------------------------------------------------------------
    # 项目切换
    # ------------------------------------------------------------------

    def _get_or_create_store(self, project_key: str) -> StructuredMemoryStore:
        """获取或创建项目专用的 StructuredMemoryStore."""
        with self._lock:
            if project_key not in self._stores:
                store_dir = self.storage_dir / project_key
                store = StructuredMemoryStore(
                    storage_dir=store_dir,
                    char_limit=self.project_char_limit,
                    entry_ttl=self.project_ttl,
                )
                self._stores[project_key] = store
            return self._stores[project_key]

    def switch_project(self, project_key: str) -> Dict[str, Any]:
        """切换到指定项目上下文.

        Args:
            project_key: 项目 key

        Returns:
            项目上下文摘要
        """
        with self._lock:
            self._current_project_key = project_key
            store = self._get_or_create_store(project_key)

            meta = self._project_meta.get(project_key, {})
            return {
                "project_key": project_key,
                "meta": meta,
                "usage": store.get_usage(),
                "snapshot": store.get_all(),
            }

    def recall_project_context(self, project_key: str) -> str:
        """召回项目上下文,返回可用于注入系统提示的文本.

        Args:
            project_key: 项目 key

        Returns:
            项目上下文文本
        """
        with self._lock:
            store = self._get_or_create_store(project_key)
            entries = store.get_all()

            lines = []
            lines.append(f"## Project Context: {project_key}")

            # 按分类组织
            by_cat: Dict[str, List[str]] = {}
            for e in entries:
                cat = e.category.value
                if e.confidence >= 0.5:
                    by_cat.setdefault(cat, []).append(e.content)

            for cat, contents in by_cat.items():
                lines.append(f"\n### {cat}")
                for c in contents[:10]:  # 每个分类最多 10 条
                    lines.append(f"- {c}")

            return "\n".join(lines)

    def get_active_project(self) -> Optional[str]:
        """获取当前活跃项目 key."""
        return self._current_project_key

    def list_projects(self) -> List[Dict[str, Any]]:
        """列出所有已知项目."""
        with self._lock:
            projects = []
            for key in self._stores:
                store = self._stores[key]
                projects.append({
                    "project_key": key,
                    "usage": store.get_usage(),
                    "meta": self._project_meta.get(key, {}),
                    "is_active": key == self._current_project_key,
                })
            return projects

    def add_project_preference(
        self,
        project_key: str,
        content: str,
        confidence: float = 0.7,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[StructuredEntry]:
        """为特定项目添加偏好条目.

        Args:
            project_key: 项目 key
            content: 偏好内容
            confidence: 置信度
            metadata: 附加元数据

        Returns:
            创建的条目
        """
        store = self._get_or_create_store(project_key)
        return store.add(
            category=MemoryCategory.PREFERENCE,
            content=content,
            confidence=confidence,
            metadata=metadata or {"scope": "project", "project": project_key},
        )

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    def _load_project_index(self) -> None:
        """加载项目索引."""
        index_path = self.storage_dir / "projects_index.json"
        try:
            if index_path.exists():
                data = json.loads(index_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    for key in data.get("projects", []):
                        self._get_or_create_store(key)
                        if key in data.get("meta", {}):
                            self._project_meta[key] = data["meta"][key]
        except Exception as e:
            logger.warning("Failed to load project index: %s", e)

    def save_project_index(self) -> None:
        """保存项目索引."""
        index_path = self.storage_dir / "projects_index.json"
        with self._lock:
            data = {
                "projects": list(self._stores.keys()),
                "meta": self._project_meta,
            }
            try:
                fd, tmp_path = tempfile.mkstemp(
                    dir=str(self.storage_dir),
                    prefix=".projects.tmp.",
                    suffix=".tmp",
                )
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                os.replace(tmp_path, str(index_path))
            except Exception as e:
                logger.error("Failed to save project index: %s", e)
                try:
                    Path(tmp_path).unlink(missing_ok=True)
                except Exception:
                    pass
                raise

# ---------------------------------------------------------------------------
# 4. FeedbackCapture
# ---------------------------------------------------------------------------


class FeedbackCapture:
    """反馈捕获 — 从用户消息中分析反馈信号并更新风格画像.

    功能:
    - 分析用户消息的情感倾向 (正面/负面/纠正)
    - 映射反馈到行为维度 (详细程度、技术深度、代码风格等)
    - 累积相似信号,达到阈值后更新偏好
    - 保存反馈历史用于趋势分析

    Args:
        learner: PreferenceLearner 实例 (可选,用于联动更新偏好)
        store: StructuredMemoryStore 实例 (可选,用于独立存储)
    """

    def __init__(
        self,
        learner: Optional[PreferenceLearner] = None,
        store: Optional[StructuredMemoryStore] = None,
    ):
        self.learner = learner
        self.store = store

        # 反馈历史
        self._feedback_history: List[Dict[str, Any]] = []
        self._lock = threading.RLock()

        # 反馈信号计数器
        # key = dimension:signal, value = count
        self._signal_counts: Dict[str, int] = {}

        # 正面/负面/纠正关键词
        self._positive_signals = [
            "好", "很好", "不错", "棒", "优秀", "完美", "对了", "正确",
            "就是这样", "没错", "正解", "赞", "牛", "厉害",
            "good", "great", "nice", "perfect", "correct", "right",
            "excellent", "thanks", "thank you", "good job",
        ]

        self._negative_signals = [
            "不好", "太差", "太烂", "不行", "不对", "错了", "错误",
            "不对啊", "不对的", "不是", "不对不对",
            "bad", "wrong", "incorrect", "nope", "nah",
            "not what i want", "not correct",
        ]

        self._correction_signals = [
            "不是这个意思", "不是这个", "不是", "不对不对",
            "我想要的", "我应该", "应该用", "应该是",
            "i meant", "what i meant", "should be", "should use",
            "不对应该是", "不对应该是",
        ]

        self._dimension_patterns: Dict[BehaviorDimension, Dict[str, str]] = {
            BehaviorDimension.VERBOSITY: {
                "shorter": (
                    r"太(长|啰嗦|冗长|详细)|简洁|精简|简短|短一|少(说|点)|"
                    r"too (long|verbose)|concise|short|brief"
                ),
                "longer": (
                    r"太(短|简)|详细|多说|再(详细|展开)|长一|展开|elaborate|more detail"
                ),
            },
            BehaviorDimension.TECHNICAL_DEPTH: {
                "deeper": (
                    r"深入|原理|底层|更深入|explain why|in depth|more technical"
                ),
                "shallower": (
                    r"太(复杂|技术)|简单点|不用深入|说人话|simplify|too complex"
                ),
            },
            BehaviorDimension.CODE_STYLE: {
                "typed": r"类型注解|type hint|typed",
                "untyped": r"不要类型注解|no type hint|untyped",
                "commented": r"加(注释|说明)|add comment|add docstring",
                "uncommented": r"不加注释|no comment|no docstring",
            },
            BehaviorDimension.TONE: {
                "formal": r"正式|严肃|professional|formal",
                "casual": r"轻松|随意|casual|friendly",
            },
            BehaviorDimension.FORMAT: {
                "list": r"列表|列举|bullet|list",
                "narrative": r"段落|叙述|paragraph|narrative",
            },
        }

    # ------------------------------------------------------------------
    # 反馈分析
    # ------------------------------------------------------------------

    def analyze(self, user_message: str) -> Dict[str, Any]:
        """分析用户消息中的反馈信号.

        返回结果:
        {
            "type": FeedbackType,          # 反馈类型
            "dimension": BehaviorDimension | None,  # 涉及的行为维度
            "signal": str | None,          # 具体信号 ("shorter", "deeper", etc.)
            "confidence": float,           # 分析置信度
            "raw_patterns": List[str],     # 命中的关键词模式
        }

        Args:
            user_message: 用户输入消息

        Returns:
            分析结果字典
        """
        with self._lock:
            msg_lower = user_message.lower()
            result: Dict[str, Any] = {
                "type": FeedbackType.NEUTRAL.value,
                "dimension": None,
                "signal": None,
                "confidence": 0.0,
                "raw_patterns": [],
            }

            # 1. 检测情感倾向
            positive_hits = [p for p in self._positive_signals if p in msg_lower]
            negative_hits = [p for p in self._negative_signals if p in msg_lower]
            correction_hits = [p for p in self._correction_signals if p in msg_lower]

            if correction_hits:
                result["type"] = FeedbackType.CORRECTION.value
                result["confidence"] = min(1.0, 0.6 + 0.1 * len(correction_hits))
                result["raw_patterns"].extend(correction_hits)
            elif negative_hits:
                result["type"] = FeedbackType.CRITIQUE.value
                result["confidence"] = min(1.0, 0.5 + 0.1 * len(negative_hits))
                result["raw_patterns"].extend(negative_hits)
            elif positive_hits:
                result["type"] = FeedbackType.PRAISE.value
                result["confidence"] = min(1.0, 0.5 + 0.1 * len(positive_hits))
                result["raw_patterns"].extend(positive_hits)

            # 2. 检测行为维度信号
            for dimension, patterns in self._dimension_patterns.items():
                for signal, regex in patterns.items():
                    try:
                        if re.search(regex, msg_lower):
                            result["dimension"] = dimension
                            result["signal"] = signal
                            result["confidence"] = max(
                                result["confidence"],
                                min(1.0, 0.7),
                            )
                            result["raw_patterns"].append(f"{dimension.value}:{signal}")
                    except re.error:
                        logger.warning("Invalid regex in dimension patterns: %s", regex)

            return result

    # ------------------------------------------------------------------
    # 反馈记录与累积
    # ------------------------------------------------------------------

    def record(
        self,
        user_message: str,
        agent_reply: Optional[str] = None,
        analysis: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """记录一条反馈.

        如果尚未提供 analysis,则自动分析用户消息.

        Args:
            user_message: 用户输入
            agent_reply: agent 回复 (可选,用于上下文)
            analysis: 预分析的反馈结果 (可选)

        Returns:
            反馈记录
        """
        with self._lock:
            if analysis is None:
                analysis = self.analyze(user_message)

            record = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "user_message": user_message[:500],
                "agent_reply": agent_reply[:500] if agent_reply else None,
                "analysis": analysis,
            }

            self._feedback_history.append(record)

            # 累积信号计数
            if analysis.get("dimension") and analysis.get("signal"):
                key = f"{analysis['dimension'].value}:{analysis['signal']}"
                self._signal_counts[key] = self._signal_counts.get(key, 0) + 1

            # 检查是否达到阈值,触发偏好更新
            if self._should_update(analysis):
                self._apply_feedback(analysis, user_message, agent_reply)

            return record

    def _should_update(self, analysis: Dict[str, Any]) -> bool:
        """判断是否应该更新偏好 (信号达到阈值)."""
        if not analysis.get("dimension") or not analysis.get("signal"):
            return False

        key = f"{analysis['dimension'].value}:{analysis['signal']}"
        count = self._signal_counts.get(key, 0)
        return count >= FEEDBACK_SIGNAL_THRESHOLD

    def _apply_feedback(
        self,
        analysis: Dict[str, Any],
        user_message: str,
        agent_reply: Optional[str] = None,
    ) -> None:
        """将反馈信号应用到偏好学习中.

        当信号达到阈值时,通过 PreferenceLearner 或 StructuredMemoryStore
        写入结构化偏好.
        """
        dimension = analysis.get("dimension")
        signal = analysis.get("signal")
        if not dimension or not signal:
            return

        key = f"{dimension.value}:{signal}"
        count = self._signal_counts.get(key, 0)
        confidence = CONFIDENCE_THRESHOLD_AUTO + 0.1 * min(count - 1, 5)
        confidence = min(1.0, confidence)

        context = f"Feedback: {user_message[:100]}"
        if agent_reply:
            context += f" / Reply: {agent_reply[:100]}"

        content = f"[{dimension.value}] {signal} (feedback: {count}x)"

        # 优先使用 PreferenceLearner
        if self.learner is not None:
            entry = self.learner.store.add(
                category=MemoryCategory.STYLE,
                content=content,
                confidence=confidence,
                metadata={
                    "source": "feedback",
                    "dimension": dimension.value,
                    "signal_count": count,
                    "feedback_type": analysis.get("type", "unknown"),
                    "context": context,
                },
            )
            if entry is not None:
                logger.info(
                    "Feedback-driven style update: %s (conf=%.2f, count=%d)",
                    key, confidence, count,
                )
        # 退回到直接写入 StructuredMemoryStore
        elif self.store is not None:
            entry = self.store.add(
                category=MemoryCategory.STYLE,
                content=content,
                confidence=confidence,
                metadata={
                    "source": "feedback_direct",
                    "dimension": dimension.value,
                    "signal_count": count,
                    "feedback_type": analysis.get("type", "unknown"),
                    "context": context,
                },
            )
            if entry is not None:
                logger.info(
                    "Direct feedback update: %s (conf=%.2f)", key, confidence,
                )
        else:
            logger.warning("No learner or store configured for feedback application")

    # ------------------------------------------------------------------
    # 反馈历史查询
    # ------------------------------------------------------------------

    def get_recent_feedback(
        self,
        limit: int = 20,
        feedback_type: Optional[FeedbackType] = None,
        dimension: Optional[BehaviorDimension] = None,
    ) -> List[Dict[str, Any]]:
        """获取最近反馈记录.

        Args:
            limit: 返回记录数
            feedback_type: 过滤反馈类型
            dimension: 过滤行为维度

        Returns:
            反馈记录列表
        """
        with self._lock:
            records = list(self._feedback_history)

            if feedback_type is not None:
                records = [
                    r for r in records
                    if r.get("analysis", {}).get("type") == feedback_type.value
                ]

            if dimension is not None:
                records = [
                    r for r in records
                    if r.get("analysis", {}).get("dimension") == dimension
                ]

            return records[-limit:]

    def get_feedback_summary(self) -> Dict[str, Any]:
        """获取反馈汇总统计.

        Returns:
            反馈汇总字典
        """
        with self._lock:
            by_type: Dict[str, int] = {}
            by_dimension: Dict[str, int] = {}

            for record in self._feedback_history:
                analysis = record.get("analysis", {})
                ft = analysis.get("type", "neutral")
                by_type[ft] = by_type.get(ft, 0) + 1

                dim = analysis.get("dimension")
                if dim:
                    by_dimension[dim.value] = by_dimension.get(dim.value, 0) + 1

            return {
                "total_feedbacks": len(self._feedback_history),
                "by_type": by_type,
                "by_dimension": by_dimension,
                "signal_counts": dict(self._signal_counts),
            }

    def get_trend(
        self,
        dimension: BehaviorDimension,
        window_seconds: int = 24 * 60 * 60,
    ) -> Optional[str]:
        """分析某个行为维度的趋势.

        比较最近时间窗口内的正向/负向信号比例,判断用户偏好的趋势方向.

        Args:
            dimension: 行为维度
            window_seconds: 分析时间窗口 (秒)

        Returns:
            "increasing" | "decreasing" | "stable" | None
        """
        with self._lock:
            now = datetime.now(timezone.utc)
            cutoff = now.timestamp() - window_seconds

            # 获取该维度最近时间窗口内的反馈
            recent = []
            for record in self._feedback_history:
                ts = record.get("timestamp", "")
                try:
                    record_time = datetime.fromisoformat(ts).timestamp()
                except Exception:
                    continue

                if record_time < cutoff:
                    continue

                analysis = record.get("analysis", {})
                if analysis.get("dimension") == dimension:
                    recent.append(analysis)

            if not recent:
                return None

            # 统计信号
            signals = [a.get("signal") for a in recent if a.get("signal")]
            if not signals:
                return None

            # 简单二分法: 第一半 vs 第二半
            mid = len(signals) // 2
            if mid == 0:
                return "stable"

            first_half = signals[:mid]
            second_half = signals[mid:]

            # 判断主导信号是否变化
            def dominant(sigs: List[str]) -> str:
                from collections import Counter
                c = Counter(sigs)
                return c.most_common(1)[0][0] if c else ""

            d1 = dominant(first_half)
            d2 = dominant(second_half)

            if d1 == d2:
                return "stable"

            # 信号变化 → 判断方向
            # 如果第二半的信号强度更大,则是 increasing
            c2 = Counter(second_half)
            c1 = Counter(first_half)
            if c2.get(d2, 0) > c1.get(d1, 0):
                return "increasing"
            else:
                return "decreasing"

# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def create_evolved_memory(
    storage_dir: str | Path,
    memory_char_limit: int = 2200,
    project_char_limit: int = 3000,
    entry_ttl: int = DEFAULT_ENTRY_TTL_SECONDS,
) -> Dict[str, Any]:
    """便捷工厂函数: 创建完整的进化记忆系统.

    一次调用创建所有组件并建立关联:
    - StructuredMemoryStore: 结构化记忆存储
    - PreferenceLearner: 偏好学习器
    - ProjectContextMemory: 项目上下文记忆
    - FeedbackCapture: 反馈捕获

    Args:
        storage_dir: 根存储目录
        memory_char_limit: 全局记忆字符上限
        project_char_limit: 每个项目的字符上限
        entry_ttl: 条目默认 TTL (秒)

    Returns:
        包含所有组件的字典:
        {
            "store": StructuredMemoryStore,
            "learner": PreferenceLearner,
            "project_memory": ProjectContextMemory,
            "feedback": FeedbackCapture,
        }
    """
    sd = Path(storage_dir)

    store = StructuredMemoryStore(
        storage_dir=sd / "structured",
        char_limit=memory_char_limit,
        entry_ttl=entry_ttl,
    )

    learner = PreferenceLearner(store=store)

    project_memory = ProjectContextMemory(
        storage_dir=sd / "projects",
        project_char_limit=project_char_limit,
    )

    feedback = FeedbackCapture(learner=learner, store=store)

    # 让 learner 也能获取反馈
    learner.feedback_capture = feedback

    return {
        "store": store,
        "learner": learner,
        "project_memory": project_memory,
        "feedback": feedback,
    }
