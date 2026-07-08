"""Proactive Engine — 主动交互引擎。

让 Elution 从"被动回答"升级为"主动伙伴"：
  - 在合适的时机主动发起对话
  - 根据环境变化、进化状态、空闲时间给出反馈
  - 提供可操作的选项，让用户选择
  - 非侵入式风格，用户忽略也不会一直重复

集成到 REPL 循环，在显示 >>> 提示前检查是否有值得说的内容。
"""

from __future__ import annotations

import logging
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ============================================================================
# 触发事件类型
# ============================================================================

@dataclass
class ProactiveEvent:
    """一次主动交互事件。

    Attributes:
        priority: 优先级 (0.0-1.0)，决定是否打断
        message: 自然语言消息
        options: 可选的用户操作选项
        category: 事件类别
        source: 触发来源
        ttl: 有效时长（秒），超期后不再显示
    """
    priority: float
    message: str
    options: List[str] = field(default_factory=list)
    option_commands: dict = field(default_factory=dict)
    category: str = "general"
    source: str = "system"
    ttl: float = 300.0  # 默认 5 分钟
    created_at: float = field(default_factory=time.time)

    @property
    def is_expired(self) -> bool:
        return time.time() - self.created_at > self.ttl


# ============================================================================
# 主动引擎
# ============================================================================

class ProactiveEngine:
    """主动交互引擎。

    在 REPL 循环的每一轮中调用 check() 来检查是否有值得说的事情。
    使用多层触发器 + 冷却机制避免频繁打扰用户。

    使用方式（在 REPL 循环中）:
        engine = ProactiveEngine(elution_root="/path", evolution_engine=evo)
        event = engine.check()
        if event:
            print(event.message)
            for i, opt in enumerate(event.options, 1):
                print(f"  [{i}] {opt}")

    静默模式:
        engine.set_silent(True)   # 暂时不主动说话
        engine.set_silent(False)  # 重新唤醒
    """

    # 类级引用，供 REPL 命令访问当前活跃实例
    _current_instance: Optional['ProactiveEngine'] = None

    def __init__(
        self,
        elution_root: str = "",
        evolution_engine: Optional[Any] = None,
        cooldown: float = 30.0,
        min_idle_time: float = 10.0,
        min_conversations_between: int = 2,
    ):
        self.elution_root = Path(elution_root).resolve() if elution_root else Path.cwd()
        self.evolution_engine = evolution_engine

        # 冷却控制
        self.cooldown = cooldown                # 两次主动触发之间的最短间隔（秒）
        self.min_idle_time = min_idle_time      # 用户空闲多久后才考虑主动说话
        self.min_conversations_between = min_conversations_between

        self._last_event_time = 0.0
        self._last_user_input_time = time.time()
        self._conversation_count = 0
        self._shown_events: set = set()  # 已展示过的事件指纹

        # 最后一个展示的事件（供序号选择使用）
        self._last_event: Optional[ProactiveEvent] = None

        # LLM 回复中的选项计数（如 "[1] 做A\n[2] 做B"）
        self._llm_option_count: int = 0

        # 静默模式 — 用户要求的安静时段，此模式下 check() 返回 None
        self._silent = False

        # 注册当前实例到类级引用（供 REPL 命令访问）
        ProactiveEngine._current_instance = self

        # 注册触发器（按优先级排序）
        self._triggers: List[Tuple[str, float, callable]] = [
            ("evolution_completed", 0.9, self._check_evolution_completed),
            ("evolution_health_change", 0.8, self._check_evolution_health),
            ("insight_pending", 0.7, self._check_pending_insights),
            ("git_changes", 0.5, self._check_git_changes),
            ("environment_note", 0.3, self._check_environment),
            ("idle_suggestion", 0.2, self._check_idle),
        ]

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------

    def check(self) -> Optional[ProactiveEvent]:
        """检查是否有值得主动发起的话题。
        
        在 REPL 循环的每次迭代中调用（显示 >>> 提示前）。

        Returns:
            有值得说的事则返回 ProactiveEvent，否则返回 None
        """
        now = time.time()

        # 静默模式：不做任何检查
        if self._silent:
            return None

        # 冷却检查
        if now - self._last_event_time < self.cooldown:
            return None

        # 对话频率检查：不要每轮都说
        if self._conversation_count % (self.min_conversations_between + 1) != 0:
            self._conversation_count += 1
            return None

        self._conversation_count += 1

        # 按优先级遍历所有触发器
        best_event: Optional[ProactiveEvent] = None
        for name, priority, trigger_fn in self._triggers:
            try:
                event = trigger_fn(now)
                if event and event.priority > (best_event.priority if best_event else 0):
                    best_event = event
            except Exception as e:
                logger.debug("Proactive trigger '%s' failed: %s", name, e)

        if best_event:
            # 去重：相同消息不重复展示
            fingerprint = best_event.message[:60]
            if fingerprint in self._shown_events:
                return None
            self._shown_events.add(fingerprint)
            self._last_event_time = now
            self._last_event = best_event  # 记住当前事件供序号选择使用
            return best_event

        return None

    def on_user_input(self) -> None:
        """记录用户输入时间，用于计算空闲时长。"""
        self._last_user_input_time = time.time()

    # ------------------------------------------------------------------
    # 序号选择处理
    # ------------------------------------------------------------------

    def handle_selection(self, number: int) -> Optional[str]:
        """处理用户输入的序号选择。

        例如用户在看到:
          [1] 查看具体变更
          [2] 提交代码
        后输入 1，此方法返回对应的可执行命令字符串。

        优先级:
          1. ProactiveEngine 系统事件的 option_commands 映射
          2. LLM 回复中的选项 → 返回数字本身（交给 LLM 理解）

        Args:
            number: 用户输入的序号 (1-based)

        Returns:
            命令字符串 / 数字字符串 / None(无效)
        """
        # 1. 优先匹配 ProactiveEngine 系统事件的命令映射
        if self._last_event is not None and number in self._last_event.option_commands:
            return self._last_event.option_commands.get(number)

        # 2. 匹配 LLM 回复中的选项 → 把数字传回给 LLM
        if self._llm_option_count > 0 and 1 <= number <= self._llm_option_count:
            return str(number)

        return None

    def register_llm_options(self, response_text: str) -> int:
        """从 LLM 回复中解析选项并注册。

        扫描形如 "[1] ..." "[2] ..." 的序号列表。
        注册后用户输入对应数字会被识别为 LLM 选项选择。

        Args:
            response_text: LLM 的回复文本

        Returns:
            找到的选项数量
        """
        import re
        # 匹配行首或行中的 [N] 模式
        matches = re.findall(r'\[([0-9]+)\]\s+', response_text)
        max_num = 0
        for m in matches:
            try:
                n = int(m)
                if n > max_num:
                    max_num = n
            except ValueError:
                continue
        # 避免误抓——至少要有 [1] 才注册
        if max_num >= 1:
            self._llm_option_count = max_num
        else:
            self._llm_option_count = 0
        return self._llm_option_count

    # ------------------------------------------------------------------
    # 静默模式控制
    # ------------------------------------------------------------------

    def set_silent(self, silent: bool) -> None:
        """设置静默模式。

        Args:
            silent: True=静默，不再主动发言；False=唤醒，恢复正常主动交互
        """
        self._silent = silent
        self._shown_events.clear()  # 唤醒后重置已展示列表，让新事件可以出现
        if not silent:
            # 唤醒时重置对话计数，让下一个 check() 立即生效
            self._conversation_count = 0
        logger.info("ProactiveEngine %s", "silenced" if silent else "awakened")

    def is_silent(self) -> bool:
        """检查是否处于静默模式。"""
        return self._silent

    # ------------------------------------------------------------------
    # 触发器实现
    # ------------------------------------------------------------------

    def _check_idle(self, now: float) -> Optional[ProactiveEvent]:
        """空闲状态触发器：用户很久没说话时给个自然提示。"""
        idle_seconds = now - self._last_user_input_time
        if idle_seconds < self.min_idle_time:
            return None

        messages = [
            "我还在呢，有什么需要帮忙的随时叫我 😊",
            "默默等着你中... 有新想法了叫我",
            "还在线，不着急慢慢想",
        ]
        return ProactiveEvent(
            priority=0.2,
            message=random.choice(messages),
            options=["随便聊聊", "继续工作", "算了"],
            option_commands={1: "/chat", 2: "", 3: ""},
            category="idle",
            source="idle",
        )

    def _check_evolution_completed(self, now: float) -> Optional[ProactiveEvent]:
        """进化完成触发器：后台进化有结果时主动汇报。"""
        if not self.evolution_engine:
            return None

        try:
            gen = self.evolution_engine.generation
            log_len = len(self.evolution_engine.evolution_log)
            health = self.evolution_engine.assess_evolution_health()

            if log_len == 0:
                return None

            score = health.get("score", 1.0)
            health_label = health.get("health", "healthy")

            if health_label == "critical":
                return ProactiveEvent(
                    priority=0.95,
                    message=f"⚠️ 进化健康度降至 {score:.2f}，建议检查一下状况",
                    options=["查看进化状态", "运行健康检查", "回滚最近修改"],
                    option_commands={1: "/status", 2: "/fitness", 3: "/rollback"},
                    category="evolution_alert",
                    source="evolution_engine",
                )

            if gen > 0 and self._last_event_time == 0:
                return ProactiveEvent(
                    priority=0.7,
                    message=f"🧬 已完成 {gen} 代进化（{log_len} 次变更），一切正常",
                    options=["查看进化详情", "运行适应度测试", "继续放心用"],
                    option_commands={1: "/status", 2: "/fitness", 3: ""},
                    category="evolution",
                    source="evolution_engine",
                )

            # 每 10 代汇报一次
            if gen > 0 and gen % 10 == 0:
                return ProactiveEvent(
                    priority=0.6,
                    message=f"🧬 进化里程碑：已完成 {gen} 代进化，健康度 {score:.2f}",
                    options=["查看进化趋势", "运行全量基准"],
                    option_commands={1: "/status", 2: "/bench"},
                    category="evolution",
                    source="evolution_engine",
                )

        except Exception as e:
            logger.debug("Evolution check failed: %s", e)

        return None

    def _check_evolution_health(self, now: float) -> Optional[ProactiveEvent]:
        """健康度变化触发器。"""
        if not self.evolution_engine:
            return None
        try:
            health = self.evolution_engine.assess_evolution_health()
            score = health.get("score", 1.0)
            if score < 0.4:
                return ProactiveEvent(
                    priority=0.9,
                    message=f"🩺 进化健康度偏低（{score:.2f}），建议关注",
                    options=["查看详细报告", "运行诊断", "回滚"],
                    option_commands={1: "/fitness", 2: "/status", 3: "/rollback"},
                    category="health",
                    source="evolution_engine",
                )
        except Exception:
            pass
        return None

    def _check_pending_insights(self, now: float) -> Optional[ProactiveEvent]:
        """洞察队列触发器：有积压的进化成果时提醒。"""
        try:
            from .insight_queue import InsightQueue
            queue = InsightQueue()
            insights = queue.peek_all()
            if insights:
                n = len(insights)
                top = insights[0]
                msg = f"💡 有 {n} 条进化洞察待查看：{top.message[:80]}"
                return ProactiveEvent(
                    priority=0.7,
                    message=msg,
                    options=["查看全部洞察", "暂时忽略", "停止后台进化"],
                    option_commands={1: "/bgstatus", 2: "", 3: "/bgstop"},
                    category="insight",
                    source="insight_queue",
                )
        except Exception:
            pass
        return None

    def _check_git_changes(self, now: float) -> Optional[ProactiveEvent]:
        """Git 变更触发器：项目文件有未提交变更时提醒。"""
        try:
            result = self._run_git_status()
            if result is None:
                return None
            changed, staged = result
            total = changed + staged
            if total > 0:
                msg_parts = []
                if staged:
                    msg_parts.append(f"{staged} 个已暂存")
                if changed:
                    msg_parts.append(f"{changed} 个未提交")
                return ProactiveEvent(
                    priority=0.5,
                    message=f"📝 检测到项目有变动（{'，'.join(msg_parts)}）",
                    options=["查看具体变更", "提交代码", "忽略"],
                    option_commands={1: "/shell git status", 2: "/shell git add . && git commit -m 'auto'", 3: ""},
                    category="git",
                    source="git",
                )
        except Exception as e:
            logger.debug("Git check failed: %s", e)
        return None

    def _check_environment(self, now: float) -> Optional[ProactiveEvent]:
        """环境状态触发器：资源或状态变化时提醒。"""
        # 检查磁盘空间
        try:
            stat = os.statvfs(str(self.elution_root))
            free_gb = (stat.f_frsize * stat.f_bavail) / (1024 ** 3)
            if free_gb < 1.0:
                return ProactiveEvent(
                    priority=0.85,
                    message=f"💾 磁盘空间不足（剩余 {free_gb:.1f}GB），建议清理",
                    options=["查看磁盘详情", "清理缓存", "忽略"],
                    option_commands={1: "/shell df -h", 2: "/shell rm -rf ~/.cache", 3: ""},
                    category="environment",
                    source="system",
                )
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # 辅助方法
    # ------------------------------------------------------------------

    def _run_git_status(self) -> Optional[Tuple[int, int]]:
        """运行 git status 获取变更数量。"""
        import subprocess
        git_dir = self.elution_root / ".git"
        if not git_dir.exists():
            return None
        try:
            result = subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True, text=True, timeout=10,
                cwd=str(self.elution_root),
            )
            if result.returncode != 0:
                return None
            lines = [l for l in result.stdout.split("\n") if l.strip()]
            staged = sum(1 for l in lines if l.startswith("M") or l.startswith("A") or l.startswith("D"))
            changed = sum(1 for l in lines if l.startswith(" M") or l.startswith("??"))
            return changed, staged
        except Exception:
            return None

    def format_event(self, event: ProactiveEvent, ansi_color: Optional[Any] = None) -> str:
        """将主动事件格式化为用户可见的消息 + 选项。"""
        lines = []

        # 消息
        if ansi_color:
            lines.append(ansi_color.dim(event.message))
        else:
            lines.append(f"  {event.message}")

        # 选项（如果有）
        if event.options:
            if ansi_color:
                lines.append(ansi_color.dim("  ──"))
                for i, opt in enumerate(event.options, 1):
                    lines.append(ansi_color.dim(f"  [{i}] {opt}"))
                lines.append(ansi_color.dim("  （直接输入序号选择，或继续输入你的内容）"))
            else:
                lines.append("  ──")
                for i, opt in enumerate(event.options, 1):
                    lines.append(f"  [{i}] {opt}")
                lines.append("  （直接输入序号选择，或继续输入你的内容）")

        return "\n".join(lines)
