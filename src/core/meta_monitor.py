"""Elution 元监控器 — 不可修改的进化安全层。

设计哲学：
  进化引擎可以修改 Elution 的任何部分——这是它的核心能力。
  但**元监控器不能被修改**。它是唯一的安全底线。

职责:
  1. 进化频率控制 — 限制单位时间内的进化操作次数
  2. 文件振荡检测 — 检测同一文件被反复修改（来回摇摆）
  3. 健康趋势追踪 — 追踪近期进化成功率，异常时阻断
  4. 操作预验证 — 在 self_modify 写入前检查语法+危险模式
  5. 提供 should_allow() 门控方法，供 EvolutionEngine 调用

安全:
  - 此模块必须永远在 SAFETY_NET_MODULES 中
  - 此模块不依赖任何进化相关模块（0 反向依赖）
  - 所有状态变更通过锁保护，线程安全

使用方式:
    monitor = MetaMonitor(elution_root="/path/to/elution")
    allowed, reason = monitor.should_allow("self_modify", target_file="src/core/agent_loop.py")
    if not allowed:
        logger.warning("Evolution blocked: %s", reason)
        return
    # 执行进化...
    monitor.record_evolution(success=True, event_type="self_modify")
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ============================================================================
# 常量
# ============================================================================

# 默认时间窗口（秒）— 在此窗口内统计进化频率
DEFAULT_WINDOW_SECONDS = 600  # 10 分钟

# 默认最大进化次数 / 窗口
DEFAULT_MAX_EVOLUTIONS_PER_WINDOW = 5

# 默认最大 self_modify 次数 / 窗口
DEFAULT_MAX_SELF_MODIFIES_PER_WINDOW = 2

# 文件振荡检测：同一文件在 N 次进化中被修改超过此比例视为振荡
OSCILLATION_WINDOW = 10  # 检测窗口（进化次数）
OSCILLATION_RATIO = 0.5  # 超过 50% 的操作针对同一文件视为振荡

# 健康度阈值
HEALTH_CRITICAL_THRESHOLD = 0.3  # 最近成功率低于此值阻断

# 安全网模块列表（与 SelfCodeModifier.SAFETY_NET_MODULES 保持同步）
SAFETY_NET_MODULES: Set[str] = {
    "meta_monitor",
    "security_override",
    "evolution_engine",
    "evolution_controller",
    "self_code_modifier",
    "autonomous_evolution",
    "security",
    "input_security",
    "env_security",
    "path_security",
    "execution_sandbox",
    "command_approval",
    "code_evolution",
}

# 安全网方法列表
SAFETY_NET_METHODS: Set[str] = {
    "verify_changes",
    "rollback",
    "assess_evolution_health",
    "disable_hardline",
    "set_sandbox_mode",
    "set_approval_mode",
    "should_allow",
    "_check_syntax",
    "_check_dangerous_patterns",
}


# ============================================================================
# 元监控器
# ============================================================================

class MetaMonitor:
    """不可修改的元监控器 — 进化系统的安全底线。

    Args:
        elution_root: Elution 项目根目录
        window_seconds: 统计时间窗口（秒）
        max_evolutions: 时间窗口内最大进化次数
        max_self_modifies: 时间窗口内最大 self_modify 次数
    """

    def __init__(
        self,
        elution_root: str = "",
        window_seconds: int = DEFAULT_WINDOW_SECONDS,
        max_evolutions: int = DEFAULT_MAX_EVOLUTIONS_PER_WINDOW,
        max_self_modifies: int = DEFAULT_MAX_SELF_MODIFIES_PER_WINDOW,
    ):
        self.elution_root = Path(elution_root).resolve() if elution_root else Path.cwd()

        # 频率控制参数
        self.window_seconds = window_seconds
        self.max_evolutions = max_evolutions
        self.max_self_modifies = max_self_modifies

        # 进化时间戳队列（用于频率计算）
        self._evolution_timestamps: deque = deque(maxlen=1000)
        self._self_modify_timestamps: deque = deque(maxlen=500)

        # 文件修改跟踪（用于振荡检测）
        self._file_modification_history: List[Tuple[float, str]] = []

        # 健康趋势（最近 N 次进化的成功/失败）
        self._health_history: deque = deque(maxlen=50)

        # 锁
        self._lock = threading.RLock()

        logger.info(
            "MetaMonitor initialized: window=%ds, max_evolutions=%d, max_self_modifies=%d",
            self.window_seconds, self.max_evolutions, self.max_self_modifies,
        )

    # ------------------------------------------------------------------
    # 核心门控 API
    # ------------------------------------------------------------------

    def should_allow(
        self,
        event_type: str,
        target_file: Optional[str] = None,
        modification: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """判断是否允许执行进化操作。

        检查顺序:
          1. 是否触及安全网模块 → 直接拒绝
          2. 健康度是否危急 → 拒绝
          3. 总进化频率是否超限 → 拒绝
          4. self_modify 频率是否超限 → 拒绝
          5. 文件振荡检测 → 拒绝
          6. 预验证（如果有修改内容）→ 拒绝/允许

        Args:
            event_type: 事件类型（"self_modify"/"adapt_reasoning"/"override_security" 等）
            target_file: 目标文件路径（self_modify 时需要）
            modification: 修改内容（可选，用于预验证）

        Returns:
            (是否允许, 原因说明)
        """
        # === 检查 1: 安全网模块检查 ===
        if target_file and self._is_safety_net_target(target_file):
            return False, f"Target is a safety-net module: {target_file}"

        # === 检查 2: 健康度检查 ===
        health_ok, health_msg = self._check_health()
        if not health_ok:
            return False, health_msg

        # === 检查 3: 总进化频率 ===
        freq_ok, freq_msg = self._check_frequency(self._evolution_timestamps, self.max_evolutions)
        if not freq_ok:
            return False, freq_msg

        # === 检查 4: self_modify 频率 ===
        if event_type == "self_modify":
            modify_ok, modify_msg = self._check_frequency(
                self._self_modify_timestamps, self.max_self_modifies
            )
            if not modify_ok:
                return False, modify_msg

        # === 检查 5: 文件振荡检测 ===
        if event_type == "self_modify" and target_file:
            osc_ok, osc_msg = self._check_oscillation(target_file)
            if not osc_ok:
                return False, osc_msg

        # === 检查 6: 修改内容预验证 ===
        if event_type == "self_modify" and modification and target_file:
            if target_file.endswith(".py"):
                pre_ok, pre_msg = self._pre_validate_modification(
                    target_file, modification
                )
                if not pre_ok:
                    return False, pre_msg

        return True, "allowed"

    def record_evolution(
        self,
        success: bool,
        event_type: str,
        target_file: Optional[str] = None,
    ) -> None:
        """记录一次进化操作，更新监控状态。

        Args:
            success: 是否成功
            event_type: 事件类型
            target_file: 目标文件路径
        """
        with self._lock:
            now = time.time()
            self._evolution_timestamps.append(now)
            self._health_history.append(success)

            if event_type == "self_modify":
                self._self_modify_timestamps.append(now)

            if target_file:
                self._file_modification_history.append((now, target_file))
                # 清理过期记录（保留最近 100 条）
                if len(self._file_modification_history) > 100:
                    self._file_modification_history = self._file_modification_history[-100:]

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------

    def get_health_score(self) -> float:
        """获取近期进化健康度 (0.0-1.0)。"""
        with self._lock:
            if not self._health_history:
                return 1.0
            return sum(self._health_history) / len(self._health_history)

    def get_evolution_count(self, window_seconds: Optional[int] = None) -> int:
        """获取时间窗口内的进化次数。"""
        with self._lock:
            return self._count_in_window(self._evolution_timestamps, window_seconds or self.window_seconds)

    def get_self_modify_count(self, window_seconds: Optional[int] = None) -> int:
        """获取时间窗口内的 self_modify 次数。"""
        with self._lock:
            return self._count_in_window(self._self_modify_timestamps, window_seconds or self.window_seconds)

    def get_most_modified_files(self, top_n: int = 5) -> List[Tuple[str, int]]:
        """获取被修改最多的文件列表。"""
        with self._lock:
            counter: Dict[str, int] = defaultdict(int)
            for _, filepath in self._file_modification_history:
                counter[filepath] += 1
            sorted_files = sorted(counter.items(), key=lambda x: -x[1])
            return sorted_files[:top_n]

    def status(self) -> Dict[str, Any]:
        """获取元监控器状态。"""
        health = self.get_health_score()
        evo_count = self.get_evolution_count()
        mod_count = self.get_self_modify_count()
        return {
            "health_score": round(health, 3),
            "evolution_count_in_window": evo_count,
            "self_modify_count_in_window": mod_count,
            "max_evolutions_per_window": self.max_evolutions,
            "max_self_modifies_per_window": self.max_self_modifies,
            "window_seconds": self.window_seconds,
            "health_ok": health >= HEALTH_CRITICAL_THRESHOLD,
            "evolution_ok": evo_count < self.max_evolutions,
            "self_modify_ok": mod_count < self.max_self_modifies,
            "most_modified_files": self.get_most_modified_files(5),
        }

    # ------------------------------------------------------------------
    # 内部检查方法
    # ------------------------------------------------------------------

    def _is_safety_net_target(self, target_file: str) -> bool:
        """检查目标文件是否属于安全网模块。"""
        path = Path(target_file)
        stem = path.stem  # 不带后缀的文件名

        # 检查文件名是否匹配安全网
        if stem in SAFETY_NET_MODULES:
            return True

        # 检查路径中是否包含安全网模块
        for part in path.parts:
            if part in SAFETY_NET_MODULES:
                return True

        return False

    def _check_health(self) -> Tuple[bool, str]:
        """检查健康度是否允许继续进化。"""
        health = self.get_health_score()
        if health < HEALTH_CRITICAL_THRESHOLD:
            return (
                False,
                f"Evolution health is critical (score={health:.3f} < {HEALTH_CRITICAL_THRESHOLD}). "
                f"Blocking until success rate improves.",
            )
        return True, ""

    def _check_frequency(
        self, timestamps: deque, max_allowed: int
    ) -> Tuple[bool, str]:
        """检查在时间窗口内是否超过频率限制。"""
        count = self._count_in_window(timestamps, self.window_seconds)
        if count >= max_allowed:
            return (
                False,
                f"Rate limit exceeded: {count} operations in {self.window_seconds}s "
                f"(max {max_allowed}). Cooling down.",
            )
        return True, ""

    def _check_oscillation(self, target_file: str) -> Tuple[bool, str]:
        """检查文件是否被反复修改（振荡检测）。

        如果在 OSCILLATION_WINDOW 次进化中，同一文件被修改超过
        OSCILLATION_RATIO 比例，判定为振荡。
        """
        with self._lock:
            if len(self._file_modification_history) < 5:
                return True, ""

            recent = self._file_modification_history[-OSCILLATION_WINDOW:]
            if not recent:
                return True, ""

            target_count = sum(1 for _, f in recent if f == target_file)
            ratio = target_count / len(recent)

            if ratio >= OSCILLATION_RATIO:
                return (
                    False,
                    f"Oscillation detected: {target_file} was modified "
                    f"{target_count}/{len(recent)} times (ratio={ratio:.2f}). "
                    f"Blocking further modifications to prevent flip-flopping.",
                )

            return True, ""

    def _pre_validate_modification(
        self,
        target_file: str,
        modification: str,
    ) -> Tuple[bool, str]:
        """在写入前预验证修改内容。

        检查:
          1. 语法正确性（compile）
          2. 是否引入危险模式（eval/exec/等）

        Args:
            target_file: 目标文件路径
            modification: 修改内容

        Returns:
            (是否通过, 错误信息)
        """
        path = Path(target_file)

        # 仅检查 .py 文件
        if path.suffix != ".py":
            return True, ""

        # 读取当前内容（如果存在）
        existing = ""
        if path.exists():
            try:
                existing = path.read_text(encoding="utf-8")
            except Exception:
                pass

        # 模拟修改后的完整内容（用于语法检查）
        # 这里假设是 append 模式（最常用），实际更精确的模拟需要 mode 参数
        if existing:
            combined = existing + "\n\n" + modification
        else:
            combined = modification

        # === 语法检查 ===
        try:
            compile(combined, f"<meta_monitor_{path.name}>", "exec")
        except SyntaxError as e:
            return False, f"Pre-validation syntax error: {e}"

        # === 危险模式检查 ===
        dangerous = ["eval(", "exec(", "os.system(", "os.popen("]
        for pattern in dangerous:
            if pattern in modification:
                return False, f"Pre-validation blocked: dangerous pattern '{pattern}' in modification"

        return True, ""

    def _count_in_window(
        self, timestamps: deque, window: int
    ) -> int:
        """计算时间窗口内的事件次数。"""
        with self._lock:
            if not timestamps:
                return 0
            cutoff = time.time() - window
            # 从右向左数（最新的在前面）
            count = 0
            for ts in reversed(timestamps):
                if ts >= cutoff:
                    count += 1
                else:
                    break
            return count
