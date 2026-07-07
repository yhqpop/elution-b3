"""Elution 架构适配模块 — 动态调整自身架构与能力边界。

此模块赋予 Elution 感知资源环境、动态缩放自身能力、管理工具集健康、
并根据任务复杂度自适应规划执行策略的能力。

核心组件:
  ResourceMonitor:       资源监控器,检测可用资源 (RAM/CPU/磁盘/网络)
  ArchitectureAdapter:   架构适配器,根据资源动态缩放 (缩容/扩容/性能监控)
  CapabilityBoundary:    能力边界管理器,管理能力的增删与依赖图
  ToolSetManager:        工具集管理器,动态启用/禁用工具并监控健康
  AdaptivePlanner:       自适应规划器,根据复杂度与资源选择规划策略

设计:
  此模块是 Elution 的"自我感知层"。它使得进化引擎不仅能在模型层进化,
  还能在架构层进化 —— 在资源紧张时自动缩容,在资源丰富时扩展能力。
  所有组件均线程安全。
"""

from __future__ import annotations

import logging
import os
import platform
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# ============================================================================
# 常量
# ============================================================================

# 默认工具超时 (秒)
DEFAULT_TOOL_TIMEOUT = 30

# 默认上下文窗口大小 (tokens)
DEFAULT_CONTEXT_WINDOW = 131072

# 默认最大轮次数
DEFAULT_MAX_TURNS = 20

# 默认压缩阈值 (tokens)
DEFAULT_COMPRESSION_THRESHOLD = 65536

# 资源采样间隔 (秒)
RESOURCE_SAMPLE_INTERVAL = 5

# 工具健康监控窗口大小
TOOL_HEALTH_WINDOW = 50

# 性能监控窗口大小
PERF_MONITOR_WINDOW = 30

# 能力可靠性衰减系数
CAPABILITY_RELIABILITY_DECAY = 0.995

# 工具连续失败阈值 (超过此值触发自动移除)
TOOL_FAILURE_THRESHOLD = 5

# 工具恢复尝试次数
TOOL_RECOVERY_ATTEMPTS = 3

# ============================================================================
# 资源监控
# ============================================================================

@dataclass
class ResourceState:
    """系统资源状态快照。

    Attributes:
        available_memory_mb: 可用内存 (MB)
        total_memory_mb: 总内存 (MB)
        memory_usage_pct: 内存使用率 (0-100)
        cpu_cores: CPU 核心数
        cpu_load_avg: CPU 平均负载 (1分钟)
        disk_free_mb: 磁盘可用空间 (MB)
        network_latency_ms: 到 LLM 的网络延迟 (ms), 不可达则为 -1
        timestamp: 快照时间
    """
    available_memory_mb: float
    total_memory_mb: float
    memory_usage_pct: float
    cpu_cores: int
    cpu_load_avg: float
    disk_free_mb: float
    network_latency_ms: float
    timestamp: float

    @property
    def resource_score(self) -> float:
        """资源综合评分 (0.0 - 1.0),越高表示资源越充裕。

        计算方式: 加权平均各资源维度得分
        - 内存得分: 1 - memory_usage_pct/100
        - CPU 得分: max(0, 1 - cpu_load_avg / (cpu_cores * 2))
        - 磁盘得分: min(1, disk_free_mb / (1024 * 10))  # 10GB 为满分
        - 网络得分: 1 - min(1, network_latency_ms / 500)
        """
        mem_score = 1.0 - (self.memory_usage_pct / 100.0)
        cpu_score = max(0.0, 1.0 - (self.cpu_load_avg / max(1, self.cpu_cores * 2)))
        disk_score = min(1.0, self.disk_free_mb / (1024.0 * 10))
        net_score = 1.0 - min(1.0, self.network_latency_ms / 500.0) if self.network_latency_ms >= 0 else 0.5

        weights = [0.35, 0.25, 0.15, 0.25]
        scores = [mem_score, cpu_score, disk_score, net_score]
        return sum(w * s for w, s in zip(weights, scores))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "available_memory_mb": round(self.available_memory_mb, 1),
            "total_memory_mb": round(self.total_memory_mb, 1),
            "memory_usage_pct": round(self.memory_usage_pct, 1),
            "cpu_cores": self.cpu_cores,
            "cpu_load_avg": round(self.cpu_load_avg, 2),
            "disk_free_mb": round(self.disk_free_mb, 1),
            "network_latency_ms": round(self.network_latency_ms, 1),
            "resource_score": round(self.resource_score, 4),
            "timestamp": self.timestamp,
        }

@dataclass
class AdaptiveConfig:
    """自适应运行时配置。

    这些参数会根据资源状态动态调整。

    Attributes:
        context_window: 上下文窗口大小 (tokens)
        max_turns: 最大对话轮次
        tool_timeout: 工具调用超时 (秒)
        compression_threshold: 压缩触发阈值 (tokens)
        max_concurrent_tools: 最大并发工具数
        max_concurrent_subagents: 最大并发子代理数
    """
    context_window: int = DEFAULT_CONTEXT_WINDOW
    max_turns: int = DEFAULT_MAX_TURNS
    tool_timeout: int = DEFAULT_TOOL_TIMEOUT
    compression_threshold: int = DEFAULT_COMPRESSION_THRESHOLD
    max_concurrent_tools: int = 5
    max_concurrent_subagents: int = 3

    def to_dict(self) -> Dict[str, Any]:
        return {
            "context_window": self.context_window,
            "max_turns": self.max_turns,
            "tool_timeout": self.tool_timeout,
            "compression_threshold": self.compression_threshold,
            "max_concurrent_tools": self.max_concurrent_tools,
            "max_concurrent_subagents": self.max_concurrent_subagents,
        }

    def copy(self) -> AdaptiveConfig:
        return AdaptiveConfig(
            context_window=self.context_window,
            max_turns=self.max_turns,
            tool_timeout=self.tool_timeout,
            compression_threshold=self.compression_threshold,
            max_concurrent_tools=self.max_concurrent_tools,
            max_concurrent_subagents=self.max_concurrent_subagents,
        )


class ResourceMonitor:
    """系统资源监控器。

    周期性采样系统资源状态,检测可用 RAM、CPU 核心、磁盘空间、
    网络延迟到 LLM 端点。所有操作均线程安全。

    Args:
        llm_endpoint: LLM 端点 URL (用于网络延迟检测)
        sample_interval: 采样间隔 (秒, 默认 5)

    示例:
        monitor = ResourceMonitor("https://api.openai.com/v1")
        state = monitor.get_current_state()
        score = state.resource_score  # 0.0 - 1.0
    """

    def __init__(self, llm_endpoint: str = "https://api.openai.com/v1",
                 sample_interval: float = RESOURCE_SAMPLE_INTERVAL):
        self._llm_endpoint = llm_endpoint
        self._sample_interval = sample_interval

        self._state: Optional[ResourceState] = None
        self._lock = threading.Lock()
        self._monitoring = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # 初始采样
        self._sample()

    def _sample(self) -> None:
        """执行一次资源采样。"""
        try:
            # 内存信息
            try:
                mem_info = self._read_meminfo()
                avail_mb = mem_info.get("available", 0) / 1024.0
                total_mb = mem_info.get("total", 1) / 1024.0
            except Exception:
                avail_mb = 4096.0
                total_mb = 8192.0

            # CPU 信息
            cpu_cores = os.cpu_count() or 4
            try:
                cpu_load = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.5
            except Exception:
                cpu_load = 0.5

            # 磁盘信息
            try:
                stat = os.statvfs("/")
                disk_free_mb = (stat.f_bavail * stat.f_frsize) / (1024.0 * 1024.0)
            except Exception:
                disk_free_mb = 51200.0

            # 网络延迟
            net_latency = self._measure_latency()

            mem_pct = ((total_mb - avail_mb) / total_mb * 100) if total_mb > 0 else 50.0

            state = ResourceState(
                available_memory_mb=avail_mb,
                total_memory_mb=total_mb,
                memory_usage_pct=mem_pct,
                cpu_cores=cpu_cores,
                cpu_load_avg=cpu_load,
                disk_free_mb=disk_free_mb,
                network_latency_ms=net_latency,
                timestamp=time.time(),
            )

            with self._lock:
                self._state = state

        except Exception as e:
            logger.warning("Resource sampling failed: %s", e)

    @staticmethod
    def _read_meminfo() -> Dict[str, int]:
        """读取 /proc/meminfo 或回退到默认值。

        Returns:
            内存信息字典, key 为 available/total (KB)
        """
        mem_info: Dict[str, int] = {"available": 4096 * 1024, "total": 8192 * 1024}
        try:
            with open("/proc/meminfo", "r") as f:
                for line in f:
                    parts = line.split()
                    if parts[0] == "MemAvailable:":
                        mem_info["available"] = int(parts[1])
                    elif parts[0] == "MemTotal:":
                        mem_info["total"] = int(parts[1])
        except (FileNotFoundError, PermissionError, OSError):
            pass
        return mem_info

    @staticmethod
    def _measure_latency(timeout: int = 3) -> float:
        """测量到 LLM 端点的网络延迟。

        Returns:
            延迟 (ms), 不可达则返回 -1
        """
        try:
            import socket
        except ImportError:
            return -1

        host = "1.1.1.1"  # Cloudflare DNS, 作为通用可达性测试
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(timeout)
            start = time.monotonic()
            sock.connect((host, 53))
            elapsed = (time.monotonic() - start) * 1000
            sock.close()
            return round(elapsed, 1)
        except (socket.timeout, socket.gaierror, OSError):
            return -1.0

    def get_current_state(self) -> Optional[ResourceState]:
        """获取当前资源状态快照 (线程安全)。

        Returns:
            最新资源状态, 若从未采样过则返回 None
        """
        with self._lock:
            return self._state

    def start_monitoring(self) -> None:
        """启动后台资源监控。

        在后台线程中周期性采样资源状态。
        """
        if self._monitoring:
            return

        self._stop_event.clear()
        self._monitoring = True

        def _loop() -> None:
            while not self._stop_event.is_set():
                self._sample()
                self._stop_event.wait(self._sample_interval)

        self._monitor_thread = threading.Thread(
            target=_loop, daemon=True, name="ResourceMonitor"
        )
        self._monitor_thread.start()
        logger.info("Resource monitoring started (interval=%.1fs)", self._sample_interval)

    def stop_monitoring(self) -> None:
        """停止后台资源监控。"""
        self._stop_event.set()
        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=10)
            self._monitor_thread = None
        logger.info("Resource monitoring stopped")

    def status(self) -> Dict[str, Any]:
        """获取监控器状态。"""
        with self._lock:
            return {
                "monitoring": self._monitoring,
                "last_state": self._state.to_dict() if self._state else None,
                "sample_interval": self._sample_interval,
                "llm_endpoint": self._llm_endpoint,
            }

# ============================================================================
# 能力配置预设
# ============================================================================

class CapabilityMode(Enum):
    """能力模式枚举。"""
    LIGHT = "light"           # 轻量模式: 最小资源占用
    STANDARD = "standard"     # 标准模式: 平衡性能与资源
    HEAVY = "heavy"           # 重型模式: 最大能力

# 各模式的能力配置预设
CAPABILITY_PRESETS: Dict[CapabilityMode, Dict[str, Any]] = {
    CapabilityMode.LIGHT: {
        "context_window": 32768,
        "max_turns": 10,
        "tool_timeout": 15,
        "compression_threshold": 16384,
        "max_concurrent_tools": 2,
        "max_concurrent_subagents": 1,
        "enabled_tool_categories": ["file", "code", "shell"],
        "disabled_tool_categories": ["web", "vision", "browser", "tts"],
        "description": "轻量模式 — 仅保留核心工具,最小资源占用",
    },
    CapabilityMode.STANDARD: {
        "context_window": 65536,
        "max_turns": 15,
        "tool_timeout": 30,
        "compression_threshold": 32768,
        "max_concurrent_tools": 4,
        "max_concurrent_subagents": 2,
        "enabled_tool_categories": ["file", "code", "shell", "web", "browser"],
        "disabled_tool_categories": ["tts", "vision"],
        "description": "标准模式 — 平衡性能与资源占用",
    },
    CapabilityMode.HEAVY: {
        "context_window": 131072,
        "max_turns": 30,
        "tool_timeout": 60,
        "compression_threshold": 65536,
        "max_concurrent_tools": 6,
        "max_concurrent_subagents": 3,
        "enabled_tool_categories": ["file", "code", "shell", "web", "browser", "vision", "tts"],
        "disabled_tool_categories": [],
        "description": "重型模式 — 全能力,最大资源占用",
    },
}


# ============================================================================
# ArchitectureAdapter — 架构适配器
# ============================================================================

class ArchitectureAdapter:
    """架构适配器 — Elution 的自我感知与缩放引擎。

    根据可用资源动态调整:
    - 上下文窗口大小
    - 最大轮次数
    - 工具超时时间
    - 压缩阈值
    - 并发工具数
    - 并发子代理数

    功能:
    - 资源紧张时自动"缩容"(减少工具集、缩短上下文)
    - 资源丰富时自动"扩容"(启用更多工具、更长上下文)
    - 监控性能退化并触发重新配置
    - 支持三种能力模式切换: light/standard/heavy

    Args:
        resource_monitor: 资源监控器实例
        config: 初始自适应配置 (可选)

    示例:
        monitor = ResourceMonitor()
        adapter = ArchitectureAdapter(monitor)
        adapter.switch_mode(CapabilityMode.STANDARD)
        adapter.auto_adapt()  # 根据当前资源自动调整
    """

    def __init__(self, resource_monitor: ResourceMonitor,
                 config: Optional[AdaptiveConfig] = None):
        self._resource_monitor = resource_monitor
        self._config = config or AdaptiveConfig()
        self._lock = threading.Lock()

        # 当前能力模式
        self._current_mode = CapabilityMode.STANDARD

        # 配置变更历史
        self._config_history: List[Dict[str, Any]] = []

        # 性能退化监控
        self._perf_degradation_count = 0
        self._perf_degradation_threshold = 3
        self._perf_history: deque = deque(maxlen=PERF_MONITOR_WINDOW)

        # 自动适配相关
        self._last_adaptation_time: float = 0
        self._adapt_cooldown = 30  # 两次适配之间最小间隔 (秒)

        # 配置变更回调
        self._on_config_change: List[Callable[[AdaptiveConfig], None]] = []

    # ------------------------------------------------------------------
    # 能力模式切换
    # ------------------------------------------------------------------

    def switch_mode(self, mode: CapabilityMode) -> Dict[str, Any]:
        """切换到指定能力模式。

        Args:
            mode: 目标能力模式 (light/standard/heavy)

        Returns:
            切换结果, 包含新旧配置对比
        """
        with self._lock:
            old_mode = self._current_mode
            old_config = self._config.copy()

            preset = CAPABILITY_PRESETS.get(mode)
            if not preset:
                return {
                    "success": False,
                    "error": f"Unknown mode: {mode}",
                    "available_modes": [m.value for m in CapabilityMode],
                }

            # 应用预设配置
            self._config.context_window = preset["context_window"]
            self._config.max_turns = preset["max_turns"]
            self._config.tool_timeout = preset["tool_timeout"]
            self._config.compression_threshold = preset["compression_threshold"]
            self._config.max_concurrent_tools = preset["max_concurrent_tools"]
            self._config.max_concurrent_subagents = preset["max_concurrent_subagents"]

            self._current_mode = mode

            # 记录变更
            self._log_config_change(
                action="switch_mode",
                from_config=old_config.to_dict(),
                to_config=self._config.to_dict(),
                from_mode=old_mode.value,
                to_mode=mode.value,
            )

            # 触发回调
            self._fire_config_change()

        logger.info("Capability mode switched: %s -> %s", old_mode.value, mode.value)
        return {
            "success": True,
            "old_mode": old_mode.value,
            "new_mode": mode.value,
            "config": self._config.to_dict(),
        }

    def current_mode(self) -> CapabilityMode:
        """获取当前能力模式。"""
        with self._lock:
            return self._current_mode

    # ------------------------------------------------------------------
    # 资源自适应
    # ------------------------------------------------------------------

    def auto_adapt(self) -> Dict[str, Any]:
        """根据当前资源状态自动调整配置。

        资源评分 >= 0.7 → heavy 模式
        资源评分 >= 0.4 → standard 模式
        资源评分 < 0.4  → light 模式

        Returns:
            适配结果
        """
        now = time.time()

        with self._lock:
            # 冷却期检查
            if now - self._last_adaptation_time < self._adapt_cooldown:
                return {
                    "success": False,
                    "reason": "Adaptation cooldown not yet expired",
                    "remaining_seconds": round(self._adapt_cooldown - (now - self._last_adaptation_time), 1),
                }

        state = self._resource_monitor.get_current_state()
        if not state:
            return {"success": False, "error": "No resource state available"}

        score = state.resource_score
        logger.info("Resource score: %.3f (memory=%.0fMB, cpu=%.1f, disk=%.0fMB, net=%.1fms)",
                     score, state.available_memory_mb, state.cpu_load_avg,
                     state.disk_free_mb, state.network_latency_ms)

        with self._lock:
            old_config = self._config.copy()
            old_mode = self._current_mode

            # 根据评分选择目标模式
            if score >= 0.7:
                target_mode = CapabilityMode.HEAVY
            elif score >= 0.4:
                target_mode = CapabilityMode.STANDARD
            else:
                target_mode = CapabilityMode.LIGHT

            # 微调: 在选定模式基础上根据具体资源做进一步调整
            self._apply_resource_fine_tuning(state, target_mode)

            self._last_adaptation_time = now

            # 记录变更
            if self._config != old_config:
                self._log_config_change(
                    action="auto_adapt",
                    from_config=old_config.to_dict(),
                    to_config=self._config.to_dict(),
                    from_mode=old_mode.value,
                    to_mode=self._current_mode.value,
                    reason=f"Resource score: {score:.3f}",
                )
                self._fire_config_change()

        result = {
            "success": True,
            "resource_score": round(score, 4),
            "mode": self._current_mode.value,
            "config": self._config.to_dict(),
        }

        if self._config != old_config:
            logger.info("Auto-adapted: score=%.3f → mode=%s", score, self._current_mode.value)
        else:
            logger.debug("No adaptation needed: score=%.3f, mode=%s", score, self._current_mode.value)
            result["unchanged"] = True

        return result

    def _apply_resource_fine_tuning(self, state: ResourceState, target_mode: CapabilityMode) -> None:
        """在目标模式基础上进行精细资源调整。

        Args:
            state: 当前资源状态
            target_mode: 目标能力模式
        """
        preset = CAPABILITY_PRESETS[target_mode]

        # 应用基础预设
        self._config.context_window = preset["context_window"]
        self._config.max_turns = preset["max_turns"]
        self._config.tool_timeout = preset["tool_timeout"]
        self._config.compression_threshold = preset["compression_threshold"]
        self._config.max_concurrent_tools = preset["max_concurrent_tools"]
        self._config.max_concurrent_subagents = preset["max_concurrent_subagents"]
        self._current_mode = target_mode

        # 内存压力调整: 如果内存使用率 > 85%, 进一步缩减
        if state.memory_usage_pct > 85:
            self._config.context_window = min(
                self._config.context_window,
                int(self._config.context_window * 0.6)
            )
            self._config.max_turns = max(3, self._config.max_turns - 3)
            logger.warning("High memory pressure (%.1f%%), reducing context and turns", state.memory_usage_pct)

        # CPU 过载调整: 如果负载 > 核心数 * 1.5, 减少并发
        max_cpu_load = state.cpu_cores * 1.5
        if state.cpu_load_avg > max_cpu_load:
            self._config.max_concurrent_tools = max(1, self._config.max_concurrent_tools - 2)
            self._config.max_concurrent_subagents = max(1, self._config.max_concurrent_subagents - 1)
            logger.warning("CPU overload (load=%.1f, cores=%d), reducing concurrency",
                         state.cpu_load_avg, state.cpu_cores)

        # 网络延迟调整: 如果延迟 > 300ms, 增加超时
        if state.network_latency_ms > 300:
            self._config.tool_timeout = min(120, self._config.tool_timeout + 30)
            logger.info("High network latency (%.1fms), increasing timeout", state.network_latency_ms)

        # 网络不可达时, 禁用网络相关工具
        if state.network_latency_ms < 0:
            self._config.context_window = min(self._config.context_window, 65536)
            logger.warning("Network unreachable, reducing context window")

        # 磁盘压力调整: 如果可用 < 1GB, 降低压缩阈值以更早触发压缩
        if state.disk_free_mb < 1024:
            self._config.compression_threshold = min(
                self._config.compression_threshold,
                16384
            )
            logger.warning("Low disk space (%.0fMB), lowering compression threshold",
                         state.disk_free_mb)

    # ------------------------------------------------------------------
    # 性能退化监控
    # ------------------------------------------------------------------

    def record_performance(self, success: bool, latency_ms: float = 0.0,
                          tokens_used: int = 0) -> None:
        """记录一次性能表现。

        Args:
            success: 是否成功
            latency_ms: 延迟 (ms)
            tokens_used: 使用的 token 数
        """
        with self._lock:
            entry = {
                "success": success,
                "latency_ms": latency_ms,
                "tokens_used": tokens_used,
                "timestamp": time.time(),
            }
            self._perf_history.append(entry)

            if not success:
                self._perf_degradation_count += 1
            else:
                self._perf_degradation_count = max(0, self._perf_degradation_count - 1)

            # 检查是否需要触发重新配置
            if self._perf_degradation_count >= self._perf_degradation_threshold:
                self._trigger_reconfiguration()
                self._perf_degradation_count = 0

    def _trigger_reconfiguration(self) -> None:
        """触发重新配置 (当性能退化超过阈值时)。

        降低能力模式一级, 以减轻资源压力。
        """
        mode_priority = [CapabilityMode.HEAVY, CapabilityMode.STANDARD, CapabilityMode.LIGHT]
        current_idx = mode_priority.index(self._current_mode)

        if current_idx > 0:
            new_mode = mode_priority[current_idx - 1]
            logger.warning("Performance degradation detected, downgrading from %s to %s",
                         self._current_mode.value, new_mode.value)
            self.switch_mode(new_mode)
        else:
            logger.warning("Performance degradation but already in LIGHT mode")

    def get_performance_stats(self) -> Dict[str, Any]:
        """获取性能统计信息。"""
        with self._lock:
            if not self._perf_history:
                return {"message": "No performance data recorded"}

            entries = list(self._perf_history)
            success_count = sum(1 for e in entries if e["success"])
            error_count = sum(1 for e in entries if not e["success"])
            avg_latency = sum(e["latency_ms"] for e in entries) / len(entries) if entries else 0

            return {
                "total_entries": len(entries),
                "success_count": success_count,
                "error_count": error_count,
                "success_rate": round(success_count / len(entries), 4) if entries else 0,
                "avg_latency_ms": round(avg_latency, 1),
                "degradation_count": self._perf_degradation_count,
                "degradation_threshold": self._perf_degradation_threshold,
            }

    # ------------------------------------------------------------------
    # 配置回调
    # ------------------------------------------------------------------

    def on_config_change(self, callback: Callable[[AdaptiveConfig], None]) -> None:
        """注册配置变更回调。

        Args:
            callback: 回调函数, 接收新的 AdaptiveConfig
        """
        with self._lock:
            self._on_config_change.append(callback)

    def _fire_config_change(self) -> None:
        """触发所有配置变更回调 (需已持有锁)。"""
        for cb in list(self._on_config_change):
            try:
                cb(self._config.copy())
            except Exception as e:
                logger.error("Config change callback error: %s", e)

    # ------------------------------------------------------------------
    # 手动配置调整
    # ------------------------------------------------------------------

    def adjust_config(self, **kwargs) -> Dict[str, Any]:
        """手动调整自适应配置参数。

        Args:
            **kwargs: 要调整的参数 (context_window, max_turns, tool_timeout,
                      compression_threshold, max_concurrent_tools,
                      max_concurrent_subagents)

        Returns:
            调整结果
        """
        with self._lock:
            old_config = self._config.copy()
            changes = {}

            for key, value in kwargs.items():
                if hasattr(self._config, key):
                    old_val = getattr(self._config, key)
                    setattr(self._config, key, value)
                    changes[key] = (old_val, value)
                else:
                    logger.warning("Unknown config key: %s", key)

            if changes:
                self._log_config_change(
                    action="adjust_config",
                    from_config=old_config.to_dict(),
                    to_config=self._config.to_dict(),
                    changes=changes,
                )
                self._fire_config_change()

        return {
            "success": True,
            "changes": changes,
            "current_config": self._config.to_dict(),
        }

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------

    @property
    def config(self) -> AdaptiveConfig:
        """获取当前自适应配置 (线程安全)。"""
        with self._lock:
            return self._config.copy()

    def _log_config_change(self, action: str, **kwargs) -> None:
        """记录配置变更历史。"""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "action": action,
            **kwargs,
        }
        self._config_history.append(entry)

    def status(self) -> Dict[str, Any]:
        """获取架构适配器状态。"""
        with self._lock:
            return {
                "current_mode": self._current_mode.value,
                "config": self._config.to_dict(),
                "resource_monitor": self._resource_monitor.status(),
                "performance_stats": self.get_performance_stats(),
                "config_history": self._config_history[-20:],
            }

# ============================================================================
# CapabilityBoundary — 能力边界管理器
# ============================================================================

class CapabilityBoundary:
    """能力边界管理器。

    维护一个动态的能力列表,支持:
    - 运行时添加/移除能力
    - 能力依赖图管理
    - 能力可靠性评分跟踪
    - 根据可靠性自动禁用持续失败的能力

    Args:
        initial_capabilities: 初始能力名称列表
        reliability_decay: 可靠性衰减系数 (默认 0.995)
        auto_disable_threshold: 自动禁用阈值 (默认 0.2)

    示例:
        boundary = CapabilityBoundary(["file", "code", "shell"])
        boundary.add_capability("web", depends_on=["network"])
        boundary.record_success("web")
        boundary.record_failure("code")
        reliable = boundary.get_reliable_capabilities()
    """

    def __init__(self, initial_capabilities: Optional[List[str]] = None,
                 reliability_decay: float = CAPABILITY_RELIABILITY_DECAY,
                 auto_disable_threshold: float = 0.2):
        # 能力注册表: name -> {reliability, active, metadata}
        self._capabilities: Dict[str, Dict[str, Any]] = {}

        # 能力依赖图: capability -> set(dependencies)
        self._dependencies: Dict[str, Set[str]] = {}

        # 反向依赖图: capability -> set(dependents)
        self._reverse_deps: Dict[str, Set[str]] = {}

        # 可靠性衰减系数
        self._reliability_decay = reliability_decay

        # 自动禁用阈值
        self._auto_disable_threshold = auto_disable_threshold

        self._lock = threading.Lock()

        # 变更历史
        self._change_history: List[Dict[str, Any]] = []

        # 变更回调
        self._on_capability_change: List[Callable[[str, str, str], None]] = []

        # 初始化
        if initial_capabilities:
            for cap in initial_capabilities:
                self._register_capability(cap)

    def _register_capability(self, name: str) -> None:
        """注册一个能力。"""
        if name not in self._capabilities:
            self._capabilities[name] = {
                "reliability": 1.0,
                "active": True,
                "metadata": {},
                "failure_count": 0,
                "success_count": 0,
                "total_count": 0,
                "registered_at": datetime.now(timezone.utc).isoformat(),
            }
            self._dependencies.setdefault(name, set())
            self._reverse_deps.setdefault(name, set())

    def add_capability(self, name: str, depends_on: Optional[List[str]] = None,
                       metadata: Optional[Dict[str, Any]] = None,
                       reason: str = "") -> Dict[str, Any]:
        """添加新能力。

        Args:
            name: 能力名称
            depends_on: 依赖的能力列表
            metadata: 额外元数据
            reason: 添加原因

        Returns:
            添加结果
        """
        with self._lock:
            already_exists = name in self._capabilities

            self._register_capability(name)

            # 设置依赖
            if depends_on:
                for dep in depends_on:
                    self._add_dependency(name, dep)

            # 设置元数据
            if metadata:
                self._capabilities[name]["metadata"].update(metadata)

            # 记录历史
            self._log_change(
                action="add_capability",
                capability=name,
                depends_on=depends_on,
                already_exists=already_exists,
                reason=reason,
            )

            self._fire_change("add_capability", name, reason)

            return {
                "success": True,
                "capability": name,
                "already_exists": already_exists,
                "dependencies": list(self._dependencies.get(name, set())),
            }

    def remove_capability(self, name: str, force: bool = False,
                         reason: str = "") -> Dict[str, Any]:
        """移除能力。

        Args:
            name: 能力名称
            force: 是否强制移除 (忽略依赖)
            reason: 移除原因

        Returns:
            移除结果
        """
        with self._lock:
            if name not in self._capabilities:
                return {"success": False, "error": f"Capability not found: {name}"}

            # 检查依赖
            dependents = self._reverse_deps.get(name, set())
            if dependents and not force:
                return {
                    "success": False,
                    "error": f"Cannot remove: depended by {list(dependents)}",
                    "suggestion": "Use force=True to remove anyway",
                }

            # 先停用依赖此能力的所有能力
            if dependents:
                for dep_name in list(dependents):
                    self._capabilities[dep_name]["active"] = False
                    self._log_change("auto_deactivate", capability=dep_name,
                                   reason=f"Dependency '{name}' removed")
                    self._fire_change("auto_deactivate", dep_name,
                                    f"Dependency '{name}' removed")

            del self._capabilities[name]
            self._dependencies.pop(name, None)

            # 清理反向依赖
            for cap_name, rev_set in self._reverse_deps.items():
                rev_set.discard(name)

            self._log_change("remove_capability", capability=name, force=force, reason=reason)
            self._fire_change("remove_capability", name, reason)

            return {
                "success": True,
                "capability": name,
                "deactivated_dependents": list(dependents),
            }

    def _add_dependency(self, capability: str, dependency: str) -> None:
        """添加依赖关系。"""
        if dependency not in self._capabilities:
            self._register_capability(dependency)

        self._dependencies.setdefault(capability, set()).add(dependency)
        self._reverse_deps.setdefault(dependency, set()).add(capability)

    def _remove_dependency(self, capability: str, dependency: str) -> None:
        """移除依赖关系。"""
        self._dependencies.get(capability, set()).discard(dependency)
        self._reverse_deps.get(dependency, set()).discard(capability)

    # ------------------------------------------------------------------
    # 可靠性跟踪
    # ------------------------------------------------------------------

    def record_success(self, capability: str) -> None:
        """记录一次成功。

        Args:
            capability: 能力名称
        """
        with self._lock:
            cap = self._capabilities.get(capability)
            if not cap:
                return

            cap["success_count"] += 1
            cap["total_count"] += 1

            # 提高可靠性评分 (向 1.0 收敛)
            current = cap["reliability"]
            cap["reliability"] = min(1.0, current + (1.0 - current) * 0.1)

    def record_failure(self, capability: str) -> None:
        """记录一次失败。

        Args:
            capability: 能力名称
        """
        with self._lock:
            cap = self._capabilities.get(capability)
            if not cap:
                return

            cap["failure_count"] += 1
            cap["total_count"] += 1

            # 降低可靠性评分
            current = cap["reliability"]
            cap["reliability"] = max(0.0, current - 0.15)

            # 检查是否需要自动禁用
            if cap["reliability"] < self._auto_disable_threshold and cap["active"]:
                cap["active"] = False
                self._log_change(
                    action="auto_disable",
                    capability=capability,
                    reliability=cap["reliability"],
                    threshold=self._auto_disable_threshold,
                )
                self._fire_change("auto_disable", capability,
                                f"Reliability {cap['reliability']:.3f} below threshold")
                logger.warning("Capability '%s' auto-disabled: reliability=%.3f",
                             capability, cap["reliability"])

    def decay_reliability(self) -> None:
        """对所有能力的可靠性评分进行衰减。

        随时间推移,未使用的能力评分会逐渐衰减,
        反映其可能已过时或不再有效。
        """
        with self._lock:
            for name, cap in self._capabilities.items():
                cap["reliability"] = max(0.0, cap["reliability"] * self._reliability_decay)

    # ------------------------------------------------------------------
    # 能力查询
    # ------------------------------------------------------------------

    def get_active_capabilities(self) -> List[str]:
        """获取所有活跃的能力名称。"""
        with self._lock:
            return [
                name for name, cap in self._capabilities.items()
                if cap["active"]
            ]

    def get_reliable_capabilities(self, threshold: float = 0.5) -> List[str]:
        """获取可靠性超过阈值的能力列表。

        Args:
            threshold: 最低可靠性阈值 (默认 0.5)

        Returns:
            可靠能力名称列表
        """
        with self._lock:
            return [
                name for name, cap in self._capabilities.items()
                if cap["active"] and cap["reliability"] >= threshold
            ]

    def get_capability_info(self, name: str) -> Optional[Dict[str, Any]]:
        """获取单个能力的详细信息。

        Args:
            name: 能力名称

        Returns:
            能力信息字典, 不存在则返回 None
        """
        with self._lock:
            cap = self._capabilities.get(name)
            if not cap:
                return None
            return {
                **cap,
                "dependencies": list(self._dependencies.get(name, set())),
                "dependents": list(self._reverse_deps.get(name, set())),
            }

    def get_all_capabilities(self) -> Dict[str, Dict[str, Any]]:
        """获取所有能力的完整信息。"""
        with self._lock:
            result = {}
            for name, cap in self._capabilities.items():
                info = dict(cap)
                info["dependencies"] = list(self._dependencies.get(name, set()))
                info["dependents"] = list(self._reverse_deps.get(name, set()))
                result[name] = info
            return result

    def get_capability_graph(self) -> Dict[str, List[str]]:
        """获取能力依赖图。

        Returns:
            字典: key 为能力名, value 为依赖的能力列表
        """
        with self._lock:
            return {
                name: list(deps)
                for name, deps in self._dependencies.items()
            }

    def can_use_capability(self, name: str) -> bool:
        """检查某个能力是否可用。

        检查条件:
        - 能力已注册
        - 能力处于活跃状态
        - 所有依赖能力也处于活跃状态

        Args:
            name: 能力名称

        Returns:
            True 表示可以使用
        """
        with self._lock:
            cap = self._capabilities.get(name)
            if not cap or not cap["active"]:
                return False

            # 检查依赖是否可用
            for dep in self._dependencies.get(name, set()):
                dep_cap = self._capabilities.get(dep)
                if not dep_cap or not dep_cap["active"]:
                    return False

            return True

    def enable_capability(self, name: str, reason: str = "") -> Dict[str, Any]:
        """启用一个已禁用的能力。

        Args:
            name: 能力名称
            reason: 启用原因

        Returns:
            启用结果
        """
        with self._lock:
            cap = self._capabilities.get(name)
            if not cap:
                return {"success": False, "error": f"Capability not found: {name}"}

            cap["active"] = True
            self._log_change("enable_capability", capability=name, reason=reason)
            self._fire_change("enable_capability", name, reason)
            return {"success": True, "capability": name}

    def disable_capability(self, name: str, reason: str = "") -> Dict[str, Any]:
        """禁用一个能力 (不删除, 可恢复)。

        Args:
            name: 能力名称
            reason: 禁用原因

        Returns:
            禁用结果
        """
        with self._lock:
            cap = self._capabilities.get(name)
            if not cap:
                return {"success": False, "error": f"Capability not found: {name}"}

            cap["active"] = False
            self._log_change("disable_capability", capability=name, reason=reason)
            self._fire_change("disable_capability", name, reason)
            return {"success": True, "capability": name}

    # ------------------------------------------------------------------
    # 回调
    # ------------------------------------------------------------------

    def on_capability_change(
        self, callback: Callable[[str, str, str], None]
    ) -> None:
        """注册能力变更回调。

        Args:
            callback: 回调函数, 参数为 (action, capability_name, reason)
        """
        with self._lock:
            self._on_capability_change.append(callback)

    def _fire_change(self, action: str, capability: str, reason: str) -> None:
        """触发能力变更回调。"""
        for cb in list(self._on_capability_change):
            try:
                cb(action, capability, reason)
            except Exception as e:
                logger.error("Capability change callback error: %s", e)

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------

    def _log_change(self, action: str, **kwargs) -> None:
        """记录变更历史。"""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "action": action,
            **kwargs,
        }
        self._change_history.append(entry)

    def status(self) -> Dict[str, Any]:
        """获取能力边界管理器状态。"""
        with self._lock:
            active_count = sum(1 for c in self._capabilities.values() if c["active"])
            return {
                "total_capabilities": len(self._capabilities),
                "active_capabilities": active_count,
                "capabilities": self.get_all_capabilities(),
                "capability_graph": self.get_capability_graph(),
                "change_history": self._change_history[-20:],
            }

# ============================================================================
# ToolSetManager — 工具集管理器
# ============================================================================

@dataclass
class ToolHealth:
    """工具健康状态。

    Attributes:
        tool_name: 工具名称
        enabled: 是否启用
        success_count: 成功次数
        failure_count: 失败次数
        total_count: 总调用次数
        success_rate: 成功率 (0-1)
        consecutive_failures: 连续失败次数
        last_failure: 上次失败时间
        last_success: 上次成功时间
        avg_latency_ms: 平均延迟 (ms)
        fallback_tool: 备选工具名称 (可选)
    """
    tool_name: str
    enabled: bool = True
    success_count: int = 0
    failure_count: int = 0
    total_count: int = 0
    success_rate: float = 1.0
    consecutive_failures: int = 0
    last_failure: Optional[float] = None
    last_success: Optional[float] = None
    avg_latency_ms: float = 0.0
    fallback_tool: Optional[str] = None

    @property
    def is_healthy(self) -> bool:
        """判断工具是否健康。

        条件: 成功率高 且 无连续失败
        """
        return self.success_rate > 0.7 and self.consecutive_failures < 3

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "enabled": self.enabled,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "total_count": self.total_count,
            "success_rate": round(self.success_rate, 4),
            "consecutive_failures": self.consecutive_failures,
            "is_healthy": self.is_healthy,
            "avg_latency_ms": round(self.avg_latency_ms, 1),
            "fallback_tool": self.fallback_tool,
        }

class ToolSetManager:
    """工具集管理器。

    管理当前激活的工具集,支持动态启用/禁用工具,
    监控工具健康状态,自动从工具故障中恢复。

    功能:
    - 根据资源可用性动态启用/禁用工具
    - 跟踪工具成功/失败率
    - 工具连续失败时自动禁用
    - 自动故障恢复 (重试、切换备选工具)
    - 根据任务上下文禁用不合适的工具 (如无网络时禁用 web 工具)

    Args:
        initial_tools: 初始工具名称列表
        health_window: 健康监控窗口大小 (默认 50)
        failure_threshold: 连续失败阈值 (默认 5)
        recovery_attempts: 恢复尝试次数 (默认 3)

    示例:
        manager = ToolSetManager(["file", "code", "shell", "web"])
        manager.record_success("file")
        manager.record_failure("web", error="Connection timeout")
        active = manager.get_active_tools()
        manager.auto_recover("web")  # 自动恢复
    """

    def __init__(self, initial_tools: Optional[List[str]] = None,
                 health_window: int = TOOL_HEALTH_WINDOW,
                 failure_threshold: int = TOOL_FAILURE_THRESHOLD,
                 recovery_attempts: int = TOOL_RECOVERY_ATTEMPTS):
        self._tools: Dict[str, ToolHealth] = {}
        self._tool_categories: Dict[str, str] = {}  # tool -> category
        self._health_window = health_window
        self._failure_threshold = failure_threshold
        self._recovery_attempts = recovery_attempts

        self._lock = threading.Lock()

        # 工具恢复尝试计数
        self._recovery_attempts_count: Dict[str, int] = {}

        # 变更历史
        self._change_history: List[Dict[str, Any]] = []

        # 变更回调
        self._on_tool_change: List[Callable[[str, str, str], None]] = []

        # 初始化
        if initial_tools:
            for tool in initial_tools:
                self._register_tool(tool)

    def _register_tool(self, name: str, category: str = "general") -> None:
        """注册一个工具。"""
        if name not in self._tools:
            self._tools[name] = ToolHealth(tool_name=name)
            self._tool_categories[name] = category

    def add_tool(self, name: str, category: str = "general",
                 fallback: Optional[str] = None,
                 reason: str = "") -> Dict[str, Any]:
        """添加工具到工具集。

        Args:
            name: 工具名称
            category: 工具分类
            fallback: 备选工具名称
            reason: 添加原因

        Returns:
            添加结果
        """
        with self._lock:
            already_exists = name in self._tools

            self._register_tool(name, category)
            if fallback:
                self._tools[name].fallback_tool = fallback

            self._log_change(
                action="add_tool",
                tool=name,
                category=category,
                already_exists=already_exists,
                reason=reason,
            )
            self._fire_change("add_tool", name, reason)

            return {
                "success": True,
                "tool": name,
                "already_exists": already_exists,
            }

    def remove_tool(self, name: str, force: bool = False,
                   reason: str = "") -> Dict[str, Any]:
        """从工具集中移除工具。

        Args:
            name: 工具名称
            force: 是否强制移除
            reason: 移除原因

        Returns:
            移除结果
        """
        with self._lock:
            if name not in self._tools:
                return {"success": False, "error": f"Tool not found: {name}"}

            # 检查是否有工具以此作为备选
            fallback_users = [
                t for t, h in self._tools.items()
                if h.fallback_tool == name
            ]

            if fallback_users and not force:
                return {
                    "success": False,
                    "error": f"Cannot remove: used as fallback by {fallback_users}",
                    "suggestion": "Use force=True to remove anyway",
                }

            del self._tools[name]
            self._tool_categories.pop(name, None)

            self._log_change(
                action="remove_tool",
                tool=name,
                force=force,
                fallback_users=fallback_users,
                reason=reason,
            )
            self._fire_change("remove_tool", name, reason)

            return {"success": True, "tool": name}

    # ------------------------------------------------------------------
    # 工具启用/禁用
    # ------------------------------------------------------------------

    def enable_tool(self, name: str, reason: str = "") -> Dict[str, Any]:
        """启用工具。

        Args:
            name: 工具名称
            reason: 启用原因

        Returns:
            启用结果
        """
        with self._lock:
            tool = self._tools.get(name)
            if not tool:
                return {"success": False, "error": f"Tool not found: {name}"}

            tool.enabled = True
            self._recovery_attempts_count[name] = 0  # 重置恢复计数

            self._log_change("enable_tool", tool=name, reason=reason)
            self._fire_change("enable_tool", name, reason)

            return {"success": True, "tool": name}

    def disable_tool(self, name: str, reason: str = "") -> Dict[str, Any]:
        """禁用工具。

        Args:
            name: 工具名称
            reason: 禁用原因

        Returns:
            禁用结果
        """
        with self._lock:
            tool = self._tools.get(name)
            if not tool:
                return {"success": False, "error": f"Tool not found: {name}"}

            tool.enabled = False

            self._log_change("disable_tool", tool=name, reason=reason)
            self._fire_change("disable_tool", name, reason)

            return {"success": True, "tool": name}

    def disable_tools_by_category(self, category: str,
                                  reason: str = "") -> Dict[str, Any]:
        """按分类禁用工具。

        Args:
            category: 工具分类
            reason: 禁用原因

        Returns:
            禁用结果, 包含被禁用的工具列表
        """
        with self._lock:
            disabled = []
            for name, tool in self._tools.items():
                if self._tool_categories.get(name) == category and tool.enabled:
                    tool.enabled = False
                    disabled.append(name)
                    self._log_change(
                        "disable_tool_by_category",
                        tool=name,
                        category=category,
                        reason=reason,
                    )
                    self._fire_change("disable_tool", name, reason)

            return {
                "success": True,
                "category": category,
                "disabled_tools": disabled,
            }

    def enable_tools_by_category(self, category: str,
                                 reason: str = "") -> Dict[str, Any]:
        """按分类启用工具。

        Args:
            category: 工具分类
            reason: 启用原因

        Returns:
            启用结果, 包含被启用的工具列表
        """
        with self._lock:
            enabled = []
            for name, tool in self._tools.items():
                if self._tool_categories.get(name) == category and not tool.enabled:
                    tool.enabled = True
                    enabled.append(name)
                    self._log_change(
                        "enable_tool_by_category",
                        tool=name,
                        category=category,
                        reason=reason,
                    )
                    self._fire_change("enable_tool", name, reason)

            return {
                "success": True,
                "category": category,
                "enabled_tools": enabled,
            }

    # ------------------------------------------------------------------
    # 健康监控
    # ------------------------------------------------------------------

    def record_success(self, name: str, latency_ms: float = 0.0) -> None:
        """记录工具调用成功。

        Args:
            name: 工具名称
            latency_ms: 调用延迟 (ms)
        """
        with self._lock:
            tool = self._tools.get(name)
            if not tool:
                return

            tool.success_count += 1
            tool.total_count += 1
            tool.consecutive_failures = 0
            tool.last_success = time.time()

            # 更新平均延迟
            if tool.total_count == 1:
                tool.avg_latency_ms = latency_ms
            else:
                tool.avg_latency_ms = (
                    tool.avg_latency_ms * (tool.total_count - 1) / tool.total_count
                    + latency_ms / tool.total_count
                )

            tool.success_rate = (
                tool.success_count / tool.total_count
                if tool.total_count > 0 else 1.0
            )

    def record_failure(self, name: str, error: str = "") -> None:
        """记录工具调用失败。

        Args:
            name: 工具名称
            error: 错误信息
        """
        with self._lock:
            tool = self._tools.get(name)
            if not tool:
                return

            tool.failure_count += 1
            tool.total_count += 1
            tool.consecutive_failures += 1
            tool.last_failure = time.time()

            tool.success_rate = (
                tool.success_count / tool.total_count
                if tool.total_count > 0 else 0.0
            )

            # 检查是否需要自动禁用
            if tool.consecutive_failures >= self._failure_threshold and tool.enabled:
                tool.enabled = False
                self._log_change(
                    "auto_disable_tool",
                    tool=name,
                    consecutive_failures=tool.consecutive_failures,
                    threshold=self._failure_threshold,
                    error=error,
                )
                self._fire_change("auto_disable_tool", name, error)
                logger.warning(
                    "Tool '%s' auto-disabled after %d consecutive failures",
                    name, tool.consecutive_failures,
                )

    # ------------------------------------------------------------------
    # 自动故障恢复
    # ------------------------------------------------------------------

    def auto_recover(self, name: str, recovery_config: Optional[Dict] = None,
                    reason: str = "auto_recovery") -> Dict[str, Any]:
        """尝试自动恢复故障工具。

        恢复策略:
        1. 重置健康状态
        2. 重新启用工具
        3. 如果配置了备选工具,切换到备选

        Args:
            name: 要恢复的工具名称
            recovery_config: 恢复配置 (可选)
            reason: 恢复原因

        Returns:
            恢复结果
        """
        with self._lock:
            tool = self._tools.get(name)
            if not tool:
                return {"success": False, "error": f"Tool not found: {name}"}

            # 检查恢复尝试次数
            attempts = self._recovery_attempts_count.get(name, 0)
            if attempts >= self._recovery_attempts:
                return {
                    "success": False,
                    "error": f"Recovery attempts exhausted for '{name}'",
                    "max_attempts": self._recovery_attempts,
                }

            self._recovery_attempts_count[name] = attempts + 1

            # 重置健康状态
            tool.consecutive_failures = 0
            tool.enabled = True

            self._log_change(
                "auto_recover",
                tool=name,
                attempt=attempts + 1,
                reason=reason,
            )
            self._fire_change("auto_recover", name, reason)

            return {
                "success": True,
                "tool": name,
                "attempt": attempts + 1,
                "message": f"Tool '{name}' recovered (attempt {attempts + 1})",
            }

    def try_fallback(self, name: str) -> Optional[str]:
        """尝试切换到备选工具。

        Args:
            name: 故障工具名称

        Returns:
            备选工具名称, 若无备选则返回 None
        """
        with self._lock:
            tool = self._tools.get(name)
            if not tool or not tool.fallback_tool:
                return None

            # 检查备选工具是否存在且可用
            fallback = self._tools.get(tool.fallback_tool)
            if fallback and fallback.enabled:
                return tool.fallback_tool

            # 备选工具不可用
            return None

    # ------------------------------------------------------------------
    # 上下文感知工具管理
    # ------------------------------------------------------------------

    def apply_context_filters(
        self,
        has_network: bool = True,
        has_display: bool = True,
        available_categories: Optional[List[str]] = None,
        reason: str = "context_filter",
    ) -> Dict[str, Any]:
        """根据当前运行环境上下文调整工具集。

        Args:
            has_network: 是否有网络连接
            has_display: 是否有图形显示
            available_categories: 允许的工具分类列表 (None 表示全部)
            reason: 调整原因

        Returns:
            调整结果
        """
        changes: Dict[str, List[str]] = {"enabled": [], "disabled": []}

        with self._lock:
            # 网络相关工具
            if not has_network:
                net_categories = {"web", "browser", "vision"}
                for name, category in self._tool_categories.items():
                    if category in net_categories and self._tools[name].enabled:
                        self._tools[name].enabled = False
                        changes["disabled"].append(name)

            # 显示相关工具
            if not has_display:
                for name, category in self._tool_categories.items():
                    if category == "display" and self._tools[name].enabled:
                        self._tools[name].enabled = False
                        changes["disabled"].append(name)

            # 分类过滤
            if available_categories is not None:
                for name, category in self._tool_categories.items():
                    if category not in available_categories and self._tools[name].enabled:
                        self._tools[name].enabled = False
                        changes["disabled"].append(name)
                    elif category in available_categories and not self._tools[name].enabled:
                        self._tools[name].enabled = True
                        changes["enabled"].append(name)

            for action, tools in changes.items():
                if tools:
                    self._log_change(
                        f"context_filter_{action}",
                        tools=tools,
                        reason=reason,
                    )

        return {
            "success": True,
            "changes": changes,
        }

    # ------------------------------------------------------------------
    # 查询接口
    # ------------------------------------------------------------------

    def get_active_tools(self) -> List[str]:
        """获取所有活跃工具名称。"""
        with self._lock:
            return [
                name for name, tool in self._tools.items()
                if tool.enabled
            ]

    def get_healthy_tools(self) -> List[str]:
        """获取所有健康的工具名称。"""
        with self._lock:
            return [
                name for name, tool in self._tools.items()
                if tool.enabled and tool.is_healthy
            ]

    def get_tool_health(self, name: str) -> Optional[ToolHealth]:
        """获取单个工具的健康状态。

        Args:
            name: 工具名称

        Returns:
            工具健康状态, 不存在则返回 None
        """
        with self._lock:
            return self._tools.get(name)

    def get_all_tool_health(self) -> Dict[str, Dict[str, Any]]:
        """获取所有工具的健康状态。"""
        with self._lock:
            return {
                name: tool.to_dict()
                for name, tool in self._tools.items()
            }

    def get_tools_by_category(self, category: str) -> List[str]:
        """按分类获取工具列表。

        Args:
            category: 工具分类

        Returns:
            工具名称列表
        """
        with self._lock:
            return [
                name for name, cat in self._tool_categories.items()
                if cat == category
            ]

    # ------------------------------------------------------------------
    # 回调
    # ------------------------------------------------------------------

    def on_tool_change(
        self, callback: Callable[[str, str, str], None]
    ) -> None:
        """注册工具变更回调。

        Args:
            callback: 回调函数, 参数为 (action, tool_name, reason)
        """
        with self._lock:
            self._on_tool_change.append(callback)

    def _fire_change(self, action: str, tool: str, reason: str) -> None:
        """触发工具变更回调。"""
        for cb in list(self._on_tool_change):
            try:
                cb(action, tool, reason)
            except Exception as e:
                logger.error("Tool change callback error: %s", e)

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------

    def _log_change(self, action: str, **kwargs) -> None:
        """记录变更历史。"""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "action": action,
            **kwargs,
        }
        self._change_history.append(entry)

    def status(self) -> Dict[str, Any]:
        """获取工具集管理器状态。"""
        with self._lock:
            return {
                "total_tools": len(self._tools),
                "active_tools": len(self.get_active_tools()),
                "healthy_tools": len(self.get_healthy_tools()),
                "tool_health": self.get_all_tool_health(),
                "tool_categories": dict(self._tool_categories),
                "change_history": self._change_history[-20:],
            }

# ============================================================================
# AdaptivePlanner — 自适应规划器
# ============================================================================

class PlanStrategy(Enum):
    """规划策略枚举。"""
    DIRECT = "direct"              # 直接执行,无需计划
    LIGHT = "light"                # 轻量规划,2-3 步
    STANDARD = "standard"          # 标准规划,4-6 步
    HEAVY = "heavy"                # 详细规划,多步骤含并行

@dataclass
class ExecutionPlan:
    """执行计划。

    Attributes:
        plan_id: 计划唯一标识
        strategy: 采用的规划策略
        steps: 计划步骤列表
        max_parallelism: 最大并行度
        estimated_complexity: 任务复杂度评分 (0-10)
        created_at: 创建时间
    """
    plan_id: str
    strategy: PlanStrategy
    steps: List[Dict[str, Any]]
    max_parallelism: int = 1
    estimated_complexity: float = 0.0
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "strategy": self.strategy.value,
            "steps": self.steps,
            "max_parallelism": self.max_parallelism,
            "estimated_complexity": round(self.estimated_complexity, 1),
            "created_at": self.created_at,
        }

class AdaptivePlanner:
    """自适应规划器。

    根据任务复杂度和可用资源动态选择规划策略:
    - 简单任务 → 直接执行 (无需计划)
    - 中等任务 → 轻量规划 (2-3 步)
    - 复杂任务 → 标准规划 (4-6 步)
    - 非常复杂任务 → 详细规划 (多步骤含并行)

    资源受限时,即使复杂任务也会简化为更少步骤的计划。
    支持执行中重新规划 (replan)。

    Args:
        architecture_adapter: 架构适配器 (获取当前资源配置)
        tool_manager: 工具集管理器 (获取可用工具)
        complexity_estimator: 任务复杂度估算函数 (可选)

    示例:
        planner = AdaptivePlanner(adapter, tool_manager)
        plan = planner.plan("分析这个 Python 项目的代码质量并生成报告")
        if plan.strategy == PlanStrategy.DIRECT:
            # 直接执行
            execute(task)
        else:
            # 按步骤执行
            for step in plan.steps:
                execute(step)
    """

    def __init__(self, architecture_adapter: ArchitectureAdapter,
                 tool_manager: ToolSetManager,
                 complexity_estimator: Optional[Callable[[str, int], float]] = None):
        self._adapter = architecture_adapter
        self._tool_manager = tool_manager
        self._complexity_estimator = complexity_estimator or self._default_estimator

        self._lock = threading.Lock()

        # 计划执行历史
        self._plan_history: List[Dict[str, Any]] = []

        # 计划 ID 计数器
        self._plan_counter = 0

    def plan(self, task: str, available_tools: Optional[List[str]] = None,
             context: str = "") -> ExecutionPlan:
        """为任务创建执行计划。

        Args:
            task: 任务描述
            available_tools: 可用工具列表 (None 表示使用当前活跃工具)
            context: 额外上下文信息

        Returns:
            执行计划
        """
        # 估算任务复杂度
        active_tools = available_tools or self._tool_manager.get_active_tools()
        complexity = self._complexity_estimator(task, len(active_tools), context)

        # 根据复杂度选择策略
        strategy = self._select_strategy(complexity)

        # 根据资源状况调整策略
        strategy = self._adjust_for_resources(strategy, complexity)

        # 生成计划
        plan = self._generate_plan(task, strategy, complexity, active_tools, context)

        # 记录历史
        with self._lock:
            self._plan_counter += 1
            self._plan_history.append({
                "plan_id": plan.plan_id,
                "task": task[:200],
                "strategy": strategy.value,
                "complexity": round(complexity, 1),
                "step_count": len(plan.steps),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

        logger.info(
            "Plan created: id=%s task=%s strategy=%s steps=%d complexity=%.1f",
            plan.plan_id, task[:50], strategy.value,
            len(plan.steps), complexity,
        )

        return plan

    def replan(self, task: str, completed_steps: List[Dict[str, Any]],
               error_context: Optional[str] = None,
               context: str = "") -> ExecutionPlan:
        """重新规划 (在执行中遇到问题时)。

        Args:
            task: 原始任务描述
            completed_steps: 已完成的步骤列表
            error_context: 错误上下文 (可选)
            context: 额外上下文

        Returns:
            新的执行计划
        """
        available_tools = self._tool_manager.get_active_tools()
        active_tools = [
            t for t in available_tools
            if self._tool_manager.get_tool_health(t) and
               self._tool_manager.get_tool_health(t).is_healthy
        ]

        # 重新估算复杂度 (考虑已完成部分)
        complexity = self._complexity_estimator(task, len(active_tools), context)

        # 选择策略 (重新规划通常使用更保守的策略)
        strategy = self._select_strategy(complexity)
        strategy = self._adjust_for_resources(strategy, complexity)

        # 如果有关联错误,降低策略级别
        if error_context:
            strategy = self._downgrade_strategy(strategy)
            logger.info("Replanning with error context, downgraded strategy to %s",
                       strategy.value)

        # 生成新计划
        plan = self._generate_plan(
            task, strategy, complexity, active_tools,
            f"Completed: {len(completed_steps)} steps. {context}"
        )

        # 跳过已完成的步骤
        if completed_steps:
            plan = self._skip_completed(plan, completed_steps)

        with self._lock:
            self._plan_counter += 1
            self._plan_history.append({
                "plan_id": plan.plan_id,
                "task": task[:200],
                "strategy": strategy.value,
                "complexity": round(complexity, 1),
                "step_count": len(plan.steps),
                "replan": True,
                "completed_steps_skipped": len(completed_steps),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

        logger.info(
            "Replan created: id=%s strategy=%s steps=%d (skipped %d)",
            plan.plan_id, strategy.value,
            len(plan.steps), len(completed_steps),
        )

        return plan

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _select_strategy(self, complexity: float) -> PlanStrategy:
        """根据复杂度选择规划策略。

        Args:
            complexity: 任务复杂度评分 (0-10)

        Returns:
            选定的规划策略
        """
        if complexity < 2.0:
            return PlanStrategy.DIRECT
        elif complexity < 4.0:
            return PlanStrategy.LIGHT
        elif complexity < 7.0:
            return PlanStrategy.STANDARD
        else:
            return PlanStrategy.HEAVY

    def _adjust_for_resources(self, strategy: PlanStrategy,
                              complexity: float) -> PlanStrategy:
        """根据当前资源状况调整策略。

        资源受限时,即使复杂任务也会降级到更简单的策略。

        Args:
            strategy: 当前选定的策略
            complexity: 任务复杂度

        Returns:
            调整后的策略
        """
        config = self._adapter.config
        mode = self._adapter.current_mode()

        # 轻量模式下,即使复杂任务也只使用轻量规划
        if mode == CapabilityMode.LIGHT:
            if strategy in (PlanStrategy.STANDARD, PlanStrategy.HEAVY):
                return PlanStrategy.LIGHT

        # 检查并发能力
        if config.max_concurrent_tools < 2:
            # 并发能力不足,不使用重型规划
            if strategy == PlanStrategy.HEAVY:
                return PlanStrategy.STANDARD

        return strategy

    def _downgrade_strategy(self, strategy: PlanStrategy) -> PlanStrategy:
        """降级策略一级。

        Args:
            strategy: 当前策略

        Returns:
            降级后的策略
        """
        priority = [PlanStrategy.HEAVY, PlanStrategy.STANDARD, PlanStrategy.LIGHT, PlanStrategy.DIRECT]
        idx = priority.index(strategy)
        if idx > 0:
            return priority[idx - 1]
        return PlanStrategy.DIRECT

    def _generate_plan(self, task: str, strategy: PlanStrategy,
                       complexity: float, tools: List[str],
                       context: str = "") -> ExecutionPlan:
        """根据策略生成执行计划。

        Args:
            task: 任务描述
            strategy: 规划策略
            complexity: 任务复杂度
            tools: 可用工具列表
            context: 额外上下文

        Returns:
            执行计划
        """
        self._plan_counter += 1
        plan_id = f"plan_{self._plan_counter:04d}"

        if strategy == PlanStrategy.DIRECT:
            return ExecutionPlan(
                plan_id=plan_id,
                strategy=PlanStrategy.DIRECT,
                steps=[self._make_direct_step(task)],
                max_parallelism=1,
                estimated_complexity=complexity,
            )

        if strategy == PlanStrategy.LIGHT:
            steps = self._make_light_plan(task, tools, context)
            return ExecutionPlan(
                plan_id=plan_id,
                strategy=PlanStrategy.LIGHT,
                steps=steps,
                max_parallelism=1,
                estimated_complexity=complexity,
            )

        if strategy == PlanStrategy.STANDARD:
            steps = self._make_standard_plan(task, tools, context)
            return ExecutionPlan(
                plan_id=plan_id,
                strategy=PlanStrategy.STANDARD,
                steps=steps,
                max_parallelism=2,
                estimated_complexity=complexity,
            )

        # HEAVY
        steps = self._make_heavy_plan(task, tools, context)
        config = self._adapter.config
        max_par = min(config.max_concurrent_tools, 3)
        return ExecutionPlan(
            plan_id=plan_id,
            strategy=PlanStrategy.HEAVY,
            steps=steps,
            max_parallelism=max_par,
            estimated_complexity=complexity,
        )

    def _make_direct_step(self, task: str) -> Dict[str, Any]:
        """创建直接执行步骤。"""
        return {
            "step_id": "direct",
            "type": "direct_execution",
            "description": task,
            "actions": task,
            "priority": 1,
            "depends_on": [],
            "can_parallel": False,
        }

    def _make_light_plan(self, task: str, tools: List[str],
                         context: str = "") -> List[Dict[str, Any]]:
        """生成轻量计划 (2-3 步)。"""
        return [
            {
                "step_id": "analyze",
                "type": "analyze",
                "description": "分析任务需求",
                "actions": f"分析: {task}",
                "priority": 1,
                "depends_on": [],
                "can_parallel": False,
            },
            {
                "step_id": "execute",
                "type": "execute",
                "description": "执行任务",
                "actions": f"执行: {task}",
                "priority": 2,
                "depends_on": ["analyze"],
                "can_parallel": False,
            },
            {
                "step_id": "verify",
                "type": "verify",
                "description": "验证结果",
                "actions": f"验证: {task} 的结果是否正确",
                "priority": 3,
                "depends_on": ["execute"],
                "can_parallel": False,
            },
        ]

    def _make_standard_plan(self, task: str, tools: List[str],
                            context: str = "") -> List[Dict[str, Any]]:
        """生成标准计划 (4-5 步)。"""
        return [
            {
                "step_id": "analyze",
                "type": "analyze",
                "description": "分析任务需求与约束",
                "actions": f"深入分析: {task}",
                "priority": 1,
                "depends_on": [],
                "can_parallel": False,
            },
            {
                "step_id": "prepare",
                "type": "prepare",
                "description": "准备执行环境",
                "actions": f"为执行 '{task}' 准备环境和工具",
                "priority": 2,
                "depends_on": ["analyze"],
                "can_parallel": False,
            },
            {
                "step_id": "execute_phase_1",
                "type": "execute",
                "description": "执行任务第一阶段",
                "actions": f"执行: {task} 的主要工作",
                "priority": 3,
                "depends_on": ["prepare"],
                "can_parallel": False,
            },
            {
                "step_id": "execute_phase_2",
                "type": "execute",
                "description": "执行任务第二阶段",
                "actions": f"完成: {task} 的后续工作",
                "priority": 3,
                "depends_on": ["prepare"],
                "can_parallel": True,
            },
            {
                "step_id": "verify",
                "type": "verify",
                "description": "验证与整理结果",
                "actions": f"验证并整理: {task} 的最终结果",
                "priority": 4,
                "depends_on": ["execute_phase_1", "execute_phase_2"],
                "can_parallel": False,
            },
        ]

    def _make_heavy_plan(self, task: str, tools: List[str],
                         context: str = "") -> List[Dict[str, Any]]:
        """生成详细计划 (6-8 步, 含并行)。"""
        return [
            {
                "step_id": "analyze",
                "type": "analyze",
                "description": "全面分析任务需求",
                "actions": f"全面分析: {task}",
                "priority": 1,
                "depends_on": [],
                "can_parallel": False,
            },
            {
                "step_id": "research",
                "type": "research",
                "description": "研究与信息收集",
                "actions": f"研究 '{task}' 所需的信息与资源",
                "priority": 2,
                "depends_on": ["analyze"],
                "can_parallel": False,
            },
            {
                "step_id": "prepare",
                "type": "prepare",
                "description": "准备执行环境",
                "actions": f"准备 '{task}' 的执行环境",
                "priority": 2,
                "depends_on": ["analyze"],
                "can_parallel": True,
            },
            {
                "step_id": "execute_core",
                "type": "execute",
                "description": "核心执行",
                "actions": f"执行 '{task}' 的核心工作",
                "priority": 3,
                "depends_on": ["research", "prepare"],
                "can_parallel": False,
            },
            {
                "step_id": "execute_parallel_1",
                "type": "execute_parallel",
                "description": "并行执行分支 1",
                "actions": f"并行处理 '{task}' 的子任务 1",
                "priority": 3,
                "depends_on": ["research", "prepare"],
                "can_parallel": True,
            },
            {
                "step_id": "execute_parallel_2",
                "type": "execute_parallel",
                "description": "并行执行分支 2",
                "actions": f"并行处理 '{task}' 的子任务 2",
                "priority": 3,
                "depends_on": ["research", "prepare"],
                "can_parallel": True,
            },
            {
                "step_id": "integrate",
                "type": "integrate",
                "description": "结果整合",
                "actions": f"整合 '{task}' 的所有执行结果",
                "priority": 4,
                "depends_on": [
                    "execute_core",
                    "execute_parallel_1",
                    "execute_parallel_2",
                ],
                "can_parallel": False,
            },
            {
                "step_id": "verify",
                "type": "verify",
                "description": "全面验证与优化",
                "actions": f"全面验证并优化 '{task}' 的结果",
                "priority": 5,
                "depends_on": ["integrate"],
                "can_parallel": False,
            },
        ]

    def _skip_completed(self, plan: ExecutionPlan,
                        completed: List[Dict[str, Any]]) -> ExecutionPlan:
        """跳过已完成步骤,调整依赖关系。

        Args:
            plan: 原始计划
            completed: 已完成的步骤列表

        Returns:
            调整后的计划
        """
        completed_ids = {s.get("step_id", s.get("id")) for s in completed}
        remaining_steps = [
            step for step in plan.steps
            if step["step_id"] not in completed_ids
        ]

        # 调整依赖: 如果某步骤的依赖中包含了已完成步骤,
        # 则从依赖列表中移除
        for step in remaining_steps:
            step["depends_on"] = [
                dep for dep in step.get("depends_on", [])
                if dep not in completed_ids
            ]

        plan.steps = remaining_steps
        return plan

    def _default_estimator(self, task: str, tool_count: int,
                           context: str = "") -> float:
        """默认任务复杂度估算器。

        根据任务描述长度、可用工具数量等因素估算复杂度。

        Args:
            task: 任务描述
            tool_count: 可用工具数量
            context: 额外上下文

        Returns:
            复杂度评分 (0-10)
        """
        # 基于任务描述长度
        length_score = min(5.0, len(task) / 50.0)

        # 基于可用工具数量 (更多工具 = 任务可能更复杂)
        tool_score = min(2.0, tool_count * 0.3)

        # 基于关键词复杂度
        complex_keywords = [
            "分析", "全面", "详细", "优化", "重构",
            "comprehensive", "thorough", "optimize", "refactor",
            "所有", "全部", "整体", "all", "complete",
        ]
        keyword_score = sum(1 for kw in complex_keywords if kw in task.lower())
        keyword_score = min(3.0, keyword_score)

        total = length_score + tool_score + keyword_score
        return min(10.0, max(0.0, total))

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------

    def get_plan_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        """获取计划执行历史。"""
        with self._lock:
            return self._plan_history[-limit:]

    def status(self) -> Dict[str, Any]:
        """获取规划器状态。"""
        with self._lock:
            return {
                "total_plans": self._plan_counter,
                "plan_history": self._plan_history[-10:],
            }

# ============================================================================
# 模块级别便捷函数
# ============================================================================

def create_full_adapter(
    llm_endpoint: str = "https://api.openai.com/v1",
    initial_tools: Optional[List[str]] = None,
    initial_capabilities: Optional[List[str]] = None,
) -> Tuple[ResourceMonitor, ArchitectureAdapter, CapabilityBoundary, ToolSetManager, AdaptivePlanner]:
    """创建完整的架构适配管线。

    一次性初始化所有组件并建立连接。

    Args:
        llm_endpoint: LLM 端点 URL
        initial_tools: 初始工具列表
        initial_capabilities: 初始能力列表

    Returns:
        (ResourceMonitor, ArchitectureAdapter, CapabilityBoundary,
         ToolSetManager, AdaptivePlanner) 五元组
    """
    # 资源监控
    monitor = ResourceMonitor(llm_endpoint=llm_endpoint)
    monitor.start_monitoring()

    # 架构适配器
    adapter = ArchitectureAdapter(monitor)

    # 能力边界
    boundary = CapabilityBoundary(initial_capabilities=initial_capabilities)

    # 工具集管理器
    tools = initial_tools or ["file", "code", "shell"]
    tool_manager = ToolSetManager(initial_tools=tools)

    # 自适应规划器
    planner = AdaptivePlanner(adapter, tool_manager)

    logger.info(
        "Full architecture adapter pipeline created: "
        "tools=%d capabilities=%d",
        len(tools), len(initial_capabilities or []),
    )

    return monitor, adapter, boundary, tool_manager, planner
