"""Elution 运行时指标采集与报告 — Runtime Metrics Collection & Reporting.

提供:
1. CPU 使用率监控
2. 内存使用监控 (RSS/VSS)
3. 磁盘 I/O 监控
4. 自定义计数器/仪表/计时器
5. 指标聚合与报告
6. 指标快照持久化

架构:
- MetricType: 指标类型枚举
- MetricPoint: 单条指标数据点
- MetricsCollector: 指标采集器主类
- SystemMetrics: 系统指标采集器
- MetricsReporter: 指标报告生成器
- MetricsError: 自定义异常
"""

from __future__ import annotations

import os
import resource
import time
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any, Callable, ClassVar, Dict, List, Optional, Tuple


# ============================================================================
# 指标类型枚举
# ============================================================================


class MetricType(str, Enum):
    """指标类型.

    GAUGE: 仪表,可增可减的瞬时值 (如 CPU 使用率)
    COUNTER: 计数器,只能递增的值 (如请求数)
    TIMER: 计时器,记录持续时间 (如响应时间)
    HISTOGRAM: 直方图,记录值的分布 (如延迟分布)
    """

    GAUGE = "gauge"
    COUNTER = "counter"
    TIMER = "timer"
    HISTOGRAM = "histogram"


# ============================================================================
# 指标异常
# ============================================================================


class MetricsError(Exception):
    """指标采集异常."""

    pass


# ============================================================================
# 指标数据点
# ============================================================================


@dataclass
class MetricPoint:
    """单条指标数据点.

    Attributes:
        name: 指标名称
        value: 指标值
        metric_type: 指标类型
        timestamp: 采集时间戳 (ISO 格式)
        labels: 标签键值对 (用于维度区分)
    """

    name: str
    value: float
    metric_type: MetricType
    timestamp: str
    labels: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典.

        Returns:
            指标字典
        """
        return {
            "name": self.name,
            "value": self.value,
            "type": self.metric_type.value,
            "timestamp": self.timestamp,
            "labels": dict(self.labels),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MetricPoint":
        """从字典恢复.

        Args:
            data: 指标字典

        Returns:
            MetricPoint 实例
        """
        return cls(
            name=data["name"],
            value=float(data["value"]),
            metric_type=MetricType(data["type"]),
            timestamp=data["timestamp"],
            labels=data.get("labels", {}),
        )


# ============================================================================
# 系统指标采集器
# ============================================================================


class SystemMetrics:
    """系统指标采集器.

    采集 CPU、内存、磁盘等系统级指标.
    仅使用 Python stdlib (os, resource, time, pathlib).
    """

    def collect_cpu_usage(self) -> Dict[str, float]:
        """采集 CPU 使用指标.

        Returns:
            包含 utime, stime, total_time 的字典
        """
        try:
            usage = resource.getrusage(resource.RUSAGE_SELF)
            return {
                "cpu_user_seconds": usage.ru_utime,
                "cpu_system_seconds": usage.ru_stime,
                "cpu_total_seconds": usage.ru_utime + usage.ru_stime,
                "max_rss_mb": usage.ru_maxrss / 1024,  # Linux 上是 KB
                "page_faults": usage.ru_majflt,
            }
        except Exception as e:
            raise MetricsError(f"CPU 指标采集失败: {e}")

    def collect_memory_usage(self) -> Dict[str, float]:
        """采集内存使用指标.

        从 /proc/self/status 读取 (Linux).

        Returns:
            包含 VmRSS, VmSize, VmPeak 等指标 (单位: MB)
        """
        result: Dict[str, float] = {}
        try:
            # 尝试从 /proc/self/status 读取
            status_path = Path("/proc/self/status")
            if status_path.exists():
                content = status_path.read_text()
                for line in content.splitlines():
                    parts = line.split()
                    if len(parts) >= 2:
                        key = parts[0].rstrip(":")
                        try:
                            value_kb = float(parts[1])
                        except ValueError:
                            continue  # 跳过非数值行 (如 Name: python3)
                        if key == "VmRSS":
                            result["mem_rss_mb"] = value_kb / 1024
                        elif key == "VmSize":
                            result["mem_vss_mb"] = value_kb / 1024
                        elif key == "VmPeak":
                            result["mem_peak_mb"] = value_kb / 1024
                        elif key == "VmSwap":
                            result["mem_swap_mb"] = value_kb / 1024
        except (OSError, ValueError) as e:
            raise MetricsError(f"内存指标采集失败: {e}")

        # 如果 /proc 不可用,回退到 resource 模块
        if not result:
            try:
                usage = resource.getrusage(resource.RUSAGE_SELF)
                result["mem_rss_mb"] = usage.ru_maxrss / 1024
            except Exception:
                pass

        return result

    def collect_disk_usage(self, path: str = "/") -> Dict[str, float]:
        """采集磁盘使用指标.

        Args:
            path: 检查路径

        Returns:
            包含 total_gb, used_gb, free_gb, usage_percent 的字典
        """
        try:
            import shutil
            usage = shutil.disk_usage(path)
            return {
                "disk_total_gb": usage.total / (1024 ** 3),
                "disk_used_gb": usage.used / (1024 ** 3),
                "disk_free_gb": usage.free / (1024 ** 3),
                "disk_usage_percent": (usage.used / usage.total) * 100 if usage.total > 0 else 0,
            }
        except OSError as e:
            raise MetricsError(f"磁盘指标采集失败: {e}")

    def collect_all(self) -> Dict[str, float]:
        """采集所有系统指标.

        Returns:
            合并后的指标字典
        """
        result: Dict[str, float] = {}
        try:
            result.update(self.collect_cpu_usage())
        except MetricsError:
            pass
        try:
            result.update(self.collect_memory_usage())
        except MetricsError:
            pass
        try:
            result.update(self.collect_disk_usage())
        except MetricsError:
            pass
        return result


# ============================================================================
# 指标采集器主类
# ============================================================================


class MetricsCollector:
    """指标采集器.

    采集、存储和管理运行时指标数据.
    支持:
    - 自定义计数器 (counter)
    - 仪表值 (gauge)
    - 计时器 (timer)
    - 直方图 (histogram)
    - 系统指标自动采集
    - 指标快照与报告

    使用示例:
        collector = MetricsCollector()
        collector.counter("http_requests") += 1
        collector.gauge("active_connections", 42)
        with collector.timer("request_duration"):
            do_work()
    """

    def __init__(self, max_points: int = 10000) -> None:
        """初始化指标采集器.

        Args:
            max_points: 单指标最大存储数据点数 (超出时丢弃最旧的数据)
        """
        self.max_points = max_points
        self._points: Dict[str, List[MetricPoint]] = {}
        self._counters: Dict[str, float] = {}
        self._gauges: Dict[str, float] = {}
        self._histograms: Dict[str, List[float]] = {}
        self._system = SystemMetrics()
        self._lock = threading.Lock()
        self._start_time = time.monotonic()
        self._collection_count = 0

    @property
    def running_time(self) -> float:
        """采集器运行时间 (秒)."""
        return time.monotonic() - self._start_time

    @property
    def collection_count(self) -> int:
        """总采集次数."""
        return self._collection_count

    def _now_iso(self) -> str:
        """获取当前时间 ISO 格式字符串."""
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

    def counter(self, name: str) -> "Counter":
        """获取或创建计数器.

        Args:
            name: 计数器名称

        Returns:
            Counter 实例
        """
        if name not in self._counters:
            self._counters[name] = 0.0
        return Counter(self, name)

    def increment(self, name: str, value: float = 1.0, labels: Optional[Dict[str, str]] = None) -> None:
        """递增计数器.

        Args:
            name: 计数器名称
            value: 增量 (默认 1.0)
            labels: 可选标签
        """
        with self._lock:
            self._counters[name] = self._counters.get(name, 0.0) + value
            self._store_point(name, value, MetricType.COUNTER, labels or {})
            self._collection_count += 1

    def gauge(self, name: str, value: float, labels: Optional[Dict[str, str]] = None) -> None:
        """设置仪表值.

        Args:
            name: 仪表名称
            value: 当前值
            labels: 可选标签
        """
        with self._lock:
            self._gauges[name] = value
            self._store_point(name, value, MetricType.GAUGE, labels or {})
            self._collection_count += 1

    def timer(self, name: str, labels: Optional[Dict[str, str]] = None) -> "TimerContext":
        """创建计时器上下文管理器.

        Args:
            name: 计时器名称
            labels: 可选标签

        Returns:
            TimerContext 实例

        使用示例:
            with collector.timer("request_duration"):
                process_request()
        """
        return TimerContext(self, name, labels or {})

    def observe(self, name: str, value: float, labels: Optional[Dict[str, str]] = None) -> None:
        """记录直方图观测值.

        Args:
            name: 直方图名称
            value: 观测值
            labels: 可选标签
        """
        with self._lock:
            if name not in self._histograms:
                self._histograms[name] = []
            self._histograms[name].append(value)
            # 限制直方图数据点数量
            if len(self._histograms[name]) > self.max_points:
                self._histograms[name] = self._histograms[name][-self.max_points // 2:]
            self._store_point(name, value, MetricType.HISTOGRAM, labels or {})
            self._collection_count += 1

    def _store_point(self, name: str, value: float, metric_type: MetricType, labels: Dict[str, str]) -> None:
        """存储指标数据点.

        Args:
            name: 指标名称
            value: 指标值
            metric_type: 指标类型
            labels: 标签
        """
        if name not in self._points:
            self._points[name] = []
        point = MetricPoint(
            name=name,
            value=value,
            metric_type=metric_type,
            timestamp=self._now_iso(),
            labels=labels,
        )
        self._points[name].append(point)
        # 超出限制时丢弃最旧的数据
        if len(self._points[name]) > self.max_points:
            self._points[name] = self._points[name][-self.max_points:]

    def collect_system(self) -> Dict[str, float]:
        """采集系统指标并存储.

        Returns:
            系统指标字典
        """
        metrics = self._system.collect_all()
        with self._lock:
            for key, value in metrics.items():
                # 直接写入 _gauges 避免重入死锁 (不在锁内调用 self.gauge)
                self._gauges[f"system.{key}"] = value
                self._store_point(f"system.{key}", value, MetricType.GAUGE, {})
                self._collection_count += 1
        return metrics

    def get_counter(self, name: str) -> float:
        """获取计数器当前值.

        Args:
            name: 计数器名称

        Returns:
            计数器值
        """
        return self._counters.get(name, 0.0)

    def get_gauge(self, name: str) -> float:
        """获取仪表当前值.

        Args:
            name: 仪表名称

        Returns:
            仪表值
        """
        return self._gauges.get(name, 0.0)

    def get_histogram_stats(self, name: str) -> Dict[str, float]:
        """获取直方图统计信息.

        Args:
            name: 直方图名称

        Returns:
            包含 count, sum, mean, min, max, median, stdev 的字典
        """
        values = self._histograms.get(name, [])
        if not values:
            return {
                "count": 0,
                "sum": 0.0,
                "mean": 0.0,
                "min": 0.0,
                "max": 0.0,
                "median": 0.0,
                "stdev": 0.0,
            }
        return {
            "count": len(values),
            "sum": sum(values),
            "mean": mean(values),
            "min": min(values),
            "max": max(values),
            "median": median(values),
            "stdev": stdev(values) if len(values) > 1 else 0.0,
        }

    def get_points(self, name: str, count: int = 100) -> List[MetricPoint]:
        """获取指定指标最近的 N 个数据点.

        Args:
            name: 指标名称
            count: 数据点数量

        Returns:
            数据点列表
        """
        points = self._points.get(name, [])
        return points[-count:] if count < len(points) else points

    def list_metrics(self) -> List[str]:
        """列出所有已注册的指标名称.

        Returns:
            指标名称列表
        """
        names = set()
        names.update(self._counters.keys())
        names.update(self._gauges.keys())
        names.update(self._histograms.keys())
        names.update(self._points.keys())
        return sorted(names)

    def reset(self) -> None:
        """重置所有指标数据."""
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()
            self._points.clear()
            self._collection_count = 0

    def snapshot(self) -> Dict[str, Any]:
        """生成指标快照.

        Returns:
            快照字典,包含所有指标当前值
        """
        snapshot: Dict[str, Any] = {
            "timestamp": self._now_iso(),
            "running_time_seconds": round(self.running_time, 2),
            "collection_count": self._collection_count,
            "counters": dict(self._counters),
            "gauges": dict(self._gauges),
            "histograms": {
                name: self.get_histogram_stats(name)
                for name in self._histograms
            },
            "metric_count": len(self.list_metrics()),
        }
        return snapshot


# ============================================================================
# 计数器
# ============================================================================


class Counter:
    """计数器包装器.

    支持 += 和 inc() 操作.
    只能递增,不能递减.
    """

    def __init__(self, collector: MetricsCollector, name: str) -> None:
        self._collector = collector
        self._name = name

    def inc(self, value: float = 1.0) -> None:
        """递增计数器.

        Args:
            value: 增量
        """
        if value < 0:
            raise MetricsError("计数器只能递增")
        self._collector.increment(self._name, value)

    def __iadd__(self, value: float) -> "Counter":
        """支持 += 操作."""
        if value < 0:
            raise MetricsError("计数器只能递增")
        self._collector.increment(self._name, value)
        return self

    def __add__(self, value: float) -> float:
        """支持 + 操作 (返回新值,不修改原计数器)."""
        return self._collector.get_counter(self._name) + value

    @property
    def value(self) -> float:
        """当前计数器值."""
        return self._collector.get_counter(self._name)


# ============================================================================
# 计时器上下文管理器
# ============================================================================


class TimerContext:
    """计时器上下文管理器.

    使用 with 语句自动记录开始/结束时间,计算持续时间.
    持续时间自动记录为直方图数据.

    使用示例:
        with collector.timer("request_duration"):
            process_request()
        # 现在 collector.get_histogram_stats("request_duration") 包含数据
    """

    def __init__(self, collector: MetricsCollector, name: str, labels: Dict[str, str]) -> None:
        self._collector = collector
        self._name = name
        self._labels = labels
        self._start_time: Optional[float] = None
        self._duration: Optional[float] = None

    @property
    def duration(self) -> Optional[float]:
        """计时器持续时间 (秒)."""
        return self._duration

    def __enter__(self) -> "TimerContext":
        """开始计时."""
        self._start_time = time.monotonic()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """结束计时并记录指标."""
        if self._start_time is not None:
            self._duration = time.monotonic() - self._start_time
            self._collector.observe(self._name, self._duration, self._labels)
            self._collector.gauge(
                f"{self._name}_last", self._duration, self._labels
            )
