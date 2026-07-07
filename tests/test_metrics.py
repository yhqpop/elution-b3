"""Elution 运行时指标测试 — Metrics Tests.

测试覆盖:
- MetricType 枚举值
- MetricsError 异常
- MetricPoint to_dict/from_dict
- SystemMetrics CPU/内存/磁盘
- MetricsCollector counter/gauge/timer/histogram
- Counter 递增操作
- TimerContext 计时器
- 直方图统计
- collect_system 合并
- get_points/list_metrics/reset/snapshot
- max_points 限制
"""

import time
import os

import pytest
from src.deploy.metrics import (
    Counter,
    MetricPoint,
    MetricType,
    MetricsCollector,
    MetricsError,
    SystemMetrics,
    TimerContext,
)


# ============================================================================
# MetricType 测试 (2 个)
# ============================================================================


class TestMetricType:
    """指标类型枚举测试"""

    def test_values(self) -> None:
        assert MetricType.GAUGE.value == "gauge"
        assert MetricType.COUNTER.value == "counter"
        assert MetricType.TIMER.value == "timer"
        assert MetricType.HISTOGRAM.value == "histogram"

    def test_all_present(self) -> None:
        types = [m.value for m in MetricType]
        assert "gauge" in types
        assert "counter" in types
        assert "timer" in types
        assert "histogram" in types


# ============================================================================
# MetricsError 测试 (2 个)
# ============================================================================


class TestMetricsError:
    """指标异常测试"""

    def test_error_message(self) -> None:
        err = MetricsError("test")
        assert str(err) == "test"

    def test_inheritance(self) -> None:
        assert issubclass(MetricsError, Exception)


# ============================================================================
# MetricPoint 测试 (4 个)
# ============================================================================


class TestMetricPoint:
    """指标数据点测试"""

    def test_to_dict(self) -> None:
        point = MetricPoint(
            name="cpu",
            value=0.5,
            metric_type=MetricType.GAUGE,
            timestamp="2026-01-01T00:00:00.000Z",
            labels={"host": "localhost"},
        )
        d = point.to_dict()
        assert d["name"] == "cpu"
        assert d["value"] == 0.5
        assert d["type"] == "gauge"
        assert d["labels"] == {"host": "localhost"}

    def test_from_dict(self) -> None:
        d = {
            "name": "mem",
            "value": 1024.0,
            "type": "gauge",
            "timestamp": "2026-01-01T00:00:00.000Z",
            "labels": {"env": "test"},
        }
        point = MetricPoint.from_dict(d)
        assert point.name == "mem"
        assert point.value == 1024.0
        assert point.metric_type == MetricType.GAUGE

    def test_roundtrip(self) -> None:
        original = MetricPoint(
            name="req",
            value=100,
            metric_type=MetricType.COUNTER,
            timestamp="2026-01-01T00:00:00.000Z",
            labels={"method": "GET"},
        )
        restored = MetricPoint.from_dict(original.to_dict())
        assert restored.name == original.name
        assert restored.value == original.value
        assert restored.metric_type == original.metric_type
        assert restored.labels == original.labels

    def test_default_labels(self) -> None:
        point = MetricPoint(
            name="test",
            value=1.0,
            metric_type=MetricType.GAUGE,
            timestamp="2026-01-01T00:00:00.000Z",
        )
        assert point.labels == {}


# ============================================================================
# SystemMetrics 测试 (6 个)
# ============================================================================


class TestSystemMetrics:
    """系统指标测试"""

    @pytest.fixture
    def system(self):
        return SystemMetrics()

    def test_collect_cpu(self, system) -> None:
        result = system.collect_cpu_usage()
        assert "cpu_user_seconds" in result
        assert "cpu_system_seconds" in result
        assert result["cpu_user_seconds"] >= 0

    def test_collect_memory(self, system) -> None:
        result = system.collect_memory_usage()
        # 在 Linux 上应该采集到
        assert len(result) >= 1

    def test_collect_disk(self, system) -> None:
        result = system.collect_disk_usage("/")
        assert "disk_total_gb" in result
        assert "disk_used_gb" in result
        assert "disk_free_gb" in result
        assert "disk_usage_percent" in result
        assert result["disk_total_gb"] > 0

    def test_collect_all(self, system) -> None:
        result = system.collect_all()
        assert len(result) >= 3  # 至少 CPU + 磁盘

    def test_collect_disk_custom_path(self, system) -> None:
        result = system.collect_disk_usage("/tmp")
        assert result["disk_total_gb"] > 0

    def test_cpu_has_max_rss(self, system) -> None:
        result = system.collect_cpu_usage()
        assert "max_rss_mb" in result


# ============================================================================
# MetricsCollector 计数器测试 (8 个)
# ============================================================================


class TestMetricsCollectorCounter:
    """计数器测试"""

    @pytest.fixture
    def collector(self):
        return MetricsCollector()

    def test_counter_create(self, collector) -> None:
        c = collector.counter("requests")
        assert c.value == 0.0

    def test_counter_inc(self, collector) -> None:
        c = collector.counter("inc_test")
        c.inc()
        assert collector.get_counter("inc_test") == 1.0

    def test_counter_inc_value(self, collector) -> None:
        c = collector.counter("inc_val")
        c.inc(5.0)
        assert collector.get_counter("inc_val") == 5.0

    def test_counter_iadd(self, collector) -> None:
        c = collector.counter("iadd_test")
        c += 3.0
        assert collector.get_counter("iadd_test") == 3.0

    def test_counter_multiple_inc(self, collector) -> None:
        collector.increment("multi", 1.0)
        collector.increment("multi", 2.0)
        collector.increment("multi", 3.0)
        assert collector.get_counter("multi") == 6.0

    def test_counter_negative_raises(self, collector) -> None:
        c = collector.counter("neg_test")
        with pytest.raises(MetricsError):
            c.inc(-1.0)

    def test_counter_iadd_negative_raises(self, collector) -> None:
        c = collector.counter("neg_iadd")
        with pytest.raises(MetricsError):
            c += -1.0

    def test_counter_add_operator(self, collector) -> None:
        c = collector.counter("add_op")
        c.inc(10.0)
        new_val = c + 5.0
        assert new_val == 15.0
        # 原计数器不变
        assert collector.get_counter("add_op") == 10.0


# ============================================================================
# MetricsCollector 仪表测试 (4 个)
# ============================================================================


class TestMetricsCollectorGauge:
    """仪表测试"""

    @pytest.fixture
    def collector(self):
        return MetricsCollector()

    def test_gauge_set(self, collector) -> None:
        collector.gauge("temperature", 36.5)
        assert collector.get_gauge("temperature") == 36.5

    def test_gauge_update(self, collector) -> None:
        collector.gauge("temp", 36.5)
        collector.gauge("temp", 37.0)
        assert collector.get_gauge("temp") == 37.0

    def test_gauge_default_zero(self, collector) -> None:
        assert collector.get_gauge("nonexistent") == 0.0

    def test_gauge_negative(self, collector) -> None:
        """仪表可以是负数"""
        collector.gauge("balance", -100.0)
        assert collector.get_gauge("balance") == -100.0


# ============================================================================
# TimerContext 测试 (5 个)
# ============================================================================


class TestTimerContext:
    """计时器测试"""

    @pytest.fixture
    def collector(self):
        return MetricsCollector()

    def test_timer_basic(self, collector) -> None:
        with collector.timer("test_timer") as t:
            time.sleep(0.05)
        assert t.duration is not None
        assert t.duration >= 0.04

    def test_timer_records_histogram(self, collector) -> None:
        with collector.timer("hist_timer"):
            time.sleep(0.01)
        stats = collector.get_histogram_stats("hist_timer")
        assert stats["count"] == 1
        assert stats["mean"] >= 0.01

    def test_timer_records_last_gauge(self, collector) -> None:
        with collector.timer("last_timer"):
            time.sleep(0.01)
        assert collector.get_gauge("last_timer_last") >= 0.01

    def test_timer_multiple(self, collector) -> None:
        for _ in range(3):
            with collector.timer("multi_timer"):
                time.sleep(0.01)
        stats = collector.get_histogram_stats("multi_timer")
        assert stats["count"] == 3

    def test_timer_with_labels(self, collector) -> None:
        with collector.timer("label_timer", labels={"method": "GET"}):
            time.sleep(0.01)
        stats = collector.get_histogram_stats("label_timer")
        assert stats["count"] >= 1


# ============================================================================
# 直方图测试 (6 个)
# ============================================================================


class TestHistogram:
    """直方图测试"""

    @pytest.fixture
    def collector(self):
        return MetricsCollector()

    def test_observe_single(self, collector) -> None:
        collector.observe("latency", 100.0)
        stats = collector.get_histogram_stats("latency")
        assert stats["count"] == 1
        assert stats["mean"] == 100.0
        assert stats["min"] == 100.0
        assert stats["max"] == 100.0

    def test_observe_multiple(self, collector) -> None:
        values = [10, 20, 30, 40, 50]
        for v in values:
            collector.observe("latency", v)
        stats = collector.get_histogram_stats("latency")
        assert stats["count"] == 5
        assert stats["mean"] == 30.0
        assert stats["min"] == 10.0
        assert stats["max"] == 50.0

    def test_histogram_median(self, collector) -> None:
        for v in [1, 2, 3, 4, 5]:
            collector.observe("med_test", v)
        stats = collector.get_histogram_stats("med_test")
        assert stats["median"] == 3.0

    def test_histogram_stdev(self, collector) -> None:
        # [10, 20, 30] → stdev = 10
        collector.observe("stdev_test", 10.0)
        collector.observe("stdev_test", 20.0)
        collector.observe("stdev_test", 30.0)
        stats = collector.get_histogram_stats("stdev_test")
        assert stats["stdev"] > 0

    def test_histogram_empty(self, collector) -> None:
        stats = collector.get_histogram_stats("nonexistent")
        assert stats["count"] == 0
        assert stats["mean"] == 0.0
        assert stats["stdev"] == 0.0

    def test_histogram_sum(self, collector) -> None:
        collector.observe("sum_test", 10.0)
        collector.observe("sum_test", 20.0)
        stats = collector.get_histogram_stats("sum_test")
        assert stats["sum"] == 30.0


# ============================================================================
# collect_system 测试 (2 个)
# ============================================================================


class TestCollectSystem:
    """系统指标采集测试"""

    def test_collect_system_returns_dict(self) -> None:
        collector = MetricsCollector()
        result = collector.collect_system()
        assert isinstance(result, dict)
        assert len(result) >= 1

    def test_collect_system_increments_count(self) -> None:
        collector = MetricsCollector()
        before = collector.collection_count
        collector.collect_system()
        assert collector.collection_count > before


# ============================================================================
# get_points 测试 (2 个)
# ============================================================================


class TestGetPoints:
    """数据点查询测试"""

    def test_get_points(self) -> None:
        collector = MetricsCollector()
        collector.gauge("temp", 1.0)
        collector.gauge("temp", 2.0)
        collector.gauge("temp", 3.0)
        points = collector.get_points("temp")
        assert len(points) == 3

    def test_get_points_count_limit(self) -> None:
        collector = MetricsCollector()
        for i in range(20):
            collector.gauge("many", float(i))
        points = collector.get_points("many", count=10)
        assert len(points) == 10

    def test_get_points_empty(self) -> None:
        collector = MetricsCollector()
        assert collector.get_points("nonexistent") == []


# ============================================================================
# list_metrics 测试 (2 个)
# ============================================================================


class TestListMetrics:
    """指标列表测试"""

    def test_list_includes_counter(self) -> None:
        collector = MetricsCollector()
        collector.increment("req_count")
        assert "req_count" in collector.list_metrics()

    def test_list_includes_gauge(self) -> None:
        collector = MetricsCollector()
        collector.gauge("cpu", 0.5)
        assert "cpu" in collector.list_metrics()

    def test_list_sorted(self) -> None:
        collector = MetricsCollector()
        collector.increment("z_counter")
        collector.gauge("a_gauge", 1.0)
        assert collector.list_metrics() == ["a_gauge", "z_counter"]


# ============================================================================
# reset 测试 (2 个)
# ============================================================================


class TestReset:
    """重置测试"""

    def test_reset_clears_counters(self) -> None:
        collector = MetricsCollector()
        collector.increment("req", 10.0)
        collector.reset()
        assert collector.get_counter("req") == 0.0

    def test_reset_clears_gauges(self) -> None:
        collector = MetricsCollector()
        collector.gauge("cpu", 0.5)
        collector.reset()
        assert collector.get_gauge("cpu") == 0.0

    def test_reset_clears_collection_count(self) -> None:
        collector = MetricsCollector()
        collector.increment("x")
        collector.reset()
        assert collector.collection_count == 0


# ============================================================================
# snapshot 测试 (3 个)
# ============================================================================


class TestSnapshot:
    """快照测试"""

    def test_snapshot_structure(self) -> None:
        collector = MetricsCollector()
        snap = collector.snapshot()
        assert "timestamp" in snap
        assert "running_time_seconds" in snap
        assert "collection_count" in snap
        assert "counters" in snap
        assert "gauges" in snap
        assert "histograms" in snap
        assert "metric_count" in snap

    def test_snapshot_includes_values(self) -> None:
        collector = MetricsCollector()
        collector.increment("reqs", 42.0)
        collector.gauge("cpu", 0.75)
        snap = collector.snapshot()
        assert snap["counters"]["reqs"] == 42.0
        assert snap["gauges"]["cpu"] == 0.75

    def test_snapshot_running_time(self) -> None:
        collector = MetricsCollector()
        time.sleep(0.05)
        snap = collector.snapshot()
        assert snap["running_time_seconds"] >= 0.04


# ============================================================================
# max_points 限制测试 (2 个)
# ============================================================================


class TestMaxPoints:
    """数据点限制测试"""

    def test_max_points_limit(self) -> None:
        collector = MetricsCollector(max_points=5)
        for i in range(10):
            collector.gauge("limited", float(i))
        points = collector.get_points("limited")
        assert len(points) <= 5

    def test_max_points_preserves_recent(self) -> None:
        collector = MetricsCollector(max_points=3)
        for i in range(10):
            collector.gauge("recent", float(i))
        points = collector.get_points("recent")
        assert len(points) <= 3
        # 最新值应该在列表中
        values = [p.value for p in points]
        assert 9.0 in values


# ============================================================================
# 属性测试 (2 个)
# ============================================================================


class TestProperties:
    """属性测试"""

    def test_running_time(self) -> None:
        collector = MetricsCollector()
        assert collector.running_time >= 0

    def test_collection_count(self) -> None:
        collector = MetricsCollector()
        collector.increment("a")
        collector.gauge("b", 1.0)
        assert collector.collection_count == 2
